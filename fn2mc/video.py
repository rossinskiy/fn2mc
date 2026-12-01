"""Streaming FFmpeg-backed decoding with source presentation timestamps."""

from dataclasses import dataclass
from fractions import Fraction
from pathlib import Path

import av
import numpy as np

VIDEO_EXTENSIONS = {".mp4", ".mov", ".avi", ".mkv", ".webm"}


@dataclass(frozen=True)
class VideoInfo:
    path: Path
    width: int
    height: int
    duration: float
    fps: float
    origin: float
    rotation: int


def video_info(path):
    path = Path(path).resolve(strict=True)
    try:
        container = av.open(str(path))
    except av.error.FFmpegError as error:
        raise ValueError(f"FFmpeg cannot open {path.name}: {error.strerror}") from error
    with container:
        if not container.streams.video:
            raise ValueError("The file does not contain a video stream.")
        stream = container.streams.video[0]
        origin = float((stream.start_time or 0) * stream.time_base)
        duration = float(stream.duration * stream.time_base) if stream.duration else (container.duration or 0) / av.time_base
        if duration <= 0:
            # Some containers omit duration, so walk packets to obtain the last PTS.
            timestamps = [(packet.pts + (packet.duration or 0)) * stream.time_base for packet in container.demux(stream)
                          if packet.pts is not None]
            duration = float(max(timestamps, default=0)) - origin
        frame = next(container.decode(stream), None) if stream.duration or container.duration else None
        if frame is None:
            container.seek(0, stream=stream)
            frame = next(container.decode(stream), None)
        if duration <= 0 or frame is None:
            raise ValueError("Could not determine a playable video duration.")
        rotation = int(getattr(frame, "rotation", 0)) % 360
        width, height = stream.codec_context.width, stream.codec_context.height
        if rotation in (90, 270):
            width, height = height, width
        rate = stream.average_rate or stream.guessed_rate or Fraction(30, 1)
        return VideoInfo(path, width, height, duration, float(rate), origin, rotation)


def rgb_frame(frame, info, max_size):
    scale = min(1., max_size / max(info.width, info.height))
    width, height = max(2, int(frame.width * scale)), max(2, int(frame.height * scale))
    converted = frame.reformat(width=width, height=height, format="rgb24").to_ndarray()
    return np.ascontiguousarray(np.rot90(converted, info.rotation // 90))


def frames(info, start, end, fps=0, max_size=960, check_cancel=lambda: None):
    with av.open(str(info.path)) as container:
        stream = container.streams.video[0]
        stream.thread_type = "AUTO"
        stream.codec_context.thread_count = 4
        if start:
            container.seek(int((start + info.origin) / stream.time_base), stream=stream, backward=True)
        next_sample = start
        previous = -np.inf
        for frame in container.decode(stream):
            check_cancel()
            if frame.pts is None:
                continue
            timestamp = float(frame.pts * frame.time_base) - info.origin
            if timestamp <= previous or timestamp < start - 1e-7:
                continue
            if timestamp > end + 1e-7:
                break
            previous = timestamp
            if timestamp < next_sample - 1e-7:
                continue
            if fps:
                next_sample = start + (int((timestamp - start) * fps + 1e-5) + 1) / fps
            yield max(0., timestamp), rgb_frame(frame, info, max_size)


class FrameViewer:
    def __init__(self, info):
        self.info = info
        self.iterator = None
        self.current = None
        self.following = None

    def close(self):
        if self.iterator:
            self.iterator.close()
            self.iterator = None
        self.current = self.following = None

    def at(self, time):
        if self.iterator is None or time < self.current[0] or time > self.current[0] + .5:
            self.close()
            self.iterator = frames(self.info, max(0, time - .2), self.info.duration, max_size=850)
            self.current = next(self.iterator, None)
            if self.current is None:
                self.close()
                return None
            self.following = next(self.iterator, None)
        while self.following is not None and self.following[0] <= time + 1e-6:
            self.current, self.following = self.following, next(self.iterator, None)
        return self.current

    def step(self, time, direction):
        current = self.at(time)
        if direction > 0 and self.following is not None:
            return self.following[0]
        if direction < 0 and current is not None:
            previous = self.at(max(0, current[0] - 1e-5))
            if previous is not None:
                return previous[0]
        return time
