"""Replaceable pose inference, subject association and timestamped disk cache."""

from dataclasses import asdict, dataclass
from hashlib import sha256
import json
from pathlib import Path
from tempfile import NamedTemporaryFile
from time import monotonic
from typing import Protocol

import cv2
import numpy as np

from .bootstrap import CACHE, MODELS, model_path
from .video import frames

NOSE, LEFT_EYE, RIGHT_EYE, LEFT_EAR, RIGHT_EAR = 0, 2, 5, 7, 8
LS, RS, LE, RE, LW, RW = 11, 12, 13, 14, 15, 16
LH, RH, LK, RK, LA, RA = 23, 24, 25, 26, 27, 28
LHEEL, RHEEL, LTOE, RTOE = 29, 30, 31, 32
CORE = [LS, RS, LH, RH]
LINKS = ((LEFT_EAR, LEFT_EYE), (LEFT_EYE, NOSE), (NOSE, RIGHT_EYE), (RIGHT_EYE, RIGHT_EAR),
         (LS, RS), (LS, LE), (LE, LW), (RS, RE), (RE, RW), (LS, LH), (RS, RH),
         (LH, RH), (LH, LK), (RH, RK), (LK, LA), (RK, RA), (LA, LHEEL), (RA, RHEEL),
         (LHEEL, LTOE), (RHEEL, RTOE), (LA, LTOE), (RA, RTOE))
LEFT_RIGHT = np.array([0, 4, 5, 6, 1, 2, 3, 8, 7, 10, 9, 12, 11, 14, 13, 16, 15, 18,
                       17, 20, 19, 22, 21, 24, 23, 26, 25, 28, 27, 30, 29, 32, 31])


class Cancelled(Exception):
    pass


@dataclass(frozen=True)
class Detection:
    image: np.ndarray
    world: np.ndarray
    confidence: np.ndarray


class PoseBackend(Protocol):
    device: str

    def detect(self, rgb, milliseconds: int) -> list[Detection]: ...
    def close(self): ...


class MediaPipeBackend:
    def __init__(self, settings):
        import mediapipe as mp

        self.mp = mp
        vision = mp.tasks.vision
        base = mp.tasks.BaseOptions
        model = model_path(settings.model)
        self.device = "CPU"
        self.notice = ""
        if settings.device != "CPU":
            try:
                self.landmarker = self._open(vision, base, model, base.Delegate.GPU, settings.people)
                self.device = "GPU"
                return
            except (RuntimeError, ValueError, NotImplementedError) as error:
                self.notice = f"GPU delegate unavailable. Switched to CPU. {str(error).splitlines()[0]}"
        self.landmarker = self._open(vision, base, model, base.Delegate.CPU, settings.people)

    @staticmethod
    def _open(vision, base, model, delegate, people):
        return vision.PoseLandmarker.create_from_options(vision.PoseLandmarkerOptions(
            base_options=base(model_asset_path=str(model), delegate=delegate),
            running_mode=vision.RunningMode.VIDEO, num_poses=people,
            min_pose_detection_confidence=.5, min_pose_presence_confidence=.5, min_tracking_confidence=.5,
        ))

    def detect(self, rgb, milliseconds):
        image = self.mp.Image(image_format=self.mp.ImageFormat.SRGB, data=rgb)
        result = self.landmarker.detect_for_video(image, milliseconds)
        return [Detection(np.array([(p.x, p.y) for p in points], dtype=np.float32),
                          np.array([(p.x, p.y, p.z) for p in world], dtype=np.float32),
                          np.array([min(p.visibility if p.visibility is not None else 0,
                                        p.presence if p.presence is not None else 0) for p in points], dtype=np.float32))
                for points, world in zip(result.pose_landmarks, result.pose_world_landmarks)]

    def close(self):
        self.landmarker.close()


@dataclass(frozen=True)
class CaptureSettings:
    model: str = "Heavy"
    device: str = "Auto"
    fps: int = 30
    people: int = 3
    max_size: int = 960
    anchor: tuple[float, float] | None = None


@dataclass
class PoseTrack:
    times: np.ndarray
    image: np.ndarray
    world: np.ndarray
    confidence: np.ndarray
    camera: np.ndarray
    cuts: np.ndarray
    device: str
    notice: str = ""


class SubjectTracker:
    def __init__(self, anchor=None):
        self.anchor = anchor
        self.last = None
        self.velocity = np.zeros(2)
        self.color = None
        self.size = None
        self.missing = 0
        self.pose = None

    def preserve_side_labels(self, pose):
        previous = self.pose
        if previous is None or self.missing > 2:
            return pose
        core = pose.world[CORE]
        swapped = pose.world[LEFT_RIGHT[CORE]]
        prior = previous.world[CORE]
        if not (np.isfinite(core).all() and np.isfinite(prior).all()):
            return pose
        own = np.linalg.norm(core - prior, axis=1).mean()
        alternate = np.linalg.norm(swapped - prior, axis=1).mean()
        # A full four-point reversal at adjacent frames is distinguished from a gradual turn.
        if np.min(pose.confidence[CORE]) > .4 and own > .21 and alternate < .06:
            return Detection(pose.image[LEFT_RIGHT], pose.world[LEFT_RIGHT], pose.confidence[LEFT_RIGHT])
        return pose

    def select(self, candidates, rgb):
        scored = []
        for pose in candidates:
            if np.mean(pose.confidence[CORE]) < .32 or not np.isfinite(pose.image[CORE]).all():
                continue
            center = pose.image[CORE].mean(axis=0)
            size = np.linalg.norm(pose.image[[LS, RS]].mean(axis=0) - pose.image[[LH, RH]].mean(axis=0))
            h, w = rgb.shape[:2]
            x, y = (center * [w, h]).astype(int)
            radius = max(2, int(size * min(h, w) * .22))
            crop = rgb[max(0, y-radius): min(h, y+radius), max(0, x-radius): min(w, x+radius)]
            if crop.size == 0:
                continue
            histogram = cv2.calcHist([crop], [0, 1, 2], None, [5, 5, 5], [0, 256] * 3).ravel()
            histogram /= histogram.sum()
            if self.last is None:
                score = np.linalg.norm(center - self.anchor) if self.anchor is not None else -size
            else:
                prediction = self.last + self.velocity * min(self.missing + 1, 4)
                distance = np.linalg.norm(center - prediction)
                appearance = cv2.compareHist(histogram, self.color, cv2.HISTCMP_BHATTACHARYYA)
                size_change = abs(np.log(max(size, .01) / max(self.size, .01)))
                allowance = min(.25, max(.065, self.size * .85) + self.missing * .008)
                if distance > allowance or (appearance > .79 and self.missing > 2):
                    continue
                score = distance / allowance + .9 * appearance + .25 * size_change
            scored.append((score, pose, center, histogram, size))
        if not scored:
            self.missing += 1
            return None
        _, pose, center, histogram, size = min(scored, key=lambda item: item[0])
        if self.last is not None:
            self.velocity = .45 * self.velocity + .55 * (center - self.last) / (self.missing + 1)
            histogram = .9 * self.color + .1 * histogram
        pose = self.preserve_side_labels(pose)
        self.pose = pose
        self.last, self.color, self.size, self.missing = center, histogram, size, 0
        return pose


class CameraTracker:
    """Estimate background image motion outside all detected person boxes."""

    def __init__(self):
        self.previous = None
        self.features = None
        self.accumulated = np.eye(3)

    def update(self, rgb, candidates):
        size_ratio = 320 / max(rgb.shape[:2])
        width, height = max(2, round(rgb.shape[1] * size_ratio)), max(2, round(rgb.shape[0] * size_ratio))
        gray = cv2.cvtColor(cv2.resize(rgb, (width, height)), cv2.COLOR_RGB2GRAY)
        size = np.array([width, height])
        cut = False
        if self.previous is not None:
            difference = cv2.absdiff(gray, self.previous)
            cut = np.mean(difference > 43) > .63 and difference.mean() > 48
            if cut:
                self.accumulated = np.eye(3)
            elif self.features is not None and len(self.features) >= 12:
                other, status, error = cv2.calcOpticalFlowPyrLK(self.previous, gray, self.features, None)
                if other is not None:
                    keep = (status.ravel() == 1) & (error.ravel() < 23)
                    if keep.sum() >= 12:
                        source = self.features[keep].reshape(-1, 2)
                        target = other[keep].reshape(-1, 2)
                        affine, inliers = cv2.estimateAffinePartial2D(source, target, ransacReprojThreshold=2.)
                        if affine is not None and inliers.sum() >= 12 and np.ptp(source, axis=0).max() > width * .15:
                            scale = np.linalg.norm(affine[:, 0])
                            if .88 < scale < 1.12 and np.linalg.norm(affine[:, 2]) < width * .2:
                                self.accumulated = np.vstack([affine, [0, 0, 1]]) @ self.accumulated
        mask = np.full_like(gray, 255)
        for pose in candidates:
            valid = (pose.confidence > .3) & np.isfinite(pose.image).all(axis=1)
            if valid.any():
                low = np.maximum(0, (pose.image[valid].min(axis=0) * size - 12)).astype(int)
                high = np.minimum(size, (pose.image[valid].max(axis=0) * size + 12)).astype(int)
                mask[low[1]:high[1], low[0]:high[0]] = 0
        self.features = cv2.goodFeaturesToTrack(gray, 100, .015, 8, mask=mask)
        self.previous = gray
        denormalize = np.diag([width, height, 1])
        return np.linalg.inv(denormalize) @ np.linalg.inv(self.accumulated) @ denormalize, cut


def cache_key(info, start, end, settings):
    stamp = info.path.stat()
    identity = [str(info.path), stamp.st_size, stamp.st_mtime_ns, start, end,
                asdict(settings), MODELS[settings.model], "mediapipe-0.10.32-association-v3"]
    return sha256(json.dumps(identity, sort_keys=True).encode()).hexdigest()


def capture(info, start, end, settings, progress=lambda *_: None, check_cancel=lambda: None,
            backend_factory=MediaPipeBackend, use_cache=True):
    if not (0 <= start < end <= info.duration + 1e-6):
        raise ValueError("Choose a valid video trim range.")
    use_cache = use_cache and backend_factory is MediaPipeBackend
    cache = CACHE / "poses" / (cache_key(info, start, end, settings) + ".npz")
    if use_cache and cache.is_file():
        try:
            with np.load(cache, allow_pickle=False) as data:
                track = PoseTrack(data["times"], data["image"], data["world"], data["confidence"],
                                  data["camera"], data["cuts"], str(data["device"]), str(data["notice"]))
            progress(.8, f"Pose cache · {track.device}")
            return track
        except (ValueError, OSError, KeyError):
            pass
    backend = backend_factory(settings)
    tracker = SubjectTracker(settings.anchor)
    camera = CameraTracker()
    empty = Detection(np.full((33, 2), np.nan), np.full((33, 3), np.nan), np.zeros(33))
    times, images, worlds, confidence, transforms, cuts = [], [], [], [], [], []
    previous_ms = -1
    began = monotonic()
    notice = getattr(backend, "notice", "")
    if notice:
        progress(0., notice)
    try:
        for timestamp, rgb in frames(info, start, end, settings.fps, settings.max_size, check_cancel):
            milliseconds = max(previous_ms + 1, round(timestamp * 1000))
            candidates = backend.detect(rgb, milliseconds)
            transform, cut = camera.update(rgb, candidates)
            if cut:
                tracker = SubjectTracker(settings.anchor)
            point = tracker.select(candidates, rgb) or empty
            times.append(timestamp)
            images.append(point.image)
            worlds.append(point.world)
            confidence.append(point.confidence)
            transforms.append(transform)
            cuts.append(cut)
            previous_ms = milliseconds
            if len(times) % 4 == 1:
                fraction = max(0., min(1., (timestamp-start) / (end-start)))
                eta = f" · {round((monotonic()-began) * (1/fraction-1))} s left" if fraction > .03 else ""
                progress(.8 * fraction, f"Tracking pose · {backend.device}{eta}")
    finally:
        backend.close()
    if len(times) < 2 or np.count_nonzero(np.mean(confidence, axis=1) > .25) < 2:
        raise ValueError("No usable body track. Select a visible subject and include at least two frames.")
    track = PoseTrack(np.array(times), np.asarray(images, dtype=np.float32), np.asarray(worlds, dtype=np.float32),
                      np.asarray(confidence, dtype=np.float32), np.asarray(transforms), np.array(cuts), backend.device, notice)
    if use_cache:
        cache.parent.mkdir(parents=True, exist_ok=True)
        with NamedTemporaryFile(dir=cache.parent, suffix=".npz", delete=False) as stream:
            temporary = stream.name
        try:
            np.savez_compressed(temporary, **vars(track))
            Path(temporary).replace(cache)
        finally:
            Path(temporary).unlink(missing_ok=True)
    return track
