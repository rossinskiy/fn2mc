"""Cache and reuse capture and retargeting independently."""

from dataclasses import asdict
from hashlib import sha256
import json
from pathlib import Path
from tempfile import NamedTemporaryFile

import numpy as np

from .bootstrap import CACHE
from .capture import cache_key, capture
from .retarget import retarget
from .rig import Clip


def process(info, start, end, capture_settings, motion_settings, progress=lambda *_: None,
            check_cancel=lambda: None, track=None):
    if track is None:
        track = capture(info, start, end, capture_settings, progress, check_cancel)
    identity = [cache_key(info, start, end, capture_settings), track.device, asdict(motion_settings), "retarget-v11"]
    digest = sha256(json.dumps(identity, sort_keys=True).encode()).hexdigest()
    cache = CACHE / "motion" / f"{digest}.npz"
    check_cancel()
    if cache.exists():
        try:
            with np.load(cache, allow_pickle=False) as data:
                markers = tuple((float(t), str(text)) for t, text in zip(data["warning_times"], data["warning_text"]))
                clip = Clip(data["times"], data["rotations"], data["positions"], data["bends"], warnings=markers)
            progress(.98, "Loaded retargeted motion from cache.")
            return track, clip
        except (ValueError, OSError, KeyError):
            pass
    progress(.82, "Reconstructing motion and retargeting Minecraft joints…")
    clip = retarget(track, info.width / info.height, motion_settings, check_cancel)
    check_cancel()
    cache.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(dir=cache.parent, suffix=".npz", delete=False) as stream:
        temporary = Path(stream.name)
    try:
        warning_times = [time for time, _ in clip.warnings]
        warning_text = [message for _, message in clip.warnings]
        np.savez_compressed(temporary, times=clip.times, rotations=clip.rotations, positions=clip.positions,
                            bends=clip.bends, warning_times=warning_times, warning_text=warning_text)
        temporary.replace(cache)
    finally:
        temporary.unlink(missing_ok=True)
    return track, clip
