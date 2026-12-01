"""Legacy moves JSON and native Emotecraft via the released Java serializers."""

import json
import os
from pathlib import Path
import subprocess
from tempfile import TemporaryDirectory

import numpy as np
from scipy.spatial.transform import Rotation, Slerp

from .bootstrap import JAVA_DIR
from .rig import BODY, BONES, BEND_PIVOT, TPS, Clip, euler_track, nearest_xyz, xyz_angles

BODY_ROTATION_SIGNS = [-1, -1, 1]
BODY_POSITION_SIGNS = [-1, 1, 1]
PART_POSITION_SIGNS = [1, -1, 1]
LEGACY_POSITIONS = {"left_arm": [5, 2, 0], "right_arm": [-5, 2, 0],
                    "left_leg": [1.9, 12, .1], "right_leg": [-1.9, 12, .1]}


def bridge(command, *paths):
    config = JAVA_DIR / "executable.txt"
    if not config.exists():
        raise RuntimeError("Run setup.bat to install the official Emotecraft export bridge.")
    classpath = os.pathsep.join(map(str, [JAVA_DIR / "classes", JAVA_DIR / "lib" / "*"]))
    call = subprocess.run([config.read_text(encoding="utf-8"), "-Dstdout.encoding=UTF-8",
                           "-cp", classpath, "Bridge", command, *map(str, paths)],
                          capture_output=True, encoding="utf-8", errors="replace", timeout=180,
                          creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
    if call.returncode:
        raise ValueError(f"Official Emotecraft reader rejected the file.\n{call.stderr.strip()}")
    return json.loads(call.stdout.strip().splitlines()[-1])


def reduce_keys(ticks, euler, rotations, positions, bends, scales, tolerance):
    """Bound error under PAL's actual piecewise-linear Euler interpolation."""
    keep = {0, len(ticks) - 1}
    intervals = [(0, len(ticks) - 1)]
    while intervals:
        start, end = intervals.pop()
        if end <= start + 1:
            continue
        interior = slice(start + 1, end)
        alpha = (ticks[interior] - ticks[start]) / (ticks[end] - ticks[start])

        def interpolate(values):
            weight = alpha.reshape((-1,) + (1,) * (values.ndim - 1))
            return values[start] + (values[end] - values[start]) * weight

        candidate = Rotation.from_euler("xyz", interpolate(euler).reshape(-1, 3))
        expected = Rotation.from_quat(rotations[interior].reshape(-1, 4))
        angular_error = (candidate.inv() * expected).magnitude().reshape(-1, len(BONES)).max(axis=1)
        position_error = np.linalg.norm(interpolate(positions) - positions[interior], axis=-1).max(axis=1)
        bend_error = np.abs(interpolate(bends) - bends[interior]).max(axis=1)
        scale_error = np.abs(interpolate(scales) - scales[interior]).max(axis=(1, 2))
        error = np.maximum.reduce([angular_error, bend_error, position_error / 12, scale_error])
        worst = int(np.argmax(error))
        if error[worst] > tolerance:
            split = start + worst + 1
            keep.add(split)
            intervals.extend([(start, split), (split, end)])
    return sorted(keep)


def refine_rotation_keys(ticks, euler, sample_ticks, rotations, *channels):
    """Insert sub-tick keys where PAL's Euler interpolation strays from the sampled motion."""
    tolerance = np.deg2rad(2)
    source = [Slerp(sample_ticks, Rotation.from_quat(rotations[:, bone])) for bone in range(len(BONES))]

    def expected(times):
        quaternions = np.stack([track(times).as_quat() for track in source], axis=1)
        return Rotation.from_quat(quaternions.reshape(-1, 4))

    for _ in range(5):
        tick_span = np.diff(ticks)
        euler_span = np.diff(euler, axis=0)
        split = np.zeros(len(ticks) - 1, dtype=bool)
        for fraction in (.25, .5, .75):
            linear = euler[:-1] + fraction * euler_span
            actual = Rotation.from_euler("xyz", linear.reshape(-1, 3))
            reference = expected(ticks[:-1] + fraction * tick_span)
            error = (actual.inv() * reference).magnitude().reshape(-1, len(BONES))
            split |= (error > tolerance).any(axis=1)
        indices = np.flatnonzero(split)
        if not len(indices):
            break
        middle_ticks = ticks[indices] + tick_span[indices] / 2
        angles = xyz_angles(expected(middle_ticks)).reshape(-1, len(BONES), 3)
        middle = nearest_xyz(angles, (euler[indices] + euler[indices + 1]) / 2)
        euler = np.insert(euler, indices + 1, middle, axis=0)
        ticks = np.insert(ticks, indices + 1, middle_ticks)
        channels = tuple(np.insert(data, indices + 1, (data[indices] + data[indices + 1]) / 2, axis=0)
                         for data in channels)
    return ticks, euler, *channels


def animation_json(clip, name, *, step=1, tolerance=.5, speed=1., loop=False, blend=0.):
    if not 0.05 <= speed <= 8 or not 1 <= step <= 20 or not 0 <= blend <= 2 or not 0 <= tolerance <= 45:
        raise ValueError("Invalid export speed, sampling, transition or tolerance.")
    if step != int(step):
        raise ValueError("Tick step must be an integer.")
    end = max(1, int(np.floor(clip.duration * TPS / speed + .5)))
    ticks = np.r_[np.arange(0, end, int(step)), end]
    times = np.minimum(ticks * speed / TPS, clip.duration)
    times[-1] = clip.duration
    rotations, positions, bends, scales = clip.resample(times)
    transition_ticks = int(np.ceil(blend * TPS)) if blend else 0
    loop_start = min(end - 1, max(0, round(clip.return_time * TPS / speed))) if loop else 0
    if loop and transition_ticks:
        add = np.arange(1, transition_ticks + 1)
        fraction = add / transition_ticks
        target_rotations, target_positions, target_bends, target_scales = clip.sample(loop_start * speed / TPS)
        tail = np.stack([Slerp([0, 1], Rotation.from_quat([rotations[-1, i], target_rotations[i]]))(fraction).as_quat()
                         for i in range(len(BONES))], axis=1)
        rotations = np.concatenate([rotations, tail])
        positions = np.concatenate([positions, positions[-1] + fraction[:, None, None] * (target_positions - positions[-1])])
        scales = np.concatenate([scales, scales[-1] + fraction[:, None, None] * (target_scales - scales[-1])])
        bends = np.concatenate([bends, bends[-1] + fraction[:, None] * (target_bends - bends[-1])])
        ticks = np.r_[ticks, end + add]
        end += transition_ticks
    euler = np.stack([euler_track(rotations[:, bone]) for bone in range(len(BONES))], axis=1)
    retained = reduce_keys(ticks, euler, rotations, positions, bends, scales, np.deg2rad(tolerance)) if tolerance else slice(None)
    ticks, euler, positions, bends, scales = refine_rotation_keys(
        ticks[retained].astype(float), euler[retained], ticks, rotations,
        positions[retained], bends[retained], scales[retained])
    begin_tick = 0 if loop else transition_ticks
    moves = []
    angular = ("pitch", "yaw", "roll")
    coords = ("x", "y", "z")
    for index, time in enumerate(ticks):
        tick = float(time + begin_tick)
        move = {"tick": int(tick) if tick.is_integer() else tick, "easing": "linear"}
        for bone, name_key in enumerate(BONES):
            # The v3 JSON loader and the body render hook apply opposite signs.
            location = positions[index, bone] / 16 if bone == BODY else positions[index, bone] + LEGACY_POSITIONS.get(name_key, 0)
            value = dict(zip(coords, location.tolist()))
            value.update(zip(angular, euler[index, bone].tolist()))
            if bone in BEND_PIVOT:
                value["bend"] = float(bends[index, bone])
            if not np.allclose(scales[:, bone], 1):
                value.update(zip(("scaleX", "scaleY", "scaleZ"), scales[index, bone].tolist()))
            move[name_key] = value
        moves.append(move)
    end_tick = end + begin_tick
    return {"name": name, "author": "fn2mc", "version": 3, "emote": {
        "degrees": False, "easeBeforeKeyframe": True, "beginTick": begin_tick,
        "endTick": end_tick, "stopTick": end_tick + max(1, transition_ticks),
        "isLoop": bool(loop), "returnTick": loop_start + 1, "moves": moves,
    }}


def export(clip, target, **settings):
    target = Path(target).resolve()
    suffix = target.suffix.lower()
    if suffix not in {".emotecraft", ".json"}:
        raise ValueError("Use an .emotecraft or .json extension.")
    with TemporaryDirectory(dir=target.parent) as work:
        source = Path(work) / "animation.json"
        document = animation_json(clip, target.stem, **settings)
        source.write_text(json.dumps(document, ensure_ascii=False, allow_nan=False, separators=(",", ":")), encoding="utf-8")
        result = source
        if suffix == ".emotecraft":
            result = Path(work) / "animation.emotecraft"
            metadata = bridge("native", source, result)
        else:
            metadata = bridge("inspect", source)
        if not set(BONES).issubset(metadata["bones"]):
            raise ValueError("The official reader returned an incomplete skeleton.")
        result.replace(target)
    return metadata


def import_clip(path, subdivision=4):
    with TemporaryDirectory() as work:
        samples = Path(work) / "samples.bin"
        metadata = bridge("sample", Path(path).resolve(), samples, subdivision)
        raw = samples.read_bytes()
    count = int.from_bytes(raw[:4], "big")
    data = np.frombuffer(raw[4:], dtype=">f4").astype(float).reshape(count, len(BONES), 10)
    angles = data[:, :, :3]
    angles[:, BODY] *= BODY_ROTATION_SIGNS
    positions = data[:, :, 3:6]
    positions[:, BODY] *= BODY_POSITION_SIGNS
    positions[:, 1:] *= PART_POSITION_SIGNS
    times = np.arange(count) / (TPS * subdivision)
    if times[-2] < metadata["ticks"] / TPS < times[-1]:
        times[-1] = metadata["ticks"] / TPS
    rotations = Rotation.from_euler("xyz", angles.reshape(-1, 3)).as_quat().reshape(count, len(BONES), 4)
    clip = Clip(times, rotations, positions.copy(), data[:, :, 9].copy(), data[:, :, 6:9].copy(),
                return_time=metadata["returnTick"] / TPS, loop=metadata["loop"])
    return clip, metadata
