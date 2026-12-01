"""Confidence-aware landmark reconstruction and monocular root estimation."""

import numpy as np

from .capture import CORE, LH, RH, LS, RS, LE, RE, LW, RW, LK, RK, LA, RA

CHAINS = ((LS, LE, LW), (RS, RE, RW), (LH, LK, LA), (RH, RK, RA))
MAX_INTERPOLATION_GAP = .21


def unit(vector, fallback):
    length = np.linalg.norm(vector)
    return vector / length if length > 1e-8 else np.asarray(fallback, dtype=float)


def low_pass(times, values, confidence, strength, speed_gain=2.):
    if strength <= 0:
        return values.copy()
    result = values.copy()
    for sign, edge in ((1, values), (-1, values[::-1])):
        indices = range(1, len(times)) if sign == 1 else range(len(times) - 2, -1, -1)
        filtered = edge[0].copy()
        derivative = np.zeros_like(filtered)
        for index in indices:
            prior = index - sign
            dt = abs(times[index] - times[prior])
            rate = (values[index] - values[prior]) / dt
            derivative += (1 - np.exp(-dt * 2 * np.pi * 2.5)) * (rate - derivative)
            speed = np.linalg.norm(derivative, axis=-1)
            cutoff = (1.4 + 12 * (1 - strength)**2 + speed_gain * speed) * (.2 + .8 * confidence[index])
            weight = 1 - np.exp(-dt * 2 * np.pi * cutoff)
            filtered = filtered + weight[..., None] * (values[index] - filtered)
            result[index] += (filtered - values[index]) / 2
    return result


def reconstruct_landmarks(track, strength):
    times, confidence = track.times, track.confidence.copy()
    data = track.world.astype(float, copy=True)
    valid = (confidence >= .32) & np.isfinite(data).all(axis=-1)
    limb_joints = [LE, RE, LW, RW, LK, RK, LA, RA]
    visible = ((track.image[:, limb_joints] >= 0) & (track.image[:, limb_joints] <= 1)).all(axis=-1)
    valid[:, limb_joints] &= visible
    reliable = valid[:, CORE].sum(axis=1) >= 3
    if reliable.sum() < 2:
        raise ValueError("Torso tracking is too weak to reconstruct motion.")
    problems = {}
    if len(times) > 2:
        previous_dt = times[1:-1] - times[:-2]
        next_dt = times[2:] - times[1:-1]
        balance = (previous_dt / (previous_dt + next_dt))[:, None, None]
        expected = data[:-2] + balance * (data[2:] - data[:-2])
        error = np.linalg.norm(data[1:-1] - expected, axis=-1)
        neighbors = np.linalg.norm(data[2:] - data[:-2], axis=-1)
        spikes = (error > .17 + .65 * neighbors) & valid[:-2] & valid[2:]
        valid[1:-1] &= ~spikes

    for joint in range(data.shape[1]):
        known = np.flatnonzero(valid[:, joint])
        missing = np.flatnonzero(~valid[:, joint])
        if not len(known):
            fallback = {LA: LK, RA: RK, LW: LE, RW: RE}.get(joint)
            data[:, joint] = np.nan_to_num(data[:, fallback if fallback is not None else LH])
            confidence[:, joint] = 0
            continue
        for index in missing:
            slot = np.searchsorted(known, index)
            left = known[max(0, slot - 1)]
            right = known[min(len(known) - 1, slot)]
            gap = times[right] - times[left]
            can_fill = left < index < right and gap <= MAX_INTERPOLATION_GAP and not track.cuts[left+1:right+1].any()
            if can_fill:
                fraction = (times[index] - times[left]) / gap
                data[index, joint] = data[left, joint] + fraction * (data[right, joint] - data[left, joint])
            else:
                data[index, joint] = data[left if slot else right, joint]
            confidence[index, joint] = .25 if can_fill else 0

    essential = [LS, RS, LE, RE, LW, RW, LH, RH, LK, RK, LA, RA]
    low = ~valid[:, essential].all(axis=1)
    marks = np.flatnonzero(np.diff(np.r_[False, low, False].astype(int)))
    for left, end in zip(marks[::2], marks[1::2]):
        gap = times[end - 1] - times[left]
        hard = (~reliable[left:end]).any()
        if hard or gap >= .16:
            label = "Tracking gap: review held joints" if gap > MAX_INTERPOLATION_GAP else "Low-confidence joints"
            problems[left] = label
    for index in np.flatnonzero(track.cuts):
        problems[index] = "Scene cut: review the subject and trim at the cut"
    segments = np.r_[0, np.flatnonzero(track.cuts[1:]) + 1, len(times)]
    for left, right in zip(segments[:-1], segments[1:]):
        data[left:right] = low_pass(times[left:right], data[left:right], confidence[left:right], strength, 3.5)
    for chain in CHAINS:
        for first, second in zip(chain, chain[1:]):
            vectors = data[:, second] - data[:, first]
            lengths = np.linalg.norm(vectors, axis=-1)
            trustworthy = (confidence[:, first] > .5) & (confidence[:, second] > .5) & (lengths > .03)
            if trustworthy.any():
                correction = (np.median(lengths[trustworthy]) / np.maximum(.02, lengths) - 1)[:, None] * vectors
                data[:, second] += correction
                if second != chain[-1]:
                    data[:, chain[-1]] += correction
    return data, confidence, tuple((float(times[index] - times[0]), label) for index, label in sorted(problems.items()))


def align_image_plane(track, points, confidence, aspect, strength):
    """Use reliable image landmarks for the viewing plane and retain metric depth."""
    image = track.image * [aspect, 1.]
    start, end = [LS, LH, LS, RS], [RS, RH, LH, RH]
    screen_lengths = np.linalg.norm(image[:, start] - image[:, end], axis=-1)
    world_lengths = np.linalg.norm(points[:, start, :2] - points[:, end, :2], axis=-1)
    reliable = (np.minimum(confidence[:, start], confidence[:, end]) > .65) & (screen_lengths > .035)
    result = points.copy()
    segments = np.r_[0, np.flatnonzero(track.cuts[1:]) + 1, len(points)]
    for left, right in zip(segments[:-1], segments[1:]):
        part = slice(left, right)
        use = reliable[part]
        if not use.any():
            continue
        scale = np.median(world_lengths[part][use] / screen_lengths[part][use])
        hips = image[part][:, [LH, RH]].mean(axis=1, keepdims=True)
        original = points[part, :, :2]
        centered = (image[part] - hips) * scale + original[:, [LH, RH]].mean(axis=1, keepdims=True)
        scores = confidence[part]
        weight = np.clip((scores - .42) / .38, 0., 1.)
        weight = np.where(np.isfinite(centered).all(axis=-1), weight, 0.)
        observed = np.where(weight[..., None] > 0, centered, original)
        observed = low_pass(track.times[part], observed, scores, strength, 3.5)
        result[part, :, :2] = original + weight[..., None] * (observed - original)
    return result


def estimate_roots(track, points, confidence, aspect, strength, stabilize=True):
    """Fit perspective translation of hip-relative metric landmarks to image data."""
    q = np.c_[track.image.reshape(-1, 2), np.ones(len(points)*33)].reshape(-1, 33, 3)
    if stabilize:
        q = np.einsum("tij,tnj->tni", track.camera, q)
    uv = (q[:, :, :2] / q[:, :, 2:3] - .5) * [aspect / .9, 1 / .9]
    outputs = np.full((len(points), 3), np.nan)
    quality = np.zeros(len(points))
    for index, (world, screen, scores) in enumerate(zip(points, uv, confidence)):
        valid = (scores > .42) & np.isfinite(screen).all(axis=1)
        if valid.sum() < 6:
            continue
        x, y, z = world[valid].T
        u, v = screen[valid].T
        n = len(x)
        a = np.zeros((2 * n, 3))
        a[:n, 0], a[n:, 1], a[:, 2] = 1, 1, -np.r_[u, v]
        b = np.r_[u * z - x, v * z - y]
        weight = np.tile(scores[valid], 2)
        fit = np.zeros(3)
        for _ in range(3):
            fit = np.linalg.lstsq(a * weight[:, None], b * weight, rcond=None)[0]
            weight *= np.minimum(1., .035 / np.maximum(.001, np.abs(a @ fit - b)))
        residual = np.median(np.abs(a @ fit - b))
        if .35 < fit[2] < 40 and residual < .12:
            outputs[index] = fit
            quality[index] = np.clip(1 - residual / .12, .1, 1)

    segments = np.r_[0, np.flatnonzero(track.cuts[1:]) + 1, len(points)]
    for start, end in zip(segments[:-1], segments[1:]):
        times = track.times[start:end]
        roots = outputs[start:end]
        valid = np.isfinite(roots).all(axis=1)
        if not valid.any():
            roots[:] = 0
            continue
        median_depth = np.median(roots[valid, 2])
        good = valid & (roots[:, 2] > median_depth * .55) & (roots[:, 2] < median_depth * 1.8)
        good = good if good.any() else valid
        for axis in range(3):
            roots[:, axis] = np.interp(times, times[good], roots[good, axis])
        roots[:] = low_pass(times, roots, quality[start:end], max(.65, strength), 1.5)
        baseline = roots[np.searchsorted(times, times[0] + .15, side="right") - 1].copy()
        roots[:] -= baseline
    return outputs
