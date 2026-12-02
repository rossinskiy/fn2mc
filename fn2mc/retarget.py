"""Anatomical frames, Minecraft retargeting and planted-foot constraints."""

from dataclasses import dataclass

import numpy as np
from scipy.spatial.transform import Rotation

from .capture import (LEFT_EAR, RIGHT_EAR, LEFT_EYE, RIGHT_EYE, NOSE,
                      LA, RA, LH, RH, LK, RK, LS, RS, LE, RE, LW, RW,
                      LHEEL, RHEEL, LTOE, RTOE)
from .reconstruct import (MAX_INTERPOLATION_GAP, align_image_plane, estimate_roots,
                          reconstruct_landmarks, repair_arm_landmarks, unit)
from .rig import (BONES, BODY, TORSO, HEAD, LEFT_ARM, RIGHT_ARM, LEFT_LEG, RIGHT_LEG,
                  PIVOTS, BEND_PIVOT, DOWN, LEFT, FORWARD, NEUTRAL, Clip)

CHAINS = ((LEFT_ARM, LS, LE, LW), (RIGHT_ARM, RS, RE, RW),
          (LEFT_LEG, LH, LK, LA), (RIGHT_LEG, RH, RK, RA))
LEGS = (LEFT_LEG, RIGHT_LEG)
UPPER_BODY = [HEAD, LEFT_ARM, RIGHT_ARM]
WAIST = PIVOTS[BODY] - PIVOTS[TORSO]
TORSO_HINGE = DOWN * BEND_PIVOT[TORSO]
CHEST_OFFSETS = PIVOTS[UPPER_BODY] - (PIVOTS[TORSO] + TORSO_HINGE)
BACK = -FORWARD


@dataclass(frozen=True)
class MotionSettings:
    position_smoothing: float = .48
    rotation_smoothing: float = .35
    constraints: bool = True
    foot_lock: bool = True
    root_motion: bool = True
    ground: bool = True
    elbows: bool = True
    knees: bool = True
    intensity: float = 1.
    camera_stabilization: bool = True


def torso_frame(lateral, downward, fallback):
    x = unit(lateral, fallback.apply(LEFT))
    y = unit(downward - x * np.dot(downward, x), fallback.apply(DOWN))
    z = unit(np.cross(x, y), fallback.apply(BACK))
    return Rotation.from_matrix(np.column_stack([x, np.cross(z, x), z]))


def stabilize_lateral_axis(times, lateral, cuts):
    """Interpolate short reversals bracketed by consistent torso directions."""
    result = lateral.copy()
    directions = lateral / np.maximum(np.linalg.norm(lateral, axis=1, keepdims=True), 1e-8)
    segments = np.cumsum(cuts)
    for span in range(2, min(len(times), 7)):
        left, right = directions[:-span], directions[span:]
        reference = left + right
        interval = times[span:] - times[:-span]
        reversal = ((interval <= .14) & (segments[:-span] == segments[span:])
                    & (np.sum(left * right, axis=1) > .65))
        for offset in range(1, span):
            reversal &= np.sum(directions[offset:offset + len(left)] * reference, axis=1) < 0
        start = np.flatnonzero(reversal)
        for offset in range(1, span):
            weight = (times[start + offset] - times[start]) / interval[start]
            result[start + offset] = lateral[start] + weight[:, None] * (lateral[start + span] - lateral[start])
    return result


def limb_frame(direction, bend_toward, previous):
    y = unit(direction, previous.apply(DOWN))
    reference = bend_toward - y * np.dot(bend_toward, y)
    if np.linalg.norm(reference) < 1e-6:
        x = previous.apply(LEFT)
        reference = np.cross(x, y)
        if np.linalg.norm(reference) < 1e-6:
            reference = np.cross(BACK if abs(y[0]) > .9 else LEFT, y)
    z = unit(reference, BACK)
    x = unit(np.cross(y, z), LEFT)
    return Rotation.from_matrix(np.column_stack([x, y, np.cross(x, y)]))


def rotate_toward(current, desired, amount):
    return current * Rotation.from_rotvec((current.inv() * desired).as_rotvec() * amount)


def transport(previous, upper):
    prior = previous.apply(DOWN)
    axis = np.cross(prior, upper)
    alignment = np.clip(np.dot(prior, upper), -1, 1)
    angle = np.arctan2(np.linalg.norm(axis), alignment)
    return Rotation.from_rotvec(unit(axis, previous.apply(LEFT)) * angle) * previous


def smooth_rotation(previous, current, strength, confidence, dt, limit=np.inf):
    change = (previous.inv() * current).magnitude()
    cutoff = (2.5 + 11 * (1 - strength)**2 + .35 * change / max(dt, .005))
    cutoff *= .3 + .7 * confidence
    weight = 1 - np.exp(-2 * np.pi * dt * cutoff) if strength > 0 else 1.
    if change > 1e-8:
        weight = min(weight, limit * dt / change)
    return rotate_toward(previous, current, weight)


def constrain_head(chest, head, enabled):
    relative = chest.inv() * head
    if not enabled:
        return relative
    q = relative.as_quat()
    twist = Rotation.from_quat([0, q[1], 0, q[3]]) if np.hypot(q[1], q[3]) > 1e-6 else Rotation.identity()
    swing = (twist.inv() * relative).as_rotvec()
    yaw = np.clip(twist.as_rotvec()[1], -1.5, 1.5)
    pitch, roll = np.clip(swing[[0, 2]], [-.68, -.38], [.68, .38])
    return Rotation.from_rotvec(DOWN * yaw) * Rotation.from_rotvec([pitch, 0, roll])


def two_bone_ik(start, target, pole, first, second):
    """Solve a fixed-length limb with a knee/elbow plane selected by the pole."""
    line = unit(target - start, DOWN)
    distance = np.clip(np.linalg.norm(target - start), abs(first - second) + .02, first + second - .02)
    along = (first**2 + distance**2 - second**2) / (2 * distance)
    pole_direction = pole - start
    side = pole_direction - line * np.dot(pole_direction, line)
    if np.linalg.norm(side) < 1e-6:
        side = FORWARD - line * np.dot(FORWARD, line)
    if np.linalg.norm(side) < 1e-6:
        side = LEFT - line * np.dot(LEFT, line)
    knee = start + line * along + unit(side, LEFT) * np.sqrt(max(0., first**2 - along**2))
    return knee, start + line * distance


def solve_limb(start, joint, end, previous, rest, upper_confidence, confidence,
               dt, smoothing, sign, limit, constraints=True, previous_bend=0.):
    upper = unit(joint - start, previous.apply(DOWN))
    lower = unit(end - joint, upper)
    visible = np.clip((upper_confidence - .25) / .65, 0., 1.)
    arm = sign < 0
    aimed = smooth_rotation(previous, transport(previous, upper), smoothing * (1 - .55 * visible),
                            upper_confidence, dt, (25. if arm else 22.) if constraints else np.inf)
    direction = aimed.apply(DOWN)
    bend = np.arccos(np.clip(np.dot(upper, lower), -1., 1.))
    # A bent limb exposes its hinge plane. Follow that plane quickly while
    # keeping axial roll stable when it is straight or partly hidden.
    plane = np.clip((np.sin(bend) - .07) / .40, 0., 1.)
    reliable = np.clip((confidence - .30) / .60, 0., 1.)
    relaxed = limb_frame(direction, rest.apply(BACK), aimed)
    reference = rotate_toward(aimed, relaxed, min(.12, dt * 3) * (1 - plane * reliable))
    observed = transport(limb_frame(upper, sign * lower, aimed), direction)
    twist = (reference.inv() * observed).as_rotvec()[1]
    if arm:
        # Near extension the same forearm direction can be reached with a
        # reversed hinge sign and a half turn less roll. Keep the chosen
        # sign through a deep bend to avoid sweeping through a straight arm.
        alternate = (twist + 2 * np.pi) % (2 * np.pi) - np.pi
        if previous_bend > 0:
            sign, twist, alternate = 1, alternate, twist
        if abs(previous_bend) < .48 and reliable > .35 and abs(alternate) + .6 < abs(twist):
            sign, twist = -sign, alternate
    step = twist * (1 - np.exp(-dt * (32 + 42 * reliable))) * plane * reliable
    if constraints:
        deep_knee_bend = np.clip((np.sin(bend) - .65) / .35, 0., 1.)
        twist_speed = 10 + 8 * plane if arm else 12 + 78 * deep_knee_bend**2
        step = np.clip(step, -twist_speed * dt, twist_speed * dt)
    return reference * Rotation.from_rotvec(DOWN * step), sign * min(bend, limit)


def endpoint(rotation, bend, lengths):
    return rotation.apply(DOWN * lengths[0] + Rotation.from_rotvec(LEFT * bend).apply(DOWN * lengths[1]))


def foot_bottom(rotation, bend, ankle):
    distal = rotation * Rotation.from_rotvec(LEFT * bend)
    return ankle[1] + 2 * (abs(distal.as_matrix()[1, 0]) + abs(distal.as_matrix()[1, 2]))


def contact_mask(times, world, root_estimate, conf, cuts):
    feet = world[:, [LHEEL, RHEEL, LTOE, RTOE], :] + root_estimate[:, None, :]
    feet = (feet[:, :2] + feet[:, 2:]) / 2
    velocity = np.vstack([np.zeros((1, 2)), np.linalg.norm(np.diff(feet, axis=0), axis=-1) / np.diff(times)[:, None]])
    if len(times) > 2:
        velocity[1:-1] = np.median(np.array([velocity[:-2], velocity[1:-1], velocity[2:]]), axis=0)
    height = feet[:, :, 1]
    # Source coordinates increase downward. The lowest reliable samples define floor candidates.
    floor = np.quantile(height, .83)
    strong = (height >= floor - .10) & (velocity < .64) & (conf[:, [LA, RA]] > .48)
    strong[cuts] = False
    contacts = strong.copy()
    for index in range(1, len(times) - 1):
        if not cuts[index] and not cuts[index + 1]:
            contacts[index] = strong[index] & (strong[index - 1] | strong[index + 1])
            contacts[index] |= strong[index - 1] & strong[index + 1] & (velocity[index] < 1.1)
    return contacts


def observed_foot_clearance(track, aspect, stabilize):
    """Estimate the lowest sole's clearance from the local floor in the source."""
    image = track.image
    if stabilize:
        homogeneous = np.concatenate([image, np.ones_like(image[:, :, :1])], axis=-1)
        image = np.einsum("tij,tnj->tni", track.camera, homogeneous)[:, :, :2]
    shoes = [[LHEEL, LTOE], [RHEEL, RTOE]]
    sole_y = image[:, shoes, 1]
    in_frame = ((track.image[:, shoes] >= 0.) & (track.image[:, shoes] <= 1.)).all(axis=-1)
    reliable = (track.confidence[:, shoes] > .60) & in_frame & np.isfinite(sole_y)
    lowest = np.where(reliable, sole_y, -np.inf).max(axis=(1, 2))
    both_visible = reliable.any(axis=2).all(axis=1)
    torso = (image[:, LS] + image[:, RS] - image[:, LH] - image[:, RH]) / 2
    torso_size = np.linalg.norm(torso * [aspect, 1.], axis=1)
    clearance = np.full(len(image), np.nan)
    segments = np.r_[0, np.flatnonzero(track.cuts[1:]) + 1, len(image)]
    for start, end in zip(segments[:-1], segments[1:]):
        usable = torso_size[start:end]
        usable = usable[np.isfinite(usable) & (usable > .04)]
        floor_samples = np.flatnonzero(both_visible[start:end]) + start
        if not len(usable) or len(floor_samples) < 4:
            continue
        pixels = 10 / np.median(usable)
        support_times = track.times[floor_samples]
        for index in range(start, end):
            if not np.isfinite(lowest[index]):
                continue
            left, right = np.searchsorted(support_times, track.times[index] + [-.65, .65])
            if right - left < 4:
                continue
            floor = np.quantile(lowest[floor_samples[left:right]], .76)
            gap = np.clip((floor - lowest[index]) * pixels - .55, 0., 36.)
            if both_visible[index] or gap == 0:
                clearance[index] = gap
    return clearance


def retarget(track, aspect, settings=MotionSettings(), check_cancel=lambda: None):
    if settings.constraints:
        track = repair_arm_landmarks(track, aspect)
    world, conf, warnings = reconstruct_landmarks(track, settings.position_smoothing)
    count = len(world)
    times = track.times - track.times[0]
    root_estimate = estimate_roots(track, world, conf, aspect, settings.position_smoothing,
                                   settings.camera_stabilization)
    world = align_image_plane(track, world, conf, aspect, settings.position_smoothing)
    hips = stabilize_lateral_axis(times, world[:, LH] - world[:, RH], track.cuts)
    shoulders_axis = stabilize_lateral_axis(times, world[:, LS] - world[:, RS], track.cuts)
    torso_lengths = np.linalg.norm((world[:, LS] + world[:, RS] - world[:, LH] - world[:, RH]) / 2, axis=1)
    scale = 10 / max(.2, np.median(torso_lengths))
    positions = np.zeros((count, len(BONES), 3))
    if settings.root_motion:
        positions[:, BODY] = np.clip(root_estimate * scale, [-64, -36, -64], [64, 36, 64]) * settings.intensity
    quaternions = np.tile(NEUTRAL, (count, len(BONES), 1))
    bends = np.zeros((count, len(BONES)))
    last = [Rotation.identity() for _ in BONES]
    last_bend = np.zeros(len(BONES))
    last_upper_seen = np.full(len(BONES), -np.inf)
    last_distal_seen = last_upper_seen.copy()
    previous_chest = Rotation.identity()
    for index, points in enumerate(world):
        check_cancel()
        if track.cuts[index]:
            last = [Rotation.identity() for _ in BONES]
            last_bend[:] = 0
            last_upper_seen[:] = last_distal_seen[:] = -np.inf
        continuous = index > 0 and not track.cuts[index]
        dt = times[index] - times[index - 1] if continuous else .1
        p_left, p_right = points[LH], points[RH]
        s_left, s_right = points[LS], points[RS]
        pelvis, shoulders = (p_left + p_right) / 2, (s_left + s_right) / 2
        hip_lateral = hips[index]
        shoulder_lateral = shoulders_axis[index]
        if min(conf[index, LH], conf[index, RH]) < .38:
            hip_lateral = shoulder_lateral
        lower_down = unit(.65 * DOWN + .35 * unit(pelvis - shoulders, DOWN), DOWN)
        root = torso_frame(hip_lateral, lower_down, last[BODY])
        chest = torso_frame(shoulder_lateral, pelvis - shoulders, root)
        head_lateral = points[LEFT_EAR] - points[RIGHT_EAR]
        eye_line = points[LEFT_EYE, :2] - points[RIGHT_EYE, :2]
        eye_confidence = conf[index, [LEFT_EYE, RIGHT_EYE]].min()
        if np.linalg.norm(eye_line) > .025 and eye_confidence > .6:
            visible_roll = unit(eye_line, [1., 0.]) * np.linalg.norm(head_lateral[:2])
            head_lateral[:2] += np.clip((eye_confidence - .6) / .3, 0., 1.) * (visible_roll - head_lateral[:2])
        # Ear-to-eye geometry adds pitch evidence without substituting screen-space depth.
        face = (points[LEFT_EYE] + points[RIGHT_EYE]) / 2
        ears = (points[LEFT_EAR] + points[RIGHT_EAR]) / 2
        x = unit(head_lateral, chest.apply(LEFT))
        face_forward = .65 * (face - ears) + .35 * (points[NOSE] - ears)
        z = unit(-face_forward + x * np.dot(face_forward, x), chest.apply(BACK))
        head = torso_frame(x, np.cross(z, x), chest)
        # Neutral eye/nose projection is slightly above the middle of the ears.
        head = head * Rotation.from_rotvec(-.12 * LEFT)
        relative_head = constrain_head(chest, head, settings.constraints)
        face_conf = min(conf[index, LEFT_EAR], conf[index, RIGHT_EAR], conf[index, NOSE])
        head = chest * Rotation.from_rotvec(relative_head.as_rotvec() * np.clip(face_conf * 1.6, 0, 1))

        torso_speed = 16. if settings.constraints and continuous else np.inf
        root = smooth_rotation(last[BODY], root, settings.rotation_smoothing, conf[index, [LH, RH]].mean(),
                               dt, torso_speed)
        chest = smooth_rotation(last[TORSO], chest, settings.rotation_smoothing, conf[index, [LS, RS]].mean(),
                                dt, torso_speed)
        head = smooth_rotation(last[HEAD], head, settings.rotation_smoothing, face_conf, dt)
        previous_root = last[BODY]
        last[BODY], last[TORSO], last[HEAD] = root, chest, head
        if settings.intensity != 1.:
            # Root yaw is preserved through complete spins, including the quaternion branch cut.
            head_local = chest.inv() * head
            chest = root * Rotation.from_rotvec((root.inv() * chest).as_rotvec() * settings.intensity)
            head = chest * Rotation.from_rotvec(head_local.as_rotvec() * settings.intensity)
        torso_local = root.inv() * chest
        flexion = np.clip(torso_local.as_rotvec()[0] * .65, -.65, .65)
        torso_base = torso_local * Rotation.from_rotvec(-LEFT * flexion)
        bends[index, TORSO] = flexion
        quaternions[index, [BODY, TORSO, HEAD]] = np.array([root.as_quat(), torso_base.as_quat(), (root.inv() * head).as_quat()])

        # Minecraft's torso rotates at the neck. Offset the rotation so its
        # lower edge stays centered on the pelvis shared with the thighs.
        positions[index, TORSO] = WAIST - torso_base.apply(WAIST)
        hinge = PIVOTS[TORSO] + positions[index, TORSO] + torso_base.apply(TORSO_HINGE)
        positions[index, UPPER_BODY] = hinge + torso_local.apply(CHEST_OFFSETS) - PIVOTS[UPPER_BODY]

        for bone, a, b, c in CHAINS:
            arm = bone in (LEFT_ARM, RIGHT_ARM)
            rest = chest if arm else root
            limit = np.deg2rad(150 if arm else 138) if settings.constraints else np.pi - .01
            upper_score = np.min(conf[index, [a, b]])
            score = min(upper_score, conf[index, c])
            prior = last[bone] if continuous else rest
            start, joint, end = points[[a, b, c]]
            # Preserve the upper and lower segment directions. Fitting the
            # wrist to the Minecraft arm's 4:6 ratio would move the elbow.
            orientation, bend = solve_limb(start, joint, end, prior, rest, upper_score, score, dt,
                                           settings.rotation_smoothing, -1 if arm else 1, limit,
                                           settings.constraints and continuous, last_bend[bone])
            if arm and not settings.elbows or not arm and not settings.knees:
                orientation = limb_frame(points[c] - points[a], orientation.apply(BACK), prior)
                rate_limit = (16. if arm else 10.) if settings.constraints else np.inf
                orientation = smooth_rotation(prior, orientation, settings.rotation_smoothing, score, dt, rate_limit)
                bend = 0.
                upper_score = score
            if upper_score >= .32:
                last_upper_seen[bone] = times[index]
            elif upper_score == 0:
                if continuous:
                    previous_rest = previous_chest if arm else previous_root
                    orientation = rest * previous_rest.inv() * prior
                else:
                    orientation = rest
                if times[index] - last_upper_seen[bone] > MAX_INTERPOLATION_GAP:
                    orientation = rotate_toward(orientation, rest, 1 - np.exp(-5 * dt))
            if score >= .32:
                last_distal_seen[bone] = times[index]
            elif score == 0:
                bend = last_bend[bone]
                if times[index] - last_distal_seen[bone] > MAX_INTERPOLATION_GAP:
                    bend *= np.exp(-5 * dt)
            if continuous and settings.constraints:
                previous_bend = last_bend[bone]
                bend_step = dt * (4 + 42 * np.clip((score - .35) / .55, 0., 1.))
                bend = previous_bend + np.clip(bend - previous_bend, -bend_step, bend_step)
            last[bone] = orientation
            last_bend[bone] = bend
            relative = root.inv() * orientation
            if settings.intensity != 1:
                baseline = root.inv() * rest
                delta = baseline.inv() * relative
                relative = baseline * Rotation.from_rotvec(delta.as_rotvec() * settings.intensity)
            quaternions[index, bone] = relative.as_quat()
            bends[index, bone] = np.clip(bend * settings.intensity, -limit, limit)
        previous_chest = chest

    if settings.ground or settings.foot_lock:
        contacts = contact_mask(times, world, root_estimate if settings.root_motion else np.zeros_like(root_estimate), conf, track.cuts)
        clearance = observed_foot_clearance(track, aspect, settings.camera_stabilization)
        contacts[clearance > .3] = False
        correct_feet(quaternions, positions, bends, contacts, clearance, track.cuts, settings, check_cancel)
    return Clip(times, quaternions, positions, bends, warnings=warnings)


def correct_feet(quaternions, positions, bends, contacts, clearance, cuts, settings, check_cancel):
    anchors = [None, None]
    bone_to_root = PIVOTS[list(LEGS)] - PIVOTS[BODY]
    lengths = (6., 6.)
    floor = PIVOTS[BODY, 1] + sum(lengths)
    floor_offset = 0.
    blend = contacts.astype(float)
    padded = np.pad(contacts, ((2, 2), (0, 0)), constant_values=False)
    for distance in (1, 2):
        left = padded[2-distance:2-distance+len(contacts)]
        right = padded[2+distance:2+distance+len(contacts)]
        blend = np.minimum(blend, np.where(left & right, 1, distance / 3))
    for index in range(len(positions)):
        check_cancel()
        if cuts[index]:
            anchors = [None, None]
            floor_offset = 0.
        root = Rotation.from_quat(quaternions[index, BODY])
        hip = root.apply(bone_to_root) + PIVOTS[BODY] + positions[index, BODY]
        rotation = [root * Rotation.from_quat(quaternions[index, bone]) for bone in LEGS]
        angles = bends[index, list(LEGS)]
        feet = [joint + endpoint(facing, angle, lengths) for joint, facing, angle in zip(hip, rotation, angles)]
        bottom = [foot_bottom(facing, angle, foot) for facing, angle, foot in zip(rotation, angles, feet)]
        observed = settings.ground and np.isfinite(clearance[index])
        surface = floor - clearance[index] if observed else floor
        if settings.ground:
            if observed:
                correction = surface - max(bottom)
                floor_offset = correction
            else:
                depth = max(bottom) + floor_offset - floor
                if depth > 0:
                    floor_offset -= depth
                elif contacts[index].any():
                    planted = max(h for h, contact in zip(bottom, contacts[index]) if contact)
                    floor_offset += np.clip(floor - (planted + floor_offset), -.35, .35) * .3
                else:
                    floor_offset *= .94
                correction = min(floor_offset, floor - max(bottom))
            positions[index, BODY, 1] += correction
            hip[:, 1] += correction
            for foot in feet:
                foot[1] += correction
        if not (settings.foot_lock and settings.knees):
            continue
        for side, bone in enumerate(LEGS):
            if not contacts[index, side]:
                anchors[side] = None
                continue
            if anchors[side] is None:
                anchors[side] = feet[side].copy()
                if settings.ground:
                    anchors[side][1] = floor - (bottom[side] - (feet[side][1] - correction))
            # Release a plant that has become unreachable instead of stretching a leg.
            if np.linalg.norm(anchors[side] - hip[side]) > 12.5 or np.linalg.norm(anchors[side] - feet[side]) > 3.5:
                anchors[side] = None
                continue
            target = feet[side] + .82 * blend[index, side] * (anchors[side] - feet[side])
            pole_offset = rotation[side].apply(DOWN * lengths[0])
            if settings.constraints:
                # When a planted foot crosses the thigh's axis, its new
                # target can put the knee pole on the other side of the leg.
                # Keep the pole in front of the knee's existing hinge.
                reach = unit(target - hip[side], DOWN)
                forward = rotation[side].apply(FORWARD)
                in_plane = forward - reach * np.dot(forward, reach)
                pole_offset += in_plane * max(0., .25 - np.dot(pole_offset, in_plane))
            pole = hip[side] + pole_offset
            knee, ankle = two_bone_ik(hip[side], target, pole, *lengths)
            upper, lower = unit(knee - hip[side], DOWN), unit(ankle - knee, DOWN)
            angle = np.arccos(np.clip(np.dot(upper, lower), -1., 1.))
            aimed = transport(rotation[side], upper)
            measured = limb_frame(upper, lower, aimed)
            certainty = np.clip((np.sin(angle) - .12) / .4, 0., 1.)
            if settings.constraints:
                twist = (aimed.inv() * measured).as_rotvec()[1]
                direction = aimed * Rotation.from_rotvec(DOWN * np.clip(twist * certainty, -.35, .35))
            else:
                direction = measured
            quaternions[index, bone] = (root.inv() * direction).as_quat()
            bends[index, bone] = min(angle, np.deg2rad(138)) if settings.constraints else angle
            if observed:
                refined = hip[side] + endpoint(direction, bends[index, bone], lengths)
                bottom[side] = foot_bottom(direction, bends[index, bone], refined) - correction
        if observed:
            # IK changes the sole height, so re-anchor the final pose as well.
            after_ik = surface - max(bottom) - correction
            positions[index, BODY, 1] += after_ik
            floor_offset += after_ik
