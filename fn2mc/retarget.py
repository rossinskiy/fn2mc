"""Anatomical frames, Minecraft retargeting and planted-foot constraints."""

from dataclasses import dataclass

import numpy as np
from scipy.spatial.transform import Rotation

from .capture import (LEFT_EAR, RIGHT_EAR, LEFT_EYE, RIGHT_EYE, NOSE,
                      LA, RA, LH, RH, LK, RK, LS, RS, LE, RE, LW, RW,
                      LHEEL, RHEEL, LTOE, RTOE)
from .reconstruct import align_image_plane, estimate_roots, reconstruct_landmarks, unit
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


def solve_limb(first, second, last, previous, rest, strength, sign, limit, dt, foot_forward=None):
    upper = unit(second - first, previous.apply(DOWN))
    lower = unit(last - second, upper)
    bend = np.arccos(np.clip(np.dot(upper, lower), -1., 1.))
    swung = transport(previous, upper)
    default = limb_frame(upper, rest.apply(BACK), swung)
    swing = rotate_toward(swung, default, min(.12, dt * 3))
    solution = limb_frame(upper, sign * lower, swing)
    relative = (swing.inv() * solution).as_rotvec()
    # Axial twist is underdetermined as the limb straightens.
    certainty = np.clip((np.sin(bend) - .06) / .34, 0, 1) * strength
    if foot_forward is not None:
        foot = foot_forward - upper * np.dot(foot_forward, upper)
        backwards = np.dot(unit(foot, rest.apply(FORWARD)), solution.apply(BACK))
        certainty *= 1 - .8 * np.clip(backwards, 0, 1)
    # Use the measured swing immediately. Update twist more conservatively because
    # a noisy elbow or knee plane can otherwise rotate the visible cuboid a half-turn.
    twist_limit = dt * (9 if sign < 0 else 7)
    local_twist = np.clip(relative[1], -twist_limit, twist_limit)
    orientation = swing * Rotation.from_rotvec(DOWN * local_twist * certainty)
    return orientation, sign * min(bend, limit)


def solve_arm(start, elbow, wrist, previous, chest, confidence, dt, smoothing, constraints):
    upper = unit(elbow - start, previous.apply(DOWN))
    lower = unit(wrist - elbow, upper)
    aimed = smooth_rotation(previous, transport(previous, upper), smoothing, confidence, dt,
                            14. if constraints else np.inf)
    direction = aimed.apply(DOWN)
    bend = np.arccos(np.clip(np.dot(upper, lower), -1., 1.))
    relaxed = limb_frame(direction, chest.apply(BACK), aimed)
    reference = rotate_toward(aimed, relaxed, min(.1, dt * 2.5))
    measured = transport(limb_frame(upper, -lower, previous), direction)
    twist = (reference.inv() * measured).as_rotvec()[1]
    # Track upper arm swing separately from roll so a fast change in elbow
    # plane does not hold the whole arm back. Roll is ambiguous when straight.
    certainty = np.clip((np.sin(bend) - .08) / .32, 0., 1.) * confidence
    twist = np.clip(twist, -dt*19, dt*19) * certainty
    orientation = reference * Rotation.from_rotvec(DOWN * twist)
    return orientation, -min(bend, np.deg2rad(150) if constraints else np.pi - .01)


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
    reliable = (track.confidence[:, shoes] > .60) & np.isfinite(sole_y)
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
    world, conf, warnings = reconstruct_landmarks(track, settings.position_smoothing)
    count = len(world)
    times = track.times - track.times[0]
    root_estimate = estimate_roots(track, world, conf, aspect, settings.position_smoothing,
                                   settings.camera_stabilization)
    world = align_image_plane(track, world, conf, aspect, settings.position_smoothing)
    torso_lengths = np.linalg.norm((world[:, LS] + world[:, RS] - world[:, LH] - world[:, RH]) / 2, axis=1)
    scale = 10 / max(.2, np.median(torso_lengths))
    positions = np.zeros((count, len(BONES), 3))
    if settings.root_motion:
        positions[:, BODY] = np.clip(root_estimate * scale, [-64, -36, -64], [64, 36, 64]) * settings.intensity
    quaternions = np.tile(NEUTRAL, (count, len(BONES), 1))
    bends = np.zeros((count, len(BONES)))
    last = [Rotation.identity() for _ in BONES]
    last_bend = np.zeros(len(BONES))
    for index, points in enumerate(world):
        check_cancel()
        if track.cuts[index]:
            last = [Rotation.identity() for _ in BONES]
            last_bend[:] = 0
        dt = times[index] - times[index - 1] if index and not track.cuts[index] else .1
        p_left, p_right = points[LH], points[RH]
        s_left, s_right = points[LS], points[RS]
        pelvis, shoulders = (p_left + p_right) / 2, (s_left + s_right) / 2
        hip_lateral = p_left - p_right
        shoulder_lateral = s_left - s_right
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

        root = smooth_rotation(last[BODY], root, settings.rotation_smoothing, conf[index, [LH, RH]].mean(), dt)
        chest = smooth_rotation(last[TORSO], chest, settings.rotation_smoothing, conf[index, [LS, RS]].mean(), dt)
        head = smooth_rotation(last[HEAD], head, settings.rotation_smoothing, face_conf, dt)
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
            score = np.min(conf[index, [a, b, c]])
            prior = last[bone] if index and not track.cuts[index] else rest
            start, joint, end = points[[a, b, c]]
            foot_forward = None
            if arm and settings.elbows and score > .45:
                reach = np.linalg.norm(end - start)
                source_length = np.linalg.norm(joint - start) + np.linalg.norm(end - joint)
                if source_length > .1 and reach / source_length < .98:
                    target = start + (end - start) * (10 / source_length)
                    joint, end = two_bone_ik(start, target, joint, 4, 6)
            if not arm and settings.constraints:
                heel, toe = (LHEEL, LTOE) if bone == LEFT_LEG else (RHEEL, RTOE)
                if min(conf[index, heel], conf[index, toe]) > .5:
                    foot_forward = points[toe] - points[heel]
            if arm and settings.elbows:
                orientation, bend = solve_arm(start, joint, end, prior, rest, score, dt,
                                              settings.rotation_smoothing, settings.constraints)
            else:
                orientation, bend = solve_limb(start, joint, end, prior, rest, score, -1 if arm else 1,
                                                limit, dt, foot_forward)
            if arm and not settings.elbows or not arm and not settings.knees:
                orientation = limb_frame(points[c] - points[a], orientation.apply(BACK), prior)
                bend = 0.
            max_rate = (16. if arm else 10.) if settings.constraints else np.inf
            if not (arm and settings.elbows):
                orientation = smooth_rotation(prior, orientation, settings.rotation_smoothing, score, dt, max_rate)
            if index and not track.cuts[index] and settings.constraints:
                previous_bend = last_bend[bone]
                bend = previous_bend + np.clip(bend - previous_bend, -.9*max_rate*dt, .9*max_rate*dt)
            last[bone] = orientation
            last_bend[bone] = bend
            relative = root.inv() * orientation
            if settings.intensity != 1:
                baseline = root.inv() * rest
                delta = baseline.inv() * relative
                relative = baseline * Rotation.from_rotvec(delta.as_rotvec() * settings.intensity)
            quaternions[index, bone] = relative.as_quat()
            bends[index, bone] = np.clip(bend * settings.intensity, -limit, limit)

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
            pole = hip[side] + rotation[side].apply(DOWN * lengths[0] + FORWARD * .35)
            knee, ankle = two_bone_ik(hip[side], target, pole, *lengths)
            upper, lower = unit(knee - hip[side], DOWN), unit(ankle - knee, DOWN)
            angle = np.arccos(np.clip(np.dot(upper, lower), -1., 1.))
            direction = limb_frame(upper, lower if angle > .07 else rotation[side].apply(BACK), rotation[side])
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
