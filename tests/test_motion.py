from pathlib import Path

import numpy as np
import pytest
import cv2
from scipy.spatial.transform import Rotation

from fn2mc.capture import PoseTrack, Detection, CameraTracker, SubjectTracker, CORE, LEFT_RIGHT
from fn2mc.capture import LS, RS, LH, RH, LE, LW, LK, LA, LHEEL, RHEEL, LTOE, RTOE
from fn2mc.editor import TimelineEditor
from fn2mc.formats import animation_json, bridge, export, import_clip
from fn2mc.reconstruct import align_image_plane, estimate_roots, reconstruct_landmarks, repair_arm_landmarks
from fn2mc.retarget import (MotionSettings, correct_feet, endpoint, foot_bottom, limb_frame,
                            observed_foot_clearance, retarget, solve_limb, stabilize_lateral_axis,
                            torso_frame, two_bone_ik)
from fn2mc.rig import (BODY, TORSO, HEAD, LEFT_ARM, RIGHT_ARM, LEFT_LEG, RIGHT_LEG,
                       DOWN, FORWARD, LEFT, PIVOTS, BONES, Clip, bend_points, euler_track, matrices, neutral_clip)


def assert_rotations(actual, expected, error=1e-5):
    distance = (Rotation.from_quat(actual).inv() * Rotation.from_quat(expected)).magnitude()
    np.testing.assert_allclose(distance, 0, atol=error)


def test_neutral_and_parent_relative_transform():
    rig = neutral_clip()
    origins, rotations, _ = matrices(*rig.sample(0))
    np.testing.assert_allclose(origins, PIVOTS)
    np.testing.assert_allclose(rotations, np.tile(np.eye(3), (len(BONES), 1, 1)))
    parent = Rotation.from_euler("y", 70, degrees=True)
    global_arm = limb_frame(LEFT, FORWARD, parent)
    rig.rotations[1, BODY] = parent.as_quat()
    rig.rotations[1, LEFT_ARM] = (parent.inv() * global_arm).as_quat()
    origins, rotations, _ = matrices(*rig.sample(1))
    np.testing.assert_allclose(rotations[LEFT_ARM] @ DOWN, LEFT, atol=1e-8)
    np.testing.assert_allclose(origins[LEFT_ARM], PIVOTS[BODY] + parent.apply(PIVOTS[LEFT_ARM] - PIVOTS[BODY]))
    np.testing.assert_allclose(torso_frame(LEFT, DOWN, parent).as_matrix(), np.eye(3))


def test_torso_lean_keeps_waist_on_pelvis_and_chest_attached_after_export(tmp_path):
    times = np.linspace(0., .5, 11)
    world = np.zeros((len(times), 33, 3))
    world[:, [LH, RH]] = [[.16, 0, .03], [-.16, 0, -.03]]
    world[:, [LS, RS]] = [[.32, -.49, -.08], [-.04, -.41, -.16]]
    world[:, [LS, RS], 0] += np.linspace(0, .12, len(times))[:, None]
    confidence = np.ones((len(times), 33))
    track = PoseTrack(times, np.full((len(times), 33, 2), np.nan), world, confidence,
                      np.tile(np.eye(3), (len(times), 1, 1)), np.zeros(len(times), bool), "CPU")
    clip = retarget(track, 1., MotionSettings(root_motion=False, foot_lock=False, ground=False))
    assert np.max(Rotation.from_quat(clip.rotations[:, TORSO]).magnitude()) > .15
    target = tmp_path / "torso.emotecraft"
    export(clip, target, tolerance=0)
    decoded, _ = import_clip(target)

    chest_bones = [HEAD, LEFT_ARM, RIGHT_ARM]
    waist = PIVOTS[BODY] - PIVOTS[TORSO]
    attachments = PIVOTS[chest_bones] - PIVOTS[TORSO]
    for motion, tolerance in ((clip, 1e-9), (decoded, 1e-4)):
        for time in times:
            origins, transforms, bends = matrices(*motion.sample(time))
            np.testing.assert_allclose(origins[TORSO] + transforms[TORSO] @ waist, origins[BODY], atol=tolerance)
            joint_points = bend_points(attachments, TORSO, bends[TORSO])
            np.testing.assert_allclose(origins[TORSO] + joint_points @ transforms[TORSO].T,
                                       origins[chest_bones], atol=tolerance)


def test_visible_landmarks_correct_roll_without_overwriting_depth():
    times = np.arange(3) / 30
    source = np.zeros((3, 33, 3))
    source[:, [LH, RH, LS, RS]] = [[.16, 0, .02], [-.16, 0, -.02], [.22, -.4, .1], [-.22, -.4, -.1]]
    aspect = 1.5
    image = source[:, :, :2] / [aspect, 1.] / 2 + .5
    world = Rotation.from_euler("z", 20, degrees=True).apply(source.reshape(-1, 3)).reshape(source.shape)
    confidence = np.ones((3, 33))
    confidence[0, LS] = .2
    image[2, LS] = np.nan
    track = PoseTrack(times, image, world, confidence, np.tile(np.eye(3), (3, 1, 1)),
                      np.zeros(3, bool), "CPU")
    aligned = align_image_plane(track, world, confidence, aspect, 0.)
    np.testing.assert_allclose(aligned[1], source[1], atol=1e-8)
    np.testing.assert_allclose(aligned[[0, 2], LS], world[[0, 2], LS], atol=1e-8)
    np.testing.assert_allclose(aligned[:, :, 2], world[:, :, 2])


def test_arm_swing_tracks_elbow_and_wrist_independently():
    elbow = np.array([1., 1., 0.]) / np.sqrt(2)
    wrist = elbow + np.array([0., 0., -1.])
    orientation = Rotation.from_rotvec(DOWN * np.pi)
    for _ in range(6):
        orientation, bend = solve_limb(np.zeros(3), elbow, wrist, orientation, Rotation.identity(),
                                       1., 1., 1/30, .35, -1, np.deg2rad(150))
    np.testing.assert_allclose(orientation.apply(DOWN), elbow, atol=.02)
    forearm = (orientation * Rotation.from_rotvec(LEFT * bend)).apply(DOWN)
    np.testing.assert_allclose(forearm, wrist - elbow, atol=.03)


def test_arm_limits_prevent_an_instant_axial_flip():
    rest = Rotation.identity()
    elbow = DOWN.copy()
    wrist = elbow - FORWARD
    dt = 1 / 30
    rotation, bend = solve_limb(np.zeros(3), elbow, wrist, rest, rest,
                                1., 1., dt, .35, -1, np.deg2rad(150), previous_bend=-np.pi / 2)
    np.testing.assert_allclose(rotation.apply(DOWN), DOWN, atol=1e-8)
    assert .5 < rotation.magnitude() <= 18 * dt + 1e-8
    assert bend == -np.pi / 2


def test_arm_can_reverse_hinge_at_extension_without_spinning():
    rest = Rotation.identity()
    elbow = DOWN.copy()
    wrist = elbow - FORWARD
    rotation, bend = solve_limb(np.zeros(3), elbow, wrist, rest, rest,
                                1., 1., 1 / 30, .35, -1, np.deg2rad(150))
    np.testing.assert_allclose(rotation.as_rotvec(), 0, atol=1e-8)
    assert bend == np.pi / 2
    np.testing.assert_allclose(endpoint(rotation, bend, (1, 1)), wrist, atol=1e-8)


def test_torso_rejects_an_isolated_reversal_and_preserves_a_real_turn():
    times = np.arange(61) / 30
    lateral = Rotation.from_euler("y", np.pi * times).apply(LEFT)
    cuts = np.zeros(len(times), bool)
    np.testing.assert_array_equal(stabilize_lateral_axis(times, lateral, cuts), lateral)
    corrupted = lateral.copy()
    corrupted[11:13] *= -1
    fixed = stabilize_lateral_axis(times, corrupted, cuts)
    np.testing.assert_allclose(fixed, lateral, atol=.012)
    cuts[12] = True
    np.testing.assert_array_equal(stabilize_lateral_axis(times, corrupted, cuts), corrupted)


def test_visible_knee_follows_a_fast_change_of_bending_plane():
    upper = DOWN.copy()
    prior = Rotation.from_rotvec(DOWN * (2 * np.pi / 3))
    for _ in range(2):
        prior, bend = solve_limb(np.zeros(3), upper, upper - FORWARD, prior, Rotation.identity(),
                                 1., 1., 1/60, .35, 1, np.deg2rad(138))
    lower = (prior * Rotation.from_rotvec(LEFT * bend)).apply(DOWN)
    np.testing.assert_allclose(prior.apply(DOWN), upper, atol=1e-8)
    assert np.dot(lower, -FORWARD) > np.cos(np.deg2rad(12))


def test_retarget_keeps_the_elbow_pose_with_different_arm_proportions():
    times = np.arange(6) / 30
    points = np.zeros((len(times), 33, 3))
    points[:, [LH, RH, LS, RS]] = [[.16, 0, 0], [-.16, 0, 0], [.22, -.4, 0], [-.22, -.4, 0]]
    points[:, LE] = points[:, LS] + DOWN * .25
    points[:, LW] = points[:, LE] + LEFT * .25
    image = points[:, :, :2] + [.5, .6]
    track = PoseTrack(times, image, points, np.ones((len(times), 33)),
                      np.tile(np.eye(3), (len(times), 1, 1)), np.zeros(len(times), bool), "CPU")
    clip = retarget(track, 1., MotionSettings(root_motion=False, ground=False, foot_lock=False))
    _, transforms, bend = matrices(*clip.sample(times[-1]))
    arm = Rotation.from_matrix(transforms[LEFT_ARM])
    np.testing.assert_allclose(arm.apply(DOWN), DOWN, atol=.01)
    np.testing.assert_allclose((arm * Rotation.from_rotvec(LEFT * bend[LEFT_ARM])).apply(DOWN), LEFT, atol=.01)


def test_short_arm_tracking_failure_does_not_move_the_exported_wrist(tmp_path):
    times = np.arange(15) / 30
    points = np.zeros((len(times), 33, 3))
    points[:, [LH, RH, LS, RS]] = [[.16, 0, 0], [-.16, 0, 0], [.22, -.4, 0], [-.22, -.4, 0]]
    points[:, LE] = points[:, LS] + [.1, .2, -.1]
    points[:, LW] = points[:, LE] + [0, -.11, -.18]
    image = points[:, :, :2] / 2 + [.5, .5]
    clean = PoseTrack(times, image, points, np.ones((len(times), 33)),
                      np.tile(np.eye(3), (len(times), 1, 1)), np.zeros(len(times), bool), "CPU")
    faulty_world, faulty_image = points.copy(), image.copy()
    faulty_world[5:9, LE] = points[5:9, LS] + [.1, .2, .1]
    faulty_world[5:9, LW] = faulty_world[5:9, LE] + [0, .03, .03]
    # The third frame has normal segment lengths but still points the wrong way.
    faulty_world[7, LW] = faulty_world[7, LE] + [0, -.11, .18]
    faulty_image[5:9, [LE, LW]] = faulty_world[5:9, [LE, LW], :2] / 2 + [.5, .5]
    faulty = PoseTrack(times, faulty_image, faulty_world, clean.confidence, clean.camera, clean.cuts, "CPU")
    motion = MotionSettings(root_motion=False, ground=False, foot_lock=False)
    expected = retarget(clean, 1., motion)
    repaired = retarget(faulty, 1., motion)
    target = tmp_path / "wrist.emotecraft"
    export(repaired, target, tolerance=0)
    decoded, meta = import_clip(target, subdivision=8)
    playback_times = decoded.times[decoded.times <= meta["endTick"] / 20]

    def wrist(clip, time):
        origins, transforms, bends = matrices(*clip.sample(time))
        offset = endpoint(Rotation.from_matrix(transforms[LEFT_ARM]), bends[LEFT_ARM], (4, 6))
        return origins[LEFT_ARM] + offset

    for time in playback_times:
        np.testing.assert_allclose(wrist(decoded, time), wrist(expected, time), atol=.04)


def test_depth_only_arm_repair_keeps_screen_motion_and_respects_scene_cuts():
    times = np.array([0., .031, .07, .107, .14, .18, .214, .25, .29])
    points = np.zeros((len(times), 33, 3))
    points[:, LS] = [.22, -.4, 0.]
    points[:, LE] = points[:, LS] + [.1, .20, -.1]
    points[:, LW] = points[:, LE] + [0., -.08, -.2]
    points[:, LW, 0] += .15 * times
    image = points[:, :, :2] / 2 + .5
    points[3:5, [LE, LW], 2] *= -1
    cuts = np.zeros(len(times), bool)
    track = PoseTrack(times, image, points, np.ones((len(times), 33)),
                      np.tile(np.eye(3), (len(times), 1, 1)), cuts, "CPU")
    repaired = repair_arm_landmarks(track, 1.)
    np.testing.assert_array_equal(repaired.image, image)
    expected_depth = np.broadcast_to(points[0, [LE, LW], 2], (len(times), 2))
    np.testing.assert_allclose(repaired.world[:, [LE, LW], 2], expected_depth)
    cuts[4] = True
    np.testing.assert_array_equal(repair_arm_landmarks(track, 1.).world, points)


def test_real_fast_arm_swing_survives_tracking_repair():
    times = np.arange(19) / 60
    points = np.zeros((len(times), 33, 3))
    points[:, LS] = [.22, -.4, 0.]
    swing = Rotation.from_euler("xz", np.column_stack([.45 * np.sin(np.pi * times / times[-1]),
                                                      1.5 * np.sin(np.pi * times / times[-1])]))
    points[:, LE] = points[:, LS] + swing.apply([.05, .21, -.09])
    points[:, LW] = points[:, LE] + swing.apply([.02, -.05, -.2])
    image = points[:, :, :2] / 2 + .5
    track = PoseTrack(times, image, points, np.ones((len(times), 33)),
                      np.tile(np.eye(3), (len(times), 1, 1)), np.zeros(len(times), bool), "CPU")
    repaired = repair_arm_landmarks(track, 1.)
    np.testing.assert_array_equal(repaired.world, points)
    np.testing.assert_array_equal(repaired.image, image)


def test_leg_outside_frame_does_not_follow_hallucinated_knee():
    times = np.arange(31) / 30
    points = np.zeros((len(times), 33, 3))
    points[:, [LH, RH, LS, RS]] = [[.16, 0, 0], [-.16, 0, 0], [.22, -.4, 0], [-.22, -.4, 0]]
    points[:, LK] = [.16, .35, -.26]
    points[:, LA] = [.16, .70, 0]
    image = points[:, :, :2] / 2 + [.5, .42]
    image[4:, [LK, LA], 1] = 1.1
    points[4:, [LK, LA], 0] += np.linspace(0, 1, len(times) - 4)[:, None]
    track = PoseTrack(times, image, points, np.ones((len(times), 33)),
                      np.tile(np.eye(3), (len(times), 1, 1)), np.zeros(len(times), bool), "CPU")
    clip = retarget(track, 1., MotionSettings(root_motion=False, ground=False, foot_lock=False))
    assert clip.bends[3, LEFT_LEG] > 1
    np.testing.assert_allclose(clip.bends[4:10, LEFT_LEG], clip.bends[3, LEFT_LEG])
    assert clip.bends[-1, LEFT_LEG] < .05
    assert clip.warnings == ((times[4], "Tracking gap: review held joints"),)


def test_background_tracker_rejects_motion_confined_to_the_floor():
    height, width = 240, 320
    gradient = np.broadcast_to(np.linspace(62, 145, height, dtype=np.uint8)[:, None], (height, width)).copy()
    tracker = CameraTracker()
    for x in range(0, 43, 3):
        frame = gradient.copy()
        # Moving detail on the stage floor is insufficient evidence of a pan.
        for y in (207, 218, 229):
            for center in range(36, 272, 20):
                cv2.rectangle(frame, (center+x, y), (center+x+6, y+5), 85, -1)
        transform, cut = tracker.update(cv2.cvtColor(frame, cv2.COLOR_GRAY2RGB), [])
        assert not cut
        np.testing.assert_array_equal(transform, np.eye(3))


def test_background_tracker_keeps_real_pan_and_zoom():
    height, width = 240, 320
    rng = np.random.default_rng(34)
    background = np.full((height, width), 160, np.uint8)
    for i in range(120):
        x, y = rng.integers([10, 10], [width-10, height-10])
        cv2.rectangle(background, (x, y), (x+4+(i % 5), y+5), int(rng.integers(28, 110)), -1)
    tracker = CameraTracker()
    transform, _ = tracker.update(cv2.cvtColor(background, cv2.COLOR_GRAY2RGB), [])
    for step in range(1, 6):
        affine = cv2.getRotationMatrix2D((width/2, height/2), 0, 1 + .008*step)
        affine[:, 2] += [4*step, -2*step]
        moved = cv2.warpAffine(background, affine, (width, height), borderValue=160)
        transform, cut = tracker.update(cv2.cvtColor(moved, cv2.COLOR_GRAY2RGB), [])
        assert not cut
    pixels = np.diag([width, height, 1])
    expected = np.linalg.inv(pixels) @ np.linalg.inv(np.vstack([affine, [0, 0, 1]])) @ pixels
    np.testing.assert_allclose(transform, expected, atol=.005)


def test_source_feet_distinguish_one_foot_step_from_a_jump():
    times = np.arange(60) / 30
    landmarks = np.full((len(times), 33, 2), .5)
    landmarks[:, [LS, RS], 1] = .32
    landmarks[:, [LH, RH], 1] = .56
    landmarks[:, [LHEEL, RHEEL, LTOE, RTOE], 1] = .88
    landmarks[5:13, [LHEEL, LTOE], 1] = .72
    landmarks[24:33, [LHEEL, RHEEL, LTOE, RTOE], 1] = .82
    confidence = np.ones((len(times), 33))
    confidence[27, [RHEEL, RTOE]] = 0
    track = PoseTrack(times, landmarks, np.zeros((len(times), 33, 3)), confidence,
                      np.tile(np.eye(3), (len(times), 1, 1)), np.zeros(len(times), bool), "CPU")
    clearance = observed_foot_clearance(track, 1., True)
    assert clearance[8] == 0
    assert clearance[15] == 0
    assert clearance[25] == pytest.approx(1.95)
    assert np.isnan(clearance[27])


def test_ground_correction_removes_body_drift_and_preserves_observed_airtime():
    count = 9
    q = np.tile([0., 0., 0., 1.], (count, len(BONES), 1))
    p = np.zeros((count, len(BONES), 3))
    p[:, BODY, 1] = np.linspace(-2, -12, count)
    p[:, BODY, 0] = np.linspace(0, 2, count)
    bends = np.zeros((count, len(BONES)))
    target = np.array([0., 0., 0., 0., 3.2, 0., 0., 0., 0.])
    contacts = np.tile(target[:, None] == 0, (1, 2))
    correct_feet(q, p, bends, contacts, target, np.zeros(count, bool), MotionSettings(), lambda: None)
    lowest = []
    for angles, pos, bend in zip(q, p, bends):
        origins, transforms, _ = matrices(angles, pos, bend, np.ones_like(pos))
        soles = []
        for bone in (LEFT_LEG, RIGHT_LEG):
            leg = Rotation.from_matrix(transforms[bone])
            sole = origins[bone] + endpoint(leg, bend[bone], (6., 6.))
            soles.append(foot_bottom(leg, bend[bone], sole))
        lowest.append(max(soles))
    np.testing.assert_allclose(lowest, 24 - target, atol=1e-8)
    np.testing.assert_array_equal(p[:, BODY, 0], np.linspace(0, 2, count))


def test_planted_foot_does_not_flip_knee_when_the_body_passes_over_it():
    count = 15
    q = np.tile([0., 0., 0., 1.], (count, len(BONES), 1))
    positions = np.zeros((count, len(BONES), 3))
    positions[:, BODY, 2] = np.linspace(0, 3.4, count)
    bends = np.zeros((count, len(BONES)))
    bends[:, RIGHT_LEG] = np.deg2rad(20)
    contacts = np.zeros((count, 2), dtype=bool)
    contacts[:, 1] = True
    correct_feet(q, positions, bends, contacts, np.full(count, np.nan), np.zeros(count, bool),
                 MotionSettings(ground=False), lambda: None)
    orientations = Rotation.from_quat(q[:, RIGHT_LEG])
    turns = (orientations[:-1].inv() * orientations[1:]).magnitude()
    assert turns.max() < np.deg2rad(30)


def test_unwrap_full_turn_and_quaternion_sign():
    steps = np.deg2rad(np.arange(0, 361, 15))
    quaternions = Rotation.from_euler("y", steps).as_quat()
    quaternions[1::3] *= -1
    euler = euler_track(quaternions)
    np.testing.assert_allclose(euler[:, 1], steps, atol=1e-7)
    np.testing.assert_allclose(euler[:, [0, 2]], 0, atol=1e-7)
    assert_rotations(Rotation.from_euler("xyz", euler).as_quat(), quaternions)


def test_two_bone_ik_keeps_segment_lengths_and_pole():
    hip = np.array([0., 12., 0.])
    goal = np.array([0., 21., 0.])
    knee, ankle = two_bone_ik(hip, goal, np.array([0., 16., -5.]), 6, 6)
    np.testing.assert_allclose(ankle, goal)
    assert np.isclose(np.linalg.norm(knee - hip), 6)
    assert np.isclose(np.linalg.norm(ankle - knee), 6)
    assert knee[2] < 0
    _, unreachable = two_bone_ik(hip, np.array([0., 44., 0.]), knee, 6, 6)
    assert np.linalg.norm(unreachable - hip) < 12


def test_src_invalid_pose_and_long_gap_are_marked():
    t = np.arange(10) / 10
    points = np.zeros((10, 33, 3))
    conf = np.ones((10, 33))
    points[3:8] = np.nan
    conf[3:8] = 0
    track = PoseTrack(t, points[:, :, :2], points, conf, np.tile(np.eye(3), (10, 1, 1)), np.zeros(10, bool), "CPU")
    reconstructed, confidence, problems = reconstruct_landmarks(track, .5)
    assert np.isfinite(reconstructed).all()
    assert (confidence[3:8] == 0).all()
    assert problems == ((.3, "Tracking gap: review held joints"),)
    track.confidence[:] = 0
    with pytest.raises(ValueError, match="too weak"):
        reconstruct_landmarks(track, .5)


def test_roots_are_fit_in_three_axes_and_camera_pan_can_be_removed():
    rng = np.random.default_rng(15)
    world = np.tile(rng.uniform(-.35, .35, size=(1, 33, 3)), (3, 1, 1))
    camera_space = world + np.array([[0., 0., 3.], [.2, -.1, 3.4], [.3, -.25, 2.7]])[:, None, :]
    image = .5 + .9 * camera_space[:, :, :2] / camera_space[:, :, 2, None]
    image[1:, :, 0] += .1
    transforms = np.tile(np.eye(3), (3, 1, 1))
    transforms[1:, 0, 2] = -.1
    conf = np.ones((3, 33))
    track = PoseTrack(np.array([0., .2, .4]), image, world, conf, transforms, np.zeros(3, bool), "CPU")
    inferred = estimate_roots(track, world, conf, 1., 0.)
    np.testing.assert_allclose(inferred, [[0., 0., 0.], [.2, -.1, .4], [.3, -.25, -.3]], atol=.015)
    wrong = estimate_roots(track, world, conf, 1., 0., stabilize=False)
    assert abs(wrong[-1, 0] - inferred[-1, 0]) > .2


def test_selected_person_and_side_labels_survive_swapped_detection_order():
    world = np.zeros((33, 3))
    world[CORE] = [[.25, -.45, 0], [-.25, -.45, 0], [.18, 0, 0], [-.18, 0, 0]]
    image = world[:, :2] * .4 + [.26, .55]
    chosen = Detection(image, world, np.ones(33))
    distractor = Detection(image + [.48, 0], world, np.ones(33))
    flipped = Detection(image[LEFT_RIGHT] + [.01, 0], world[LEFT_RIGHT], np.ones(33))
    frame = np.zeros((160, 160, 3), dtype=np.uint8)
    tracker = SubjectTracker((.26, .49))
    assert tracker.select([distractor, chosen], frame) is chosen
    saved = tracker.select([flipped, distractor], frame)
    np.testing.assert_allclose(saved.world, world)
    np.testing.assert_allclose(saved.image, image + [.01, 0])


def test_tick_mapping_easing_and_loop_transition():
    rig = neutral_clip()
    rig.rotations[1, RIGHT_ARM] = Rotation.from_euler("z", 90, degrees=True).as_quat()
    doc = animation_json(rig, "Calibration", step=3, speed=2, tolerance=0, loop=True, blend=.1)
    data = doc["emote"]
    assert not data["degrees"]
    assert data["isLoop"]
    assert data["returnTick"] == 1
    assert [key["tick"] for key in data["moves"]] == [0, 3, 6, 9, 10, 11, 12]
    assert data["endTick"] == 12
    assert np.isclose(data["moves"][-3]["right_arm"]["roll"], np.pi / 2)
    assert np.isclose(data["moves"][-1]["right_arm"]["roll"], 0)


def test_editor_set_delete_trim_undo_and_redo():
    editor = TimelineEditor(neutral_clip())
    editor.insert(.5, HEAD, [0, 46, 0], 0)
    assert_rotations(editor.clip.sample(.5)[0][HEAD], Rotation.from_euler("y", 46, degrees=True).as_quat())
    editor.undo()
    assert len(editor.clip.times) == 2
    editor.redo()
    editor.delete(.5, HEAD)
    assert_rotations(editor.clip.sample(.5)[0][HEAD], [0, 0, 0, 1])
    editor.undo()
    editor.trim(.25, .75)
    assert editor.clip.duration == .5
    with pytest.raises(ValueError, match="boundaries"):
        editor.delete(0, HEAD)


def calibration(name):
    times = np.linspace(0., 1., 21)
    result = Clip(times, np.tile([0., 0., 0., 1.], (len(times), len(BONES), 1)),
                  np.zeros((len(times), len(BONES), 3)), np.zeros((len(times), len(BONES))))
    ramp = np.interp(times, [0, .2, .8, 1], [0, 0, 1, 1])
    if name == "left-arm-forward":
        result.rotations[:, LEFT_ARM] = Rotation.from_euler("x", -90*ramp, degrees=True).as_quat()
    if name == "right-arm-side":
        result.rotations[:, RIGHT_ARM] = Rotation.from_euler("z", 90*ramp, degrees=True).as_quat()
    if name == "elbow":
        result.bends[:, LEFT_ARM] = -np.pi/2*ramp
    if name == "knee":
        result.bends[:, RIGHT_LEG] = np.pi/2*ramp
    if name == "head":
        angle = np.interp(times, [0, .3, .7, 1], [0, -55, 55, 0])
        result.rotations[:, HEAD] = Rotation.from_euler("y", angle, degrees=True).as_quat()
    if name == "torso":
        result.rotations[:, TORSO] = Rotation.from_euler("y", 40*ramp, degrees=True).as_quat()
        result.bends[:, TORSO] = -.35*ramp
    if name == "crouch":
        result.positions[:, BODY, 1] = 4*ramp
        for leg in (LEFT_LEG, RIGHT_LEG):
            result.bends[:, leg] = np.pi/2*ramp
            result.rotations[:, leg] = Rotation.from_euler("x", -45*ramp, degrees=True).as_quat()
    if name == "jump":
        result.positions[:, BODY, 1] = -7 * np.sin(np.pi*times)
    if name == "turn":
        result.rotations[:, BODY] = Rotation.from_euler("y", 360*times, degrees=True).as_quat()
    return result


CALIBRATIONS = ("left-arm-forward", "right-arm-side", "elbow", "knee", "head", "torso", "crouch", "jump", "turn")


@pytest.mark.parametrize("name", CALIBRATIONS)
def test_calibration_roundtrip_using_released_parser(name, tmp_path):
    source = calibration(name)
    for extension in (".json", ".emotecraft"):
        target = tmp_path / f"{name}{extension}"
        metadata = export(source, target, tolerance=.05)
        assert set(metadata["bones"]) == set(BONES)
        if extension == ".emotecraft":
            assert target.read_bytes()[:5] == b"\x00\x00\x00\x08\x10"
        back, meta = import_clip(target)
        assert meta["ticks"] == 21
        actual = back.resample(source.times)
        assert_rotations(actual[0].reshape(-1, 4), source.rotations.reshape(-1, 4), .004)
        np.testing.assert_allclose(actual[1], source.positions, atol=.02)
        np.testing.assert_allclose(actual[2], source.bends, atol=.004)
        if name == "left-arm-forward":
            _, model, _ = matrices(*back.sample(.9))
            np.testing.assert_allclose(model[LEFT_ARM] @ DOWN, FORWARD, atol=1e-5)
        if name == "right-arm-side":
            _, model, _ = matrices(*back.sample(.9))
            np.testing.assert_allclose(model[RIGHT_ARM] @ DOWN, -LEFT, atol=1e-5)
        if name in ("elbow", "knee"):
            limb = LEFT_ARM if name == "elbow" else RIGHT_LEG
            quaternion, _, bend, _ = back.sample(.9)
            tip = endpoint(Rotation.from_quat(quaternion[limb]), bend[limb], (6, 6))
            np.testing.assert_allclose(tip, DOWN * 6 + FORWARD * (6 if name == "elbow" else -6), atol=1e-5)


def test_official_fixture():
    fixture = Path(__file__).with_name("fixtures") / "reference.emotecraft"
    if not fixture.is_file():
        pytest.skip("Optional user-supplied compatibility fixture is not installed")
    clip, metadata = import_clip(fixture)
    assert set(metadata["bones"]) == set(BONES)
    assert metadata["ticks"] == 95
    assert clip.loop and clip.return_time > 0
    assert not np.allclose(clip.bends, 0)
    assert np.isfinite(clip.rotations).all()


def test_rejects_invalid_json(tmp_path):
    path = tmp_path / "broken.json"
    path.write_text('{"version":3,"emote":{"endTick":4}}', encoding="utf-8")
    with pytest.raises(ValueError, match="Official Emotecraft reader rejected"):
        bridge("inspect", path)


def test_official_preview_samples_between_game_ticks(tmp_path):
    clip = neutral_clip()
    clip.times[-1] = .05
    clip.rotations[-1, LEFT_ARM] = Rotation.from_euler("z", 80, degrees=True).as_quat()
    clip.bends[-1, LEFT_ARM] = -1.2
    target = tmp_path / "arm.json"
    export(clip, target, tolerance=0)
    decoded, _ = import_clip(target, subdivision=4)
    rotations, _, bends, _ = decoded.sample(.025)
    assert_rotations(rotations[LEFT_ARM], Rotation.from_euler("z", 40, degrees=True).as_quat())
    assert bends[LEFT_ARM] == pytest.approx(-.6)


def test_official_preview_preserves_the_pose_just_before_the_loop_boundary(tmp_path):
    clip = neutral_clip()
    clip.times[-1] = .1
    arm = Rotation.from_euler("x", -65, degrees=True)
    clip.rotations[:, LEFT_ARM] = arm.as_quat()
    target = tmp_path / "held_arm.json"
    export(clip, target, loop=True, tolerance=0)
    decoded, _ = import_clip(target, subdivision=8)
    assert_rotations(decoded.rotations[-1, LEFT_ARM], arm.as_quat())


@pytest.mark.parametrize("extension", [".json", ".emotecraft"])
def test_export_preserves_short_rotation_between_game_ticks(tmp_path, extension):
    clip = neutral_clip()
    clip.times[-1] = .05
    clip.rotations[:, LEFT_ARM] = Rotation.from_euler(
        "xyz", [[226, 65, 200], [142, 142, 119]], degrees=True).as_quat()
    clip.positions[-1, BODY, 0] = 2.
    clip.bends[-1, LEFT_ARM] = -1.2
    target = tmp_path / ("short_arc" + extension)
    export(clip, target, tolerance=0)
    decoded, _ = import_clip(target, subdivision=32)
    times = np.arange(33) / (20 * 32)
    expected, positions, bends, _ = clip.resample(times)
    actual, actual_positions, actual_bends, _ = decoded.resample(times)
    assert_rotations(actual[:, LEFT_ARM], expected[:, LEFT_ARM], np.deg2rad(2.1))
    np.testing.assert_allclose(actual_positions, positions, atol=1e-5)
    np.testing.assert_allclose(actual_bends, bends, atol=1e-5)
