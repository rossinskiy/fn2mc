"""Model-space transforms shared by the converter, preview and export."""

from dataclasses import dataclass
import warnings

import numpy as np
from scipy.spatial.transform import Rotation, Slerp

BONES = ("body", "torso", "head", "left_arm", "right_arm", "left_leg", "right_leg")
BODY, TORSO, HEAD, LEFT_ARM, RIGHT_ARM, LEFT_LEG, RIGHT_LEG = range(len(BONES))
PIVOTS = np.array([[0, 12, 0], [0, 0, 0], [0, 0, 0], [5, 2, 0], [-5, 2, 0],
                   [1.9, 12, .1], [-1.9, 12, .1]])
BEND_PIVOT = {TORSO: 6., LEFT_ARM: 4., RIGHT_ARM: 4., LEFT_LEG: 6., RIGHT_LEG: 6.}
DOWN = np.array([0., 1., 0.])
LEFT = np.array([1., 0., 0.])
FORWARD = np.array([0., 0., -1.])
NEUTRAL = np.array([0., 0., 0., 1.])
TPS = 20


def continuous_quaternions(quaternions):
    result = np.array(quaternions, dtype=float, copy=True)
    for index in range(1, len(result)):
        flip = np.sum(result[index - 1] * result[index], axis=-1, keepdims=True) < 0
        result[index] = np.where(flip, -result[index], result[index])
    return result


def xyz_angles(rotations):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", UserWarning)
        return rotations.as_euler("xyz")


def nearest_xyz(angles, reference):
    """Choose equivalent XYZ angles near the given Euler coordinates."""
    x, y, z = np.moveaxis(angles, -1, 0)
    at_pole = abs(abs(y) - np.pi / 2) < 1e-7
    # At the pole x and z share a degree of freedom.
    shift = np.where(at_pole, (reference[..., 2] - z + np.pi) % (2 * np.pi) - np.pi, 0)
    standard = np.stack([x + np.sign(y) * shift, y, z + shift], axis=-1)
    alternate = np.stack([x + np.pi, np.pi - y, z + np.pi], axis=-1)
    branches = np.stack([standard, alternate], axis=-2)
    branches += 2 * np.pi * np.round((reference[..., None, :] - branches) / (2 * np.pi))
    error = np.sum((branches - reference[..., None, :]) ** 2, axis=-1)
    return np.where((error[..., 1] < error[..., 0])[..., None], branches[..., 1, :], branches[..., 0, :])


def euler_track(quaternions):
    """Unwrap both equivalent XYZ branches, including passage through gimbal lock."""
    values = xyz_angles(Rotation.from_quat(quaternions))
    for index in range(1, len(values)):
        values[index] = nearest_xyz(values[index], values[index - 1])
    return values


@dataclass
class Clip:
    times: np.ndarray
    rotations: np.ndarray
    positions: np.ndarray
    bends: np.ndarray
    scales: np.ndarray | None = None
    warnings: tuple[tuple[float, str], ...] = ()
    return_time: float = 0.
    loop: bool = False

    def __post_init__(self):
        count = len(self.times)
        if count < 2 or not np.isfinite(self.times).all() or self.times[0] != 0 or np.any(np.diff(self.times) <= 0):
            raise ValueError("An animation needs at least two increasing timestamps starting at zero.")
        if self.scales is None:
            self.scales = np.ones_like(self.positions)
        for data, shape in ((self.rotations, (count, len(BONES), 4)), (self.positions, (count, len(BONES), 3)),
                            (self.bends, (count, len(BONES))), (self.scales, (count, len(BONES), 3))):
            if data.shape != shape or not np.isfinite(data).all():
                raise ValueError("Invalid animation channel values.")
        self.rotations = continuous_quaternions(self.rotations)

    @property
    def duration(self):
        return float(self.times[-1])

    def resample(self, times):
        times = np.clip(np.asarray(times, dtype=float), 0, self.duration)
        rotations = np.stack([Slerp(self.times, Rotation.from_quat(self.rotations[:, bone]))(times).as_quat()
                              for bone in range(len(BONES))], axis=1)
        right = np.clip(np.searchsorted(self.times, times, side="right"), 1, len(self.times) - 1)
        left = right - 1
        fraction = (times - self.times[left]) / (self.times[right] - self.times[left])

        def lerp(values):
            weight = fraction.reshape((-1,) + (1,) * (values.ndim - 1))
            return values[left] + (values[right] - values[left]) * weight

        return rotations, lerp(self.positions), lerp(self.bends), lerp(self.scales)

    def sample(self, time):
        time = np.clip(time, 0., self.duration)
        right = int(np.clip(np.searchsorted(self.times, time, side="right"), 1, len(self.times) - 1))
        left = right - 1
        weight = (time - self.times[left]) / (self.times[right] - self.times[left])
        first = Rotation.from_quat(self.rotations[left])
        second = Rotation.from_quat(self.rotations[right])
        interp = first * Rotation.from_rotvec((first.inv() * second).as_rotvec() * weight)
        return (interp.as_quat(), *(values[left] + weight * (values[right] - values[left])
                                    for values in (self.positions, self.bends, self.scales)))

    def interval(self, start, end):
        if not 0 <= start < end <= self.duration:
            raise ValueError("Trim must select an interval within the animation.")
        times = np.r_[start, self.times[(self.times > start) & (self.times < end)], end]
        problems = tuple((time - start, reason) for time, reason in self.warnings if start <= time <= end)
        return Clip(times - start, *self.resample(times), warnings=problems, loop=self.loop)


def neutral_clip():
    return Clip(np.array([0., 1.]), np.tile(NEUTRAL, (2, len(BONES), 1)),
                np.zeros((2, len(BONES), 3)), np.zeros((2, len(BONES))))


def matrices(rotations, positions, bends, scales):
    """Part-local points transformed into Minecraft model space in model pixels."""
    local = Rotation.from_quat(rotations).as_matrix() * scales[:, None, :]
    root = local[BODY]
    origins = (PIVOTS + positions - PIVOTS[BODY]) @ root.T + PIVOTS[BODY] + positions[BODY]
    origins[BODY] = PIVOTS[BODY] + positions[BODY]
    transforms = root @ local
    transforms[BODY] = root
    return origins, transforms, bends


def bend_points(vertices, bone, angle):
    pivot_y = BEND_PIVOT.get(bone)
    if pivot_y is None or abs(angle) < 1e-8:
        return vertices
    points = np.array(vertices, dtype=float, copy=True)
    mask = points[:, 1] < pivot_y if bone == TORSO else points[:, 1] > pivot_y
    pivot = DOWN * pivot_y
    points[mask] = Rotation.from_rotvec(LEFT * angle).apply(points[mask] - pivot) + pivot
    return points
