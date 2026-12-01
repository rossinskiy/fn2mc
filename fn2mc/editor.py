"""Non-destructive per-bone key editing with history."""

import numpy as np
from scipy.spatial.transform import Rotation, Slerp

from .rig import BONES, Clip


class TimelineEditor:
    def __init__(self, clip):
        self.state = (clip, {})
        self.undo_stack = []
        self.redo_stack = []
        self.clip = clip

    def _commit(self, state):
        self.undo_stack.append(self.state)
        self.redo_stack.clear()
        self.state = state
        self._update()

    def insert(self, time, bone, degrees, bend):
        base, keys = self.state
        if not 0 <= time <= base.duration:
            raise ValueError("The key is outside the animation.")
        quaternion = Rotation.from_euler("xyz", degrees, degrees=True).as_quat()
        self._commit((base, {**keys, (time, bone): (quaternion, float(np.deg2rad(bend)))}))

    def delete(self, time, bone):
        base, keys = self.state
        if np.isclose(time, 0) or np.isclose(time, base.duration):
            raise ValueError("Start and end keys define the clip boundaries.")
        self._commit((base, {**keys, (time, bone): None}))

    def trim(self, start, end):
        self._commit((self.clip.interval(start, end), {}))

    def undo(self):
        if self.undo_stack:
            self.redo_stack.append(self.state)
            self.state = self.undo_stack.pop()
            self._update()

    def redo(self):
        if self.redo_stack:
            self.undo_stack.append(self.state)
            self.state = self.redo_stack.pop()
            self._update()

    def _update(self):
        base, changes = self.state
        if not changes:
            self.clip = base
            return
        times = np.unique(np.r_[base.times, [t for (t, _), value in changes.items() if value is not None]])
        rotations, positions, bends, scales = base.resample(times)
        for bone in range(len(BONES)):
            edits = {time: value for (time, index), value in changes.items() if bone == index}
            if not edits:
                continue
            key_times = np.unique(np.r_[base.times, [t for t, value in edits.items() if value is not None]])
            key_times = np.array([t for t in key_times if t not in edits or edits[t] is not None])
            key_rotations, _, key_bends, _ = base.resample(key_times)
            for index, time in enumerate(key_times):
                if time in edits:
                    key_rotations[index, bone], key_bends[index, bone] = edits[time]
            rotations[:, bone] = Slerp(key_times, Rotation.from_quat(key_rotations[:, bone]))(times).as_quat()
            bends[:, bone] = np.interp(times, key_times, key_bends[:, bone])
        self.clip = Clip(times, rotations, positions, bends, scales, base.warnings, base.return_time, base.loop)
