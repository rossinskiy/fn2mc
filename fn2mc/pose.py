"""MediaPipe landmark inference shared by the Windows app and the WSL worker."""

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class Detection:
    image: np.ndarray
    world: np.ndarray
    confidence: np.ndarray


class MediaPipeBackend:
    def __init__(self, model, people, gpu=False):
        import mediapipe as mp

        self.mp = mp
        vision = mp.tasks.vision
        base = mp.tasks.BaseOptions
        self.device = "GPU" if gpu else "CPU"
        self.notice = ""
        self.landmarker = vision.PoseLandmarker.create_from_options(vision.PoseLandmarkerOptions(
            base_options=base(model_asset_path=str(model), delegate=base.Delegate.GPU if gpu else base.Delegate.CPU),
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
