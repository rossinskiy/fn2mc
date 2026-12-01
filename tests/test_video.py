from fractions import Fraction

import av
import numpy as np
import pytest

from fn2mc.video import FrameViewer, frames, video_info


def test_vfr_source_preserves_presentation_timestamps_and_trim(tmp_path):
    path = tmp_path / "vfr.mkv"
    pts = [0, 20, 94, 129, 300]
    with av.open(str(path), "w") as container:
        stream = container.add_stream("ffv1", rate=1000)
        stream.width = stream.height = 16
        stream.pix_fmt = "yuv420p"
        for value in pts:
            frame = av.VideoFrame.from_ndarray(np.full((16, 16, 3), value // 2, np.uint8), format="rgb24")
            frame.pts = value
            frame.time_base = Fraction(1, 1000)
            container.mux(stream.encode(frame))
        container.mux(stream.encode())
    info = video_info(path)
    assert [time for time, _ in frames(info, 0, .3)] == pytest.approx(np.array(pts) / 1000)
    assert [time for time, _ in frames(info, .09, .2)] == pytest.approx([.094, .129])
    assert [time for time, _ in frames(info, 0, .3, 20)] == pytest.approx([0, .094, .129, .3])
    viewer = FrameViewer(info)
    try:
        assert viewer.at(.12)[0] == pytest.approx(.094)
        assert viewer.step(.12, 1) == pytest.approx(.129)
        assert viewer.step(.129, -1) == pytest.approx(.094)
    finally:
        viewer.close()
