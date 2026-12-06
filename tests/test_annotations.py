import pytest
from weldlab.annotations import curate_box, to_yolo


def test_boundary_rounding_is_clipped_and_traceable():
    decision = curate_box([530, 0, 640.489, 90.684], 640, 640)
    assert decision.action == "clip_subpixel"
    assert decision.xyxy == (530.0, 0.0, 640.0, 90.684)
    assert decision.max_overflow_px == pytest.approx(0.489)


@pytest.mark.parametrize(
    "box", [[67, -1, 75, 0], [1, 1, 1, 2], [4, 2, 1, 3], [0, 0, float("nan"), 10]]
)
def test_invalid_geometry_never_becomes_a_silent_negative(box):
    assert curate_box(box, 111, 39).action == "quarantine"
    assert curate_box(box, 111, 39).xyxy is None


def test_yolo_conversion_requires_valid_geometry():
    assert to_yolo([0, 0, 640, 640], 640, 640) == (0.5, 0.5, 1.0, 1.0)
    with pytest.raises(ValueError):
        to_yolo([-1, 0, 3, 4], 640, 640)
