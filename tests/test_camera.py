from depthanythingv3.camera import focal_px_from_35mm_equivalent, focal_px_from_hfov


def test_focal_px_from_hfov():
    focal_px = focal_px_from_hfov(2000, 90.0)
    assert abs(focal_px - 1000.0) < 1e-6


def test_focal_px_from_35mm_equivalent():
    focal_px = focal_px_from_35mm_equivalent(4032, 26.0)
    assert abs(focal_px - 2912.0) < 1e-6
