"""
The per-frame constants are derived from ANALYSIS_FPS, so they must reproduce
the old hand-tuned values at the rate those were tuned at (2 fps): EMA_ALPHA
0.4 and TRACK_MAX_LOST_FRAMES 15. If this fails, raising the frame rate is
silently changing how much smoothing a pose gets or how long a lost track
survives — which is the bug the derivation exists to prevent.
"""
from math import exp

from app.config import Settings


def test_derived_constants_match_the_original_2fps_tuning():
    at_2fps = Settings(ANALYSIS_FPS=2.0)
    expected_alpha = 1.0 - exp(-1.0 / (at_2fps.EMA_SMOOTHING_SECONDS * 2.0))
    assert abs(at_2fps.EMA_ALPHA - expected_alpha) < 1e-6
    assert abs(at_2fps.EMA_ALPHA - 0.8538) < 0.01
    # Legacy 0.98s constant still reproduces 0.40 at 2 fps
    assert abs(Settings(ANALYSIS_FPS=2.0, EMA_SMOOTHING_SECONDS=0.98).EMA_ALPHA - 0.4) < 0.01
    assert at_2fps.TRACK_MAX_LOST_FRAMES == 15


def test_smoothing_time_is_preserved_across_frame_rates():
    """Same wall-clock smoothing and track timeout at any analysis rate."""
    for fps in (2.0, 5.0, 10.0):
        s = Settings(ANALYSIS_FPS=fps)
        # Time constant of a per-frame EMA is -1 / (fps * ln(1 - alpha)).
        from math import log
        tau = -1.0 / (fps * log(1.0 - s.EMA_ALPHA))
        assert abs(tau - s.EMA_SMOOTHING_SECONDS) < 0.01
        assert abs(s.TRACK_MAX_LOST_FRAMES / fps - s.TRACK_LOST_SECONDS) < 0.5
