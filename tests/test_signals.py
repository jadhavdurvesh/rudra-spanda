import numpy as np
from rudra_spanda.physiology.signals import SignalEngine


def test_uniform_resampling_preserves_frequency():
    t = np.arange(0, 15, 1/30)
    y = np.sin(2*np.pi*1.2*t)
    grid, out = SignalEngine._uniform(np.column_stack([t, y]))
    assert grid is not None
    assert abs(1/np.median(np.diff(grid)) - 30) < 1
    assert out.shape[0] > 400


def test_heart_rate_waits_for_enough_samples():
    engine = SignalEngine()
    result = engine.heart_rate("rgb")
    assert result.status == "COLLECTING"
