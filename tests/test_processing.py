from hearing_aide.config import Config


def test_config_defaults():
    cfg = Config()
    assert cfg.samplerate == 48000
    assert cfg.blocksize == 1024
    assert cfg.channels == 1
    assert cfg.input_device is None
    assert cfg.output_device is None
    assert cfg.gain == 2.0


import numpy as np

from hearing_aide.processing import apply_gain


def test_apply_gain_scales_signal():
    block = np.full(8, 0.1, dtype=np.float32)
    out = apply_gain(block, 2.0)
    assert np.allclose(out, 0.2)
    assert out.dtype == np.float32


def test_apply_gain_clips_to_unit_range():
    block = np.full(8, 0.8, dtype=np.float32)
    out = apply_gain(block, 2.0)
    assert np.all(out <= 1.0)
    assert np.allclose(out, 1.0)
