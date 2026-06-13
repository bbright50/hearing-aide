from hearing_aide.config import Config


def test_config_defaults():
    cfg = Config()
    assert cfg.samplerate == 48000
    assert cfg.blocksize == 1024
    assert cfg.channels == 1
    assert cfg.input_device is None
    assert cfg.output_device is None
    assert cfg.gain == 2.0
