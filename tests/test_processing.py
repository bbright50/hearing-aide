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


def test_apply_gain_clips_negative_overshoot():
    block = np.full(8, -0.8, dtype=np.float32)
    out = apply_gain(block, 2.0)
    assert np.all(out >= -1.0)
    assert np.allclose(out, -1.0)


from hearing_aide.processing import SpeechEQ


def _sine(freq, fs, dur=1.0):
    t = np.arange(int(fs * dur)) / fs
    return (0.5 * np.sin(2 * np.pi * freq * t)).astype(np.float32)


def _rms(x):
    return float(np.sqrt(np.mean(np.square(x))))


def test_speech_eq_preserves_shape_and_dtype():
    eq = SpeechEQ(fs=48000)
    block = _sine(1000, 48000, dur=0.1)
    out = eq.process(block)
    assert out.shape == block.shape
    assert out.dtype == np.float32


def test_speech_eq_attenuates_low_rumble():
    eq = SpeechEQ(fs=48000, highpass_hz=100.0)
    low = _sine(50, 48000)
    out = eq.process(low)
    assert _rms(out) < 0.5 * _rms(low)


def test_speech_eq_boosts_presence_band():
    eq = SpeechEQ(fs=48000, presence_hz=2500.0, presence_gain_db=6.0)
    tone = _sine(2500, 48000)
    out = eq.process(tone)
    assert _rms(out) > _rms(tone)


from hearing_aide.processing import NoiseReducer


def test_noise_reducer_passes_through_until_ready():
    nr = NoiseReducer()
    block = _sine(1000, 48000, dur=0.02)
    assert not nr.ready
    assert np.allclose(nr.process(block), block)


def test_noise_reducer_reduces_learned_noise():
    rng = np.random.default_rng(0)
    nr = NoiseReducer(over_subtract=1.5)
    for _ in range(10):
        nr.learn((0.1 * rng.standard_normal(1024)).astype(np.float32))
    nr.finalize()
    assert nr.ready

    noise = (0.1 * rng.standard_normal(1024)).astype(np.float32)
    out = nr.process(noise)
    assert out.shape == noise.shape
    assert _rms(out) < _rms(noise)


def test_noise_reducer_overlap_add_reconstructs_with_zero_noise():
    hop = 256
    nr = NoiseReducer(over_subtract=1.5, spectral_floor=0.1)
    for _ in range(4):
        nr.learn(np.zeros(hop, dtype=np.float32))
    nr.finalize()

    sig = _sine(1000, 48000, dur=0.2)
    blocks = [sig[i:i + hop] for i in range(0, len(sig) - len(sig) % hop, hop)]
    outs = [nr.process(b) for b in blocks]

    # With a zero noise profile, windowed overlap-add reconstructs the input
    # with a one-block latency: output block k equals input block k-1.
    assert np.allclose(outs[3], blocks[2], atol=1e-4)


from hearing_aide.processing import Compressor


def _run_compressor(sig, cfg):
    comp = Compressor(cfg)
    hop = cfg.blocksize
    outs = [comp.process(sig[i:i + hop]) for i in range(0, len(sig) - len(sig) % hop, hop)]
    return outs[-1]


def test_compressor_boosts_quiet_more_than_loud():
    cfg = Config()
    quiet = (0.02 * _sine(1000, 48000, dur=0.3)).astype(np.float32)
    loud = (0.5 * _sine(1000, 48000, dur=0.3)).astype(np.float32)

    quiet_gain = _rms(_run_compressor(quiet, cfg)) / _rms(quiet[: cfg.blocksize])
    loud_gain = _rms(_run_compressor(loud, cfg)) / _rms(loud[: cfg.blocksize])

    # Compression reduces dynamic range: the quiet signal is amplified more than
    # the loud one.
    assert quiet_gain > loud_gain


def test_compressor_output_never_clips_range():
    cfg = Config()
    loud = _sine(1000, 48000, dur=0.1).astype(np.float32)
    out = _run_compressor(loud, cfg)
    assert np.all(np.abs(out) <= 1.0)
    assert out.dtype == np.float32


from hearing_aide.processing import ProcessingChain


def test_chain_preserves_block_shape():
    chain = ProcessingChain(Config())
    block = _sine(1000, 48000, dur=0.02)
    out = chain.process(block)
    assert out.shape == block.shape
    assert out.dtype == np.float32


def test_chain_learning_countdown_enables_noise_reduction():
    chain = ProcessingChain(Config())
    block = (0.1 * np.random.default_rng(1).standard_normal(1024)).astype(np.float32)

    chain.start_learning(3)
    for _ in range(3):
        chain.process(block)

    assert chain.reducer.ready
    assert chain.nr_enabled


def test_chain_gain_toggle_bypasses_gain_stage():
    block = _sine(1000, 48000, dur=0.05)

    chain_on = ProcessingChain(Config())
    out_gain_on = chain_on.process(block)

    chain_off = ProcessingChain(Config())
    chain_off.gain_enabled = False
    out_gain_off = chain_off.process(block)

    # Same EQ, but the gain stage multiplies by Config().gain (2.0) when enabled,
    # so the gain-on output must have larger magnitude than the gain-off output.
    assert _rms(out_gain_on) > _rms(out_gain_off)
