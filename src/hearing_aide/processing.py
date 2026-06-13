import math

import numpy as np
from scipy.signal import butter, sosfilt, sosfilt_zi, tf2sos


def apply_gain(block: np.ndarray, gain: float) -> np.ndarray:
    """Multiply the block by gain, clipping to the valid [-1, 1] range."""
    return np.clip(block * gain, -1.0, 1.0).astype(np.float32)


def _peaking_sos(fs, f0, gain_db, q):
    """Audio EQ Cookbook peaking biquad, returned as second-order sections."""
    A = 10 ** (gain_db / 40.0)
    w0 = 2 * np.pi * f0 / fs
    alpha = np.sin(w0) / (2 * q)
    cos_w0 = np.cos(w0)
    b = np.array([1 + alpha * A, -2 * cos_w0, 1 - alpha * A])
    a = np.array([1 + alpha / A, -2 * cos_w0, 1 - alpha / A])
    return tf2sos(b / a[0], a / a[0])


class SpeechEQ:
    """High-pass to cut rumble plus a presence boost, with state across blocks."""

    def __init__(self, fs, highpass_hz=100.0, presence_hz=2500.0,
                 presence_gain_db=6.0, presence_q=0.7):
        hp = butter(2, highpass_hz, btype="highpass", fs=fs, output="sos")
        peak = _peaking_sos(fs, presence_hz, presence_gain_db, presence_q)
        self.sos = np.vstack([hp, peak])
        self.zi = sosfilt_zi(self.sos) * 0.0  # start from silence

    def process(self, block: np.ndarray) -> np.ndarray:
        out, self.zi = sosfilt(self.sos, block, zi=self.zi)
        return out.astype(np.float32)


def _periodic_hann(n: int) -> np.ndarray:
    """Periodic Hann window of length n (sums to 1.0 under 50%-overlap add)."""
    k = np.arange(n)
    return (0.5 - 0.5 * np.cos(2 * np.pi * k / n)).astype(np.float32)


class NoiseReducer:
    """Windowed overlap-add spectral subtraction.

    Learns the room's average noise spectrum, then subtracts it from each frame.
    Frames span two input blocks with 50% overlap and a Hann window, so the
    inverse transform blends smoothly into its neighbours instead of clicking at
    every block boundary. A spectral floor keeps a small residual instead of
    zeroing bins, which suppresses "musical noise" warble.
    """

    def __init__(self, over_subtract=1.5, spectral_floor=0.1, gain_smoothing=0.5):
        self.over_subtract = over_subtract
        self.spectral_floor = spectral_floor
        self.gain_smoothing = gain_smoothing
        self.noise_mag = None
        self._acc = []
        self._hop = None
        self._window = None
        self._in_prev = None    # previous input block, for 50%-overlap framing
        self._ola_tail = None   # carried output tail for overlap-add
        self._gain_prev = None  # previous per-bin gain, for temporal smoothing

    def reset(self):
        """Clear the learned fingerprint and all streaming state."""
        self.noise_mag = None
        self._acc = []
        self._hop = None
        self._in_prev = None
        self._ola_tail = None
        self._gain_prev = None

    @property
    def ready(self) -> bool:
        return self.noise_mag is not None

    def _ensure_framing(self, hop: int):
        if self._hop != hop:
            self._hop = hop
            self._window = _periodic_hann(2 * hop)
            self._in_prev = np.zeros(hop, dtype=np.float32)
            self._ola_tail = np.zeros(hop, dtype=np.float32)

    def _next_frame(self, block: np.ndarray) -> np.ndarray:
        """Window a 2*hop frame made from the previous and current blocks."""
        frame = np.concatenate([self._in_prev, block]) * self._window
        self._in_prev = np.array(block, dtype=np.float32)  # copy: block may be a view
        return frame

    def learn(self, block: np.ndarray):
        """Accumulate the magnitude spectrum of a quiet (noise-only) frame."""
        self._ensure_framing(len(block))
        self._acc.append(np.abs(np.fft.rfft(self._next_frame(block))))

    def finalize(self):
        """Build the noise fingerprint from the accumulated spectra.

        Uses the per-bin median rather than the mean so a stray sound during the
        learning window (a word, a cough) doesn't poison the profile and cause
        the speaker's voice to be over-subtracted.
        """
        if self._acc:
            self.noise_mag = np.median(self._acc, axis=0)
            self._acc = []
            self._ola_tail = np.zeros(self._hop, dtype=np.float32)

    def process(self, block: np.ndarray) -> np.ndarray:
        if not self.ready:
            return block
        self._ensure_framing(len(block))
        hop = self._hop
        spec = np.fft.rfft(self._next_frame(block))
        mag = np.abs(spec)
        # Spectral subtraction expressed as a per-bin gain, floored so bins are
        # never zeroed (zeroing is what creates "musical noise").
        clean = np.maximum(mag - self.over_subtract * self.noise_mag,
                           self.spectral_floor * self.noise_mag)
        gain = clean / (mag + 1e-12)
        # Smooth each bin's gain over time so it doesn't flicker on/off between
        # frames — that flicker is the watery, robotic artifact.
        if self._gain_prev is None:
            self._gain_prev = gain
        gain = self.gain_smoothing * self._gain_prev + (1.0 - self.gain_smoothing) * gain
        self._gain_prev = gain
        out_frame = np.fft.irfft(spec * gain, n=2 * hop)  # real gain preserves phase
        out = out_frame[:hop] + self._ola_tail    # overlap-add with previous frame
        self._ola_tail = out_frame[hop:].astype(np.float32)
        return out.astype(np.float32)


class Compressor:
    """Block-rate dynamic-range compressor with makeup gain (WDRC-style).

    Boosts quiet speech via makeup gain and reins in loud peaks above a
    threshold, so a soft talker becomes more audible without clipping. A gate
    leaves near-silence un-boosted (otherwise residual noise pumps up in pauses).
    The gain is ramped within each block to avoid clicks at block boundaries.
    """

    def __init__(self, config):
        self.threshold_db = config.comp_threshold_db
        self.ratio = config.comp_ratio
        self.makeup_db = config.comp_makeup_db
        self.gate_db = config.comp_gate_db
        block_dur = config.blocksize / config.samplerate
        self._attack = math.exp(-block_dur / (config.comp_attack_ms / 1000.0))
        self._release = math.exp(-block_dur / (config.comp_release_ms / 1000.0))
        self._gain_db = 0.0
        self._prev_lin = 1.0

    def process(self, block: np.ndarray) -> np.ndarray:
        rms = float(np.sqrt(np.mean(np.square(block)))) + 1e-9
        level_db = 20.0 * math.log10(rms)
        over = level_db - self.threshold_db
        if over > 0:
            # Above threshold: compress, then add makeup.
            target_db = self.makeup_db - over * (1.0 - 1.0 / self.ratio)
        elif level_db < self.gate_db:
            # Near-silence: don't boost (keeps residual noise from pumping up).
            target_db = 0.0
        else:
            # Quiet speech: full makeup boost.
            target_db = self.makeup_db
        # Attack (fast) when reducing gain on a loud onset; release (slow) when
        # recovering. Smoothing the gain avoids audible pumping.
        coeff = self._attack if target_db < self._gain_db else self._release
        self._gain_db = coeff * self._gain_db + (1.0 - coeff) * target_db
        cur_lin = float(10.0 ** (self._gain_db / 20.0))
        # Ramp the gain across the block so it never jumps (which would click).
        ramp = np.linspace(self._prev_lin, cur_lin, len(block), dtype=np.float32)
        self._prev_lin = cur_lin
        return np.clip(block * ramp, -1.0, 1.0).astype(np.float32)


class ProcessingChain:
    """The full chain: noise reduction -> EQ -> compressor -> gain, with toggles."""

    def __init__(self, config):
        self.gain = config.gain
        self.gain_enabled = True
        self.eq_enabled = True
        self.nr_enabled = False
        self.eq = SpeechEQ(
            config.samplerate,
            config.highpass_hz,
            config.presence_hz,
            config.presence_gain_db,
            config.presence_q,
        )
        self.reducer = NoiseReducer(
            config.over_subtract, config.spectral_floor, config.gain_smoothing
        )
        self.comp_enabled = True
        self.compressor = Compressor(config)
        self._learn_remaining = 0

    def start_learning(self, num_blocks: int):
        """Begin learning the noise floor over the next num_blocks blocks."""
        self.reducer.reset()
        self._learn_remaining = num_blocks

    def process(self, block: np.ndarray) -> np.ndarray:
        if self._learn_remaining > 0:
            self.reducer.learn(block)
            self._learn_remaining -= 1
            if self._learn_remaining == 0:
                self.reducer.finalize()
                self.nr_enabled = True
            return block

        out = block
        if self.nr_enabled and self.reducer.ready:
            out = self.reducer.process(out)
        if self.eq_enabled:
            out = self.eq.process(out)
        if self.comp_enabled:
            out = self.compressor.process(out)
        if self.gain_enabled:
            out = apply_gain(out, self.gain)
        return out
