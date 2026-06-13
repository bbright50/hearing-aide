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


class NoiseReducer:
    """Spectral subtraction: learn the room's noise spectrum, then subtract it."""

    def __init__(self, over_subtract=1.5):
        self.over_subtract = over_subtract
        self._acc = []
        self.noise_mag = None

    def reset(self):
        """Clear any learned fingerprint and accumulated spectra."""
        self._acc = []
        self.noise_mag = None

    @property
    def ready(self) -> bool:
        return self.noise_mag is not None

    def learn(self, block: np.ndarray):
        """Accumulate the magnitude spectrum of a quiet (noise-only) block."""
        self._acc.append(np.abs(np.fft.rfft(block)))

    def finalize(self):
        """Average the accumulated spectra into the noise fingerprint."""
        if self._acc:
            self.noise_mag = np.mean(self._acc, axis=0)
            self._acc = []

    def process(self, block: np.ndarray) -> np.ndarray:
        if not self.ready:
            return block
        spec = np.fft.rfft(block)
        mag = np.abs(spec)
        phase = np.angle(spec)
        clean = np.maximum(mag - self.over_subtract * self.noise_mag, 0.0)
        out = np.fft.irfft(clean * np.exp(1j * phase), n=len(block))
        return out.astype(np.float32)


class ProcessingChain:
    """The full effect chain: noise reduction -> EQ -> gain, with toggles."""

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
        self.reducer = NoiseReducer(config.over_subtract)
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
        if self.gain_enabled:
            out = apply_gain(out, self.gain)
        return out
