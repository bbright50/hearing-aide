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
