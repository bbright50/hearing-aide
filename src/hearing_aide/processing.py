import numpy as np


def apply_gain(block: np.ndarray, gain: float) -> np.ndarray:
    """Multiply the block by gain, clipping to the valid [-1, 1] range."""
    return np.clip(block * gain, -1.0, 1.0).astype(np.float32)
