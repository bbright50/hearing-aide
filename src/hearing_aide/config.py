from dataclasses import dataclass


@dataclass
class Config:
    # audio stream
    samplerate: int = 48000
    blocksize: int = 1024
    channels: int = 1
    input_device: int | None = None   # None = system default device
    output_device: int | None = None

    # clarity stage
    gain: float = 2.0
    highpass_hz: float = 100.0        # cut rumble below this
    presence_hz: float = 2500.0       # boost consonant range around here
    presence_gain_db: float = 6.0
    presence_q: float = 0.7

    # noise reduction
    over_subtract: float = 1.5        # how aggressively to subtract noise
    spectral_floor: float = 0.1       # residual kept per bin (anti-musical-noise)
    gain_smoothing: float = 0.5       # temporal gain smoothing 0-1 (anti-flicker)
    learn_seconds: float = 1.0        # how long "learn noise" listens
