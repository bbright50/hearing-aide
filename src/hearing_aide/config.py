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
    over_subtract: float = 1.0        # how aggressively to subtract noise (gentler
                                      # = preserves the voice better at low SNR)
    spectral_floor: float = 0.1       # residual kept per bin (anti-musical-noise)
    gain_smoothing: float = 0.5       # temporal gain smoothing 0-1 (anti-flicker)
    learn_seconds: float = 1.0        # how long "learn noise" listens

    # compressor / auto-volume (WDRC): boost quiet speech, tame loud peaks
    comp_threshold_db: float = -30.0  # level above which loud sounds get compressed
    comp_ratio: float = 3.0           # compression ratio above threshold
    comp_makeup_db: float = 6.0       # overall boost ("make the speaker louder")
    comp_attack_ms: float = 5.0       # how fast it clamps a loud onset
    comp_release_ms: float = 150.0    # how fast it recovers afterward
    comp_gate_db: float = -45.0       # below this, don't boost (avoids pumping noise)
