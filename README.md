# Hearing Aide

A personal, real-time speech-clarity and noise-reduction tool. It captures your
microphone, cleans up the sound — reduces steady background noise, sharpens
speech, and evens out the volume — and plays the result to your earbuds or
headphones with low latency.

It's a hobby/learning project that implements, in miniature, the same signal
chain a real hearing aid uses. It is **not** a medical device.

> New to the audio/DSP concepts here? `docs/notes.md` explains every part in plain
> language, in the order it was built.

---

## What it does

Audio flows through a chain of processing stages, each of which you can toggle and
tune live:

```
mic ─▶ noise reduction ─▶ speech EQ ─▶ compressor ─▶ master volume ─▶ earbuds
```

- **Noise reduction** — learns the room's steady background noise (fan, hum, AC)
  and subtracts it, using windowed overlap-add spectral subtraction with a
  spectral floor and temporal smoothing to minimize artifacts.
- **Speech EQ** — high-pass to cut low rumble, plus a presence boost around 2.5 kHz
  where consonants live, for clarity.
- **Compressor (WDRC)** — boosts quiet speech and reins in loud peaks, so a
  soft-spoken talker becomes more audible without clipping.
- **Master volume** — a final gain stage.

---

## Requirements

- **Python 3.10+**
- macOS (developed/tested on macOS; the audio backend is cross-platform but device
  handling is exercised on macOS)
- Dependencies: `numpy`, `scipy`, `sounddevice` (PortAudio). `pytest` for tests.

On macOS, the PortAudio library ships inside the `sounddevice` wheel. If install
fails, run `brew install portaudio` first.

---

## Installation

```bash
git clone <your-repo-url> hearing-aide
cd hearing-aide
python3 -m venv .venv          # use python3.10+ (e.g. python3.13)
.venv/bin/pip install -e ".[dev]"
```

The first run will prompt for **microphone permission** for your terminal/IDE.
Use **earbuds/headphones, not speakers**, or the mic will pick up the output and
howl.

---

## Quick start

1. **List your audio devices** and note the index of your mic and your
   earbuds/headphones:

   ```bash
   .venv/bin/python -m hearing_aide.devices
   ```

   `>` marks the default input, `<` the default output. Each device shows its
   input/output channel counts, e.g. `(0 in, 2 out)`.

2. **Run it.** If the system defaults are already your mic and earbuds:

   ```bash
   .venv/bin/python -m hearing_aide.app
   ```

   Or point it at specific devices:

   ```bash
   .venv/bin/python -m hearing_aide.app --input 5 --output 8
   ```

   It prints the chosen `Input:` and `Output:` device names at startup — confirm
   they're right.

3. **Use it** (see controls below): press `n` and stay silent ~1 s to learn the
   room noise, then talk and toggle stages to compare.

---

## Live controls

While running, type a key + Enter:

| Key | Action |
|-----|--------|
| `n` | Learn the background noise (stay **silent** for ~1 s while it captures) |
| `g` | Toggle master volume (gain) |
| `e` | Toggle speech EQ |
| `r` | Toggle noise reduction |
| `c` | Toggle compressor (auto-volume) |
| `q` | Quit (Ctrl-C / Ctrl-D also exit cleanly) |

---

## Command-line options

| Flag | Default | What it does |
|------|---------|--------------|
| `--input N` | system default | Input (mic) device index |
| `--output N` | system default | Output (earbuds) device index |
| `--samplerate HZ` | 48000 | Sample rate |
| `--blocksize N` | 1024 | Samples per block; larger = more stable but more latency. Try 2048/4096 if audio crackles |
| `--over-subtract X` | 1.0 | Noise-reduction strength. Lower = gentler, preserves the voice better; higher = removes more noise but can eat the voice |
| `--spectral-floor X` | 0.1 | Residual kept per frequency (0–1). Higher = less "musical noise" warble, more residual hiss |
| `--smoothing X` | 0.5 | Noise-reduction smoothing over time (0–1). Higher = less watery/robotic artifact, slower to react |
| `--makeup DB` | 6 | Compressor makeup gain — the main "make the speaker louder" knob. Try 9–12 for more |
| `--release MS` | 150 | Compressor release time. Higher = less pumping in lulls |
| `--gate DB` | −45 | Compressor gate level. Higher stops boosting quiet lulls sooner |
| `--gain X` | 2.0 | Master output volume multiplier |

---

## Using it well

### Bluetooth output

You can send the output to Bluetooth earbuds (input stays on your mic):

- A Bluetooth headset usually appears as **two devices**: a high-quality
  **stereo** profile (`2 out`) and a low-quality "phone call" profile. Use the
  stereo one — the app prints the channel count it opened, e.g. `Output: … (2 ch)`.
- Connecting Bluetooth can steal the default *input*, so force your mic with
  `--input <mic index>`.
- **Bluetooth adds noticeable latency** (you'll hear yourself delayed ~0.1–0.3 s).
  That's inherent to Bluetooth, not a bug.
- If it crackles, raise `--blocksize` (e.g. `2048` or `4096`).

### Getting the best noise reduction

1. Start the app with the steady noise present.
2. Press `n` and **stay completely silent** for ~1 second so it learns *only* the
   noise (any voice captured here gets subtracted from your speech later).
3. Talk — the steady noise should drop while your voice comes through.
4. Tune by ear: lower `--over-subtract` if your voice sounds thin; raise
   `--smoothing` or `--spectral-floor` if you hear watery/robotic artifacts;
   raise `--makeup` to make the speaker louder.

---

## Known limitations

- **Signal-to-noise is the hard limit.** Single-microphone noise reduction can't
  separate a voice from noise that's *equally loud at the mic*. If the noise
  source is as loud as the talker at your mic, removing the noise removes the
  voice too. The fix is better mic placement / directionality, not more
  processing (see Roadmap).
- **Bluetooth latency** (~0.1–0.3 s) makes live conversation feel delayed.
- **Steady noise only.** It suppresses fans/hum/drone well; it cannot remove other
  people talking (overlapping speech) — that needs beamforming or ML.
- Over a long Bluetooth session, the two device clocks can drift enough to cause
  an occasional glitch; restart if needed.

---

## Roadmap

- **Beamforming with a mic array** (e.g. ReSpeaker USB Mic Array v2.0, ~$70):
  a directional/closer mic raises the voice above the noise *before* processing —
  the real fix for the SNR limit above, and for isolating one talker in a crowd.
- **Make the compressor boost soft speech more** (raise its threshold so makeup
  isn't cancelled by compression).
- **Stream directly to Bluetooth hearing aids** (protocol depends on the brand).

---

## Project structure

```
src/hearing_aide/
├── config.py        # Config dataclass — all tunable parameters
├── devices.py       # list audio devices
├── processing.py    # DSP: apply_gain, SpeechEQ, NoiseReducer, Compressor, ProcessingChain
├── ringbuffer.py    # thread-safe sample buffer joining the input/output streams
└── app.py           # real-time audio loop + CLI + live controls
tests/
├── test_processing.py
└── test_ringbuffer.py
docs/
├── notes.md                 # plain-language explanation of every part (great starting point)
└── superpowers/             # design spec and implementation plan
```

The DSP blocks in `processing.py` are pure functions/classes over NumPy arrays and
are unit-tested; the real-time audio I/O in `app.py` is verified by listening.

---

## Testing

```bash
.venv/bin/pytest -v
```

---

## Disclaimer

This is a personal hobby project for learning and experimentation. It is **not** a
hearing aid or medical device and should not be relied on as one.
