import argparse
import time

import sounddevice as sd

from .config import Config
from .processing import ProcessingChain
from .ringbuffer import RingBuffer


def run(config: Config):
    """Real-time clarity + noise reduction using separate input/output streams.

    A single duplex stream can't span two devices on macOS, so input (mic) and
    output (e.g. Bluetooth earbuds) are separate streams. The input callback
    processes each block and enqueues it; the output callback dequeues and plays
    it. A small bounded queue carries blocks between the two independent device
    clocks.
    """
    chain = ProcessingChain(config)
    # A sample-level ring buffer decouples the mic and output sizes/clocks. The
    # output device (especially Bluetooth) may use a different block size and a
    # slightly different clock than the mic; the buffer lets the output read
    # exactly what it asks for, zero-padding on underrun and dropping the oldest
    # samples on overflow. We also wait for a cushion before playback starts.
    capacity = max(config.samplerate, config.blocksize * 16)  # ~1s of headroom
    buffer = RingBuffer(capacity)
    prime_samples = config.blocksize * 8  # ~170 ms cushion at 1024/48000
    primed = {"ready": False}

    # Note: callbacks deliberately do NOT print on xruns — stdout I/O inside a
    # real-time audio thread can itself cause the next xrun (a glitch cascade).

    def input_callback(indata, frames, time, status):
        # buffer.write copies into its own storage, so passing the (possibly
        # reused) PortAudio input view is safe.
        buffer.write(chain.process(indata[:, 0]))

    def output_callback(outdata, frames, time, status):
        if not primed["ready"]:
            # Wait until the cushion is built before consuming.
            if buffer.available < prime_samples:
                outdata.fill(0.0)
                return
            primed["ready"] = True
        block, avail = buffer.read(frames)
        outdata[:] = block[:, None]  # mono broadcast across all output channels
        if avail == 0:
            primed["ready"] = False  # fully starved: rebuild the cushion

    learn_blocks = max(1, int(config.learn_seconds * config.samplerate / config.blocksize))

    in_info = sd.query_devices(config.input_device, "input")
    out_info = sd.query_devices(config.output_device, "output")
    # Use as many output channels as the device offers, up to stereo. Bluetooth
    # earbuds expose two profiles: high-quality stereo (2 out) and a low-quality
    # "phone call" profile (often 1 out) — this adapts to whichever you pick.
    out_channels = min(2, out_info["max_output_channels"])
    print(f"Input:  {in_info['name']}")
    print(f"Output: {out_info['name']} ({out_channels} ch)")

    input_stream = sd.InputStream(
        samplerate=config.samplerate,
        blocksize=config.blocksize,
        dtype="float32",
        channels=config.channels,
        device=config.input_device,
        latency="high",  # let the driver use generous buffers (Bluetooth-friendly)
        callback=input_callback,
    )
    output_stream = sd.OutputStream(
        samplerate=config.samplerate,
        blocksize=config.blocksize,
        dtype="float32",
        channels=out_channels,
        device=config.output_device,
        latency="high",  # let the driver use generous buffers (Bluetooth-friendly)
        callback=output_callback,
    )

    with input_stream, output_stream:
        print(
            "Running. Commands:\n"
            "  n  learn noise (stay quiet ~1s)\n"
            "  g  toggle gain (master volume)\n"
            "  e  toggle EQ\n"
            "  r  toggle noise reduction\n"
            "  c  toggle compressor (auto-volume)\n"
            "  q  quit"
        )
        try:
            while True:
                cmd = input("> ").strip().lower()
                if cmd == "q":
                    break
                elif cmd == "n":
                    chain.start_learning(learn_blocks)
                    print(f"Learning noise — stay SILENT for ~{config.learn_seconds}s...")
                    time.sleep(config.learn_seconds + 0.2)
                    print("✓ noise profile captured")
                elif cmd == "g":
                    chain.gain_enabled = not chain.gain_enabled
                    print(f"gain_enabled = {chain.gain_enabled}")
                elif cmd == "e":
                    chain.eq_enabled = not chain.eq_enabled
                    print(f"eq_enabled = {chain.eq_enabled}")
                elif cmd == "r":
                    chain.nr_enabled = not chain.nr_enabled
                    print(f"nr_enabled = {chain.nr_enabled}")
                    if chain.nr_enabled and not chain.reducer.ready:
                        print("  (no noise profile yet — press n first)")
                elif cmd == "c":
                    chain.comp_enabled = not chain.comp_enabled
                    print(f"comp_enabled = {chain.comp_enabled}")
                else:
                    print("unknown command")
        except (EOFError, KeyboardInterrupt):
            print()


def _parse_args():
    parser = argparse.ArgumentParser(
        description="Real-time speech clarity / noise reduction"
    )
    parser.add_argument("--input", type=int, default=None,
                        help="input device index (default: system default mic)")
    parser.add_argument("--output", type=int, default=None,
                        help="output device index (default: system default output)")
    parser.add_argument("--samplerate", type=int, default=None,
                        help="sample rate in Hz (default: Config value)")
    parser.add_argument("--blocksize", type=int, default=None,
                        help="samples per block; larger = more stable but more "
                             "latency (default: Config value, 1024). Try 2048/4096 "
                             "if Bluetooth crackles")
    parser.add_argument("--over-subtract", type=float, default=None,
                        help="noise subtraction strength (default 1.5); lower = "
                             "gentler with fewer artifacts")
    parser.add_argument("--spectral-floor", type=float, default=None,
                        help="residual kept per frequency, 0-1 (default 0.1); "
                             "higher = less musical-noise warble, more residual hiss")
    parser.add_argument("--smoothing", type=float, default=None,
                        help="noise-reduction smoothing over time, 0-1 (default "
                             "0.5); higher = less watery/robotic warble, slower to "
                             "react. Unrelated to the 'g' volume control.")
    parser.add_argument("--gain", type=float, default=None,
                        help="master output volume multiplier (default 2.0). Try "
                             "3-4 for more; very high values may clip loud sounds")
    parser.add_argument("--makeup", type=float, default=None,
                        help="compressor makeup gain in dB (default 6); the main "
                             "'make the speaker louder' knob. Try 9-12 for more boost")
    parser.add_argument("--release", type=float, default=None,
                        help="compressor release time in ms (default 150); HIGHER = "
                             "less pumping in lulls, but slower to recover. Try 300-500")
    parser.add_argument("--gate", type=float, default=None,
                        help="compressor gate level in dB (default -45); higher "
                             "(e.g. -40) stops boosting quiet lulls sooner (less "
                             "pumping), but too high can clip soft speech")
    return parser.parse_args()


if __name__ == "__main__":
    args = _parse_args()
    config = Config()
    config.input_device = args.input
    config.output_device = args.output
    if args.samplerate is not None:
        config.samplerate = args.samplerate
    if args.blocksize is not None:
        config.blocksize = args.blocksize
    if args.over_subtract is not None:
        config.over_subtract = args.over_subtract
    if args.spectral_floor is not None:
        config.spectral_floor = args.spectral_floor
    if args.smoothing is not None:
        config.gain_smoothing = args.smoothing
    if args.gain is not None:
        config.gain = args.gain
    if args.makeup is not None:
        config.comp_makeup_db = args.makeup
    if args.release is not None:
        config.comp_release_ms = args.release
    if args.gate is not None:
        config.comp_gate_db = args.gate
    run(config)
