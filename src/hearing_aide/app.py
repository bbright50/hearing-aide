import argparse
import queue

import numpy as np
import sounddevice as sd

from .config import Config
from .processing import ProcessingChain


def run(config: Config):
    """Real-time clarity + noise reduction using separate input/output streams.

    A single duplex stream can't span two devices on macOS, so input (mic) and
    output (e.g. Bluetooth earbuds) are separate streams. The input callback
    processes each block and enqueues it; the output callback dequeues and plays
    it. A small bounded queue carries blocks between the two independent device
    clocks.
    """
    chain = ProcessingChain(config)
    buffer = queue.Queue(maxsize=64)
    # Bluetooth output runs on a different clock than the mic and has high,
    # jittery latency. Build a cushion of blocks before playback starts (and
    # rebuild it after any underrun) so brief stalls produce one gap, not a
    # continuous crackle. ~10 blocks ≈ 200 ms at 1024/48000.
    prime_blocks = 10
    primed = {"ready": False}

    # Note: callbacks deliberately do NOT print on xruns — stdout I/O inside a
    # real-time audio thread can itself cause the next xrun (a glitch cascade).

    def input_callback(indata, frames, time, status):
        mono = indata[:, 0]
        processed = chain.process(mono)
        try:
            # Copy: processed may alias PortAudio's reused input buffer on
            # passthrough paths; the queue must own its data across threads.
            buffer.put_nowait(np.ascontiguousarray(processed))
        except queue.Full:
            pass  # output is behind; drop this block rather than block the audio thread

    def output_callback(outdata, frames, time, status):
        if not primed["ready"]:
            # Wait until the cushion is built before consuming.
            if buffer.qsize() < prime_blocks:
                outdata.fill(0.0)
                return
            primed["ready"] = True
        try:
            block = buffer.get_nowait()
        except queue.Empty:
            outdata.fill(0.0)        # underrun: play silence...
            primed["ready"] = False  # ...and rebuild the cushion before resuming
            return
        n = min(len(block), frames)
        outdata[:n] = block[:n, None]  # duplicate mono across all output channels
        if n < frames:
            outdata[n:].fill(0.0)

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
            "  g  toggle gain\n"
            "  e  toggle EQ\n"
            "  r  toggle noise reduction\n"
            "  q  quit"
        )
        try:
            while True:
                cmd = input("> ").strip().lower()
                if cmd == "q":
                    break
                elif cmd == "n":
                    chain.start_learning(learn_blocks)
                    print(f"Learning noise for ~{config.learn_seconds}s — stay quiet...")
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
    run(config)
