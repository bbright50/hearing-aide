import sounddevice as sd

from .config import Config
from .processing import ProcessingChain


def run(config: Config):
    """Run the real-time clarity + noise-reduction loop with typed controls."""
    chain = ProcessingChain(config)

    def callback(indata, outdata, frames, time, status):
        if status:
            print(status)
        # Mono only: we read/write channel 0. When the ReSpeaker (multi-channel)
        # arrives, this is where channel selection / beamforming will change.
        mono = indata[:, 0]
        outdata[:, 0] = chain.process(mono)

    learn_blocks = max(1, int(config.learn_seconds * config.samplerate / config.blocksize))

    with sd.Stream(
        samplerate=config.samplerate,
        blocksize=config.blocksize,
        dtype="float32",
        channels=config.channels,
        device=(config.input_device, config.output_device),
        callback=callback,
    ):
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
            print()  # newline so the shell prompt starts cleanly


if __name__ == "__main__":
    run(Config())
