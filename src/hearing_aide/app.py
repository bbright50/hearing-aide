import sounddevice as sd

from .config import Config


def run_passthrough(config: Config):
    """Copy the input device straight to the output device, in real time."""

    def callback(indata, outdata, frames, time, status):
        if status:
            print(status)
        outdata[:] = indata

    with sd.Stream(
        samplerate=config.samplerate,
        blocksize=config.blocksize,
        dtype="float32",
        channels=config.channels,
        device=(config.input_device, config.output_device),
        callback=callback,
    ):
        print("Passthrough running. Press Enter to stop.")
        input()


if __name__ == "__main__":
    run_passthrough(Config())
