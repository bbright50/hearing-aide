import sounddevice as sd


def list_devices():
    """Return sounddevice's list of audio devices."""
    return sd.query_devices()


def print_devices():
    """Print all audio devices with their index, name, and channel counts."""
    print(sd.query_devices())


if __name__ == "__main__":
    print_devices()
