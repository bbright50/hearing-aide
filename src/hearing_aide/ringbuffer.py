import threading

import numpy as np


class RingBuffer:
    """Thread-safe ring buffer of float32 samples (one producer, one consumer).

    Decouples the producer's and consumer's block sizes: the audio input thread
    writes however many samples it received, and the output thread reads exactly
    the number it needs, regardless of how the data was chunked. On overflow the
    oldest samples are dropped; on underflow the read is zero-padded and the
    caller is told how many real samples it got.
    """

    def __init__(self, capacity: int):
        self._buf = np.zeros(capacity, dtype=np.float32)
        self._capacity = capacity
        self._read = 0
        self._write = 0
        self._count = 0
        self._lock = threading.Lock()

    @property
    def available(self) -> int:
        """Number of samples currently buffered."""
        with self._lock:
            return self._count

    def write(self, data: np.ndarray):
        """Append samples, dropping the oldest if the buffer would overflow.

        Copies into the buffer's own storage, so passing a view into a reused
        audio buffer is safe.
        """
        data = np.asarray(data, dtype=np.float32)
        n = data.shape[0]
        if n == 0:
            return
        with self._lock:
            if n >= self._capacity:
                # Data larger than the whole buffer: keep only the newest tail.
                self._buf[:] = data[-self._capacity:]
                self._read = 0
                self._write = 0
                self._count = self._capacity
                return
            free = self._capacity - self._count
            if n > free:
                drop = n - free
                self._read = (self._read + drop) % self._capacity
                self._count -= drop
            end = self._write + n
            if end <= self._capacity:
                self._buf[self._write:end] = data
            else:
                first = self._capacity - self._write
                self._buf[self._write:] = data[:first]
                self._buf[:n - first] = data[first:]
            self._write = end % self._capacity
            self._count += n

    def read(self, n: int):
        """Return (samples, available): n samples, zero-padded if short.

        `available` is the number of real (non-padding) samples returned, so a
        value < n signals an underrun.
        """
        out = np.zeros(n, dtype=np.float32)
        with self._lock:
            avail = min(n, self._count)
            if avail > 0:
                end = self._read + avail
                if end <= self._capacity:
                    out[:avail] = self._buf[self._read:end]
                else:
                    first = self._capacity - self._read
                    out[:first] = self._buf[self._read:]
                    out[first:avail] = self._buf[:avail - first]
                self._read = end % self._capacity
                self._count -= avail
        return out, avail
