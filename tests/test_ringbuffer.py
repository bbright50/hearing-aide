import numpy as np

from hearing_aide.ringbuffer import RingBuffer


def test_write_then_read_roundtrip():
    rb = RingBuffer(16)
    rb.write(np.array([1, 2, 3, 4], dtype=np.float32))
    out, avail = rb.read(4)
    assert avail == 4
    assert np.allclose(out, [1, 2, 3, 4])


def test_read_more_than_available_zero_pads():
    rb = RingBuffer(16)
    rb.write(np.array([1, 2, 3], dtype=np.float32))
    out, avail = rb.read(5)
    assert avail == 3
    assert np.allclose(out, [1, 2, 3, 0, 0])


def test_wraparound_preserves_order():
    rb = RingBuffer(8)
    rb.write(np.arange(6, dtype=np.float32))
    rb.read(4)
    rb.write(np.arange(6, 12, dtype=np.float32))
    out, avail = rb.read(8)
    assert avail == 8
    assert np.allclose(out, [4, 5, 6, 7, 8, 9, 10, 11])


def test_overflow_drops_oldest():
    rb = RingBuffer(4)
    rb.write(np.array([1, 2, 3, 4], dtype=np.float32))
    rb.write(np.array([5, 6], dtype=np.float32))
    out, avail = rb.read(4)
    assert avail == 4
    assert np.allclose(out, [3, 4, 5, 6])
