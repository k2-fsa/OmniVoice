"""Tests for audio post-processing without a pretrained model."""

import numpy as np

from omnivoice.utils.audio import cross_fade_chunks


def test_cross_fade_short_middle_chunk():
    # Four fade samples touch the preceding gap when the middle chunk is short.
    chunks = [np.ones((2, n), dtype=np.float32) for n in (5, 3, 5)]
    merged = cross_fade_chunks(chunks, sample_rate=10, silence_duration=1.2)

    expected = (
        [1, 1, 2 / 3, 1 / 3, 0]
        + [0] * 4
        + [0, 1 / 6, 0]
        + [0] * 4
        + [0, 1 / 3, 2 / 3, 1, 1]
    )
    np.testing.assert_allclose(merged, [expected, expected])
    assert merged.dtype == np.float32
    for chunk in chunks:
        np.testing.assert_array_equal(chunk, 1)


def test_cross_fade_without_gap():
    chunks = [np.array([[n, n + 1]], dtype=np.float32) for n in (1, 3, 5)]
    merged = cross_fade_chunks(chunks, sample_rate=24000, silence_duration=0)
    np.testing.assert_array_equal(merged, [[1, 2, 3, 4, 5, 6]])


def test_cross_fade_preserves_rounding_before_dtype_promotion():
    chunks = [np.ones((1, 4), dtype=d) for d in (np.float16, np.float16, np.float64)]
    merged = cross_fade_chunks(chunks, sample_rate=10, silence_duration=1.2)

    # The middle chunk fades in at float16 and out at float32 after joining
    # the first silence. Only the final join promotes the output to float64.
    fade_out = np.linspace(1, 0, 4, dtype=np.float32)
    fade_in = np.linspace(0, 1, 4, dtype=np.float32)
    assert merged.dtype == np.float64
    np.testing.assert_array_equal(merged[0, :4], fade_out.astype(np.float16))
    np.testing.assert_array_equal(
        merged[0, 8:12], fade_in.astype(np.float16) * fade_out
    )
    np.testing.assert_array_equal(merged[0, -4:], fade_in)
