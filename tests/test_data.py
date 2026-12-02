import numpy as np
import pytest

from whipseris.data import SNR_LEVELS_DB, add_noise, fit_length, snr_db

@pytest.fixture
def speech():
    t = np.linspace(0, 1, 16000, endpoint=False)
    return (0.1 * np.sin(2 * np.pi * 440 * t)).astype(np.float32)

@pytest.fixture
def noise():
    return np.random.default_rng(42).normal(size=8000).astype(np.float32)

@pytest.mark.parametrize("target", SNR_LEVELS_DB)
def test_snr_is_correct(speech, noise, target):
    mixed = add_noise(speech, noise, target, rng=np.random.default_rng(0))
    assert snr_db(speech, mixed - speech) == pytest.approx(target, abs=0.1)


def test_output_length_and_dtype(speech, noise):
    mixed = add_noise(speech, noise, 10, rng=np.random.default_rng(0))
    assert len(mixed) == len(speech)
    assert mixed.dtype == np.float32

def test_same_seed_gives_same_mix(speech, noise):
    a = add_noise(speech, noise, 5, rng=np.random.default_rng(1))
    b = add_noise(speech, noise, 5, rng=np.random.default_rng(1))
    np.testing.assert_array_equal(a, b) # checks that two signals are identical

    # when running everyone gets the same noisy dataset
    # What DV relies on

def test_no_clippig(speech, noise):
    loud = speech * 9 # peaks at 0.9
    mixed = add_noise(loud, noise, 0, rng=np.random.default_rng(0))
    assert np.max(np.abs(mixed)) <= 1.0
 





