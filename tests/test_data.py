import numpy as np
import pytest

from whisperis.data import SNR_LEVELS_DB, add_noise, filter_by_duration, fit_length, snr_db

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

# is the original audio left untouched
def test_speech_is_not_modified(speech, noise):
    original = speech.copy()
    add_noise(speech, noise, 0, rng=np.random.default_rng(0))
    np.testing.assert_array_equal(speech, original)

# is short noise repeated
def test_short_noise_is_repeated():
    assert len(fit_length(np.ones(100), 1000, np.random.default_rng(0))) == 1000

# Does bad input give a clear error
def test_empty_noise_raises(speech):
    with pytest.raises(ValueError): # test passes only if the error happens
        add_noise(speech, np.array([], dtype=np.float32), 10)

def test_stereo_raises(speech, noise):
    with pytest.raises(ValueError):
        add_noise(np.stack([speech, speech]), noise, 10)

def test_filter_removes_short_and_long():
    clips = [{'duration': d} for d in (0.5, 3.0, 10.0, 45.0)]
    result = filter_by_duration(clips)
    assert [c["duration"] for c in result] == [3.0, 10.0]

def test_filter_keeps_boundaries():
    clips = [{"duration": 1.0}, {"duration": 30.0}]
    assert len(filter_by_duration(clips)) == 2

def test_filter_empty_list():
    assert filter_by_duration([]) == []

# these tests prove the broken inputs fails with a clear message (dont want to produce bad training data)
    





