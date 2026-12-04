
# Audio loading and noise Augementation for WhisperIS

# Module for Data DVC
from __future__ import  annotations
from pathlib import Path

import numpy as np

SAMPLE_RATE = 160000 # Whisper expects 16 khz audio
SNR_LEVELS_DB = (20, 10, 5, 0) # Shared by data pipeline, training and eval
SAMROMUR = "language-and-voice-lab/samromur_asr" # hugging face Dataset name

def load_audio(path: str | Path, sr: int = SAMPLE_RATE):
    # load any audio files as mono float32 at sr Hz
    import librosa # imported here so the rest works without it

    audio, _ = librosa.load(path, sr=sr, mono=True)
    return audio.astype(np.float32)


def example_to_clip(example: dict, sr: int = SAMPLE_RATE) -> dict:
    """

    Convert one raw samromur example into the clip format used across WhisperIS
    Renames the columns, and resamples the audio to sr if needed
    
    """

    audio = np.asarray(example["audio"]["array"], dtype=np.float32)
    orig_sr = example["audio"]["sampling_rate"]
    if orig_sr != sr:
        import librosa

        audio = librosa.resample(audio, orig_sr=orig_sr, target_sr=sr)

    return {
        "id": example["audio_id"], 
        "audio": audio.astype(np.float32),
        "text": example["normalized_text"],
        "speaker_id": example["speaker_id"],
        "duration": len(audio) / sr,
    }

def load_samromur(split: str, n: int | None = None) -> list[dict]:
    # loads clips from Samromur as a list of clip dicts

    # split: "train", "validation" or "test"
    # n: number of clips to load

    from datasets import load_dataset # heavy import, only needed here
    ds = load_dataset(SAMROMUR, split=split, streaming=True, trust_remote_code=True)
    if n is not None:
        ds = ds.take(n)
    
    clips = []
    for example in ds:
        clips.append(example_to_clip(example))
    return clips

def filter_by_duration(clips: list[dict], min_s: float = 1.0, max_s: float = 30.0) -> list[dict]:
    """
    keep only clips whose duration in sec, is between min_s and max_s

    too short: often brokn or silence
    too long: Whisper cannot handle more than 30 sec of audio
    """

    return [clip for clip in clips if min_s <= clip["duration"] <= max_s]




def power(x): # HOW LOUD is the signal
    # Average power of a signal
    return float(np.mean(np.square(x, dtype=np.float64)))

def snr_db(signal, noise): # mesasuring the SNR
    return 10 * np.log10(power(signal) / power(noise))

def fit_length(noise, length, rng):
    # Return a noise clip exactly " length" samples long

    if len(noise) == 0:
        raise ValueError("Noise is empty")
    if len(noise) < length:
        repeats = int(np.ceil(length/len(noise)))
        noise = np.tile(noise, repeats) # repeats the array end to end
    start = rng.integers(0, len(noise) - length + 1)
    return noise[start : start + length]


def add_noise(
        speech,
        noise,
        snr,
        rng: np.random.Generator | None = None,
        
):
    # Mix noise into speech so the results has the given SNR (in dB)
    " Both inputs must be Mono 1D - pass a seeded rng to get thr same mix every time"

    if speech.ndim != 1 or noise.ndim != 1:
        raise ValueError("Speech and noise must be mono (1D arrays)")
    
    rng = rng if rng is not None else np.random.default_rng()
    noise = fit_length(noise, len(speech), rng)

    speech_power = power(speech)
    noise_power = power(noise)

    if speech_power == 0 or noise_power == 0:
        return speech.astype(np.float32) # Silence: nothing sensible to mix
    
    target_noise_power = speech_power / (10 ** (snr / 10))
    scaled_noise = noise * np.sqrt(target_noise_power / noise_power)

    mixed = speech  + scaled_noise

    # keep samples inside [-1, 1]
    peak = np.max(np.abs(mixed))
    if peak > 1.0:
        mixed = mixed / peak
    return mixed.astype(np.float32)



    














