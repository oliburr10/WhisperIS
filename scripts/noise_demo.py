"""
load test.wav
create white noise
- for each level (clean, 20, 10, 5, 0, db), mix in the noise, save the noisy audio and transcribe it with Whipser
"""
# load Audio and make noise
from pathlib import Path

import numpy as np
import soundfile as sf
from transformers import pipeline

from whisperis.data import SAMPLE_RATE, SNR_LEVELS_DB, add_noise, load_audio

out_dir = Path("outputs/noise_demo")
out_dir.mkdir(parents=True, exist_ok=True)

speech = load_audio("test.wav")
rng = np.random.default_rng(0)
noise = rng.normal(size =len(speech)).astype(np.float32) # white noise for now

asr = pipeline("automatic-speech-recognition", model="openai/whisper-small")

# mix and save each noise level

for snr in ("clean", *SNR_LEVELS_DB):
    audio = speech if snr == "clean" else add_noise(speech, noise, snr, rng)
    sf.write(out_dir / f"test_{snr}.wav", audio, SAMPLE_RATE)
    result = asr(
        {"raw": audio, "sampling_rate": SAMPLE_RATE},
        generate_kwargs={"language" : "icelandic", "task": "transcribe"},
    )
    print(f"{str!s:>6} db | {result['text']}")

