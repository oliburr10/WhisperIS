"""

Baseline WER/CER of an of the the shelf Whisper model on samromur at each noise level

python scripts/baseline.py --n 200         # more clips = more reliable numbers

"""

import argparse
import json
from pathlib import Path
import numpy as np

import torch
from transformers import pipeline

from whisperis.data import SNR_LEVELS_DB, add_noise, filter_by_duration, load_samromur
from whisperis.evaluate import error_rates

def pick_device() -> str:
    if torch.cuda.is_available():
        return "cuda:0" # rented NVIDIA GPU
    if torch.backends.mps.is_available():
        return "mps" # Apple GPU
    return "cpu"

def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--n", type=int, default=50, help="number of clips")
    parser.add_argument("-split", default="validation")
    parser.add_argument("--model", default="openai/whisper-small" )
    parser.add_argument("--device", default=pick_device())
    parser.add_argument("--seed", type=int, default=0)

    args = parser.parse_args()

    # 1. Data:load clips and drop very short/long
    clips = filter_by_duration(load_samromur(args.split, n=args.n))
    references = [clip["text"] for clip in clips]
    print(f"Loaded {len(clips)} clips from '{args.split}' | {args.device}")

    # 2. One fixed white-noise recording per clip, resued at every SNR level
    rng = np.random.default_rng(args.seed)
    noises = [rng.normal(size=len(c["audio"])).astype(np.float32) for c in clips]

    # 3.model
    asr = pipeline("automatic-speech-recognitio", model=args.model, device=args.device)

     asr = pipeline("automatic-speech-recognition", model=args.model, device=args.device)
    gen = {"language": "icelandic", "task": "transcribe"}