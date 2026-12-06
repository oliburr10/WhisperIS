# WhisperIS
**Noise-robust Icelandic speech recognition with an end-to-end MLOps pipeline**

Speech-to-text models work well on clean audio but struggle in noise, especially for low-resource languages like Icelandic. WhisperIS fine-tunes OpenAI's Whisper with LoRA on clean and noise-augmented Icelandic speech, and wraps it in a full MLOps system: data versioning, experiment tracking, gated model promotion, CI/CD deployment and drift monitoring.

## Status
**In progress.** 

Data pipeline and evaluation are done somewhat done; training, serving and monitoring are next (Exciting!)

## Results

## Quick start


## Data

[Samrómur](https://huggingface.co/datasets/language-and-voice-lab/samromur_asr) by the Language and Voice Lab, Reykjavík University (CC BY 4.0).
