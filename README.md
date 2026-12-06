**Noise-robust Icelandic speech recognition with an end-to-end MLOps pipeline**

Speech-to-text models work well on clean audio but struggle in noise, especially for low-resource languages like Icelandic. WhisperIS fine-tunes OpenAI's Whisper with LoRA on clean and noise-augmented Icelandic speech, and wraps it in a full MLOps system: data versioning, experiment tracking, gated model promotion, CI/CD deployment and drift monitoring.

![System design](docs/system_design.png)
