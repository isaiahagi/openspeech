<p align="center">
  <img src="assets/logo.svg" alt="OpenSpeech" width="120" />
</p>
<p align="center"><strong>OpenSpeech</strong></p>
<p align="center">Open-source neural text-to-speech that runs on a CPU.</p>
<p align="center">
  <img alt="Version" src="https://img.shields.io/badge/version-0.1.2-111111?style=flat-square" />
  <img alt="Status" src="https://img.shields.io/badge/status-experimental-111111?style=flat-square" />
  <img alt="Python" src="https://img.shields.io/badge/python-3.10--3.12-111111?style=flat-square" />
  <a href="LICENSE"><img alt="License" src="https://img.shields.io/badge/license-Apache%202.0-111111?style=flat-square" /></a>
</p>

[![OpenSpeech](assets/banner.png)](#)

---

### What it is

A small FastSpeech 2-inspired TTS model, trained from scratch, built for regular hardware. It predicts duration, pitch, voicing and energy explicitly. American English, single speaker.

```text
Text → Phonemes → Acoustic model → Mel → HiFi-GAN → WAV
```

No weights or audio are shipped. You train it yourself.

### Install

Python 3.10–3.12, 64-bit. CPU PyTorch.

```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\python.exe -m pip install torch --index-url https://download.pytorch.org/whl/cpu
.\.venv\Scripts\python.exe -m pip install -e ".[readiness]"
```

The `readiness` extra pulls in eSpeak NG, the aligner and the memory monitor. Use the same eSpeak NG version everywhere (alignment, preprocessing, inference). Got CUDA? Install the matching PyTorch and train with `--device cuda`.

### Quick start

Grab a small LJSpeech subset, align it, build the cache:

```powershell
python scripts/fetch_ljspeech_subset.py
python scripts/align_ljspeech.py --dataset datasets/ljspeech-50 --output alignments/ljspeech-50
python scripts/preprocess.py --config configs/openspeech_0.1.1_experiment.yaml --dataset datasets/ljspeech-50 --alignments alignments/ljspeech-50 --metadata alignments/ljspeech-50/accepted.csv --output cache/ljspeech-50
```

Train and evaluate:

```powershell
python scripts/train_quality.py --cache cache/ljspeech-50 --clips 16 --steps 1000 --interval 500 --milestones 100 300 --output checkpoints/quality-stage-a
python scripts/evaluate_quality.py --checkpoint checkpoints/quality-stage-a/step-01000.pt --cache cache/ljspeech-50 --output samples/quality-stage-a --modes reference predicted_timing predicted_prosody free text
```

Resume with `--resume` (same config, cache and clip count). Full-corpus runs use `scripts/train.py`.

Synthesize (needs a trained checkpoint and the upstream [HiFi-GAN V1](https://github.com/jik876/hifi-gan) 22,050 Hz LJSpeech generator):

```powershell
python scripts/inference.py --text "Hello, I'm OpenSpeech." --output samples/hello.wav
```

### Results

Automated pilot numbers, phone error unless noted. Unseen text still has mistakes.

| Run | Seen | Held-out |
| --- | --- | --- |
| 1,000 updates (diagnostic) | 80.53% → **6.19%** | 90.06% → **33.15%** |
| 1,252 updates, 585 clips | n/a | **13.81%** PER / **19.57%** WER |

Details in [002 speech quality](research/experiments/002-speech-quality.md) and [001 training readiness](research/experiments/001-training-readiness.md).

### Specs

| | |
| --- | --- |
| Parameters | 7,123,924 (54-entry vocab, no vocoder) |
| Sample rate | 22,050 Hz |
| Output | 80-bin log-mel |
| Vocoder | Optional pretrained HiFi-GAN V1 |
| Tested on | Ryzen 7 5700G, 16 GB RAM, Windows 11 |

### Limitations

- Single speaker, American English only.
- No explicit punctuation modeling. Short inputs only, no long-text segmentation.
- Out-of-vocabulary phones throw an error.
- Pilot-scale results. Full-corpus training is still to do.

### Roadmap

- [x] Acoustic model, preprocessing and training
- [x] HiFi-GAN integration
- [x] Forced alignment on a pilot subset
- [x] Small-subset training, resume and first synthesis
- [ ] Full-corpus training and quality evaluation

### License

Apache 2.0. See [MODEL_CARD.md](MODEL_CARD.md) and [NOTICE](NOTICE) for third-party assets.
