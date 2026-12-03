# OpenSpeech 0.2.0.dev0 model card

| Field | Specification |
| --- | --- |
| Project | OpenSpeech, independent open-source AI research |
| Version | 0.2.0.dev0 (development; no release, no distributed weights) |
| Repository | [isaiahagi/openspeech](https://github.com/isaiahagi/openspeech) |
| Status | Experimental research implementation. See the [natural-speech log](research/experiments/003-natural-speech.md) for measured results |
| Acoustic architecture | FastSpeech 2-inspired encoder/decoder with duration, frame pitch, voicing and energy predictors (unchanged since 0.1.x) |
| Acoustic parameters | 7,124,436 with the 56-entry vocabulary; `7,110,100 + 256 × V` for vocabulary size `V` |
| Vocoder | Pretrained HiFi-GAN V1 (LJSpeech, upstream jik876), 13,926,017 parameters, supplied separately |
| Full pipeline | 21,050,453 parameters, 80.3 MiB of fp32 weights |
| Input | American English text with rule-based expansion (`openspeech-en-expand/v1`), converted to unstressed eSpeak NG IPA phones |
| Acoustic output | 80-bin natural-log mel magnitude, 256-sample hop at 22,050 Hz |
| Waveform output | Mono 22,050 Hz WAV |
| Execution | CPU-first PyTorch training and inference; optional CUDA for training |

## Intended use

Research and development of small, single-speaker neural text-to-speech
models for consumer hardware. The repository provides an acoustic
architecture, preprocessing, training, evaluation and benchmark tools, and a
vocoder adapter. It does not provide a trained voice for download,
multilingual synthesis, voice cloning or speaker controls. It is not
production-ready.

## Training data

- **Current local checkpoint** (`quality-stage-b/step-10000.pt`, selected):
  585 LJSpeech 1.1 clips (about 62 minutes) from the alignment-screened
  950-clip subset, 10,000 optimizer updates. It was warm-started from the
  0.1.2 update-1,252 run and trained from random initialization before that.
- **Next stage (Phase B):** the full LJSpeech 1.1 corpus (13,100 clips,
  23.9 h, archive SHA-256 verified). It is split by transcript into frozen
  train, 315-clip development and 400-clip final test sets
  (`configs/splits/`). Forced alignment of the full corpus is in progress.

LJSpeech is a single-reader, US public-domain audiobook corpus, distributed
separately. Durations come from wav2vec2 eSpeak CTC alignment with a
confidence gate that rejects low-confidence recordings; pitch and voicing
come from pYIN. No dataset, weights, checkpoints or WAV files are included in
the repository.

## Evaluation

All synthesis was text-only: the model predicts its own durations, pitch,
energy and pauses, and no reference features are supplied. The scoring
recognizers are pinned (Whisper base.en for words, wav2vec2 eSpeak CTC for
phones). On 36 development prompts:

| System (measured locally, same prompts and scorer) | WER | CER | PER | RTF | Peak RAM |
| --- | ---: | ---: | ---: | ---: | ---: |
| OpenSpeech 0.1.2 update 1,252 | 25.6% | 14.0% | 18.8% | — | — |
| **OpenSpeech @10,000 (selected)** | 9.1% | 3.7% | 6.8% | 0.345 | 671 MiB |
| Piper LJSpeech medium | 4.0% | 1.3% | 10.0% | 0.038 | 385 MiB |
| Kokoro-82M (af_heart) | 2.6% | 1.1% | 8.0% | 0.378 | 1,407 MiB |

- On these prompts, OpenSpeech's word error is clearly higher than both
  competitors'. Its lower PER reflects that it is trained to reproduce the
  scorer's eSpeak phones; it does not mean better pronunciation.
- On ten held-out recordings, phone/word error was 6.4% / 12.6%. Held-out
  pitch error *rose* during training (log-F0 MAE 0.166 → 0.186), which
  indicates the prosody predictors overfit the small subset.
- The final test prompts and the full-corpus test split have not been used.
- **Human listening ratings are pending.** A blind listening kit exists, but
  no ratings have been collected, so no naturalness claim is made.

## Known limitations

- Trained on about one hour of one speaker. Intonation is flat: questions do
  not reliably rise. Rhythm is compressed at punctuation (the shortest pauses
  of the systems measured).
- Errors cluster in dense consonant clusters, sibilant sequences, rare words
  and short function words.
- Text expansion is rule-based. It covers currency, years, seven-digit phone
  numbers and street abbreviations. Other numbers and written forms are
  left to eSpeak's own reading.
- WER, CER and PER are automated intelligibility proxies on small samples,
  not naturalness measurements.
- HiFi-GAN V1 accounts for most of the CPU inference time and memory.
- Out-of-vocabulary IPA phones raise an error. Inputs above the configured
  length limits are rejected; there is no long-text segmentation.
- Alignment boundaries are frame-resolution CTC estimates. The confidence
  gate can reject legitimate pronunciation variants.

## License and third-party components

Original OpenSpeech source is licensed under [Apache License 2.0](LICENSE).
FastSpeech 2 ([paper](https://arxiv.org/abs/2006.04558)) informs the acoustic
design. HiFi-GAN ([paper](https://arxiv.org/abs/2010.05646),
[upstream code](https://github.com/jik876/hifi-gan)) informs the vocoder adapter;
the upstream code is MIT-licensed and is not bundled. Obtain the V1 generator
checkpoint and configuration separately and verify the terms covering those
specific assets. Piper and Kokoro are used only as locally measured benchmark
baselines. Their weights are not bundled or used to train OpenSpeech. Apache
2.0 for OpenSpeech does not relicense third-party weights, datasets or
dependencies. See [NOTICE](NOTICE) for dependency licenses.
