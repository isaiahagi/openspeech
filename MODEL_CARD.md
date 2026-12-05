# Monsoon v1 model card

| Field | Specification |
| --- | --- |
| Project | OpenSpeech, independent open-source AI research |
| Model name | Monsoon v1 (called Slump 1.0 in earlier research logs and file names) |
| Software version | OpenSpeech 0.2.0.dev0 (development; no model release or distributed weights) |
| Repository | [isaiahagi/openspeech](https://github.com/isaiahagi/openspeech) |
| Status | Experimental research implementation. See the [natural-speech log](research/experiments/003-natural-speech.md) for measured results |
| Acoustic architecture | FastSpeech 2-inspired encoder/decoder with duration, frame pitch, voicing and energy predictors (unchanged since 0.1.x) |
| Acoustic parameters | 7,124,436 with the 56-entry vocabulary; `7,110,100 + 256 × V` for vocabulary size `V` |
| Vocoder | Pretrained HiFi-GAN V1 (LJSpeech, upstream jik876), 13,926,017 parameters, supplied separately; experimental V2/V3 adapters |
| Full pipeline | 21,050,453 parameters, 80.3 MiB of fp32 weights |
| Input | American English text with rule-based expansion (`openspeech-en-expand/v2`), converted to unstressed eSpeak NG IPA phones |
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

- **Current local checkpoint** (`phase-b/step-06000.pt`, selected): Phase B
  session 1, 6,000 updates on the full LJSpeech 1.1 training split (9,803
  clips, 17.5 h; about 3.8 passes). It was warm-started from Phase A
  (`quality-stage-b/step-10000.pt`: 10,000 updates on 585 clips, about one
  hour), which descends from a random initialization in 0.1.x.
- **Splits:** of 13,100 clips (23.9 h, archive SHA-256 verified), 10,377
  passed alignment. They are split by transcript into train, a 273-clip
  development set used for checkpoint selection, and a 301-clip final test
  set kept sealed in a separate file (`configs/splits/`). A newer local
  checkpoint at 22,870 updates is not the default: it tied 6,000 on the
  [Kokoro challenge](research/experiments/009-slump-22870.md) but had higher
  word error on the original dev prompts.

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
| OpenSpeech Phase A @10,000 (585 clips) | 9.1% | 3.7% | 6.8% | 0.345 | 671 MiB |
| **OpenSpeech Phase B @6,000 (selected)** | 2.3% | 1.1% | 4.6% | 0.346 | 641 MiB |
| Piper LJSpeech medium | 4.0% | 1.3% | 10.0% | 0.038 | 385 MiB |
| Kokoro-82M (af_heart) | 2.6% | 1.1% | 8.0% | 0.378 | 1,407 MiB |

- On these prompts, Phase B's automated intelligibility is level with the
  competitors'. The gaps are a few edits over 351 Whisper-normalized
  reference words, and the same prompts also chose the checkpoint. This
  does not establish equivalence or superiority. Its lower PER reflects
  training on the scorer's eSpeak phones; it does not mean better pronunciation.
- On the 273 held-out dev recordings (Whisper tiny.en), Phase B @6,000 scored
  9.1% WER and 4.6% PER, against 10.8% and 5.6% for Phase A. Pitch error
  (log-F0 MAE 0.188 → 0.165) and duration error (1.77 → 1.52 frames/phone)
  also fell.
- The full corpus removed the prosody overfitting seen on the small subset.
  The ratio of dev to training loss for pitch, voicing and energy fell from
  2.8–4.7× to 1.04–1.06×.
- The final test prompts and the full-corpus test split have not been used.
- **Human listening ratings are pending.** A blind listening kit exists, but
  no ratings have been collected, so no naturalness claim is made.

## Known limitations

- One speaker, one corpus, and continued training is still in progress.
  Rhythm is compressed at punctuation: pauses are the shortest of the
  systems measured (0.10 s mean longest pause against 0.17–0.24 s).
  Naturalness is unmeasured.
- Errors cluster in dense consonant clusters, sibilant sequences, rare words
  and short function words.
- Text expansion is rule-based. It covers currency, years, North American phone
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
