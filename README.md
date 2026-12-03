<div align="center">
  <img src="assets/logo.svg" alt="OpenSpeech logo" width="128" />
  <h1>OpenSpeech</h1>
  <p>Open-source neural speech synthesis for consumer hardware.</p>
  <p>
    <a href="LICENSE">Apache 2.0</a> ·
    <a href="MODEL_CARD.md">Model Card</a> ·
    <a href="#getting-started">Getting Started</a> ·
    <a href="#roadmap">Roadmap</a>
  </p>
  <p><strong>v0.1.0</strong> · Experimental · Untrained</p>
</div>

---

## Overview

OpenSpeech is a CPU-first research project exploring lightweight, natural-sounding English text-to-speech. Its acoustic model is trained from random initialization, with explicit modeling of duration, pitch, voicing and energy.

The current release contains source code and training infrastructure only. No trained weights, generated speech or evaluation results are available yet.

## Model specifications

| | |
| --- | --- |
| Architecture | FastSpeech 2-inspired |
| Parameters | ~7.12M (analytical estimate, excluding vocoder) |
| Language | American English |
| Sample rate | 22,050 Hz |
| Acoustic output | 80-bin log-mel spectrogram |
| Vocoder | Optional pretrained HiFi-GAN V1 |
| Framework | PyTorch |
| Hardware | CPU-first, optional CUDA training |

```text
Text → Phonemes → Acoustic model → Mel spectrogram → HiFi-GAN → WAV
```

<details>
<summary>Architecture and training objective</summary>


The model is a non-autoregressive, FastSpeech 2-inspired acoustic model. The
default configuration has three FFT blocks in each stack, 256 hidden channels,
four attention heads, and 80 output mel bins. An FFT block combines masked
self-attention with a convolutional feed-forward network and residual
connections. The analytical parameter estimate is `7,110,100 + 256 × V`, where
`V` is the number of vocabulary entries including padding and silence (about
7.12 million for 50 entries, excluding the optional vocoder). This count has not
been verified by instantiating the model.

| Stage | Tensor shape | Role |
| --- | --- | --- |
| Phone IDs and lengths | `[B, P]`, `[B]` | Zero is padding; `<sil>` is a distinct phone. |
| Embedding and encoder | `[B, P, H]` | Learn a contextual representation for each phone. |
| Duration predictor | `[B, P]` | Regress `log(1 + frames)`; use aligned counts during training. |
| Length regulator | `[B, T, H]` | Repeat each phone by its frame count; `T` is the maximum expanded length in the batch. |
| Pitch, voicing and energy | `[B, T]` each | Predict log-F0, a voicing logit and log-RMS; use actual features for decoder conditioning during training. |
| Decoder and mel projection | `[B, T, M]` | Generate natural-log mel magnitudes; the neural vocoder consumes `[T, M]` per utterance. |

`B`, `P`, `H` and `M` are batch size, padded phone length, hidden width and mel
bin count. Padding is masked in attention, throughout the predictor stacks and
in the losses. The equal-weight objective is masked mel L1, duration MSE,
voiced-frame-only pitch MSE, energy MSE and voicing binary cross-entropy.
At inference the model predicts its own durations and conditioning.

</details>

## Getting started

### Installation and hardware

Use 64-bit Python 3.10–3.12, PyTorch and a separately installed eSpeak NG shared
library. From a PowerShell prompt in the repository:

```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\python.exe -m pip install torch --index-url https://download.pytorch.org/whl/cpu
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
```

Use the virtual environment's Python for the commands below (`python` assumes
it is active). On Windows, pass `--espeak-library` with the full path to the
64-bit eSpeak NG DLL if discovery fails. Use the same eSpeak NG version for data
preparation and inference to reduce pronunciation differences.

The baseline is Windows 11 on a Ryzen 7 5700G with 16 GB of RAM. The CPU build
does not use the Radeon Vega 8 iGPU. By default training uses eight CPU threads,
four utterances per mini-batch, four mini-batches per optimizer update and zero
data-loader worker processes. The feature cache is read on demand. For
longer utterances or memory pressure, reduce `batch_size` and increase
`accumulation` before starting a run. Full-dataset training time and peak memory
are unmeasured. For a CUDA machine, install the matching PyTorch build and set
`--device cuda` during training.

## Prepare LJSpeech

Supply a local copy of [LJSpeech 1.1](https://keithito.com/LJ-Speech-Dataset/)
with `metadata.csv` and `wavs/`. Preprocessing uses the normalized text column,
normalizes Unicode and whitespace, and uses the `en-us` eSpeak backend through
`phonemizer` to produce unstressed IPA phones.

**External forced alignment is a prerequisite.** OpenSpeech converts real
phone boundaries to frame durations; it does not include an aligner or ship
alignments. Use a forced aligner such as
[Montreal Forced Aligner](https://montreal-forced-aligner.readthedocs.io/) with
an acoustic model and lexicon covering your phone inventory:

1. Align the original audio against transcripts derived from the normalized
   metadata column. Use pronunciations consistent with
   `openspeech.tokenizer.EnglishPhonemizer`, accounting for any differences
   between utterance-context and dictionary pronunciations.
2. Export one Praat TextGrid per utterance, named after the WAV stem, with a
   phone **interval** tier named `phones` (configurable). Times are seconds on
   the original recording, without trimming. Phone labels must match the
   OpenSpeech IPA token sequence one for one. If the aligner's phone inventory
   uses equivalent labels, convert them before export. An off-the-shelf MFA
   model and dictionary are not guaranteed to be compatible.
3. Preprocessing compares the non-silence labels to the expected phone sequence
   and fails with the utterance ID on missing or mismatched alignments. Empty
   labels, `sil`, `sp` and `<sil>` map to silence. Gaps are treated as silence;
   leading and trailing audio are retained. No durations are filled in from
   text or from an average phone length.

```powershell
python scripts/preprocess.py --dataset datasets/LJSpeech-1.1 --alignments alignments/ljspeech --output cache/ljspeech
```

The frontend mixes to mono, resamples to 22,050 Hz as needed, and normalizes
peak magnitude to 0.95. It caches HiFi-GAN-style reflect-padded, center-disabled
Hann STFT log-magnitude mels with a Slaney filterbank and natural log floor
`1e-5`. pYIN estimates pitch and voicing, with an RMS gate for quiet frames;
voiced pitch is `ln(F0 / 100 Hz)`, and energy is `ln(max(RMS, 1e-5))`. Pitch,
energy and mel use the same frame grid. Durations count frame centers within
each alignment interval, so they sum exactly to the mel length; a very short
phone can have a zero-frame target. Over-limit examples are logged and recorded
in the manifest. The seeded train/validation split, training vocabulary and
per-utterance `.npz` features are published together to a new cache directory.
Treat completed caches as immutable and use a new cache path when rebuilding.

## Train

```powershell
python scripts/train.py --cache cache/ljspeech --device cpu
tensorboard --logdir runs
```

Training uses AdamW, gradient accumulation and clipping, epoch-wise exponential
learning rate decay, and validation with aligned conditioning. The checkpoint
at `checkpoints/latest.pt` is atomically replaced after each completed epoch.
It contains model, optimizer, scheduler, RNG state, config, vocabulary and the
cache manifest fingerprint. To resume, supply the same config, cache and device
type; `training.epochs` may be increased. Give independent runs different
`--output` and `--log-dir` paths.

```powershell
python scripts/train.py --cache cache/ljspeech --device cpu --resume checkpoints/latest.pt
```

Pass `--config` to preprocessing and training to select an alternate YAML file.
If you change the audio frontend settings, rebuild the cache. Checkpoints from
random initialization are not distributed or used for inference.

## Inference

This command is intended for use **after** training and obtaining separate
vocoder assets:

```powershell
python scripts/inference.py --text "Hello, I'm OpenSpeech." --output samples/hello.wav
```

Defaults are `checkpoints/latest.pt`, `checkpoints/hifigan/generator_v1`, and
`checkpoints/hifigan/config_v1.json`; use `--checkpoint`, `--vocoder-checkpoint`,
and `--vocoder-config` to override them. Supply the upstream
[HiFi-GAN V1](https://github.com/jik876/hifi-gan) **22,050 Hz LJSpeech**
pretrained generator in the upstream `generator` state-dictionary format
with its matching JSON configuration. The loader checks the V1 architecture,
sample rate, FFT/window/hop sizes, mel bins and frequency limits. The JSON
does not prove which frontend was used to train a particular weight file:
use a trusted checkpoint and its original config. The output is mono 16-bit
PCM WAV. HiFi-GAN is optional for preprocessing and training.

<details>
<summary>Repository structure</summary>


```text
openspeech/
├── openspeech/
│   ├── config.py           # Typed configuration and metadata
│   ├── audio/              # Audio features and WAV output
│   ├── data/               # Alignment conversion, cache and dataset
│   ├── models/             # Acoustic network
│   ├── tokenizer/          # English phonemization and vocabulary
│   ├── training/           # Losses, training loop and checkpoints
│   └── vocoder/            # HiFi-GAN V1 adapter
├── configs/               # Default OpenSpeech 0.1 YAML
├── scripts/               # preprocess.py, train.py, inference.py
├── checkpoints/           # Local model assets (ignored)
├── samples/               # Local WAV output (ignored)
├── README.md
├── MODEL_CARD.md
├── LICENSE
├── NOTICE
├── pyproject.toml
├── requirements.txt
└── .gitignore
```

</details>

## Roadmap

- [x] Initial acoustic model architecture
- [x] Dataset preprocessing and training infrastructure
- [x] HiFi-GAN integration
- [ ] Reproducible forced alignment
- [ ] Runtime validation and CPU benchmarks
- [ ] Small-subset training and checkpoint resume
- [ ] First speech samples
- [ ] Full-corpus training and quality evaluation

Implementation milestones above are source-only and have not been runtime validated.

<details>
<summary>Current limitations</summary>

- **0.1 foundation:** Source only. No training, runtime verification, or audio
  evaluation has been performed.
- **Next:** Establish a reproducible alignment recipe on a small LJSpeech
  subset. Verify feature shapes, duration conservation, CPU training and resume,
  then compare HiFi-GAN output from reference mels versus predicted mels.
- **Later:** Train and evaluate a full-corpus baseline; measure intelligibility,
  naturalness, timing, memory and throughput before tuning the architecture.

The initial design is single-speaker American English. Out-of-vocabulary IPA
phones produce an error. Punctuation is not modeled explicitly, inference
requires short enough inputs for configured limits, and model-predicted timing
and voicing may differ from the aligned targets seen by the decoder during
training. There is no long-text segmentation or fallback vocoder.

</details>

## License

OpenSpeech source code is licensed under [Apache 2.0](LICENSE). See [MODEL_CARD.md](MODEL_CARD.md) and [NOTICE](NOTICE) for third-party assets and licensing.
