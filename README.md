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
  <p><strong>v0.1.2</strong> · Experimental · Speech-quality research</p>
  <img src="assets/banner.png" alt="openspeech" width="100%" />
</div>

---

## Overview

OpenSpeech is a CPU-first research project exploring lightweight, natural-sounding English text-to-speech. Its acoustic model is trained from random initialization, with explicit modeling of duration, pitch, voicing and energy.

This release adds controlled acoustic conditioning comparisons, fixed
seen/held-out synthesis evaluation and a resumable quality trainer. See
the [speech-quality experiment](research/experiments/002-speech-quality.md)
for measured results and the [readiness run](research/experiments/001-training-readiness.md)
for the 0.1.1 baseline. No weights or audio are distributed with this repository.

The 1,000-update diagnostic run reduced fixed-set phone error from 80.53%
to 6.19% on seen clips and from 90.06% to 33.15% on held-out clips with
predicted acoustic conditioning. These comparisons retained aligned pause
tokens. The expanded 585-clip run reached 1,252 updates and **13.81%
phone error / 19.57% word error** on four fixed text-only held-out
sentences. These are automated pilot measurements; unseen examples
still contain errors.

## Model specifications

| | |
| --- | --- |
| Architecture | FastSpeech 2-inspired |
| Parameters | 7,123,924 verified for the experiment's 54-entry vocabulary (excluding vocoder) |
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
connections. The parameter count is `7,110,100 + 256 × V`, where `V` is the
number of vocabulary entries including padding and silence.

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

Use 64-bit Python 3.10–3.12 and CPU PyTorch. From a PowerShell prompt at the
repository root, the `readiness` extra installs the local eSpeak NG wheel,
alignment dependencies and benchmark memory monitor:

```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\python.exe -m pip install torch --index-url https://download.pytorch.org/whl/cpu
.\.venv\Scripts\python.exe -m pip install -e ".[readiness]"
.\.venv\Scripts\python.exe -m pip check
```

Use the virtual environment's Python for the commands below (`python` assumes
it is active). Base installation (`pip install -r requirements.txt`) still works
with a separately installed eSpeak NG shared library. On Windows, use a 64-bit
DLL and pass `--espeak-library` with its full path if discovery fails. Use the
same eSpeak NG version for alignment, preprocessing and inference.

The baseline is Windows 11 on a Ryzen 7 5700G with 16 GB of RAM. The CPU build
does not use the Radeon Vega 8 iGPU. By default training uses eight CPU threads,
four utterances per mini-batch, four mini-batches per optimizer update and zero
data-loader worker processes. The feature cache is read on demand. For
longer utterances or memory pressure, reduce `batch_size` and increase
`accumulation` before starting a run. Full-dataset training time and peak memory
are unmeasured. For a CUDA machine, install the matching PyTorch build and set
`--device cuda` during training.

## Prepare LJSpeech

The subset tool extracts the first 50 matched clips in archive order from a
32 MiB HTTP range of the official, US public-domain
[LJSpeech 1.1](https://keithito.com/LJ-Speech-Dataset/) archive. It refuses a full
response. For a larger pilot, `--count 950 --max-mib 320` requests a
bounded archive prefix and still refuses unsliced responses. You can also
supply any local LJSpeech folder with `metadata.csv`
and `wavs/`.

The alignment command downloads a pinned
[wav2vec2 eSpeak CTC model](https://huggingface.co/facebook/wav2vec2-lv-60-espeak-cv-ft)
(1.26 GB of weights, stored under `cache/ctc/`), then runs it in FP32 on CPU.
It phonemizes the normalized metadata with the same unstressed en-US IPA
frontend used by inference. Punctuation is handled by eSpeak during
phonemization; it is not a phone label. The aligner finds the highest-scoring
CTC path for the expected phones in each real recording. It splits short CTC
blank gaps between adjacent phones and marks sustained quiet blank spans as
silence. The boundaries are frame-resolution estimates from acoustic evidence.

Each rejected clip is recorded in `report.json`. The default gate rejects
unknown phones, more than 35% greedy phone error, or a forced path with
geometric mean phone-peak posterior below 0.25 or any phone peak below 0.003.
An accepted alignment passes a round trip through the TextGrid reader; that
does not certify exact boundaries. Preprocessing reads the explicit
`accepted.csv` and checks the label sequence and frame conservation again.
External alignments (e.g. MFA) are also supported if their `phones` intervals
use matching IPA labels, original WAV times, and `sil`, `sp` or empty labels
for pauses. For external alignments covering the whole dataset, omit
`--metadata`. To reuse a compatible alignment report for the same audio
and transcripts, pass `--reuse` with its directory. The aligner checks the
model revision and confidence gate and revalidates each copied TextGrid.

```powershell
python scripts/fetch_ljspeech_subset.py
python scripts/align_ljspeech.py --dataset datasets/ljspeech-50 --output alignments/ljspeech-50
python scripts/preprocess.py --config configs/openspeech_0.1.1_experiment.yaml --dataset datasets/ljspeech-50 --alignments alignments/ljspeech-50 --metadata alignments/ljspeech-50/accepted.csv --output cache/ljspeech-50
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
To recover temporary `.npz` files after an interrupted feature build, pass
`--reuse-features` with the feature directory from the **same audio and
frontend settings**. OpenSpeech revalidates durations, dimensions and
values before reusing each archive.
Pass `--validation-ids` with one WAV stem per line when expanding the cache
to preserve existing held-out clips. The vocabulary is built from the
training split; extra validation clips are selected without removing the
last training example for any phone. Duplicate normalized transcripts stay
in the same split. Train a fresh model on a different vocabulary.

## Train

### Speech-quality experiment

Start with the existing 35-clip pilot cache and a short staged run:

```powershell
python scripts/train_quality.py --cache cache/ljspeech-50 --clips 16 --steps 1000 --interval 500 --milestones 100 300 --output checkpoints/quality-stage-a
python scripts/evaluate_quality.py --checkpoint checkpoints/quality-stage-a/step-01000.pt --cache cache/ljspeech-50 --output samples/quality-stage-a --modes reference predicted_timing predicted_prosody free text --word-dataset datasets/ljspeech-50
```

`train_quality.py` records loss and resource use, saves numbered checkpoints
with optimizer and RNG state, and enforces a session budget under two hours.
Use `--resume` with the original configuration, cache, and clip count to
continue from a numbered checkpoint. Do not transfer the checkpoint to a
new vocabulary. The evaluator writes per-clip audio, common-scale mel
panels and a JSON report. The `text` mode has no alignment-supplied pauses.
`--word-dataset` optionally downloads the pinned, CPU-only Whisper tiny.en
recognizer (about 151 MB) solely to measure automated word error. The
default phoneme recognizer is the existing eSpeak CTC model.

After a successful diagnostic gate, prepare an expanded cache before
starting a fresh pilot. Keep the fixed evaluation recordings out of training:

```powershell
python scripts/fetch_ljspeech_subset.py --count 950 --max-mib 320 --output datasets/ljspeech-950
python scripts/align_ljspeech.py --dataset datasets/ljspeech-950 --output alignments/ljspeech-950 --cpu-threads 4
(Get-Content configs/quality_eval.json -Raw | ConvertFrom-Json).held_out | Set-Content -Encoding utf8 cache/quality-validation-ids.txt
python scripts/preprocess.py --config configs/openspeech_0.1.2_quality.yaml --dataset datasets/ljspeech-950 --alignments alignments/ljspeech-950 --metadata alignments/ljspeech-950/accepted.csv --validation-ids cache/quality-validation-ids.txt --output cache/ljspeech-950
```

### Readiness baseline and epoch trainer

To repeat the bounded CPU experiment (16 training clips, batch size 2, six
threads, up to 100 optimizer updates or 30 minutes), use the 0.1.1 experiment
configuration and the subset cache above:

```powershell
python scripts/overfit.py --cache cache/ljspeech-50
```

The experiment writes an inference checkpoint and JSON metrics under
`checkpoints/`. For normal epoch-based training and resume, use `train.py`:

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

To check the vocoder separately, reconstruct a recording from its measured
mels with `python scripts/reconstruct_reference.py <reference.wav>`. This
does not run the OpenSpeech acoustic model.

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
├── scripts/               # Subset, alignment, preprocessing, training and inference
├── tests/                 # CPU and alignment runtime checks
├── research/experiments/  # Experiment logs
├── assets/                # README logo and banner
├── brand/                 # Logo files (SVG, PNG, favicons)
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
- [x] Reproducible forced alignment on a pilot subset
- [x] Acoustic runtime validation and reference-mel vocoder reconstruction
- [x] Small-subset training, checkpoint round trip, and epoch resume smoke test
- [x] First local seen/unseen synthesis attempts
- [ ] Full-corpus training and quality evaluation

See the [experiment log](research/experiments/001-training-readiness.md) for
the scope and results of the pilot.

<details>
<summary>Current limitations</summary>

- Alignment confidence gates can reject legitimate pronunciation variants.
- Overfit results only assess optimization on a handful of clips. They do
  not establish free-running speech quality or generalization.
- A full-corpus run and a formal speech-quality evaluation are future work.

The initial design is single-speaker American English. Out-of-vocabulary IPA
phones produce an error. Punctuation is not modeled explicitly, inference
requires short enough inputs for configured limits, and model-predicted timing
and voicing may differ from the aligned targets seen by the decoder during
training. There is no long-text segmentation or fallback vocoder.

</details>

## Brand

The logo is a block speech bubble with a sound wave, with the name set in
[Bruno Ace](https://fonts.google.com/specimen/Bruno+Ace) (SIL Open Font
License). Files are in [`brand/`](brand/):

| Use | File |
| --- | --- |
| Icon | [`mark-dark.svg`](brand/mark-dark.svg) |
| Icon and name | [`lockup-dark.svg`](brand/lockup-dark.svg) |
| Name only | [`wordmark-dark.svg`](brand/wordmark-dark.svg) |
| Favicon | [`favicon.ico`](brand/favicon.ico), [`favicon.svg`](brand/favicon.svg) |
| Social preview (1280×640) | [`social-preview.png`](brand/social-preview.png) |

The icon, lockup and wordmark also come in `light`, `transparent-white` and
`transparent-black` versions, each as SVG and PNG. The font is outlined in
the SVG files, so it does not need to be installed.

## License

OpenSpeech source code is licensed under [Apache 2.0](LICENSE). See [MODEL_CARD.md](MODEL_CARD.md) and [NOTICE](NOTICE) for third-party assets and licensing.
