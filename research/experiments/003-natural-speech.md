# 003 — Natural speech: memory, full corpus, evaluation and competitive baselines

Status: **in progress.** This session completed Phase A on the original
585-clip dataset and acquired and verified the full corpus. It also built
the Phase B data pipeline, the evaluation and benchmark suite, and the
blind listening kits. Full-corpus preprocessing and the first 2-hour Phase B
session (6,304 updates) are complete (Section 12). Phase B continues; no
Phase C training has run. Numbers marked
*measured* come from this machine in this session. Everything else is
cited.

## 1. Hypotheses

- **H1 (memory):** the 0.1.2 run stopped because the whole system ran out
  of RAM, not because the trainer leaked. If so, a guard that saves a
  checkpoint and then pauses can avoid most stops without lowering its reserve.
- **H2 (optimization):** the 7.12M model trained on 585 clips is still
  under-optimized at update 1,252. More updates on the same data should keep
  improving held-out intelligibility for a while, then plateau or overfit,
  given 62 min of audio.
- **H3 (data):** the dominant limit on unseen-text quality is data volume
  (62 min against 24 h available), not parameter count. Phase B tests this.
  The architecture stays fixed until a sufficiently trained full-corpus
  baseline exists.
- **H4 (frontend):** some unseen-text errors come from the text frontend
  (eSpeak misreading numbers, currency and street abbreviations), not from
  the acoustic model. These can be fixed deterministically, at no compute cost.

## 2. Literature review

Every source below was checked against the original paper, official repository
or model card on 2026-12-03. Speed and quality figures are the authors' claims,
measured on their hardware.

| System | Source | Text and duration | Waveform | Parameters (source) | License |
| --- | --- | --- | --- | --- | --- |
| FastSpeech 2 | Ren et al., ICLR 2021, [arXiv 2006.04558](https://arxiv.org/abs/2006.04558) | G2P phonemes; MFA durations; pitch (CWT spectrogram), energy and duration predictors | Pretrained Parallel WaveGAN | ~27M (Table 7) | No official code; [ming024/FastSpeech2](https://github.com/ming024/FastSpeech2) is MIT and unofficial |
| VITS | Kim et al., ICML 2021, [arXiv 2106.06103](https://arxiv.org/abs/2106.06103) | IPA via phonemizer with interspersed blanks; MAS plus stochastic duration predictor | End-to-end (decoder ≈ HiFi-GAN V1) | 36.3M (Matcha-TTS Table 1) | [Code MIT](https://github.com/jaywalnut310/vits) |
| Piper | [OHF-Voice/piper1-gpl](https://github.com/OHF-Voice/piper1-gpl) (successor to archived MIT [rhasspy/piper](https://github.com/rhasspy/piper)) | Embedded eSpeak NG; VITS training code | End-to-end ONNX | Not published; we counted ONNX initializers (Section 9) | Code GPL-3.0 (piper1-gpl); voice repo tagged MIT; LJSpeech voice cards cite public-domain data |
| StyleTTS 2 | Li et al., NeurIPS 2023, [arXiv 2306.07691](https://arxiv.org/abs/2306.07691) | Phonemizer plus phoneme-level BERT; differentiable upsampler; style diffusion; WavLM SLM discriminator | iSTFTNet (LJSpeech), 24 kHz | Not stated | [Code MIT](https://github.com/yl4579/StyleTTS2); listeners must be told the weights' speech is synthetic |
| Kokoro-82M | [hexgrad/Kokoro-82M](https://huggingface.co/hexgrad/Kokoro-82M) | misaki G2P, with eSpeak NG fallback for English OOD words; decoder-only release, no diffusion | ISTFTNet-style decoder, 24 kHz | 82M (card) | Apache-2.0 code and weights |
| Matcha-TTS | Mehta et al., ICASSP 2024, [arXiv 2309.03199](https://arxiv.org/abs/2309.03199) | eSpeak IPA; MAS; OT conditional flow matching decoder | HiFi-GAN LJ_V1 | 18.2M | MIT code |
| HiFi-GAN | Kong et al., NeurIPS 2020, [arXiv 2010.05646](https://arxiv.org/abs/2010.05646) | — | GAN vocoder | V1 13.92M; V2 0.92M; V3 1.46M | [Code MIT](https://github.com/jik876/hifi-gan); no explicit license for the pretrained weights |

Other techniques considered: Glow-TTS / MAS ([2005.11129](https://arxiv.org/abs/2005.11129)),
FastPitch phone-averaged pitch ([2006.06873](https://arxiv.org/abs/2006.06873)),
Conformer blocks ([2005.08100](https://arxiv.org/abs/2005.08100)),
iSTFTNet ([2203.02395](https://arxiv.org/abs/2203.02395)), Vocos ([2306.00814](https://arxiv.org/abs/2306.00814)),
MB-iSTFT-VITS ([2210.15975](https://arxiv.org/abs/2210.15975)), Grad-TTS ([2105.06337](https://arxiv.org/abs/2105.06337)),
JETS ([2203.16852](https://arxiv.org/abs/2203.16852)), LightSpeech ([2102.04040](https://arxiv.org/abs/2102.04040)),
PortaSpeech ([2109.15166](https://arxiv.org/abs/2109.15166)), the RAD-TTS aligner
([2108.10447](https://arxiv.org/abs/2108.10447)) and the Tacotron 2 residual post-net ([1712.05884](https://arxiv.org/abs/1712.05884)).

**What transfers to OpenSpeech under a CPU-only budget:**

1. **Data first.** Every system in the table trains on the full 24 h
   LJSpeech corpus or more. OpenSpeech 0.1.2 used 4.3% of it. Phase B
   closes this gap before any architecture change.
2. **Over-smoothing comes from the L1/L2 mel objective.** FastSpeech 2,
   Matcha-TTS (flow matching), VITS and StyleTTS 2 (adversarial plus
   SLM discriminators) all add something beyond a regression loss to
   restore spectral detail. The cheapest CPU option is a
   **residual post-net** (Tacotron 2) and/or **multi-resolution
   spectral losses**. Adversarial and diffusion objectives cost far
   more compute per update. They stay Phase C candidates, gated on
   measured over-smoothing in the full-corpus baseline.
3. **Phone-averaged pitch and energy** (FastPitch) predict one value per
   phone rather than per frame. The predictor gets a simpler, less noisy
   target, and prosody control becomes easier. OpenSpeech's per-frame
   predictors explain the held-out pitch/voicing gap seen in 002. This is
   a strong first ablation.
4. **Alignment.** MAS-based systems (VITS, Matcha, Glow-TTS) learn
   alignments jointly and avoid an external aligner's 24% rejection rate.
   OpenSpeech keeps its external CTC aligner for now: it works, it is
   validated, and switching would confound the Phase B data comparison.
5. **Vocoder.** iSTFTNet and Vocos-style decoders are several times
   cheaper than HiFi-GAN V1 on CPU. The vocoder dominates OpenSpeech's
   inference time (Section 9). This is the clearest efficiency target,
   but it needs vocoder training, so it is out of scope here.
6. **Text frontend.** Kokoro's dedicated G2P (misaki) and StyleTTS 2's
   PL-BERT show how much pronunciation and prosody depend on the frontend.
   OpenSpeech's eSpeak frontend had measurable number and abbreviation
   failures. Section 6 fixes the deterministic ones.

## 3. Previous model weaknesses (from 002 and this session's listening)

- Held-out text-only error at update 1,252 was 13.81% PER / 19.57% WER,
  measured on only four clips. The three original unseen demonstration
  sentences still scored 20–100% WER.
- Variance predictors fit seen data well but generalized poorly. Held-out
  log-F0 MAE was 3.8× the seen value, and replacing reference prosody with
  predicted prosody alone raised held-out WER from 52% to 98% at
  Stage A update 1,000.
- Mel quantiles were compressed in both tails, the signature of an L1-trained
  decoder that averages away detail.
- Training stopped twice on system memory pressure (Section 4).

## 4. Memory bottleneck (H1)

*Measured* at session start, before any OpenSpeech process ran:

| Quantity | Value |
| --- | ---: |
| Physical RAM | 15,747 MiB |
| Available RAM (psutil) | ~1,990–2,400 MiB |
| Committed memory | 35.3 GB against a 44.4 GB commit limit |
| Page file in use / peak | 6.3 GB / 17.2 GB |
| `claude` processes | 27 (3.8 GB working set, 8.5 GB private) |
| MCP helper processes | 11× playhead-mcp Python (~575 MiB private each), 12× blender-mcp, 11× video-vision, 11× claude-mem |
| Browsers | Brave (16 processes, 2.6 GB working set), Edge WebView2 (0.9 GB) |

**Diagnosis.** The 0.1.2 trainer peaked at 942 MiB. Its working set stayed
flat across sessions, and this session's telemetry shows the same
(Section 7). The free memory that ran out belonged to the rest of the
system. About 13 concurrently open Claude Code sessions each start their
own set of MCP servers, which keeps roughly 35 GB committed on a 16 GB
machine. Available RAM therefore swings with foreground activity. The two
earlier stops line up with that: once when the 2.1 GB evaluation process
(wav2vec2-large plus Whisper) overlapped training, and once at 435 MiB
available with nothing else from OpenSpeech running. H1 is supported. No
trainer leak was found.

**Changes (no Windows settings changed, no applications terminated):**

- `openspeech/training/monitor.py`: `MemoryGuard` keeps the original 640 MiB
  reserve and 2,500 MiB process cap. Under pressure the trainer now saves a
  checkpoint first, then waits (up to `--pressure-wait`, default 900 s) for
  reserve + 384 MiB to return. It continues if memory recovers and stops
  cleanly if it does not. Every pause is logged.
- `telemetry.jsonl`, written every 25 updates, records process RSS, peak
  working set, private bytes and system available RAM, alongside learning
  rate, gradient norm, loss components and throughput.
- Workloads are staged: training, alignment (wav2vec2-large, ~1.5 GB),
  feature extraction and recognizer-based evaluation never run at the same
  time. Recognizers in the scorer load one at a time and are released
  between passes.
- **Recommendation for the user:** close idle Claude Code sessions before
  long runs. Each one keeps ~0.5–0.9 GB of MCP helpers committed. This is
  the single largest RAM lever on this machine. It was not done
  automatically, because those are the user's applications.

## 5. Dataset acquisition (full LJSpeech 1.1)

*Measured.*

| Check | Result |
| --- | --- |
| Source | https://data.keithito.com/data/speech/LJSpeech-1.1.tar.bz2 (official page: https://keithito.com/LJ-Speech-Dataset/) |
| Archive | 2,748,572,632 bytes |
| SHA-256 | `be1a30453f28eb8dd26af4101ae40cbf2c50413b1bb21936cbcdc6fae3de8aa5`, identical to the checksum pinned in torchaudio's `datasets/ljspeech.py` (the official page publishes none) |
| Extraction | Python `tarfile` with the `data` filter (no path traversal or special files) |
| Metadata rows / WAV files | 13,100 / 13,100; no orphans, no missing files, no duplicates |
| Format | All 22,050 Hz mono PCM16 |
| Integrity rejections | 0 (no unreadable, silent, implausible-length or clipped clips; no full-scale samples) |
| Total audio | 86,117.08 s = **23.921 h**; durations 1.11–10.10 s |
| License | "public domain in the US (and most likely other countries as well)" (official page) |
| Byte-identity with the earlier 950-clip download | Spot check identical (`LJ003-0271`) |

Original transcripts are untouched in `metadata.csv` (both columns are kept).
Training phonemizes the corpus's normalized column, as in 0.1.2.

### Splits (frozen before alignment, from metadata alone)

`python -m scripts.prepare_corpus split` (seed 1337) writes
`configs/splits/ljspeech-full-{test,dev}.txt`. These are committed so every
later run uses identical lists.

- **Final test: 400 candidates.** No test clip, and no clip sharing a
  normalized transcript with one, comes from the earlier 950-clip download
  (its 585 training clips, its 65 validation clips, its rejections, or its
  unscreened clips). The test set also excludes all fixed evaluation clips.
  It is reserved for release evaluation and is not used for model selection.
- **Development: 315 candidates.** These are the 65 earlier validation
  clips, which include the 4 fixed held-out and 6 extra cross-check clips,
  plus 250 new random transcript groups. Dev drives validation loss and
  checkpoint selection.
- **Train:** every other accepted clip, including the earlier 585.

Clips the aligner rejects drop out of their split. A test or dev clip whose
phones never occur in training is excluded and logged; it is never moved
into training. A unit test enforces disjointness.

### Evaluation prompts

`configs/eval_prompts.json` holds 64 original prompts: 8 required showcase
sentences, 28 development and 28 final. They cover conversational, long,
question, number, date, abbreviation, technical, difficult, punctuation,
repetition and phonetic-cluster cases. `scripts/check_prompt_leakage.py`
found **no exact match and no shared 6-word sequence** against all 13,100
corpus transcripts.

### Alignment and features (resumable)

`scripts/prepare_corpus.py` replaces the temp-directory, all-or-nothing flow
of 0.1.2:

- **align** uses the same pinned wav2vec2 phone CTC model and the same gates:
  greedy PER ≤ 35%, mean phone peak ≥ 0.25, lowest phone peak ≥ 0.003. It
  writes each TextGrid atomically, then appends a decision line to
  `decisions.jsonl`. A rerun skips decided clips. The 854 decisions from the
  950-clip run (650 accepted, 204 rejected, identical gates) were reused.
- **features** runs pYIN, mel and energy extraction in worker processes, and
  checks duration conservation (Σ durations = mel frames) and finiteness for
  every clip. Archives are written atomically, so an interruption loses only
  in-flight clips. Bit-identical archives from the 0.1.2 cache are reused
  when their durations match exactly.
- **manifest** builds the vocabulary from training phones only and records
  rejection reasons, accepted duration and per-split statistics in `stats.json`.

## 6. Text frontend (H4)

*Measured* eSpeak NG failures on the evaluation prompts:

| Input | eSpeak reading |
| --- | --- |
| `$37.50` | "dollar thirty seven point five zero" |
| `Maple St.` / `Elm Ave.` | "Maple saint" / "Elm ahvay" |
| `1998` | "nineteen hundred ninety eight" |
| `2026` | "two thousand twenty six" |
| `555 0142` | "five hundred fifty five zero one four two" |

`openspeech/tokenizer/normalize.py` (`openspeech-en-expand/v1`) expands
currency, years 1100–2099, 3+4-digit phone numbers, and street suffixes
that come after a capitalized name and before a lowercase word, punctuation
or the end of the text. "Bury St. Edmunds" and "St. Louis" keep eSpeak's
"Saint". The expansion is applied at inference only
(`EnglishPhonemizer(expand=True)`). Applied to all 13,100 normalized LJSpeech
transcripts it changes **0**, so training phones, vocabularies and
checkpoint compatibility are unaffected. The text-frontend identifier in
checkpoints is unchanged.

## 7. Phase A — continuing the 0.1.2 checkpoint on its original 585 clips (H2)

**Setup.** This resumes `checkpoints/quality-stage-b/step-01252.pt` with an
unchanged configuration (`configs/openspeech_0.1.2_quality.yaml`), cache
(`cache/ljspeech-950-screened`, 585 train / 65 validation clips, 56-symbol
vocabulary), schedule (constant 3e-4 after a 40-update warmup, 0.2 variance
loss weights, prosody ramp), seed 1337, 6 threads, batch 2. Provenance
matching makes the resume refuse any change.

```powershell
python -m scripts.train_quality --cache cache/ljspeech-950-screened --output checkpoints/quality-stage-b --resume checkpoints/quality-stage-b/step-01252.pt --steps 10000 --interval 500 --milestones 2500 5000 --max-seconds 7100
```

*Measured* session (`checkpoints/quality-stage-b/session-10000.json`):

| Quantity | Value |
| --- | ---: |
| Updates | 1,252 → **10,000** (8,748 this session; stop reason "target reached") |
| Optimizer time / wall time | 4,990 s / 6,143 s |
| Throughput | **0.570 s/update** |
| Peak trainer working set | **972 MiB** (flat through the run) |
| Memory-pressure pauses | 5, totalling 1,090 s; lowest system availability 292 MiB; every pause recovered |
| Pre-clip gradient norm | 0.42–1.97; 0 clipped updates; no non-finite values |

H1 is confirmed in practice. The 0.1.2 trainer would have ended this session
at the first of five pressure events. The new guard saved a checkpoint,
waited and resumed each time.

**Validation (all 65 clips, reference-conditioned, unweighted):**

| Update | Mel MAE | Duration | Pitch | Energy | Voicing | Total |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1,252 (start) | 0.810 | 0.071 | 0.047 | 0.420 | 0.372 | 1.726 |
| 2,500 | 0.778 | 0.068 | 0.047 | 0.398 | 0.387 | 1.678 |
| 3,500 | 0.767 | 0.070 | 0.048 | 0.414 | 0.410 | 1.708 |
| 5,000 | 0.765 | 0.070 | 0.054 | 0.419 | 0.465 | 1.773 |
| 7,500 | **0.760** | 0.069 | 0.053 | 0.425 | 0.533 | 1.840 |
| 10,000 | 0.770 | 0.069 | 0.057 | 0.431 | 0.582 | 1.909 |

At update 10,000 the windowed *training* losses were mel 0.605, duration
0.021, pitch 0.017, energy 0.153 and voicing 0.124. Against validation,
the variance heads overfit badly (voicing 4.7×, pitch 3.4×, energy 2.8×,
duration 3.3×). Validation mel plateaued from update 3,500. Total
validation loss bottomed at 2,500 and then rose. Full telemetry, every 25
updates, is in `telemetry.jsonl`.

### Text-only evaluation (fully predicted durations, pitch, energy and pauses)

**Development prompts** (8 showcase + 28 dev; Whisper base.en word/character
error, wav2vec2 phone error against eSpeak phones). Benchmark directory:
`Desktop/OpenSpeech Research/Benchmark Results/dev-2026-12-03/`.

| Checkpoint | WER | CER | PER | Showcase WER |
| --- | ---: | ---: | ---: | ---: |
| 0.1.2 update 1,252 | 25.6% | 14.0% | 18.8% | 33.3% |
| Phase A 2,500 | 13.4% | 5.7% | 10.8% | 5.0% |
| Phase A 5,000 | **8.8%** | 4.9% | 7.8% | 6.7% |
| Phase A 7,500 | 9.7% | 4.0% | 8.3% | 8.3% |
| Phase A 10,000 | 9.1% | **3.7%** | **6.8%** | 3.3% |

**Ten held-out development recordings** (the 4 fixed held-out clips and the
6 cross-check clips from 002), fed as text only (no alignment pauses), with
Whisper tiny.en for continuity with 002:

| Checkpoint | Held-out PER / WER | Seen PER / WER | Duration MAE (frames/phone) | Voiced log-F0 MAE | Predicted / reference length |
| --- | ---: | ---: | ---: | ---: | ---: |
| 1,252 | 11.4% / 23.8% | 8.8% / 16.0% | 2.00 | 0.166 | 0.926 |
| 2,500 | 8.7% / 28.7% | 7.1% / 20.0% | 1.88 | 0.175 | 0.921 |
| 5,000 | 7.4% / 14.7% | 8.8% / 0.0% | 1.88 | 0.194 | 0.985 |
| 7,500 | **5.9% / 11.2%** | 6.2% / 4.0% | 1.84 | 0.186 | 0.954 |
| 10,000 | 6.4% / 12.6% | 5.3% / 0.0% | **1.81** | 0.186 | 0.978 |

**Selection.** Update **10,000** was selected
(`checkpoints/quality-stage-b/selected.json`). It ranks first or second on
all five development intelligibility measures (rank sum 8, against 10 for
7,500 and 12 for 5,000). It is statistically indistinguishable from 7,500
on 291 words and 10 clips, and no human listening has separated them. The
final test prompts and the full-corpus test split were not used. Every
checkpoint is preserved.

**Findings.**

1. More optimization on the same 62 minutes kept improving text-only
   intelligibility well after the loss curves stopped helping. Dev WER fell
   from 25.6% to about 9% by update 5,000, then flattened. Mel loss alone
   would have picked a different checkpoint, and a total-loss criterion would
   have stopped at 2,500. This is why selection uses recognition metrics.
2. Prosody generalization got *worse* even as intelligibility improved.
   Held-out log-F0 error rose from 0.166 to 0.186–0.194 and voicing BCE rose
   steadily. On 585 clips the frame-level pitch/voicing/energy predictors
   memorize. Recognition proxies are fairly insensitive to intonation, so
   rising pitch error barely registers in WER. It is audible, though:
   questions do not rise reliably (`show-03`, `show-06`, `dev-06..08`).
3. Following the user's direction, Phase A will not be extended. Whether the
   full corpus fixes the prosody overfitting (H3) is tested before any
   architecture change.

Remaining errors on update 10,000 cluster in dense consonant clusters
("thrifty thrushes thrived" → "thrifty brushes fried"), sibilant sequences
("sixth sheikh's sixth sheep"), rare words ("Worcestershire", "colonel")
and short function words ("pass me" → "best be"). Some measured WER
comes from the scorer, not the speech: the reference is the raw prompt,
so "March 3rd" → "March 3" and "U.S." → "US" count as errors. This affects
every system equally and the comparison stays fair; scoring against the
expanded text is a recommended refinement.

## 8. Training throughput (benchmarked before adoption)

`scripts/benchmark_training.py`, 12 timed updates per setting after 2
warm-up updates, real cache, idle CPU, PyTorch 2.15.0+cpu. Output in
`Benchmark Results/training-throughput-2026-12-03.json`.

| Threads | Batching | Clips/update | Padding | s/update | Target frames/s |
| ---: | --- | ---: | ---: | ---: | ---: |
| 6 | random, 2 clips (0.1.2) | 2.0 | 13.1% | 0.453 | 2,626 |
| 8 | random, 2 clips | 2.0 | 13.1% | 0.476 | 2,499 |
| 6 | random, 4 clips | 4.0 | 29.9% | 0.992 | 2,122 |
| 6 | bucketed, 2,000 frames | 3.2 | 2.1% | 0.665 | 2,522 |
| 6 | **bucketed, 4,000 frames** | 6.1 | 7.5% | 1.142 | **2,927** |
| 8 | bucketed, 4,000 frames | 6.1 | 7.5% | 1.176 | 2,842 |
| 6 | bucketed, 8,000 frames | 10.7 | 9.1% | 2.221 | 2,785 |
| 8 | bucketed, 8,000 frames | 10.7 | 9.1% | 3.069 | 2,016 |

**Adopted for Phase B:** 6 threads with 4,000-frame length buckets (+11.5%
frames/s over the 0.1.2 layout, with 3× the clips per update). Random
batches of 4 lose throughput to padding (30%). Eight threads is slower on
this 8-core/16-thread CPU, and much slower for large batches; the most
likely cause is SMT and memory-bandwidth contention. The cache keeps
per-clip uncompressed `.npz` files that are loaded lazily.
Data loading was not a measurable cost, so memory-mapping was not adopted.
Reduced precision and `torch.compile` were not adopted: there is no
measurement showing a CPU benefit for this model, and correctness risk
comes first.

## 9. Competitive benchmark (independently measured)

All systems ran on this PC under identical conditions: the 36 showcase + dev
prompts, text only, 4 threads, one untimed warm-up sentence. One scorer
applied identical recognizers to every output. Nothing below comes from
published results. Commands and pinned revisions: `benchmarks/README.md`.
Per-prompt data: `results.csv`; summaries: `results.json`, `summary.csv`.

| System | Params (total) | Acoustic params | fp32 weights | Rate | WER | CER | PER | RTF | Peak RAM |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **OpenSpeech @10,000** | 21.06M | **7.12M** | 80.3 MiB | 22.05 kHz | 9.1% | 3.7% | 6.8% | 0.345 | 671 MiB |
| Piper LJSpeech medium | 15.65M | n/a (end-to-end) | 60.6 MiB | 22.05 kHz | 4.0% | 1.3% | 10.0% | **0.038** | **385 MiB** |
| Piper LJSpeech high | 28.31M | n/a | 108.9 MiB | 22.05 kHz | 5.1% | 1.7% | 10.5% | 0.198 | 449 MiB |
| Kokoro-82M (af_heart) | 81.81M | n/a | 312.1 MiB | 24 kHz | **2.6%** | **1.1%** | 8.0% | 0.378 | 1,407 MiB |

OpenSpeech total = 7.12M acoustic + 13.93M HiFi-GAN V1. Piper parameters were
counted from ONNX initializers, Kokoro's from the loaded PyTorch modules.
RTF is compute seconds divided by audio seconds; lower is faster.

| System | Mean peak | Mean RMS | Prompts with full-scale samples | Lead / trail silence | Longest pause | s/word |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| OpenSpeech @10,000 | 0.654 | 0.076 | 0 | 0.12 / 0.11 s | 0.11 s | 0.389 |
| Piper medium | 1.000 | 0.125 | 36 | 0.01 / 0.10 s | 0.17 s | 0.379 |
| Piper high | 1.000 | 0.140 | 36 | 0.01 / 0.10 s | 0.20 s | 0.382 |
| Kokoro af_heart | 0.404 | 0.048 | 0 | 0.32 / 0.49 s | 0.24 s | 0.412 |

**Interpretation, limited to what was measured:**

- **Intelligibility.** OpenSpeech's word error is about 2.3× Piper medium's
  and 3.5× Kokoro's on these 36 prompts. Piper medium is the closest
  comparison: same LJSpeech speaker, same eSpeak frontend, same sample rate.
  It has 2.2× OpenSpeech's acoustic parameter count and was trained on the
  full corpus for 1,000 epochs (its model card). OpenSpeech has seen 62
  minutes.
- **PER.** OpenSpeech scores lowest. This metric compares the wav2vec2 phone
  transcription with eSpeak phones, and OpenSpeech is trained to reproduce
  exactly those phones. It does not show better pronunciation than
  Piper or Kokoro.
- **Speed and memory.** HiFi-GAN V1 makes up most of OpenSpeech's
  inference cost. Piper medium is about 9× faster with about 57% of the
  RAM. OpenSpeech's acoustic model is the smallest of the four. Its total
  pipeline is larger than Piper medium's.
- **Pauses.** OpenSpeech inserts the shortest internal pauses (0.11 s mean
  longest pause, against 0.17–0.24 s), consistent with its compressed
  rhythm on punctuation.
- **Clipping.** Piper produces full-scale samples on every prompt. Listening
  copies are RMS-normalized, so this does not bias the listening test.
- **Naturalness has not been measured.** The blind listening kit (Section
  10) is ready; human ratings are pending.

**No claim is made that OpenSpeech outperforms any competitor.**

## 10. Human listening evaluation — pending

`Desktop/OpenSpeech Research/Listening Evaluation/kit-2026-12-03/` is a
self-contained offline page (`kit/index.html`). Each listener rates 36
anonymized clips on 1–5 scales for naturalness, clarity, pronunciation,
rhythm and overall preference. The clips are the 8 showcase prompts from
OpenSpeech @10,000, OpenSpeech 0.1.2 @1,252, Piper medium and Kokoro, plus 4
real LJSpeech recordings as anchors.

- Clips are RMS-normalized and resampled to 22.05 kHz, so sample rate cannot
  identify a system.
- File names are random tokens, and the order is shuffled per listener.
- The answer key is in `key.json`, outside the kit folder.
- `python -m scripts.score_listening "<kit folder>"` aggregates the returned
  `ratings-*.json` files into means with 95% intervals.

A second kit, `kit-2026-12-03-phase-b/` (36 clips, same seed and
protocol), compares Phase B @6,000, Phase A @10,000, Piper medium and
Kokoro, with the same 4 real anchors. The anchors are dev recordings, absent
from both the Phase B training set and the final test split.

Status of both kits: **pending: 0 listeners, no ratings collected.** No
subjective score is reported anywhere in this log.

## 11. Audio samples

`C:\Users\izzyi\OneDrive\Desktop\OpenSpeech Research\` — every folder has a
`SOURCES.txt` naming the exact system, checkpoint or weights, conditioning
and normalization.

- `OpenSpeech 0.2.0/phase-b-update-6000 (selected)/`: 36 prompts from the
  selected Phase B checkpoint. `phase-b-update-3000/` and
  `phase-b-update-6304/` hold the other candidates, and
  `phase-a-update-10000/` the Phase A selection.
- `Previous Models/`: 0.1.2 @1,252, Phase A @2,500 / 5,000 / 7,500, and
  byte-identical copies of the earlier session's comparison WAVs.
- `Competitor Samples/`: Piper medium and high, Kokoro af_heart.
- `Reference Audio/ljspeech-dev-recordings/`: four real development recordings
  and their HiFi-GAN copy-synthesis, the vocoder's quality ceiling.
- `Benchmark Results/`: raw and normalized outputs, synthesis and score JSON/CSV,
  and the training-throughput benchmark.
- `Listening Evaluation/`: the blind kit described in Section 10.

All OpenSpeech audio here was synthesized from text only.

## 12. Phase B — full-corpus baseline, session 1 (H3)

### Corpus preparation

Forced alignment of the 12,246 remaining clips took 14,426 s, about 1.18 s
per clip once uncontended; the 854 decisions from the earlier 950-clip run
were reused. Then came features (3 workers, 0.40 s/clip wall time, about
70 minutes) and the manifest (`cache/ljspeech-full/stats.json`).

| | Clips | Audio |
| --- | ---: | ---: |
| LJSpeech 1.1 metadata | 13,100 | 23.9 h |
| Alignment accepted | 10,377 (79.2%) | 18.5 h |
| Rejected: weak forced path (mean or minimum phone posterior gate) | 2,712 | |
| Rejected: greedy phone error above 35% | 11 | |
| **Train** | **9,803** | **17.5 h** (5.42M frames) |
| Dev (model selection) | 273 of 315 | 29 min |
| Final test (sealed) | 301 of 400 | 32 min |

The final test clips live only in `cache/ljspeech-full/test-split.json`,
which neither training nor selection reads; overlap with the training cache
is zero. A manifest bug was caught in a dry run before the real run: the
first version put test clips in the training manifest, so the loader would
have refused it (Section 14). The vocabulary is the same 56 phones as
Phase A, so the warm start added no new symbols.

### Training session 1

`configs/openspeech_0.2.0_full.yaml`, unchanged architecture, warm start from
Phase A @10,000 (migration check passed), fresh AdamW, peak LR 3e-4,
500-update warmup, cosine toward 50,000 updates, 4,000-frame buckets, 6
threads.

| | |
| --- | --- |
| Updates | 6,304 (time limit, 7,100 s wall, 7,001 s optimizer) |
| Passes over the training set | about 3.8 |
| Speed | 1.11 s/update, 2,968 frames/s |
| Gradient norm | 0.22–1.67, no clipped updates, no non-finite values |
| Memory | peak working set 1,463 MiB; no pressure pauses; at least 2,833 MiB always available |

Dev validation (reference-conditioned, 273 clips):

| Update | Mel | Duration | Pitch | Energy | Voicing |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 0 (Phase A @10,000) | 0.772 | 0.067 | 0.056 | 0.412 | 0.561 |
| 500 | 0.729 | 0.057 | 0.044 | 0.374 | 0.342 |
| 1,000 | 0.709 | 0.056 | 0.044 | 0.353 | 0.333 |
| 2,000 | 0.686 | 0.053 | 0.044 | 0.345 | 0.333 |
| 3,000 | 0.673 | 0.052 | 0.043 | 0.341 | 0.327 |
| 4,000 | 0.673 | 0.051 | 0.043 | 0.345 | 0.329 |
| 5,000 | 0.656 | 0.051 | 0.042 | 0.339 | 0.325 |
| 6,000 | **0.644** | **0.050** | **0.042** | 0.338 | 0.327 |

### H3: the full corpus removes the prosody overfitting

Ratio of dev loss to training loss (training loss averaged over the last
500 updates):

| | Duration | Pitch | Energy | Voicing |
| --- | ---: | ---: | ---: | ---: |
| Phase A @10,000 (585 clips) | 3.3× | 3.4× | 2.8× | 4.7× |
| Phase B @6,000 (9,803 clips) | 1.03× | 1.04× | 1.05× | 1.06× |

The train/dev gap that drove the Phase A pitch and voicing regression has
essentially gone, with no architecture change. **H3 is supported.** The
phone-level pitch and energy ablation planned for Phase C is no longer
needed to fix overfitting. It may still help expressiveness and is
deprioritized.

### Text-only evaluation

**36 dev and showcase prompts** (same benchmark directory and scorer as
Section 9):

| System | WER | CER | PER |
| --- | ---: | ---: | ---: |
| Phase A @10,000 | 9.1% | 3.7% | 6.8% |
| Phase B @500 | 8.8% | 4.0% | 5.8% |
| Phase B @1,000 | 6.0% | 2.6% | 5.0% |
| Phase B @2,000 | 6.3% | 2.3% | **3.8%** |
| Phase B @2,500 | 5.7% | 2.1% | 4.1% |
| Phase B @3,000 | 2.8% | 1.5% | 4.3% |
| Phase B @4,000 | 4.0% | 1.8% | 4.5% |
| Phase B @5,000 | 4.3% | 1.5% | 4.2% |
| **Phase B @6,000** | **2.3%** | **1.1%** | 4.6% |
| Phase B @6,304 | 3.4% | 1.4% | 4.6% |
| Piper LJSpeech medium | 4.0% | 1.3% | 10.0% |
| Kokoro-82M (af_heart) | 2.6% | 1.1% | 8.0% |

RTF (0.338–0.355) and peak RAM (624–642 MiB) are unchanged from Phase A.
The mean longest pause stays at 0.10–0.11 s, against 0.17–0.24 s for the
competitors.

**273 dev recordings** (all held out from every OpenSpeech run; text only;
Whisper tiny.en; prosody against the real recordings;
`Benchmark Results/phase-b-dev-recordings-2026-12-03.json`):

| Checkpoint | WER (4,430 words) | PER | Duration MAE | Voiced log-F0 MAE | Energy MAE | Voicing accuracy | Predicted / reference length |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Phase A @10,000 | 10.79% | 5.59% | 1.766 | 0.188 | 0.465 | 0.833 | 0.987 |
| Phase B @3,000 | 8.78% | **4.50%** | 1.566 | 0.166 | 0.424 | 0.856 | 0.948 |
| **Phase B @6,000** | 9.14% | 4.64% | 1.518 | **0.165** | **0.421** | 0.855 | 0.963 |
| Phase B @6,304 | **8.74%** | 4.66% | **1.508** | 0.175 | 0.424 | **0.857** | 0.964 |

Phase B improves every measure against Phase A on these recordings. Its
gains are smaller than on the short prompts. Whisper tiny.en on long
19th-century court sentences has its own error floor, which was not
measured on the original recordings.

**Selection:** update **6,000**
(`checkpoints/phase-b/selected.json`). Across the seven development
measures its rank sum is 12.5, against 14 for 3,000 and 15.5 for 6,304. The
three candidates are within sampling noise on the 273-clip set; 6,000 leads
on the prompts and on held-out pitch error. The final test prompts and the
test split were not used.

**Interpretation, limited to what was measured.** On the 36 dev prompts,
Phase B @6,000 has the lowest word error measured here: 2.3%, against 2.6%
for Kokoro and 4.0% for Piper medium. On roughly 290 words those
differences are 1–5 words. The same prompts also chose the checkpoint, which
biases its score down. This is evidence of parity in automated
intelligibility on these prompts, **not** a claim that OpenSpeech
outperforms Kokoro or Piper. Naturalness is unmeasured: a new blind kit
(Section 10) is ready, with ratings pending. An unbiased comparison needs the
sealed final prompts, which are reserved for the end of Phase B.

### Remaining Phase B plan

Continue with `--resume checkpoints/phase-b/step-06304.pt` in 2-hour
sessions (about 6,000 updates each). Evaluate on dev every session, and use
the final set once, when Phase B ends.

## 13. Model-size direction (Nano / Small / Base)

The evidence does not yet justify a larger model:

- The 7.12M acoustic model is data-limited (Section 7). Its train losses keep
  falling while validation diverges. Adding parameters would widen that gap
  until data volume grows.
- The pipeline's speed and memory cost is dominated by HiFi-GAN V1 (13.9M
  parameters, the largest compute share), not by the acoustic model. For
  CPU deployment, a lighter vocoder (iSTFTNet/Vocos-style) is likely to
  improve the quality-per-compute ratio more than a larger acoustic model.
- **Nano (7–10M) stays the active line.** Small (15–30M) becomes worth
  testing only if the full-corpus Nano baseline plateaus on development
  intelligibility *and* its train/dev gap closes, meaning it is
  capacity-limited rather than data-limited. Base (50–80M) is out of scope
  for this hardware: by extrapolation from the throughput above, roughly
  7–10× the per-update cost.

## 14. Failed or abandoned steps (not concealed)

- The first competitor run failed. misaki's runtime download of spaCy's
  `en_core_web_sm` installed outside the competitor environment. I installed
  the official 3.8.0 wheel explicitly and the rerun succeeded.
- The first scoring run crashed after both recognition passes, on an
  off-by-one in the summary CSV fields. Per-item results had already been
  written. I fixed the bug and added per-system score caching so a rerun
  does not repeat recognition.
- My first street-suffix rule changed 3 LJSpeech transcripts ("Bury St.
  Edmunds", "Giltspur St. Compter"). I narrowed it to unambiguous contexts,
  verified it changes 0 transcripts, and added a test.
- The first benchmark recorded OpenSpeech's vocoder as 9,633 parameters.
  Inside `torch.inference_mode()`, removing weight-norm left the convolution
  weights as plain tensors, so `.parameters()` counted only the biases. The
  true HiFi-GAN V1 count is 13,926,017 (state dict; matches the paper's
  13.92M). The stored synthesis JSON was corrected and annotated, and
  the counter now uses the state dict.
- Phase A was not run past 10,000 and will not be extended (user decision,
  supported by Section 7).
- The first `prepare_corpus manifest` wrote the final-test clips into the
  training manifest, which `load_manifest` rejects. A dry run on the partly
  aligned corpus caught it before the real run. Test clips now go to a
  separate `test-split.json`.
- The 273-clip evaluation of Phase A @10,000 was first refused because its
  checkpoint came from a different cache. `evaluate_quality --cross-cache`
  now allows this when the vocabulary is identical, and still checks that
  every held-out clip is absent from that checkpoint's own training IDs.

## 15. Reproducibility

- **Code.** Branch `main`, commit recorded in the release notes.
  Seeds: 1337 for training and splits, 2026 for the listening kit.
- **Environment.** Windows 11, Python 3.12.15, torch 2.15.0+cpu, numpy 2.5.4,
  librosa 0.11.0, transformers 4.57.6, phonemizer 3.6.0, espeakng-loader 0.2.4,
  psutil 7.2.2.
- **Competitor environment.** kokoro 0.9.4, misaki 0.9.4, piper-tts 1.8.0,
  onnxruntime 1.32.0, spaCy 3.8.18 with en_core_web_sm 3.8.0.
- **Recognizers.**
  - `facebook/wav2vec2-lv-60-espeak-cv-ft@ae45363bf3413b374fecd9dc8bc1df0e24c3b7f4`
  - `openai/whisper-tiny.en@87c7102498dcde7456f24cfd30239ca606ed9063`
  - `openai/whisper-base.en@911407f4214e0e1d82085af863093ec0b66f9cd6`
- **Data.** Dataset SHA-256 in Section 5. Frozen splits in `configs/splits/`.
  Prompts in `configs/eval_prompts.json`. 10-clip held-out list in
  `configs/dev_heldout_eval.json`.
- **Checkpoints** (local, not distributed):
  `checkpoints/quality-stage-b/step-{01252…10000}.pt`, plus pressure
  checkpoints at 4,562, 5,015, 5,026, 5,053 and 6,090.

```powershell
# Evaluation used in this log
python -m scripts.synthesize_prompts --checkpoint checkpoints/quality-stage-b/step-10000.pt --system openspeech-a10000 --output "<bench>"
python -m scripts.evaluate_quality --checkpoint checkpoints/quality-stage-b/step-10000.pt --cache cache/ljspeech-950-screened --fixed configs/dev_heldout_eval.json --modes text --word-dataset datasets/ljspeech-950 --output samples/phase-a-eval/step-10000
python -m scripts.score_benchmark "<bench>"
python -m scripts.benchmark_training --cache cache/ljspeech-950-screened --output "<bench>/../training-throughput.json"
```

## 16. Remaining limitations and next experiments

1. **Continue Phase B** with `--resume checkpoints/phase-b/step-06304.pt` in
   2-hour sessions toward 25,000 updates. Evaluate on the dev prompts and the
   273 dev recordings each session, then decide on 50k+. 6,304 of the
   50,000–100,000-update target is done.
2. **Use the sealed final set once** at the end of Phase B, for an unbiased
   comparison with Piper and Kokoro.
3. **Collect real listening ratings** with `kit-2026-12-03-phase-b` before
   any naturalness claim.
4. **Rhythm at punctuation:** pauses are still the shortest of the systems
   measured (0.10 s mean longest pause). Measure pause placement against the
   dev recordings, then consider punctuation-aware pause modeling as the
   first Phase C ablation. H3 removed the need for the phone-level prosody
   ablation as an overfitting fix.
5. **Optional control:** fresh initialization at a matched 6,000 updates on
   the full corpus, to separate the warm-start effect from the data effect.
6. **Scorer refinement:** score WER against the expanded text, measure
   Whisper's floor on the original dev recordings, and add a stronger
   English ASR as a second opinion.
7. **Efficiency:** evaluate a lighter vocoder. It dominates CPU inference
   time and RAM.
