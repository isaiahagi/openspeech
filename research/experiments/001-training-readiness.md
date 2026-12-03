# 001 — OpenSpeech 0.1.1 training readiness

## Objective and setup

Check that real, aligned LJSpeech recordings can drive an end-to-end CPU
learning experiment, and separately check whether the pretrained vocoder
inverts reference log-mels. This is an overfit experiment with no claim about
generalization, intelligibility, or naturalness.

- Windows 11, AMD Ryzen 7 5700G (8 cores / 16 logical threads), 15.38 GiB
  visible physical RAM. Radeon Vega 8 was not used.
- Local Python 3.12.15 virtual environment with PyTorch 2.15.0+cpu,
  librosa 0.11.0, phonemizer 3.6.0, eSpeak NG 1.52.0, Transformers 4.57.6,
  and psutil 7.2.2. Dependency compatibility check passed.
- Unchanged default acoustic architecture: hidden width 256, three encoder
  and three decoder FFT blocks, four heads, convolutional FFN width 768 and
  predictor width 192. The runtime test counted 7,122,900 trainable parameters
  with a 50-entry vocabulary.
- [Experiment config](../../configs/openspeech_0.1.1_experiment.yaml):
  CPU FP32, six threads, batch size 2, no accumulation beyond one
  mini-batch per update, AdamW at `3e-4`, gradient clipping at 1.0, seed 1337.

## Dataset and alignment

The official [LJSpeech 1.1](https://keithito.com/LJ-Speech-Dataset/) release is
US public domain. The subset extractor bounded the request to a 32 MiB prefix
of the official 2,748,572,632-byte archive. It retained 50 matched recordings;
all 50 were 22,050 Hz mono PCM16 with nonempty original and normalized
transcripts. This was archive order, not a representative or stratified sample.

The pinned Apache-2.0
[Facebook wav2vec2 eSpeak CTC checkpoint](https://huggingface.co/facebook/wav2vec2-lv-60-espeak-cv-ft)
at `ae45363bf3413b374fecd9dc8bc1df0e24c3b7f4` accepted 35/50 clips. The
15 rejections all had at least one forced-path phone posterior below 0.003.
Accepted greedy phone error ranged from 1.9% to 14.3% (rounded). The CTC
decoding grid is 20 ms; blank gaps are partitioned between phones unless
acoustic evidence supports silence. Confidence rules establish useful
screening, not human-verified boundaries.

The TextGrid importer checked exact eSpeak phone order and duration sum
against the mel-frame count. Preprocessing retained all 35 accepted clips
and assigned 31 to training and 4 to validation. All cached mels had 80
bins; the cache validated pitch, energy and voicing lengths against the
mel frame counts. Features were finite and unvoiced pitch targets were zero.

| Split | Clips | Mel-frame range | Voiced frames | Vocabulary |
| --- | ---: | ---: | ---: | ---: |
| Train | 31 | 115–829 | 9,802 / 15,850 | 54 shared entries |
| Validation | 4 | 185–597 | 1,011 / 1,501 | 54 shared entries |

## Reference-mel vocoder reconstruction

Used the HiFi-GAN authors' official `LJ_V1` generator and its V1 settings
from the [upstream repository](https://github.com/jik876/hifi-gan), where the
authors publish the pretrained generator as open source alongside MIT-licensed
code. We did not redistribute the checkpoint. The generator SHA-256 was
`bb4b0cb7f9df59b8e57bb2e51a1bede57b43e9f0454863e3971c491f255505e4`.

Measured source `LJ007-0048`: 4.245 s and 365 × 80 log-mel values. The result,
`samples/reference_reconstruction.wav`, was 93,440 mono PCM16 samples at
22,050 Hz (4.238 s), peak 0.9078 and RMS 0.1460. Wall time, including loading
and feature extraction, was 13.87 s on eight threads. Re-extracting log-mels
from the reconstructed PCM gave mean absolute error **0.1896** against the
source mels. A greedy phone-recognition check with the frozen wav2vec2
model gave **2.56% phone error** on the original and **5.13%** on the
reconstruction. This is a single-clip diagnostic, not a listening study.
**This is vocoder reconstruction from a recording's measured features; no
OpenSpeech acoustic model was used.**

## Runtime checks and problems found

Four CPU tests passed for model initialization, the parameter count, masked
forward/backward and gradients, predicted duration expansion, loss counts,
checkpoint round trip, TextGrid verification, and invalid inference input.
A separate compact-model smoke test on the real 31/4 cache resumed the
epoch trainer from epoch 1/update 1 through epoch 2/update 2. Those updates
are separate from the benchmark below.

- Logging IPA through the machine's CP1252 console initially raised a Unicode
  error. UTF-8 mode (`$env:PYTHONUTF8='1'`) worked, and alignment failure logs
  escape unsupported console characters.
- The Hugging Face global-cache layout attempted to create a Windows symlink
  without the necessary privilege. A repository-local download directory
  worked without administrator rights or system-setting changes.
- eSpeak word-count warnings on punctuated inputs were noisy for this
  phone-only pipeline. Alignment still checks the flattened IPA sequence.

## 16-clip overfit benchmark

Ran `python scripts/overfit.py --cache cache/ljspeech-50`. The fixed 16-clip
subset was taken from the seeded training split. The model had **7,123,924
trainable parameters** with the 54-entry vocabulary. Losses were measured
on the same training clips before and after the run, in eval mode with
reference durations, pitch and energy. The held-out split was not scored.

| Loss | Before update 1 | After update 100 |
| --- | ---: | ---: |
| Mel MAE | 4.82134 | 1.16918 |
| Duration MSE | 17.69369 | 0.08437 |
| Voiced pitch MSE | 3.49966 | 0.04789 |
| Energy MSE | 10.44974 | 0.31958 |
| Voicing BCE | 0.86177 | 0.29822 |
| **Total** | **37.32621** | **1.91923** |

- Completed **100 optimizer updates** in **45.87 s** of training
  (**0.4587 s/update**); **49.22 s** in total including evaluation and
  checkpoint verification.
- Peak Windows working set was **776.88 MiB**; peak sampled RSS was
  **730.22 MiB**. No time or memory limit was hit.
- Loss and gradient norms stayed finite. Pre-clip gradient norm ranged
  from **3.82 to 585.40**; all 100 updates were clipped at 1.0.
  The large raw norms warrant monitoring and tuning in a longer run.
- `checkpoints/overfit_001.pt` reloaded with bitwise-equal model tensors.
  It is an inference experiment checkpoint. The local metrics JSON
  includes the 16 clip IDs.
- Throughput-only extrapolation: 13,100 clips at batch size 2 and no
  accumulation would take about **50 minutes per epoch / 83 hours for
  100 epochs** at this speed. This assumes all clips are usable and the
  pilot's time per update holds. It excludes preprocessing, validation
  and checkpoint overhead and is not a full-corpus benchmark.

## Acoustic model-generated audio

These runs used `checkpoints/overfit_001.pt` with predicted durations,
voicing, pitch, energy and mels. HiFi-GAN rendered those predicted mels.
No recording or reference features entered either synthesis run.

| Local WAV | Text | Samples at 22,050 Hz | Peak / RMS | Greedy phone error |
| --- | --- | ---: | ---: | ---: |
| `samples/first_speech_seen.wav` | Some of the worst and most extensive burglaries were planned there. (`LJ003-0271`, in the overfit set) | 93,184 (4.226 s) | 0.33069 / 0.04200 | 75% |
| `samples/first_speech_unseen.wav` | This is a test. (absent from the 16 training transcripts; all phones occurred there) | 26,112 (1.184 s) | 0.56363 / 0.06706 | 90% |

Both were non-silent 16-bit mono PCM WAV files. The original recording
of the seen sentence scored 4.55% phone error by the same method.
The large gap shows that falling reference-conditioned loss did not
translate to accurate free-running phone recognition in these attempts.
The scores are from one greedy phoneme recognizer, not human judgments
of intelligibility or naturalness.

## Limitations and next steps

Inspect accepted CTC boundaries by hand on a stratified set, including
punctuation, pauses and pronunciation variants. Then run a longer,
checkpointed CPU pilot with held-out free-running synthesis. Measure
intelligibility and timing separately from reference-conditioned mel
loss, and remeasure throughput on representative utterance lengths before
committing to full-corpus training.
