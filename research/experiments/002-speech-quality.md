# 002 — OpenSpeech speech quality and generalization

## Setup and baseline

Windows 11, Ryzen 7 5700G (8 cores / 16 logical threads), 16 GB RAM.
Acoustic training used CPU FP32. The FastSpeech 2-inspired architecture and
HiFi-GAN V1 frontend are unchanged. Experiment 001 used 16 clips and 100
updates (0.459 s/update, 776.88 MiB peak working set), with 75% seen and 90%
unseen greedy phone error on two individual text-input samples.

For this experiment, `configs/quality_eval.json` fixes three training clips
and four independent validation clips. The ablations use the same phone
sequence, including alignment-supplied silence tokens, across all four
conditions. In the predicted-timing/reference-prosody condition, pitch,
energy and voicing are sampled within each phone on the new duration grid.
The comparison skips that condition for any utterance where a predicted
phone would need reference conditioning from a zero-frame target. For mel
MAE, variable-length predictions are warped back to reference durations
within each phone. **Text** mode, when reported, removes alignment-derived
pauses and adds boundary silence exactly as the text inference CLI does;
its mel MAE is left undefined.

## Diagnostic findings on the 0.1.1 checkpoint

| Conditions | Seen PER | Held-out PER | Seen mel MAE | Held-out mel MAE |
| --- | ---: | ---: | ---: | ---: |
| Reference durations and prosody | 79.65% | 90.06% | 1.192 | 1.220 |
| Predicted durations, reference prosody | 79.65% | 88.40% | 1.204 | 1.220 |
| Reference durations, predicted prosody | 80.53% | 87.85% | 1.220 | 1.263 |
| Fully predicted acoustics | 80.53% | 90.06% | 1.231 | 1.260 |

Phone error is total greedy phoneme edits divided by total target phones;
it is not a human listening score. The very high error with all oracle
conditions pins the main observed failure at update 100 on acoustic mel
prediction rather than exclusively on duration or prosody drift. The
limited checkpoint and sample size do not establish a general ranking of
failure modes.

| Diagnostic (utterance mean) | Seen | Held out |
| --- | ---: | ---: |
| Duration MAE, mel frames/phone | 2.096 | 2.490 |
| Voiced log-F0 MAE on reference grid | 0.177 | 0.223 |
| Log-energy MAE on reference grid | 0.401 | 0.540 |
| Voicing accuracy | 87.36% | 83.23% |
| Reference / predicted voiced fraction | 59.31% / 65.84% | 66.86% / 72.10% |
| Fully predicted waveform RMS | 0.0492 | 0.0465 |

Mean source seen mel quantiles (5/50/95%) were −8.21/−4.81/−1.43;
prediction quantiles were −6.93/−4.90/−1.66. Both tails narrowed, consistent
with smoothed, low-contrast mels. On the same seen sentence `LJ003-0271`,
`samples/v012_reference.wav` was **85,504 samples**, peak **0.8934** and RMS
**0.1138** at 22,050 Hz. It is HiFi-GAN reconstruction using measured mels;
no acoustic model ran. Baseline diagnostic audio, mel panels and per-clip
JSON are under `samples/quality-baseline/` (ignored).
Visually, the baseline's panels preserved broad timing bands but lost
much of the fine structure visible in the source. By update 500 the same
clip showed more distinctive spectral shapes, though finer detail remained
blurred compared with the source.

The pinned Whisper tiny.en recognized the entire `LJ003-0271` reference-mel
reconstruction (0/11 word edits). On the fixed baseline clips, word error
was 100% seen in both modes and 263.04% reference-conditioned /
165.22% fully predicted held out. Rates above 100% reflect insertions
and ASR repetition; they are not an intelligibility scale.
The baseline text-only mode gave **81.42% seen / 87.29% held-out PER**
and **100.00% / 95.65% WER**.

Acoustic spot check, not a manual boundary annotation: inspected TextGrid
spans in `LJ003-0271`, `LJ007-0048`, `LJ029-0180` and `LJ015-0136`.
Median speech-phone spans were 80–100 ms with an observed 20–240 ms range.
Silence spans had waveform RMS 0.0008–0.0073, versus utterance RMS
0.0641–0.0756. The pauses have energy support; the phone boundaries still
inherit the resolution and biases of CTC.

Keeping the original confidence thresholds, the new rejection diagnostics
exposed two low-confidence glottal stops (`ʔ`): the weakest phone peaks
were 2.414e−5 in `LJ004-0044` and 4.771e−5 in `LJ004-0130`, even though
greedy utterance PER was 6.1% and 14.6%. Overall PER alone would have
admitted those suspect phone boundaries. Neither was relabeled.

## Stability changes

On the first two cached clips at baseline initialization, measured individual
pre-clip gradient norms were **6.06 mel, 456.36 duration, 148.75 pitch,
321.27 energy, 3.95 voicing**. Training-set target mean ± SD was
2.105 ± 0.415 for `log1p` duration, 0.714 ± 0.227 for voiced log-F0,
−3.007 ± 1.402 for log-RMS and −4.974 ± 2.048 across log-mel bins and frames.
Variance objectives were dominating at initialization, especially duration
and energy. This is a first-batch measurement, not a per-step attribution.

The quality trainer centers output biases on training-only target means
(per bin for mels, log odds for voicing), starts their weights at 0.1× the
original random scale, and gives each variance loss weight 0.2 relative to
mel L1. It keeps AdamW and the 3e−4 peak learning rate; warmup reaches that
rate at update 40. The diagnostic clip threshold is 5.0, with an independent
stop for three consecutive pre-clip norms over 100. A deterministic
schedule ramps predicted prosody to 80% of mini-batches over 200 updates,
retaining aligned durations and keeping the auxiliary heads supervised by
their own losses. Loss comparisons below use the original unweighted metrics
with reference conditioning, not the weighted training objective.

Nine CPU tests passed. On the real cache, a compact diagnostic model
resumed from update 2 to 4 with bitwise-identical weights to a matched
uninterrupted run. This checks resume mechanics, not acoustic quality.

## Diagnostic training

The 16 Stage A recordings reuse the 0.1.1 training subset; the four fixed
held-out clips are excluded from optimizer updates. Advancement requires
clear improvement in fully predicted seen speech, supported by recognition
of a majority of seen words, and no substantial worsening on fixed
held-out phone error. A low mel loss alone is insufficient.

At a matched 100 updates, the new checkpoint's fully predicted phone
error was **77.88% seen / 84.53% held out**, and phone-warped mel MAE was
**0.909 / 1.104**. Compared with the baseline's **80.53% / 90.06% PER**
and **1.231 / 1.260 MAE**, this improved mel fitting earlier without
establishing recognizable speech.

| Checkpoint | Seen fully predicted PER | Held-out fully predicted PER | Seen / held-out mel MAE | Seen / held-out WER |
| --- | ---: | ---: | ---: | ---: |
| 0.1.1, update 100 | 80.53% | 90.06% | 1.231 / 1.260 | 100.00% / 165.22% |
| Stage A, update 100 | 77.88% | 84.53% | 0.909 / 1.104 | — |
| Stage A, update 300 | 16.81% | 49.17% | 0.653 / 1.040 | — |
| Stage A, update 500 | 9.73% | 44.20% | 0.578 / 1.041 | 20.00% / 86.96% |
| Stage A, update 1,000 | 6.19% | 33.15% | 0.459 / 1.049 | 0.00% / 69.57% |

The 500-update seen recognition result met the diagnostic gate (most
seen words recognized, seen PER below 40%, and held-out PER below the
baseline). The high held-out WER still showed weak generalization.

Stage A completed **1,000 updates** on **94.654 s** of original audio across
16 clips, with **7,123,924 trainable parameters**. It took **809.78 s** of
optimizer-loop time and **817.20 s** wall time (0.810 s/update; data preparation
ran concurrently for part of the session). Peak process working set was
**803.34 MiB**. Pre-clip norms were 0.373–2.815; zero updates exceeded the
new 5.0 threshold. The original run's 100/100 clipping used a 1.0 threshold,
so percentages are not directly comparable; the raw maximum fell from
585.40. Checkpoints were saved at updates 100, 300, 500 and 1,000.

| Updates | Total loss | Mel MAE | Duration MSE | Voiced pitch MSE | Energy MSE | Voicing BCE |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 0 | 4.4769 | 1.4683 | 0.2257 | 0.0643 | 2.0502 | 0.6684 |
| 100 | 1.4921 | 0.8698 | 0.0462 | 0.0266 | 0.2802 | 0.2693 |
| 300 | 0.8222 | 0.6191 | 0.0061 | 0.0065 | 0.0944 | 0.0962 |
| 500 | 0.6063 | 0.5108 | 0.0030 | 0.0034 | 0.0462 | 0.0429 |
| 1,000 | 0.4140 | 0.3766 | 0.0015 | 0.0029 | 0.0217 | 0.0113 |

| Update-1,000 condition | Seen PER | Held-out PER | Seen WER | Held-out WER |
| --- | ---: | ---: | ---: | ---: |
| All reference conditioning | 3.54% | 28.18% | 0.00% | 52.17% |
| Predicted durations, reference prosody | 5.31% | 27.07% | 0.00% | 63.04% |
| Reference durations, predicted prosody | 6.19% | 32.60% | 0.00% | 97.83% |
| Fully predicted, with aligned pause tokens | 6.19% | 33.15% | 0.00% | 69.57% |
| Text-equivalent phones, no aligned pause tokens | 11.50% | 34.81% | 16.00% | 108.70% |

On the reference grid, final seen / held-out duration MAE was
0.202 / 1.880 frames per phone; voiced log-F0 MAE was 0.045 / 0.169;
log-energy MAE was 0.095 / 0.504; voicing accuracy was 99.81% / 80.73%.
The better seen fit did not carry over uniformly. At update 1,000,
substituting predicted prosody alone raised held-out WER from 52.17%
to 97.83%, versus 63.04% when substituting predicted timing alone.
These diagnostic conditions did not combine monotonically, and even
with all oracle inputs held-out WER was high.
At four threads, test mean text-mode real-time factors (CPU inference
seconds divided by audio seconds, acoustic model plus vocoder) were
0.636 seen and 0.700 held out. The evaluation process peaked at
2,093.28 MiB with recognizers loaded; this is separate from training RAM.

## Local audio samples

The five new WAVs and all three 0.1.1 WAVs were copied byte-for-byte to
**Desktop → OpenSpeech Audio Comparison**. Each new file is 22,050 Hz
mono PCM16. All acoustic samples used only text and OpenSpeech's
predictions. The seen sample uses Stage A update 1,000; the three final
unseen samples use the expanded update-1,252 checkpoint. None of the three
example sentences matched a normalized transcript in the 950 downloads.

| Local WAV | Source | Duration | RMS | CTC PER | Whisper WER |
| --- | --- | ---: | ---: | ---: | ---: |
| `samples/v012_reference.wav` | Recorded `LJ003-0271` mels → HiFi-GAN | 3.878 s | 0.1138 | 2.27% | 0% |
| `samples/v012_seen.wav` | Training sentence `LJ003-0271` as text | 4.052 s | 0.1047 | 4.55% | 0% |
| `samples/v012_unseen_short.wav` | Hello, welcome to OpenSpeech. | 2.032 s | 0.0485 | 40.00% | 100% |
| `samples/v012_unseen_medium.wav` | Artificial intelligence can learn how to generate human speech. | 3.924 s | 0.0455 | 15.91% | 33.33% |
| `samples/v012_unseen_question.wav` | How are you doing today? | 1.637 s | 0.0401 | 84.62% | 20% |

The exact seen sentence was recognized correctly. The final unseen samples
improved on Stage A's respective WERs of **150%, 100%, and 60%**, but errors
remain, especially on the short example and phone-level recognition of the
question. Stage A's original unseen WAVs are preserved in
`samples/quality-a1000/`. No human listening test was run.

On matched text from experiment 001, the seen sentence went from **75% to
4.55% PER**. “This is a test.” went from **90% to 60% PER**, but both
versions scored **100% WER**. The updated version's matched unseen
diagnostic is `samples/quality-a1000/matched_v011_unseen.wav`.

## Expanded dataset

Downloaded 950 original recordings with the official archive's bounded
320 MiB HTTP range. The alignment process reached its 25-minute command
limit after reporting **854 decisions**. Recovered its completed TextGrids
and accompanying logged decisions without lowering the confidence gates.
Of the screened clips, **650 passed (76.11%)** and **204 were rejected**:
203 for a weak forced path and one for high greedy phone error. The
remaining **96 were unscreened** and were not treated as rejections or
used for training. The accepted original audio totaled **4,166.62 seconds
(69 min 27 s)**.

The recovered inputs are under `alignments/ljspeech-950-screened/`.
Preprocessing revalidated the TextGrids and reserved the four fixed
held-out clips. A separate check confirmed that every cached duration
sum matched the mel frame count, that pitch/energy/mel values were finite,
and that no normalized transcript crossed the split. After the initial
feature job hit its command timeout, 546 completed archives were recovered
and checked against the same audio, settings and frame-level targets;
104 clips were extracted anew. The resulting local cache is
`cache/ljspeech-950-screened/`.

| Split | Clips | Original audio | Mel frames | Frames per clip |
| --- | ---: | ---: | ---: | ---: |
| Train | 585 | 3,744.67 s (62 min 25 s) | 322,180 | 95–866 |
| Validation | 65 | 421.95 s (7 min 02 s) | 36,304 | 185–855 |

The vocabulary increased from 54 to 56 entries. Stage B initialized a
fresh model with **7,124,436 trainable parameters**; only the embedding
gained parameters. `aɪɚ` and `iə` were added, and `/ɑːɹ/` appeared 108
times in the expanded training split.

## Expanded pilot

The first **500 updates** took **277.15 s** of optimizer-loop time
(**0.554 s/update**) and **283.19 s** wall time. Peak RAM was
**942.21 MiB**. Pre-clip norms ranged from **0.557 to 3.820** with no
clipping. Across all 65 validation clips, unweighted total loss declined
from **4.6477 to 1.8337** and mel MAE from **1.4860 to 0.8775**.

| Stage B update 500 condition | Seen PER | Held-out PER | Seen WER | Held-out WER |
| --- | ---: | ---: | ---: | ---: |
| All reference conditioning | 33.63% | 43.65% | 68.00% | 78.26% |
| Fully predicted, with aligned pause tokens | 31.86% | 39.23% | 72.00% | 60.87% |
| Text-equivalent phones | 27.43% | 40.33% | 80.00% | 71.74% |

The first expanded checkpoint improved fixed held-out **text** word error
relative to Stage A (108.70% → 71.74%) but worsened phone error
(34.81% → 40.33%). On the three short/medium/question demonstration
sentences, its WERs were 200%, 122.22%, and 60%, versus Stage A's
150%, 100%, and 60%. The benchmark improvement did not generalize to
those three examples. Those separate diagnostics are under
`samples/quality-b500/`.

The second Stage B session resumed from update 500, then stopped and
checkpointed at **824** when system memory fell below the 640 MiB
reserve during a concurrent recognition run. It completed 324 more
updates in **205.99 s** (0.636 s/update), with **921.19 MiB** peak
training working set and no clipping. It was below both the 1,000-second
time limit and the training process's own RAM cap. Validation after the
recognizer exited gave **1.8184 total loss / 0.8560 mel MAE** across all
65 clips. The trainer now records which guard stopped it.

| Stage B update 824 condition | Seen PER | Held-out PER | Seen WER | Held-out WER |
| --- | ---: | ---: | ---: | ---: |
| All reference conditioning | 13.27% | 18.23% | 28.00% | 50.00% |
| Fully predicted, with aligned pause tokens | 16.81% | 16.57% | 28.00% | 45.65% |
| Text-equivalent phones | 15.93% | 17.68% | 36.00% | 34.78% |

To cross-check the four fixed held-out sentences, six additional validation
clips spanning the remaining clip-length quantiles were also held fixed:
`LJ021-0176`, `LJ009-0020`, `LJ005-0028`, `LJ024-0049`, `LJ015-0028`,
and `LJ014-0309`. From update 500 to 824, their text-only PER/WER fell from
**41.81% / 65.98%** to **20.40% / 35.05%**. The consistent held-out gains
cleared the gate for a separately budgeted continuation with no recognizer
running alongside training.

## Extended training and stop

The continuation resumed at update 824. It saved update 1,000 and
stopped at update **1,252** when only **435 MiB** of system RAM remained,
despite running train and recognition separately. It saved optimizer and
RNG state in `checkpoints/quality-stage-b/step-01252.pt`. Further training
was left stopped after the repeated memory-pressure events; no full-corpus
training was started.

The last session ran **428 updates** in **314.89 s** of optimizer-loop
time (**0.736 s/update**) and **319.13 s** wall time, reaching **935.42 MiB**
peak process working set with zero clipping. Across all expanded sessions,
optimizer-loop time was **798.04 s**, wall time was **808.62 s**, mean
throughput was **0.637 s/update**, and peak process working set was
**942.21 MiB**. All 65 clips gave final reference-conditioned loss
**1.7259** versus **4.6477** initially, with mel MAE **0.8100** versus
**1.4860** initially. At update 1,000, these values were 1.7509 and 0.8402.

| Fixed text-only checkpoints | Seen PER / WER | Held-out PER / WER |
| --- | ---: | ---: |
| 0.1.1 update 100 | 81.42% / 100.00% | 87.29% / 95.65% |
| Stage A update 1,000 | 11.50% / 16.00% | 34.81% / 108.70% |
| Expanded update 500 | 27.43% / 80.00% | 40.33% / 71.74% |
| Expanded update 824 | 15.93% / 36.00% | 17.68% / 34.78% |
| Expanded update 1,000 | 15.04% / 28.00% | 19.89% / 52.17% |
| Expanded update 1,252 | 8.85% / 16.00% | 13.81% / 19.57% |

At update 1,252 the extra six held-out clips scored **10.33% PER /
25.77% WER**; the fixed held-out set scored **18.23% PER / 30.43% WER**
with reference conditioning and **10.50% / 36.96%** with predicted
conditioning and aligned pause tokens. Mean text-mode real-time factor
was **0.713** on the fixed held-out set (four threads). Oracle inputs
are a diagnostic, not guaranteed to improve the score.

The remaining work is to establish reliable performance on a larger
held-out set and perform listening tests. Extend from the saved checkpoint
when sufficient system RAM is consistently available; 8,748 updates
remain to the original 10,000-update target.
