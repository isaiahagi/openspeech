# 007 — Timing and prosody diagnostic

The last scheduled Phase B CPU session ended at update 17,087, adding
5,769 updates in 7,101 seconds without memory-pressure events or clipped
updates. Update 17,000 had the lowest aligned dev mel MAE in that session
(0.603). Neither late checkpoint improved text-only word error on the
36-prompt development benchmark (Whisper base.en, 351 reference words):

| System | Word edits | WER |
| --- | ---: | ---: |
| OpenSpeech 6,000 / V1 (selected) | 8 | 2.3% |
| Kokoro af_heart | 9 | 2.6% |
| OpenSpeech 17,087 / V1 | 9 | 2.6% |
| OpenSpeech 17,000 / V1 | 12 | 3.4% |

The one-edit difference between 6,000 and 17,087 does not establish
that one sounds better. The late checkpoints were not tested on the
12-prompt Kokoro challenge. The default is unchanged.

## Method

Use the selected OpenSpeech 6,000 checkpoint and HiFi-GAN V1 throughout.
Compare each combination of recorded and predicted timing/prosody on
the same 24 development recordings. These clips were drawn from the
frozen validation list using seed 1337 and were not used for training.
Prosody here means pitch, energy and voicing together. The interventions
are diagnostic bounds, not deployable text-only systems.

```powershell
python -m scripts.evaluate_quality --checkpoint checkpoints/phase-b/step-06000.pt --cache cache/ljspeech-full --fixed configs/phase_c_timing_dev.json --output samples/phase-c-timing-diagnostic-rerun --word-dataset datasets/ljspeech-full/LJSpeech-1.1 --modes text free predicted_prosody predicted_timing reference --threads 4
```

## Results

All six conditions cover the same 24 prompts and 419 normalized words.
Whisper tiny.en applies to every condition.

| Condition | Word edits | WER |
| --- | ---: | ---: |
| Text only (no internal silence tokens from the recording) | 21 | 5.0% |
| Internal silence tokens from alignment, predicted durations and prosody | 21 | 5.0% |
| Recorded durations, predicted prosody | 24 | 5.7% |
| Predicted durations, recorded prosody warped to those durations | 24 | 5.7% |
| Recorded durations and prosody | 15 | 3.6% |
| Original human audio | 9 | 2.1% |

Replacing either component alone did not reduce WER in this sample.
Replacing both gave 6 fewer edits than text-only input. The paired
clip-bootstrap interval for that change is **−5.31 to +1.45 percentage
points** (10,000 draws, seed 1337), which includes no improvement.
These outcomes are consistent with an interaction between timing and
prosody, but they do not show that either is the sole cause of the
Kokoro gap. The one-at-a-time comparisons are cleanest against the
predicted-duration/prosody path with the same aligned silence tokens.
Original audio provides recognizer context, not a correction to
subtract from synthetic WER.

## Replication: 48 different dev recordings

Seed 2026 selected 48 other validation clips after excluding every
clip in the first experiment. All conditions covered the same 763
normalized reference words, with the same checkpoint and recognizer.

| Condition | Word edits | WER |
| --- | ---: | ---: |
| Text only | 61 | 8.0% |
| Aligned silence tokens, predicted durations and prosody | 50 | 6.6% |
| Recorded durations, predicted prosody | 41 | 5.4% |
| Predicted durations, recorded prosody | 49 | 6.4% |
| Recorded durations and prosody | 39 | 5.1% |

On the same phone grid, recorded durations lowered WER by 1.18 points
(clip-bootstrap 95% interval −3.29 to +0.85) and replacing both by
1.44 points (−3.48 to +0.42). Recorded prosody alone changed just one
word edit. The estimated benefit was concentrated in timing on this
sample, but the intervals include zero and the first run's timing-only
point estimate went the other way. The aligned silence tokens also
helped on the larger sample by point estimate but are not available
from text at inference.

This supports testing duration and phrase-break prediction first,
while keeping the existing coupled pitch/energy conditioning and
checking whether any text-only change actually improves speech.
No architecture or default changed. The final test split and the
official Arena remain untouched.
