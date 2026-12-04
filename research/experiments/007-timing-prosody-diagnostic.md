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

## Next gate

Replicate on 48 disjoint dev recordings before changing the training
recipe. If the combined improvement repeats, test a small coupled
duration/pitch conditioning change against the existing model on unseen
text, then check phrasing in blind listening. If it doesn't repeat,
audit the text frontend and the distribution of errors by utterance
length before changing the architecture. The final test split and
the official Arena remain untouched.
