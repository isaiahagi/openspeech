# 004 — Phase B continuation and lighter waveform generation

Status: session 2 completed. [Experiment 003](003-natural-speech.md) selected the
6,000-update Phase B checkpoint and preserved the 6,304-update checkpoint
for resuming training. The 6,000-update checkpoint remains selected after
this interim evaluation. The final set stays sealed.

## Training

The full-corpus continuation uses the same 9,803 training clips, optimizer
state, six CPU threads, 4,000-frame buckets, and 50,000-update cosine horizon.
The wall-time limit is 7,100 s, and 12,500 is the update ceiling for this
session, not a promise of reaching it within the time limit.

```powershell
python -m scripts.train_quality --config configs/openspeech_0.2.0_full.yaml --cache cache/ljspeech-full --output checkpoints/phase-b --resume checkpoints/phase-b/step-06304.pt --steps 12500 --interval 1000 --warmup 500 --batch-frames 4000 --lr-schedule cosine --max-seconds 7100
```

The trainer saved updates 7,000 and 8,000. Reference-conditioned development
mel MAE went from 0.644 at update 6,000 to 0.658 at 7,000 and 0.633 at 8,000.
That loss alone does not establish whether free-running speech improved.

Session 2 ended at update 11,318 after 7,100 seconds. It added 5,014
updates with no memory-pressure events or clipped updates. Update 10,000
had the lowest reference-conditioned dev mel MAE in this session (0.626);
the final 11,318 checkpoint was saved at the time limit, not selected
by loss or by listening.

## Vocoder pilot

The official [HiFi-GAN LJSpeech V2 and V3 generators](https://github.com/jik876/hifi-gan#pretrained-model)
match the OpenSpeech mel signature. They are local research dependencies;
their weights are not distributed here.

On the same acoustic checkpoint (7,000), the same 36 showcase/dev prompts,
with one synthesis thread and the CPU trainer still active:

| Vocoder | Generator parameters | Complete pipeline parameters | Aggregate RTF | Peak RAM |
| --- | ---: | ---: | ---: | ---: |
| V1 | 13,926,017 | 21,050,453 | 1.245 | 623 MiB |
| V2 | 925,985 | 8,050,421 | 0.203 | 549 MiB |

Both emitted 139.52 seconds of audio. V2 took 28.27 seconds versus V1's
173.69 seconds (6.1× faster in this pilot); V2's generator alone used about
15× fewer parameters. OpenSpeech used the same acoustic weights for both.
Run order and CPU contention were not controlled, so these figures are a
within-machine pilot, not a latency comparison with archived competitors.
V3 also rendered all 36 prompts at the selected 6,000-update checkpoint. Its
single-thread pilot RTF was 0.180 under active training. The archived
6,000/V1 timing used four threads, so it is not a matched speed control.

## Interim text-only intelligibility

One pinned Whisper base.en scorer processed all 36 prompts (351 normalized
words). The older OpenSpeech V1, Piper and Kokoro WAVs came from experiment
003; the two 7,000-update renders are new. This matches prompts and scoring,
not timing conditions.

| System | Word edits | WER | CER |
| --- | ---: | ---: | ---: |
| OpenSpeech 6,000 / V1 (selected) | 8 | 2.3% | 1.1% |
| Kokoro af_heart | 9 | 2.6% | 1.1% |
| OpenSpeech 7,000 / V2 | 12 | 3.4% | 1.5% |
| Piper LJSpeech medium | 14 | 4.0% | 1.3% |
| OpenSpeech 7,000 / V1 | 16 | 4.6% | 1.5% |
| OpenSpeech 6,000 / V3 | 16 | 4.6% | 1.7% |
| OpenSpeech 6,000 / V2 | 18 | 5.1% | 2.2% |

For update 7,000 / V2 vs Piper, the WER difference was −0.57 percentage
points (prompt-paired 95% bootstrap interval −2.56 to +1.32 points).
Against Kokoro it was +0.85 points (−2.16 to +3.55). The V2 point estimate
beat Piper's WER but not its CER, and both WER intervals include zero.
On the selected 6,000-update checkpoint alone, V2 was 2.85 percentage points
worse than V1 for WER (paired interval +0.26 to +5.62); CER also regressed.
V2 therefore stays a speed experiment, not a replacement for V1.

### Matched four-thread rerun after training

All systems rendered the same 36 showcase/dev prompts again with the
trainer stopped. The scorer used pinned recognizers; WER used 351
reference words.

| System | Word edits | WER | RTF | Peak process RAM |
| --- | ---: | ---: | ---: | ---: |
| OpenSpeech 6,000 / V1 (selected) | 8 | 2.3% | 0.350 | 639 MiB |
| Kokoro af_heart | 9 | 2.6% | 0.374 | 1,411 MiB |
| OpenSpeech 11,318 / V1 | 11 | 3.1% | 0.349 | 628 MiB |
| OpenSpeech 11,318 / V2 | 14 | 4.0% | 0.066 | 492 MiB |
| OpenSpeech 6,000 / V2 | 18 | 5.1% | 0.067 | 489 MiB |
| Piper LJSpeech medium | 32 | 9.1% | 0.036 | 370 MiB |

OpenSpeech 6,000/V1 and Kokoro repeated their earlier word-edit counts;
11,318/V1 did not improve on the selected checkpoint. At 11,318 V2 ran
about 5.3× faster than V1 but made three more word edits. Piper's fresh
score differed materially from its archived 14 edits; one transcription
lost the last five words of a prompt. This run is not enough to pin down
the source or the repeatability of that difference. Avoid treating the
9.1% Piper figure as a stable ranking without rerunning it.

### Recognizer baseline on original dev recordings

Whisper tiny.en made 255 word edits over 4,430 reference words (**5.76%
WER**) on the original audio from the 273 held-out LJSpeech clips. On
the same recordings' transcripts, OpenSpeech 6,000's text-only synthesis
scored 9.14% with this recognizer in experiment 003. The gap is informative,
but the original-audio result is not a mathematical floor or a correction
to subtract from synthetic WER. This also is not directly comparable to
the short-prompt benchmark's Whisper base.en scores.

## Learned punctuation pause control

`--punctuation-pauses` inserts `<sil>` at internal comma, colon, semicolon,
and question/exclamation breaks. The concatenated clause phones must exactly
match the original full-context phone sequence, or synthesis keeps the base
sequence. The acoustic model predicts how long each silence lasts; no fixed
waveform gaps or reference durations are supplied. The control is off by
default and is rendered with V1 at the selected update for its first test.

`python -m scripts.audit_dev_pauses --output samples/phase-b-dev-pause-audit.json`
verified the rule against 273 aligned dev recordings. It found 258 markers
in 146 clips. Of those markers, 193 (74.8%) had aligned silence ≥60 ms; the
median marked nonzero duration was 360 ms. There were also 429 unmarked
internal silences ≥60 ms. Punctuation is informative but cannot recover all
pause placement, and alignment is a proxy, not a listening judgment.

On the 36 text-only prompts, enabling pauses on 6,000/V1 raised the mean
longest internal silence from 100 to 153 ms but increased word edits from
8 to 11 (WER 2.3% to 3.1%, CER 1.1% to 1.3%). Pauses remain opt-in until
there is a clear listening benefit. V3 had 16 word edits, versus 8 for V1
with the same acoustic checkpoint; it also stays experimental.

## Decision gates

- Compare checkpoint and vocoder changes separately on the same prompts.
  Score both with the same recognizers, and compare raw WER/CER counts and
  prompt-paired intervals. PER is secondary and favors eSpeak-based systems.
- Remeasure same-host, same-thread latency against Piper LJSpeech medium and
  Kokoro af_heart after the training process exits.
- Collect blinded ratings for naturalness and rhythm. Neither the speed
  pilot nor recognition scores measure naturalness.
- Evaluate the final set exactly once, after selecting the candidate.
