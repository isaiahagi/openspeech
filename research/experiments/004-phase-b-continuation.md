# 004 — Phase B continuation and lighter waveform generation

Status: in progress. [Experiment 003](003-natural-speech.md) selected the
6,000-update Phase B checkpoint and preserved the 6,304-update checkpoint
for resuming training. Selection does not change until the new text-only
development results are available. The final set stays sealed.

## Training

The full-corpus continuation uses the same 9,803 training clips, optimizer
state, six CPU threads, 4,000-frame buckets, and 50,000-update cosine horizon.
The wall-time limit is 7,100 s, and 12,500 is the update ceiling for this
session, not a promise of reaching it within the time limit.

```powershell
python -m scripts.train_quality --config configs/openspeech_0.2.0_full.yaml --cache cache/ljspeech-full --output checkpoints/phase-b --resume checkpoints/phase-b/step-06304.pt --steps 12500 --interval 1000 --warmup 500 --batch-frames 4000 --lr-schedule cosine --max-seconds 7100
```

The trainer saved update 7,000. Its reference-conditioned development mel MAE
was 0.658, versus 0.644 at update 6,000. That loss alone does not establish
whether free-running speech improved.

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
V3 loaded the upstream weights and rendered all eight showcase prompts; no
matched V3 WER or latency result is reported.

## Decision gates

- Compare checkpoint and vocoder changes separately on the same prompts.
  Score both with the same recognizers, and compare raw WER/CER counts and
  prompt-paired intervals. PER is secondary and favors eSpeak-based systems.
- Remeasure same-host, same-thread latency against Piper LJSpeech medium and
  Kokoro af_heart after the training process exits.
- Collect blinded ratings for naturalness and rhythm. Neither the speed
  pilot nor recognition scores measure naturalness.
- Evaluate the final set exactly once, after selecting the candidate.
