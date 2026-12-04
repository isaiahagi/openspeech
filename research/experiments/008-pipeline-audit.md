# 008 — Input and HiFi-GAN pipeline audit

Audited OpenSpeech 6,000 after the held-out timing/prosody replication.
OpenSpeech receives **IPA phone IDs**, not characters or BPE tokens.
The 56-entry vocabulary includes padding and silence. The eSpeak training
frontend intentionally omits stress marks and punctuation tokens; enabling
either on this checkpoint is not compatible. The trained vocabulary is
unchanged. A future version can test separate stress and phrase-boundary
features with matching training and inference.

| Input | First 10 model IDs | Total IDs |
| --- | --- | ---: |
| Can you hear the coffee brewing? | `1 15 28 18 14 24 10 46 29 38` | 20 |
| Two tickets cost $18.75. | `1 22 24 22 45 15 45 22 21 15` | 41 |
| Please press the small button. | `1 20 16 13 27 20 47 41 21 29` | 21 |
| Before you leave, check the map. | `1 5 55 9 37 14 24 16 13 25` | 19 |
| The little ferry waits when the fog rolls in. | `1 29 38 16 45 48 39 9 41 47` | 30 |

Full IPA and ID sequences are in local `samples/pipeline-audit/audit.json`.
Both upstream pretrained V1 configurations (LJSpeech and Universal) match
22,050 Hz, FFT/window 1,024, hop 256, 80 bins and 0–8,000 Hz. On the same
ground-truth waveform, the feature extractor matched the formula from
[upstream HiFi-GAN](https://github.com/jik876/hifi-gan/blob/4769534d45265d52a904b850da5a622601885777/meldataset.py)
exactly (max absolute difference 0.0): Slaney mel magnitude, reflect
padding, Hann window and natural log with a `1e-5` floor.

Both pretrained generators copy-synthesized held-out recording
`LJ029-0180`: 316 mel frames yielded 80,896 samples in both cases, with
finite audio and peaks below full scale. Files are `ljspeech-v1-copy.wav`
and `universal-v1-copy.wav` in the local audit folder. This checks format
and output, not subjective cleanliness. The Universal V1 generator
SHA-256 is `771eaf4876485a35e25577563d390c262e23c2421e4a8c929eacfde34a5b7a60`.
The project does not ship or jointly train either generator.

## Long-run validation

The trainer's reference-conditioned duration loss went from 0.0673 at
initialization to 0.0500 at update 6,000 and 0.0489 at 17,000. It
improved early and is now moving slowly. These are duration regression
losses against cached alignments, not evidence that text-only fluency
has converged.

```powershell
python -m scripts.train_with_audio --resume checkpoints/phase-b/step-17087.pt --steps 50000
```

This resumes the existing 50k cosine schedule in bounded sessions.
At 20k, 25k, and every subsequent 5k, it saves the checkpoint and renders
the same eight showcase WAVs after the trainer exits. Checkpoints are
not promoted without text-only development evaluation. To stop between
updates, create `checkpoints/phase-b/stop.request`; remove that marker
before restarting. The sealed final set is not used.
