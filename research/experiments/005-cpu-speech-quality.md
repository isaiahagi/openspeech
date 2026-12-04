# 005 — CPU speech quality and lightweight vocoder adaptation

## Competitive research

| System | Verified source | What OpenSpeech can borrow |
| --- | --- | --- |
| Gemini TTS | [Google's speech generation guide](https://ai.google.dev/gemini-api/docs/speech-generation) describes single- and multi-speaker generation with style, accent, pace and tone instructions. | Separate delivery controls from the transcript. Start with an explicit rate control that adds no model parameters. Cloud quality is a reference track, not a local-runtime comparison. |
| Step-Audio-TTS-3B | [Official code](https://github.com/stepfun-ai/Step-Audio) and [model card](https://huggingface.co/stepfun-ai/Step-Audio-TTS-3B). The 3B TTS release is separate from the 130B chat model; upstream lists 8 GB for TTS and requires CUDA for its reference runner. | Keep linguistic prediction, acoustic features, and waveform reconstruction separable so that fidelity can improve without scaling the entire model. Test prosody and pace separately from word error. |
| Coda / Coda v2 | No authoritative speech model or versioned artifact verified under these names. | Don't report a comparison until the exact project, model card, and revision are known. |
| Pocket TTS | [Kyutai's CPU implementation](https://github.com/kyutai-labs/pocket-tts) and [weight card](https://huggingface.co/kyutai/pocket-tts). The code is MIT; the model card separately lists CC BY 4.0. | Add a stock-voice CPU baseline alongside Piper and Kokoro. Measure locally instead of importing the upstream results from another machine. |

Compare single-speaker English quality on the same text with the same scorer
and loudness-matched blind listening. Compare speed, memory and startup only
between local models on identical hardware, with matched thread budgets.
Gemini service latency would be a separate measurement. No external speech
samples are used as training data.

## Lightweight waveform hypothesis

In the matched control from [experiment 004](004-phase-b-continuation.md),
all three HiFi-GAN generators made 3 word edits over 299 words when fed
the same 16 recorded reference mels. Whisper made 2 edits on the raw
recordings. Under active training, single-thread generator RTF was 1.167
for V1, 0.178 for V2, and 0.158 for V3. These are copy-synthesis timings,
not text-to-speech timings. Equal edit counts don't establish equal
naturalness, and the small matched control only suggests that the V3
text-only regression may involve the acoustic feature distribution.

The first ablation matches per-bin log-mel mean and spread toward the
recorded distribution with a bounded affine correction. The acoustic
checkpoint is frozen. Fit used 256 training clips and 139,964 frames at
seed 1337, with aligned durations and predicted pitch/energy. No dev or
final recording is included. Evaluation is fully text-only and uses a
fixed 0.5 correction strength. A checkpoint SHA-256 check prevents
accidentally using the fitted correction with another model. The ablation
adds at most 240 stored float coefficients and no per-frame network.

```powershell
python -m scripts.fit_mel_adapter --checkpoint checkpoints/phase-b/step-06000.pt --output checkpoints/phase-c/mel-b6000.json --clips 256 --threads 1
python -m scripts.synthesize_prompts --checkpoint checkpoints/phase-b/step-06000.pt --system openspeech-b6000-v3-adapted --output samples/phase-c-adapter --vocoder checkpoints/hifigan/generator_v3 --vocoder-config checkpoints/hifigan/config_v3.json --mel-adapter checkpoints/phase-c/mel-b6000.json --threads 1
```

Promotion needs a matched improvement over unadapted V3, competitive
intelligibility against V1, and a speed benefit on a quiet CPU. If the
affine correction fails, inspect consonant errors and test a small
time-local residual mel post-filter with held-out validation before
considering waveform-model retraining. The sealed final prompts are not
used for fitting, ablation, or checkpoint selection.

### First results

Text-only Whisper base.en evaluation on 36 development prompts and 351
normalized reference words:

| Acoustic checkpoint / waveform path | Word edits | WER | CER |
| --- | ---: | ---: | ---: |
| 6,000 / V1 (selected) | 8 | 2.3% | 1.1% |
| 9,000 / V1 | 9 | 2.6% | 1.3% |
| 8,000 / V1 | 15 | 4.3% | 1.7% |
| 6,000 / V3 | 16 | 4.6% | 1.7% |
| 6,000 / V3 with affine correction | 17 | 4.8% | 1.7% |
| Pocket TTS 7M / Alba | 21 | 6.0% | 2.3% |

The affine correction did not improve V3 at the tested strength. Its
single-thread RTF was 0.185 versus 0.180 for unadapted V3; these runs were
made with the trainer active and are not idle-host speed measurements.
The 8,000 checkpoint also did not improve text-only WER despite lower
reference-conditioned mel loss. The 9,000 checkpoint came within one
word edit of 6,000 and is a candidate for the
[fresh Kokoro prompts](006-kokoro-head-to-head.md). The default stays unchanged.

Pocket TTS rendered all 36 prompts offline with its public stock voice.
On these prompts OpenSpeech 6,000/V1 made 13 fewer word edits than Pocket.
The single-thread Pocket pilot recorded RTF 0.243 and 606 MiB peak process RAM.
Do not compare this directly with older four-thread timings. The upstream
7M label refers to its published model size; PyTorch reported 16.61M
parameters across the loaded module. Neither the count discrepancy nor
the performance observation changes OpenSpeech's benchmark protocol.

### Time-local correction

The follow-up ablation trains a 45,488-parameter residual convolutional
postfilter with a nine-frame receptive field and a bounded output
correction. Unlike the affine fit, it can use context around each frame.
Train clips teach the filter; a separate dev sample selects the epoch.
The acoustic network stays frozen, no final prompts or audio are used,
and inference remains text-only.

```powershell
python -m scripts.train_mel_postfilter --checkpoint checkpoints/phase-b/step-06000.pt --output checkpoints/phase-c/postfilter-b6000.pt --clips 256 --dev-clips 32 --epochs 3 --threads 1
```

The postfilter is opt-in through `--mel-postfilter` and is tested with both
V1 and V3. A lower aligned mel loss alone is not a reason to promote it.
The three-epoch pilot improved dev mel MAE from 0.75949 to 0.75557
(about 0.5%). On the 36 text-only dev prompts, V1 with the postfilter
matched the unfiltered V1's 8 word edits (2.3% WER); V3 with the postfilter
made 19 edits (5.4%) versus 16 (4.6%) unfiltered. This does not support
promoting either postfiltered path. The next diagnostic separates timing
and prosody before adding another correction.

## Explicit pace control

`scripts.inference --speaking-rate 0.85` slows predicted speech durations
before mel synthesis; `1.15` speeds them up. This is not a post-process
resampler. Default rate 1.0 preserves the existing path, and the option
does not imply emotion or speaker controls. Verify with listening before
claiming equivalent quality at the extremes.
