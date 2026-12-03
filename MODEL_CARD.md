# OpenSpeech 0.1.2 model card

| Field | Specification |
| --- | --- |
| Project | OpenSpeech, independent open-source AI research |
| Version | 0.1.2 |
| Repository | [isaiahagi/openspeech](https://github.com/isaiahagi/openspeech) |
| Status | Experimental research implementation; see the [speech-quality log](research/experiments/002-speech-quality.md) for local results |
| Acoustic architecture | FastSpeech 2-inspired encoder/decoder with duration, frame pitch, voicing and energy predictors |
| Trainable parameters | 7,123,924 verified with the diagnostic 54-entry vocabulary; `7,110,100 + 256 × V` for vocabulary size `V` |
| Expanded pilot | 7,124,436 trainable parameters; 585 training clips and 65 validation clips with a 56-entry vocabulary |
| Input | American English text, converted to unstressed eSpeak NG IPA phones |
| Acoustic output | 80-bin natural-log mel magnitude by default; 256-sample hop at 22,050 Hz |
| Waveform output | With separately supplied HiFi-GAN V1 weights, mono 22,050 Hz WAV |
| Execution | CPU-first PyTorch training and inference; optional CUDA for training |

## Intended use

Research and development of small, single-speaker neural text-to-speech
models for consumer hardware. This release provides an acoustic architecture,
preprocessing and training tools, and a vocoder adapter. It does not provide a
usable trained voice, multilingual synthesis, voice cloning or speaker controls.

## Dataset and prerequisites

The supported baseline is LJSpeech 1.1, a single-reader English corpus of
public-domain audiobook excerpts, distributed separately. Training requires the
local audio and normalized transcripts, acoustic phone alignments, and a
feature cache. The wav2vec2 CTC pipeline uses the same eSpeak inventory as
inference and flags low-confidence recordings for exclusion. A duration target
is derived by counting mel frame centers for each aligned interval. See
[dataset preparation](README.md#prepare-ljspeech).

The acoustic model starts from random initialization. No dataset, pretrained
weights, experiment checkpoints or WAV files are included. The frozen
wav2vec2 model is used for phone alignment and a phone recognition diagnostic.
Pretrained HiFi-GAN is used for waveform reconstruction and synthesis, never
to train the acoustic model.

## Known limitations

On the fixed evaluation set, the 1,000-update diagnostic run reduced
fully predicted phone error from 80.53% to 6.19% (three seen clips) and
from 90.06% to 33.15% (four held-out clips). Those runs retained aligned
pause tokens. The text-equivalent held-out run had 34.81% phone error
and 108.70% word error and does not establish reliable novel speech.
The expanded update-1,252 checkpoint brought that text-only held-out
set to 13.81% phone error / 19.57% word error; six additional held-out
clips scored 10.33% / 25.77%. These are small-sample recognition metrics
and human listening quality has not been evaluated.

- The expected voice and language coverage reflect one speaker and one corpus.
  Prosody, pronunciations, novel text and recording-domain generalization
  remain unmeasured.
- Duration supervision depends on the quality and label compatibility of the
  alignments. CTC blank spans do not precisely define phone boundaries.
  Pitch and voicing depend on pYIN and the silence gate.
- Validation uses aligned durations and reference conditioning, so mel loss
  alone will not establish free-running synthesis quality or intelligibility.
  The quality evaluator reports automated phone and optional word error,
  including a text-input equivalent run without reference pauses.
- The model rejects phones outside its training vocabulary and sequences above
  configured limits. The decoder's attention cost grows quadratically with mel
  sequence length. Pilot measurements are not full-corpus performance guarantees.
- Vocoder support is for the upstream HiFi-GAN V1 architecture with a matching
  mel frontend. A valid config and state dictionary do not guarantee that the
  pretrained generator will handle predicted mels well.

## License and third-party components

Original OpenSpeech source is licensed under [Apache License 2.0](LICENSE).
FastSpeech 2 ([paper](https://arxiv.org/abs/2006.04558)) informs the acoustic
design. HiFi-GAN ([paper](https://arxiv.org/abs/2010.05646),
[upstream code](https://github.com/jik876/hifi-gan)) informs the vocoder adapter;
the upstream code is MIT-licensed and is not bundled. Obtain the V1 generator
checkpoint and configuration separately and verify the terms covering those
specific assets. Apache 2.0 for OpenSpeech does not relicense third-party weights,
datasets, or dependencies. See [NOTICE](NOTICE) for dependency licenses.
