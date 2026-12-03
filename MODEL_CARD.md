# OpenSpeech 0.1 model card

| Field | Specification |
| --- | --- |
| Project | OpenSpeech, independent open-source AI research |
| Version | 0.1.0 |
| Repository | [isaiahagi/openspeech](https://github.com/isaiahagi/openspeech) |
| Status | Experimental, untrained model implementation |
| Acoustic architecture | FastSpeech 2-inspired encoder/decoder with duration, frame pitch, voicing and energy predictors |
| Parameter estimate | `7,110,100 + 256 × V` for the default config, analytically estimated and unverified at runtime |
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
local audio and normalized transcripts, compatible externally forced-aligned
phone intervals, and a newly built feature cache. A real duration target is
derived by counting mel frame centers for each aligned interval. See the
[alignment contract in the README](README.md#prepare-ljspeech).

The acoustic model is randomly initialized. No dataset, pretrained weights,
training run, generated speech or evaluation results are included. Pretrained
HiFi-GAN is optional and is used only for waveform inference.

## Known limitations

- The expected voice and language coverage reflect one speaker and one corpus.
  Prosody, pronunciations, novel text and recording-domain generalization
  remain unmeasured.
- Duration supervision depends on the quality and label compatibility of the
  external alignments. Pitch and voicing depend on pYIN and the silence gate.
- Validation uses aligned durations and reference conditioning, so mel loss
  alone will not establish free-running synthesis quality or intelligibility.
- The model rejects phones outside its training vocabulary and sequences above
  configured limits. The decoder's attention cost grows quadratically with mel
  sequence length. CPU training and vocoder latency have not been benchmarked.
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
