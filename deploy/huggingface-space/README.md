---
title: OpenSpeech Playground
emoji: 🗣️
colorFrom: gray
colorTo: gray
sdk: docker
app_port: 7860
license: apache-2.0
short_description: Experimental CPU text-to-speech, trained from scratch
---

# OpenSpeech Playground

Try [OpenSpeech](https://github.com/isaiahagi/openspeech), an experimental
CPU-first English text-to-speech model trained from scratch. Type text,
generate speech and download the WAV.

- **Acoustic model:** OpenSpeech 0.2.0.dev0, 10,000-update checkpoint, 7.12M
  parameters, trained on 585 LJSpeech clips (about one hour)
- **Vocoder:** HiFi-GAN V1 (LJSpeech), from
  [jik876/hifi-gan](https://github.com/jik876/hifi-gan)

This is a research preview, not a production voice. Measured on 36
development prompts, it has 9.1% word error. Intonation is flat, and
rare words and dense consonant clusters can be misread. See the
[model card](https://github.com/isaiahagi/openspeech/blob/main/MODEL_CARD.md).

OpenSpeech code is Apache 2.0. The HiFi-GAN code is MIT-licensed; its
pretrained weights are distributed by the upstream authors without separately
stated terms. The voice is the LJSpeech reader (public-domain recordings).
