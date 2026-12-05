# OpenSpeech competitive benchmark

Every system synthesizes the same prompts (`configs/eval_prompts.json`) from text
only, on the same machine, with the same thread budget (4) and one untimed
warm-up sentence. One scorer then applies identical recognizers to all outputs
(`scripts/score_benchmark.py`). Results are measured locally; published figures
are never mixed in.

## Environments

OpenSpeech runs in the project venv. Competitors run in an isolated venv so their
dependencies (and licenses) never enter OpenSpeech:

```powershell
uv venv .venv-competitors --python 3.12
uv pip install --python .venv-competitors/Scripts/python.exe kokoro==0.9.4 piper-tts==1.8.0 onnx soundfile psutil
```

Weights (downloaded to `competitors/`, ignored by Git), pinned revisions:

| System | Source | Revision | SHA-256 |
| --- | --- | --- | --- |
| Piper LJSpeech medium | `rhasspy/piper-voices` `en/en_US/ljspeech/medium` | `670c4b326e8dfbdbbe6c14a9c5f56d4bb93dcd05` | `6f52a751e2349abe7a76735eb09dc1875298c77ea2342ffd2fef79ff81b87f22` |
| Piper LJSpeech high | `rhasspy/piper-voices` `en/en_US/ljspeech/high` | same | `5d4f08ba6a2a48c44592eed3ce56bf85e9de3dd4e20df90541ae68a8310c029a` |
| Kokoro-82M v1.0 | `hexgrad/Kokoro-82M` `kokoro-v1_0.pth` + `voices/af_heart.pt` | `f3ff3571791e39611d31c381e3a41a3af07b4987` | `496dba118d1a58f5f3db2efc88dbdc216e0483fc89fe6e47ee1f2c53f18ad1e4` |

Piper's LJSpeech voices share OpenSpeech's training speaker and sample rate,
so they are the most direct comparison. Kokoro uses different voices,
a different sample rate (24 kHz) and much more varied training data.

## Commands

```powershell
$B = "$env:USERPROFILE\OneDrive\Desktop\OpenSpeech Research\Benchmark Results\dev-2026-12-03"
python -m scripts.synthesize_prompts --checkpoint checkpoints/quality-stage-b/step-10000.pt --system openspeech-a10000 --output $B
.venv-competitors/Scripts/python.exe -m benchmarks.synth_competitor --system piper-ljspeech-medium --output $B
.venv-competitors/Scripts/python.exe -m benchmarks.synth_competitor --system kokoro-af_heart --output $B
python -m scripts.score_benchmark $B          # results.json, results.csv, summary.csv
python -m scripts.make_listening_test $B --output "<Listening Evaluation>\kit-1" --systems ... --anchors datasets/ljspeech-full/LJSpeech-1.1
```

Default prompt sets are `showcase` and `dev`. Run `--sets final` only for a
release evaluation. Recognition metrics (Whisper base.en WER/CER, wav2vec2
phone PER against eSpeak phones) measure intelligibility, not naturalness. PER
favors systems that share eSpeak's pronunciations. Naturalness needs the blind
listening test.

## Listening comparisons

`scripts.make_listening_test` builds a five-scale rating kit. For a quicker
"which one sounds better?" test between two systems, build a blind A/B kit from
the same benchmark directory:

```powershell
python -m scripts.listening_ab build $B --output samples/ab-kit --systems openspeech-a10000 kokoro-af_heart
python -m scripts.listening_ab score samples/ab-kit
```

Send listeners only the `kit` folder and keep `key.json` private. Put the
returned `votes-*.json` files in `votes/` before scoring. With no votes the
report says `pending`; it never reports an official Elo.

## Same-host comparison after training

Let the trainer stop before timing competitors or loading both recognizers in
sequence. On a memory-constrained machine, `score_benchmark <directory>
--words-only` runs only Whisper and writes separate `word-*.csv` and JSON
reports. Don't compare timings from that interim run with archived timings
if their thread counts or machine load differ. Pass `--intelligibility-only`
to `compare_benchmark` to omit those timings from the paired report.

```powershell
python -m scripts.fetch_hifigan --variant v2
python -m scripts.run_dev_benchmark --checkpoint openspeech-b6000 checkpoints/phase-b/step-06000.pt --checkpoint openspeech-candidate checkpoints/phase-b/step-07000.pt --v2 checkpoints/hifigan/generator_v2 checkpoints/hifigan/config_v2.json --competitor-python .venv-competitors/Scripts/python.exe --output samples/phase-b-dev-comparison
```

This runs only showcase and dev prompts, rerenders Piper and Kokoro in their
own Python environment, and writes `paired.json`. The first checkpoint is
the baseline. Negative WER/CER/PER deltas favor the candidate; intervals
resample entire matched prompts. These intervals describe uncertainty on this
prompt sample, not a result on an independent release set. Use `--v3` with
the V3 weights and config to test that vocoder on the same mels. V1 is still
the default; the upstream V2/V3 weights are fetched separately, not bundled.

## Diagnosing where a candidate regresses

```powershell
python -m scripts.compare_benchmark samples/slump-1.0-22870/kokoro-challenge/word-results.csv --baseline kokoro-af_heart --candidates slump-b6000 slump-b22870 --sets dev --by-category --intelligibility-only
```

`--by-category` shows prompt counts and word-edit deltas for questions,
narration, numbers, and other categories present in the prompt manifest.
Single-prompt categories have no confidence interval; use them to find
failure examples, not to make broad claims. The complete matched comparison
still comes first in the JSON.

### Monsoon v1's fixed regression check

After scoring the 12-prompt Kokoro challenge with the pinned Whisper
recognizer, run:

```powershell
python -m scripts.check_slump_regression samples/slump-1.0-22870/kokoro-challenge/word-results.csv --system slump-b22870
```

The check fails if a candidate exceeds the selected model's eight word
edits overall, two on the conversational question (`ab-02`), or three
on the long narration (`ab-11`). It requires the exact challenge prompts
and checks the sibling JSON for the recognition protocol. Passing means
no regression against these budgets, not a win over Kokoro. Both local
checkpoints pass, but `compare_benchmark --by-prompt` shows why a tie is
not the whole story: at 22,870, the question improves by two edits while
the heteronym prompt (`ab-12`) worsens by two. Use fresh prompts and blind
listening for release decisions.

### Timing and repeated scoring

The scorer saves completed word recognition separately, so a failed or
skipped phone pass does not require rerunning Whisper. Aggregate RTF is
total synthesis time divided by total audio time; `p95_rtf` and
`p95_synthesis_seconds` describe the slower tail. Reported peak RAM is
the process high-water mark on Windows, Linux and macOS, with the metric
name recorded for clarity. A `current_rss_fallback` on another platform
is not a measured peak.

## Additional size-matched CPU baseline

`benchmarks.synth_pocket` runs Kyutai's 7M English model with its upstream Alba
preset and the public, no-voice-cloning weights. Use a separate environment
with `pocket-tts==4.0.1`, CPU PyTorch, `soundfile`, and `psutil`; it is not an
OpenSpeech runtime dependency.

```powershell
& $PocketPython -m benchmarks.synth_pocket --output $B --threads 4
python -m scripts.score_benchmark $B --words-only
```

The first run may fetch assets; don't use that run to compare cold-start
latency. For a timed run use a new output directory, cached assets and
`--offline`. Set the same thread count across all local systems.

## Checking that a pause change leaves questions alone

The opt-in capped narration pause must not change question audio. This renders
the default and capped systems, verifies the questions decode to identical
samples and the inserted pauses respect the cap, then scores both:

```powershell
python -m scripts.run_capped_pause_benchmark --checkpoint checkpoints/phase-b/step-06000.pt --output samples/capped-pause-check
```

To compare any two systems sample by sample, use
`python -m scripts.check_identical_audio <benchmark> --systems A B --prompts ID ...`.
It exits with status 1 when any prompt differs.
