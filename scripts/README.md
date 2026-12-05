# Scripts

Run these from the repository root as modules, for example
`python -m scripts.inference --help`. Running a file by path fails to import the
repository packages.

## Speech

| Script | What it does |
| --- | --- |
| `inference` | Text to a WAV file with a trained checkpoint and HiFi-GAN |
| `reconstruct_reference` | Resynthesize a recording from its own mel features |
| `render_vocoder_control` | Render dev recordings and vocoder copies of their reference mels |
| `fetch_hifigan` | Download and verify the experimental V2 or V3 vocoder |

## Data

| Script | What it does |
| --- | --- |
| `fetch_ljspeech_subset` | Extract a small subset from the start of the LJSpeech archive |
| `align_ljspeech` | Force-align a dataset to eSpeak phones |
| `preprocess` | Build a feature cache from audio and TextGrids |
| `prepare_corpus` | Resumable pipeline for the full corpus |

## Training

| Script | What it does |
| --- | --- |
| `train` | Epoch-based training |
| `train_quality` | Bounded step-based training with a memory guard |
| `train_with_audio` | Resume full-corpus training with milestone WAVs |
| `overfit` | Short overfit check on a few clips |
| `benchmark_training` | Measure CPU training throughput |
| `fit_mel_adapter` | Fit per-bin mel mean and spread corrections |
| `train_mel_postfilter` | Train a small mel correction network |
| `export_inference_checkpoint` | Strip optimizer state for deployment |

## Evaluation

| Script | What it does |
| --- | --- |
| `evaluate_quality` | Reference-conditioned and free-running metrics on fixed clips |
| `synthesize_prompts` | Render the standard prompts for a benchmark |
| `score_benchmark` | Word, character and phone error for every system |
| `score_dev_recordings` | Recognizer error on the original dev recordings |
| `compare_benchmark` | Paired differences with bootstrap intervals |
| `run_dev_benchmark` | Matched OpenSpeech, Piper and Kokoro run |
| `check_slump_regression` | Fail when pinned word-error budgets are exceeded |
| `check_prompt_leakage` | Confirm prompts do not appear in the training text |
| `check_identical_audio` | Compare two systems sample by sample |
| `run_capped_pause_benchmark` | Check the capped pause leaves questions unchanged |
| `audit_dev_pauses` | Compare punctuation boundaries with aligned silences |
| `diagnose_phrase_boundary` | Isolate one phrase boundary in a prompt |

## Listening tests

| Script | What it does |
| --- | --- |
| `make_listening_test` | Build a blind five-scale rating kit |
| `score_listening` | Aggregate returned ratings |
| `listening_ab` | Build and score a blind A/B preference kit |
