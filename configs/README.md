# Configurations

## Model and training (`*.yaml`)

Each file has `audio`, `model`, `data` and `training` sections. An empty `{}`
section means the defaults in `openspeech/config.py`.

| File | Use |
| --- | --- |
| `openspeech_0.1.yaml` | Every setting written out; the default for most scripts |
| `openspeech_0.1.1_experiment.yaml` | Small-subset experiments |
| `openspeech_0.1.2_quality.yaml` | Default for `train_quality` |
| `openspeech_0.2.0_full.yaml` | Full-corpus training |

## Text prompts

| File | Use |
| --- | --- |
| `eval_prompts.json` | 64 benchmark prompts: 8 showcase, 28 dev and 28 sealed final |
| `kokoro_challenge.json` | 12 prompts for the head-to-head and regression check |
| `narration_pause_dev.json` | 8 narration prompts used to develop the capped pause |
| `capped_pause_replication.json` | 16 fresh prompts for replicating that result |

Do not use `final` prompts to choose a checkpoint or tune anything.

## LJSpeech clip lists

The JSON lists name `seen` training clips and `held_out` dev clips by ID.

| File | Use |
| --- | --- |
| `quality_eval.json` | Fixed clips for `evaluate_quality` |
| `dev_heldout_eval.json` | Phase A held-out list (10 clips) |
| `phase_b_dev_eval.json` | 273 dev clips with Phase B seen clips |
| `phase_b_dev_eval_phase_a.json` | The same 273 dev clips with Phase A seen clips |
| `phase_c_timing_dev.json` | 24 dev clips for the timing diagnostic |
| `splits/` | Frozen full-corpus dev and test IDs |

## Regression budgets

`slump_regression.json` pins the word-error limits that
`check_slump_regression` enforces.
