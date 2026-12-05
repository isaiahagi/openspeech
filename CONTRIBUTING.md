# Contributing

Thanks for wanting to help with OpenSpeech. Keep it small, keep it clean, and keep it CPU-friendly.

## Before you start

- **Small fix** (typo, bug, docs): just open a PR.
- **Bigger change** (new feature, model change, new script): open an issue first so we don't waste your time.
- Check the [roadmap](ROADMAP.md) to see what's already planned.

## Setup

64-bit Python 3.10–3.12 and CPU PyTorch.

```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\python.exe -m pip install torch --index-url https://download.pytorch.org/whl/cpu
.\.venv\Scripts\python.exe -m pip install -e ".[readiness]"
.\.venv\Scripts\python.exe -m pip check
```

Use the same eSpeak NG version for alignment, preprocessing and inference.

## Workflow

1. Fork the repo and branch off `main`.
2. Make your change. One thing per PR.
3. Run the tests and make sure they pass on CPU:

   ```powershell
   .\.venv\Scripts\python.exe -m unittest discover -s tests -v
   ```

4. Open a PR with what changed, why, and how you tested it.

Commit messages: short, present tense, say what it does (`Fix duration rounding in length regulator`).

## Ground rules

- **No weights, no audio.** Don't commit checkpoints, samples, datasets or caches. `checkpoints/` and `samples/` are ignored for a reason.
- **Keep evaluation clean.** Fixed held-out clips never go into training.
- **Caches are immutable.** Rebuilding means a new cache path.
- **Don't change the audio frontend quietly.** If you touch it, say so in the PR. It means every cache gets rebuilt.
- **Results need receipts.** If you claim a quality change, log it in `research/experiments/` with the config, cache and numbers.
- **CPU first.** Changes shouldn't break CPU-only training or inference. CUDA stays optional.
- **Match the style.** Typed config, small functions, comments only where the code isn't obvious.

## Licensing

By contributing you agree your work is released under the [Apache 2.0](LICENSE) license. Don't add third-party code, data or assets without checking the license first, and note them in [NOTICE](NOTICE).

## Bugs and ideas

Open an issue with what you ran, what you expected and what happened. Include your OS, Python version, PyTorch version and eSpeak NG version. Security problems go to [SECURITY.md](SECURITY.md), not a public issue.
