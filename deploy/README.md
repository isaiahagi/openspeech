# Deploying the OpenSpeech Playground to a Hugging Face Space

GitHub remains the source for code, training recipes and issues. A Hugging
Face **model repository**, separate from the **Space**, is the place for a
released OpenSpeech acoustic checkpoint. The Space is for the interactive demo.

Before publishing a model:

1. Select the candidate on dev data, then run the sealed final evaluation
   once. Report intelligibility and latency separately from any human ratings.
2. Export only the selected inference checkpoint with
   `python -m scripts.export_inference_checkpoint`. Record its SHA-256, the
   source commit, update number, and data/split provenance in the model card.
3. Publish the acoustic artifact and its usage instructions only after
   confirming the license that applies to the artifact. Do not bundle
   third-party vocoder weights without confirmed permission to redistribute.
4. Link the Hugging Face model card to the GitHub tag and link GitHub back to
   that model revision. Keep optimizer state, training caches and raw logs local.

## Space files

`deploy/huggingface-space/` is everything a Hugging Face Docker Space needs:

| File | What it is |
| --- | --- |
| `Dockerfile` | Clones this repo at a pinned commit, installs CPU PyTorch, runs the playground on port 7860 |
| `README.md` | The Space's page and settings (Docker SDK, port 7860) |
| `weights/openspeech-a10000.pt` | Slim inference copy of the selected checkpoint (27 MiB, no optimizer state) |
| `weights/generator_v1`, `weights/config_v1.json` | HiFi-GAN V1 vocoder (53 MiB) |

The `weights/` folder is git-ignored. It is uploaded to the Space, never
committed to this repository.

## 1. Create the Space (private)

At <https://huggingface.co/new-space>:

- **Space SDK:** Docker, with the Blank template
- **Hardware:** CPU basic (free)
- **Visibility:** Private. Keep it private while the HiFi-GAN weights'
  redistribution terms are unconfirmed; the upstream repo states MIT for its
  code only.

## 2. Upload the files

Use either option.

**Web upload:** open the Space, then Files → Add file → Upload files. Drag in
`Dockerfile`, `README.md` and the `weights` folder, then commit. Large files go
to Git LFS automatically.

**Command line:**

```powershell
pip install -U huggingface_hub
hf auth login
hf upload YOUR-NAME/openspeech-playground deploy/huggingface-space . --repo-type space
```

Use a write token from <https://huggingface.co/settings/tokens> when prompted.
Don't paste it anywhere else.

The first build installs PyTorch and takes about 5–10 minutes. The Space then
opens the same playground as `python -m playground.server`. Free Spaces sleep
after a period without visitors and wake in under a minute.

## Updating to a newer checkpoint

```powershell
python -m scripts.export_inference_checkpoint checkpoints/phase-b/step-06000.pt deploy/huggingface-space/weights/openspeech-a10000.pt --overwrite
```

Keep that file name, or change the two references in the `Dockerfile`. Then
upload `weights/` again, and update the checkpoint description and error rates
in `deploy/huggingface-space/README.md` to match what you uploaded. To pick up newer playground code, change
`OPENSPEECH_COMMIT` in the `Dockerfile` to a pushed commit.

## Notes

- The Space runs on 2 vCPUs. Expect generation to take about as long as
  the audio.
- Inside the container the server binds `0.0.0.0` so Hugging Face can route to
  it. Locally the default stays `127.0.0.1`.
- Nothing here calls an external TTS service. Synthesis is OpenSpeech's own
  model and HiFi-GAN.
