# OpenSpeech Playground

A minimal local web page for listening to a trained OpenSpeech checkpoint. Type
text, generate speech, play it, download the WAV, and see the generation time and
which checkpoint made it.

It runs entirely on `127.0.0.1` with OpenSpeech's own acoustic model and the
local HiFi-GAN vocoder. It never calls an external TTS service. The web
server is the Python standard library, so no extra packages are needed. The
playground only reads the core `openspeech` package and never changes it.

```powershell
python -m playground.server
```

Then open <http://127.0.0.1:7860>. The model loads on the first generation.

V1 remains the default. To try the experimental V2 locally:

```powershell
python -m scripts.fetch_hifigan --variant v2
python -m playground.server --vocoder checkpoints/hifigan/generator_v2 --vocoder-config checkpoints/hifigan/config_v2.json
```

## Checkpoints

The checkpoint list is rescanned from `checkpoints/` on every request, so new
checkpoints (for example `checkpoints/phase-b/step-05000.pt`) appear after you
press **Rescan**. No restart or rebuild is needed. A checkpoint named in any
`selected.json` is marked as selected. By default the playground uses the
newest valid selection under `checkpoints/`, not the latest training step.
Use `--checkpoint` to pick a different default explicitly.

## HTTP API

The page uses a small JSON API, which scripts on the same computer can use too.
`POST` requests need `Content-Type: application/json`.

| Request | Body | Response |
| --- | --- | --- |
| `GET /api/status` | | Loaded model, memory and limits |
| `GET /api/checkpoints` | | Checkpoints found under the root |
| `POST /api/load` | `{"checkpoint": "checkpoints/..."}` | Details of the loaded model |
| `POST /api/synthesize` | `{"text": "..."}` | WAV audio; timings in the `X-OpenSpeech-Meta` header |
| `POST /api/unload` | `{}` | Status after freeing the model |

Errors are JSON with an `error` message: 400 for invalid input, 403 for an
unrecognized host, 413 or 415 for a bad request body, 503 when free memory is
too low, and 500 for anything unexpected (the console shows the traceback).

```powershell
Invoke-WebRequest http://127.0.0.1:7860/api/synthesize -Method Post -ContentType application/json -Body '{"text": "Hello there."}' -OutFile hello.wav
```

## Memory and CPU safety

The playground is designed to run alongside training and preprocessing:

- Before loading a checkpoint it needs `--min-free-mib` (default 1,024) plus
  about 750 MiB of free RAM. Before generating it needs `--min-free-mib` plus
  about 250 MiB. Otherwise it refuses with a message and loads nothing.
- After `--idle-unload-minutes` (default 5) with no generation, the model is
  unloaded.
- It runs at below-normal CPU priority with `--threads 2`. Generation is slower
  while training runs. Raise `--threads` when the machine is otherwise idle.
- One generation runs at a time. Text is limited to 600 characters.

| Option | Default |
| --- | --- |
| `--port` | 7860 |
| `--checkpoint-root` | `checkpoints/` |
| `--checkpoint` | newest valid `selected.json` |
| `--threads` | 2 |
| `--min-free-mib` | 1024 |
| `--idle-unload-minutes` | 5 |
| `--vocoder` | `checkpoints/hifigan/generator_v1` |
| `--vocoder-config` | `checkpoints/hifigan/config_v1.json` |
| `--host` | `127.0.0.1` |
| `--allow-host` | none; repeatable |

## Network safety

On a loopback address the server answers only requests whose `Host` header is
`127.0.0.1`, `localhost` or `::1`. This stops another website from reaching it
by pointing its own domain at your computer (DNS rebinding). If you expose the
playground through a tunnel or local proxy, add its name with
`--allow-host demo.example.com`. A server bound to a non-loopback address, as in
the container deployment, does not check the header. There is no
authentication, so do not expose it to people you would not let use your CPU.

Synthesis is the same text-only path as `scripts/inference.py`: eSpeak NG
phonemes with text expansion, predicted durations, pitch and energy, then
HiFi-GAN. Checkpoints and generated audio stay on this computer.
