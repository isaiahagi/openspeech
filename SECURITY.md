# Security

OpenSpeech is experimental research code. Only the latest `main` branch is maintained.

## Reporting a vulnerability

Please do not put the details in a public issue. If the repository's **Security**
tab offers **Report a vulnerability**, use that. Otherwise open an issue that
only says you have a security report, with no technical details, and the
maintainer will arrange a private channel.

## Things to know when running it

- The playground has no accounts or authentication. By default it listens on
  `127.0.0.1` and rejects requests carrying an unrecognized `Host` header. With
  `--host 0.0.0.0`, anyone who can reach the port can use the model.
- Checkpoints are loaded with PyTorch's `weights_only=True`. Still, only load
  model and vocoder files from sources you trust.
- `scripts/fetch_hifigan.py` verifies each download against a pinned SHA-256.
