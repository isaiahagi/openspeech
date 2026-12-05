"""OpenSpeech Playground: a minimal local web UI for a trained OpenSpeech checkpoint.

Runs on 127.0.0.1 only, with the Python standard library as the web server and
OpenSpeech's own acoustic model and a local HiFi-GAN vocoder for synthesis.
No external TTS service is contacted. The core package is used read-only.

Checkpoints are discovered by scanning --checkpoint-root on every request, so new
checkpoints (e.g. Phase B) appear in the UI without restarting or rebuilding.

Memory safety: before loading a model or generating, available system RAM must
exceed --min-free-mib plus an estimate of what the step needs, so training and
preprocessing keep their headroom. An idle model is unloaded after
--idle-unload-minutes. The process runs at below-normal CPU priority.

  python -m playground.server            # then open http://127.0.0.1:7860
"""

import argparse
import gc
import hashlib
import io
import json
import os
import re
import sys
import threading
import time
import traceback
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import urlsplit

import numpy as np
import psutil
import soundfile as sf

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))  # so `scripts.inference` resolves from any working directory
STATIC = Path(__file__).resolve().parent / "static"
BRAND = ROOT / "brand"
MAX_TEXT = 600
LOAD_ESTIMATE_MIB = 750       # model + vocoder + checkpoint read, measured peak ~670 MiB
GENERATE_ESTIMATE_MIB = 250   # activations for a long sentence
CONTENT_TYPES = {".html": "text/html; charset=utf-8", ".css": "text/css; charset=utf-8",
                 ".js": "text/javascript; charset=utf-8", ".svg": "image/svg+xml",
                 ".png": "image/png", ".ico": "image/x-icon"}


# Everything is served locally; generated audio plays from a blob: URL.
CONTENT_SECURITY_POLICY = "default-src 'self'; media-src 'self' blob:; object-src 'none'; base-uri 'none'"
LOOPBACK_HOSTS = {"127.0.0.1", "localhost", "::1"}


class MemoryTooLow(RuntimeError):
    pass


def available_mib() -> float:
    return psutil.virtual_memory().available / 1024**2


def display_path(path: Path) -> str:
    """Repository-relative when possible; --checkpoint-root may also point elsewhere."""
    resolved = path.resolve()
    return resolved.relative_to(ROOT).as_posix() if resolved.is_relative_to(ROOT) else resolved.as_posix()


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def read_selection(marker: Path) -> Path | None:
    """The checkpoint named by a selected.json, or None if the file is unusable."""
    try:
        return (ROOT / json.loads(marker.read_text(encoding="utf-8"))["selected"]).resolve()
    except (OSError, ValueError, KeyError, TypeError):
        return None


class Engine:
    """Holds at most one loaded checkpoint; every model operation is serialized."""

    def __init__(self, args: argparse.Namespace):
        self.args = args
        self.lock = threading.Lock()
        self.model = self.vocoder = self.vocabulary = self.config = self.audio = self.phonemize = None
        self.info: dict | None = None
        self.last_used = time.monotonic()
        self.unloaded_reason: str | None = None

    # --- discovery -------------------------------------------------------------------------
    def selected_paths(self) -> set[Path]:
        markers = self.args.checkpoint_root.rglob("selected.json")
        return {path for path in map(read_selection, markers) if path is not None}

    def checkpoints(self) -> list[dict]:
        chosen = self.selected_paths()
        items = []
        for path in self.args.checkpoint_root.rglob("*.pt"):
            if "hifigan" in path.parts:
                continue
            try:
                stat = path.stat()
            except OSError:  # removed or replaced while a trainer was saving
                continue
            items.append({"path": display_path(path), "group": path.parent.name,
                          "name": path.stem, "mib": round(stat.st_size / 1024**2, 1),
                          "modified": stat.st_mtime, "selected": path.resolve() in chosen})
        return sorted(items, key=lambda item: (item["group"], item["name"]))

    def resolve(self, relative: str) -> Path:
        path = (ROOT / relative).resolve()
        root = self.args.checkpoint_root.resolve()
        if path.suffix != ".pt" or root not in path.parents or not path.is_file():
            raise ValueError("Choose a checkpoint listed by the playground")
        return path

    # --- memory gate -----------------------------------------------------------------------
    def require(self, needed_mib: float, action: str) -> None:
        free = available_mib()
        if free < self.args.min_free_mib + needed_mib:
            raise MemoryTooLow(
                f"Not enough free RAM to {action}: {free:.0f} MiB available, "
                f"{self.args.min_free_mib + needed_mib:.0f} MiB needed to keep "
                f"{self.args.min_free_mib} MiB for training and preprocessing. Try again later.")

    # --- model lifecycle -------------------------------------------------------------------
    def _unload(self, reason: str) -> None:
        self.model = self.vocoder = self.vocabulary = self.config = self.audio = None
        self.info, self.unloaded_reason = None, reason
        gc.collect()

    def load(self, path: Path) -> dict:
        with self.lock:
            return self._load(path)

    def _load(self, path: Path) -> dict:
        """Load a checkpoint. The caller holds the lock."""
        import torch
        from openspeech import __version__
        from openspeech.config import AudioConfig, ModelConfig
        from openspeech.models import OpenSpeech
        from openspeech.tokenizer import EnglishPhonemizer, Vocabulary
        from openspeech.training.checkpoint import load_checkpoint
        from openspeech.vocoder.hifigan import HiFiGAN

        if self.info and self.info["path"] == display_path(path):
            return self.info
        self._unload("replaced")
        self.require(LOAD_ESTIMATE_MIB, "load a checkpoint")
        torch.set_num_threads(self.args.threads)
        state = load_checkpoint(path)
        audio = AudioConfig(**state["config"]["audio"])
        config = ModelConfig(**state["config"]["model"])
        vocabulary = Vocabulary(state["vocabulary"])
        model = OpenSpeech(config, len(vocabulary.symbols), audio.n_mels)
        model.load_state_dict(state["model"], strict=True)
        model.eval()
        info = {
            "path": display_path(path), "name": path.stem, "group": path.parent.name,
            "package_version": __version__, "checkpoint_version": state.get("version"),
            "kind": state.get("kind"), "updates": state.get("updates"),
            "initialized_from": (state.get("initialized_from") or {}).get("checkpoint"),
            "training_clips": len(state.get("training_ids") or []) or None,
            "vocabulary_size": len(vocabulary.symbols),
            "acoustic_parameters": sum(p.numel() for p in model.parameters()),
            "sample_rate": audio.sample_rate, "sha256": sha256(path),
            "selected": path.resolve() in self.selected_paths(),
        }
        del state
        vocoder = HiFiGAN(self.args.vocoder, self.args.vocoder_config, audio)
        info["vocoder"] = f"HiFi-GAN {vocoder.variant} (22.05 kHz)"
        info["vocoder_parameters"] = sum(t.numel() for t in vocoder.generator.state_dict().values())
        if self.phonemize is None:
            self.phonemize = EnglishPhonemizer(expand=True)
        self.model, self.vocoder, self.vocabulary, self.config, self.audio = (
            model, vocoder, vocabulary, config, audio)
        self.info, self.unloaded_reason, self.last_used = info, None, time.monotonic()
        gc.collect()
        return info

    def synthesize(self, text: str) -> tuple[bytes, dict]:
        import torch
        from scripts.inference import prepare_input

        text = " ".join(text.split())
        if not text:
            raise ValueError("Enter some text")
        if len(text) > MAX_TEXT:
            raise ValueError(f"Keep text under {MAX_TEXT} characters")
        with self.lock:  # held from load to metadata, so nothing can unload the model in between
            if self.model is None:
                self._load(self.args.default_checkpoint_path)
            self.require(GENERATE_ESTIMATE_MIB, "generate speech")
            started = time.perf_counter()
            with torch.inference_mode():
                ids = prepare_input(text, self.phonemize, self.vocabulary, self.config.max_phonemes)
                mel = self.model(torch.tensor([ids]), torch.tensor([len(ids)]))["mel"][0]
                wave = self.vocoder.synthesize(mel).clamp(-1, 1).numpy()
            seconds = time.perf_counter() - started
            self.last_used = time.monotonic()
            sample_rate, checkpoint = self.audio.sample_rate, self.info["path"]
        buffer = io.BytesIO()
        sf.write(buffer, wave.astype(np.float32), sample_rate, format="WAV", subtype="PCM_16")
        duration = len(wave) / sample_rate
        return buffer.getvalue(), {"generation_seconds": seconds, "audio_seconds": duration,
                                   "rtf": seconds / duration if duration else None,
                                   "phones": len(ids) - 2, "checkpoint": checkpoint}

    def unload_when_idle(self) -> None:
        while True:
            time.sleep(15)
            if self.model is not None and time.monotonic() - self.last_used > self.args.idle_unload_minutes * 60:
                if self.lock.acquire(blocking=False):
                    try:
                        self._unload("idle")
                    finally:
                        self.lock.release()

    def status(self) -> dict:
        return {"loaded": self.info, "unloaded_reason": self.unloaded_reason,
                "default_checkpoint": display_path(self.args.default_checkpoint_path),
                "available_mib": round(available_mib()), "min_free_mib": self.args.min_free_mib,
                "load_needs_mib": self.args.min_free_mib + LOAD_ESTIMATE_MIB,
                "generate_needs_mib": self.args.min_free_mib + GENERATE_ESTIMATE_MIB,
                "process_mib": round(psutil.Process().memory_info().rss / 1024**2),
                "threads": self.args.threads, "max_text": MAX_TEXT,
                "idle_unload_minutes": self.args.idle_unload_minutes}


def text_field(body: dict, name: str) -> str:
    value = body.get(name, "")
    if not isinstance(value, str):
        raise ValueError(f"'{name}' must be a string")
    return value


def host_allowed(header: str, bind: str, extra: list[str]) -> bool:
    """Block DNS rebinding: a loopback server only answers to loopback names."""
    if bind not in LOOPBACK_HOSTS:
        return True
    try:
        name = urlsplit(f"//{header}").hostname
    except ValueError:
        return False
    return name in LOOPBACK_HOSTS | {value.lower() for value in extra}


def make_handler(engine: Engine):
    bind = getattr(engine.args, "host", "127.0.0.1")
    extra = getattr(engine.args, "allow_host", [])

    class Handler(BaseHTTPRequestHandler):
        server_version = "OpenSpeechPlayground"

        def log_message(self, fmt, *values):  # quieter console: one line per API call
            if self.path.startswith("/api/"):
                print(f"{self.command} {self.path} {values[1] if len(values) > 1 else ''}", flush=True)

        def send(self, status: int, body: bytes, content_type: str, headers: dict | None = None) -> None:
            self.send_response(status)
            self.send_header("Content-Type", content_type)
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-store")
            self.send_header("X-Content-Type-Options", "nosniff")
            self.send_header("Referrer-Policy", "no-referrer")
            self.send_header("Content-Security-Policy", CONTENT_SECURITY_POLICY)
            for key, value in (headers or {}).items():
                self.send_header(key, value)
            self.end_headers()
            self.wfile.write(body)

        def json(self, status: int, payload) -> None:
            self.send(status, json.dumps(payload).encode(), "application/json")

        def file(self, path: Path) -> None:
            if not path.is_file() or path.suffix not in CONTENT_TYPES:
                self.json(HTTPStatus.NOT_FOUND, {"error": "Not found"})
            else:
                self.send(HTTPStatus.OK, path.read_bytes(), CONTENT_TYPES[path.suffix])

        def rejected_host(self) -> bool:
            if host_allowed(self.headers.get("Host", ""), bind, extra):
                return False
            self.json(HTTPStatus.FORBIDDEN, {"error": "Unrecognized Host header; see --allow-host"})
            return True

        def do_GET(self) -> None:
            if self.rejected_host():
                return
            try:
                self.route_get()
            except OSError as error:  # e.g. the checkpoint folder became unreadable
                traceback.print_exc()
                self.json(HTTPStatus.INTERNAL_SERVER_ERROR, {"error": f"{type(error).__name__}: {error}"})

        def route_get(self) -> None:
            route = self.path.split("?", 1)[0]
            if route == "/":
                self.file(STATIC / "index.html")
            elif route == "/favicon.ico":
                self.file(BRAND / "favicon.ico")
            elif re.fullmatch(r"/static/[\w.-]+", route):
                self.file(STATIC / route.rsplit("/", 1)[1])
            elif re.fullmatch(r"/brand/[\w.-]+\.(svg|png|ico)", route):
                self.file(BRAND / route.rsplit("/", 1)[1])
            elif route == "/api/status":
                self.json(HTTPStatus.OK, engine.status())
            elif route == "/api/checkpoints":
                self.json(HTTPStatus.OK, {"checkpoints": engine.checkpoints()})
            else:
                self.json(HTTPStatus.NOT_FOUND, {"error": "Not found"})

        def do_POST(self) -> None:
            if self.rejected_host():
                return
            # Requiring a JSON body forces a CORS preflight, so other websites cannot drive the model.
            if self.headers.get("Content-Type", "").split(";")[0] != "application/json":
                return self.json(HTTPStatus.UNSUPPORTED_MEDIA_TYPE, {"error": "Send application/json"})
            try:
                length = int(self.headers.get("Content-Length") or 0)
            except ValueError:
                length = -1
            if length < 0:  # read(-1) would block until the client hangs up
                return self.json(HTTPStatus.BAD_REQUEST, {"error": "Invalid Content-Length"})
            if length > 16_384:
                return self.json(HTTPStatus.REQUEST_ENTITY_TOO_LARGE, {"error": "Request too large"})
            try:
                body = json.loads(self.rfile.read(length) or b"{}")
                if not isinstance(body, dict):
                    raise ValueError("Send a JSON object")
                if self.path == "/api/load":
                    self.json(HTTPStatus.OK, engine.load(engine.resolve(text_field(body, "checkpoint"))))
                elif self.path == "/api/synthesize":
                    audio, meta = engine.synthesize(text_field(body, "text"))
                    self.send(HTTPStatus.OK, audio, "audio/wav",
                              {"X-OpenSpeech-Meta": json.dumps(meta)})
                elif self.path == "/api/unload":
                    with engine.lock:
                        engine._unload("manual")
                    self.json(HTTPStatus.OK, engine.status())
                else:
                    self.json(HTTPStatus.NOT_FOUND, {"error": "Not found"})
            except MemoryTooLow as error:
                self.json(HTTPStatus.SERVICE_UNAVAILABLE, {"error": str(error), "memory": True})
            except (ValueError, json.JSONDecodeError) as error:
                self.json(HTTPStatus.BAD_REQUEST, {"error": str(error)})
            except Exception as error:  # surface, don't crash the server
                traceback.print_exc()  # the response carries one line; keep the cause in the console
                self.json(HTTPStatus.INTERNAL_SERVER_ERROR, {"error": f"{type(error).__name__}: {error}"})

    return Handler


class PlaygroundServer(ThreadingHTTPServer):
    # On Windows, address reuse lets a second server silently share a busy port.
    allow_reuse_address = os.name != "nt"


def default_checkpoint(root: Path) -> Path:
    """The most recently written selected.json under the checkpoint root wins."""
    for marker in sorted(root.rglob("selected.json"), key=lambda p: p.stat().st_mtime, reverse=True):
        path = read_selection(marker)
        if path is not None and path.is_file():
            return path
    return (root / "latest.pt").resolve()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--host", default="127.0.0.1",
                        help="Bind address; keep 127.0.0.1 locally (0.0.0.0 only inside a container)")
    parser.add_argument("--allow-host", action="append", default=[], metavar="NAME",
                        help="Extra Host name to accept on a loopback server, e.g. a tunnel domain")
    parser.add_argument("--port", type=int, default=7860)
    parser.add_argument("--checkpoint-root", type=Path, default=ROOT / "checkpoints")
    parser.add_argument("--checkpoint", type=Path, help="Default checkpoint (default: the newest selected.json)")
    parser.add_argument("--vocoder", type=Path, default=ROOT / "checkpoints/hifigan/generator_v1")
    parser.add_argument("--vocoder-config", type=Path, default=ROOT / "checkpoints/hifigan/config_v1.json")
    parser.add_argument("--threads", type=int, default=2, help="CPU threads for inference (keep low while training)")
    parser.add_argument("--min-free-mib", type=int, default=1024,
                        help="RAM that must stay free for other work after loading or generating")
    parser.add_argument("--idle-unload-minutes", type=float, default=5)
    args = parser.parse_args()
    if args.threads < 1 or args.min_free_mib < 0 or not args.idle_unload_minutes > 0:
        parser.error("--threads and --idle-unload-minutes must be positive; --min-free-mib cannot be negative")
    if not 0 <= args.port <= 65535:
        parser.error("--port must be between 0 and 65535")
    args.checkpoint_root = args.checkpoint_root.resolve()
    args.default_checkpoint_path = (args.checkpoint.resolve() if args.checkpoint
                                    else default_checkpoint(args.checkpoint_root))
    for label, path in (("checkpoint", args.default_checkpoint_path), ("vocoder", args.vocoder),
                        ("vocoder config", args.vocoder_config)):
        if not path.is_file():
            parser.error(f"Missing {label}: {path}")
    try:  # yield the CPU to training and preprocessing
        process = psutil.Process()
        process.nice(psutil.BELOW_NORMAL_PRIORITY_CLASS if psutil.WINDOWS else 10)
    except (psutil.Error, AttributeError):
        pass
    engine = Engine(args)
    try:
        server = PlaygroundServer((args.host, args.port), make_handler(engine))
    except OSError as error:
        parser.error(f"Cannot listen on {args.host}:{args.port} ({error}); is a playground already running?")
    threading.Thread(target=engine.unload_when_idle, daemon=True).start()
    print(f"OpenSpeech Playground on http://{args.host}:{args.port}  "
          f"(default {display_path(args.default_checkpoint_path)}; model loads on first use)", flush=True)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass


if __name__ == "__main__":
    main()
