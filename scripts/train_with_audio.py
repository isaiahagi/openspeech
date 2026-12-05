import argparse
import json
import re
import subprocess
import sys
from pathlib import Path

MILESTONE = 5000


def step_number(path: Path) -> int | None:
    match = re.fullmatch(r"step-(\d+)\.pt", path.name)
    return int(match[1]) if match else None


def next_target(current: int, target: int) -> int:
    return min((current // MILESTONE + 1) * MILESTONE, target)


def latest_checkpoint(root: Path) -> Path:
    choices = [(number, path) for path in root.glob("step-*.pt")
               if (number := step_number(path)) is not None and path.is_file()]
    if not choices:
        raise ValueError(f"No step checkpoints in {root}")
    return max(choices)[1]


def run(module: str, *args: str | Path) -> None:
    command = [sys.executable, "-m", module, *map(str, args)]
    print(subprocess.list2cmdline(command), flush=True)
    subprocess.run(command, check=True)


def validation_audio(args: argparse.Namespace, checkpoint: Path, update: int) -> None:
    label = f"openspeech-b{update}"
    folder = args.audio_output / label
    if (folder / "synthesis.json").is_file():
        return
    if folder.exists():
        raise ValueError(f"Move the incomplete validation audio folder before retrying: {folder}")
    print(f"Milestone {update}: writing text-only validation WAVs", flush=True)
    run("scripts.synthesize_prompts", "--checkpoint", checkpoint, "--system", label,
        "--output", args.audio_output, "--sets", "showcase", "--threads", args.audio_threads)


def train(args: argparse.Namespace) -> None:
    current_path = args.resume.resolve()
    current = step_number(current_path)
    if current is None or current_path != latest_checkpoint(current_path.parent).resolve():
        raise ValueError("Resume from the most recent step checkpoint in its training directory")
    if current >= args.steps:
        raise ValueError("The goal must exceed the resumed update")
    if args.stop_file.exists():
        raise ValueError("Remove the existing stop request before starting")
    root = current_path.parent
    lock = root / ".train-with-audio.lock"
    try:
        lock.touch(exist_ok=False)
    except FileExistsError:
        raise ValueError(f"Another run holds {lock}. If none is running, delete that file and retry.") from None
    try:
        if current % MILESTONE == 0:
            validation_audio(args, current_path, current)
        for _ in range(args.max_sessions):
            if current >= args.steps or args.stop_file.exists():
                break
            goal = next_target(current, args.steps)
            run("scripts.train_quality", "--config", args.config, "--cache", args.cache,
                "--output", root, "--resume", current_path, "--steps", goal, "--interval", 1000,
                "--warmup", 500, "--batch-frames", 4000, "--lr-schedule", "cosine",
                "--lr-total", 50000, "--max-seconds", args.session_seconds, "--stop-file", args.stop_file)
            latest = latest_checkpoint(root)
            updated = step_number(latest)
            if updated is None or not current < updated <= goal:
                if args.stop_file.exists():
                    break
                raise RuntimeError(f"Trainer did not save progress toward update {goal}")
            summary_file = root / f"session-{updated:05}.json"
            summary = json.loads(summary_file.read_text(encoding="utf-8"))
            if summary["updates"] != updated or summary["stop_reason"] not in {
                "session time limit", "stop file requested", "target reached",
            }:
                raise RuntimeError(f"Training did not end normally: {summary['stop_reason']}")
            current_path, current = latest, updated
            if current == goal:
                validation_audio(args, current_path, current)
        print(f"Latest saved checkpoint: {current_path}", flush=True)
    finally:
        lock.unlink()


def main() -> None:
    parser = argparse.ArgumentParser(description="Resume Phase B with separate validation WAVs every 5,000 updates.")
    parser.add_argument("--resume", type=Path, required=True)
    parser.add_argument("--steps", type=int, default=50000)
    parser.add_argument("--config", type=Path, default=Path("configs/openspeech_0.2.0_full.yaml"))
    parser.add_argument("--cache", type=Path, default=Path("cache/ljspeech-full"))
    parser.add_argument("--audio-output", type=Path, default=Path("samples/phase-b-validation-audio"))
    parser.add_argument("--stop-file", type=Path, default=Path("checkpoints/phase-b/stop.request"))
    parser.add_argument("--session-seconds", type=int, default=7100)
    parser.add_argument("--max-sessions", type=int, default=12)
    parser.add_argument("--audio-threads", type=int, default=4)
    args = parser.parse_args()
    if (not 1 <= args.session_seconds <= 7100 or not MILESTONE <= args.steps <= 50000
            or args.steps % MILESTONE or min(args.max_sessions, args.audio_threads) < 1):
        parser.error("Use positive bounds and a multiple-of-5,000 target up to 50,000")
    train(args)


if __name__ == "__main__":
    main()
