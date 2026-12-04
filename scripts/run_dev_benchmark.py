import argparse
import subprocess
import sys
from pathlib import Path

from benchmarks.common import safe_label


def run(executable: str, module: str, *args: str) -> None:
    command = [executable, "-m", module, *args]
    print(subprocess.list2cmdline(command), flush=True)
    subprocess.run(command, check=True)


def main() -> None:
    parser = argparse.ArgumentParser(description="Run a matched dev-only OpenSpeech, Piper and Kokoro benchmark.")
    parser.add_argument("--checkpoint", nargs=2, action="append", required=True, metavar=("LABEL", "PATH"))
    parser.add_argument("--v2", nargs=2, type=Path, metavar=("WEIGHTS", "CONFIG"),
                        help="Also render each acoustic checkpoint with HiFi-GAN V2")
    parser.add_argument("--v3", nargs=2, type=Path, metavar=("WEIGHTS", "CONFIG"),
                        help="Also render each acoustic checkpoint with HiFi-GAN V3")
    parser.add_argument("--competitor-python", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--threads", type=int, default=4)
    args = parser.parse_args()
    if args.threads < 1:
        parser.error("--threads must be positive")
    competitors = ("piper-ljspeech-medium", "kokoro-af_heart")
    variants = {tag: paths for tag, paths in (("v2", args.v2), ("v3", args.v3)) if paths is not None}
    names = [label for name, _ in args.checkpoint for label in (name, *(f"{name}-{tag}" for tag in variants))]
    names += list(competitors)
    try:
        canonical = [safe_label(name).casefold() for name in names]
    except ValueError as error:
        parser.error(str(error))
    if len(set(canonical)) != len(canonical):
        parser.error("System labels must be distinct")
    for path in [args.competitor_python, *(Path(p) for _, p in args.checkpoint),
                 *(path for pair in variants.values() for path in pair)]:
        if not path.is_file():
            parser.error(f"Missing file: {path}")
    args.output.mkdir(parents=True, exist_ok=False)
    shared = ("--output", str(args.output), "--threads", str(args.threads), "--sets", "showcase", "dev")
    for name, checkpoint in args.checkpoint:
        run(sys.executable, "scripts.synthesize_prompts", "--system", name, "--checkpoint", checkpoint, *shared)
        for tag, (weights, config) in variants.items():
            run(sys.executable, "scripts.synthesize_prompts", "--system", f"{name}-{tag}", "--checkpoint", checkpoint,
                "--vocoder", str(weights), "--vocoder-config", str(config), *shared)
    for name in competitors:
        run(str(args.competitor_python.resolve()), "benchmarks.synth_competitor", "--system", name, *shared)
    run(sys.executable, "scripts.score_benchmark", str(args.output), "--threads", str(args.threads))
    run(sys.executable, "scripts.compare_benchmark", str(args.output / "results.csv"),
        "--baseline", names[0], "--candidates", *names[1:], "--output", str(args.output / "paired.json"))


if __name__ == "__main__":
    main()
