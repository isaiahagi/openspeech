import argparse
import json
import subprocess
import sys
from pathlib import Path

from benchmarks.common import load_prompts
from scripts.check_identical_audio import compare_audio


def questions_and_narration(path: Path) -> list[str]:
    prompts = load_prompts(path, ["dev"])
    questions = [prompt for prompt in prompts if prompt["category"] == "question"]
    if not questions or not any(prompt["category"] == "narration" for prompt in prompts):
        raise ValueError("Benchmark requires both narration and question prompts")
    if any("?" not in prompt["text"] for prompt in questions):
        raise ValueError("Mark every protected question with a question mark")
    return [prompt["id"] for prompt in questions]


def run(module: str, *args: str | Path) -> None:
    cmd = [sys.executable, "-m", module, *map(str, args)]
    print(subprocess.list2cmdline(cmd), flush=True)
    subprocess.run(cmd, check=True)


def verify_pause_frames(report: dict, questions: list[str]) -> int:
    cap, frames = report.get("pause_cap_frames"), report.get("applied_pause_frames")
    if type(cap) is not int or cap < 1 or not isinstance(frames, dict) or not frames:
        raise ValueError("Capped synthesis must record a cap and at least one applied pause")
    for key, count in frames.items():
        if key in questions:
            raise ValueError(f"Pause was applied to protected question {key}")
        if type(count) is not int or not 1 <= count <= cap:
            raise ValueError(f"{key}: pause exceeds the validated frame range")
    return len(frames)


def benchmark(checkpoint: Path, prompts: Path, output: Path, threads: int) -> None:
    questions = questions_and_narration(prompts)
    options = ("--checkpoint", checkpoint, "--prompts", prompts, "--output", output,
               "--sets", "dev", "--threads", str(threads))
    run("scripts.synthesize_prompts", "--system", "default", *options)
    run("scripts.synthesize_prompts", "--system", "capped", "--capped-narration-pause", *options)
    report = compare_audio(output, "default", "capped", questions)
    (output / "questions.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    if not report["identical"]:
        raise RuntimeError("Question audio changed; see questions.json")
    print(f"Verified exact decoded audio on {len(questions)} protected questions", flush=True)
    capped = json.loads((output / "capped/synthesis.json").read_text(encoding="utf-8"))
    applied = verify_pause_frames(capped, questions)
    print(f"Verified {applied} applied pauses within the frame cap", flush=True)
    run("scripts.score_benchmark", output, "--words-only", "--threads", str(threads))
    run("scripts.compare_benchmark", output / "word-results.csv", "--baseline", "default",
        "--candidates", "capped", "--sets", "dev", "--intelligibility-only", "--by-category",
        "--by-prompt", "--output", output / "paired.json")


def main() -> None:
    parser = argparse.ArgumentParser(description="Compare capped pauses and verify question audio before scoring.")
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--prompts", type=Path, default=Path("configs/capped_pause_replication.json"))
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--threads", type=int, default=4)
    args = parser.parse_args()
    if args.threads < 1 or args.output.exists():
        parser.error("Use positive threads and a new output directory")
    benchmark(args.checkpoint, args.prompts, args.output, args.threads)


if __name__ == "__main__":
    main()
