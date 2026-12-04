import argparse
import os
from importlib.metadata import version
from pathlib import Path
from time import perf_counter

from benchmarks.common import SynthesisRecorder, load_prompts

LANGUAGE = "english_7m_2026-10"
REVISION = "a7056f505a4a8ca72d8b5fb1440071d6f1a35739"
VOICE = "alba"
SYSTEM = "pocket-tts-7m-alba"


def main() -> None:
    parser = argparse.ArgumentParser(description="Benchmark the official Pocket TTS 7M stock voice on CPU.")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--prompts", type=Path, default=Path("configs/eval_prompts.json"))
    parser.add_argument("--sets", nargs="+", choices=["showcase", "dev"], default=["showcase", "dev"])
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--seed", type=int, default=1337)
    parser.add_argument("--offline", action="store_true", help="Require cached models and preset before measuring")
    args = parser.parse_args()
    if args.threads < 1 or args.seed < 0:
        parser.error("Use a positive thread count and a nonnegative seed")
    if version("pocket-tts") != "4.0.1":
        parser.error("Use pocket-tts==4.0.1 for the pinned model revision")
    prompts = load_prompts(args.prompts, args.sets)
    if (args.output / SYSTEM).exists():
        parser.error("Use a new benchmark directory for this system")
    os.environ["HF_HUB_DISABLE_IMPLICIT_TOKEN"] = "1"
    if args.offline:
        os.environ["HF_HUB_OFFLINE"] = "1"
    import torch
    from pocket_tts import TTSModel

    torch.set_num_threads(args.threads)
    torch.manual_seed(args.seed)
    started = perf_counter()
    with torch.inference_mode():
        model = TTSModel.load_model(language=LANGUAGE).eval()
        if model.has_voice_cloning:
            parser.error("Use a fresh competitor cache with the public no-cloning weight bundle")
        voice = model.get_state_for_audio_prompt(VOICE)
        load_seconds = perf_counter() - started
        model.generate_audio(voice, "Warm up the kernels before timing.")
        parameters = sum(t.numel() for t in model.parameters())
        recorder = SynthesisRecorder(args.output, SYSTEM, {
            "family": "Pocket TTS", "package": "pocket-tts 4.0.1", "voice": VOICE,
            "weights": f"kyutai/pocket-tts-without-voice-cloning@{REVISION} {LANGUAGE}",
            "weights_license": "CC BY 4.0", "conditioning": "text and upstream stock voice preset",
            "threads": args.threads, "seed": args.seed, "runtime_versions": {"torch": torch.__version__},
            "total_parameters": parameters, "deployable_fp32_weights_mib": parameters * 4 / 1024**2,
            "native_sample_rate": model.sample_rate, "offline": args.offline,
        })
        for prompt in prompts:
            started = perf_counter()
            wave = model.generate_audio(voice, prompt["text"])
            recorder.add(prompt, wave.cpu().numpy(), model.sample_rate, perf_counter() - started)
    report = recorder.finish(load_seconds)
    print(f"{SYSTEM}: {report['prompts']} prompts, aggregate RTF {report['aggregate_rtf']:.3f}")


if __name__ == "__main__":
    main()
