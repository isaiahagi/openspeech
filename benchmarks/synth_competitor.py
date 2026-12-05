"""Run a competing local TTS system on the standardized prompts (competitor venv only).

  .venv-competitors/Scripts/python.exe -m benchmarks.synth_competitor --system piper-ljspeech-medium ...

Measurement matches scripts/synthesize_prompts.py: one untimed warm-up sentence,
the same thread budget, and per-prompt wall time covering text processing through
waveform. Weights are read from competitors/ at the revisions in benchmarks/README.md.
"""

import argparse
import json
import os
from importlib.metadata import version
from pathlib import Path
from time import perf_counter

import numpy as np

from benchmarks.common import SynthesisRecorder, file_megabytes, load_prompts, sha256_file

ROOT = Path("competitors")
PIPER_REVISION = "670c4b326e8dfbdbbe6c14a9c5f56d4bb93dcd05"
KOKORO_REVISION = "f3ff3571791e39611d31c381e3a41a3af07b4987"


def require_files(*paths: Path) -> None:
    for path in paths:
        if not path.is_file():
            raise FileNotFoundError(f"Missing competitor file {path}; see benchmarks/README.md")


def piper_system(quality: str, threads: int):
    model = ROOT / "piper" / f"en_US-ljspeech-{quality}.onnx"
    config = model.with_suffix(".onnx.json")
    require_files(model, config)

    import onnxruntime
    from piper import PiperVoice
    from piper.config import PiperConfig

    voice_config = PiperConfig.from_dict(json.loads(config.read_text(encoding="utf-8")))
    options = onnxruntime.SessionOptions()
    options.intra_op_num_threads = threads
    options.inter_op_num_threads = 1
    session = onnxruntime.InferenceSession(str(model), sess_options=options, providers=["CPUExecutionProvider"])
    voice = PiperVoice(session=session, config=voice_config)
    rate = voice.config.sample_rate

    def synthesize(text: str) -> np.ndarray:
        return np.concatenate([chunk.audio_float_array for chunk in voice.synthesize(text)])

    import onnx  # Parameter count from the graph initializers.
    graph = onnx.load(str(model)).graph
    parameters = int(sum(np.prod(t.dims) for t in graph.initializer))
    return synthesize, rate, {
        "family": "Piper (VITS, ONNX)", "package": f"piper-tts {version('piper-tts')} (GPL-3.0-or-later)",
        "runtime_versions": {"onnxruntime": version("onnxruntime")},
        "weights": f"rhasspy/piper-voices@{PIPER_REVISION} en_US-ljspeech-{quality}",
        "artifact_sha256": {"onnx": sha256_file(model), "config": sha256_file(config)},
        "weights_license": "repository tagged MIT; dataset public domain (model card)",
        "training_data": "LJSpeech (same speaker as OpenSpeech)",
        "total_parameters": parameters, "acoustic_parameters": None,
        "parameter_note": "end-to-end VITS: no separate acoustic/vocoder split; counted from ONNX initializers",
        "files_mib": {"onnx": file_megabytes(model)}, "deployable_fp32_weights_mib": file_megabytes(model),
        "native_sample_rate": rate, "text_frontend": "embedded eSpeak NG",
    }


def kokoro_system(voice_name: str, threads: int):
    weights = ROOT / "kokoro" / "kokoro-v1_0.pth"
    config = ROOT / "kokoro" / "config.json"
    voice_path = ROOT / "kokoro" / "voices" / f"{voice_name}.pt"
    require_files(weights, config, voice_path)

    import torch
    from kokoro import KModel, KPipeline

    torch.set_num_threads(threads)
    model = KModel(repo_id="hexgrad/Kokoro-82M", config=str(config),
                   model=str(weights)).eval()
    pipeline = KPipeline(lang_code="a", repo_id="hexgrad/Kokoro-82M", model=model)
    voice = pipeline.load_voice(str(voice_path))
    parameters = sum(p.numel() for p in model.parameters())

    def synthesize(text: str) -> np.ndarray:
        with torch.inference_mode():
            parts = [result.audio.numpy() for result in pipeline(text, voice=voice, speed=1)
                     if result.audio is not None]
        return np.concatenate(parts)

    return synthesize, 24000, {
        "family": "Kokoro (StyleTTS 2 lineage + ISTFTNet decoder)",
        "package": f"kokoro {version('kokoro')} / misaki {version('misaki')}",
        "runtime_versions": {"torch": torch.__version__},
        "weights": f"hexgrad/Kokoro-82M@{KOKORO_REVISION} kokoro-v1_0.pth, voice {voice_name}",
        "artifact_sha256": {"weights": sha256_file(weights), "config": sha256_file(config),
                            "voice": sha256_file(voice_path)},
        "weights_license": "Apache-2.0", "training_data": "a few hundred hours, mixed sources (model card)",
        "total_parameters": parameters, "acoustic_parameters": None,
        "parameter_note": "decoder-integrated; no separate vocoder; counted from loaded PyTorch modules",
        "files_mib": {"weights": file_megabytes(weights)}, "deployable_fp32_weights_mib": file_megabytes(weights),
        "native_sample_rate": 24000, "text_frontend": "misaki G2P (eSpeak NG fallback)",
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--system", required=True,
                        choices=["piper-ljspeech-medium", "piper-ljspeech-high", "kokoro-af_heart", "kokoro-am_michael"])
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--prompts", type=Path, default=Path("configs/eval_prompts.json"))
    parser.add_argument("--sets", nargs="+", default=["showcase", "dev"], choices=["showcase", "dev", "final"])
    parser.add_argument("--threads", type=int, default=4)
    args = parser.parse_args()
    if args.threads < 1:
        parser.error("--threads must be positive")
    os.environ.setdefault("HF_HUB_OFFLINE", "1")
    started = perf_counter()
    family, _, variant = args.system.partition("-")
    try:
        if family == "piper":
            synthesize, rate, provenance = piper_system(variant.removeprefix("ljspeech-"), args.threads)
        else:
            synthesize, rate, provenance = kokoro_system(variant, args.threads)
    except FileNotFoundError as error:
        parser.error(str(error))
    load_seconds = perf_counter() - started
    synthesize("Warm up the kernels before timing.")
    recorder = SynthesisRecorder(args.output, args.system, {**provenance, "threads": args.threads,
                                                            "conditioning": "text only"})
    for prompt in load_prompts(args.prompts, args.sets):
        start = perf_counter()
        wave = synthesize(prompt["text"])
        recorder.add(prompt, wave, rate, perf_counter() - start)
    summary = recorder.finish(load_seconds)
    print(json.dumps({k: summary[k] for k in ("system", "prompts", "aggregate_rtf", "peak_process_ram_mib")}))


if __name__ == "__main__":
    main()
