"""Text-only synthesis of the standardized prompts with an OpenSpeech checkpoint.

No reference durations, pitch, energy or pauses are used: input is the prompt text
only. Output follows benchmarks/common.py so scripts/score_benchmark.py can compare
it with other systems measured under the same conditions.
"""

import argparse
from pathlib import Path
from time import perf_counter

import torch

from benchmarks.common import SynthesisRecorder, file_megabytes, load_prompts, safe_label, sha256_file
from openspeech.config import AudioConfig, ModelConfig
from openspeech.models import OpenSpeech
from openspeech.tokenizer import EnglishPhonemizer, SILENCE, Vocabulary
from openspeech.tokenizer.fallback import PHONE_FALLBACK
from openspeech.tokenizer.normalize import TEXT_NORMALIZER
from openspeech.tokenizer.narration_pause import PAUSE_MS, POLICY, narration_pause_ids
from openspeech.tokenizer.pauses import PAUSE_POLICY
from openspeech.training.checkpoint import load_checkpoint
from openspeech.vocoder.hifigan import HiFiGAN
from openspeech.vocoder.mel_adapter import MelAdapter
from openspeech.vocoder.mel_postfilter import MelPostfilter
from scripts.inference import prepare_input


@torch.inference_mode()
def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--system", required=True, help="Label, e.g. openspeech-0.2.0-a5000")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--prompts", type=Path, default=Path("configs/eval_prompts.json"))
    parser.add_argument("--sets", nargs="+", default=["showcase", "dev"], choices=["showcase", "dev", "final"])
    parser.add_argument("--vocoder", type=Path, default=Path("checkpoints/hifigan/generator_v1"))
    parser.add_argument("--vocoder-config", type=Path, default=Path("checkpoints/hifigan/config_v1.json"))
    parser.add_argument("--threads", type=int, default=4)
    pauses = parser.add_mutually_exclusive_group()
    pauses.add_argument("--punctuation-pauses", action="store_true")
    pauses.add_argument("--capped-narration-pause", action="store_true")
    corrections = parser.add_mutually_exclusive_group()
    corrections.add_argument("--mel-adapter", type=Path)
    corrections.add_argument("--mel-postfilter", type=Path)
    parser.add_argument("--adapter-strength", type=float, default=0.5)
    args = parser.parse_args()
    if args.threads < 1:
        parser.error("--threads must be positive")
    for label, path in (("checkpoint", args.checkpoint), ("vocoder weights", args.vocoder),
                        ("vocoder config", args.vocoder_config), ("prompt file", args.prompts),
                        ("mel adapter", args.mel_adapter), ("mel postfilter", args.mel_postfilter)):
        if path is not None and not path.is_file():
            parser.error(f"Missing {label}: {path}")
    try:
        target = args.output / safe_label(args.system)
    except ValueError as error:
        parser.error(str(error))
    if target.exists():
        parser.error(f"{target} exists; use a new benchmark directory")
    torch.set_num_threads(args.threads)
    started = perf_counter()
    state = load_checkpoint(args.checkpoint)
    checkpoint_hash = sha256_file(args.checkpoint)
    audio = AudioConfig(**state["config"]["audio"])
    config = ModelConfig(**state["config"]["model"])
    vocabulary = Vocabulary(state["vocabulary"])
    model = OpenSpeech(config, len(vocabulary.symbols), audio.n_mels)
    model.load_state_dict(state["model"], strict=True)
    model.eval()
    updates = state.get("updates")
    del state
    vocoder = HiFiGAN(args.vocoder, args.vocoder_config, audio)
    adapter = (MelAdapter.load(args.mel_adapter, audio.n_mels, checkpoint_hash, args.adapter_strength)
               if args.mel_adapter else None)
    postfilter = (MelPostfilter.load(args.mel_postfilter, audio.n_mels, checkpoint_hash)
                  if args.mel_postfilter else None)
    phonemize = EnglishPhonemizer(expand=True)
    silence_id = vocabulary.ids[SILENCE]
    cap = min(config.max_phone_frames, max(1, PAUSE_MS * audio.sample_rate // (1000 * audio.hop_length)))
    load_seconds = perf_counter() - started
    acoustic = sum(p.numel() for p in model.parameters())
    # Count the state dict: under inference_mode, weight-norm removal leaves weights as plain tensors.
    vocoder_params = sum(t.numel() for t in vocoder.generator.state_dict().values())
    postfilter_params = sum(t.numel() for t in postfilter.parameters()) if postfilter else 0
    total_params = acoustic + vocoder_params + postfilter_params

    def synthesize(text: str) -> tuple[torch.Tensor, dict[str, float], int | None]:
        start = perf_counter()
        ids = narration_pause_ids(text, phonemize, vocabulary, config.max_phonemes) if args.capped_narration_pause else None
        inserted = ids is not None
        if ids is None:
            ids = prepare_input(text, phonemize, vocabulary, config.max_phonemes,
                                punctuation_pauses=args.punctuation_pauses)
        frontend_end = perf_counter()
        output = model(torch.tensor([ids]), torch.tensor([len(ids)]), pause_limit=(silence_id, cap) if inserted else None)
        mel = output["mel"][0]
        pause_frames = int(output["durations"][0, ids.index(silence_id, 1)]) if inserted else None
        acoustic_end = perf_counter()
        if adapter is not None:
            mel = adapter(mel)
        if postfilter is not None:
            mel = postfilter(mel)
        adapter_end = perf_counter()
        wave = vocoder.synthesize(mel)
        return wave, {"frontend": frontend_end - start, "acoustic": acoustic_end - frontend_end,
                      "mel_adapter": adapter_end - acoustic_end, "vocoder": perf_counter() - adapter_end}, pause_frames

    synthesize("Warm up the kernels before timing.")  # Identical untimed warm-up for every system.
    recorder = SynthesisRecorder(args.output, args.system, {
        "family": "OpenSpeech", "checkpoint": str(args.checkpoint), "updates": updates,
        "checkpoint_sha256": checkpoint_hash,
        "mel_adapter": ({"sha256": sha256_file(args.mel_adapter), "strength": args.adapter_strength}
                        if args.mel_adapter else None),
        "mel_postfilter": ({"sha256": sha256_file(args.mel_postfilter), "parameters": postfilter_params}
                           if args.mel_postfilter else None),
        "vocoder_sha256": sha256_file(args.vocoder),
        "vocoder_config_sha256": sha256_file(args.vocoder_config),
        "text_frontend": f"eSpeak NG en-us IPA + {TEXT_NORMALIZER}",
        "phone_fallback": PHONE_FALLBACK,
        "pause_policy": (POLICY if args.capped_narration_pause else
                         PAUSE_POLICY if args.punctuation_pauses else "utterance-boundaries-only"),
        "acoustic_parameters": acoustic, "vocoder_parameters": vocoder_params,
        "total_parameters": total_params,
        "deployable_fp32_weights_mib": total_params * 4 / 1024**2,
        "files_mib": {"acoustic_checkpoint_with_optimizer": file_megabytes(args.checkpoint),
                      "vocoder": file_megabytes(args.vocoder)},
        "threads": args.threads, "vocoder_name": f"HiFi-GAN {vocoder.variant}",
        "runtime_versions": {"torch": torch.__version__},
        "native_sample_rate": audio.sample_rate, "conditioning": "text only",
    })
    applied_pauses = {}
    for prompt in load_prompts(args.prompts, args.sets):
        start = perf_counter()
        wave, stages, pause_frames = synthesize(prompt["text"])
        recorder.add(prompt, wave.numpy(), audio.sample_rate, perf_counter() - start, stage_seconds=stages)
        if pause_frames is not None:
            applied_pauses[prompt["id"]] = pause_frames
    summary = recorder.finish(load_seconds, {"pause_cap_frames": cap, "applied_pause_frames": applied_pauses}
                              if args.capped_narration_pause else None)
    print(f"{args.system}: {summary['prompts']} prompts, aggregate RTF {summary['aggregate_rtf']:.3f}, "
          f"peak RAM {summary['peak_process_ram_mib']:.0f} MiB")


if __name__ == "__main__":
    main()
