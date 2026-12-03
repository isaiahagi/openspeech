"""Utilities for comparing phone-aligned and free-running acoustic outputs."""

from time import perf_counter

import torch
from torch import Tensor


def warp_frames(values: Tensor, source: Tensor, target: Tensor) -> Tensor:
    """Resample each phone independently with nearest frame-center sampling."""
    if source.shape != target.shape or source.ndim != 1 or len(values) != int(source.sum()):
        raise ValueError("Mismatched phone or frame grid")
    pieces = []
    cursor = 0
    for before, after in zip(source.tolist(), target.tolist()):
        if after:
            if not before:
                raise ValueError("Cannot warp a phone with no reference frames")
            positions = ((2 * torch.arange(after, device=values.device) + 1) * before) // (2 * after)
            pieces.append(values[cursor + positions])
        cursor += before
    if not pieces:
        raise ValueError("Cannot warp to an empty utterance")
    return torch.cat(pieces)


@torch.inference_mode()
def conditioning_grid(model, example: dict[str, Tensor], modes: list[str]
                      ) -> tuple[dict[str, dict[str, Tensor]], dict[str, float]]:
    phones = example["phones"][None]
    lengths = torch.tensor([phones.size(1)])
    durations = example["durations"][None]
    reference = {key: example[key][None] for key in ("pitch", "energy", "voiced")}
    outputs, elapsed = {}, {}

    def run(mode: str, **conditioning: Tensor) -> None:
        start = perf_counter()
        outputs[mode] = model(phones, lengths, **conditioning)
        elapsed[mode] = perf_counter() - start

    run("free")
    run("reference", durations=durations, **reference)
    if "predicted_prosody" in modes:
        run("predicted_prosody", durations=durations)
    if "predicted_timing" in modes:
        predicted = outputs["free"]["durations"]
        if not ((durations == 0) & (predicted > 0)).any():
            warped = {key: warp_frames(value[0], durations[0], predicted[0])[None]
                      for key, value in reference.items()}
            run("predicted_timing", durations=predicted, **warped)
    return outputs, elapsed
