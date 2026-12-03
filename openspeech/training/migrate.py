"""Warm-start a model on a new phone vocabulary without disturbing learned weights.

Only the embedding table depends on the vocabulary. Rows for shared symbols are
copied exactly; new symbols start at the mean learned phone embedding. A
migration is accepted only if the migrated model reproduces the source model's
output bit-for-bit on a phone sequence made of shared symbols.
"""

import torch

from openspeech.models import OpenSpeech


def migrate_state(state: dict, source_vocab: list[str], target_vocab: list[str]) -> tuple[dict, list[str]]:
    weights = state["embedding.weight"]
    source_ids = {symbol: index for index, symbol in enumerate(source_vocab)}
    learned = weights[2:].mean(dim=0)  # exclude <pad> (zero) and keep <sil> out of the mean's index 0..1
    table = learned.repeat(len(target_vocab), 1)
    added = []
    for index, symbol in enumerate(target_vocab):
        if symbol in source_ids:
            table[index] = weights[source_ids[symbol]]
        else:
            added.append(symbol)
    table[0].zero_()
    return {**state, "embedding.weight": table}, added


@torch.inference_mode()
def verify_migration(source: OpenSpeech, target: OpenSpeech, source_vocab: list[str],
                     target_vocab: list[str]) -> float:
    shared = [s for s in source_vocab[1:] if s in target_vocab]
    if len(shared) < 3:
        raise ValueError("Too few shared symbols to verify a migration")
    sequence = (shared * 3)[:min(48, 3 * len(shared))]
    source.eval()
    target.eval()
    a = source(torch.tensor([[source_vocab.index(s) for s in sequence]]), torch.tensor([len(sequence)]))
    b = target(torch.tensor([[target_vocab.index(s) for s in sequence]]), torch.tensor([len(sequence)]))
    if not torch.equal(a["durations"], b["durations"]):
        raise ValueError("Migrated model changed predicted durations on shared phones")
    difference = (a["mel"] - b["mel"]).abs().max().item()
    if difference != 0:
        raise ValueError(f"Migrated model changed mel output on shared phones (max |diff| {difference})")
    return difference
