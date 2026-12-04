import numpy as np

from benchmarks.common import validate_prompt_ids

METRICS = {"wer": ("word_edits", "word_count"), "cer": ("char_edits", "char_count"),
           "per": ("phone_edits", "phone_count")}


def paired_deltas(reference: list[dict], candidate: list[dict], *, draws: int, seed: int) -> dict:
    if not reference or not candidate or draws < 1:
        raise ValueError("Provide nonempty systems and a positive number of bootstrap draws")
    validate_prompt_ids(reference)
    validate_prompt_ids(candidate)
    by_id = {row["id"]: row for row in candidate}
    if set(by_id) != {row["id"] for row in reference}:
        raise ValueError("Systems must cover identical prompt IDs")
    reference = sorted(reference, key=lambda row: row["id"])
    matched = [by_id[row["id"]] for row in reference]
    for a, b in zip(reference, matched):
        if any(a[key] != b[key] for key in ("text", "set", "category")):
            raise ValueError(f"Prompt metadata differs for {a['id']}")
    rng = np.random.default_rng(seed)
    samples = rng.integers(0, len(reference), size=(draws, len(reference)))
    result = {}
    for metric, (errors, count) in METRICS.items():
        sizes = np.array([int(row[count]) for row in reference])
        if sizes.tolist() != [int(row[count]) for row in matched] or np.any(sizes < 0) or not sizes.sum():
            raise ValueError(f"Invalid or incompatible {count} denominators")
        before = np.array([int(row[errors]) for row in reference])
        after = np.array([int(row[errors]) for row in matched])
        if np.any(before < 0) or np.any(after < 0):
            raise ValueError(f"Negative {errors}")
        denominators = sizes[samples].sum(axis=1)
        valid = denominators > 0
        if not valid.any():
            raise ValueError(f"No bootstrap draws contain a nonzero {count} denominator")
        delta = after - before
        estimates = delta[samples].sum(axis=1)[valid] / denominators[valid]
        result[metric] = {
            "baseline": float(before.sum() / sizes.sum()),
            "candidate": float(after.sum() / sizes.sum()),
            "delta": float(delta.sum() / sizes.sum()),
            "interval_95": np.quantile(estimates, [0.025, 0.975]).tolist(),
            "count": int(sizes.sum()),
            "baseline_edits": int(before.sum()),
            "candidate_edits": int(after.sum()),
        }
    return result
