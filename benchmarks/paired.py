"""Compare two systems on identical prompts, resampling whole prompts for intervals."""

import numpy as np

from benchmarks.common import validate_prompt_ids

METRICS = {"wer": ("word_edits", "word_count"), "cer": ("char_edits", "char_count"),
           "per": ("phone_edits", "phone_count")}
MAX_DRAW_CELLS = 500_000


def bootstrap_interval(delta: np.ndarray, sizes: np.ndarray, draws: int, seed: int) -> list[float]:
    rng = np.random.default_rng(seed)
    batch_size = max(1, MAX_DRAW_CELLS // len(sizes))
    estimates = np.empty(draws, dtype=np.float64)
    used = 0
    for offset in range(0, draws, batch_size):
        indices = rng.integers(0, len(sizes), size=(min(batch_size, draws - offset), len(sizes)))
        counts = sizes[indices].sum(axis=1)
        valid = counts > 0
        values = delta[indices].sum(axis=1)[valid] / counts[valid]
        estimates[used:used + len(values)] = values
        used += len(values)
    if not used:
        raise ValueError("No bootstrap draws contain a nonzero denominator")
    return np.quantile(estimates[:used], [0.025, 0.975]).tolist()


def paired_deltas(reference: list[dict], candidate: list[dict], *, draws: int, seed: int,
                  include_timing: bool = True) -> dict:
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
    result = {}
    for metric, (errors, count) in METRICS.items():
        if metric == "per" and all(row.get(count) in (None, "") for row in reference + matched):
            continue
        sizes = np.array([int(row[count]) for row in reference])
        if sizes.tolist() != [int(row[count]) for row in matched] or np.any(sizes < 0) or not sizes.sum():
            raise ValueError(f"Invalid or incompatible {count} denominators")
        before = np.array([int(row[errors]) for row in reference])
        after = np.array([int(row[errors]) for row in matched])
        if np.any(before < 0) or np.any(after < 0):
            raise ValueError(f"Negative {errors}")
        delta = after - before
        result[metric] = {
            "baseline": float(before.sum() / sizes.sum()),
            "candidate": float(after.sum() / sizes.sum()),
            "delta": float(delta.sum() / sizes.sum()),
            "interval_95": bootstrap_interval(delta, sizes, draws, seed),
            "count": int(sizes.sum()),
            "baseline_edits": int(before.sum()),
            "candidate_edits": int(after.sum()),
        }
    if include_timing and all("synthesis_seconds" in row and "seconds" in row for row in reference + matched):
        def aggregate_rtf(rows: list[dict]) -> float:
            audio = np.array([float(row["seconds"]) for row in rows])
            compute = np.array([float(row["synthesis_seconds"]) for row in rows])
            if not np.isfinite(audio).all() or not np.isfinite(compute).all() or np.any(audio <= 0) or np.any(compute < 0):
                raise ValueError("Invalid audio duration or synthesis time")
            return float(compute.sum() / audio.sum())

        before_rtf, after_rtf = aggregate_rtf(reference), aggregate_rtf(matched)
        result["rtf"] = {"baseline": before_rtf, "candidate": after_rtf,
                         "speedup": before_rtf / after_rtf if after_rtf > 0 else None}
    return result
