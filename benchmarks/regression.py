"""Check word errors against pinned budgets on an unchanged prompt set."""

from benchmarks.common import validate_prompt_ids


def check_word_budget(rows: list[dict], prompts: list[dict], rules: dict) -> dict:
    validate_prompt_ids(rows)
    expected = {item["id"]: item for item in prompts}
    actual = {row["id"]: row for row in rows}
    if expected.keys() != actual.keys():
        missing = sorted(expected.keys() - actual.keys())
        extra = sorted(actual.keys() - expected.keys())
        raise ValueError(f"Prompt IDs do not match; missing={missing}, extra={extra}")
    edits, counts = {}, {}
    for key, prompt in expected.items():
        row = actual[key]
        if any(row[field] != prompt[field] for field in ("set", "category", "text")):
            raise ValueError(f"{key}: prompt metadata changed")
        try:
            count, edit = int(row["word_count"]), int(row["word_edits"])
        except (TypeError, ValueError) as error:
            raise ValueError(f"{key}: invalid word counts") from error
        if count <= 0 or edit < 0:
            raise ValueError(f"{key}: invalid word counts")
        edits[key], counts[key] = edit, count
    total_words, total_edits = sum(counts.values()), sum(edits.values())
    if total_words != rules["word_count"]:
        raise ValueError(f"Normalized reference word count changed: {total_words} vs {rules['word_count']}")
    focus = {}
    for key, budget in rules["focus"].items():
        if counts.get(key) != budget["word_count"]:
            raise ValueError(f"{key}: normalized reference word count changed")
        focus[key] = {"word_edits": edits[key], "word_count": counts[key],
                      "max_word_edits": budget["max_word_edits"],
                      "passed": edits[key] <= budget["max_word_edits"]}
    maximum = rules["max_word_edits"]
    return {"passed": total_edits <= maximum and all(item["passed"] for item in focus.values()),
            "prompts": len(expected), "word_edits": total_edits, "word_count": total_words,
            "max_word_edits": maximum, "focus": focus}
