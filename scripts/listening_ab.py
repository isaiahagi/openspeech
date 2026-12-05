import argparse
import json
import secrets
from pathlib import Path
from tempfile import TemporaryDirectory

import librosa
import numpy as np
import soundfile as sf

from benchmarks.common import normalize_for_listening, safe_label, validate_prompt_ids
from scripts.score_listening import bootstrap

RATE = 22050
PAGE = """<!doctype html>
<html lang="en"><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<title>Blind speech preference test</title>
<style>
body{font:17px/1.5 system-ui,sans-serif;max-width:42rem;margin:2rem auto;padding:0 1rem}
button{font:inherit;margin:.35rem;padding:.65rem} audio{width:100%} p{margin-block:1rem}
</style>
<main>
<h1>Which clip sounds better?</h1>
<p>Listen to both clips before choosing. Judge naturalness, clarity, pronunciation, and rhythm together.
Choose “No preference” if neither is better. Please complete the test once. No name, email, or login is needed.</p>
<button id="start">Start</button>
<section id="trial" hidden>
<p id="progress" aria-live="polite"></p><p id="text"></p>
<p>Clip A</p><audio id="a" controls preload="none" aria-label="Clip A"></audio>
<p>Clip B</p><audio id="b" controls preload="none" aria-label="Clip B"></audio>
<div><button data-pick="a">Prefer A</button><button data-pick="b">Prefer B</button>
<button data-pick="tie">No preference</button></div>
</section>
<section id="done" hidden><p>Thanks. Save your anonymous response and send it back to the organizer.</p>
<button id="save">Save votes</button></section>
</main>
<script>
const kit = __KIT_JSON__;
const trials = kit.trials;
const id = Array.from(crypto.getRandomValues(new Uint8Array(12)), v => v.toString(16).padStart(2, "0")).join("");
const el = name => document.getElementById(name);
function shuffle(array) {
  for (let i = array.length - 1; i > 0; i--) {
    const j = Math.floor(Math.random() * (i + 1));
    [array[i], array[j]] = [array[j], array[i]];
  }
  return array;
}
let index = 0;
const votes = [];
el("start").onclick = () => {
  shuffle(trials);
  const first = Math.random() < .5 ? 0 : 1;
  trials.forEach((trial, i) => { if ((i + first) % 2) trial.pair.reverse(); });
  el("start").hidden = true;
  el("trial").hidden = false;
  show();
};
function show() {
  const trial = trials[index];
  el("progress").textContent = `Pair ${index + 1} of ${trials.length}`;
  el("text").textContent = trial.text;
  el("a").src = `audio/${trial.pair[0]}.wav`;
  el("b").src = `audio/${trial.pair[1]}.wav`;
}
document.querySelectorAll("[data-pick]").forEach(button => button.onclick = () => {
  const trial = trials[index];
  const pick = button.dataset.pick;
  votes.push({id: trial.id, choice: pick === "tie" ? "tie" : trial.pair[pick === "a" ? 0 : 1]});
  if (++index < trials.length) show();
  else {
    el("a").pause(); el("b").pause();
    el("trial").hidden = true; el("done").hidden = false;
  }
});
el("save").onclick = () => {
  const url = URL.createObjectURL(new Blob([JSON.stringify({kit: kit.id, id, votes})], {type: "application/json"}));
  const link = document.createElement("a"); link.href = url; link.download = `votes-${id}.json`; link.click();
  setTimeout(() => URL.revokeObjectURL(url), 1000);
};
</script></html>
"""


def build(source: Path, destination: Path, first: str, second: str) -> None:
    systems = [safe_label(first), safe_label(second)]
    if first.casefold() == second.casefold():
        raise ValueError("Systems must be distinct")
    prompts = []
    for system in systems:
        items = json.loads((source / system / "synthesis.json").read_text(encoding="utf-8"))["items"]
        validate_prompt_ids(items)
        prompts.append({item["id"]: (item["text"], item["set"], item["category"]) for item in items})
    if not prompts[0] or prompts[0] != prompts[1]:
        raise ValueError("Systems must cover the same prompts and text")
    if destination.exists():
        raise FileExistsError(f"{destination} exists; use a new folder")
    destination.parent.mkdir(parents=True, exist_ok=True)
    # Assemble beside the target and rename at the end, so a bad WAV leaves no half-built kit.
    with TemporaryDirectory(prefix=".listening-", dir=destination.parent) as temporary:
        staging = Path(temporary) / "kit-root"
        count = _write_kit(source, staging, systems, prompts[0])
        staging.rename(destination)
    print(f"Built {count} blind pairs in {destination / 'kit'}")


def _write_kit(source: Path, destination: Path, systems: list[str], prompts: dict) -> int:
    kit_id = secrets.token_hex(8)
    entries, key = [], {}
    audio_dir = destination / "kit" / "audio"
    audio_dir.mkdir(parents=True)
    for prompt, (text, _, _) in sorted(prompts.items()):
        tokens = {}
        for system in systems:
            wave, rate = sf.read(source / system / "raw" / f"{prompt}.wav", dtype="float32")
            if wave.ndim != 1 or not wave.size or not np.isfinite(wave).all() or not np.any(wave):
                raise ValueError(f"Invalid mono WAV: {system}/{prompt}")
            if rate != RATE:
                wave = librosa.resample(wave, orig_sr=rate, target_sr=RATE)
            token = secrets.token_hex(10)
            tokens[token] = system
            sf.write(audio_dir / f"{token}.wav", normalize_for_listening(wave), RATE, subtype="PCM_16")
        entries.append({"id": prompt, "text": text, "pair": list(tokens)})
        key[prompt] = tokens
    payload = json.dumps({"id": kit_id, "trials": entries}).replace("<", "\\u003c")
    (destination / "kit" / "index.html").write_text(PAGE.replace("__KIT_JSON__", payload), encoding="utf-8")
    (destination / "key.json").write_text(json.dumps({"kit": kit_id, "systems": systems, "pairs": key}),
                                           encoding="utf-8")
    (destination / "votes").mkdir()
    return len(entries)


def count_ballot(ballot: dict, key: dict) -> tuple[int, int, int]:
    if ballot["kit"] != key["kit"]:
        raise ValueError("Vote file is for a different kit")
    pairs, visited = key["pairs"], set()
    counts = [0, 0, 0]
    for row in ballot["votes"]:
        prompt, choice = row["id"], row["choice"]
        if prompt not in pairs or prompt in visited:
            raise ValueError("Unexpected or duplicate trial")
        visited.add(prompt)
        if choice == "tie":
            counts[2] += 1
        elif choice in pairs[prompt]:
            counts[key["systems"].index(pairs[prompt][choice])] += 1
        else:
            raise ValueError("Invalid choice")
    if visited != pairs.keys():
        raise ValueError("Incomplete ballot")
    return tuple(counts)


def score(path: Path) -> dict:
    key = json.loads((path / "key.json").read_text(encoding="utf-8"))
    ids, shares = set(), []
    totals = np.zeros(3, dtype=int)
    for file in sorted((path / "votes").glob("*.json")):
        ballot = json.loads(file.read_text(encoding="utf-8"))
        identifier = ballot["id"]
        if not identifier or identifier in ids:
            raise ValueError("Missing or duplicate ballot ID")
        counts = count_ballot(ballot, key)
        ids.add(identifier)
        totals += counts
        shares.append((counts[0] + counts[2] / 2) / sum(counts))
    return {"status": "collected" if shares else "pending", "systems": key["systems"],
            "prompts": len(key["pairs"]), "ballots": len(shares), "first_wins": int(totals[0]),
            "second_wins": int(totals[1]), "ties": int(totals[2]),
            "first_preference": float(np.mean(shares)) if shares else None,
            "interval_95": bootstrap(shares, seed=2026), "official_elo": None}


def main() -> None:
    parser = argparse.ArgumentParser(description="Build or score a local blind A/B listening test.")
    sub = parser.add_subparsers(dest="action", required=True)
    builder = sub.add_parser("build")
    builder.add_argument("benchmark", type=Path)
    builder.add_argument("--output", type=Path, required=True)
    builder.add_argument("--systems", nargs=2, required=True)
    scorer = sub.add_parser("score")
    scorer.add_argument("directory", type=Path)
    args = parser.parse_args()
    try:
        if args.action == "build":
            build(args.benchmark, args.output, *args.systems)
        else:
            report = json.dumps(score(args.directory), indent=2) + "\n"
            (args.directory / "results.json").write_text(report, encoding="utf-8")
            print(report, end="")
    except (OSError, KeyError, TypeError, ValueError) as error:
        parser.error(f"{type(error).__name__}: {error}")


if __name__ == "__main__":
    main()
