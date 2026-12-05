"""Build an offline, blind listening test from a scored benchmark directory.

Clips are RMS-normalized, resampled to one rate (so sample rate cannot reveal the
system), renamed to random tokens, and shuffled per listener. Optional human
reference anchors are real LJSpeech development recordings. The answer key is
written beside the kit as key.json: keep it away from listeners.
"""

import argparse
import json
import random
import secrets
from pathlib import Path

import librosa
import numpy as np
import soundfile as sf

from benchmarks.common import normalize_for_listening, safe_label, validate_prompt_ids

RATE = 22050
DIMENSIONS = ["naturalness", "clarity", "pronunciation", "rhythm", "overall"]
ANCHORS = ["LJ029-0180", "LJ040-0236", "LJ016-0230", "LJ015-0136"]  # fixed development clips

PAGE = """<!DOCTYPE html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>OpenSpeech listening evaluation</title>
<style>
body{font:16px/1.5 system-ui,sans-serif;max-width:46rem;margin:2rem auto;padding:0 1rem;color:#1d1d1f}
h1{font-size:1.4rem}.card{border:1px solid #ccc;border-radius:8px;padding:1rem 1.25rem;margin:1rem 0}
.row{display:flex;align-items:center;gap:.75rem;margin:.4rem 0;border:0;padding:0}.row .l{float:left;width:9rem;padding:0}
.row label{display:inline-flex;align-items:center;gap:.2rem}button{font:inherit;padding:.5rem 1rem}
.text{font-style:italic;color:#444}.muted{color:#666;font-size:.9rem}
</style></head><body>
<h1>Speech listening evaluation</h1>
<div id="intro" class="card">
<p>You will hear short synthetic or recorded speech clips. Systems are hidden and the order is random.
Use headphones in a quiet room, listen to each clip at least once in full, and rate it on each scale:
<b>1</b> = bad, <b>2</b> = poor, <b>3</b> = fair, <b>4</b> = good, <b>5</b> = excellent.</p>
<ul class="muted"><li><b>Naturalness</b>: how much it sounds like a real person speaking.</li>
<li><b>Clarity</b>: freedom from noise, buzz, muffling and artifacts.</li>
<li><b>Pronunciation</b>: words and sounds are said correctly.</li>
<li><b>Rhythm</b>: timing, pauses and emphasis sound appropriate.</li>
<li><b>Overall</b>: your overall preference for this clip.</li></ul>
<p><label>Listener ID (choose a made-up code, not your name): <input id="who" maxlength="24"></label></p>
<button onclick="start()">Start</button></div>
<div id="trial" class="card" hidden></div>
<div id="done" class="card" hidden><p>Thank you. Download your ratings and return the file to the organizer.</p>
<button onclick="save()">Download ratings</button></div>
<script>
const TRIALS = __TRIALS__;
const DIMS = __DIMS__;
let order = [], index = 0, answers = [], who = "";
function seeded(seed){let s=0;for(const c of seed)s=(s*31+c.charCodeAt(0))>>>0;return()=>((s=(s*1664525+1013904223)>>>0)/4294967296);}
function start(){who=document.getElementById("who").value.trim();if(!who){alert("Enter a listener ID");return;}
 const r=seeded(who);order=TRIALS.map((t,i)=>[r(),i]).sort((a,b)=>a[0]-b[0]).map(p=>p[1]);
 document.getElementById("intro").hidden=true;show();}
function show(){const t=TRIALS[order[index]],el=document.getElementById("trial");el.hidden=false;
  el.innerHTML=`<p class="muted">Clip ${index+1} of ${TRIALS.length}</p><p class="text"></p>
 <audio controls preload="auto" src="audio/${t.token}.wav" style="width:100%"></audio>`+
 DIMS.map(d=>`<fieldset class="row"><legend class="l">${d[0].toUpperCase()+d.slice(1)}</legend>`+[1,2,3,4,5].map(v=>
 `<label><input type="radio" name="${d}" value="${v}">${v}</label>`).join("")+`</fieldset>`).join("")+
  `<p><button onclick="next()">Next</button></p>`;el.querySelector(".text").textContent=`“${t.text}”`;}
function next(){const t=TRIALS[order[index]],a={token:t.token,position:index};
 for(const d of DIMS){const v=document.querySelector(`input[name=${d}]:checked`);if(!v){alert("Rate every scale");return;}a[d]=+v.value;}
 answers.push(a);index++;if(index<TRIALS.length)show();else{document.getElementById("trial").hidden=true;document.getElementById("done").hidden=false;}}
function save(){const blob=new Blob([JSON.stringify({kit:"__KIT__",listener:who,completed:new Date().toISOString(),ratings:answers},null,2)],{type:"application/json"});
 const a=document.createElement("a");a.href=URL.createObjectURL(blob);a.download=`ratings-${who}.json`;a.click();}
</script></body></html>
"""


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("benchmark", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--systems", nargs="+", required=True)
    parser.add_argument("--prompts", nargs="+", help="Prompt IDs (default: all showcase prompts)")
    parser.add_argument("--anchors", type=Path, help="LJSpeech root for real-recording anchors")
    parser.add_argument("--seed", type=int, default=2026)
    args = parser.parse_args()
    if args.output.exists():
        raise SystemExit(f"{args.output} exists")
    if len({safe_label(system).casefold() for system in args.systems}) != len(args.systems):
        parser.error("System labels must be distinct")
    if args.prompts:
        validate_prompt_ids([{"id": key} for key in args.prompts])
    rng = random.Random(args.seed)
    trials, key = [], {}
    expected = None
    for system in args.systems:
        manifest = args.benchmark / system / "synthesis.json"
        if not manifest.is_file():
            parser.error(f"{system}: no synthesis.json in {args.benchmark}")
        summary = json.loads(manifest.read_text(encoding="utf-8"))
        chosen = [i for i in summary["items"] if (i["id"] in args.prompts if args.prompts else i["set"] == "showcase")]
        validate_prompt_ids(chosen)
        prompts = {item["id"]: (item["text"], item["set"], item["category"]) for item in chosen}
        if not prompts or (args.prompts and set(prompts) != set(args.prompts)):
            parser.error(f"{system} does not cover the requested listening prompts")
        if expected is not None and prompts != expected:
            parser.error(f"{system} uses different listening prompts")
        expected = prompts
        for item in chosen:
            wave, rate = sf.read(args.benchmark / system / "raw" / f"{item['id']}.wav", dtype="float32")
            trials.append((system, item["id"], item["text"], wave, rate))
    if args.anchors:
        rows = (args.anchors / "metadata.csv").read_text(encoding="utf-8-sig").splitlines()
        texts = dict(line.split("|")[0::2] for line in rows if line.strip())
        for clip in ANCHORS:
            wave, rate = sf.read(args.anchors / "wavs" / f"{clip}.wav", dtype="float32")
            trials.append(("human-reference-ljspeech", clip, texts[clip], wave, rate))
    rng.shuffle(trials)
    (args.output / "kit" / "audio").mkdir(parents=True)
    entries = []
    for system, prompt, text, wave, rate in trials:
        token = secrets.token_hex(6)
        if rate != RATE:
            wave = librosa.resample(wave, orig_sr=rate, target_sr=RATE)
        sf.write(args.output / "kit" / "audio" / f"{token}.wav", normalize_for_listening(np.asarray(wave)), RATE,
                 subtype="PCM_16")
        entries.append({"token": token, "text": text})
        key[token] = {"system": system, "prompt": prompt}
    kit_id = secrets.token_hex(4)
    trial_json = json.dumps(entries).replace("<", "\\u003c")
    page = (PAGE.replace("__TRIALS__", trial_json).replace("__DIMS__", json.dumps(DIMENSIONS))
            .replace("__KIT__", kit_id))
    (args.output / "kit" / "index.html").write_text(page, encoding="utf-8")
    (args.output / "key.json").write_text(json.dumps({"kit": kit_id, "seed": args.seed, "sample_rate": RATE,
                                                      "dimensions": DIMENSIONS, "clips": key}, indent=2) + "\n",
                                          encoding="utf-8")
    (args.output / "ratings").mkdir()
    (args.output / "README.txt").write_text(
        "Blind listening evaluation kit\n\n"
        "1. Send listeners ONLY the 'kit' folder. They open kit/index.html in a browser (works offline).\n"
        "2. Each listener downloads ratings-<id>.json; collect those files into the 'ratings' folder.\n"
        "3. Run: python -m scripts.score_listening \"<this folder>\"\n\n"
        "key.json reveals which system made each clip. Do not share it with listeners.\n"
        f"Clips: {len(entries)}; systems: {', '.join(sorted({k['system'] for k in key.values()}))}.\n"
        "Ratings: 1-5 absolute category rating on naturalness, clarity, pronunciation, rhythm, overall.\n"
        "Status: PENDING until real listeners return ratings. No scores have been collected.\n",
        encoding="utf-8")
    print(f"Wrote {len(entries)} anonymized clips to {args.output}")


if __name__ == "__main__":
    main()
