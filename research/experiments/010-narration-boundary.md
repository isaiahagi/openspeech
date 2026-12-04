# 010 — The “air, a sparrow” boundary

On challenge prompt `ab-11`, Whisper heard “air, a sparrow” as
“arasparo” at both Slump 6,000 and 22,870. The existing optional pause
policy had no effect: it requires the exact IPA token list to match
when text is split into clauses. eSpeak tokenizes the end of “air” as
`ɛɹ` when read as a clause and as `ɛ` then `ɹ` in the full prompt.
The concatenated IPA is identical, and the cut falls between full-input
tokens: at spoken phone 34, between `ɹ` and `ɐ`.

## Reproduce

```powershell
python -m scripts.diagnose_phrase_boundary --checkpoint checkpoints/phase-b/step-06000.pt --output samples/slump-phrase-window-6000 --threads 4
python -m scripts.score_benchmark samples/slump-phrase-window-6000 --words-only --threads 4
```

For update 22,870 repeat with `step-22870.pt` and a different output
directory. The tool writes `boundary.json` and three arms of matched
raw/listening WAVs. It rejects real pronunciation changes, cuts inside
phone tokens, and phone alias changes across the tested boundary.
The third arm inserts one silence token at the specified boundary
without changing the spoken phone sequence. It does not change normal
synthesis or the existing optional pause policy.

## Result

| Checkpoint | Condition | Predicted silence token | Longest quiet run near boundary | Word edits / 27 |
| ---: | --- | ---: | ---: | ---: |
| 6,000 | Default or optional pauses (identical input) | 0 ms | 45 ms | 3 |
| 6,000 | One inserted token | 337 ms | 374 ms | 0 |
| 22,870 | Default or optional pauses (identical input) | 0 ms | 45 ms | 3 |
| 22,870 | One inserted token | 441 ms | 509 ms | 0 |

WAV timing is a low-energy proxy: longest RMS run below −40 dBFS,
in 5 ms blocks within ±300 ms of the predicted boundary. None of these
reported runs touched the window edge. This is not an alignment to
human perception, and token insertion also changed neighboring phone
durations. One inspected and already-known prompt is evidence for
the mechanism, not an independent performance gain. The inserted pause
is long; the next experiment should test a conservative rule and a
duration cap on unseen narration without hurting the question cases.
