# 011 — A capped narration pause

[Experiment 010](010-narration-boundary.md) recovered “air, a sparrow”
by inserting one silence token, but the predicted pause exceeded 300 ms.
This ablation tests a shorter pause on a separate eight-prompt narration
set and checks that the existing question waveforms are untouched.

## Protocol

- Use Slump 6,000 with pretrained LJSpeech HiFi-GAN V1 and four CPU threads.
- Try one comma or semicolon break in text of at least 20 words, with at
  least six words on either side. Skip text containing `?` or `!`.
- Only insert at a token boundary with identical concatenated IPA and
  unchanged spoken model phones. Cap the resulting *predicted silence
  token* at 12 mel frames (139.3 ms); this is not a cap on total audible
  silence. The default uses only utterance-boundary silence tokens.
- The eight narration texts had no exact or six-word overlap with 13,100
  LJSpeech transcripts and no shared six-word span with the 76 existing
  standard and challenge prompts. These are development probes, not the
  sealed final evaluation.
- Score both systems with pinned Whisper base.en. On the unchanged
  challenge, require identical decoded audio for `ab-02` and `ab-03`, and
  independently report the full Slump regression budget.

```powershell
python -m scripts.synthesize_prompts --checkpoint checkpoints/phase-b/step-06000.pt --system default --output samples/slump-capped-pause/narration --prompts configs/narration_pause_dev.json --sets dev --threads 4
python -m scripts.synthesize_prompts --checkpoint checkpoints/phase-b/step-06000.pt --system capped --output samples/slump-capped-pause/narration --prompts configs/narration_pause_dev.json --sets dev --threads 4 --capped-narration-pause
python -m scripts.score_benchmark samples/slump-capped-pause/narration --words-only --threads 4
python -m scripts.compare_benchmark samples/slump-capped-pause/narration/word-results.csv --baseline default --candidates capped --sets dev --intelligibility-only --by-prompt
```

Repeat with `configs/kokoro_challenge.json` in a separate `challenge` output
directory. Then check the protected prompts and regression budgets:

```powershell
python -m scripts.check_identical_audio samples/slump-capped-pause/challenge --systems default capped --prompts ab-02 ab-03
python -m scripts.check_slump_regression samples/slump-capped-pause/challenge/word-results.csv --system capped
```

## Fresh narration

Seven of eight prompts got one silence token; all seven hit 12 frames,
and `np-06` was unchanged. Whisper made **5 versus 4 word edits** on
180 words (default 2.78%, capped 2.22%). One prompt gained two edits'
worth of clarity and another lost one. The paired interval for
capped minus default WER was −3.31 to +1.65 percentage points.
That is not enough evidence to make the policy a default.

## Challenge regression

The capped arm made **5 versus 8 edits** on 187 words. All three fewer
edits came from `ab-11` (“air, a sparrow”), which went from three errors
to zero. The cap also passed the pinned total regression budget.

Both question WAVs retained exactly the same decoded samples, channel
count, and sample rate. `ab-02` stayed at two edits and `ab-03` at one.
The container hashes differed despite identical samples, so the check
compares decoded audio and reports raw file hashes separately.

The existing challenge already informed the diagnosis. Its improvement
is a regression result, not an independent Kokoro match or a preference
win. The fresh narration gain was one word; capped pauses stay opt-in.

## Independent replication

A second suite, `configs/capped_pause_replication.json`, adds 10 narration
prompts and six questions, including four questions long enough to qualify
for a pause if the question guard failed. All 16 prompts had no exact or
six-word overlap with LJSpeech or with the 84 prompts already used in
evaluation, the Kokoro challenge, and the first narration probe.

On Slump 6,000 with four threads, the runner verified exact decoded audio
for all six questions before scoring. It applied one capped pause to all
ten narration prompts, and every applied duration was exactly 12 frames.
Whisper base.en made **14 edits on the default arm and 8 on the capped arm**
over 322 words (4.35% vs 2.48%). The paired WER interval was −3.60 to
−0.32 percentage points, so the gain is stronger than the first eight-prompt
probe. This is still an automated development result, not a human preference
or an official Arena score, and the policy remains opt-in.
