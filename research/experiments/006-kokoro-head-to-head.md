# 006 — Kokoro head-to-head

[Artificial Analysis Speech Arena](https://artificialanalysis.ai/text-to-speech)
showed Kokoro 82M v1.0 at 1059.78 quality Elo (1049.78–1069.78 listed 95%
interval) when checked on 2026-12-04. This is a networked leaderboard
rating. The local outcome below is a preference share, not an Elo
estimate, a submission, or a leaderboard result.

## Protocol

- Compare the selected OpenSpeech 6,000/V1 and Kokoro 82M `af_heart` on
  12 original prompts covering conversation, questions, narration, contrast
  and numbers. No prompt exactly matched or shared a six-word sequence
  with the 13,100 LJSpeech transcripts. The sealed final set is untouched.
- Match text; resample playback to 22,050 Hz and normalize volume. Hide
  system names and counterbalance A/B placement. Do not tell listeners
  which system produced which voice. Results are for these voices and prompts.
- Each listener completes one anonymous ballot. The scorer counts explicit
  ties as half a win and bootstraps the listener, not the individual clip.
  Identical ballot files are rejected; repeated participation across
  separate browser sessions cannot be detected automatically.
- Preset pilot gate: at least 20 independent complete ballots and a 95%
  interval entirely above 50% before claiming a local preference win.
  Recruit listeners without telling them how to vote. A win here would
  still not establish an official score or a general quality lead.
- The first OpenSpeech render detected three unsupported eSpeak tokens.
  The inference-only fallback maps two known compounds into supported
  phones and handles a glottal stop before syllabic `n`. It does not
  rewrite the prompts or change training data. Unsupported sounds outside
  these narrow rules still error instead of being silently dropped.

## Running the comparison

Render both systems with `--prompts configs/kokoro_challenge.json --sets dev`
into the same benchmark directory, producing separate system folders.

```powershell
python -m scripts.listening_ab build samples/kokoro-challenge-v1 --systems openspeech-b6000 kokoro-af_heart --output samples/kokoro-challenge-v1/listening
python -m scripts.listening_ab score samples/kokoro-challenge-v1/listening
```

Share only the `listening/kit/` folder. The page runs offline and asks for
no name, email or login. Returned JSON votes go in `listening/votes/`.
Keep `key.json` and raw ballots private; publish only aggregate results.

## First automated results

The first matched run rendered all 12 prompts. Whisper base.en measured
**8 edits / 187 reference words (4.3% WER) for OpenSpeech 6,000/V1**
and **3 / 187 (1.6%) for Kokoro**. Kokoro's observed advantage was
2.67 percentage points (paired 95% interval: 0 to 6.12 points).
The five extra OpenSpeech errors came from two prompts: a conversational
question and the long narration. This is a separate set from the 36
prompts on which OpenSpeech had scored one fewer edit.

At one thread with the trainer active, OpenSpeech used 573 MiB peak RAM
and RTF 1.223; Kokoro used 1,365 MiB and RTF 1.446. This is a local pilot
under load, not an idle-machine latency result. The listening kit has
no human preference score yet.

The 9,000-update V1 checkpoint made **9 edits / 187 words (4.8%)** on the
same prompts, versus 8 for the selected checkpoint and 3 for Kokoro. The
9,000 checkpoint's gap to Kokoro was 3.21 percentage points (paired 95%
interval: 0 to 6.28). This follow-up did not recover the clarity gap. The
6,000/V1 checkpoint and original blind listening kit remain unchanged.
