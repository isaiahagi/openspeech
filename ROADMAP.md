# Roadmap

Where OpenSpeech is headed. Plans change, nothing here is a promise or a date.

**Current version:** `v0.2.0.dev0` · experimental · **Model:** Monsoon v1

---

## Done

- [x] Acoustic model, preprocessing and training infrastructure
- [x] HiFi-GAN integration
- [x] Forced alignment on a pilot subset
- [x] Small-subset training, checkpoint resume and first synthesis
- [x] Speech-quality experiment with fixed seen/held-out evaluation
- [x] Memory-safe long training, text-only benchmark and competitor baselines
- [x] Full LJSpeech download, verification and frozen splits

## Now

- [ ] **Full-corpus training and quality evaluation**
  Scale past the pilot and get real, repeatable quality numbers. The full corpus is prepared and the first Phase B training session is done; training continues.

## Coming soon

### 1. Desktop app

OpenSpeech without the terminal. Type text, get speech, all running locally on your machine.

- [ ] Local synthesis, CPU-first
- [ ] Simple UI for text in, audio out
- [ ] Export to WAV

### 2. Website

A home for the project on the web.

- [ ] Landing page
- [ ] Docs and getting started
- [ ] Audio samples
- [ ] Try it in the browser

### 3. APIs

Use OpenSpeech from your own code.

- [ ] Text-to-speech endpoint
- [ ] API keys
- [ ] Usage docs and examples

### 4. Plans for paying users

Paid tiers for people who want more than the free stuff. Details to be announced.

- [ ] Pricing and tiers
- [ ] Accounts and billing
- [ ] Usage limits

---

Got an idea or something you want to see sooner? Open an issue.
