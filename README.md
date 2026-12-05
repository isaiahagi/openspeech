<div align="center">
<picture>
<source media="(prefers-color-scheme: dark)" srcset="assets/logo-white.png">
<img src="assets/logo-black.png" alt="Crescent moon logo" width="112">
</picture>
<h1>OpenSpeech</h1>
<p><strong>Monsoon v1</strong> · open-source neural text-to-speech that runs on a CPU</p>
<p>
<img alt="Version 0.2.0.dev0" src="https://img.shields.io/badge/version-0.2.0.dev0-111111?style=flat-square">
<img alt="Status: experimental" src="https://img.shields.io/badge/status-experimental-111111?style=flat-square">
<img alt="Python 3.10 to 3.12" src="https://img.shields.io/badge/python-3.10--3.12-111111?style=flat-square">
<a href="LICENSE"><img alt="License: Apache 2.0" src="https://img.shields.io/badge/license-Apache%202.0-111111?style=flat-square"></a>
</p>
<p>
<a href="#about">About</a> ·
<a href="#current-development">Current development</a> ·
<a href="#results">Results</a> ·
<a href="#get-started">Get started</a> ·
<a href="#roadmap">Roadmap</a>
</p>
</div>

<hr>

<h2 id="about">About</h2>
<p>OpenSpeech is an independent, open-source text-to-speech project. The goal is a small voice model that you can train and run on an ordinary computer, and that can be measured honestly against bigger TTS systems.</p>
<p><strong>Monsoon v1</strong> is the name of its acoustic model: a compact FastSpeech 2-inspired network, trained from scratch, that predicts duration, pitch, voicing and energy. It speaks American English with a single voice.</p>
<p align="center"><code>Text → Phonemes → Monsoon v1 → Mel spectrogram → HiFi-GAN → WAV</code></p>
<p>OpenSpeech is the name of the project and the Python package. Monsoon v1 is a model name, not a claim that the software has reached a 1.0 release.</p>
<blockquote>
<p><strong>Heads up:</strong> no trained weights or audio are shipped yet. To hear Monsoon v1 today, you train it yourself.</p>
</blockquote>

<h2 id="current-development">Current development</h2>
<p>OpenSpeech is experimental and under active work. Here is where things stand.</p>
<table>
<thead>
<tr><th align="left">Area</th><th align="left">Status</th></tr>
</thead>
<tbody>
<tr><td><strong>Training</strong></td><td>The full LJSpeech corpus is prepared (10,377 aligned clips) and training has reached 22,870 updates. The 6,000-update checkpoint is still the default, because the newer one did not beat it on the benchmarks.</td></tr>
<tr><td><strong>Pauses and rhythm</strong></td><td>Pauses at punctuation are too short. A capped narration pause reduced word errors in <a href="research/experiments/011-capped-narration-pause.md">automated tests</a>, but remains opt-in.</td></tr>
<tr><td><strong>Speed</strong></td><td>Smaller HiFi-GAN vocoders were <a href="research/experiments/004-phase-b-continuation.md">substantially faster in a CPU pilot</a>. V1 stays the default until their quality is confirmed.</td></tr>
<tr><td><strong>Listening tests</strong></td><td>Not done yet. A blind listening kit exists, so no claim about how natural the voice sounds is made.</td></tr>
</tbody>
</table>
<p>Every experiment is written up in <a href="research/experiments"><code>research/experiments/</code></a>. Logs and file names there that say "Slump" refer to the model now called Monsoon v1.</p>

<h2 id="results">Results</h2>
<p>Text-only synthesis on 36 development prompts, measured on the same PC with the same automated scorer. Lower is better in every column.</p>
<table>
<thead>
<tr><th align="left">System</th><th align="right">Word error</th><th align="right">Character error</th><th align="right">Real-time factor</th><th align="right">Peak RAM</th></tr>
</thead>
<tbody>
<tr><td><strong>Monsoon v1</strong> (full corpus, 6,000 updates)</td><td align="right"><strong>2.3%</strong></td><td align="right"><strong>1.1%</strong></td><td align="right">0.346</td><td align="right">641 MiB</td></tr>
<tr><td>Kokoro-82M</td><td align="right">2.6%</td><td align="right">1.1%</td><td align="right">0.378</td><td align="right">1,407 MiB</td></tr>
<tr><td>Piper LJSpeech medium</td><td align="right">4.0%</td><td align="right">1.3%</td><td align="right">0.038</td><td align="right">385 MiB</td></tr>
</tbody>
</table>
<p><strong>How to read this:</strong> on these prompts Monsoon v1 is level with the others on automated intelligibility, not ahead. The gaps are a few words, and the same prompts were used to pick the checkpoint. On a <a href="research/experiments/009-slump-22870.md">separate 12-prompt challenge</a>, Kokoro made fewer word errors (1.6% vs 4.3%) while Monsoon v1 used less than half the peak RAM. Piper is far faster.</p>
<p>Earlier runs: <a href="research/experiments/001-training-readiness.md">001</a>, <a href="research/experiments/002-speech-quality.md">002</a>, <a href="research/experiments/003-natural-speech.md">003</a>. Full details are in the <a href="MODEL_CARD.md">model card</a>.</p>

<h2 id="get-started">Get started</h2>
<p>You need 64-bit Python 3.10–3.12. Everything runs on CPU PyTorch.</p>
<h3>1. Install</h3>
<pre lang="powershell"><code>py -3.11 -m venv .venv
.\.venv\Scripts\python.exe -m pip install torch --index-url https://download.pytorch.org/whl/cpu
.\.venv\Scripts\python.exe -m pip install -e ".[readiness]"</code></pre>
<p>The <code>readiness</code> extra adds eSpeak NG and the aligner. Use the same eSpeak NG version for alignment, preprocessing and inference. If you have CUDA, install the matching PyTorch and train with <code>--device cuda</code>.</p>
<h3>2. Prepare a small dataset</h3>
<pre lang="powershell"><code>python -m scripts.fetch_ljspeech_subset
python -m scripts.align_ljspeech --dataset datasets/ljspeech-50 --output alignments/ljspeech-50
python -m scripts.preprocess --config configs/openspeech_0.1.1_experiment.yaml --dataset datasets/ljspeech-50 --alignments alignments/ljspeech-50 --metadata alignments/ljspeech-50/accepted.csv --output cache/ljspeech-50</code></pre>
<h3>3. Train and evaluate</h3>
<pre lang="powershell"><code>python -m scripts.train_quality --cache cache/ljspeech-50 --clips 16 --steps 1000 --interval 500 --milestones 100 300 --output checkpoints/quality-stage-a
python -m scripts.evaluate_quality --checkpoint checkpoints/quality-stage-a/step-01000.pt --cache cache/ljspeech-50 --output samples/quality-stage-a --modes reference predicted_timing predicted_prosody free text</code></pre>
<p>Continue a run with <code>--resume</code> (same config, cache and clip count). Training saves and pauses itself if system memory runs low, and logs to <code>telemetry.jsonl</code>.</p>
<h3>4. Make it talk</h3>
<p>You need a trained checkpoint and the upstream <a href="https://github.com/jik876/hifi-gan">HiFi-GAN V1</a> 22,050 Hz LJSpeech generator.</p>
<p>Save the generator as <code>checkpoints/hifigan/generator_v1</code> and its config as <code>checkpoints/hifigan/config_v1.json</code>. Then point at the checkpoint you trained:</p>
<pre lang="powershell"><code>python -m scripts.inference --checkpoint checkpoints/quality-stage-a/step-01000.pt --text "Hello, I'm OpenSpeech." --output samples/hello.wav</code></pre>
<p>A model trained on 16 clips knows only the phones in those clips, so some sentences are rejected until you train on more data.</p>
<p>Or use the <a href="playground/README.md">playground</a>, a local web page where you type text, play the result and download the WAV:</p>
<pre lang="powershell"><code>python -m playground.server --checkpoint checkpoints/quality-stage-a/step-01000.pt</code></pre>

<details>
<summary><strong>Train on the full corpus</strong></summary>
<p>Every stage is resumable and logs each rejected clip. The train, dev and test splits are frozen in <code>configs/splits/</code>.</p>
<pre lang="powershell"><code>python -m scripts.prepare_corpus verify
python -m scripts.prepare_corpus align --threads 6
python -m scripts.prepare_corpus features --workers 3
python -m scripts.prepare_corpus manifest</code></pre>
</details>

<details>
<summary><strong>Run the benchmark</strong></summary>
<p>There are 64 standard prompts in <code>configs/eval_prompts.json</code>, including a sealed final set. Synthesis uses text only, and one scorer runs the same pinned recognizers on every system.</p>
<pre lang="powershell"><code>python -m scripts.synthesize_prompts --checkpoint checkpoints/phase-b/step-06000.pt --system openspeech-b6000 --output benchmark
python -m scripts.score_benchmark benchmark
python -m scripts.make_listening_test benchmark --systems openspeech-b6000 piper-ljspeech-medium kokoro-af_heart --output listening-kit</code></pre>
<p>Competitor setup is in <a href="benchmarks/README.md"><code>benchmarks/README.md</code></a>.</p>
</details>

<h2>Specs</h2>
<table>
<tbody>
<tr><td><strong>Parameters</strong></td><td>7.12M acoustic + 13.93M HiFi-GAN V1</td></tr>
<tr><td><strong>Sample rate</strong></td><td>22,050 Hz</td></tr>
<tr><td><strong>Acoustic output</strong></td><td>80-bin log-mel</td></tr>
<tr><td><strong>Vocoder</strong></td><td>HiFi-GAN V1 by default; compatible V2 and V3 for experiments</td></tr>
<tr><td><strong>Tested on</strong></td><td>Ryzen 7 5700G, 16 GB RAM, Windows 11</td></tr>
</tbody>
</table>

<h2>Limitations</h2>
<ul>
<li>One speaker, American English only.</li>
<li>No explicit punctuation modeling, and pauses at punctuation are too short.</li>
<li>Short inputs only. There is no long-text segmentation.</li>
<li>Out-of-vocabulary phones raise an error.</li>
<li>Experimental research code, not production-ready.</li>
</ul>

<h2 id="roadmap">Roadmap</h2>
<ul>
<li>✅ Acoustic model, preprocessing, training and HiFi-GAN integration</li>
<li>✅ Full LJSpeech alignment, features and frozen splits</li>
<li>✅ Text-only benchmark with competitor baselines</li>
<li>⏳ Full-corpus training and quality evaluation</li>
<li>⏳ Human listening evaluation</li>
<li>🔜 Desktop app, website and APIs</li>
</ul>
<p>See the full <a href="ROADMAP.md">roadmap</a>. Plans can change.</p>

<h2>Contributing</h2>
<p>Ideas, bug reports and pull requests are welcome. Start with <a href="CONTRIBUTING.md">CONTRIBUTING.md</a>.</p>

<h2>License</h2>
<p><a href="LICENSE">Apache 2.0</a>. Third-party models, data and dependencies keep their own terms; see the <a href="MODEL_CARD.md">model card</a> and <a href="NOTICE">NOTICE</a>.</p>
