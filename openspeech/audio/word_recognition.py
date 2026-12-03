"""Optional, pinned English ASR for the local evaluation pipeline."""

from pathlib import Path

import numpy as np
import torch

from openspeech.data.ctc import phone_error_rate

MODEL = "openai/whisper-tiny.en"
REVISION = "87c7102498dcde7456f24cfd30239ca606ed9063"
BENCHMARK_MODEL = "openai/whisper-base.en"
BENCHMARK_REVISION = "911407f4214e0e1d82085af863093ec0b66f9cd6"


class WordRecognizer:
    def __init__(self, cache: Path, model: str = MODEL, revision: str = REVISION):
        from huggingface_hub import snapshot_download
        from transformers import WhisperForConditionalGeneration, WhisperProcessor

        directory = cache / revision
        files = ("config.json", "generation_config.json", "preprocessor_config.json",
                 "tokenizer.json", "tokenizer_config.json", "normalizer.json", "model.safetensors")
        if not all((directory / name).is_file() for name in files):
            snapshot_download(model, revision=revision, local_dir=directory,
                              allow_patterns=["*.json", "merges.txt", "model.safetensors"])
        self.processor = WhisperProcessor.from_pretrained(directory, local_files_only=True)
        self.model = WhisperForConditionalGeneration.from_pretrained(
            directory, local_files_only=True, use_safetensors=True,
        ).eval()

    @torch.inference_mode()
    def score(self, wave: np.ndarray, transcript: str) -> tuple[str, float, int]:
        inputs = self.processor(wave, sampling_rate=16000, return_tensors="pt",
                                return_attention_mask=True)
        decoded = self.model.generate(**inputs, max_new_tokens=96, do_sample=False)
        hypothesis = self.processor.batch_decode(decoded, skip_special_tokens=True)[0]
        normalize = self.processor.tokenizer.normalize
        reference_words = normalize(transcript).split()
        if not reference_words:
            raise ValueError("Transcript has no words after ASR normalization")
        observed_words = normalize(hypothesis).split()
        ids = {word: i for i, word in enumerate(dict.fromkeys(reference_words + observed_words))}
        rate = phone_error_rate([ids[word] for word in reference_words],
                                [ids[word] for word in observed_words])
        return hypothesis, rate, len(reference_words)

    def normalize(self, text: str) -> str:
        return " ".join(self.processor.tokenizer.normalize(text).split())
