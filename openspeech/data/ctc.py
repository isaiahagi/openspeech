"""Phoneme CTC alignment, using the frozen wav2vec2 acoustic emissions."""

import json
from pathlib import Path

import librosa
import numpy as np
import torch
from praatio import textgrid

MODEL_ID = "facebook/wav2vec2-lv-60-espeak-cv-ft"
MODEL_REVISION = "ae45363bf3413b374fecd9dc8bc1df0e24c3b7f4"
SAMPLE_RATE = 16000
STRIDE = 320
RECEPTIVE_FIELD = 400


def forced_path(log_probs: np.ndarray, target: list[int], blank: int) -> np.ndarray:
    """Return the optimal expanded CTC state (blank, phone, blank, ...) per frame."""
    if not target or blank in target or not np.isfinite(log_probs).all():
        raise ValueError("Invalid target or non-finite CTC emissions")
    frames = len(log_probs)
    min_frames = len(target) + sum(a == b for a, b in zip(target, target[1:]))
    if frames < min_frames:
        raise ValueError(f"{frames} CTC frames cannot contain {min_frames} required states")

    states = np.full(2 * len(target) + 1, blank, dtype=np.int64)
    states[1::2] = target
    can_skip = np.zeros(len(states), dtype=bool)
    can_skip[2:] = (states[2:] != blank) & (states[2:] != states[:-2])
    previous = np.full(len(states), -np.inf, dtype=np.float32)
    previous[:2] = log_probs[0, states[:2]]
    back = np.zeros((frames, len(states)), dtype=np.uint8)
    indices = np.arange(len(states))
    for frame in range(1, frames):
        stay = previous
        advance = np.r_[-np.inf, previous[:-1]]
        skip = np.where(can_skip, np.r_[-np.inf, -np.inf, previous[:-2]], -np.inf)
        choices = np.stack((stay, advance, skip))
        jump = choices.argmax(axis=0)
        back[frame] = jump
        previous = choices[jump, indices] + log_probs[frame, states]

    state = len(states) - 2 + int(np.argmax(previous[-2:]))
    if not np.isfinite(previous[state]):
        raise ValueError("No valid CTC path for the expected phone sequence")
    path = np.empty(frames, dtype=np.int64)
    for frame in range(frames - 1, -1, -1):
        path[frame] = state
        state -= int(back[frame, state])
    return path


def phone_error_rate(expected: list[int], observed: list[int]) -> float:
    """Levenshtein distance divided by the reference length (can exceed 1)."""
    if not expected:
        raise ValueError("Error rate needs a nonempty reference sequence")
    distances = list(range(len(observed) + 1))
    for row, expected_id in enumerate(expected, 1):
        new = [row]
        for column, observed_id in enumerate(observed, 1):
            new.append(min(new[-1] + 1, distances[column] + 1,
                           distances[column - 1] + (expected_id != observed_id)))
        distances = new
    return distances[-1] / len(expected)


def phone_intervals(path: np.ndarray, phones: list[str], quiet: np.ndarray,
                    duration: float) -> list[tuple[float, float, str]]:
    """Split inter-phone blanks at their midpoint; mark sustained low-RMS blanks as silence."""
    if len(path) != len(quiet) or path.min() < 0 or path.max() > 2 * len(phones):
        raise ValueError("Invalid CTC frame data")
    boundaries = np.arange(len(path) + 1) * STRIDE + (RECEPTIVE_FIELD - STRIDE) / 2
    boundaries = boundaries / SAMPLE_RATE
    boundaries[0] = 0
    boundaries[-1] = duration
    spans = [(int(indices[0]), int(indices[-1]) + 1)
             for index in range(len(phones))
             if (indices := np.flatnonzero(path == 2 * index + 1)).size]
    if len(spans) != len(phones):
        raise ValueError("CTC path did not visit every phone")
    intervals = []
    left = 0
    for gap_index in range(len(spans) + 1):
        start = spans[gap_index - 1][1] if gap_index else 0
        end = spans[gap_index][0] if gap_index < len(spans) else len(path)
        # The longest contiguous run of quiet blank frames can represent a pause.
        transitions = np.flatnonzero(np.diff(np.r_[False, quiet[start:end], False]))
        runs = list(zip(transitions[::2] + start, transitions[1::2] + start))
        silence_start, silence_end = max(runs, key=lambda pair: pair[1] - pair[0],
                                         default=(start, start))
        if silence_end - silence_start < (4 if 0 < gap_index < len(spans) else 2):
            boundary = (start + end) // 2 if 0 < gap_index < len(spans) else (0 if not gap_index else end)
            silence_start = silence_end = boundary
        elif gap_index == 0:
            silence_start = 0
        elif gap_index == len(spans):
            silence_end = len(path)
        if gap_index:
            intervals.append((float(boundaries[left]), float(boundaries[silence_start]),
                              phones[gap_index - 1]))
        if silence_end > silence_start:
            intervals.append((float(boundaries[silence_start]), float(boundaries[silence_end]), "sil"))
        left = silence_end
    return intervals


class CTCAligner:
    def __init__(self, cache: Path):
        from huggingface_hub import snapshot_download
        from transformers import Wav2Vec2FeatureExtractor, Wav2Vec2ForCTC

        model_dir = cache / MODEL_REVISION
        files = ["config.json", "preprocessor_config.json", "vocab.json", "pytorch_model.bin"]
        if not all((model_dir / name).is_file() for name in files):
            snapshot_download(MODEL_ID, revision=MODEL_REVISION, local_dir=model_dir, allow_patterns=files)
        self.vocabulary = json.loads((model_dir / "vocab.json").read_text(encoding="utf-8"))
        self.extractor = Wav2Vec2FeatureExtractor.from_pretrained(model_dir, local_files_only=True)
        self.model = Wav2Vec2ForCTC.from_pretrained(
            model_dir, local_files_only=True, use_safetensors=False,
        ).requires_grad_(False).eval()
        self.blank = self.model.config.pad_token_id
        if self.blank != self.vocabulary["<pad>"] or self.extractor.sampling_rate != SAMPLE_RATE:
            raise ValueError("Unexpected CTC blank ID or input sampling rate")

    @torch.inference_mode()
    def emissions(self, samples: np.ndarray) -> np.ndarray:
        if len(samples) < RECEPTIVE_FIELD:
            raise ValueError("Recording is too short for wav2vec2")
        inputs = self.extractor(samples, sampling_rate=SAMPLE_RATE, return_tensors="pt")
        return self.model(**inputs).logits[0].log_softmax(-1).numpy()

    def greedy_phones(self, log_probs: np.ndarray) -> list[int]:
        greedy = log_probs.argmax(axis=1)
        collapsed = greedy[np.r_[True, greedy[1:] != greedy[:-1]]]
        return collapsed[collapsed != self.blank].tolist()

    @torch.inference_mode()
    def align(self, wave: np.ndarray, sample_rate: int, phones: list[str],
              max_phone_error: float) -> tuple[list[tuple[float, float, str]], float, float]:
        unknown = sorted(set(phones) - self.vocabulary.keys())
        if unknown:
            raise ValueError(f"Phones outside CTC inventory: {', '.join(unknown)}")
        targets = [self.vocabulary[phone] for phone in phones]
        samples = librosa.resample(wave, orig_sr=sample_rate, target_sr=SAMPLE_RATE)
        log_probs = self.emissions(samples)
        error = phone_error_rate(targets, self.greedy_phones(log_probs))
        if error > max_phone_error:
            raise ValueError(f"Greedy phone error {error:.1%} exceeds {max_phone_error:.1%}")
        path = forced_path(log_probs, targets, self.blank)
        peaks = [log_probs[path == 2 * i + 1, target].max() for i, target in enumerate(targets)]
        confidence = float(np.exp(np.mean(peaks)))
        if confidence < 0.25 or np.min(peaks) < np.log(0.003):
            raise ValueError(f"Weak forced path: mean phone peak {confidence:.3f}, "
                             f"lowest peak {np.exp(np.min(peaks)):.4g} "
                             f"at phone {phones[int(np.argmin(peaks))]!r} (greedy error {error:.1%})")
        windows = np.lib.stride_tricks.sliding_window_view(samples, RECEPTIVE_FIELD)[::STRIDE]
        rms = np.sqrt(np.mean(windows**2, axis=1))
        if rms.shape != path.shape:
            raise ValueError("Unexpected wav2vec2 frame grid")
        quiet = rms < max(0.003, float(np.median(rms)) * 0.12)
        return phone_intervals(path, phones, quiet, len(wave) / sample_rate), error, confidence


def write_textgrid(path: Path, intervals: list[tuple[float, float, str]], duration: float,
                   tier: str) -> None:
    grid = textgrid.Textgrid(minTimestamp=0, maxTimestamp=duration)
    grid.addTier(textgrid.IntervalTier(tier, intervals, minT=0, maxT=duration))
    grid.save(str(path), format="long_textgrid", includeBlankSpaces=True)
