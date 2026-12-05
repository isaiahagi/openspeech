"""A non-autoregressive, FastSpeech 2-inspired acoustic model."""

import math

import torch
from torch import Tensor, nn

from openspeech.config import ModelConfig


def padding_mask(lengths: Tensor, width: int) -> Tensor:
    return torch.arange(width, device=lengths.device)[None, :] >= lengths[:, None]


def positions(width: int, hidden: int) -> Tensor:
    steps = torch.arange(width, dtype=torch.float32)[:, None]
    rates = torch.exp(torch.arange(0, hidden, 2) * (-math.log(10000.0) / hidden))
    encoding = torch.empty(width, hidden)
    encoding[:, 0::2] = (steps * rates).sin()
    encoding[:, 1::2] = (steps * rates).cos()
    return encoding


class FFTBlock(nn.Module):
    def __init__(self, cfg: ModelConfig):
        super().__init__()
        self.attention = nn.MultiheadAttention(cfg.hidden, cfg.heads, cfg.dropout, batch_first=True)
        self.attention_norm = nn.LayerNorm(cfg.hidden)
        self.expand = nn.Conv1d(cfg.hidden, cfg.ff_hidden, 3, padding=1)
        self.project = nn.Conv1d(cfg.ff_hidden, cfg.hidden, 1)
        self.output_norm = nn.LayerNorm(cfg.hidden)
        self.dropout = nn.Dropout(cfg.dropout)

    def forward(self, x: Tensor, pad: Tensor) -> Tensor:
        mask = pad.unsqueeze(-1)
        attended, _ = self.attention(x, x, x, key_padding_mask=pad, need_weights=False)
        x = self.attention_norm(x + self.dropout(attended)).masked_fill(mask, 0)
        features = self.dropout(self.expand(x.transpose(1, 2)).relu())
        features = self.project(features).transpose(1, 2)
        return self.output_norm(x + self.dropout(features)).masked_fill(mask, 0)


class VariancePredictor(nn.Module):
    def __init__(self, cfg: ModelConfig, channels: int):
        super().__init__()
        self.convolutions = nn.ModuleList([
            nn.Conv1d(cfg.hidden, cfg.predictor_hidden, 3, padding=1),
            nn.Conv1d(cfg.predictor_hidden, cfg.predictor_hidden, 3, padding=1),
        ])
        self.norms = nn.ModuleList(nn.LayerNorm(cfg.predictor_hidden) for _ in self.convolutions)
        self.dropout = nn.Dropout(cfg.dropout)
        self.output = nn.Linear(cfg.predictor_hidden, channels)

    def forward(self, x: Tensor, pad: Tensor) -> Tensor:
        mask = pad.unsqueeze(-1)
        for conv, norm in zip(self.convolutions, self.norms):
            x = norm(conv(x.transpose(1, 2)).transpose(1, 2).relu())
            x = self.dropout(x).masked_fill(mask, 0)
        return self.output(x).masked_fill(mask, 0)


class LengthRegulator(nn.Module):
    def forward(self, x: Tensor, durations: Tensor, max_frames: int) -> tuple[Tensor, Tensor]:
        boundaries = durations.cumsum(dim=1)
        lengths = boundaries[:, -1].contiguous()
        width = int(lengths.max().item())
        if width > max_frames or (lengths < 1).any():
            raise ValueError("Expanded sequence outside frame limits; shorten input text or check durations")
        frames = torch.arange(width, device=x.device).expand(x.size(0), -1).contiguous()
        phone_index = torch.searchsorted(boundaries, frames, right=True).clamp_max(x.size(1) - 1)
        expanded = x.gather(1, phone_index.unsqueeze(-1).expand(-1, -1, x.size(2)))
        pad = padding_mask(lengths, width)
        return expanded.masked_fill(pad.unsqueeze(-1), 0), pad


class OpenSpeech(nn.Module):
    """Map [B, P] phones to [B, T, M] mels (T is the sum of durations)."""

    def __init__(self, config: ModelConfig, vocab_size: int, n_mels: int):
        super().__init__()
        self.config = config
        self.embedding = nn.Embedding(vocab_size, config.hidden, padding_idx=0)
        self.encoder = nn.ModuleList(FFTBlock(config) for _ in range(config.encoder_layers))
        self.duration = VariancePredictor(config, 1)
        self.pitch = VariancePredictor(config, 2)  # log-F0 and voicing logit
        self.energy = VariancePredictor(config, 1)
        self.regulator = LengthRegulator()
        self.pitch_condition = nn.Linear(2, config.hidden)
        self.energy_condition = nn.Linear(1, config.hidden)
        self.decoder = nn.ModuleList(FFTBlock(config) for _ in range(config.decoder_layers))
        self.mel_projection = nn.Linear(config.hidden, n_mels)
        width = max(config.max_phonemes, config.max_frames)
        self.register_buffer("positional", positions(width, config.hidden), persistent=False)
        self.apply(self._initialize)

    @staticmethod
    def _initialize(module: nn.Module) -> None:
        if isinstance(module, nn.Embedding):
            nn.init.normal_(module.weight, std=0.02)
            with torch.no_grad():
                module.weight[0].zero_()
        elif isinstance(module, (nn.Linear, nn.Conv1d)):
            nn.init.xavier_uniform_(module.weight)
            if module.bias is not None:
                nn.init.zeros_(module.bias)
        elif isinstance(module, nn.MultiheadAttention):
            nn.init.xavier_uniform_(module.in_proj_weight)
            nn.init.zeros_(module.in_proj_bias)

    def forward(self, phones: Tensor, phone_lengths: Tensor, *, durations: Tensor | None = None,
                pitch: Tensor | None = None, voiced: Tensor | None = None,
                energy: Tensor | None = None, detach_conditioning: bool = False,
                speaking_rate: float = 1.0, pause_limit: tuple[int, int] | None = None) -> dict[str, Tensor]:
        if not 0.75 <= speaking_rate <= 1.25:
            raise ValueError("Speaking rate must be between 0.75 and 1.25")
        if durations is not None and speaking_rate != 1.0:
            raise ValueError("Speaking rate requires predicted durations")
        if pause_limit is not None:
            silence_id, cap_frames = pause_limit
            if durations is not None or not 0 < silence_id < self.embedding.num_embeddings or not 1 <= cap_frames <= self.config.max_phone_frames:
                raise ValueError("Pause limits require predicted durations, a silence ID, and a valid frame cap")
        if phones.size(1) > self.config.max_phonemes:
            raise ValueError("Phone sequence too long; shorten input text")
        if (phone_lengths < 1).any() or (phone_lengths > phones.size(1)).any():
            raise ValueError("Phone lengths must be between 1 and the padded sequence width")
        phone_pad = padding_mask(phone_lengths, phones.size(1))
        x = self.embedding(phones) * math.sqrt(self.config.hidden)
        x = (x + self.positional[:x.size(1)]).masked_fill(phone_pad.unsqueeze(-1), 0)
        for block in self.encoder:
            x = block(x, phone_pad)

        log_duration = self.duration(x, phone_pad).squeeze(-1)
        if durations is None:
            upper = math.log1p(self.config.max_phone_frames)
            frames = log_duration.clamp(max=upper).expm1()
            if speaking_rate != 1.0:
                frames = (frames / speaking_rate).clamp(max=self.config.max_phone_frames)
            durations = frames.round().clamp_min(1).long()
            if pause_limit is not None:
                positions_in_text = torch.arange(phones.size(1), device=phones.device)[None, :]
                internal = (positions_in_text > 0) & (positions_in_text < phone_lengths[:, None] - 1)
                durations = torch.where(internal & phones.eq(silence_id), durations.clamp(max=cap_frames), durations)
        durations = durations.masked_fill(phone_pad, 0)
        x, frame_pad = self.regulator(x, durations, self.config.max_frames)
        frame_mask = frame_pad.unsqueeze(-1)
        x = (x + self.positional[:x.size(1)]).masked_fill(frame_mask, 0)
        log_pitch, voiced_logit = self.pitch(x, frame_pad).unbind(dim=-1)
        log_energy = self.energy(x, frame_pad).squeeze(-1)

        conditioning_pitch = log_pitch if pitch is None else pitch
        conditioning_voiced = (voiced_logit >= 0) if voiced is None else voiced
        conditioning_energy = log_energy if energy is None else energy
        if detach_conditioning:
            conditioning_pitch = conditioning_pitch.detach()
            conditioning_energy = conditioning_energy.detach()
        pitch_input = torch.stack((conditioning_pitch.masked_fill(~conditioning_voiced, 0),
                                   conditioning_voiced.to(x.dtype)), dim=-1)
        x = x + self.pitch_condition(pitch_input) + self.energy_condition(conditioning_energy.unsqueeze(-1))
        x = x.masked_fill(frame_mask, 0)
        for block in self.decoder:
            x = block(x, frame_pad)
        mel = self.mel_projection(x).masked_fill(frame_mask, 0)
        return {
            "mel": mel, "log_duration": log_duration, "log_pitch": log_pitch,
            "voiced_logit": voiced_logit, "log_energy": log_energy, "durations": durations,
            "phone_pad": phone_pad, "frame_pad": frame_pad,
        }
