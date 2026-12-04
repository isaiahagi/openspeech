"""Inference-only HiFi-GAN for upstream LJSpeech V1, V2 and V3 generators."""

import json
from pathlib import Path

import torch
from torch import Tensor, nn
from torch.nn import functional as F
from torch.nn.utils import parametrize
from torch.nn.utils.parametrizations import weight_norm

from openspeech.config import AudioConfig

GENERATOR_ARCHITECTURE = {
    "resblock": "1",
    "upsample_rates": [8, 8, 2, 2],
    "upsample_kernel_sizes": [16, 16, 4, 4],
    "resblock_kernel_sizes": [3, 7, 11],
    "resblock_dilation_sizes": [[1, 3, 5], [1, 3, 5], [1, 3, 5]],
}
V3_ARCHITECTURE = {
    "resblock": "2",
    "upsample_rates": [8, 8, 4],
    "upsample_kernel_sizes": [16, 16, 8],
    "resblock_kernel_sizes": [3, 5, 7],
    "resblock_dilation_sizes": [[1, 2], [2, 6], [3, 12]],
}
GENERATOR_VARIANTS = {
    512: ("V1", GENERATOR_ARCHITECTURE),
    128: ("V2", GENERATOR_ARCHITECTURE),
    256: ("V3", V3_ARCHITECTURE),
}
MEL_KEYS = {
    "sample_rate": "sampling_rate", "n_fft": "n_fft", "win_length": "win_size",
    "hop_length": "hop_size", "n_mels": "num_mels", "fmin": "fmin", "fmax": "fmax",
}


class ResidualBranch(nn.Module):
    def __init__(self, channels: int, kernel: int, dilations: list[int]):
        super().__init__()
        radius = kernel // 2
        # Names match the upstream serialized state dictionary.
        self.convs1 = nn.ModuleList(
            weight_norm(nn.Conv1d(channels, channels, kernel, padding=radius * dilation,
                                  dilation=dilation))
            for dilation in dilations
        )
        self.convs2 = nn.ModuleList(
            weight_norm(nn.Conv1d(channels, channels, kernel, padding=radius))
            for _ in dilations
        )

    def forward(self, signal: Tensor) -> Tensor:
        for dilated, local in zip(self.convs1, self.convs2):
            transformed = dilated(F.leaky_relu(signal, negative_slope=0.1))
            signal = signal + local(F.leaky_relu(transformed, negative_slope=0.1))
        return signal


class CompactResidualBranch(nn.Module):
    def __init__(self, channels: int, kernel: int, dilations: list[int]):
        super().__init__()
        self.convs = nn.ModuleList(
            weight_norm(nn.Conv1d(channels, channels, kernel, padding=(kernel // 2) * dilation,
                                   dilation=dilation))
            for dilation in dilations
        )

    def forward(self, signal: Tensor) -> Tensor:
        for conv in self.convs:
            signal = signal + conv(F.leaky_relu(signal, negative_slope=0.1))
        return signal


class HiFiGANGenerator(nn.Module):
    def __init__(self, config: dict):
        super().__init__()
        channels = config["upsample_initial_channel"]
        self.conv_pre = weight_norm(nn.Conv1d(config["num_mels"], channels, 7, padding=3))
        self.ups = nn.ModuleList()
        self.resblocks = nn.ModuleList()
        branch_specs = list(zip(config["resblock_kernel_sizes"], config["resblock_dilation_sizes"]))
        branch = CompactResidualBranch if config["resblock"] == "2" else ResidualBranch
        self.branches_per_stage = len(branch_specs)
        for rate, kernel in zip(config["upsample_rates"], config["upsample_kernel_sizes"]):
            self.ups.append(weight_norm(nn.ConvTranspose1d(
                channels, channels // 2, kernel, stride=rate, padding=(kernel - rate) // 2,
            )))
            channels //= 2
            self.resblocks.extend(branch(channels, size, dilations)
                                  for size, dilations in branch_specs)
        self.conv_post = weight_norm(nn.Conv1d(channels, 1, 7, padding=3))

    def forward(self, mel: Tensor) -> Tensor:
        signal = self.conv_pre(mel)
        for stage, upsample in enumerate(self.ups):
            signal = upsample(F.leaky_relu(signal, negative_slope=0.1))
            start = stage * self.branches_per_stage
            end = start + self.branches_per_stage
            signal = sum(branch(signal) for branch in self.resblocks[start:end]) / self.branches_per_stage
        # The upstream final activation uses PyTorch's default 0.01 slope.
        return self.conv_post(F.leaky_relu(signal, negative_slope=0.01)).tanh()


class HiFiGAN:
    def __init__(self, path: Path, config_path: Path, audio: AudioConfig):
        config = json.loads(config_path.read_text(encoding="utf-8"))
        mismatches = [key for key, value in audio.mel_signature().items()
                      if config.get(MEL_KEYS[key]) != value]
        if mismatches:
            raise ValueError(f"HiFi-GAN mel configuration mismatch: {', '.join(mismatches)}")
        channels = config.get("upsample_initial_channel")
        variant, architecture = GENERATOR_VARIANTS.get(channels, ("", {})) if type(channels) is int else ("", {})
        if not variant or config["num_mels"] != 80 or any(config.get(k) != v for k, v in architecture.items()):
            raise ValueError("Expected an upstream 80-bin HiFi-GAN V1, V2 or V3 architecture")
        self.variant = variant
        if audio.hop_length != 256:
            raise ValueError("HiFi-GAN upsamples by 256 samples per mel frame")

        checkpoint = torch.load(path, map_location="cpu", weights_only=True)
        if not isinstance(checkpoint, dict) or "generator" not in checkpoint:
            raise ValueError("Expected an upstream HiFi-GAN checkpoint with a 'generator' state dict")
        self.generator = HiFiGANGenerator(config)
        # PyTorch's weight-norm parametrization loads legacy weight_g/weight_v keys.
        self.generator.load_state_dict(checkpoint["generator"], strict=True)
        for module in list(self.generator.modules()):
            if parametrize.is_parametrized(module, "weight"):
                parametrize.remove_parametrizations(module, "weight", leave_parametrized=True)
        self.generator.requires_grad_(False).eval()
        self.audio = audio

    @torch.inference_mode()
    def synthesize(self, mel: Tensor) -> Tensor:
        """Accept [T, M] log-mels and return [T * hop_length] mono audio."""
        if (mel.ndim != 2 or mel.size(0) == 0 or mel.size(1) != self.audio.n_mels
                or not torch.isfinite(mel).all()):
            raise ValueError("Expected a nonempty, finite [frames, mel bins] tensor")
        mel_channels_first = mel.to(device="cpu", dtype=torch.float32).T.unsqueeze(0)
        waveform = self.generator(mel_channels_first)[0, 0]
        if waveform.numel() != mel.size(0) * self.audio.hop_length or not torch.isfinite(waveform).all():
            raise ValueError("HiFi-GAN returned invalid audio")
        return waveform
