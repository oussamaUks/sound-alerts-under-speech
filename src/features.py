"""Log-mel features (Step 6).

5 s at 16 kHz (80,000 samples) -> (1, 64, 251): 64 mel bands, 251 frames, hop 20 ms.

The STFT is causal: instead of centring each window (which would look 32 ms into the
future), the signal is padded with n_fft zeros on the left only, so frame t covers
samples [t*hop - n_fft, t*hop) - strictly the past. That keeps the whole system able
to run live, matching the causal CNN.
"""
import json
from pathlib import Path

import torch
import torchaudio

from .config import Config

N_FFT, WIN, HOP, N_MELS, F_MIN, F_MAX = 1024, 640, 320, 64, 50.0, 8000.0
EPS = 1e-6


class LogMel(torch.nn.Module):
    def __init__(self, sr=Config.SR, mean=None, std=None):
        super().__init__()
        self.mel = torchaudio.transforms.MelSpectrogram(
            sample_rate=sr, n_fft=N_FFT, win_length=WIN, hop_length=HOP,
            f_min=F_MIN, f_max=F_MAX, n_mels=N_MELS, power=2.0, center=False)
        self.register_buffer("mean", torch.zeros(N_MELS) if mean is None else torch.as_tensor(mean, dtype=torch.float32))
        self.register_buffer("std", torch.ones(N_MELS) if std is None else torch.as_tensor(std, dtype=torch.float32))

    def raw(self, wav):
        """wav (B, T) or (T,) -> unnormalised log-mel (B, 1, 64, frames)."""
        if wav.dim() == 1:
            wav = wav.unsqueeze(0)
        wav = torch.nn.functional.pad(wav, (N_FFT, 0))          # left only -> causal
        return torch.log(self.mel(wav) + EPS).unsqueeze(1)

    def forward(self, wav):
        x = self.raw(wav)
        return (x - self.mean[None, None, :, None]) / self.std[None, None, :, None]


def save_norm(mean, std, path: Path, info: dict):
    path.parent.mkdir(parents=True, exist_ok=True)
    json.dump({"mean": [float(v) for v in mean], "std": [float(v) for v in std], **info},
              open(path, "w"), indent=1)


def load_logmel(path: Path = None, device="cpu"):
    path = path or Config.STATS / "feature_norm.json"
    d = json.load(open(path))
    return LogMel(mean=d["mean"], std=d["std"]).to(device)
