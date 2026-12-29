import os
import pickle
import numpy as np
import torch


def calculate_noise_level(timestep, total_steps=1000):
    if timestep >= total_steps:
        raise ValueError(
            f"Timestep {timestep} is out of range. Must be less than {total_steps}")
    scale = 1000.0 / total_steps
    betas = np.linspace(scale * 0.0001, scale * 0.02, total_steps, dtype=np.float64)
    alphas_cumprod = np.cumprod(1.0 - betas, axis=0)
    return float(np.sqrt(1.0 / alphas_cumprod[timestep] - 1.0))


def load_edm(pkl_path, device, eigenscore_root=None):
    import sys
    if eigenscore_root:
        for p in (eigenscore_root, os.path.join(eigenscore_root, "EDM")):
            if p not in sys.path:
                sys.path.insert(0, p)
    with open(pkl_path, "rb") as f:
        model = pickle.load(f)["ema"].to(device).eval()
    for p in model.parameters():
        p.requires_grad_(False)

    def noiser(x, t):
        sig = torch.as_tensor(calculate_noise_level(t), device=device)
        return x + sig * torch.randn_like(x)

    def time_arg(n, t):
        return torch.as_tensor(calculate_noise_level(t), device=device)

    def denoise(x_t, t):
        sig = torch.as_tensor(calculate_noise_level(t), device=device)
        return model(x_t, sig)

    return model, noiser, time_arg, denoise
