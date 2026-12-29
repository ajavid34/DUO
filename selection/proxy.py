import numpy as np
import torch

TRANSFORMS = ["rot90", "rot180", "rot270", "vflip"]
CONTROL = "hflip"


def apply_transform(name, x):
    a = x.numpy() if isinstance(x, torch.Tensor) else x
    if name == "rot90":
        y = np.rot90(a, k=1, axes=(1, 2))
    elif name == "rot180":
        y = np.rot90(a, k=2, axes=(1, 2))
    elif name == "rot270":
        y = np.rot90(a, k=3, axes=(1, 2))
    elif name == "vflip":
        y = a[:, ::-1, :]
    elif name == "hflip":
        y = a[:, :, ::-1]
    elif name == "clean":
        y = a
    else:
        raise ValueError(name)
    return torch.from_numpy(np.ascontiguousarray(y))


def proxy_bank(images, names=None):
    names = names or TRANSFORMS
    return {n: [apply_transform(n, x) for x in images] for n in names}
