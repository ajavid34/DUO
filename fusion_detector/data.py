import glob
import os
import numpy as np
import torch
from PIL import Image, ImageFile
ImageFile.LOAD_TRUNCATED_IMAGES = True


def load_folder(folder, indices=None, size=32):
    fs = sorted(f for f in glob.glob(os.path.join(folder, "*"))
                if f.lower().endswith((".png", ".jpg", ".jpeg")))
    if indices is not None:
        fs = [fs[i] for i in indices]

    def to(f):
        im = np.array(Image.open(f).convert("RGB").resize((size, size)))
        return torch.from_numpy(im).permute(2, 0, 1).float() / 127.5 - 1.0
    return [to(f) for f in fs]


def split_indices(n=1000, frac_cal=0.5, seed=42):
    from sklearn.model_selection import train_test_split
    cal, test = train_test_split(np.arange(n), test_size=1 - frac_cal, random_state=seed)
    return cal, test
