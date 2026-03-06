import numpy as np
from pathlib import Path

val_wave = Path("/mnt/ceph/c-0mv15qgf92vhwl8x/model/huggingface/dataset/echonext-dataset/EchoNext_val_waveforms.npy")
val_tab  = Path("/mnt/ceph/c-0mv15qgf92vhwl8x/model/huggingface/dataset/echonext-dataset/EchoNext_val_tabular_features.npy")
val_y    = Path("/home/zyf/IntroECG/echonext-model/echonext_labels/EchoNext_val_labels.npy")

out = Path("/home/zyf/IntroECG/echonext-model/train_demo_data")
out.mkdir(parents=True, exist_ok=True)

X = np.load(val_wave, mmap_mode="r")
T = np.load(val_tab,  mmap_mode="r")
y = np.load(val_y,    mmap_mode="r")

n = min(1000, len(y))
assert len(X) == len(T) == len(y), (len(X), len(T), len(y))

rng = np.random.default_rng(42)
idx = np.sort(rng.choice(len(y), size=n, replace=False))

np.save(out / "EchoNext_val_waveforms_1k.npy", X[idx])
np.save(out / "EchoNext_val_tabular_features_1k.npy", T[idx])
np.save(out / "EchoNext_val_labels_1k.npy", y[idx])

print("saved:", out)
print("shapes:", X[idx].shape, T[idx].shape, y[idx].shape)