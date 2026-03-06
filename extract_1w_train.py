import numpy as np
from pathlib import Path

train_wave = Path("/mnt/ceph/c-0mv15qgf92vhwl8x/model/huggingface/dataset/echonext-dataset/EchoNext_train_waveforms.npy")
train_tab  = Path("/mnt/ceph/c-0mv15qgf92vhwl8x/model/huggingface/dataset/echonext-dataset/EchoNext_train_tabular_features.npy")
train_y    = Path("/home/zyf/IntroECG/echonext-model/echonext_labels/EchoNext_train_labels.npy")

out = Path("/home/zyf/IntroECG/echonext-model/train_demo_data")
out.mkdir(parents=True, exist_ok=True)

X = np.load(train_wave, mmap_mode="r")
T = np.load(train_tab,  mmap_mode="r")
y = np.load(train_y,    mmap_mode="r")

n = min(10000, len(y))
assert len(X) == len(T) == len(y), (len(X), len(T), len(y))

rng = np.random.default_rng(42)
idx = np.sort(rng.choice(len(y), size=n, replace=False))

np.save(out / "train_idx_10k.npy", idx)
np.save(out / "EchoNext_train_waveforms_10k.npy", X[idx])
np.save(out / "EchoNext_train_tabular_features_10k.npy", T[idx])
np.save(out / "EchoNext_train_labels_10k.npy", y[idx])

print("saved:", out)
print("shapes:", X[idx].shape, T[idx].shape, y[idx].shape)

