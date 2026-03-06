import numpy as np
import pandas as pd

meta_path = "/mnt/ceph/c-0mv15qgf92vhwl8x/model/huggingface/dataset/echonext-dataset/echonext_metadata_100k.csv"
data_dir = "echonext_labels"

label_cols = [
    "lvef_lte_45_flag",
    "lvwt_gte_13_flag",
    "aortic_stenosis_moderate_or_greater_flag",
    "aortic_regurgitation_moderate_or_greater_flag",
    "mitral_regurgitation_moderate_or_greater_flag",
    "tricuspid_regurgitation_moderate_or_greater_flag",
    "pulmonary_regurgitation_moderate_or_greater_flag",
    "rv_systolic_dysfunction_moderate_or_greater_flag",
    "pericardial_effusion_moderate_large_flag",
    "pasp_gte_45_flag",
    "tr_max_gte_32_flag",
    "shd_moderate_or_greater_flag",
]

df = pd.read_csv(meta_path)

for split in ["train", "val", "test", "no_split"]:
    sub = df[df["split"] == split].copy()
    y = sub[label_cols].astype("float32").to_numpy()
    np.save(f"{data_dir}/EchoNext_{split}_labels.npy", y)
    print(split, y.shape)
