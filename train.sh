#! /bin/sh
SCRIPT_DIR="$(CDPATH= cd -- "$(dirname -- "$0")" && pwd)"

train_labels="$SCRIPT_DIR/echonext_labels/EchoNext_train_labels.npy"
val_labels="$SCRIPT_DIR/echonext_labels/EchoNext_val_labels.npy"

PYTHONPATH="$SCRIPT_DIR${PYTHONPATH:+:$PYTHONPATH}" python -m cradlenet.scripts.train.ecg_tabular \
  --train_features_path /mnt/ceph/c-0mv15qgf92vhwl8x/model/huggingface/dataset/echonext-dataset/EchoNext_train_waveforms.npy \
  --train_labels_path "$train_labels" \
  --train_tabular_path /mnt/ceph/c-0mv15qgf92vhwl8x/model/huggingface/dataset/echonext-dataset/EchoNext_train_tabular_features.npy \
  --val_features_path /mnt/ceph/c-0mv15qgf92vhwl8x/model/huggingface/dataset/echonext-dataset/EchoNext_val_waveforms.npy \
  --val_labels_path "$val_labels" \
  --val_tabular_path /mnt/ceph/c-0mv15qgf92vhwl8x/model/huggingface/dataset/echonext-dataset/EchoNext_val_tabular_features.npy \
  --binary \
  --num_classes 12 \
  --len_tabular_feature_vector 7 \
  --filter_size 128 \
  --batch_size 256 \
  --lr 1e-4 \
  --max_epochs 100 \
  --ckpt_dir /home/zyf/IntroECG/echonext-model/fusion-ckpts-0334-bs256-fs128-lr1e-4 \
  --progba \
  --pos_weight