#! /bin/sh
SCRIPT_DIR="$(CDPATH= cd -- "$(dirname -- "$0")" && pwd)"
MODEL_DIR=${1:-"$SCRIPT_DIR/fusion-ckpts-0334-bs256-fs64-lr1e-4"}

CHECKPOINT="$MODEL_DIR/best-19-0.8547.ckpt"

PYTHONPATH="$SCRIPT_DIR${PYTHONPATH:+:$PYTHONPATH}" python -m cradlenet.scripts.inference.ecg_tabular \
  --features_path /mnt/ceph/c-0mv15qgf92vhwl8x/model/huggingface/dataset/echonext-dataset/EchoNext_test_waveforms.npy \
  --tabular_path /mnt/ceph/c-0mv15qgf92vhwl8x/model/huggingface/dataset/echonext-dataset/EchoNext_test_tabular_features.npy \
  --batch_size 8 \
  --num_workers 8 \
  --write_outputs \
  --output_dir  fusion-ckpts-0334-bs256-fs64-lr1e-4 \
  --num_classes 12 \
  --len_tabular_feature_vector 7 \
  --filter_size 64 \
  --binary \
  --checkpoint "$CHECKPOINT"