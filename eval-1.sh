#! /bin/sh
SCRIPT_DIR="$(CDPATH= cd -- "$(dirname -- "$0")" && pwd)"
MODEL_DIR=${1:-"$SCRIPT_DIR/ckpts/0325-transformer8-8-bs2128-lr1e-5"}

CHECKPOINT="$MODEL_DIR/best-24-0.8180.ckpt"

PYTHONPATH="$SCRIPT_DIR${PYTHONPATH:+:$PYTHONPATH}" python -m cradlenet.scripts.inference.ecg_transformer_tabular \
  --features_path /mnt/ceph/c-0mv15qgf92vhwl8x/model/huggingface/dataset/echonext-dataset/EchoNext_test_waveforms.npy \
  --tabular_path /mnt/ceph/c-0mv15qgf92vhwl8x/model/huggingface/dataset/echonext-dataset/EchoNext_test_tabular_features.npy \
  --batch_size 8 \
  --num_workers 8 \
  --write_outputs \
  --output_dir  ckpts/0325-transformer8-8-bs2128-lr1e-5 \
  --num_classes 12 \
  --len_tabular_feature_vector 7 \
  --filter_size 128 \
  --binary \
  --checkpoint "$CHECKPOINT"