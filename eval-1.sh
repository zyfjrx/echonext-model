#! /bin/sh
SCRIPT_DIR="$(CDPATH= cd -- "$(dirname -- "$0")" && pwd)"
MODEL_DIR=${1:-"$SCRIPT_DIR/models/echonext_multilabel_minimodel"}

CHECKPOINT="$MODEL_DIR/weights.pt"

PYTHONPATH="$SCRIPT_DIR${PYTHONPATH:+:$PYTHONPATH}" python -m cradlenet.scripts.inference.ecg_tabular \
  --features_path /mnt/ceph/c-0mv15qgf92vhwl8x/model/huggingface/dataset/echonext-dataset/EchoNext_test_waveforms.npy \
  --tabular_path /mnt/ceph/c-0mv15qgf92vhwl8x/model/huggingface/dataset/echonext-dataset/EchoNext_test_tabular_features.npy \
  --legacy echonext \
  --batch_size 8 \
  --num_workers 8 \
  --write_outputs \
  --output_dir results \
  --num_classes 12 \
  --len_tabular_feature_vector 7 \
  --filter_size 16 \
  --binary \
  --checkpoint "$CHECKPOINT"