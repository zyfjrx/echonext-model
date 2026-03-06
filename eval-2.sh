#! /bin/sh

python "evaluate_physionet_echonext.py" \
  --metadata_csv /mnt/ceph/c-0mv15qgf92vhwl8x/model/huggingface/dataset/echonext-dataset/echonext_metadata_100k.csv \
  --preds_npy results/prediction_loop/probs.npy \
  --split test \
  --output_dir results