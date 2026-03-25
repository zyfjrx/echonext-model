#! /bin/sh

python "evaluate_physionet_echonext2.py" \
  --metadata_csv /mnt/ceph/c-0mv15qgf92vhwl8x/model/huggingface/dataset/echonext-dataset/echonext_metadata_100k.csv \
  --preds_npy fusion-ckpts-0334-bs256-fs64-lr1e-4/prediction_loop/probs.npy \
  --split test \
  --output_dir fusion-ckpts-0334-bs256-fs64-lr1e-4