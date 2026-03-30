#! /bin/sh

python "evaluate_physionet_echonext2.py" \
  --metadata_csv /mnt/ceph/c-0mv15qgf92vhwl8x/model/huggingface/dataset/echonext-dataset/echonext_metadata_100k.csv \
  --preds_npy ckpts/0325-transformer8-8-bs2128-lr1e-5/prediction_loop/probs.npy \
  --split test \
  --output_dir ckpts/0325-transformer8-8-bs2128-lr1e-5