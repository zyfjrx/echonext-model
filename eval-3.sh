#! /bin/sh

python "evaluate_physionet_echonext3.py" \
  --metadata_csv /mnt/ceph/c-0mv15qgf92vhwl8x/model/huggingface/dataset/echonext-dataset/echonext_metadata_100k.csv \
  --preds_npy ckpts/ckpts-0318-bs16-fs16-lr5e-5/prediction_loop/probs.npy \
  --split test \
  --threshold 0.5 \
  --output_dir ckpts/ckpts-0318-bs16-fs16-lr5e-5
