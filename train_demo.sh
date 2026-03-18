#! /bin/sh
SCRIPT_DIR="$(CDPATH= cd -- "$(dirname -- "$0")" && pwd)"

train_labels="$SCRIPT_DIR/train_demo_data/EchoNext_train_labels_10k.npy"
val_labels="$SCRIPT_DIR/train_demo_data/EchoNext_val_labels_1k.npy"

PYTHONPATH="$SCRIPT_DIR${PYTHONPATH:+:$PYTHONPATH}" python -m cradlenet.scripts.train.ecg_tabular \
  --train_features_path /home/zyf/IntroECG/echonext-model/train_demo_data/EchoNext_train_waveforms_10k.npy \
  --train_labels_path "$train_labels" \
  --train_tabular_path /home/zyf/IntroECG/echonext-model/train_demo_data/EchoNext_train_tabular_features_10k.npy \
  --val_features_path /home/zyf/IntroECG/echonext-model/train_demo_data/EchoNext_val_waveforms_1k.npy \
  --val_labels_path "$val_labels" \
  --val_tabular_path /home/zyf/IntroECG/echonext-model/train_demo_data/EchoNext_val_tabular_features_1k.npy \
  --binary \
  --num_classes 12 \
  --len_tabular_feature_vector 7 \
  --filter_size 16 \
  --batch_size 16 \
  --lr 5e-5 \
  --max_epochs 30 \
  --ckpt_dir /home/zyf/IntroECG/echonext-model/ckpts \
  --progba \
  --pos_weight