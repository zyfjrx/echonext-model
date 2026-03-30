import argparse
from pathlib import Path

import torch

from cradlenet.datasets.numpy import NumpyDataset
from cradlenet.lightning.callbacks.metrics.classification_metrics import ClassificationMetrics
from cradlenet.lightning.callbacks.output_writer import OutputWriter
from cradlenet.lightning.datamodules.base import BaseDataModule
from cradlenet.lightning.modules.ecg_transformer_with_tabular import (
    ECGTransformerWithTabularModule,
)
from cradlenet.scripts.inference.base import inference


def parse_args():
    parser = argparse.ArgumentParser(description="ECG transformer inference script")
    parser.add_argument("--features_path", type=Path, help="path to feature data")
    parser.add_argument("--labels_path", type=Path, help="path to label data")
    parser.add_argument("--tabular_path", type=Path, help="path to tabular data")
    parser.add_argument("--batch_size", default=4, type=int, help="batch size")
    parser.add_argument("--num_workers", default=6, type=int, help="dataloader workers")
    parser.add_argument("--checkpoint", type=Path, help="checkpoint path")
    parser.add_argument("--eval", action="store_true", help="run inference with labels")
    parser.add_argument("--progbar", action="store_true", help="enable progbar")
    parser.add_argument("--write_outputs", action="store_true", help="write model outputs")
    parser.add_argument("--output_dir", default=".", type=Path, help="output directory")
    parser.add_argument("--binary", action="store_true", help="use binary or multilabel metrics")
    parser = ECGTransformerWithTabularModule.add_model_specific_args(parser)
    return parser.parse_args()


if __name__ == "__main__":
    print("cuda is available: ", torch.cuda.is_available())
    args = parse_args()
    print(f"parsed arguments: {args}")

    if args.eval:
        data = NumpyDataset((args.features_path, args.labels_path, args.tabular_path))
        data_module = BaseDataModule(
            val_dataset=data, num_workers=args.num_workers, batch_size=args.batch_size
        )
    else:
        data = NumpyDataset((args.features_path, args.tabular_path))
        data_module = BaseDataModule(pred_dataset=data, num_workers=args.num_workers)
    print(f"created data module: {data_module}")

    module = ECGTransformerWithTabularModule.load_from_checkpoint(
        args.checkpoint,
        map_location=torch.device("cuda") if torch.cuda.is_available() else torch.device("cpu"),
    )
    print(f"created lightning module: {module}")

    if args.eval:
        callbacks = [ClassificationMetrics(binary=args.binary)]
    else:
        callbacks = []

    if args.write_outputs:
        callbacks.append(OutputWriter(output_dir=args.output_dir))
    print(f"created callbacks: {tuple(map(type, callbacks))}")

    inference(args, data_module, module, callbacks, gpu=torch.cuda.is_available())
    print("Finished.")
