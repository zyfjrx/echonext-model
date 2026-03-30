#!/usr/bin/env python3
"""Export per-label sample counts and confusion-matrix counts for EchoNext predictions.

This script intentionally writes a separate file from the main evaluation output so
it can be attached to reports without changing existing metrics_*.csv files.
The output is intentionally minimal: only per-label confusion-matrix counts.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Dict, List

import numpy as np
import pandas as pd

from evaluate_physionet_echonext import (
    INFER_LABEL_ORDER,
    load_pred_ids,
    resolve_label_columns,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Export per-label counts and TP/FP/FN/TN for EchoNext predictions."
    )
    parser.add_argument("--metadata_csv", type=Path, required=True, help="EchoNext_metadata_100k.csv")
    parser.add_argument("--preds_npy", type=Path, required=True, help="Prediction probs.npy (N x 12)")
    parser.add_argument(
        "--split",
        type=str,
        default="test",
        help="Split in metadata to evaluate: train|val|test|no_split|all",
    )
    parser.add_argument(
        "--split_col",
        type=str,
        default="split",
        help="Split column name in metadata (default: split)",
    )
    parser.add_argument(
        "--id_col",
        type=str,
        default="ecg_key",
        help="ECG identifier column for optional ID-based alignment",
    )
    parser.add_argument(
        "--pred_ids",
        type=Path,
        default=None,
        help="Optional file containing prediction IDs in order (npy/txt/csv single-column)",
    )
    parser.add_argument("--output_dir", type=Path, required=True, help="Directory to save outputs")
    parser.add_argument(
        "--threshold",
        type=float,
        default=0.5,
        help="Probability threshold for deriving TP/FP/FN/TN",
    )
    return parser.parse_args()


def align_truth_and_preds(args: argparse.Namespace) -> tuple[pd.DataFrame, np.ndarray, Dict[str, str], str]:
    meta = pd.read_csv(args.metadata_csv)
    preds = np.load(args.preds_npy)

    if preds.ndim != 2 or preds.shape[1] != len(INFER_LABEL_ORDER):
        raise ValueError(
            f"Expected preds shape (N, {len(INFER_LABEL_ORDER)}), got {preds.shape}"
        )

    split = args.split.strip().lower()
    if split != "all":
        if args.split_col not in meta.columns:
            raise ValueError(f"Split column '{args.split_col}' not found in metadata")
        meta = meta.loc[meta[args.split_col].astype(str).str.lower() == split].copy()

    label_mapping = resolve_label_columns(meta)
    meta = meta.reset_index(drop=True)

    if args.pred_ids is not None:
        if args.id_col not in meta.columns:
            raise ValueError(f"ID column '{args.id_col}' not found in metadata")
        pred_ids = load_pred_ids(args.pred_ids)
        if len(pred_ids) != preds.shape[0]:
            raise ValueError(
                f"pred_ids length {len(pred_ids)} does not match preds rows {preds.shape[0]}"
            )
        meta[args.id_col] = meta[args.id_col].astype(str)
        if meta[args.id_col].duplicated().any():
            dup = meta.loc[meta[args.id_col].duplicated(), args.id_col].head(5).tolist()
            raise ValueError(f"Duplicate IDs in metadata for alignment, e.g. {dup}")
        meta = meta.set_index(args.id_col).reindex(pred_ids).reset_index()
        if meta[list(label_mapping.values())].isna().any().any():
            missing_ids = meta.loc[
                meta[list(label_mapping.values())].isna().any(axis=1), args.id_col
            ]
            raise ValueError(
                "Some pred_ids not found in metadata after split filter, e.g. "
                f"{missing_ids.head(5).tolist()}"
            )
    else:
        if len(meta) != preds.shape[0]:
            raise ValueError(
                "Row count mismatch without ID alignment: "
                f"metadata rows={len(meta)} vs preds rows={preds.shape[0]}. "
                "Pass --pred_ids to align explicitly."
            )

    return meta, preds, label_mapping, split


def main() -> None:
    args = parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)

    meta, preds, label_mapping, split = align_truth_and_preds(args)

    y_true = np.column_stack(
        [
            pd.to_numeric(meta[label_mapping[label]], errors="coerce").to_numpy()
            for label in INFER_LABEL_ORDER
        ]
    ).astype(np.int32)
    if np.isnan(y_true).any():
        raise ValueError("NaN found in resolved labels after numeric conversion.")

    y_pred = (preds >= args.threshold).astype(np.int32)

    rows: List[Dict[str, object]] = []
    for idx, label in enumerate(INFER_LABEL_ORDER):
        yt = y_true[:, idx]
        yp = y_pred[:, idx]

        tp = int(((yt == 1) & (yp == 1)).sum())
        fp = int(((yt == 0) & (yp == 1)).sum())
        tn = int(((yt == 0) & (yp == 0)).sum())
        fn = int(((yt == 1) & (yp == 0)).sum())

        rows.append(
            {
                "label": label,
                "n_samples": int(len(yt)),
                "true_positive_count": int((yt == 1).sum()),
                "true_negative_count": int((yt == 0).sum()),
                "tp": tp,
                "fp": fp,
                "fn": fn,
                "tn": tn,
                "threshold": float(args.threshold),
                "metadata_label_col": label_mapping[label],
            }
        )

    counts_df = pd.DataFrame(rows)
    counts_path = args.output_dir / f"counts_confusion_{split}.csv"
    summary_path = args.output_dir / f"counts_confusion_summary_{split}.json"
    counts_df.to_csv(counts_path, index=False)

    summary = {
        "split": split,
        "n_samples": int(preds.shape[0]),
        "n_labels": int(preds.shape[1]),
        "threshold": float(args.threshold),
        "output_file": str(counts_path),
    }
    summary_path.write_text(json.dumps(summary, indent=2))

    print(f"Saved counts/confusion table: {counts_path}")
    print(f"Saved summary: {summary_path}")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
