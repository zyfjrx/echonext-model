#!/usr/bin/env python3
"""Evaluate EchoNext predictions against PhysioNet metadata labels.

Example:
  python evaluate_physionet_echonext.py \
    --metadata_csv /data/EchoNext_metadata_100k.csv \
    --preds_npy /results/prediction_loop/probs.npy \
    --split test \
    --output_dir /results
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Dict, List, Sequence

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, f1_score, roc_auc_score


INFER_LABEL_ORDER: List[str] = [
    "lvef_lte_45",
    "lvwt_gte_13",
    "aortic_stenosis_moderate_severe",
    "aortic_regurgitation_moderate_severe",
    "mitral_regurgitation_moderate_severe",
    "tricuspid_regurgitation_moderate_severe",
    "pulmonary_regurgitation_moderate_severe",
    "rv_systolic_dysfunction_moderate_severe",
    "pericardial_effusion_moderate_large",
    "pasp_gte_45",
    "tr_max_gte_32",
    "shd",
]

LABEL_COLUMN_CANDIDATES: Dict[str, Sequence[str]] = {
    "lvef_lte_45": ("lvef_lte_45", "lvef_lte_45_flag"),
    "lvwt_gte_13": ("lvwt_gte_13", "lvwt_gte_13_flag"),
    "aortic_stenosis_moderate_severe": (
        "aortic_stenosis_moderate_severe",
        "aortic_stenosis_moderate_or_greater_flag",
    ),
    "aortic_regurgitation_moderate_severe": (
        "aortic_regurgitation_moderate_severe",
        "aortic_regurgitation_moderate_or_greater_flag",
    ),
    "mitral_regurgitation_moderate_severe": (
        "mitral_regurgitation_moderate_severe",
        "mitral_regurgitation_moderate_or_greater_flag",
    ),
    "tricuspid_regurgitation_moderate_severe": (
        "tricuspid_regurgitation_moderate_severe",
        "tricuspid_regurgitation_moderate_or_greater_flag",
    ),
    "pulmonary_regurgitation_moderate_severe": (
        "pulmonary_regurgitation_moderate_severe",
        "pulmonary_regurgitation_moderate_or_greater_flag",
    ),
    "rv_systolic_dysfunction_moderate_severe": (
        "rv_systolic_dysfunction_moderate_severe",
        "rv_systolic_dysfunction_moderate_or_greater_flag",
    ),
    "pericardial_effusion_moderate_large": (
        "pericardial_effusion_moderate_large",
        "pericardial_effusion_moderate_large_flag",
    ),
    "pasp_gte_45": ("pasp_gte_45", "pasp_gte_45_flag"),
    "tr_max_gte_32": ("tr_max_gte_32", "tr_max_gte_32_flag"),
    "shd": ("shd", "shd_moderate_or_greater_flag"),
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Evaluate EchoNext N x 12 predictions using PhysioNet metadata labels."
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
        help="Probability threshold for F1 calculation",
    )
    parser.add_argument(
        "--write_aligned_csv",
        action="store_true",
        help="Write aligned y_true/y_pred table for debugging",
    )
    return parser.parse_args()


def load_pred_ids(path: Path) -> np.ndarray:
    suffix = path.suffix.lower()
    if suffix == ".npy":
        arr = np.load(path, allow_pickle=True)
        return arr.astype(str)
    if suffix in {".txt", ".tsv", ".csv"}:
        df = pd.read_csv(path, header=None)
        if df.shape[1] == 1:
            return df.iloc[:, 0].astype(str).to_numpy()
        # Fallback for CSV with header: first column is treated as ID.
        return pd.read_csv(path).iloc[:, 0].astype(str).to_numpy()
    raise ValueError(f"Unsupported pred_ids format: {path}")


def resolve_label_columns(df: pd.DataFrame) -> Dict[str, str]:
    mapping: Dict[str, str] = {}
    missing: List[str] = []
    for canonical in INFER_LABEL_ORDER:
        candidates = LABEL_COLUMN_CANDIDATES[canonical]
        chosen = next((c for c in candidates if c in df.columns), None)
        if chosen is None:
            missing.append(f"{canonical} -> {list(candidates)}")
        else:
            mapping[canonical] = chosen
    if missing:
        msg = "\n".join(missing)
        raise ValueError(f"Could not resolve metadata label columns:\n{msg}")
    return mapping


def safe_auroc(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    if np.unique(y_true).size < 2:
        return float("nan")
    return float(roc_auc_score(y_true, y_pred))


def safe_auprc(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    if np.unique(y_true).size < 2:
        return float("nan")
    return float(average_precision_score(y_true, y_pred))


def diagnostic_odds_ratio_at_threshold(
    y_true: np.ndarray, y_prob: np.ndarray, threshold: float
) -> float:
    """Compute diagnostic odds ratio (DOR) at a fixed probability threshold.

    DOR = (TP / FN) / (FP / TN) = (TP * TN) / (FP * FN)
    """
    y_true_i = y_true.astype(np.int32)
    y_pred_i = (y_prob >= threshold).astype(np.int32)

    tp = int(((y_true_i == 1) & (y_pred_i == 1)).sum())
    fp = int(((y_true_i == 0) & (y_pred_i == 1)).sum())
    tn = int(((y_true_i == 0) & (y_pred_i == 0)).sum())
    fn = int(((y_true_i == 1) & (y_pred_i == 0)).sum())

    denom = fp * fn
    numer = tp * tn
    if denom == 0:
        # If denominator is 0 and numerator > 0, DOR tends to +inf.
        # If both are 0, return NaN.
        return float("inf") if numer > 0 else float("nan")
    return float(numer / denom)


def main() -> None:
    args = parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)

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
            missing_ids = meta.loc[meta[list(label_mapping.values())].isna().any(axis=1), args.id_col]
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

    y_true = np.column_stack(
        [
            pd.to_numeric(meta[label_mapping[label]], errors="coerce").to_numpy()
            for label in INFER_LABEL_ORDER
        ]
    ).astype(np.float32)
    if np.isnan(y_true).any():
        raise ValueError("NaN found in resolved labels after numeric conversion.")

    rows = []
    for idx, label in enumerate(INFER_LABEL_ORDER):
        yt = y_true[:, idx]
        yp = preds[:, idx].astype(np.float32)
        row = {
            "label": label,
            "n_samples": int(len(yt)),
            "n_positive": int(yt.sum()),
            "prevalence": float(yt.mean()),
            "auroc": safe_auroc(yt, yp),
            "auprc": safe_auprc(yt, yp),
            "f1_at_threshold": float(f1_score(yt, (yp >= args.threshold).astype(np.int32))),
            "or_at_threshold": diagnostic_odds_ratio_at_threshold(yt, yp, args.threshold),
            "threshold": float(args.threshold),
            "metadata_label_col": label_mapping[label],
        }
        rows.append(row)

    metrics_df = pd.DataFrame(rows)
    valid_auroc = metrics_df["auroc"].dropna()
    valid_auprc = metrics_df["auprc"].dropna()
    summary = {
        "split": split,
        "n_samples": int(preds.shape[0]),
        "n_labels": int(preds.shape[1]),
        "macro_auroc": float(valid_auroc.mean()) if len(valid_auroc) else float("nan"),
        "macro_auprc": float(valid_auprc.mean()) if len(valid_auprc) else float("nan"),
        "mean_f1_at_threshold": float(metrics_df["f1_at_threshold"].mean()),
        "mean_or_at_threshold": float(
            metrics_df["or_at_threshold"].replace([np.inf, -np.inf], np.nan).mean()
        ),
        "threshold": float(args.threshold),
    }

    metrics_path = args.output_dir / f"metrics_{split}.csv"
    summary_path = args.output_dir / f"summary_{split}.json"
    metrics_df.to_csv(metrics_path, index=False)
    summary_path.write_text(json.dumps(summary, indent=2))

    if args.write_aligned_csv:
        out = pd.DataFrame()
        if args.id_col in meta.columns:
            out[args.id_col] = meta[args.id_col].astype(str)
        for i, label in enumerate(INFER_LABEL_ORDER):
            out[f"{label}_y"] = y_true[:, i].astype(np.int32)
            out[f"{label}_yh"] = preds[:, i]
        out.to_csv(args.output_dir / f"aligned_{split}.csv", index=False)

    print(f"Saved metrics: {metrics_path}")
    print(f"Saved summary: {summary_path}")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
