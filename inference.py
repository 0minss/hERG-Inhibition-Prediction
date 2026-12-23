from __future__ import annotations

import argparse
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from tqdm.auto import tqdm

from src.dataset import load_test_frame, make_submission
from src.gbdt import load_bundle
from src.utils import load_yaml


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run simplified hERG GBDT ensemble inference.")
    parser.add_argument("--config", type=Path, default=Path("config/config.yaml"))
    parser.add_argument("--model", type=Path, default=None)
    parser.add_argument("--data-root", type=Path, default=None)
    parser.add_argument("--output", type=Path, default=Path("submission.csv"))
    parser.add_argument("--smoke", action="store_true")
    return parser.parse_args()


def build_feature_frame(test_df: pd.DataFrame, required_columns: set[str], cfg: dict[str, Any]) -> pd.DataFrame:
    target = cfg["project"]["target"]
    frame = test_df.loc[:, [c for c in test_df.columns if c not in {"id", "smiles", target}]].copy()
    missing = sorted(required_columns.difference(frame.columns))
    if missing:
        raise ValueError(f"Test features are missing {len(missing)} trained columns, first missing: {missing[:10]}")
    return frame


def predict_member(member: dict[str, Any], frame: pd.DataFrame) -> np.ndarray:
    cols = list(member["feature_columns"])
    x = frame.loc[:, cols].to_numpy(dtype=np.float32, copy=False)
    pred = member["model"].predict(x).astype(np.float64).reshape(-1)
    if not np.isfinite(pred).all():
        raise ValueError(f"{member['name']} produced NaN or infinite predictions.")
    return pred


def apply_postprocess(preds: np.ndarray, bundle: dict[str, Any]) -> np.ndarray:
    post = bundle.get("postprocess", {})
    out = preds.astype(float)
    out = out + float(post.get("shift", 0.0))
    if post.get("clipping") not in {None, "none"}:
        clip_min = post.get("clip_min", post.get("min"))
        clip_max = post.get("clip_max", post.get("max"))
        if clip_min is not None and clip_max is not None:
            out = np.clip(out, float(clip_min), float(clip_max))
    return out


def weighted_average_prediction(items: list[tuple[float, np.ndarray]]) -> np.ndarray:
    if not items:
        raise ValueError("No predictions available for stacker feature.")
    weights = np.asarray([max(float(weight), 0.0) for weight, _ in items], dtype=np.float64)
    matrix = np.column_stack([pred for _, pred in items]).astype(np.float64)
    if weights.sum() <= 0:
        weights = np.ones(len(items), dtype=np.float64) / len(items)
    else:
        weights = weights / weights.sum()
    return matrix @ weights


def load_feature_frames_by_mode(
    cfg: dict[str, Any],
    *,
    data_root: Path | None,
    nrows: int | None,
    sample_nrows: int | None,
    modes: set[str],
) -> tuple[dict[str, pd.DataFrame], pd.DataFrame]:
    frames: dict[str, pd.DataFrame] = {}
    sample_out: pd.DataFrame | None = None
    for mode in sorted(modes):
        test_df, sample = load_test_frame(
            cfg,
            cli_data_root=data_root,
            nrows=nrows,
            sample_nrows=sample_nrows,
            feature_mode=mode,
        )
        frames[mode] = test_df
        if sample_out is None:
            sample_out = sample
    if sample_out is None:
        raise ValueError("No feature modes were requested for inference.")
    return frames, sample_out


def main() -> None:
    args = parse_args()
    cfg = load_yaml(args.config)
    model_path = args.model or Path(cfg["paths"].get("model_path", "model/ensemble.joblib"))
    bundle = load_bundle(model_path)
    nrows = int(cfg["data"].get("smoke", {}).get("n_test_rows", 128)) if args.smoke else None

    members = [member for member in list(bundle["members"]) if float(member.get("weight", 0.0)) > 0]
    if not members:
        raise ValueError("All ensemble member weights are zero.")
    modes = {str(member.get("feature_mode", cfg["data"].get("feature_mode", "all_features"))) for member in members}
    test_frames, sample = load_feature_frames_by_mode(
        cfg,
        data_root=args.data_root,
        nrows=nrows,
        sample_nrows=nrows,
        modes=modes,
    )
    feature_frames: dict[str, pd.DataFrame] = {}
    for mode in modes:
        required_columns = {col for member in members if str(member.get("feature_mode", cfg["data"].get("feature_mode", "all_features"))) == mode for col in member["feature_columns"]}
        feature_frames[mode] = build_feature_frame(test_frames[mode], required_columns, cfg)

    weighted = np.zeros(len(sample), dtype=np.float64)
    total_weight = 0.0
    predictions_by_name: dict[str, list[tuple[float, np.ndarray]]] = {}
    for member in tqdm(members, desc="Inference ensemble members", total=len(members), leave=True):
        weight = float(member.get("weight", 0.0))
        mode = str(member.get("feature_mode", cfg["data"].get("feature_mode", "all_features")))
        frame = feature_frames[mode]
        pred = predict_member(member, frame)
        weighted += weight * pred
        total_weight += weight
        predictions_by_name.setdefault(str(member["name"]), []).append((weight, pred))
        print(f"{member['name']} fold={member.get('fold')} weight={weight:.6f}", flush=True)
    weighted_base_preds = (weighted / total_weight).astype(float)
    stacking = bundle.get("stacking", {})
    if stacking.get("enabled") and (stacking.get("models") or stacking.get("model") is not None):
        feature_names = list(stacking.get("feature_names", []))
        missing = [name for name in feature_names if name not in predictions_by_name]
        if missing:
            raise ValueError(f"Stacker is missing base predictions: {missing[:10]}")
        meta_x = np.column_stack(
            [weighted_average_prediction(predictions_by_name[name]) for name in feature_names]
        ).astype(np.float32)
        candidate_predictions: dict[str, np.ndarray] = {}
        if "weighted_base" in stacking.get("blend_weights", {}) or not stacking.get("models"):
            candidate_predictions["weighted_base"] = weighted_base_preds
        for name, model in dict(stacking.get("models", {})).items():
            candidate_predictions[str(name)] = model.predict(meta_x).astype(float)
        if not candidate_predictions and stacking.get("model") is not None:
            candidate_predictions["hist_gbdt"] = stacking["model"].predict(meta_x).astype(float)
        blend_weights = dict(stacking.get("blend_weights", {}))
        if blend_weights:
            missing_candidates = [name for name in blend_weights if name not in candidate_predictions]
            if missing_candidates:
                raise ValueError(f"Stacker blend is missing candidates: {missing_candidates[:10]}")
            raw_preds = sum(float(blend_weights[name]) * candidate_predictions[name] for name in blend_weights)
        else:
            raw_preds = np.mean(np.column_stack(list(candidate_predictions.values())), axis=1)
        print(
            f"[stacking] used {stacking.get('method', 'stacker')} "
            f"with {len(feature_names)} base features and {len(candidate_predictions)} relation models",
            flush=True,
        )
    else:
        raw_preds = weighted_base_preds
    preds = apply_postprocess(raw_preds, bundle)

    # Deliberately no default 0..100 clipping: EDA target has negative values and >100 values.
    out = make_submission(sample[cfg["project"]["id_column"]], preds, bundle["target_column"])
    args.output.parent.mkdir(parents=True, exist_ok=True)
    out.to_csv(args.output, index=False)
    print(f"saved: {args.output} ({len(out)} rows)")
    print(out[bundle["target_column"]].describe(percentiles=[0.01, 0.05, 0.5, 0.95, 0.99]).to_string())


if __name__ == "__main__":
    main()
