from __future__ import annotations

import argparse
from collections import defaultdict
from pathlib import Path
from typing import Any

import numpy as np
from tqdm.auto import tqdm

from src.dataset import clean_feature_columns, dataframe_to_xy, feature_columns, load_train_frame
from src.gbdt import optimize_weights, save_bundle, train_full_gbdt_members, train_gbdt_members
from src.utils import load_yaml, mae_np, seed_everything, save_json
from src.validation import make_folds, random_folds, rdkit_available, stratified_folds, target_bin_metrics


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train EDA-driven hERG 8-member scaffold-aware GBDT ensemble.")
    parser.add_argument("--config", type=Path, default=Path("config/config.yaml"))
    parser.add_argument("--data-root", type=Path, default=None)
    parser.add_argument("--output", type=Path, default=None)
    parser.add_argument("--metrics-out", type=Path, default=Path("outputs/train_metrics.json"))
    parser.add_argument("--smoke", action="store_true", help="Fast CPU check using a small sample and 2 folds.")
    parser.add_argument("--nrows", type=int, default=None, help="Limit training rows without switching to smoke dummy models.")
    parser.add_argument("--fold-limit", type=int, default=None, help="Train only the first N folds for local structure checks.")
    return parser.parse_args()


def smoke_nrows(cfg: dict[str, Any], smoke: bool) -> int | None:
    if not smoke:
        return None
    return int(cfg.get("data", {}).get("smoke", {}).get("n_train_rows", 512))


def feature_variants(cfg: dict[str, Any], smoke: bool) -> list[str]:
    if smoke:
        return list(cfg.get("data", {}).get("smoke", {}).get("feature_variants", ["all_features"]))
    return list(cfg.get("data", {}).get("feature_variants", [cfg.get("data", {}).get("feature_mode", "all_features")]))


def cfg_for_feature_mode(cfg: dict[str, Any], feature_mode: str) -> dict[str, Any]:
    updated = dict(cfg)
    updated["data"] = {**cfg.get("data", {}), "feature_mode": feature_mode}
    return updated


def merge_dicts(base: dict[str, Any], override: dict[str, Any]) -> dict[str, Any]:
    out = dict(base)
    for key, value in override.items():
        if isinstance(value, dict) and isinstance(out.get(key), dict):
            out[key] = merge_dicts(out[key], value)
        else:
            out[key] = value
    return out


def cfg_for_training_mode(cfg: dict[str, Any], feature_mode: str) -> dict[str, Any]:
    updated = cfg_for_feature_mode(cfg, feature_mode)
    overrides = cfg.get("gbdt_feature_overrides", {}).get(feature_mode, {})
    if overrides:
        updated["gbdt"] = merge_dicts(cfg.get("gbdt", {}), overrides)
    return updated


def get_folds(df, y: np.ndarray, cfg: dict[str, Any], smoke: bool) -> tuple[str, list[tuple[np.ndarray, np.ndarray]]]:
    seed = int(cfg["project"].get("seed", 2026))
    if smoke:
        n_splits = int(cfg.get("data", {}).get("smoke", {}).get("n_splits", 2))
        return "target_stratified_smoke", stratified_folds(y, n_splits=n_splits, seed=seed)

    validation_cfg = cfg.get("data", {}).get("validation", {})
    n_splits = int(validation_cfg.get("n_splits", 5))
    strategy = str(validation_cfg.get("strategy", "scaffold_stratified"))
    normalized = strategy.strip().lower().replace("-", "_")
    if normalized == "random":
        return "random", random_folds(len(y), n_splits=n_splits, seed=seed)
    if normalized in {"target", "target_stratified", "stratified"}:
        return "target_stratified", stratified_folds(y, n_splits=n_splits, seed=seed)
    if normalized in {"scaffold", "scaffold_stratified", "murcko"}:
        if not rdkit_available():
            raise RuntimeError(
                "RDKit is required for full Murcko scaffold validation. "
                "Install env/requirements.txt, or temporarily set validation.strategy=target_stratified."
            )
        return (
            "murcko_scaffold_stratified",
            make_folds(
                "scaffold_stratified",
                y=y,
                smiles=df[cfg["project"]["smiles_column"]].astype(str).tolist(),
                n_splits=n_splits,
                seed=seed,
            ),
        )
    raise ValueError(f"Unknown validation.strategy: {strategy}")


def median_mean_zero_baselines(y: np.ndarray) -> dict[str, float]:
    return {
        "median_mae": mae_np(y, np.full(len(y), float(np.median(y)), dtype=np.float32)),
        "mean_mae": mae_np(y, np.full(len(y), float(np.mean(y)), dtype=np.float32)),
        "zero_mae": mae_np(y, np.zeros(len(y), dtype=np.float32)),
        "target_mean": float(np.mean(y)),
        "target_median": float(np.median(y)),
        "target_min": float(np.min(y)),
        "target_max": float(np.max(y)),
        "negative_ratio": float(np.mean(y < 0)),
        "outside_0_100_ratio": float(np.mean((y < 0) | (y > 100))),
    }


def fold_baseline_report(df, y: np.ndarray, cfg: dict[str, Any], smoke: bool) -> dict[str, Any]:
    seed = int(cfg["project"].get("seed", 2026))
    n_splits = int(cfg.get("data", {}).get("smoke", {}).get("n_splits", 2) if smoke else cfg["data"]["validation"].get("n_splits", 5))
    strategies: dict[str, Any] = {
        "random": random_folds(len(y), n_splits=n_splits, seed=seed),
        "target_stratified": stratified_folds(y, n_splits=n_splits, seed=seed),
    }
    if rdkit_available() and not smoke:
        strategies["murcko_scaffold_stratified"] = make_folds(
            "scaffold_stratified",
            y=y,
            smiles=df[cfg["project"]["smiles_column"]].astype(str).tolist(),
            n_splits=n_splits,
            seed=seed,
        )
    report: dict[str, Any] = {}
    for name, folds in strategies.items():
        oof = np.full(len(y), np.nan, dtype=np.float32)
        fold_rows = []
        for fold_idx, (train_idx, valid_idx) in enumerate(folds):
            center = float(np.median(y[train_idx]))
            oof[valid_idx] = center
            fold_rows.append({"fold": fold_idx, "median": center, "mae": mae_np(y[valid_idx], oof[valid_idx])})
        mask = np.isfinite(oof)
        report[name] = {"median_oof_metrics": target_bin_metrics(y[mask], oof[mask]), "folds": fold_rows}
    return report


def load_matrix(
    cfg: dict[str, Any],
    *,
    data_root: Path | None,
    nrows: int | None,
    feature_mode: str,
    smoke: bool,
) -> tuple[Any, np.ndarray, np.ndarray, list[str]]:
    mode_cfg = cfg_for_feature_mode(cfg, feature_mode)
    df = load_train_frame(cfg, cli_data_root=data_root, nrows=nrows, feature_mode=feature_mode)
    mode_min_counts = cfg.get("data", {}).get("min_morgan_count_by_feature_mode", {})
    min_morgan_count = int(cfg.get("data", {}).get("min_morgan_count", 0))
    if isinstance(mode_min_counts, dict):
        min_morgan_count = int(mode_min_counts.get(feature_mode, min_morgan_count))
    cols = clean_feature_columns(
        df,
        feature_columns(df, mode_cfg),
        drop_constant=bool(cfg.get("data", {}).get("drop_constant_features", True)),
        min_morgan_count=min_morgan_count,
    )
    if smoke and nrows is not None:
        max_features = int(cfg.get("data", {}).get("smoke", {}).get("max_features", 512))
        cols = cols[:max_features]
    x, y = dataframe_to_xy(df, cols, cfg["project"]["target"])
    if x.shape[1] == 0:
        raise ValueError(f"No usable feature columns after cleaning for {feature_mode}.")
    return df, x, y, cols


def finite_oof_mask(oof_by_key: dict[str, np.ndarray]) -> np.ndarray:
    if not oof_by_key:
        return np.array([], dtype=bool)
    mask = np.zeros(len(next(iter(oof_by_key.values()))), dtype=bool)
    for pred in oof_by_key.values():
        mask |= np.isfinite(pred)
    return mask


def best_iteration(model: Any, fallback: int | None = None) -> int | None:
    for attr in ("best_iteration_", "best_iteration"):
        value = getattr(model, attr, None)
        if value is None:
            continue
        try:
            value = value() if callable(value) else value
            value_int = int(value)
        except Exception:
            continue
        if value_int > 0:
            return value_int
    return fallback if fallback is not None and fallback > 0 else None


def average_best_iterations_by_key(members: list[dict[str, Any]]) -> dict[str, int]:
    values: dict[str, list[int]] = defaultdict(list)
    for member in members:
        params = member.get("params", {})
        fallback = params.get("n_estimators") if isinstance(params, dict) else None
        try:
            fallback_int = int(fallback) if fallback is not None else None
        except Exception:
            fallback_int = None
        iteration = best_iteration(member.get("model"), fallback=fallback_int)
        if iteration is not None:
            values[str(member["name"])].append(iteration)
    return {key: int(round(float(np.mean(items)))) for key, items in values.items() if items}


def full_train_settings(cfg: dict[str, Any], smoke: bool) -> tuple[bool, float, int]:
    full_cfg = cfg.get("ensemble", {}).get("full_train", {})
    enabled = bool(full_cfg.get("enabled", False)) and not smoke
    fraction = min(max(float(full_cfg.get("weight_fraction", 0.25)), 0.0), 0.90)
    extra_iterations = int(full_cfg.get("extra_iterations", 200))
    return enabled and fraction > 0, fraction, extra_iterations


def fit_oof_stacker(
    y_true: np.ndarray,
    oof_by_key: dict[str, np.ndarray],
    cfg: dict[str, Any],
    *,
    smoke: bool,
    base_oof: np.ndarray | None = None,
) -> dict[str, Any]:
    stack_cfg = cfg.get("ensemble", {}).get("stacking", {})
    enabled = bool(stack_cfg.get("enabled", False)) and not smoke and len(oof_by_key) >= 2
    feature_names = list(oof_by_key)
    if not enabled:
        return {
            "enabled": False,
            "feature_names": feature_names,
            "model": None,
            "models": {},
            "blend_weights": {},
            "candidate_predictions": {},
            "oof_pred": None,
            "mae": None,
        }

    x_meta = np.column_stack([oof_by_key[name] for name in feature_names]).astype(np.float32)
    candidate_predictions: dict[str, np.ndarray] = {}
    models: dict[str, Any] = {}

    if bool(stack_cfg.get("include_weighted_base", True)):
        if base_oof is None:
            base_weights = optimize_weights(y_true, oof_by_key, cfg=cfg)
            base_oof = sum(base_weights[key] * oof_by_key[key] for key in base_weights).astype(np.float32)
        candidate_predictions["weighted_base"] = base_oof.astype(np.float32)

    model_names = [str(name) for name in stack_cfg.get("models", ["ridge", "hist_gbdt", "extra_trees"])]
    seed = int(cfg["project"].get("seed", 2026))
    for name in model_names:
        try:
            if name == "ridge":
                from sklearn.linear_model import RidgeCV

                model = RidgeCV(alphas=np.logspace(-4, 3, 16))
            elif name == "hist_gbdt":
                from sklearn.ensemble import HistGradientBoostingRegressor

                model = HistGradientBoostingRegressor(
                    loss=str(stack_cfg.get("loss", "absolute_error")),
                    learning_rate=float(stack_cfg.get("learning_rate", 0.12)),
                    max_iter=int(stack_cfg.get("max_iter", 450)),
                    max_leaf_nodes=int(stack_cfg.get("max_leaf_nodes", 15)),
                    min_samples_leaf=int(stack_cfg.get("min_samples_leaf", 20)),
                    l2_regularization=float(stack_cfg.get("l2_regularization", 0.02)),
                    early_stopping=bool(stack_cfg.get("early_stopping", True)),
                    validation_fraction=float(stack_cfg.get("validation_fraction", 0.15)),
                    n_iter_no_change=int(stack_cfg.get("n_iter_no_change", 25)),
                    random_state=seed,
                )
            elif name == "extra_trees":
                from sklearn.ensemble import ExtraTreesRegressor

                model = ExtraTreesRegressor(
                    n_estimators=int(stack_cfg.get("n_estimators", 96)),
                    max_depth=stack_cfg.get("max_depth", 4),
                    min_samples_leaf=int(stack_cfg.get("min_samples_leaf", 20)),
                    max_features=float(stack_cfg.get("max_features", 0.8)),
                    random_state=seed,
                    n_jobs=-1,
                )
            else:
                print(f"[stacking] unknown meta model skipped: {name}", flush=True)
                continue
            model.fit(x_meta, y_true)
            pred = model.predict(x_meta).astype(np.float32)
            if not np.isfinite(pred).all():
                raise ValueError("non-finite prediction")
            models[name] = model
            candidate_predictions[name] = pred
            print(f"[stacking] candidate={name} oof_mae={mae_np(y_true, pred):.6f}", flush=True)
        except Exception as exc:
            print(f"[stacking] candidate={name} skipped: {exc}", flush=True)

    if len(candidate_predictions) < 2:
        print("[stacking] not enough prediction-relation candidates; skipping stacker", flush=True)
        return {
            "enabled": False,
            "feature_names": feature_names,
            "model": None,
            "models": {},
            "blend_weights": {},
            "candidate_predictions": candidate_predictions,
            "oof_pred": None,
            "mae": None,
        }

    meta_weight_cfg = dict(cfg)
    ensemble_cfg = dict(cfg.get("ensemble", {}))
    ensemble_cfg["max_member_weight"] = float(stack_cfg.get("max_meta_weight", ensemble_cfg.get("max_member_weight", 0.70)))
    ensemble_cfg["shrink_to_equal"] = float(stack_cfg.get("meta_shrink_to_base", ensemble_cfg.get("shrink_to_equal", 0.05)))
    meta_weight_cfg["ensemble"] = ensemble_cfg
    blend_weights = optimize_weights(y_true, candidate_predictions, cfg=meta_weight_cfg)
    pred = sum(blend_weights[name] * candidate_predictions[name] for name in blend_weights).astype(np.float32)
    score = mae_np(y_true, pred)
    print(f"[stacking] prediction-relation ensemble oof_mae={score:.6f} weights={blend_weights}", flush=True)
    return {
        "enabled": True,
        "method": "prediction_relation_meta_ensemble",
        "feature_names": feature_names,
        "model": models.get("hist_gbdt") or next(iter(models.values()), None),
        "models": models,
        "blend_weights": blend_weights,
        "candidate_predictions": candidate_predictions,
        "oof_pred": pred,
        "mae": score,
        "params": dict(stack_cfg),
    }


def choose_postprocess(y_true: np.ndarray, pred: np.ndarray, cfg: dict[str, Any]) -> tuple[np.ndarray, dict[str, Any]]:
    ensemble_cfg = cfg.get("ensemble", {})
    post_cfg = ensemble_cfg.get("postprocess", {})
    best_pred = pred.astype(np.float32)
    best = {
        "method": "none",
        "mae": mae_np(y_true, best_pred),
        "base_mae": mae_np(y_true, best_pred),
        "shift": 0.0,
        "clipping": "none",
    }
    shifts: list[tuple[str, float]] = [("none", 0.0)]
    if post_cfg.get("tune_global_shift", True):
        residual = y_true.astype(np.float64) - pred.astype(np.float64)
        median_shift = float(np.median(residual))
        mean_shift = float(np.mean(residual))
        shifts.extend([("median_shift", median_shift), ("mean_shift", mean_shift)])
    clips: list[tuple[str, float | None, float | None]] = [("none", None, None)]
    clips.append(("train_minmax", float(np.min(y_true)), float(np.max(y_true))))
    clips.append(("q001_q999", float(np.quantile(y_true, 0.001)), float(np.quantile(y_true, 0.999))))
    clips.append(("q005_q995", float(np.quantile(y_true, 0.005)), float(np.quantile(y_true, 0.995))))
    loose_min = post_cfg.get("loose_clip_min")
    loose_max = post_cfg.get("loose_clip_max")
    if loose_min is not None and loose_max is not None:
        clips.append(("loose", float(loose_min), float(loose_max)))
    clips.append(("minus100_120", -100.0, 120.0))
    min_improvement = float(post_cfg.get("min_shift_improvement", 0.005))
    for shift_name, shift in shifts:
        shifted = pred + shift
        for clip_name, clip_min, clip_max in clips:
            candidate = shifted
            meta: dict[str, Any] = {"shift": float(shift), "shift_method": shift_name, "clipping": clip_name}
            if clip_min is not None and clip_max is not None:
                candidate = np.clip(candidate, float(clip_min), float(clip_max))
                meta.update({"clip_min": float(clip_min), "clip_max": float(clip_max)})
            method = shift_name if clip_name == "none" else f"{shift_name}_{clip_name}"
            candidate = candidate.astype(np.float32)
            score = mae_np(y_true, candidate)
            if method == "none":
                continue
            if score + min_improvement < float(best["mae"]):
                best_pred = candidate
                best = {"method": method, "mae": score, "base_mae": best["base_mae"], **meta}
    print(
        f"[postprocess] selected={best['method']} "
        f"base_mae={best['base_mae']:.6f} post_mae={best['mae']:.6f}",
        flush=True,
    )
    return best_pred, best


def train_oof(
    x: np.ndarray,
    y: np.ndarray,
    cols: list[str],
    cfg: dict[str, Any],
    *,
    feature_mode: str,
    folds: list[tuple[np.ndarray, np.ndarray]],
    smoke: bool,
) -> tuple[list[dict[str, Any]], dict[str, np.ndarray], list[dict[str, Any]]]:
    oof_by_key: dict[str, np.ndarray] = {}
    models_by_key: dict[str, list[dict[str, Any]]] = defaultdict(list)
    fold_reports: list[dict[str, Any]] = []
    train_cfg = cfg_for_training_mode(cfg, feature_mode)

    for fold_idx, (train_idx, valid_idx) in tqdm(list(enumerate(folds)), desc=f"{feature_mode} CV folds", total=len(folds), leave=True):
        print(f"\n[{feature_mode}] fold {fold_idx + 1}/{len(folds)} train={len(train_idx)} valid={len(valid_idx)}", flush=True)
        members, blended, fold_weights = train_gbdt_members(
            x[train_idx], y[train_idx], x[valid_idx], y[valid_idx], train_cfg, smoke=smoke, prefer_gpu=None
        )
        fold_report = {
            "fold": int(fold_idx),
            "train_size": int(len(train_idx)),
            "valid_size": int(len(valid_idx)),
            "fold_blend_mae": mae_np(y[valid_idx], blended),
            "members": {},
        }
        for member in members:
            key = f"{feature_mode}:{member.name}"
            if key not in oof_by_key:
                oof_by_key[key] = np.full(len(y), np.nan, dtype=np.float32)
            pred = member.model.predict(x[valid_idx]).astype(np.float32)
            oof_by_key[key][valid_idx] = pred
            models_by_key[key].append(
                {
                    "name": key,
                    "base_name": member.name,
                    "feature_mode": feature_mode,
                    "feature_columns": cols,
                    "fold": int(fold_idx),
                    "model": member.model,
                    "used_gpu": bool(member.used_gpu),
                    "params": member.params,
                    "weight": 0.0,
                }
            )
            fold_report["members"][member.name] = {
                "mae": mae_np(y[valid_idx], pred),
                "fold_weight": float(fold_weights.get(member.name, 0.0)),
                "used_gpu": bool(member.used_gpu),
            }
        print(f"[{feature_mode}] fold {fold_idx + 1} blend MAE={fold_report['fold_blend_mae']:.6f}", flush=True)
        fold_reports.append(fold_report)

    mask = finite_oof_mask(oof_by_key)
    complete_oof = {key: pred for key, pred in oof_by_key.items() if mask.any() and np.isfinite(pred[mask]).all()}
    if not complete_oof:
        raise RuntimeError(f"No complete OOF predictions were produced for {feature_mode}.")

    weights = optimize_weights(y[mask], {key: pred[mask] for key, pred in complete_oof.items()}, cfg=train_cfg)
    model_dicts: list[dict[str, Any]] = []
    for key, fold_models in models_by_key.items():
        global_weight = float(weights.get(key, 0.0))
        per_fold_weight = global_weight / max(1, len(fold_models))
        for model_dict in fold_models:
            model_dict["weight"] = per_fold_weight
            model_dicts.append(model_dict)
    return model_dicts, complete_oof, fold_reports


def run_training(cfg: dict[str, Any], args: argparse.Namespace) -> dict[str, Any]:
    seed_everything(int(cfg["project"].get("seed", 2026)))
    nrows = getattr(args, "nrows", None)
    if nrows is None:
        nrows = smoke_nrows(cfg, args.smoke)
    modes = feature_variants(cfg, args.smoke)
    fold_limit = getattr(args, "fold_limit", None)

    all_members: list[dict[str, Any]] = []
    all_oof: dict[str, np.ndarray] = {}
    all_fold_reports: list[dict[str, Any]] = []
    mode_matrices: list[tuple[str, np.ndarray, np.ndarray, list[str]]] = []
    first_df = None
    first_y = None
    fold_strategy = ""
    folds: list[tuple[np.ndarray, np.ndarray]] = []

    for mode in tqdm(modes, desc="Feature variants", total=len(modes), leave=True):
        df, x, y, cols = load_matrix(cfg, data_root=args.data_root, nrows=nrows, feature_mode=mode, smoke=args.smoke)
        if first_df is None:
            first_df = df
            first_y = y
            fold_strategy, folds = get_folds(df, y, cfg, args.smoke)
            if fold_limit is not None:
                folds = folds[: int(fold_limit)]
            print(f"Loaded {len(y)} rows, fold_strategy={fold_strategy}, folds={len(folds)}", flush=True)
        print(f"[{mode}] {len(cols)} features", flush=True)
        mode_matrices.append((mode, x, y, cols))
        members, oof_by_key, fold_reports = train_oof(
            x,
            y,
            cols,
            cfg,
            feature_mode=mode,
            folds=folds,
            smoke=args.smoke,
        )
        all_members.extend(members)
        all_oof.update(oof_by_key)
        all_fold_reports.extend({"feature_mode": mode, **report} for report in fold_reports)

    assert first_df is not None and first_y is not None
    y = first_y
    mask = finite_oof_mask(all_oof)
    if not mask.any():
        raise RuntimeError("No validation rows received OOF predictions.")
    weighted_oof = {key: pred[mask] for key, pred in all_oof.items() if np.isfinite(pred[mask]).all()}
    global_weights = optimize_weights(y[mask], weighted_oof, cfg=cfg)
    full_enabled, full_fraction, full_extra_iterations = full_train_settings(cfg, args.smoke)
    cv_fraction = 1.0 - full_fraction if full_enabled else 1.0
    for member in all_members:
        key = member["name"]
        count = sum(1 for item in all_members if item["name"] == key)
        member["weight"] = cv_fraction * float(global_weights.get(key, 0.0)) / max(1, count)

    avg_iterations = average_best_iterations_by_key(all_members)
    if full_enabled:
        for mode, x_mode, y_mode, cols in mode_matrices:
            train_cfg = cfg_for_training_mode(cfg, mode)
            name_iterations = {
                key.split(":", 1)[1]: value
                for key, value in avg_iterations.items()
                if key.startswith(f"{mode}:")
            }
            full_members = train_full_gbdt_members(
                x_mode,
                y_mode,
                train_cfg,
                smoke=args.smoke,
                prefer_gpu=None,
                n_estimators_by_name=name_iterations,
                extra_iterations=full_extra_iterations,
            )
            for member in full_members:
                key = f"{mode}:{member.name}"
                weight = full_fraction * float(global_weights.get(key, 0.0))
                if weight <= 0:
                    continue
                all_members.append(
                    {
                        "name": key,
                        "base_name": member.name,
                        "feature_mode": mode,
                        "feature_columns": cols,
                        "fold": "full",
                        "model": member.model,
                        "used_gpu": bool(member.used_gpu),
                        "params": member.params,
                        "weight": weight,
                    }
                )

    raw_final_oof = sum(global_weights[key] * all_oof[key][mask] for key in global_weights).astype(np.float32)
    stacking = fit_oof_stacker(y[mask], weighted_oof, cfg, smoke=args.smoke, base_oof=raw_final_oof)
    if stacking["enabled"]:
        raw_final_oof = stacking["oof_pred"].astype(np.float32)
    final_oof, postprocess = choose_postprocess(y[mask], raw_final_oof, cfg)
    final_metrics = target_bin_metrics(y[mask], final_oof)
    final_metrics["raw_mae_before_postprocess"] = mae_np(y[mask], raw_final_oof)
    if stacking["enabled"]:
        final_metrics["stacked_mae"] = float(stacking["mae"])
        final_metrics["stacking_blend_weights"] = stacking.get("blend_weights", {})
    final_metrics["baselines"] = median_mean_zero_baselines(y)
    final_metrics["fold_strategy"] = fold_strategy
    final_metrics["rdkit_available"] = rdkit_available()
    final_metrics["feature_variants"] = modes
    final_metrics["trained_folds"] = int(len(folds))
    final_metrics["active_member_count"] = int(len([m for m in all_members if float(m.get("weight", 0.0)) > 0]))
    final_metrics["weighting_method"] = cfg.get("ensemble", {}).get("weighting_method", "inverse_mae_shrink")
    final_metrics["full_train_enabled"] = bool(full_enabled)
    final_metrics["full_train_weight_fraction"] = float(full_fraction if full_enabled else 0.0)

    output = args.output or Path(cfg["paths"].get("model_path", "model/ensemble.joblib"))
    bundle = {
        "format_version": 4,
        "model_type": "eda_8_member_scaffold_gbdt_ensemble",
        "target_column": cfg["project"]["target"],
        "members": all_members,
        "weights": global_weights,
        "stacking": {
            "enabled": bool(stacking["enabled"]),
            "method": stacking.get("method"),
            "feature_names": stacking.get("feature_names", []),
            "model": stacking.get("model"),
            "models": stacking.get("models", {}),
            "blend_weights": stacking.get("blend_weights", {}),
            "mae": stacking.get("mae"),
            "params": stacking.get("params", {}),
        },
        "metrics": final_metrics,
        "fold_reports": all_fold_reports,
        "baseline_report": fold_baseline_report(first_df, y, cfg, args.smoke),
        "postprocess": {
            **postprocess,
            "reason": "EDA shows negative targets and values outside [0,100]; only OOF-validated global shift/loose clip is allowed.",
        },
        "config": cfg,
        "training": {
            "smoke": bool(args.smoke),
            "nrows": nrows,
            "fold_strategy": fold_strategy,
            "fold_limit": fold_limit,
            "full_train_enabled": bool(full_enabled),
            "full_train_weight_fraction": float(full_fraction if full_enabled else 0.0),
            "full_train_extra_iterations": int(full_extra_iterations),
            "avg_best_iterations": avg_iterations,
        },
    }
    save_bundle(output, bundle)
    save_json({"metrics": final_metrics, "weights": global_weights, "fold_reports": all_fold_reports}, args.metrics_out)
    print(f"\nsaved model bundle: {output}")
    print(f"saved metrics: {args.metrics_out}")
    print(f"OOF MAE: {final_metrics['mae']:.6f}")
    print(f"active members: {final_metrics['active_member_count']}")
    print(f"weights: {global_weights}")
    return bundle


def main() -> None:
    args = parse_args()
    cfg = load_yaml(args.config)
    run_training(cfg, args)


if __name__ == "__main__":
    main()
