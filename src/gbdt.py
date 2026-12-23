from __future__ import annotations

import tempfile
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import joblib
import numpy as np

from .utils import mae_np


@dataclass
class TrainedMember:
    name: str
    model: Any
    weight: float
    valid_mae: float
    used_gpu: bool
    params: dict[str, Any]


def cuda_available() -> bool:
    try:
        import torch
        if bool(torch.cuda.is_available()):
            return True
    except Exception:
        pass
    try:
        import subprocess
        result = subprocess.run(["nvidia-smi"], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, check=False)
        return result.returncode == 0
    except Exception:
        return False


def _smoke_params(name: str, seed: int) -> dict[str, Any]:
    if name == "lightgbm":
        return {
            "objective": "regression_l1",
            "metric": "l1",
            "learning_rate": 0.05,
            "num_leaves": 31,
            "n_estimators": 10,
            "min_child_samples": 20,
            "feature_fraction": 0.8,
            "bagging_fraction": 0.8,
            "bagging_freq": 1,
            "verbosity": -1,
            "seed": seed,
            "n_jobs": -1,
        }
    if name == "xgboost":
        return {
            "objective": "reg:absoluteerror",
            "eval_metric": "mae",
            "n_estimators": 10,
            "max_depth": 4,
            "learning_rate": 0.05,
            "subsample": 0.9,
            "colsample_bytree": 0.9,
            "random_state": seed,
            "n_jobs": -1,
            "tree_method": "hist",
        }
    raise ValueError(name)


def _model_cfg(cfg: dict[str, Any], name: str, smoke: bool, seed: int) -> dict[str, Any]:
    if smoke:
        return _smoke_params(name, seed)
    params = dict(cfg.get("gbdt", {}).get(name, {}))
    params.pop("enabled", None)
    return params


def _lightgbm_suffix(params: dict[str, Any], fallback: str) -> str:
    raw = str(params.get("objective", fallback)).lower()
    aliases = {
        "regression_l1": "l1",
        "mae": "l1",
        "regression": "l2",
        "regression_l2": "l2",
        "mse": "l2",
    }
    return aliases.get(raw, raw.replace("reg:", "").replace("_", "").replace("-", ""))


def lightgbm_variant_param_sets(cfg: dict[str, Any], *, smoke: bool, seed: int) -> list[tuple[str, dict[str, Any]]]:
    if not cfg.get("gbdt", {}).get("lightgbm", {}).get("enabled", True):
        return []
    base = _model_cfg(cfg, "lightgbm", smoke, seed)
    variants: list[tuple[str, dict[str, Any]]] = [(f"lightgbm_{_lightgbm_suffix(base, 'l1')}", base)]
    if smoke:
        return variants

    seen = {variants[0][0]}
    for raw_variant in cfg.get("gbdt", {}).get("lightgbm_variants", []):
        if not isinstance(raw_variant, dict):
            continue
        params = dict(base)
        params.update({key: value for key, value in raw_variant.items() if key != "name"})
        suffix = str(raw_variant.get("name") or _lightgbm_suffix(params, f"v{len(variants)}"))
        name = f"lightgbm_{suffix}"
        if name in seen:
            name = f"{name}_{len(variants)}"
        seen.add(name)
        variants.append((name, params))
    return variants


def _progress_period(cfg: dict[str, Any], smoke: bool) -> int | bool:
    if smoke:
        return False
    return int(cfg.get("runtime", {}).get("progress_eval_period", 50))


def _train_lightgbm(
    x_train: np.ndarray,
    y_train: np.ndarray,
    x_valid: np.ndarray,
    y_valid: np.ndarray,
    cfg: dict[str, Any],
    *,
    smoke: bool,
    prefer_gpu: bool,
    seed: int,
) -> TrainedMember | None:
    try:
        from lightgbm import LGBMRegressor
    except Exception as exc:
        print(f"[lightgbm] skipped: {exc}")
        return None

    variants = lightgbm_variant_param_sets(cfg, smoke=smoke, seed=seed)
    if not variants:
        return None
    member_name, params = variants[0]
    if prefer_gpu and not smoke:
        params.setdefault("device_type", "gpu")
    else:
        params.pop("device_type", None)

    def fit_with(params_to_use: dict[str, Any]) -> tuple[Any, bool]:
        model = LGBMRegressor(**params_to_use)
        try:
            callbacks = []
            try:
                from lightgbm import early_stopping, log_evaluation

                early_rounds = params_to_use.get("early_stopping_round") or params_to_use.get("early_stopping_rounds")
                if early_rounds:
                    callbacks.append(early_stopping(int(early_rounds), verbose=True))
                period = _progress_period(cfg, smoke)
                callbacks.append(log_evaluation(period=int(period) if period else 0))
            except Exception:
                callbacks = []
            model.fit(
                x_train,
                y_train,
                eval_set=[(x_valid, y_valid)],
                eval_metric="l1",
                callbacks=callbacks or None,
            )
        except TypeError:
            model.fit(x_train, y_train)
        return model, params_to_use.get("device_type") == "gpu"

    try:
        model, used_gpu = fit_with(params)
    except Exception as exc:
        if params.get("device_type") == "gpu":
            print(f"[lightgbm] GPU failed, retrying CPU: {exc}")
            params = dict(params)
            params.pop("device_type", None)
            model, used_gpu = fit_with(params)
        else:
            print(f"[lightgbm] failed: {exc}")
            return None

    pred = model.predict(x_valid).astype(np.float32)
    return TrainedMember(member_name, model, 1.0, mae_np(y_valid, pred), used_gpu, params)


def _train_lightgbm_variant(
    x_train: np.ndarray,
    y_train: np.ndarray,
    x_valid: np.ndarray,
    y_valid: np.ndarray,
    cfg: dict[str, Any],
    *,
    smoke: bool,
    prefer_gpu: bool,
    seed: int,
    member_name: str,
    params: dict[str, Any],
) -> TrainedMember | None:
    try:
        from lightgbm import LGBMRegressor
    except Exception as exc:
        print(f"[{member_name}] skipped: {exc}")
        return None

    params = dict(params)
    if prefer_gpu and not smoke:
        params.setdefault("device_type", "gpu")
    else:
        params.pop("device_type", None)

    def fit_with(params_to_use: dict[str, Any]) -> tuple[Any, bool]:
        model = LGBMRegressor(**params_to_use)
        try:
            callbacks = []
            try:
                from lightgbm import early_stopping, log_evaluation

                early_rounds = params_to_use.get("early_stopping_round") or params_to_use.get("early_stopping_rounds")
                if early_rounds:
                    callbacks.append(early_stopping(int(early_rounds), verbose=True))
                period = _progress_period(cfg, smoke)
                callbacks.append(log_evaluation(period=int(period) if period else 0))
            except Exception:
                callbacks = []
            model.fit(
                x_train,
                y_train,
                eval_set=[(x_valid, y_valid)],
                eval_metric=params_to_use.get("metric", "l1"),
                callbacks=callbacks or None,
            )
        except TypeError:
            model.fit(x_train, y_train)
        return model, params_to_use.get("device_type") == "gpu"

    try:
        model, used_gpu = fit_with(params)
    except Exception as exc:
        if params.get("device_type") == "gpu":
            print(f"[{member_name}] GPU failed, retrying CPU: {exc}")
            params.pop("device_type", None)
            model, used_gpu = fit_with(params)
        else:
            print(f"[{member_name}] failed: {exc}")
            return None

    pred = model.predict(x_valid).astype(np.float32)
    return TrainedMember(member_name, model, 1.0, mae_np(y_valid, pred), used_gpu, params)


def _train_xgboost(
    x_train: np.ndarray,
    y_train: np.ndarray,
    x_valid: np.ndarray,
    y_valid: np.ndarray,
    cfg: dict[str, Any],
    *,
    smoke: bool,
    prefer_gpu: bool,
    seed: int,
) -> TrainedMember | None:
    if not cfg.get("gbdt", {}).get("xgboost", {}).get("enabled", True):
        return None
    try:
        from xgboost import XGBRegressor
    except Exception as exc:
        print(f"[xgboost] skipped: {exc}")
        return None

    params = _model_cfg(cfg, "xgboost", smoke, seed)
    if prefer_gpu and not smoke:
        params.setdefault("device", "cuda")
        params.setdefault("tree_method", "hist")
    else:
        params["device"] = "cpu"
        params.setdefault("tree_method", "hist")

    def fit_with(params_to_use: dict[str, Any]) -> tuple[Any, bool]:
        model = XGBRegressor(**params_to_use)
        try:
            model.fit(x_train, y_train, eval_set=[(x_valid, y_valid)], verbose=_progress_period(cfg, smoke))
        except TypeError:
            model.fit(x_train, y_train)
        return model, params_to_use.get("device") == "cuda"

    try:
        model, used_gpu = fit_with(params)
    except Exception as exc:
        if params.get("objective") == "reg:absoluteerror":
            print(f"[xgboost] absoluteerror failed, retrying pseudohuber: {exc}")
            params = dict(params)
            params["objective"] = "reg:pseudohubererror"
            try:
                model, used_gpu = fit_with(params)
            except Exception as exc2:
                if params.get("device") == "cuda":
                    print(f"[xgboost] GPU failed, retrying CPU: {exc2}")
                    params["device"] = "cpu"
                    model, used_gpu = fit_with(params)
                else:
                    print(f"[xgboost] failed: {exc2}")
                    return None
        elif params.get("device") == "cuda":
            print(f"[xgboost] GPU failed, retrying CPU: {exc}")
            params = dict(params)
            params["device"] = "cpu"
            model, used_gpu = fit_with(params)
        else:
            print(f"[xgboost] failed: {exc}")
            return None

    pred = model.predict(x_valid).astype(np.float32)
    return TrainedMember("xgboost", model, 1.0, mae_np(y_valid, pred), used_gpu, params)


def _full_train_params(
    member_name: str,
    params: dict[str, Any],
    n_estimators_by_name: dict[str, int] | None,
    extra_iterations: int,
) -> dict[str, Any]:
    out = dict(params)
    for key in ("early_stopping_round", "early_stopping_rounds"):
        out.pop(key, None)
    if n_estimators_by_name and member_name in n_estimators_by_name:
        out["n_estimators"] = max(1, int(n_estimators_by_name[member_name]) + int(extra_iterations))
    return out


def _train_full_lightgbm_variant(
    x_train: np.ndarray,
    y_train: np.ndarray,
    cfg: dict[str, Any],
    *,
    smoke: bool,
    prefer_gpu: bool,
    seed: int,
    member_name: str,
    params: dict[str, Any],
    n_estimators_by_name: dict[str, int] | None,
    extra_iterations: int,
) -> TrainedMember | None:
    try:
        from lightgbm import LGBMRegressor
    except Exception as exc:
        print(f"[{member_name}:full] skipped: {exc}")
        return None

    params = _full_train_params(member_name, params, n_estimators_by_name, extra_iterations)
    if prefer_gpu and not smoke:
        params.setdefault("device_type", "gpu")
    else:
        params.pop("device_type", None)

    def fit_with(params_to_use: dict[str, Any]) -> tuple[Any, bool]:
        model = LGBMRegressor(**params_to_use)
        model.fit(x_train, y_train)
        return model, params_to_use.get("device_type") == "gpu"

    try:
        model, used_gpu = fit_with(params)
    except Exception as exc:
        if params.get("device_type") == "gpu":
            print(f"[{member_name}:full] GPU failed, retrying CPU: {exc}")
            params.pop("device_type", None)
            model, used_gpu = fit_with(params)
        else:
            print(f"[{member_name}:full] failed: {exc}")
            return None
    return TrainedMember(member_name, model, 1.0, float("nan"), used_gpu, params)


def _train_full_xgboost(
    x_train: np.ndarray,
    y_train: np.ndarray,
    cfg: dict[str, Any],
    *,
    smoke: bool,
    prefer_gpu: bool,
    seed: int,
    n_estimators_by_name: dict[str, int] | None,
    extra_iterations: int,
) -> TrainedMember | None:
    if not cfg.get("gbdt", {}).get("xgboost", {}).get("enabled", True):
        return None
    try:
        from xgboost import XGBRegressor
    except Exception as exc:
        print(f"[xgboost:full] skipped: {exc}")
        return None

    params = _full_train_params("xgboost", _model_cfg(cfg, "xgboost", smoke, seed), n_estimators_by_name, extra_iterations)
    if prefer_gpu and not smoke:
        params.setdefault("device", "cuda")
        params.setdefault("tree_method", "hist")
    else:
        params["device"] = "cpu"
        params.setdefault("tree_method", "hist")

    def fit_with(params_to_use: dict[str, Any]) -> tuple[Any, bool]:
        model = XGBRegressor(**params_to_use)
        model.fit(x_train, y_train)
        return model, params_to_use.get("device") == "cuda"

    try:
        model, used_gpu = fit_with(params)
    except Exception as exc:
        if params.get("objective") == "reg:absoluteerror":
            print(f"[xgboost:full] absoluteerror failed, retrying pseudohuber: {exc}")
            params["objective"] = "reg:pseudohubererror"
            model, used_gpu = fit_with(params)
        elif params.get("device") == "cuda":
            print(f"[xgboost:full] GPU failed, retrying CPU: {exc}")
            params["device"] = "cpu"
            model, used_gpu = fit_with(params)
        else:
            print(f"[xgboost:full] failed: {exc}")
            return None
    return TrainedMember("xgboost", model, 1.0, float("nan"), used_gpu, params)




class _MedianSmokeModel:
    def __init__(self, value: float) -> None:
        self.value = float(value)

    def predict(self, x: np.ndarray) -> np.ndarray:
        return np.full(x.shape[0], self.value, dtype=np.float32)


def _train_sklearn_smoke(
    x_train: np.ndarray,
    y_train: np.ndarray,
    x_valid: np.ndarray,
    y_valid: np.ndarray,
    cfg: dict[str, Any],
    *,
    smoke: bool,
    prefer_gpu: bool,
    seed: int,
) -> TrainedMember | None:
    # Smoke mode only verifies data loading, fold assignment, serialization, and inference.
    # It intentionally avoids heavy third-party boosters.
    model = _MedianSmokeModel(float(np.median(y_train)))
    pred = model.predict(x_valid).astype(np.float32)
    return TrainedMember("median_smoke", model, 1.0, mae_np(y_valid, pred), False, {"smoke_only": True})


def _cap_and_renormalize(weights: np.ndarray, max_weight: float) -> np.ndarray:
    if max_weight <= 0 or max_weight >= 1:
        return weights / weights.sum()
    w = np.asarray(weights, dtype=np.float64).copy()
    for _ in range(20):
        over = w > max_weight
        if not over.any():
            break
        excess = float((w[over] - max_weight).sum())
        w[over] = max_weight
        under = ~over
        if not under.any() or w[under].sum() <= 0:
            break
        w[under] += excess * (w[under] / w[under].sum())
    w = np.maximum(w, 0.0)
    return w / max(float(w.sum()), 1e-12)


def optimize_weights(
    y_true: np.ndarray,
    valid_predictions: dict[str, np.ndarray],
    cfg: dict[str, Any] | None = None,
) -> dict[str, float]:
    """Robust ensemble weights.

    The old package used direct SLSQP minimization on OOF MAE. That can assign
    extreme weights to noisy OOF accidents. This simplified version uses only
    inverse validation MAE, then shrinks the result halfway toward equal weights
    and caps any single family. It is intentionally less aggressive.
    """
    names = list(valid_predictions)
    if not names:
        return {}
    if len(names) == 1:
        return {names[0]: 1.0}

    maes = np.array([mae_np(y_true, valid_predictions[name]) for name in names], dtype=np.float64)
    inv = 1.0 / np.maximum(maes, 1e-6)
    prior = inv / inv.sum()

    ensemble_cfg = (cfg or {}).get("ensemble", {}) if isinstance(cfg, dict) else {}
    max_weight = float(ensemble_cfg.get("max_member_weight", 0.50))
    weights = prior.copy()
    weighting_method = str(ensemble_cfg.get("weighting_method", "inverse_mae_shrink"))
    if len(names) >= 3 and weighting_method in {"slsqp_shrink", "slsqp_shift_shrink"}:
        try:
            from scipy.optimize import minimize

            pred_matrix = np.column_stack([valid_predictions[name] for name in names]).astype(np.float64)

            def objective(w: np.ndarray) -> float:
                pred = pred_matrix @ w
                if weighting_method == "slsqp_shift_shrink":
                    pred = pred + float(np.median(y_true - pred))
                return float(np.mean(np.abs(y_true - pred)))

            result = minimize(
                objective,
                x0=prior,
                method="SLSQP",
                bounds=[(0.0, max_weight) for _ in names],
                constraints=({"type": "eq", "fun": lambda w: float(np.sum(w) - 1.0)},),
                options={"maxiter": 500, "ftol": 1e-8, "disp": False},
            )
            if result.success and np.isfinite(result.x).all():
                weights = np.maximum(result.x.astype(np.float64), 0.0)
                weights = weights / max(float(weights.sum()), 1e-12)
            else:
                print(f"[ensemble] SLSQP failed, using inverse-MAE prior: {result.message}")
        except Exception as exc:
            print(f"[ensemble] SLSQP unavailable, using inverse-MAE prior: {exc}")

    shrink = float(ensemble_cfg.get("shrink_to_equal", 0.50))
    shrink = min(max(shrink, 0.0), 1.0)
    weights = (1.0 - shrink) * weights + shrink * prior

    weights = _cap_and_renormalize(weights, max_weight=max_weight)
    out = {name: float(weight) for name, weight in zip(names, weights)}
    print("[ensemble] robust inverse-MAE weights:")
    for name, mae, weight in sorted(zip(names, maes, weights), key=lambda x: x[2], reverse=True):
        print(f"  {name}: mae={mae:.6f}, weight={weight:.4f}")
    return out


def train_gbdt_members(
    x_train: np.ndarray,
    y_train: np.ndarray,
    x_valid: np.ndarray,
    y_valid: np.ndarray,
    cfg: dict[str, Any],
    *,
    smoke: bool,
    prefer_gpu: bool | None = None,
) -> tuple[list[TrainedMember], np.ndarray, dict[str, float]]:
    seed = int(cfg["project"].get("seed", 42))
    prefer_gpu = cuda_available() if prefer_gpu is None else prefer_gpu
    # Smoke mode is a syntax/data-pipeline check, not a score run. Keep it tiny and CPU-safe.
    # Competition run intentionally uses only XGBoost + LightGBM.
    members: list[TrainedMember] = []
    valid_predictions: dict[str, np.ndarray] = {}
    try:
        from tqdm.auto import tqdm

        trainer_iter = tqdm([_train_sklearn_smoke] if smoke else [_train_xgboost], desc="GBDT members", leave=False)
    except Exception:
        trainer_iter = [_train_sklearn_smoke] if smoke else [_train_xgboost]
    for trainer in trainer_iter:
        member = trainer(
            x_train,
            y_train,
            x_valid,
            y_valid,
            cfg,
            smoke=smoke,
            prefer_gpu=bool(prefer_gpu),
            seed=seed,
        )
        if member is None:
            continue
        members.append(member)
        valid_predictions[member.name] = member.model.predict(x_valid).astype(np.float32)
        print(
            f"[{member.name}] valid MAE={member.valid_mae:.5f} "
            f"device={'GPU' if member.used_gpu else 'CPU'} "
            f"train_metric={member.params.get('eval_metric', member.params.get('objective', member.params.get('metric', 'unknown')))}"
        )
    if not smoke:
        for member_name, params in lightgbm_variant_param_sets(cfg, smoke=smoke, seed=seed):
            member = _train_lightgbm_variant(
                x_train,
                y_train,
                x_valid,
                y_valid,
                cfg,
                smoke=smoke,
                prefer_gpu=bool(prefer_gpu),
                seed=seed,
                member_name=member_name,
                params=params,
            )
            if member is None:
                continue
            members.append(member)
            valid_predictions[member.name] = member.model.predict(x_valid).astype(np.float32)
            print(
                f"[{member.name}] valid MAE={member.valid_mae:.5f} "
                f"device={'GPU' if member.used_gpu else 'CPU'} "
                f"train_metric={member.params.get('metric', member.params.get('objective', 'unknown'))}"
            )

    if not members:
        raise RuntimeError("No GBDT model could be trained. Check lightgbm/xgboost installation.")

    weights = optimize_weights(y_valid, valid_predictions, cfg=cfg)
    for member in members:
        member.weight = float(weights.get(member.name, 0.0))
    blended = sum(member.weight * valid_predictions[member.name] for member in members).astype(np.float32)
    return members, blended, weights


def train_full_gbdt_members(
    x_train: np.ndarray,
    y_train: np.ndarray,
    cfg: dict[str, Any],
    *,
    smoke: bool,
    prefer_gpu: bool | None = None,
    n_estimators_by_name: dict[str, int] | None = None,
    extra_iterations: int = 200,
) -> list[TrainedMember]:
    if smoke:
        return []
    seed = int(cfg["project"].get("seed", 42))
    prefer_gpu = cuda_available() if prefer_gpu is None else prefer_gpu
    members: list[TrainedMember] = []

    xgb = _train_full_xgboost(
        x_train,
        y_train,
        cfg,
        smoke=smoke,
        prefer_gpu=bool(prefer_gpu),
        seed=seed,
        n_estimators_by_name=n_estimators_by_name,
        extra_iterations=extra_iterations,
    )
    if xgb is not None:
        members.append(xgb)
        print(f"[{xgb.name}:full] n_estimators={xgb.params.get('n_estimators')} device={'GPU' if xgb.used_gpu else 'CPU'}")

    for member_name, params in lightgbm_variant_param_sets(cfg, smoke=smoke, seed=seed):
        member = _train_full_lightgbm_variant(
            x_train,
            y_train,
            cfg,
            smoke=smoke,
            prefer_gpu=bool(prefer_gpu),
            seed=seed,
            member_name=member_name,
            params=params,
            n_estimators_by_name=n_estimators_by_name,
            extra_iterations=extra_iterations,
        )
        if member is not None:
            members.append(member)
            print(
                f"[{member.name}:full] n_estimators={member.params.get('n_estimators')} "
                f"device={'GPU' if member.used_gpu else 'CPU'}"
            )
    return members


def predict_members(members: list[dict[str, Any]] | list[TrainedMember], x: np.ndarray) -> np.ndarray:
    preds = []
    weights = []
    for member in members:
        if isinstance(member, TrainedMember):
            model = member.model
            weight = member.weight
            name = member.name
        else:
            model = member["model"]
            weight = float(member["weight"])
            name = str(member["name"])
        pred = model.predict(x).astype(np.float32)
        preds.append(pred)
        weights.append(weight)
        print(f"[{name}] predicted {len(pred)} rows, weight={weight:.4f}")
    weight_arr = np.asarray(weights, dtype=np.float32)
    if weight_arr.sum() <= 0:
        weight_arr = np.ones_like(weight_arr) / len(weight_arr)
    else:
        weight_arr = weight_arr / weight_arr.sum()
    return (np.column_stack(preds) @ weight_arr).astype(np.float32)


def save_bundle(path: str | Path, bundle: dict[str, Any]) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=path.parent, suffix=".joblib", delete=False) as tmp:
        tmp_path = Path(tmp.name)
    try:
        joblib.dump(bundle, tmp_path, compress=3)
        tmp_path.replace(path)
    finally:
        if tmp_path.exists():
            tmp_path.unlink()
    return path


def load_bundle(path: str | Path) -> dict[str, Any]:
    return joblib.load(path)
