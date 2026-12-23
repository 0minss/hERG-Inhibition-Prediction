from __future__ import annotations

from importlib.util import find_spec
from typing import Any

import numpy as np
import pandas as pd
from sklearn.model_selection import GroupKFold, KFold, StratifiedGroupKFold, StratifiedKFold, train_test_split


def _as_1d_float(name: str, values: np.ndarray | list[float]) -> np.ndarray:
    arr = np.asarray(values, dtype=np.float64)
    if arr.ndim != 1:
        raise ValueError(f"{name} must be one-dimensional.")
    if len(arr) == 0:
        raise ValueError(f"{name} must contain at least one value.")
    if not np.isfinite(arr).all():
        raise ValueError(f"{name} contains NaN or infinite values.")
    return arr


def _validate_split_size(n_samples: int, n_splits: int) -> None:
    if n_samples <= 0:
        raise ValueError("n_samples must be positive.")
    if n_splits < 2:
        raise ValueError("n_splits must be at least 2.")
    if n_splits > n_samples:
        raise ValueError("n_splits cannot exceed n_samples.")


def mae(y_true: np.ndarray | list[float], y_pred: np.ndarray | list[float]) -> float:
    true = _as_1d_float("y_true", y_true)
    pred = _as_1d_float("y_pred", y_pred)
    if true.shape != pred.shape:
        raise ValueError("y_true and y_pred must have the same shape.")
    return float(np.mean(np.abs(true - pred)))


def make_target_bins(y: np.ndarray | list[float], n_bins: int = 10) -> np.ndarray:
    y_arr = _as_1d_float("y", y)
    if n_bins < 1:
        raise ValueError("n_bins must be at least 1.")
    q = min(int(n_bins), len(y_arr))
    ranked = pd.Series(y_arr).rank(method="first")
    return pd.qcut(ranked, q=q, labels=False, duplicates="drop").to_numpy(dtype=np.int64)


def make_stratification_bins(
    y: np.ndarray | list[float],
    n_bins: int = 10,
    min_count: int = 2,
) -> np.ndarray:
    y_arr = _as_1d_float("y", y)
    if min_count < 1:
        raise ValueError("min_count must be at least 1.")
    for candidate_bins in range(min(int(n_bins), len(y_arr)), 0, -1):
        bins = make_target_bins(y_arr, candidate_bins)
        counts = np.bincount(bins)
        if len(counts) > 0 and int(counts.min()) >= min_count:
            return bins
    return np.zeros(len(y_arr), dtype=np.int64)


def holdout_indices(
    y: np.ndarray | list[float],
    valid_size: float,
    seed: int,
    n_bins: int = 10,
) -> tuple[np.ndarray, np.ndarray]:
    y_arr = _as_1d_float("y", y)
    bins = make_stratification_bins(y_arr, n_bins=n_bins, min_count=2)
    idx = np.arange(len(y_arr))
    stratify = bins if len(np.unique(bins)) > 1 else None
    try:
        return train_test_split(idx, test_size=valid_size, random_state=seed, stratify=stratify)
    except ValueError:
        return train_test_split(idx, test_size=valid_size, random_state=seed, stratify=None)


def random_folds(n_samples: int, n_splits: int, seed: int) -> list[tuple[np.ndarray, np.ndarray]]:
    _validate_split_size(n_samples, n_splits)
    dummy = np.zeros(n_samples)
    return list(KFold(n_splits=n_splits, shuffle=True, random_state=seed).split(dummy))


def stratified_folds(
    y: np.ndarray | list[float],
    n_splits: int,
    seed: int,
    n_bins: int = 10,
) -> list[tuple[np.ndarray, np.ndarray]]:
    y_arr = _as_1d_float("y", y)
    _validate_split_size(len(y_arr), n_splits)
    bins = make_stratification_bins(y_arr, n_bins=n_bins, min_count=n_splits)
    if len(np.unique(bins)) < 2:
        return random_folds(len(y_arr), n_splits=n_splits, seed=seed)
    dummy = np.zeros(len(y_arr))
    return list(StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=seed).split(dummy, bins))


def rdkit_available() -> bool:
    if find_spec("rdkit") is None:
        return False
    try:
        import rdkit  # noqa: F401
    except Exception:
        return False
    return True


def murcko_scaffolds(smiles: list[str]) -> list[str]:
    try:
        from rdkit import Chem
        from rdkit.Chem.Scaffolds import MurckoScaffold
    except Exception as exc:
        raise ImportError("RDKit is required for Murcko scaffold folds.") from exc

    def clear_stereo(mol):
        mol = Chem.Mol(mol)
        Chem.RemoveStereochemistry(mol)
        for bond in mol.GetBonds():
            try:
                bond.SetStereo(Chem.BondStereo.STEREONONE)
            except Exception:
                pass
        return mol

    def canonical_no_stereo(mol, fallback: str) -> str:
        try:
            mol = clear_stereo(mol)
            return Chem.MolToSmiles(mol, canonical=True, isomericSmiles=False)
        except Exception:
            return f"FALLBACK:{fallback}"

    groups: list[str] = []
    fallback_count = 0
    for i, smi in enumerate(smiles):
        mol = Chem.MolFromSmiles(str(smi))
        if mol is None:
            groups.append(f"INVALID:{smi}")
            continue
        scaffold = ""
        try:
            safe_mol = clear_stereo(mol)
            scaffold_mol = MurckoScaffold.GetScaffoldForMol(safe_mol)
            if scaffold_mol is not None and scaffold_mol.GetNumAtoms() > 0:
                scaffold_mol = clear_stereo(scaffold_mol)
                scaffold = Chem.MolToSmiles(scaffold_mol, canonical=True, isomericSmiles=False)
        except Exception:
            fallback_count += 1
            scaffold = ""
        if not scaffold:
            scaffold = canonical_no_stereo(mol, fallback=f"{i}:{smi}")
        groups.append(scaffold)
    if fallback_count:
        print(f"[validation] Murcko scaffold fallback used for {fallback_count} molecules after RDKit stereo errors.")
    return groups


def scaffold_stratified_folds(
    smiles: list[str],
    y: np.ndarray | list[float],
    n_splits: int,
    seed: int,
    n_bins: int = 10,
) -> list[tuple[np.ndarray, np.ndarray]]:
    y_arr = _as_1d_float("y", y)
    if len(smiles) != len(y_arr):
        raise ValueError("smiles and y must have the same length.")
    _validate_split_size(len(y_arr), n_splits)
    groups = np.asarray(murcko_scaffolds(smiles))
    if len(np.unique(groups)) < n_splits:
        raise ValueError("Not enough unique scaffolds for the requested n_splits.")
    bins = make_stratification_bins(y_arr, n_bins=n_bins, min_count=n_splits)
    dummy = np.zeros(len(y_arr))
    if len(np.unique(bins)) < 2:
        return list(GroupKFold(n_splits=n_splits).split(dummy, y_arr, groups=groups))
    splitter = StratifiedGroupKFold(n_splits=n_splits, shuffle=True, random_state=seed)
    return list(splitter.split(dummy, bins, groups=groups))


def make_folds(
    strategy: str,
    *,
    y: np.ndarray | list[float] | None = None,
    smiles: list[str] | None = None,
    n_samples: int | None = None,
    n_splits: int = 5,
    seed: int = 42,
    n_bins: int = 10,
) -> list[tuple[np.ndarray, np.ndarray]]:
    normalized = strategy.strip().lower().replace("-", "_")
    if normalized == "random":
        if n_samples is None:
            if y is None:
                raise ValueError("n_samples or y is required for random folds.")
            n_samples = len(y)
        return random_folds(int(n_samples), n_splits=n_splits, seed=seed)
    if normalized in {"target", "target_stratified", "stratified"}:
        if y is None:
            raise ValueError("y is required for target-stratified folds.")
        return stratified_folds(y, n_splits=n_splits, seed=seed, n_bins=n_bins)
    if normalized in {"scaffold", "scaffold_stratified", "murcko"}:
        if y is None or smiles is None:
            raise ValueError("y and smiles are required for scaffold folds.")
        return scaffold_stratified_folds(smiles, y, n_splits=n_splits, seed=seed, n_bins=n_bins)
    raise ValueError(f"Unknown fold strategy: {strategy}")


def _subset_error_metrics(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    mask: np.ndarray,
    prefix: str,
) -> dict[str, float | int | None]:
    count = int(mask.sum())
    out: dict[str, float | int | None] = {
        f"{prefix}_count": count,
        f"{prefix}_fraction": float(count / len(y_true)),
    }
    if count == 0:
        out[f"{prefix}_mae"] = None
        out[f"{prefix}_bias"] = None
        return out
    err = y_pred[mask] - y_true[mask]
    out[f"{prefix}_mae"] = float(np.mean(np.abs(err)))
    out[f"{prefix}_bias"] = float(np.mean(err))
    return out


def target_bin_metrics(
    y_true: np.ndarray | list[float],
    y_pred: np.ndarray | list[float],
    n_bins: int = 10,
    low_tail_q: float = 0.05,
    high_tail_q: float = 0.95,
) -> dict[str, Any]:
    true = _as_1d_float("y_true", y_true)
    pred = _as_1d_float("y_pred", y_pred)
    if true.shape != pred.shape:
        raise ValueError("y_true and y_pred must have the same shape.")
    if not 0.0 <= low_tail_q <= 1.0 or not 0.0 <= high_tail_q <= 1.0:
        raise ValueError("tail quantiles must be within [0, 1].")
    if low_tail_q > high_tail_q:
        raise ValueError("low_tail_q cannot exceed high_tail_q.")

    error = pred - true
    low_threshold = float(np.quantile(true, low_tail_q))
    high_threshold = float(np.quantile(true, high_tail_q))
    bins = make_target_bins(true, n_bins=n_bins)

    metrics: dict[str, Any] = {
        "n": int(len(true)),
        "mae": float(np.mean(np.abs(error))),
        "bias": float(np.mean(error)),
        "low_tail_q": float(low_tail_q),
        "low_tail_threshold": low_threshold,
        "high_tail_q": float(high_tail_q),
        "high_tail_threshold": high_threshold,
    }
    metrics.update(_subset_error_metrics(true, pred, true < 0.0, "negative"))
    low_mask = true <= low_threshold
    high_mask = true >= high_threshold
    metrics.update(_subset_error_metrics(true, pred, low_mask, "low_tail"))
    metrics.update(_subset_error_metrics(true, pred, high_mask, "high_tail"))
    metrics.update(_subset_error_metrics(true, pred, low_mask | high_mask, "tail"))

    bin_rows: list[dict[str, float | int]] = []
    for bin_id in sorted(np.unique(bins)):
        mask = bins == bin_id
        err = error[mask]
        bin_rows.append(
            {
                "bin": int(bin_id),
                "count": int(mask.sum()),
                "target_min": float(true[mask].min()),
                "target_max": float(true[mask].max()),
                "target_mean": float(true[mask].mean()),
                "mae": float(np.mean(np.abs(err))),
                "bias": float(np.mean(err)),
            }
        )
    metrics["target_bins"] = bin_rows
    return metrics
