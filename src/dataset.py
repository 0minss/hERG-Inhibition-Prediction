from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd


META_COLUMNS = {"id", "smiles", "hERG_inhibition"}
DEFAULT_DATA_ROOT = Path("/content/drive/MyDrive")
RDKIT_COUNT_FLAG_COLUMNS = (
    "NumAliphaticCarbocycles",
    "NumAliphaticHeterocycles",
    "NumAliphaticRings",
    "NumAromaticCarbocycles",
    "NumAromaticHeterocycles",
    "NumAromaticRings",
    "NumHeteroatoms",
    "NumRotatableBonds",
    "NumSaturatedCarbocycles",
    "NumSaturatedHeterocycles",
    "NumSaturatedRings",
    "RingCount",
)

_FEATURE_ALIASES = {
    "smiles": "smiles_meta",
    "smiles_meta": "smiles_meta",
    "raw": "smiles_meta",
    "all": "all",
    "all_feature": "all",
    "all_features": "all",
    "rdkit": "rdkit",
    "rdkit_descriptor": "rdkit",
    "rdkit_descriptors": "rdkit",
    "descriptor": "rdkit",
    "descriptors": "rdkit",
    "rdkit_fragment": "rdkit_fragment",
    "rdkit_fragments": "rdkit_fragment",
    "rdkit_fragment_fr": "rdkit_fragment",
    "rdkit_fragment_enriched": "rdkit_fragment_enriched",
    "rdkit_fragments_enriched": "rdkit_fragment_enriched",
    "rdkit_vsa": "rdkit_vsa",
    "rdkit_physchem": "rdkit_physchem",
    "rdkit_global_physchem_count": "rdkit_physchem",
    "rdkit_topology": "rdkit_topology",
    "rdkit_topology_connectivity": "rdkit_topology",
    "rdkit_estate": "rdkit_estate",
    "rdkit_autocorr": "rdkit_autocorr",
    "rdkit_fingerprint_like_autocorr": "rdkit_autocorr",
    "rdkit_other": "rdkit_other",
    "rdkit_core_no_fragment": "rdkit_core_no_fragment",
    "rdkit_pathology_safe": "rdkit_pathology_safe",
    "morgan": "morgan",
    "fingerprint": "morgan",
    "fingerprints": "morgan",
    "rdkit_fingerprint": "morgan",
    "rdkit_fingerprints": "morgan",
    "chemberta": "chemberta",
    "chemberta_feature": "chemberta",
    "chemberta_features": "chemberta",
}

_FEATURE_FILES = {
    "smiles_meta": ("train/train.csv", "test/test.csv"),
    "all": ("train/train_all_feature.csv", "test/test_all_feature.csv"),
    "rdkit": ("train/train_rdkit_descriptor.csv", "test/test_rdkit_descriptor.csv"),
    "rdkit_fragment": ("train/train_rdkit_descriptor.csv", "test/test_rdkit_descriptor.csv"),
    "rdkit_fragment_enriched": ("train/train_rdkit_descriptor.csv", "test/test_rdkit_descriptor.csv"),
    "rdkit_vsa": ("train/train_rdkit_descriptor.csv", "test/test_rdkit_descriptor.csv"),
    "rdkit_physchem": ("train/train_rdkit_descriptor.csv", "test/test_rdkit_descriptor.csv"),
    "rdkit_topology": ("train/train_rdkit_descriptor.csv", "test/test_rdkit_descriptor.csv"),
    "rdkit_estate": ("train/train_rdkit_descriptor.csv", "test/test_rdkit_descriptor.csv"),
    "rdkit_autocorr": ("train/train_rdkit_descriptor.csv", "test/test_rdkit_descriptor.csv"),
    "rdkit_other": ("train/train_rdkit_descriptor.csv", "test/test_rdkit_descriptor.csv"),
    "rdkit_core_no_fragment": ("train/train_rdkit_descriptor.csv", "test/test_rdkit_descriptor.csv"),
    "rdkit_pathology_safe": ("train/train_rdkit_descriptor.csv", "test/test_rdkit_descriptor.csv"),
    "morgan": ("train/train_rdkit_fingerprint.csv", "test/test_rdkit_fingerprint.csv"),
    "chemberta": ("train/train_chemberta_feature.csv", "test/test_chemberta_feature.csv"),
}

RDKIT_GLOBAL_PHYSCHEM_COLUMNS = {
    "qed",
    "SPS",
    "MolWt",
    "HeavyAtomMolWt",
    "ExactMolWt",
    "NumValenceElectrons",
    "NumRadicalElectrons",
    "MaxPartialCharge",
    "MinPartialCharge",
    "MaxAbsPartialCharge",
    "MinAbsPartialCharge",
    "LabuteASA",
    "TPSA",
    "FractionCSP3",
    "HeavyAtomCount",
    "NHOHCount",
    "NOCount",
    "NumAliphaticCarbocycles",
    "NumAliphaticHeterocycles",
    "NumAliphaticRings",
    "NumAromaticCarbocycles",
    "NumAromaticHeterocycles",
    "NumAromaticRings",
    "NumHAcceptors",
    "NumHDonors",
    "NumHeteroatoms",
    "NumRotatableBonds",
    "NumSaturatedCarbocycles",
    "NumSaturatedHeterocycles",
    "NumSaturatedRings",
    "RingCount",
    "MolLogP",
    "MolMR",
}

RDKIT_TOPOLOGY_COLUMNS = {
    "AvgIpc",
    "BalabanJ",
    "BertzCT",
    "Chi0",
    "Chi0n",
    "Chi0v",
    "Chi1",
    "Chi1n",
    "Chi1v",
    "Chi2n",
    "Chi2v",
    "Chi3n",
    "Chi3v",
    "Chi4n",
    "Chi4v",
    "HallKierAlpha",
    "Ipc",
    "Ipc_log1p",
    "Kappa1",
    "Kappa2",
    "Kappa3",
}

RDKIT_ESTATE_INDEX_COLUMNS = {
    "MaxAbsEStateIndex",
    "MaxEStateIndex",
    "MinAbsEStateIndex",
    "MinEStateIndex",
}

RDKIT_SIGNAL_FRAGMENT_COLUMNS = (
    "fr_HOCCN",
    "fr_piperzine",
    "fr_guanido",
    "fr_Ndealkylation2",
    "fr_nitro_arom_nonortho",
    "fr_piperdine",
    "fr_Al_COO",
    "fr_COO",
    "fr_COO2",
    "fr_lactam",
    "fr_Ar_COO",
)

RDKIT_BASIC_FRAGMENT_COLUMNS = (
    "fr_piperzine",
    "fr_piperdine",
    "fr_morpholine",
    "fr_pyridine",
    "fr_imidazole",
    "fr_NH0",
    "fr_NH1",
    "fr_NH2",
    "fr_Ar_N",
)

RDKIT_ACID_ESTER_FRAGMENT_COLUMNS = (
    "fr_Al_COO",
    "fr_Ar_COO",
    "fr_COO",
    "fr_COO2",
    "fr_ester",
    "fr_lactone",
    "fr_lactam",
)

RDKIT_HALOGEN_AROMATIC_FRAGMENT_COLUMNS = (
    "fr_halogen",
    "fr_alkyl_halide",
    "fr_benzene",
    "fr_Ar_N",
    "fr_Ar_NH",
    "fr_aniline",
)


@dataclass(frozen=True)
class DatasetPaths:
    root: Path
    train: Path
    test: Path
    sample_submission: Path


@dataclass(frozen=True)
class LoadedFrames:
    train: pd.DataFrame
    test: pd.DataFrame
    sample_submission: pd.DataFrame
    paths: DatasetPaths


def read_csv(path: str | Path, nrows: int | None = None) -> pd.DataFrame:
    return pd.read_csv(path, nrows=nrows, low_memory=False)


def _data_cfg(cfg: dict[str, Any]) -> dict[str, Any]:
    paths = cfg.get("paths", {})
    data = cfg.get("data", {})
    merged: dict[str, Any] = {}
    if isinstance(paths, dict):
        merged.update(paths)
    if isinstance(data, dict):
        merged.update(data)
    return merged


def _cfg_with_feature_mode(cfg: dict[str, Any], feature_mode: str | None) -> dict[str, Any]:
    if feature_mode is None:
        return cfg
    updated = dict(cfg)
    data = dict(_data_cfg(cfg))
    data["feature_mode"] = feature_mode
    updated["data"] = data
    return updated


def normalize_feature_mode(mode: str | None) -> str:
    key = str(mode or "all").strip().lower().replace("-", "_")
    try:
        return _FEATURE_ALIASES[key]
    except KeyError as exc:
        valid = ", ".join(sorted(_FEATURE_FILES))
        raise ValueError(f"Unknown feature_mode: {mode!r}. Expected one of: {valid}") from exc


def _is_smiles_meta_column(col: str) -> bool:
    return col.startswith("smiles_")


def _is_rdkit_vsa_column(col: str) -> bool:
    return col.startswith(("PEOE_VSA", "SMR_VSA", "SlogP_VSA", "EState_VSA"))


def _is_rdkit_vsa_estate_column(col: str) -> bool:
    return col.startswith("VSA_EState")


def _is_rdkit_autocorr_column(col: str) -> bool:
    return col.startswith("BCUT2D_") or col.startswith("FpDensityMorgan")


def _is_rdkit_descriptor_column(col: str) -> bool:
    return (
        col not in META_COLUMNS
        and not col.startswith("chemberta_")
        and not col.startswith("morgan_r2_bit_")
        and not _is_smiles_meta_column(col)
    )


def _rdkit_core_columns(cols: list[str]) -> list[str]:
    return [c for c in cols if _is_rdkit_descriptor_column(c)]


def _rdkit_family_columns(cols: list[str], mode: str) -> list[str]:
    rdkit_cols = _rdkit_core_columns(cols)
    if mode == "rdkit_fragment":
        return [c for c in rdkit_cols if c.startswith("fr_") and not c.endswith("_present")]
    if mode == "rdkit_fragment_enriched":
        return [
            c
            for c in rdkit_cols
            if c.startswith("fr_") or c.endswith("_present")
        ]
    if mode == "rdkit_vsa":
        return [c for c in rdkit_cols if _is_rdkit_vsa_column(c)]
    if mode == "rdkit_physchem":
        return [c for c in rdkit_cols if c in RDKIT_GLOBAL_PHYSCHEM_COLUMNS]
    if mode == "rdkit_topology":
        return [c for c in rdkit_cols if c in RDKIT_TOPOLOGY_COLUMNS]
    if mode == "rdkit_estate":
        return [
            c
            for c in rdkit_cols
            if c in RDKIT_ESTATE_INDEX_COLUMNS or c.startswith("EState_VSA")
        ]
    if mode == "rdkit_autocorr":
        return [c for c in rdkit_cols if _is_rdkit_autocorr_column(c)]
    if mode == "rdkit_other":
        used = set()
        for family_mode in ("rdkit_fragment", "rdkit_vsa", "rdkit_physchem", "rdkit_topology", "rdkit_estate", "rdkit_autocorr"):
            used.update(_rdkit_family_columns(cols, family_mode))
        return [c for c in rdkit_cols if c not in used]
    if mode == "rdkit_core_no_fragment":
        return [c for c in rdkit_cols if not c.startswith("fr_")]
    if mode == "rdkit_pathology_safe":
        out = [c for c in rdkit_cols if c != "Ipc" and not c.startswith("fr_")]
        if "Ipc_log1p" in rdkit_cols and "Ipc_log1p" not in out:
            out.append("Ipc_log1p")
        return out
    raise ValueError(f"Unsupported RDKit family mode: {mode}")


def resolve_data_root(
    cfg: dict[str, Any],
    data_root: str | Path | None = None,
    *,
    cli_data_root: str | Path | None = None,
) -> Path:
    override = cli_data_root if cli_data_root is not None else data_root
    configured = _data_cfg(cfg).get("data_root", cfg.get("data_root"))
    root = override if override is not None else configured
    return Path(root if root is not None else DEFAULT_DATA_ROOT).expanduser()


def _resolve_under_root(root: Path, value: str | Path) -> Path:
    path = Path(value).expanduser()
    if path.is_absolute():
        return path
    return root / path


def first_existing_path(root: Path, primary: str | Path, alternatives: list[str]) -> Path:
    candidates = [_resolve_under_root(root, primary)] + [_resolve_under_root(root, item) for item in alternatives]
    for candidate in candidates:
        if candidate.exists():
            return candidate
    return candidates[0]


def _configured_path(data: dict[str, Any], names: tuple[str, ...]) -> str | Path | None:
    for name in names:
        value = data.get(name)
        if value:
            return value
    return None


def dataset_paths(
    cfg: dict[str, Any],
    data_root: str | Path | None = None,
    *,
    cli_data_root: str | Path | None = None,
    feature_mode: str | None = None,
) -> DatasetPaths:
    data = _data_cfg(cfg)
    mode = normalize_feature_mode(feature_mode or data.get("feature_mode", "all"))
    train_default, test_default = _FEATURE_FILES[mode]
    root = resolve_data_root(cfg, data_root, cli_data_root=cli_data_root)
    configured_mode = normalize_feature_mode(data.get("feature_mode", "all"))
    explicit_different_mode = feature_mode is not None and mode != configured_mode

    train_value = train_default if explicit_different_mode else (_configured_path(data, ("train_path", "train_csv", "train_file")) or train_default)
    test_value = test_default if explicit_different_mode else (_configured_path(data, ("test_path", "test_csv", "test_file")) or test_default)
    sample_value = (
        _configured_path(
            data,
            ("sample_submission_path", "sample_submission_csv", "sample_submission", "submission_template"),
        )
        or "sample_submission.csv"
    )
    train_alternatives = [
        train_default,
        Path(train_default).name,
        "train_all_feature.csv",
        "train/train_all_feature.csv",
        "train_all_features.csv",
        "train/train_all_features.csv",
    ]
    test_alternatives = [
        test_default,
        Path(test_default).name,
        "test_all_features.csv",
        "test/test_all_features.csv",
        "test_all_feature.csv",
        "test/test_all_feature.csv",
    ]
    sample_alternatives = ["sample_submission.csv", "test/sample_submission.csv", "test_data/sample_submission.csv"]

    return DatasetPaths(
        root=root,
        train=first_existing_path(root, train_value, train_alternatives),
        test=first_existing_path(root, test_value, test_alternatives),
        sample_submission=first_existing_path(root, sample_value, sample_alternatives),
    )


def meta_columns(cfg: dict[str, Any] | None = None) -> set[str]:
    cols = set(META_COLUMNS)
    project = (cfg or {}).get("project", {})
    if isinstance(project, dict):
        cols.update(
            str(project.get(key))
            for key in ("id_column", "smiles_column", "target")
            if project.get(key)
        )
    return cols


def feature_columns(df: pd.DataFrame, cfg: dict[str, Any]) -> list[str]:
    mode = normalize_feature_mode(_data_cfg(cfg).get("feature_mode", "all"))
    cols = [c for c in df.columns if c not in meta_columns(cfg)]
    rdkit_cfg = _data_cfg(cfg).get("rdkit_descriptor_features", {})
    if isinstance(rdkit_cfg, dict) and rdkit_cfg.get("drop_raw_ipc", False):
        cols = [c for c in cols if c != "Ipc"]
    if mode == "smiles_meta":
        return [c for c in cols if c.startswith("smiles_")]
    if mode == "all":
        return cols
    if mode == "chemberta":
        return [c for c in cols if c.startswith("chemberta_")]
    if mode == "morgan":
        return [c for c in cols if c.startswith("morgan_r2_bit_")]
    if mode == "rdkit":
        return [
            c
            for c in cols
            if not c.startswith("chemberta_")
            and not c.startswith("morgan_r2_bit_")
        ]
    if mode.startswith("rdkit_"):
        return _rdkit_family_columns(cols, mode)
    raise ValueError(f"Unknown feature_mode: {mode}")


def add_smiles_meta_features(df: pd.DataFrame, cfg: dict[str, Any]) -> pd.DataFrame:
    feature_cfg = cfg.get("data", {}).get("smiles_meta_features", {})
    if not feature_cfg.get("enabled", False):
        return df
    smiles_col = cfg["project"]["smiles_column"]
    if smiles_col not in df.columns:
        return df
    smiles = df[smiles_col].astype(str)
    out = df.copy()
    out["smiles_len"] = smiles.str.len().astype(np.float32)
    out["smiles_upper_c"] = smiles.str.count("C").astype(np.float32)
    out["smiles_aromatic_c"] = smiles.str.count("c").astype(np.float32)
    out["smiles_n"] = (smiles.str.count("N") + smiles.str.count("n")).astype(np.float32)
    out["smiles_o"] = (smiles.str.count("O") + smiles.str.count("o")).astype(np.float32)
    out["smiles_s"] = (smiles.str.count("S") + smiles.str.count("s")).astype(np.float32)
    out["smiles_f"] = smiles.str.count("F").astype(np.float32)
    out["smiles_cl"] = smiles.str.count("Cl").astype(np.float32)
    out["smiles_br"] = smiles.str.count("Br").astype(np.float32)
    out["smiles_i"] = smiles.str.count("I").astype(np.float32)
    out["smiles_p"] = smiles.str.count("P").astype(np.float32)
    out["smiles_ring_digits"] = smiles.str.count(r"[0-9]").astype(np.float32)
    out["smiles_branch_open"] = smiles.str.count(r"\(").astype(np.float32)
    out["smiles_branch_close"] = smiles.str.count(r"\)").astype(np.float32)
    out["smiles_bracket"] = smiles.str.count(r"\[").astype(np.float32)
    out["smiles_double_bond"] = smiles.str.count("=").astype(np.float32)
    out["smiles_triple_bond"] = smiles.str.count("#").astype(np.float32)
    out["smiles_chiral"] = smiles.str.count("@").astype(np.float32)
    out["smiles_positive"] = smiles.str.count(r"\+").astype(np.float32)
    out["smiles_negative"] = smiles.str.count("-").astype(np.float32)
    return out


def add_rdkit_descriptor_features(df: pd.DataFrame, cfg: dict[str, Any]) -> pd.DataFrame:
    feature_cfg = _data_cfg(cfg).get("rdkit_descriptor_features", {})
    if not isinstance(feature_cfg, dict) or not feature_cfg:
        return df
    mode = normalize_feature_mode(_data_cfg(cfg).get("feature_mode", "all"))
    enabled_modes = feature_cfg.get("enabled_modes")
    if enabled_modes is not None:
        enabled = {normalize_feature_mode(item) for item in enabled_modes}
        if mode not in enabled:
            return df
    has_rdkit = any(
        col in df.columns
        for col in ("MolWt", "MolLogP", "TPSA", "Ipc", "NumAromaticRings", "fr_NH0")
    )
    if not has_rdkit:
        return df

    out = df.copy()
    if feature_cfg.get("add_ipc_log1p", False) and "Ipc" in out.columns:
        ipc = pd.to_numeric(out["Ipc"], errors="coerce").to_numpy(dtype=np.float64, copy=False)
        ipc = np.nan_to_num(ipc, nan=0.0, posinf=0.0, neginf=0.0)
        ipc_pos = np.clip(ipc, 0.0, None)
        out["Ipc_log1p"] = np.log1p(ipc_pos).astype(np.float32)
        out["Ipc_log1p_clip1e12"] = np.log1p(np.clip(ipc_pos, 0.0, 1.0e12)).astype(np.float32)
        out["Ipc_log_gt20"] = (np.log1p(ipc_pos) > 20.0).astype(np.float32)
        out["Ipc_log_gt25"] = (np.log1p(ipc_pos) > 25.0).astype(np.float32)
        if "AvgIpc" in out.columns:
            avg_ipc = pd.to_numeric(out["AvgIpc"], errors="coerce").to_numpy(dtype=np.float64, copy=False)
            avg_ipc = np.nan_to_num(avg_ipc, nan=0.0, posinf=0.0, neginf=0.0)
            out["Ipc_log1p_per_AvgIpc"] = (
                np.log1p(ipc_pos) / np.clip(np.abs(avg_ipc), 1.0e-6, None)
            ).astype(np.float32)

    if feature_cfg.get("add_count_presence_flags", False):
        flag_sources = [
            col
            for col in out.columns
            if col.startswith("fr_") or col in RDKIT_COUNT_FLAG_COLUMNS
        ]
        flags = {}
        for col in flag_sources:
            values = pd.to_numeric(out[col], errors="coerce").fillna(0.0)
            flags[f"{col}_present"] = (values > 0).astype(np.float32)
        if flags:
            out = pd.concat([out, pd.DataFrame(flags, index=out.index)], axis=1)

    if feature_cfg.get("add_rdkit_family_aggregates", False):
        derived: dict[str, np.ndarray] = {}

        def numeric_existing(columns: list[str] | tuple[str, ...]) -> pd.DataFrame:
            existing = [col for col in columns if col in out.columns]
            if not existing:
                return pd.DataFrame(index=out.index)
            return out.loc[:, existing].apply(pd.to_numeric, errors="coerce").fillna(0.0)

        def prefixed(prefixes: str | tuple[str, ...]) -> list[str]:
            return [col for col in out.columns if col.startswith(prefixes) and not col.endswith("_present")]

        def add_group_stats(name: str, columns: list[str] | tuple[str, ...]) -> None:
            values = numeric_existing(columns)
            if values.empty:
                return
            arr = values.to_numpy(dtype=np.float32, copy=False)
            derived[f"{name}_sum"] = arr.sum(axis=1).astype(np.float32)
            derived[f"{name}_nonzero"] = (arr > 0).sum(axis=1).astype(np.float32)
            derived[f"{name}_max"] = arr.max(axis=1).astype(np.float32)

        fragment_cols = prefixed("fr_")
        add_group_stats("rdkit_fr", fragment_cols)
        add_group_stats("rdkit_signal_fr", RDKIT_SIGNAL_FRAGMENT_COLUMNS)
        add_group_stats("rdkit_basic_fr", RDKIT_BASIC_FRAGMENT_COLUMNS)
        add_group_stats("rdkit_acid_ester_fr", RDKIT_ACID_ESTER_FRAGMENT_COLUMNS)
        add_group_stats("rdkit_halogen_aromatic_fr", RDKIT_HALOGEN_AROMATIC_FRAGMENT_COLUMNS)
        add_group_stats("rdkit_peoe_vsa", prefixed("PEOE_VSA"))
        add_group_stats("rdkit_smr_vsa", prefixed("SMR_VSA"))
        add_group_stats("rdkit_slogp_vsa", prefixed("SlogP_VSA"))
        add_group_stats("rdkit_estate_vsa", prefixed("EState_VSA"))
        add_group_stats("rdkit_vsa_estate", prefixed("VSA_EState"))
        add_group_stats("rdkit_bcut", prefixed("BCUT2D_"))
        add_group_stats("rdkit_chi", [col for col in out.columns if col.startswith("Chi")])

        if "rdkit_fr_sum" in derived:
            derived["rdkit_fr_log1p_sum"] = np.log1p(np.clip(derived["rdkit_fr_sum"], 0.0, None)).astype(np.float32)
        if "MolWt" in out.columns and "TPSA" in out.columns:
            molwt = pd.to_numeric(out["MolWt"], errors="coerce").fillna(0.0).to_numpy(dtype=np.float32)
            tpsa = pd.to_numeric(out["TPSA"], errors="coerce").fillna(0.0).to_numpy(dtype=np.float32)
            derived["rdkit_tpsa_per_molwt"] = (tpsa / np.clip(molwt, 1.0e-6, None)).astype(np.float32)
        if "MolLogP" in out.columns and "TPSA" in out.columns:
            logp = pd.to_numeric(out["MolLogP"], errors="coerce").fillna(0.0).to_numpy(dtype=np.float32)
            tpsa = pd.to_numeric(out["TPSA"], errors="coerce").fillna(0.0).to_numpy(dtype=np.float32)
            derived["rdkit_logp_minus_tpsa_100"] = (logp - tpsa / 100.0).astype(np.float32)
        if "NumAromaticRings" in out.columns and "RingCount" in out.columns:
            aromatic = pd.to_numeric(out["NumAromaticRings"], errors="coerce").fillna(0.0).to_numpy(dtype=np.float32)
            rings = pd.to_numeric(out["RingCount"], errors="coerce").fillna(0.0).to_numpy(dtype=np.float32)
            derived["rdkit_aromatic_ring_ratio"] = (aromatic / np.clip(rings, 1.0, None)).astype(np.float32)

        if derived:
            out = pd.concat([out, pd.DataFrame(derived, index=out.index)], axis=1)

    return out


def add_eda_features(df: pd.DataFrame, cfg: dict[str, Any]) -> pd.DataFrame:
    df = add_smiles_meta_features(df, cfg)
    df = add_rdkit_descriptor_features(df, cfg)
    return df


def convert_feature_columns_to_float32(
    df: pd.DataFrame,
    columns: list[str],
    target_column: str | None = None,
) -> pd.DataFrame:
    missing = [c for c in columns if c not in df.columns]
    if missing:
        raise ValueError(f"Input data is missing {len(missing)} feature columns, first missing: {missing[:5]}")
    if columns:
        df.loc[:, columns] = df.loc[:, columns].apply(pd.to_numeric, errors="raise").astype(np.float32, copy=False)
    if target_column and target_column in df.columns:
        df.loc[:, target_column] = pd.to_numeric(df[target_column], errors="raise").astype(np.float32, copy=False)
    return df


def load_train_frame(
    cfg: dict[str, Any],
    data_root: str | Path | None = None,
    *,
    cli_data_root: str | Path | None = None,
    nrows: int | None = None,
    feature_mode: str | None = None,
    convert_float32: bool = True,
) -> pd.DataFrame:
    effective_cfg = _cfg_with_feature_mode(cfg, feature_mode)
    paths = dataset_paths(effective_cfg, data_root, cli_data_root=cli_data_root)
    df = read_csv(paths.train, nrows=nrows)
    validate_train_frame(df, effective_cfg)
    df = add_eda_features(df, effective_cfg)
    if convert_float32:
        convert_feature_columns_to_float32(df, feature_columns(df, effective_cfg), effective_cfg["project"]["target"])
    return df


def load_test_frame(
    cfg: dict[str, Any],
    data_root: str | Path | None = None,
    *,
    cli_data_root: str | Path | None = None,
    nrows: int | None = None,
    sample_nrows: int | None = None,
    feature_mode: str | None = None,
    convert_float32: bool = True,
    allow_sample_subset: bool = True,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    effective_cfg = _cfg_with_feature_mode(cfg, feature_mode)
    paths = dataset_paths(effective_cfg, data_root, cli_data_root=cli_data_root)
    df = read_csv(paths.test, nrows=nrows)
    sample = read_csv(paths.sample_submission, nrows=sample_nrows)
    validate_test_frame(df, sample, effective_cfg, allow_sample_subset=allow_sample_subset)
    sample = align_sample_submission(sample, df, effective_cfg)
    df = add_eda_features(df, effective_cfg)
    if convert_float32:
        convert_feature_columns_to_float32(df, feature_columns(df, effective_cfg))
    return df, sample


def load_frames(
    cfg: dict[str, Any],
    data_root: str | Path | None = None,
    *,
    cli_data_root: str | Path | None = None,
    nrows: int | None = None,
    train_nrows: int | None = None,
    test_nrows: int | None = None,
    sample_nrows: int | None = None,
    feature_mode: str | None = None,
    convert_float32: bool = True,
) -> LoadedFrames:
    effective_cfg = _cfg_with_feature_mode(cfg, feature_mode)
    paths = dataset_paths(effective_cfg, data_root, cli_data_root=cli_data_root)
    train = read_csv(paths.train, nrows=train_nrows if train_nrows is not None else nrows)
    test = read_csv(paths.test, nrows=test_nrows if test_nrows is not None else nrows)
    sample = read_csv(paths.sample_submission, nrows=sample_nrows)
    validate_train_frame(train, effective_cfg)
    validate_test_frame(test, sample, effective_cfg, allow_sample_subset=True)
    sample = align_sample_submission(sample, test, effective_cfg)
    train = add_eda_features(train, effective_cfg)
    test = add_eda_features(test, effective_cfg)
    if convert_float32:
        convert_feature_columns_to_float32(train, feature_columns(train, effective_cfg), effective_cfg["project"]["target"])
        convert_feature_columns_to_float32(test, feature_columns(test, effective_cfg))
    return LoadedFrames(train=train, test=test, sample_submission=sample, paths=paths)


def clean_feature_columns(
    df: pd.DataFrame,
    columns: list[str],
    drop_constant: bool = True,
    min_morgan_count: int = 0,
) -> list[str]:
    selected: list[str] = []
    for col in columns:
        s = df[col]
        if not np.isfinite(s.to_numpy(dtype=np.float64, copy=False)).all():
            continue
        if drop_constant and s.nunique(dropna=False) <= 1:
            continue
        if min_morgan_count > 0 and col.startswith("morgan_r2_bit_"):
            count = int(s.sum())
            if count < min_morgan_count:
                continue
        selected.append(col)
    return selected


def dataframe_to_xy(
    df: pd.DataFrame,
    columns: list[str],
    target_column: str,
) -> tuple[np.ndarray, np.ndarray]:
    x = df.loc[:, columns].to_numpy(dtype=np.float32, copy=False)
    y = df[target_column].to_numpy(dtype=np.float32, copy=False)
    return x, y


def dataframe_to_x(df: pd.DataFrame, columns: list[str]) -> np.ndarray:
    missing = [c for c in columns if c not in df.columns]
    if missing:
        raise ValueError(f"Input data is missing {len(missing)} model columns, first missing: {missing[:5]}")
    return df.loc[:, columns].to_numpy(dtype=np.float32, copy=False)


def validate_train_frame(df: pd.DataFrame, cfg: dict[str, Any]) -> None:
    required = [cfg["project"]["id_column"], cfg["project"]["smiles_column"], cfg["project"]["target"]]
    missing = [c for c in required if c not in df.columns]
    if missing:
        raise ValueError(f"Training data is missing required columns: {missing}")
    if not df[cfg["project"]["id_column"]].is_unique:
        raise ValueError("Training IDs are not unique.")


def validate_test_frame(
    df: pd.DataFrame,
    sample: pd.DataFrame,
    cfg: dict[str, Any],
    *,
    allow_sample_subset: bool = True,
) -> None:
    id_col = cfg["project"]["id_column"]
    required = [id_col, cfg["project"]["smiles_column"]]
    missing = [c for c in required if c not in df.columns]
    if missing:
        raise ValueError(f"Test data is missing required columns: {missing}")
    if id_col not in sample.columns:
        raise ValueError(f"Sample submission is missing required ID column: {id_col}")
    if not df[id_col].is_unique:
        raise ValueError("Test IDs are not unique.")
    if not sample[id_col].is_unique:
        raise ValueError("Sample submission IDs are not unique.")
    sample_ids = sample[id_col].astype(str).tolist()
    test_ids = df[id_col].astype(str).tolist()
    if sample_ids == test_ids:
        return
    if allow_sample_subset:
        if len(sample_ids) >= len(test_ids) and sample_ids[: len(test_ids)] == test_ids:
            return
        if len(sample_ids) <= len(test_ids) and test_ids[: len(sample_ids)] == sample_ids:
            return
    raise ValueError(
        "Sample submission IDs do not match test IDs in order "
        f"(test rows={len(test_ids)}, sample rows={len(sample_ids)})."
    )


def align_sample_submission(sample: pd.DataFrame, test: pd.DataFrame, cfg: dict[str, Any]) -> pd.DataFrame:
    id_col = cfg["project"]["id_column"]
    sample_ids = sample[id_col].astype(str).tolist()
    test_ids = test[id_col].astype(str).tolist()
    if len(sample_ids) > len(test_ids) and sample_ids[: len(test_ids)] == test_ids:
        return sample.iloc[: len(test_ids)].copy()
    return sample.copy()


def make_submission(ids: pd.Series, preds: np.ndarray, target_column: str) -> pd.DataFrame:
    if len(ids) != len(preds):
        raise ValueError(f"Prediction count ({len(preds)}) does not match ID count ({len(ids)}).")
    out = pd.DataFrame({"id": ids.astype(str).to_numpy(), target_column: preds.astype(float)})
    if out[target_column].isna().any() or not np.isfinite(out[target_column].to_numpy()).all():
        raise ValueError("Predictions contain NaN or infinite values.")
    return out
