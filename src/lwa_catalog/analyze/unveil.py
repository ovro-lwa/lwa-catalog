"""UNVEIL (UNIONS–VLASS Epoch 2) optical-ID cross-match against LWA metacatalogs.

Zhong et al. 2025, ApJS 281, 22. Matching is a sky bridge from LWA rows that
already have a unique VLASS attach (CIRADA Epoch 1) onto UNVEIL VLASS2
positions — not a ``Component_name`` join across epochs. Association
``ref_ra``/``ref_dec`` store the UNIONS optical host; ``class_primary`` is
derived from the paper §IV RLAGN cuts.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Literal

import numpy as np
import pandas as pd

from lwa_catalog.analyze.crossmatch_radius import (
    LWA_CROSSMATCH_RADIUS_BEAM,
    UNVEIL_REFERENCE_RADIUS_LOCALIZATION,
    CrossmatchRadiusSpec,
    apply_match_radius,
    catalog_match_frame,
)
from lwa_catalog.constants import (
    UNVEIL_DEFAULT_PATH,
    UNVEIL_RADIO_LOUD_R_OBS_THRESH,
    UNVEIL_RLAGN_LUMINOSITY_1P4_THRESH,
)
from lwa_catalog.create.merge import associate_catalogs

UnveilTarget = Literal["metacatalog"]

# Zenodo CSV uses survey-suffixed names; normalize to match / association cols.
UNVEIL_CSV_COLUMN_MAP: dict[str, str] = {
    "Component_name_vlass": "Component_name_vlass",
    "RA_vlass": "RA",
    "DEC_vlass": "DEC",
    "E_RA_vlass": "E_RA",
    "E_DEC_vlass": "E_DEC",
    "ALPHA_J2000_unions": "ALPHA_J2000_unions",
    "DELTA_J2000_unions": "DELTA_J2000_unions",
    "flag_z_photo": "flag_z_photo",
    "luminosity_1p4": "luminosity_1p4",
    "r_obs": "r_obs",
    "z_ref": "z_ref",
    "extended": "extended",
    "sep_guc_vlass": "sep_guc_vlass",
}

UNVEIL_LOAD_COLUMNS: tuple[str, ...] = (
    "RA",
    "DEC",
    "E_RA",
    "E_DEC",
    "Component_name_vlass",
    "ALPHA_J2000_unions",
    "DELTA_J2000_unions",
    "flag_z_photo",
    "luminosity_1p4",
    "r_obs",
    "z_ref",
    "extended",
    "sep_guc_vlass",
    "class_primary",
)


@dataclass(frozen=True)
class UnveilMatchConfig:
    """Configuration for :func:`match_catalog_to_unveil`."""

    catalog_path: Path = UNVEIL_DEFAULT_PATH
    target: UnveilTarget = "metacatalog"
    lwa_radius: CrossmatchRadiusSpec = LWA_CROSSMATCH_RADIUS_BEAM
    reference_radius: CrossmatchRadiusSpec = UNVEIL_REFERENCE_RADIUS_LOCALIZATION
    # When True (default), keep only LWA rows with unique unconfused VLASS attach.
    require_unique_vlass: bool = True
    # Prefer Parquet beside the CSV when present / writable.
    use_parquet_cache: bool = True


@dataclass
class UnveilMatchResult:
    """UNVEIL cross-match metrics and per-row flags."""

    summary: dict[str, float | int]
    meta_flags: pd.DataFrame
    unveil_flags: pd.DataFrame
    unveil_footprint: pd.DataFrame
    warnings: list[str] = field(default_factory=list)


def unveil_parquet_cache_path(csv_path: Path | str) -> Path:
    """Return the sidecar Parquet path for a UNVEIL CSV."""
    path = Path(csv_path)
    return path.with_suffix(".parquet")


def derive_unveil_class_primary(
    flag_z_photo: object,
    luminosity_1p4: object,
    r_obs: object,
    *,
    luminosity_thresh: float = UNVEIL_RLAGN_LUMINOSITY_1P4_THRESH,
    r_obs_thresh: float = UNVEIL_RADIO_LOUD_R_OBS_THRESH,
) -> str:
    """Map Zhong et al. §IV RLAGN cuts to ``agn`` / ``galaxy``.

    Valid UNIONS photo-z (``flag_z_photo`` in ``{0, 1}``): RLAGN when
    ``luminosity_1p4 > 10^24`` W Hz^-1. Otherwise use radio loudness
    ``r_obs > 1`` (catalog stores ``log10(R)``; ``R > 10``).
    """
    flag = pd.to_numeric(flag_z_photo, errors="coerce")
    lum = pd.to_numeric(luminosity_1p4, errors="coerce")
    r_obs_val = pd.to_numeric(r_obs, errors="coerce")
    if np.isfinite(flag) and int(flag) in (0, 1):
        if np.isfinite(lum) and float(lum) > float(luminosity_thresh):
            return "agn"
        return "galaxy"
    if np.isfinite(r_obs_val) and float(r_obs_val) > float(r_obs_thresh):
        return "agn"
    return "galaxy"


def _derive_class_primary_series(df: pd.DataFrame) -> pd.Series:
    flags = pd.to_numeric(df.get("flag_z_photo"), errors="coerce")
    lums = pd.to_numeric(df.get("luminosity_1p4"), errors="coerce")
    r_obs = pd.to_numeric(df.get("r_obs"), errors="coerce")
    out = np.full(len(df), "galaxy", dtype=object)
    valid_z = flags.isin([0, 1]).to_numpy()
    out[valid_z & (lums.to_numpy(dtype=float) > UNVEIL_RLAGN_LUMINOSITY_1P4_THRESH)] = "agn"
    # Non-valid-z rows: radio-loudness fallback (log10 R > 1).
    fallback = (~valid_z) & (r_obs.to_numpy(dtype=float) > UNVEIL_RADIO_LOUD_R_OBS_THRESH)
    out[fallback] = "agn"
    return pd.Series(out, index=df.index, dtype="string")


def select_unique_vlass_lwa_rows(meta: pd.DataFrame) -> pd.DataFrame:
    """Keep LWA rows with unique unconfused VLASS photometric attach."""
    if meta is None or meta.empty:
        return meta.iloc[0:0].copy() if meta is not None else pd.DataFrame()
    if "n_assoc_VLASS" not in meta.columns or "n_confused_VLASS" not in meta.columns:
        return meta.iloc[0:0].copy()
    n_assoc = pd.to_numeric(meta["n_assoc_VLASS"], errors="coerce").fillna(0).astype(int)
    n_conf = pd.to_numeric(meta["n_confused_VLASS"], errors="coerce").fillna(0).astype(int)
    return meta.loc[(n_assoc == 1) & (n_conf == 1)].copy()


def select_unique_unveil_matches(meta_flags: pd.DataFrame) -> pd.DataFrame:
    """Return meta rows with exactly one UNVEIL match."""
    if meta_flags.empty or "n_unveil" not in meta_flags.columns:
        return meta_flags.iloc[0:0].copy()
    return meta_flags.loc[meta_flags["n_unveil"] == 1].copy()


def _finalize_unveil_frame(raw: pd.DataFrame) -> pd.DataFrame:
    """Normalize Zenodo CSV columns to match / association schema."""
    rename = {
        src: dst
        for src, dst in UNVEIL_CSV_COLUMN_MAP.items()
        if src in raw.columns and src != dst
    }
    out = raw.rename(columns=rename)

    # Already-normalized Parquet / synthetic frames may already use RA/DEC.
    if "RA" not in out.columns and "RA_vlass" in out.columns:
        out = out.rename(columns={"RA_vlass": "RA", "DEC_vlass": "DEC"})
    if "E_RA" not in out.columns and "E_RA_vlass" in out.columns:
        out = out.rename(columns={"E_RA_vlass": "E_RA", "E_DEC_vlass": "E_DEC"})

    missing = [c for c in ("RA", "DEC", "Component_name_vlass") if c not in out.columns]
    if missing:
        msg = f"UNVEIL table missing required columns: {missing}"
        raise ValueError(msg)

    for col in (
        "RA",
        "DEC",
        "E_RA",
        "E_DEC",
        "ALPHA_J2000_unions",
        "DELTA_J2000_unions",
        "flag_z_photo",
        "luminosity_1p4",
        "r_obs",
        "z_ref",
        "extended",
        "sep_guc_vlass",
    ):
        if col in out.columns:
            out[col] = pd.to_numeric(out[col], errors="coerce")

    out["Component_name_vlass"] = out["Component_name_vlass"].astype(str).str.strip()
    out["class_primary"] = _derive_class_primary_series(out)

    keep = [c for c in UNVEIL_LOAD_COLUMNS if c in out.columns]
    out = out.loc[:, keep].copy()
    ra = out["RA"].to_numpy(dtype=float)
    dec = out["DEC"].to_numpy(dtype=float)
    ok = np.isfinite(ra) & np.isfinite(dec)
    return out.loc[ok].reset_index(drop=True)


def load_unveil_catalog(
    path: Path | str | None = None,
    *,
    use_parquet_cache: bool = True,
) -> pd.DataFrame:
    """Load the UNVEIL radio-galaxy catalog (CSV or Parquet cache).

    Parameters
    ----------
    path
        Catalog path. Defaults to
        :data:`~lwa_catalog.constants.UNVEIL_DEFAULT_PATH`.
    use_parquet_cache
        When True, read ``*.parquet`` beside the CSV if present; otherwise
        write a cache after CSV load when the directory is writable.
    """
    catalog_path = Path(UNVEIL_DEFAULT_PATH if path is None else path)
    parquet_path = unveil_parquet_cache_path(catalog_path)

    if use_parquet_cache and parquet_path.is_file():
        return _finalize_unveil_frame(pd.read_parquet(parquet_path))

    if catalog_path.suffix.lower() == ".parquet":
        if not catalog_path.is_file():
            msg = f"UNVEIL catalog not found: {catalog_path}"
            raise FileNotFoundError(msg)
        return _finalize_unveil_frame(pd.read_parquet(catalog_path))

    if not catalog_path.is_file():
        # Allow calling with an explicit parquet path missing, or CSV missing
        # but parquet present under the default naming.
        if parquet_path.is_file():
            return _finalize_unveil_frame(pd.read_parquet(parquet_path))
        msg = f"UNVEIL catalog not found: {catalog_path}"
        raise FileNotFoundError(msg)

    usecols = [c for c in UNVEIL_CSV_COLUMN_MAP if True]
    # Read only columns that exist — header first.
    header = pd.read_csv(catalog_path, nrows=0).columns.tolist()
    present = [c for c in usecols if c in header]
    raw = pd.read_csv(catalog_path, usecols=present, low_memory=False)
    finalized = _finalize_unveil_frame(raw)

    if use_parquet_cache:
        try:
            # Persist the already-normalized frame for faster reloads.
            finalized.to_parquet(parquet_path, index=False)
        except OSError:
            pass

    return finalized


def _catalog_match_frame(
    catalog: pd.DataFrame,
    spec: CrossmatchRadiusSpec,
) -> pd.DataFrame:
    """Build match frame preferring cascaded ``match_RA``/``match_DEC``."""
    return catalog_match_frame(catalog, spec, prefer_match_coordinates=True)


def _empty_summary() -> dict[str, float | int]:
    return {
        "n_lwa_input": 0,
        "n_lwa_target": 0,
        "n_unveil_footprint": 0,
        "n_meta_matched": 0,
        "match_completeness": float("nan"),
        "n_meta_unique": 0,
        "unique_match_fraction": float("nan"),
        "n_unveil_matched": 0,
        "unveil_recovery": float("nan"),
        "n_unveil_oversplit": 0,
        "n_meta_multi_unveil": 0,
        "meta_unveil_hits_max": 0,
        "n_class_agn": 0,
        "n_class_galaxy": 0,
    }


def match_catalog_to_unveil(
    lwa_catalog: pd.DataFrame,
    unveil: pd.DataFrame | None = None,
    *,
    config: UnveilMatchConfig | None = None,
    lwa_match: pd.DataFrame | None = None,
) -> UnveilMatchResult:
    """Cross-match LWA rows against UNVEIL VLASS2 positions.

    By default keeps only LWA rows with ``n_assoc_VLASS == 1`` and
    ``n_confused_VLASS == 1``. Matching uses ``associate_catalogs`` with
    configured radii; sky position prefers ``match_RA``/``match_DEC``.
    """
    cfg = config or UnveilMatchConfig()
    warnings: list[str] = []

    if unveil is None:
        unveil = load_unveil_catalog(
            cfg.catalog_path, use_parquet_cache=cfg.use_parquet_cache
        )

    n_lwa_input = len(lwa_catalog)
    if cfg.require_unique_vlass:
        target = select_unique_vlass_lwa_rows(lwa_catalog)
        if target.empty and n_lwa_input > 0:
            if "n_assoc_VLASS" not in lwa_catalog.columns:
                warnings.append(
                    "require_unique_vlass=True but n_assoc_VLASS / "
                    "n_confused_VLASS missing — no LWA targets"
                )
            else:
                warnings.append(
                    "No LWA rows with unique unconfused VLASS attach "
                    f"(n_assoc_VLASS==1 & n_confused_VLASS==1); "
                    f"input rows={n_lwa_input:,}"
                )
        elif len(target) < n_lwa_input:
            warnings.append(
                f"Unique VLASS filter kept {len(target):,} / {n_lwa_input:,} LWA rows"
            )
    else:
        target = lwa_catalog

    footprint = unveil
    n_lwa_target = len(target)
    if n_lwa_target == 0:
        if not warnings:
            warnings.append("LWA target catalog is empty")
        return UnveilMatchResult(
            summary=_empty_summary() | {"n_lwa_input": n_lwa_input},
            meta_flags=pd.DataFrame(
                columns=[
                    "meta_id",
                    "RA",
                    "DEC",
                    "n_unveil",
                    "unveil_positions",
                    "matched",
                ]
            ),
            unveil_flags=pd.DataFrame(
                columns=[
                    "unveil_pos",
                    "RA",
                    "DEC",
                    "Component_name_vlass",
                    "class_primary",
                    "ALPHA_J2000_unions",
                    "DELTA_J2000_unions",
                    "n_meta",
                    "meta_ids",
                    "oversplit",
                ]
            ),
            unveil_footprint=pd.DataFrame(),
            warnings=warnings,
        )

    ref_match = apply_match_radius(footprint, cfg.reference_radius)
    if lwa_match is None:
        resolved_lwa_match = _catalog_match_frame(target, cfg.lwa_radius)
    else:
        if len(lwa_match) != len(target):
            msg = (
                f"lwa_match length {len(lwa_match)} does not match target "
                f"length {len(target)}"
            )
            raise ValueError(msg)
        resolved_lwa_match = lwa_match[["RA", "DEC", "BMAJ"]].copy()
        resolved_lwa_match.index = target.index

    n_unveil_footprint = len(footprint)

    meta_hits: dict[int, list[int]] = {}
    unveil_hits: dict[int, list[int]] = {}
    if not resolved_lwa_match.empty and not ref_match.empty:
        meta_hits, _ = associate_catalogs(resolved_lwa_match, ref_match)
        unveil_hits, _ = associate_catalogs(ref_match, resolved_lwa_match)

    index_to_match_pos = {
        idx: pos for pos, idx in enumerate(resolved_lwa_match.index.tolist())
    }
    match_pos_to_index = {pos: idx for idx, pos in index_to_match_pos.items()}
    has_meta_id = "meta_id" in target.columns

    meta_records: list[dict] = []
    for idx, row in target.iterrows():
        match_pos = index_to_match_pos.get(idx)
        hit_ref = meta_hits.get(match_pos, []) if match_pos is not None else []
        n_hit = len(hit_ref)
        record: dict = {
            "RA": row.get("RA", np.nan),
            "DEC": row.get("DEC", np.nan),
            "n_unveil": n_hit,
            "unveil_positions": list(hit_ref),
            "matched": n_hit >= 1,
        }
        if has_meta_id:
            record["meta_id"] = row.get("meta_id", np.nan)
        meta_records.append(record)

    meta_flags = pd.DataFrame(meta_records)
    cols = ["meta_id", "RA", "DEC", "n_unveil", "unveil_positions", "matched"]
    if "meta_id" not in meta_flags.columns:
        cols = [c for c in cols if c != "meta_id"]
    if not meta_flags.empty:
        meta_flags = meta_flags[cols]

    unveil_records: list[dict] = []
    for pos in range(len(footprint)):
        row = footprint.iloc[pos]
        hit_meta = unveil_hits.get(pos, [])
        n_meta = len(hit_meta)
        meta_ids: list[object] = []
        if has_meta_id:
            for match_pos in hit_meta:
                midx = match_pos_to_index.get(match_pos)
                if midx is not None:
                    meta_ids.append(target.loc[midx, "meta_id"])
        unveil_records.append(
            {
                "unveil_pos": pos,
                "RA": row["RA"],
                "DEC": row["DEC"],
                "Component_name_vlass": row.get("Component_name_vlass", ""),
                "class_primary": row.get("class_primary", ""),
                "ALPHA_J2000_unions": row.get("ALPHA_J2000_unions", np.nan),
                "DELTA_J2000_unions": row.get("DELTA_J2000_unions", np.nan),
                "n_meta": n_meta,
                "meta_ids": meta_ids,
                "oversplit": n_meta > 1,
            }
        )

    unveil_cols = [
        "unveil_pos",
        "RA",
        "DEC",
        "Component_name_vlass",
        "class_primary",
        "ALPHA_J2000_unions",
        "DELTA_J2000_unions",
        "n_meta",
        "meta_ids",
        "oversplit",
    ]
    if not has_meta_id:
        unveil_cols = [c for c in unveil_cols if c != "meta_ids"]
    if unveil_records:
        unveil_flags = pd.DataFrame(unveil_records)[unveil_cols]
    else:
        unveil_flags = pd.DataFrame(columns=unveil_cols)

    n_meta_matched = int(meta_flags["matched"].sum()) if not meta_flags.empty else 0
    n_meta_unique = (
        int((meta_flags["n_unveil"] == 1).sum()) if not meta_flags.empty else 0
    )
    n_unveil_matched = (
        int((unveil_flags["n_meta"] > 0).sum()) if not unveil_flags.empty else 0
    )
    n_unveil_oversplit = (
        int(unveil_flags["oversplit"].sum()) if not unveil_flags.empty else 0
    )
    n_meta_multi = (
        int((meta_flags["n_unveil"] > 1).sum()) if not meta_flags.empty else 0
    )
    meta_hits_max = (
        int(meta_flags["n_unveil"].max()) if not meta_flags.empty else 0
    )

    # Class mix among unique meta→UNVEIL hits.
    n_class_agn = 0
    n_class_galaxy = 0
    if n_meta_unique > 0 and not footprint.empty:
        unique_flags = meta_flags.loc[meta_flags["n_unveil"] == 1]
        for _, flag in unique_flags.iterrows():
            positions = flag.get("unveil_positions", [])
            if not isinstance(positions, (list, tuple)) or not positions:
                continue
            cls = str(footprint.iloc[int(positions[0])].get("class_primary", ""))
            if cls == "agn":
                n_class_agn += 1
            elif cls == "galaxy":
                n_class_galaxy += 1

    summary: dict[str, float | int] = {
        "n_lwa_input": n_lwa_input,
        "n_lwa_target": n_lwa_target,
        "n_unveil_footprint": n_unveil_footprint,
        "n_meta_matched": n_meta_matched,
        "match_completeness": n_meta_matched / n_lwa_target,
        "n_meta_unique": n_meta_unique,
        "unique_match_fraction": n_meta_unique / n_lwa_target,
        "n_unveil_matched": n_unveil_matched,
        "unveil_recovery": (
            n_unveil_matched / n_unveil_footprint
            if n_unveil_footprint
            else float("nan")
        ),
        "n_unveil_oversplit": n_unveil_oversplit,
        "n_meta_multi_unveil": n_meta_multi,
        "meta_unveil_hits_max": meta_hits_max,
        "n_class_agn": n_class_agn,
        "n_class_galaxy": n_class_galaxy,
    }

    return UnveilMatchResult(
        summary=summary,
        meta_flags=meta_flags,
        unveil_flags=unveil_flags,
        unveil_footprint=footprint,
        warnings=warnings,
    )


def summarize_unveil_match(result: UnveilMatchResult) -> str:
    """Return a multi-line text summary suitable for notebook printout."""
    s = result.summary
    lines = [
        f"LWA input rows:                   {int(s['n_lwa_input']):6d}",
        f"LWA unique-VLASS targets:         {int(s['n_lwa_target']):6d}",
        f"UNVEIL footprint:                 {int(s['n_unveil_footprint']):6d}",
        f"Meta matched (>=1 UNVEIL):        {int(s['n_meta_matched']):6d}",
        f"Match completeness:               {s['match_completeness']:.3f}",
        f"Meta unique match (n=1):          {int(s['n_meta_unique']):6d}",
        f"Unique match fraction:            {s['unique_match_fraction']:.3f}",
        f"UNVEIL matched (>=1 meta):        {int(s['n_unveil_matched']):6d}",
        f"UNVEIL recovery:                  {s['unveil_recovery']:.3f}",
        f"UNVEIL over-split (n>1):          {int(s['n_unveil_oversplit']):6d}",
        f"Meta multi-UNVEIL (n>1):          {int(s['n_meta_multi_unveil']):6d}",
        f"Max UNVEIL hits per meta:         {int(s['meta_unveil_hits_max']):6d}",
        f"Unique class agn:                 {int(s['n_class_agn']):6d}",
        f"Unique class galaxy:              {int(s['n_class_galaxy']):6d}",
    ]
    if result.warnings:
        lines.append("")
        lines.append("Warnings:")
        lines.extend(f"  - {w}" for w in result.warnings)
    return "\n".join(lines)
