"""DES Y1 redMaPPer optical galaxy-cluster cross-match vs LWA metacatalogs."""

from __future__ import annotations

import gzip
import shutil
import urllib.request
from dataclasses import dataclass, field
from pathlib import Path
from typing import Literal

import numpy as np
import pandas as pd
from astropy.cosmology import Planck18

from lwa_catalog.analyze.crossmatch_radius import (
    LWA_CROSSMATCH_RADIUS_BEAM,
    REDMAPPER_REFERENCE_RADIUS_BEAM,
    CrossmatchRadiusSpec,
    apply_match_radius,
    catalog_match_frame,
)
from lwa_catalog.constants import (
    REDMAPPER_DEFAULT_EXTENT_ARCMIN,
    REDMAPPER_DEFAULT_PATH,
    REDMAPPER_DOWNLOAD_URL,
)
from lwa_catalog.create.merge import associate_catalogs

RedmapperTarget = Literal["metacatalog"]

# Columns kept for match / display (DES Y1 public v6.4 catalog names).
REDMAPPER_LOAD_COLUMNS: tuple[str, ...] = (
    "ID",
    "NAME",
    "RA",
    "DEC",
    "Z_LAMBDA",
    "Z_LAMBDA_ERR",
    "LAMBDA",
    "LAMBDA_ERR",
    "S",
    "Z_SPEC",
    "COADD_OBJECTS_ID",
    "ZLUM",
    "R_LAMBDA_HINV_MPC",
    "R_LAMBDA_ARCMIN",
    "class_native",
)


@dataclass(frozen=True)
class RedmapperMatchConfig:
    """Configuration for :func:`match_catalog_to_redmapper`."""

    catalog_path: Path = REDMAPPER_DEFAULT_PATH
    target: RedmapperTarget = "metacatalog"
    lwa_radius: CrossmatchRadiusSpec = LWA_CROSSMATCH_RADIUS_BEAM
    reference_radius: CrossmatchRadiusSpec = REDMAPPER_REFERENCE_RADIUS_BEAM
    # Optional richness floor (catalog already λ≳20); ``None`` keeps all.
    min_lambda: float | None = None
    # Optional Dec floor for LWA-visible sky (e.g. ``-40``); ``None`` keeps all.
    dec_min_deg: float | None = None


@dataclass
class RedmapperMatchResult:
    """DES redMaPPer cross-match metrics and per-row flags."""

    summary: dict[str, float | int]
    meta_flags: pd.DataFrame
    redmapper_flags: pd.DataFrame
    redmapper_footprint: pd.DataFrame
    warnings: list[str] = field(default_factory=list)


def download_redmapper_catalog(
    *,
    dest: Path | str | None = None,
    url: str = REDMAPPER_DOWNLOAD_URL,
    force: bool = False,
) -> Path:
    """Download the DES Y1 public redMaPPer cluster catalog (gunzipped FITS).

    Parameters
    ----------
    dest
        Output FITS path. Defaults to
        :data:`~lwa_catalog.constants.REDMAPPER_DEFAULT_PATH`.
    url
        Source ``.fits.gz`` URL (DES NCSA public Y1a1 tree).
    force
        Re-download even when *dest* already exists.

    Returns
    -------
    Path
        Path to the gunzipped FITS catalog.
    """
    out = Path(REDMAPPER_DEFAULT_PATH if dest is None else dest)
    out.parent.mkdir(parents=True, exist_ok=True)
    if out.is_file() and not force:
        return out

    gz_path = out.with_suffix(out.suffix + ".gz")
    urllib.request.urlretrieve(url, gz_path)  # noqa: S310 — fixed public URL
    with gzip.open(gz_path, "rb") as src, out.open("wb") as dst:
        shutil.copyfileobj(src, dst)
    return out


def _decode_bytes(series: pd.Series) -> pd.Series:
    if series.dtype == object or str(series.dtype).startswith("|S"):
        return series.map(
            lambda v: (
                v.decode("utf-8", errors="replace").strip()
                if isinstance(v, (bytes, bytearray))
                else ("" if v is None or (isinstance(v, float) and np.isnan(v)) else str(v).strip())
            )
        )
    if hasattr(series.dtype, "kind") and series.dtype.kind == "S":
        return series.astype(str).str.strip()
    return series.astype(str).str.strip()


def _r_lambda_hinv_mpc(lambda_richness: np.ndarray) -> np.ndarray:
    """Return redMaPPer ``R_λ = (λ/100)^0.2`` in ``h^{-1} Mpc``."""
    lam = np.asarray(lambda_richness, dtype=float)
    out = np.full(lam.shape, np.nan, dtype=float)
    ok = np.isfinite(lam) & (lam > 0.0)
    out[ok] = (lam[ok] / 100.0) ** 0.2
    return out


def _r_lambda_arcmin(
    lambda_richness: np.ndarray,
    z_lambda: np.ndarray,
    *,
    default_arcmin: float = REDMAPPER_DEFAULT_EXTENT_ARCMIN,
) -> np.ndarray:
    """Angular ``R_λ`` in arcmin from richness + photo-z (Planck18)."""
    r_hinv = _r_lambda_hinv_mpc(lambda_richness)
    z = np.asarray(z_lambda, dtype=float)
    out = np.full(r_hinv.shape, float(default_arcmin), dtype=float)
    ok = np.isfinite(r_hinv) & np.isfinite(z) & (z > 0.0)
    if not np.any(ok):
        return out

    h = float(Planck18.H0.value) / 100.0
    # D_A in h^{-1} Mpc so θ = R_λ / D_A with both in h^{-1} units.
    da_mpc = Planck18.angular_diameter_distance(z[ok]).value
    da_hinv = da_mpc * h
    theta_deg = np.degrees(r_hinv[ok] / da_hinv)
    theta_arcmin = theta_deg * 60.0
    good = np.isfinite(theta_arcmin) & (theta_arcmin > 0.0)
    vals = np.where(good, theta_arcmin, float(default_arcmin))
    out[ok] = vals
    return out


def _finalize_redmapper_frame(df: pd.DataFrame) -> pd.DataFrame:
    """Normalize columns, compute angular ``R_λ``, set match ``BMAJ``."""
    out = df.copy()
    rename = {}
    if "RAdeg" in out.columns and "RA" not in out.columns:
        rename["RAdeg"] = "RA"
    if "DEdeg" in out.columns and "DEC" not in out.columns:
        rename["DEdeg"] = "DEC"
    if rename:
        out = out.rename(columns=rename)

    missing = [c for c in ("RA", "DEC") if c not in out.columns]
    if missing:
        msg = f"redMaPPer table missing required columns: {missing}"
        raise ValueError(msg)

    for col in ("NAME",):
        if col in out.columns:
            out[col] = _decode_bytes(out[col])

    for col in (
        "ID",
        "RA",
        "DEC",
        "Z_LAMBDA",
        "Z_LAMBDA_ERR",
        "LAMBDA",
        "LAMBDA_ERR",
        "S",
        "Z_SPEC",
        "COADD_OBJECTS_ID",
        "ZLUM",
    ):
        if col in out.columns:
            out[col] = pd.to_numeric(out[col], errors="coerce")

    lam = (
        out["LAMBDA"].to_numpy(dtype=float)
        if "LAMBDA" in out.columns
        else np.full(len(out), np.nan)
    )
    zlam = (
        out["Z_LAMBDA"].to_numpy(dtype=float)
        if "Z_LAMBDA" in out.columns
        else np.full(len(out), np.nan)
    )
    out["R_LAMBDA_HINV_MPC"] = _r_lambda_hinv_mpc(lam)
    out["R_LAMBDA_ARCMIN"] = _r_lambda_arcmin(lam, zlam)
    out["BMAJ"] = out["R_LAMBDA_ARCMIN"] / 60.0
    out["BMIN"] = out["BMAJ"]
    out["POS_ERR"] = out["R_LAMBDA_ARCMIN"] * 60.0
    out["class_native"] = "cluster"

    keep = [c for c in REDMAPPER_LOAD_COLUMNS if c in out.columns]
    for extra in ("BMAJ", "BMIN", "POS_ERR"):
        if extra in out.columns and extra not in keep:
            keep.append(extra)
    out = out.loc[:, keep].copy()

    ra = out["RA"].to_numpy(dtype=float)
    dec = out["DEC"].to_numpy(dtype=float)
    ok = np.isfinite(ra) & np.isfinite(dec)
    return out.loc[ok].reset_index(drop=True)


def load_redmapper_catalog(path: Path | str | None = None) -> pd.DataFrame:
    """Load the DES Y1 public redMaPPer cluster catalog.

    Sets match ``BMAJ`` from angular ``R_λ = (λ/100)^{0.2}`` at ``Z_LAMBDA``
    (Planck18), falling back to
    :data:`~lwa_catalog.constants.REDMAPPER_DEFAULT_EXTENT_ARCMIN`.

    Parameters
    ----------
    path
        Catalog path. Defaults to
        :data:`~lwa_catalog.constants.REDMAPPER_DEFAULT_PATH`.
    """
    catalog_path = Path(REDMAPPER_DEFAULT_PATH if path is None else path)
    if not catalog_path.is_file():
        msg = (
            f"redMaPPer catalog not found: {catalog_path}. "
            "Download with download_redmapper_catalog() or "
            f"curl the DES Y1 public file to {REDMAPPER_DEFAULT_PATH}."
        )
        raise FileNotFoundError(msg)

    import warnings

    from astropy.table import Table

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        table = Table.read(catalog_path)
    # DES public catalog includes vector columns (P_CEN, PZ, …) that pandas
    # cannot represent — keep only 1-D fields for the match table.
    flat_names = [name for name in table.colnames if len(table[name].shape) <= 1]
    return _finalize_redmapper_frame(table[flat_names].to_pandas())


def filter_redmapper_footprint(
    catalog: pd.DataFrame,
    *,
    min_lambda: float | None = None,
    dec_min_deg: float | None = None,
) -> pd.DataFrame:
    """Apply optional richness / Dec cuts; return a copy."""
    out = catalog.copy()
    if out.empty:
        return out
    if min_lambda is not None and "LAMBDA" in out.columns:
        lam = pd.to_numeric(out["LAMBDA"], errors="coerce")
        out = out.loc[lam >= float(min_lambda)].copy()
    if dec_min_deg is not None and "DEC" in out.columns:
        dec = pd.to_numeric(out["DEC"], errors="coerce")
        out = out.loc[dec >= float(dec_min_deg)].copy()
    return out.reset_index(drop=True)


def select_unique_redmapper_matches(meta_flags: pd.DataFrame) -> pd.DataFrame:
    """Return meta rows with exactly one redMaPPer match."""
    if meta_flags.empty or "n_redmapper" not in meta_flags.columns:
        return meta_flags.iloc[0:0].copy()
    return meta_flags.loc[meta_flags["n_redmapper"] == 1].copy()


def _empty_summary() -> dict[str, float | int]:
    return {
        "n_lwa_target": 0,
        "n_redmapper_footprint": 0,
        "n_meta_matched": 0,
        "match_completeness": float("nan"),
        "n_meta_unique": 0,
        "unique_match_fraction": float("nan"),
        "n_redmapper_matched": 0,
        "redmapper_recovery": float("nan"),
        "n_redmapper_oversplit": 0,
        "n_meta_multi_redmapper": 0,
        "meta_redmapper_hits_max": 0,
    }


def match_catalog_to_redmapper(
    lwa_catalog: pd.DataFrame,
    redmapper: pd.DataFrame | None = None,
    *,
    config: RedmapperMatchConfig | None = None,
    lwa_match: pd.DataFrame | None = None,
) -> RedmapperMatchResult:
    """Cross-match an LWA catalog against DES Y1 redMaPPer clusters.

    Matching uses ``associate_catalogs`` with configured
    :class:`~lwa_catalog.analyze.crossmatch_radius.CrossmatchRadiusSpec`
    radii. The reference side defaults to beam mode so per-cluster
    ``BMAJ`` (= angular ``R_λ``) sets the match scale.
    """
    cfg = config or RedmapperMatchConfig()
    warnings: list[str] = []

    if redmapper is None:
        redmapper = load_redmapper_catalog(cfg.catalog_path)

    n_loaded = len(redmapper)
    footprint = filter_redmapper_footprint(
        redmapper,
        min_lambda=cfg.min_lambda,
        dec_min_deg=cfg.dec_min_deg,
    )
    if len(footprint) < n_loaded:
        warnings.append(
            f"Footprint filter kept {len(footprint):,} / {n_loaded:,} redMaPPer "
            f"rows (min_lambda={cfg.min_lambda}, dec_min_deg={cfg.dec_min_deg})"
        )

    target = lwa_catalog
    n_lwa_target = len(target)
    if n_lwa_target == 0:
        warnings.append("LWA target catalog is empty")
        return RedmapperMatchResult(
            summary=_empty_summary(),
            meta_flags=pd.DataFrame(
                columns=[
                    "meta_id",
                    "RA",
                    "DEC",
                    "n_redmapper",
                    "redmapper_positions",
                    "matched",
                ]
            ),
            redmapper_flags=pd.DataFrame(
                columns=[
                    "redmapper_pos",
                    "RA",
                    "DEC",
                    "NAME",
                    "ID",
                    "LAMBDA",
                    "Z_LAMBDA",
                    "n_meta",
                    "meta_ids",
                    "oversplit",
                ]
            ),
            redmapper_footprint=pd.DataFrame(),
            warnings=warnings,
        )

    ref_match = apply_match_radius(footprint, cfg.reference_radius)
    if lwa_match is None:
        resolved_lwa_match = catalog_match_frame(
            target, cfg.lwa_radius, prefer_match_coordinates=True
        )
    else:
        if len(lwa_match) != len(target):
            msg = (
                f"lwa_match length {len(lwa_match)} does not match target "
                f"length {len(target)}"
            )
            raise ValueError(msg)
        resolved_lwa_match = lwa_match[["RA", "DEC", "BMAJ"]].copy()
        resolved_lwa_match.index = target.index

    n_redmapper_footprint = len(footprint)

    meta_hits: dict[int, list[int]] = {}
    ref_hits: dict[int, list[int]] = {}
    if not resolved_lwa_match.empty and not ref_match.empty:
        meta_hits, _ = associate_catalogs(resolved_lwa_match, ref_match)
        ref_hits, _ = associate_catalogs(ref_match, resolved_lwa_match)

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
            "n_redmapper": n_hit,
            "redmapper_positions": list(hit_ref),
            "matched": n_hit >= 1,
        }
        if has_meta_id:
            record["meta_id"] = row.get("meta_id", np.nan)
        meta_records.append(record)

    meta_flags = pd.DataFrame(meta_records)
    cols = ["meta_id", "RA", "DEC", "n_redmapper", "redmapper_positions", "matched"]
    if "meta_id" not in meta_flags.columns:
        cols = [c for c in cols if c != "meta_id"]
    if not meta_flags.empty:
        meta_flags = meta_flags[cols]

    ref_records: list[dict] = []
    for pos in range(len(footprint)):
        row = footprint.iloc[pos]
        hit_meta = ref_hits.get(pos, [])
        n_meta = len(hit_meta)
        meta_ids: list[object] = []
        if has_meta_id:
            for mpos in hit_meta:
                midx = match_pos_to_index.get(mpos)
                if midx is not None:
                    meta_ids.append(target.loc[midx, "meta_id"])
        ref_records.append(
            {
                "redmapper_pos": pos,
                "RA": row["RA"],
                "DEC": row["DEC"],
                "NAME": row.get("NAME", ""),
                "ID": row.get("ID", np.nan),
                "LAMBDA": row.get("LAMBDA", np.nan),
                "Z_LAMBDA": row.get("Z_LAMBDA", np.nan),
                "n_meta": n_meta,
                "meta_ids": meta_ids,
                "oversplit": n_meta > 1,
            }
        )

    ref_cols = [
        "redmapper_pos",
        "RA",
        "DEC",
        "NAME",
        "ID",
        "LAMBDA",
        "Z_LAMBDA",
        "n_meta",
        "meta_ids",
        "oversplit",
    ]
    if not has_meta_id:
        ref_cols = [c for c in ref_cols if c != "meta_ids"]
    if ref_records:
        redmapper_flags = pd.DataFrame(ref_records)[ref_cols]
    else:
        redmapper_flags = pd.DataFrame(columns=ref_cols)

    n_meta_matched = int(meta_flags["matched"].sum()) if not meta_flags.empty else 0
    n_meta_unique = (
        int((meta_flags["n_redmapper"] == 1).sum()) if not meta_flags.empty else 0
    )
    n_ref_matched = (
        int((redmapper_flags["n_meta"] > 0).sum()) if not redmapper_flags.empty else 0
    )
    n_ref_oversplit = (
        int(redmapper_flags["oversplit"].sum()) if not redmapper_flags.empty else 0
    )
    n_meta_multi = (
        int((meta_flags["n_redmapper"] > 1).sum()) if not meta_flags.empty else 0
    )
    meta_hits_max = int(meta_flags["n_redmapper"].max()) if not meta_flags.empty else 0

    summary: dict[str, float | int] = {
        "n_lwa_target": n_lwa_target,
        "n_redmapper_footprint": n_redmapper_footprint,
        "n_meta_matched": n_meta_matched,
        "match_completeness": n_meta_matched / n_lwa_target,
        "n_meta_unique": n_meta_unique,
        "unique_match_fraction": n_meta_unique / n_lwa_target,
        "n_redmapper_matched": n_ref_matched,
        "redmapper_recovery": (
            n_ref_matched / n_redmapper_footprint
            if n_redmapper_footprint
            else float("nan")
        ),
        "n_redmapper_oversplit": n_ref_oversplit,
        "n_meta_multi_redmapper": n_meta_multi,
        "meta_redmapper_hits_max": meta_hits_max,
    }

    return RedmapperMatchResult(
        summary=summary,
        meta_flags=meta_flags,
        redmapper_flags=redmapper_flags,
        redmapper_footprint=footprint,
        warnings=warnings,
    )


def summarize_redmapper_match(result: RedmapperMatchResult) -> str:
    """Return a multi-line text summary suitable for notebook printout."""
    s = result.summary
    lines = [
        f"LWA target rows:                  {int(s['n_lwa_target']):6d}",
        f"redMaPPer footprint:              {int(s['n_redmapper_footprint']):6d}",
        f"Meta matched (>=1 redMaPPer):     {int(s['n_meta_matched']):6d}",
        f"Match completeness:               {s['match_completeness']:.3f}",
        f"Meta unique match (n=1):          {int(s['n_meta_unique']):6d}",
        f"Unique match fraction:            {s['unique_match_fraction']:.3f}",
        f"redMaPPer matched (>=1 meta):     {int(s['n_redmapper_matched']):6d}",
        f"redMaPPer recovery:               {s['redmapper_recovery']:.3f}",
        f"redMaPPer over-split (n_meta>1):  {int(s['n_redmapper_oversplit']):6d}",
        f"Meta multi-redMaPPer (n>1):       {int(s['n_meta_multi_redmapper']):6d}",
        f"Max redMaPPer hits per meta:      {int(s['meta_redmapper_hits_max']):6d}",
    ]
    if result.warnings:
        lines.append("")
        lines.append("Warnings:")
        lines.extend(f"  - {w}" for w in result.warnings)
    return "\n".join(lines)
