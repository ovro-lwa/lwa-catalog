"""MCXC (Piffaretti+2011) common cluster names vs LWA metacatalogs.

One-time offline naming layer: match MCXC positions onto LWA rows and write
unique associations whose ``ref_id`` is a familiar name (Abell / MKW / RXC / …).

Typical use is to pass an already-selected cluster sample (e.g. rows with
``class_harmonized == \"cluster\"``), not the full fused metacatalog — a sky-wide
3′ match would otherwise label every nearby radio source as a cluster.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Literal

import numpy as np
import pandas as pd

from lwa_catalog.analyze.crossmatch_radius import (
    LWA_CROSSMATCH_RADIUS_BEAM,
    CrossmatchRadiusSpec,
    apply_match_radius,
    catalog_match_frame,
)
from lwa_catalog.constants import MCXC_DEFAULT_MATCH_ARCMIN, MCXC_DEFAULT_PATH
from lwa_catalog.create.merge import associate_catalogs

McxcTarget = Literal["metacatalog"]

# VizieR J/A+A/534/A109 mcxc.dat byte columns (0-indexed half-open).
_MCXC_COLSPECS: list[tuple[int, int]] = [
    (0, 12),  # MCXC
    (13, 31),  # OName
    (32, 86),  # AName
    (108, 115),  # RAdeg
    (116, 123),  # DEdeg
    (140, 146),  # z
    (147, 159),  # Cat
    (179, 188),  # L500 [1e44 erg/s]
    (189, 196),  # M500 [1e14 Msun]
    (197, 204),  # R500 [Mpc]
]
_MCXC_NAMES: tuple[str, ...] = (
    "MCXC",
    "OName",
    "AName",
    "RAdeg",
    "DEdeg",
    "z",
    "Cat",
    "L500",
    "M500",
    "R500_Mpc",
)

MCXC_LOAD_COLUMNS: tuple[str, ...] = (
    "MCXC",
    "OName",
    "AName",
    "RA",
    "DEC",
    "z",
    "Cat",
    "L500",
    "M500",
    "R500_Mpc",
    "common_name",
    "name_aliases",
    "class_native",
    "BMAJ",
    "BMIN",
)

# Prefer these AName tokens as the human-facing cluster label.
_FAMILIAR_NAME_RE = re.compile(
    r"^(A\d+|S\d+|MKW\b|ZwCl\b|NGC\b|IC\b|UGC\b|Abell\b)",
    re.IGNORECASE,
)


@dataclass(frozen=True)
class McxcMatchConfig:
    """Configuration for :func:`match_catalog_to_mcxc`."""

    catalog_path: Path = MCXC_DEFAULT_PATH
    target: McxcTarget = "metacatalog"
    lwa_radius: CrossmatchRadiusSpec = LWA_CROSSMATCH_RADIUS_BEAM
    reference_radius: CrossmatchRadiusSpec = CrossmatchRadiusSpec(
        mode="fixed",
        fixed_arcsec=MCXC_DEFAULT_MATCH_ARCMIN * 60.0,
    )


@dataclass
class McxcMatchResult:
    """MCXC cross-match metrics and per-row flags."""

    summary: dict[str, float | int]
    meta_flags: pd.DataFrame
    mcxc_flags: pd.DataFrame
    mcxc_footprint: pd.DataFrame
    warnings: list[str] = field(default_factory=list)


def _clean_mcxc_text(value: object) -> str:
    """Strip catalog name fields; treat pandas/NaN sentinels as empty."""
    if value is None or (isinstance(value, float) and not np.isfinite(value)):
        return ""
    text = str(value).strip()
    if text.lower() in {"", "nan", "none", "<na>", "nat"}:
        return ""
    return text


def preferred_mcxc_common_name(aname: str, oname: str, mcxc: str) -> str:
    """Pick a familiar display name from MCXC name fields.

    Priority: Abell/MKW/NGC-like token in ``AName`` → first ``AName`` token →
    ``OName`` → ``MCXC J…``.
    """
    aname = _clean_mcxc_text(aname)
    oname = _clean_mcxc_text(oname)
    mcxc = _clean_mcxc_text(mcxc)

    if aname:
        parts = [p.strip() for p in aname.split(",") if p.strip()]
        for part in parts:
            if _FAMILIAR_NAME_RE.match(part):
                return part
        if parts:
            return parts[0]
    if oname:
        return oname
    if mcxc:
        return mcxc if mcxc.upper().startswith("MCXC") else f"MCXC {mcxc}"
    return "MCXC"


def _name_aliases(aname: str, oname: str, mcxc: str, common: str) -> str:
    bits: list[str] = []
    mcxc_clean = _clean_mcxc_text(mcxc)
    mcxc_label = (
        mcxc_clean
        if mcxc_clean.upper().startswith("MCXC")
        else (f"MCXC {mcxc_clean}" if mcxc_clean else "")
    )
    for value in (common, aname, oname, mcxc_label):
        text = _clean_mcxc_text(value)
        if text and text not in bits:
            bits.append(text)
    return " | ".join(bits)


def _finalize_mcxc_frame(df: pd.DataFrame) -> pd.DataFrame:
    """Normalize dtypes, build common_name, set fixed match BMAJ."""
    out = df.copy()
    rename = {}
    if "RAdeg" in out.columns:
        rename["RAdeg"] = "RA"
    if "DEdeg" in out.columns:
        rename["DEdeg"] = "DEC"
    if rename:
        out = out.rename(columns=rename)

    missing = [c for c in ("RA", "DEC") if c not in out.columns]
    if missing:
        msg = f"MCXC table missing required columns: {missing}"
        raise ValueError(msg)

    for col in ("MCXC", "OName", "AName", "Cat"):
        if col in out.columns:
            out[col] = out[col].map(_clean_mcxc_text)
        else:
            out[col] = ""
    out["RA"] = pd.to_numeric(out["RA"], errors="coerce")
    out["DEC"] = pd.to_numeric(out["DEC"], errors="coerce")
    for col in ("z", "L500", "M500", "R500_Mpc"):
        if col in out.columns:
            out[col] = pd.to_numeric(out[col], errors="coerce")

    common = [
        preferred_mcxc_common_name(a, o, m)
        for a, o, m in zip(out["AName"], out["OName"], out["MCXC"], strict=True)
    ]
    out["common_name"] = common
    out["name_aliases"] = [
        _name_aliases(a, o, m, c)
        for a, o, m, c in zip(
            out["AName"], out["OName"], out["MCXC"], out["common_name"], strict=True
        )
    ]
    out["class_native"] = "cluster"

    # Fixed circular match gate (degrees) for associate_catalogs beam mode callers.
    radius_deg = float(MCXC_DEFAULT_MATCH_ARCMIN) / 60.0
    out["BMAJ"] = radius_deg
    out["BMIN"] = radius_deg

    keep = [c for c in MCXC_LOAD_COLUMNS if c in out.columns]
    out = out.loc[:, keep].copy()
    ok = np.isfinite(out["RA"].to_numpy(dtype=float)) & np.isfinite(
        out["DEC"].to_numpy(dtype=float)
    )
    return out.loc[ok].reset_index(drop=True)


def load_mcxc_catalog(path: Path | str | None = None) -> pd.DataFrame:
    """Load Piffaretti+2011 MCXC fixed-width catalog.

    Adds ``common_name`` (Abell/MKW/… preferred) and ``name_aliases`` for
    association display. Rows with non-finite coordinates are dropped.
    """
    catalog_path = Path(MCXC_DEFAULT_PATH if path is None else path)
    if not catalog_path.is_file():
        msg = f"MCXC catalog not found: {catalog_path}"
        raise FileNotFoundError(msg)

    raw = pd.read_fwf(
        catalog_path,
        colspecs=_MCXC_COLSPECS,
        names=list(_MCXC_NAMES),
        dtype=str,
    )
    return _finalize_mcxc_frame(raw)


def select_unique_mcxc_matches(meta_flags: pd.DataFrame) -> pd.DataFrame:
    """Return meta rows with exactly one MCXC match."""
    if meta_flags.empty or "n_mcxc" not in meta_flags.columns:
        return meta_flags.iloc[0:0].copy()
    return meta_flags.loc[meta_flags["n_mcxc"] == 1].copy()


def _empty_summary() -> dict[str, float | int]:
    return {
        "n_lwa_target": 0,
        "n_mcxc_footprint": 0,
        "n_meta_matched": 0,
        "match_completeness": float("nan"),
        "n_meta_unique": 0,
        "unique_match_fraction": float("nan"),
        "n_mcxc_matched": 0,
        "mcxc_recovery": float("nan"),
        "n_mcxc_oversplit": 0,
        "n_meta_multi_mcxc": 0,
        "meta_mcxc_hits_max": 0,
    }


def match_catalog_to_mcxc(
    lwa_catalog: pd.DataFrame,
    mcxc: pd.DataFrame | None = None,
    *,
    config: McxcMatchConfig | None = None,
    lwa_match: pd.DataFrame | None = None,
) -> McxcMatchResult:
    """Cross-match an LWA catalog against MCXC for familiar cluster names.

    Prefer passing a cluster-selected subset rather than the full metacatalog.
    """
    cfg = config or McxcMatchConfig()
    warnings: list[str] = []

    if mcxc is None:
        mcxc = load_mcxc_catalog(cfg.catalog_path)
    footprint = mcxc

    target = lwa_catalog
    n_lwa_target = len(target)
    if n_lwa_target == 0:
        warnings.append("LWA target catalog is empty")
        return McxcMatchResult(
            summary=_empty_summary(),
            meta_flags=pd.DataFrame(
                columns=["meta_id", "RA", "DEC", "n_mcxc", "mcxc_positions", "matched"]
            ),
            mcxc_flags=pd.DataFrame(
                columns=[
                    "mcxc_pos",
                    "RA",
                    "DEC",
                    "MCXC",
                    "common_name",
                    "n_meta",
                    "meta_ids",
                    "oversplit",
                ]
            ),
            mcxc_footprint=pd.DataFrame(),
            warnings=warnings,
        )

    ref_match = apply_match_radius(footprint, cfg.reference_radius)
    if lwa_match is None:
        resolved_lwa_match = catalog_match_frame(target, cfg.lwa_radius)
    else:
        if len(lwa_match) != len(target):
            msg = (
                f"lwa_match length {len(lwa_match)} does not match target "
                f"length {len(target)}"
            )
            raise ValueError(msg)
        resolved_lwa_match = lwa_match[["RA", "DEC", "BMAJ"]].copy()
        resolved_lwa_match.index = target.index

    n_mcxc_footprint = len(footprint)
    meta_hits: dict[int, list[int]] = {}
    mcxc_hits: dict[int, list[int]] = {}
    if not resolved_lwa_match.empty and not ref_match.empty:
        meta_hits, _ = associate_catalogs(resolved_lwa_match, ref_match)
        mcxc_hits, _ = associate_catalogs(ref_match, resolved_lwa_match)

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
            "n_mcxc": n_hit,
            "mcxc_positions": list(hit_ref),
            "matched": n_hit >= 1,
        }
        if has_meta_id:
            record["meta_id"] = row.get("meta_id", np.nan)
        meta_records.append(record)

    meta_flags = pd.DataFrame(meta_records)
    cols = ["meta_id", "RA", "DEC", "n_mcxc", "mcxc_positions", "matched"]
    if "meta_id" not in meta_flags.columns:
        cols = [c for c in cols if c != "meta_id"]
    if not meta_flags.empty:
        meta_flags = meta_flags[cols]

    mcxc_records: list[dict] = []
    for pos in range(len(footprint)):
        row = footprint.iloc[pos]
        hit_meta = mcxc_hits.get(pos, [])
        n_meta = len(hit_meta)
        meta_ids: list[object] = []
        if has_meta_id:
            for match_pos in hit_meta:
                midx = match_pos_to_index.get(match_pos)
                if midx is not None:
                    meta_ids.append(target.loc[midx, "meta_id"])
        mcxc_records.append(
            {
                "mcxc_pos": pos,
                "RA": row["RA"],
                "DEC": row["DEC"],
                "MCXC": row.get("MCXC", ""),
                "common_name": row.get("common_name", ""),
                "n_meta": n_meta,
                "meta_ids": meta_ids,
                "oversplit": n_meta > 1,
            }
        )

    mcxc_cols = [
        "mcxc_pos",
        "RA",
        "DEC",
        "MCXC",
        "common_name",
        "n_meta",
        "meta_ids",
        "oversplit",
    ]
    if not has_meta_id:
        mcxc_cols = [c for c in mcxc_cols if c != "meta_ids"]
    mcxc_flags = (
        pd.DataFrame(mcxc_records)[mcxc_cols]
        if mcxc_records
        else pd.DataFrame(columns=mcxc_cols)
    )

    n_meta_matched = int(meta_flags["matched"].sum()) if not meta_flags.empty else 0
    n_meta_unique = int((meta_flags["n_mcxc"] == 1).sum()) if not meta_flags.empty else 0
    n_mcxc_matched = int((mcxc_flags["n_meta"] > 0).sum()) if not mcxc_flags.empty else 0
    n_mcxc_oversplit = int(mcxc_flags["oversplit"].sum()) if not mcxc_flags.empty else 0
    n_meta_multi = int((meta_flags["n_mcxc"] > 1).sum()) if not meta_flags.empty else 0
    meta_hits_max = int(meta_flags["n_mcxc"].max()) if not meta_flags.empty else 0

    summary: dict[str, float | int] = {
        "n_lwa_target": n_lwa_target,
        "n_mcxc_footprint": n_mcxc_footprint,
        "n_meta_matched": n_meta_matched,
        "match_completeness": n_meta_matched / n_lwa_target if n_lwa_target else float("nan"),
        "n_meta_unique": n_meta_unique,
        "unique_match_fraction": n_meta_unique / n_lwa_target if n_lwa_target else float("nan"),
        "n_mcxc_matched": n_mcxc_matched,
        "mcxc_recovery": (
            n_mcxc_matched / n_mcxc_footprint if n_mcxc_footprint else float("nan")
        ),
        "n_mcxc_oversplit": n_mcxc_oversplit,
        "n_meta_multi_mcxc": n_meta_multi,
        "meta_mcxc_hits_max": meta_hits_max,
    }

    return McxcMatchResult(
        summary=summary,
        meta_flags=meta_flags,
        mcxc_flags=mcxc_flags,
        mcxc_footprint=footprint,
        warnings=warnings,
    )


def summarize_mcxc_match(result: McxcMatchResult) -> str:
    """Return a multi-line text summary suitable for notebook printout."""
    s = result.summary
    lines = [
        f"LWA target rows:                  {int(s['n_lwa_target']):6d}",
        f"MCXC footprint:                   {int(s['n_mcxc_footprint']):6d}",
        f"Meta matched (>=1 MCXC):          {int(s['n_meta_matched']):6d}",
        f"Match completeness:               {s['match_completeness']:.3f}",
        f"Meta unique match (n=1):          {int(s['n_meta_unique']):6d}",
        f"Unique match fraction:            {s['unique_match_fraction']:.3f}",
        f"MCXC matched (>=1 meta):          {int(s['n_mcxc_matched']):6d}",
        f"MCXC recovery:                    {s['mcxc_recovery']:.3f}",
        f"MCXC over-split (n_meta>1):       {int(s['n_mcxc_oversplit']):6d}",
        f"Meta multi-MCXC (n>1):            {int(s['n_meta_multi_mcxc']):6d}",
        f"Max MCXC hits per meta:           {int(s['meta_mcxc_hits_max']):6d}",
    ]
    if result.warnings:
        lines.append("")
        lines.append("Warnings:")
        lines.extend(f"  - {w}" for w in result.warnings)
    return "\n".join(lines)
