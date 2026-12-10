"""ATNF Pulsar Catalogue cross-match against LWA metacatalogs.

Manchester et al. 2005; live ``psrcat.db`` from the public psrcat package.
Associations are classification evidence (``class_native`` / harmonized
``pulsar``), not photometric SED attach bands.
"""

from __future__ import annotations

import re
import tarfile
import urllib.request
from dataclasses import dataclass, field
from pathlib import Path
from typing import Literal

import numpy as np
import pandas as pd
from astropy import units as u
from astropy.coordinates import BarycentricMeanEcliptic, SkyCoord

from lwa_catalog.analyze.crossmatch_radius import (
    ATNF_REFERENCE_RADIUS_LOCALIZATION,
    LWA_CROSSMATCH_RADIUS_BEAM,
    CrossmatchRadiusSpec,
    apply_match_radius,
    catalog_match_frame,
    resolve_match_coordinates,
)
from lwa_catalog.constants import (
    ATNF_DEFAULT_PATH,
    ATNF_DOWNLOAD_URL,
    ATNF_POSITION_ERROR_DEFAULT_ARCSEC,
    ATNF_TARBALL_DEFAULT_PATH,
)
from lwa_catalog.create.merge import associate_catalogs

AtnfTarget = Literal["metacatalog"]

_PSRCAT_BLOCK_RE = re.compile(r"\n@.*\n")

ATNF_LOAD_COLUMNS: tuple[str, ...] = (
    "Name",
    "PSRJ",
    "PSRB",
    "RA",
    "DEC",
    "E_RA",
    "E_DEC",
    "RA_error",
    "Dec_error",
    "P0_s",
    "DM",
    "S400_mJy",
    "S1400_mJy",
    "Dist_kpc",
    "Type",
    "Assoc",
    "class_native",
)

# psrcat line: KEYWORD value [last-digit-error] [ref...]
_PSRCAT_LINE_RE = re.compile(
    r"^([A-Z0-9_]+)\s+(\S+)(?:\s+([+-]?(?:\d+\.?\d*|\.\d+)(?:[eEdD][+-]?\d+)?))?"
)


@dataclass(frozen=True)
class AtnfMatchConfig:
    """Configuration for :func:`match_catalog_to_atnf`."""

    catalog_path: Path = ATNF_DEFAULT_PATH
    target: AtnfTarget = "metacatalog"
    lwa_radius: CrossmatchRadiusSpec = LWA_CROSSMATCH_RADIUS_BEAM
    # Per-source ``E_RA``/``E_DEC`` from psrcat ``RA_error``/``Dec_error``.
    reference_radius: CrossmatchRadiusSpec = ATNF_REFERENCE_RADIUS_LOCALIZATION
    # Optional Declination floor for LWA-visible sky (e.g. ``-40``); ``None`` keeps all.
    dec_min_deg: float | None = None


@dataclass
class AtnfMatchResult:
    """ATNF cross-match metrics and per-row flags."""

    summary: dict[str, float | int]
    meta_flags: pd.DataFrame
    atnf_flags: pd.DataFrame
    atnf_footprint: pd.DataFrame
    warnings: list[str] = field(default_factory=list)


def download_atnf_catalog(
    *,
    dest: Path | str | None = None,
    tarball_dest: Path | str | None = None,
    url: str = ATNF_DOWNLOAD_URL,
    force: bool = False,
) -> Path:
    """Download the ATNF psrcat package and extract ``psrcat.db``.

    Parameters
    ----------
    dest
        Output ``psrcat.db`` path. Defaults to
        :data:`~lwa_catalog.constants.ATNF_DEFAULT_PATH`.
    tarball_dest
        Cached ``psrcat_pkg.tar.gz`` path. Defaults to
        :data:`~lwa_catalog.constants.ATNF_TARBALL_DEFAULT_PATH`.
    url
        Source tarball URL.
    force
        Re-download / re-extract even when *dest* already exists.

    Returns
    -------
    Path
        Path to the extracted ``psrcat.db``.
    """
    out = Path(ATNF_DEFAULT_PATH if dest is None else dest)
    tar_path = Path(ATNF_TARBALL_DEFAULT_PATH if tarball_dest is None else tarball_dest)
    out.parent.mkdir(parents=True, exist_ok=True)
    tar_path.parent.mkdir(parents=True, exist_ok=True)

    if out.is_file() and out.stat().st_size > 0 and not force:
        return out

    if force or not tar_path.is_file() or tar_path.stat().st_size == 0:
        urllib.request.urlretrieve(url, tar_path)  # noqa: S310 — fixed public URL

    with tarfile.open(tar_path, mode="r:gz") as tf:
        member = next(
            (m for m in tf.getmembers() if m.name.endswith("psrcat.db")),
            None,
        )
        if member is None:
            msg = f"psrcat.db missing from ATNF tarball: {tar_path}"
            raise FileNotFoundError(msg)
        extracted = tf.extractfile(member)
        if extracted is None:
            msg = f"failed to extract psrcat.db from {tar_path}"
            raise FileNotFoundError(msg)
        out.write_bytes(extracted.read())
    return out


def _last_digit_error(value_str: str, err_token: str) -> float:
    """Convert a psrcat last-quoted-digit error into an absolute uncertainty.

    Matches the ATNF / psrqpy convention: integer ``N`` means ``N`` units in the
    last decimal place of *value_str* (sexagesimal uses the field after the
    final ``:``). Tokens that already look absolute (sign or decimal point)
    are returned as ``abs(float)``.
    """
    err_token = str(err_token).strip()
    if not err_token:
        return float("nan")
    try:
        err_raw = float(err_token)
    except ValueError:
        return float("nan")
    if not np.isfinite(err_raw):
        return float("nan")
    if err_token[0] == "-" or "." in err_token:
        return abs(err_raw)

    val = str(value_str).split(":")[-1]
    parts = re.split(r"[eEdD]", val)
    scale = 1.0
    if len(parts) == 2:
        try:
            scale = 10.0 ** (-int(parts[1]))
        except ValueError:
            return float("nan")
    mantissa = parts[0]
    try:
        float(mantissa)
    except ValueError:
        return float("nan")
    dp = mantissa.find(".")
    if dp != -1:
        scale *= 10.0 ** (len(mantissa) - dp - 1)
    return abs(err_raw) / scale


def _psrcat_first_fields(block: str) -> dict[str, tuple[str, float]]:
    """Parse first value (+ optional last-digit error) per keyword in a block."""
    rec: dict[str, tuple[str, float]] = {}
    for line in block.splitlines():
        if not line or line.startswith("#"):
            continue
        match = _PSRCAT_LINE_RE.match(line)
        if match is None:
            continue
        key = match.group(1)
        if key in rec:
            continue
        value = match.group(2)
        err = float("nan")
        if match.group(3) is not None:
            err = _last_digit_error(value, match.group(3))
        rec[key] = (value, err)
    return rec


def _equatorial_errors_deg(
    *,
    raj: str | None,
    raj_err: float,
    decj: str | None,
    decj_err: float,
    elong_err: float = float("nan"),
    elat_err: float = float("nan"),
) -> tuple[float, float, float, float]:
    """Return ``(E_RA_deg, E_DEC_deg, RA_error_s, Dec_error_arcsec)``.

    psrcat / HEASARC units: ``RA_error`` is seconds of time; ``Dec_error`` is
    arcseconds. ``E_RA``/``E_DEC`` are degrees for localization / PUMA.
    """
    ra_err_s = float("nan")
    dec_err_as = float("nan")
    if np.isfinite(raj_err) and raj_err > 0.0 and raj is not None:
        # Last-digit error on RAJ seconds field → seconds of time.
        ra_err_s = float(raj_err)
    if np.isfinite(decj_err) and decj_err > 0.0 and decj is not None:
        # Last-digit error on DECJ seconds field → arcseconds.
        dec_err_as = float(decj_err)

    # Ecliptic-only rows: ELONG/ELAT errors are already in degrees.
    if not np.isfinite(ra_err_s) and np.isfinite(elong_err) and elong_err > 0.0:
        e_ra_deg = float(elong_err)
        ra_err_s = e_ra_deg * 3600.0 / 15.0
    else:
        e_ra_deg = ra_err_s * 15.0 / 3600.0 if np.isfinite(ra_err_s) else float("nan")

    if not np.isfinite(dec_err_as) and np.isfinite(elat_err) and elat_err > 0.0:
        e_dec_deg = float(elat_err)
        dec_err_as = e_dec_deg * 3600.0
    else:
        e_dec_deg = dec_err_as / 3600.0 if np.isfinite(dec_err_as) else float("nan")

    return e_ra_deg, e_dec_deg, ra_err_s, dec_err_as


def _parse_psrcat_db(path: Path) -> pd.DataFrame:
    """Parse ATNF ``psrcat.db`` into a position table with RA/Dec errors."""
    text = path.read_text(encoding="latin1")
    rows: list[dict[str, object]] = []
    for block in _PSRCAT_BLOCK_RE.split(text):
        rec = _psrcat_first_fields(block)
        psrj = str(rec.get("PSRJ", ("", float("nan")))[0] or "").strip()
        psrb = str(rec.get("PSRB", ("", float("nan")))[0] or "").strip()
        name = psrj or psrb
        if not name:
            continue

        raj = rec.get("RAJ", (None, float("nan")))[0]
        decj = rec.get("DECJ", (None, float("nan")))[0]
        raj_err = rec.get("RAJ", ("", float("nan")))[1]
        decj_err = rec.get("DECJ", ("", float("nan")))[1]
        elong = rec.get("ELONG", (None, float("nan")))[0]
        elat = rec.get("ELAT", (None, float("nan")))[0]
        elong_err = rec.get("ELONG", ("", float("nan")))[1]
        elat_err = rec.get("ELAT", ("", float("nan")))[1]

        ra = dec = float("nan")
        if raj and decj:
            sky = SkyCoord(
                raj,
                decj,
                unit=(u.hourangle, u.deg),
                frame="icrs",
            )
            ra, dec = float(sky.ra.deg), float(sky.dec.deg)
        elif elong is not None and elat is not None:
            sky = SkyCoord(
                lon=float(elong) * u.deg,
                lat=float(elat) * u.deg,
                frame=BarycentricMeanEcliptic(),
            ).icrs
            ra, dec = float(sky.ra.deg), float(sky.dec.deg)
            raj = decj = None
        else:
            continue

        e_ra, e_dec, ra_err_s, dec_err_as = _equatorial_errors_deg(
            raj=raj,
            raj_err=raj_err,
            decj=decj,
            decj_err=decj_err,
            elong_err=elong_err,
            elat_err=elat_err,
        )

        p0_tok = rec.get("P0", (None, float("nan")))[0]
        if p0_tok is None and "F0" in rec:
            f0 = float(rec["F0"][0])
            p0_tok = f"{1.0 / f0:.12g}" if f0 else None
        dist_tok = (
            rec.get("DIST", (None, float("nan")))[0]
            or rec.get("DIST_DM", (None, float("nan")))[0]
        )
        rows.append(
            {
                "Name": name,
                "PSRJ": psrj,
                "PSRB": psrb,
                "RA": ra,
                "DEC": dec,
                "E_RA": e_ra,
                "E_DEC": e_dec,
                "RA_error": ra_err_s,
                "Dec_error": dec_err_as,
                "P0_s": pd.to_numeric(p0_tok, errors="coerce"),
                "DM": pd.to_numeric(
                    rec.get("DM", (None, float("nan")))[0], errors="coerce"
                ),
                "S400_mJy": pd.to_numeric(
                    rec.get("S400", (None, float("nan")))[0], errors="coerce"
                ),
                "S1400_mJy": pd.to_numeric(
                    rec.get("S1400", (None, float("nan")))[0], errors="coerce"
                ),
                "Dist_kpc": pd.to_numeric(dist_tok, errors="coerce"),
                "Type": str(rec.get("TYPE", ("", float("nan")))[0] or "").strip(),
                "Assoc": str(rec.get("ASSOC", ("", float("nan")))[0] or "").strip(),
            }
        )
    return pd.DataFrame(rows)


def _finalize_atnf_frame(df: pd.DataFrame) -> pd.DataFrame:
    """Normalize columns / dtypes; fill missing position errors with the default."""
    out = df.copy()
    rename = {
        "name": "Name",
        "ra": "RA",
        "dec": "DEC",
        "RA_Error": "RA_error",
        "Dec_Error": "Dec_error",
        "RAERR": "RA_error",
        "DECERR": "Dec_error",
    }
    out = out.rename(columns={k: v for k, v in rename.items() if k in out.columns})

    if "Name" not in out.columns:
        if "PSRJ" in out.columns:
            out["Name"] = out["PSRJ"].astype(str).str.strip()
        elif "PSRB" in out.columns:
            out["Name"] = out["PSRB"].astype(str).str.strip()
        else:
            msg = "ATNF catalog missing Name / PSRJ / PSRB"
            raise ValueError(msg)

    missing = [c for c in ("RA", "DEC") if c not in out.columns]
    if missing:
        msg = f"ATNF catalog missing required columns: {missing}"
        raise ValueError(msg)

    out["Name"] = out["Name"].astype(str).str.strip()
    out["RA"] = pd.to_numeric(out["RA"], errors="coerce")
    out["DEC"] = pd.to_numeric(out["DEC"], errors="coerce")

    for col in ("PSRJ", "PSRB", "Type", "Assoc"):
        if col in out.columns:
            out[col] = out[col].astype(str).str.strip()
        else:
            out[col] = ""

    for col in ("P0_s", "DM", "S400_mJy", "S1400_mJy", "Dist_kpc", "RA_error", "Dec_error"):
        if col in out.columns:
            out[col] = pd.to_numeric(out[col], errors="coerce")
        else:
            out[col] = np.nan

    # Prefer already-degrees E_*; else convert HEASARC-style RA_error / Dec_error.
    err_deg = ATNF_POSITION_ERROR_DEFAULT_ARCSEC / 3600.0
    e_ra = (
        pd.to_numeric(out["E_RA"], errors="coerce").to_numpy(dtype=float)
        if "E_RA" in out.columns
        else np.full(len(out), np.nan)
    )
    e_dec = (
        pd.to_numeric(out["E_DEC"], errors="coerce").to_numpy(dtype=float)
        if "E_DEC" in out.columns
        else np.full(len(out), np.nan)
    )
    ra_err_s = pd.to_numeric(out["RA_error"], errors="coerce").to_numpy(dtype=float)
    dec_err_as = pd.to_numeric(out["Dec_error"], errors="coerce").to_numpy(dtype=float)

    from_ra = np.isfinite(ra_err_s) & (ra_err_s > 0.0)
    from_dec = np.isfinite(dec_err_as) & (dec_err_as > 0.0)
    need_ra = ~(np.isfinite(e_ra) & (e_ra > 0.0))
    need_dec = ~(np.isfinite(e_dec) & (e_dec > 0.0))
    e_ra = np.where(need_ra & from_ra, ra_err_s * 15.0 / 3600.0, e_ra)
    e_dec = np.where(need_dec & from_dec, dec_err_as / 3600.0, e_dec)

    # Back-fill native psrcat error columns when only E_* were supplied.
    out["RA_error"] = np.where(
        np.isfinite(ra_err_s) & (ra_err_s > 0.0),
        ra_err_s,
        np.where(np.isfinite(e_ra) & (e_ra > 0.0), e_ra * 3600.0 / 15.0, np.nan),
    )
    out["Dec_error"] = np.where(
        np.isfinite(dec_err_as) & (dec_err_as > 0.0),
        dec_err_as,
        np.where(np.isfinite(e_dec) & (e_dec > 0.0), e_dec * 3600.0, np.nan),
    )

    e_ra = np.where(np.isfinite(e_ra) & (e_ra > 0.0), e_ra, err_deg)
    e_dec = np.where(np.isfinite(e_dec) & (e_dec > 0.0), e_dec, err_deg)
    out["E_RA"] = e_ra
    out["E_DEC"] = e_dec
    out["class_native"] = "pulsar"

    keep = [c for c in ATNF_LOAD_COLUMNS if c in out.columns]
    out = out.loc[:, keep].copy()
    ok = np.isfinite(out["RA"].to_numpy(dtype=float)) & np.isfinite(
        out["DEC"].to_numpy(dtype=float)
    )
    return out.loc[ok].reset_index(drop=True)


def load_atnf_catalog(path: Path | str | None = None) -> pd.DataFrame:
    """Load the ATNF Pulsar Catalogue for cross-matching.

    Accepts the official ``psrcat.db``, or parquet/CSV with ``RA``/``DEC``
    (degrees) and ``Name`` (or ``PSRJ``/``PSRB``). Positions prefer ``RAJ``/
    ``DECJ``; ecliptic ``ELONG``/``ELAT`` are converted to ICRS when equatorial
    coords are absent. Last-digit errors on ``RAJ``/``DECJ`` become psrcat
    ``RA_error`` (seconds of time) and ``Dec_error`` (arcsec), stored also as
    ``E_RA``/``E_DEC`` in degrees (1″ fallback when missing). Every row gets
    ``class_native="pulsar"``.

    Parameters
    ----------
    path
        Catalog path. Defaults to
        :data:`~lwa_catalog.constants.ATNF_DEFAULT_PATH`.
    """
    catalog_path = Path(ATNF_DEFAULT_PATH if path is None else path)
    if not catalog_path.is_file():
        msg = (
            f"ATNF catalog not found: {catalog_path}. "
            "Download with download_atnf_catalog()."
        )
        raise FileNotFoundError(msg)

    suffixes = "".join(catalog_path.suffixes).lower()
    if suffixes.endswith(".parquet"):
        df = pd.read_parquet(catalog_path)
    elif suffixes.endswith(".csv") or suffixes.endswith(".csv.gz"):
        df = pd.read_csv(catalog_path)
    else:
        df = _parse_psrcat_db(catalog_path)
    return _finalize_atnf_frame(df)


def select_unique_atnf_matches(meta_flags: pd.DataFrame) -> pd.DataFrame:
    """Return meta rows with exactly one ATNF match (``n_atnf == 1``)."""
    if meta_flags.empty or "n_atnf" not in meta_flags.columns:
        return meta_flags.iloc[0:0].copy()
    return meta_flags.loc[meta_flags["n_atnf"] == 1].copy()


def _empty_summary() -> dict[str, float | int]:
    return {
        "n_lwa_target": 0,
        "n_atnf_footprint": 0,
        "n_meta_matched": 0,
        "match_completeness": float("nan"),
        "n_meta_unique": 0,
        "unique_match_fraction": float("nan"),
        "n_atnf_matched": 0,
        "atnf_recovery": float("nan"),
        "n_atnf_oversplit": 0,
        "n_meta_multi_atnf": 0,
        "meta_atnf_hits_max": 0,
    }


def _footprint_filter_atnf(
    atnf: pd.DataFrame,
    lwa: pd.DataFrame,
    *,
    dec_min_deg: float | None,
) -> pd.DataFrame:
    """Keep ATNF rows inside the LWA Dec range (with a small pad)."""
    if atnf.empty:
        return atnf.copy()
    out = atnf
    if dec_min_deg is not None:
        dec = pd.to_numeric(out["DEC"], errors="coerce").to_numpy(dtype=float)
        out = out.loc[np.isfinite(dec) & (dec >= float(dec_min_deg))].copy()
    if lwa.empty or "DEC" not in lwa.columns:
        return out.reset_index(drop=True)

    lwa_dec = pd.to_numeric(lwa["DEC"], errors="coerce")
    finite_lwa = lwa_dec[np.isfinite(lwa_dec.to_numpy(dtype=float))]
    if finite_lwa.empty:
        return out.iloc[0:0].copy()

    pad = 1.0  # degrees
    dec_min = float(finite_lwa.min()) - pad
    dec_max = float(finite_lwa.max()) + pad
    atnf_dec = pd.to_numeric(out["DEC"], errors="coerce").to_numpy(dtype=float)
    keep = np.isfinite(atnf_dec) & (atnf_dec >= dec_min) & (atnf_dec <= dec_max)
    return out.loc[keep].reset_index(drop=True)


def match_catalog_to_atnf(
    lwa_catalog: pd.DataFrame,
    atnf: pd.DataFrame | None = None,
    *,
    config: AtnfMatchConfig | None = None,
    lwa_match: pd.DataFrame | None = None,
) -> AtnfMatchResult:
    """Cross-match an LWA catalog against the ATNF Pulsar Catalogue.

    Matching uses ``associate_catalogs`` with configured
    :class:`~lwa_catalog.analyze.crossmatch_radius.CrossmatchRadiusSpec`
    radii. The reference side defaults to localization from per-source
    ``E_RA``/``E_DEC`` (psrcat ``RA_error``/``Dec_error``); the LWA side
    defaults to beam mode. Sky position prefers ``match_RA`` / ``match_DEC``
    when present.
    """
    cfg = config or AtnfMatchConfig()
    warnings: list[str] = []

    if atnf is None:
        atnf = load_atnf_catalog(cfg.catalog_path)

    target = lwa_catalog
    n_lwa_target = len(target)
    if n_lwa_target == 0:
        warnings.append("LWA target catalog is empty")
        return AtnfMatchResult(
            summary=_empty_summary(),
            meta_flags=pd.DataFrame(
                columns=[
                    "meta_id",
                    "RA",
                    "DEC",
                    "n_atnf",
                    "atnf_positions",
                    "matched",
                ]
            ),
            atnf_flags=pd.DataFrame(
                columns=[
                    "atnf_pos",
                    "Name",
                    "RA",
                    "DEC",
                    "Type",
                    "n_meta",
                    "meta_ids",
                    "oversplit",
                ]
            ),
            atnf_footprint=pd.DataFrame(),
            warnings=warnings,
        )

    footprint = _footprint_filter_atnf(atnf, target, dec_min_deg=cfg.dec_min_deg)
    if len(footprint) < len(atnf):
        warnings.append(
            f"Dec footprint kept {len(footprint):,} / {len(atnf):,} ATNF rows"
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

    n_atnf_footprint = len(footprint)
    meta_hits: dict[int, list[int]] = {}
    atnf_hits: dict[int, list[int]] = {}
    if not resolved_lwa_match.empty and not ref_match.empty:
        meta_hits, _ = associate_catalogs(resolved_lwa_match, ref_match)
        atnf_hits, _ = associate_catalogs(ref_match, resolved_lwa_match)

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
        match_ra, match_dec = resolve_match_coordinates(row)
        record: dict = {
            "RA": row.get("RA", np.nan),
            "DEC": row.get("DEC", np.nan),
            "match_RA": match_ra,
            "match_DEC": match_dec,
            "n_atnf": n_hit,
            "atnf_positions": list(hit_ref),
            "matched": n_hit >= 1,
        }
        if "match_source" in target.columns:
            record["match_source"] = row.get("match_source", "LWA")
        for col in ("BMAJ_precise", "BMAJ", "BMAJ_match", "match_sigma_deg"):
            if col in target.columns:
                record[col] = row.get(col, np.nan)
        if has_meta_id:
            record["meta_id"] = row.get("meta_id", np.nan)
        meta_records.append(record)

    meta_flags = pd.DataFrame(meta_records)
    cols = [
        "meta_id",
        "RA",
        "DEC",
        "match_RA",
        "match_DEC",
        "n_atnf",
        "atnf_positions",
        "matched",
    ]
    if "match_source" in meta_flags.columns:
        cols.insert(5, "match_source")
    for col in ("BMAJ_precise", "BMAJ", "BMAJ_match", "match_sigma_deg"):
        if col in meta_flags.columns:
            cols.insert(-3, col)
    if "meta_id" not in meta_flags.columns:
        cols = [c for c in cols if c != "meta_id"]
    if not meta_flags.empty:
        meta_flags = meta_flags[cols]

    atnf_records: list[dict] = []
    for pos in range(len(footprint)):
        row = footprint.iloc[pos]
        hit_meta = atnf_hits.get(pos, [])
        n_meta = len(hit_meta)
        meta_ids: list[object] = []
        if has_meta_id:
            for mpos in hit_meta:
                midx = match_pos_to_index.get(mpos)
                if midx is not None:
                    meta_ids.append(target.loc[midx, "meta_id"])
        atnf_records.append(
            {
                "atnf_pos": pos,
                "Name": row.get("Name", ""),
                "RA": row["RA"],
                "DEC": row["DEC"],
                "Type": row.get("Type", ""),
                "P0_s": row.get("P0_s", np.nan),
                "DM": row.get("DM", np.nan),
                "Dist_kpc": row.get("Dist_kpc", np.nan),
                "n_meta": n_meta,
                "meta_ids": meta_ids,
                "oversplit": n_meta > 1,
            }
        )

    atnf_cols = [
        "atnf_pos",
        "Name",
        "RA",
        "DEC",
        "Type",
        "P0_s",
        "DM",
        "Dist_kpc",
        "n_meta",
        "meta_ids",
        "oversplit",
    ]
    if not has_meta_id:
        atnf_cols = [c for c in atnf_cols if c != "meta_ids"]
    if atnf_records:
        atnf_flags = pd.DataFrame(atnf_records)[atnf_cols]
    else:
        atnf_flags = pd.DataFrame(columns=atnf_cols)

    n_meta_matched = int(meta_flags["matched"].sum()) if not meta_flags.empty else 0
    n_meta_unique = int((meta_flags["n_atnf"] == 1).sum()) if not meta_flags.empty else 0
    n_atnf_matched = int((atnf_flags["n_meta"] > 0).sum()) if not atnf_flags.empty else 0
    n_atnf_oversplit = (
        int(atnf_flags["oversplit"].sum()) if not atnf_flags.empty else 0
    )
    n_meta_multi = int((meta_flags["n_atnf"] > 1).sum()) if not meta_flags.empty else 0
    meta_hits_max = int(meta_flags["n_atnf"].max()) if not meta_flags.empty else 0

    summary: dict[str, float | int] = {
        "n_lwa_target": n_lwa_target,
        "n_atnf_footprint": n_atnf_footprint,
        "n_meta_matched": n_meta_matched,
        "match_completeness": n_meta_matched / n_lwa_target,
        "n_meta_unique": n_meta_unique,
        "unique_match_fraction": n_meta_unique / n_lwa_target,
        "n_atnf_matched": n_atnf_matched,
        "atnf_recovery": (
            n_atnf_matched / n_atnf_footprint if n_atnf_footprint else float("nan")
        ),
        "n_atnf_oversplit": n_atnf_oversplit,
        "n_meta_multi_atnf": n_meta_multi,
        "meta_atnf_hits_max": meta_hits_max,
    }

    return AtnfMatchResult(
        summary=summary,
        meta_flags=meta_flags,
        atnf_flags=atnf_flags,
        atnf_footprint=footprint,
        warnings=warnings,
    )


def summarize_atnf_match(result: AtnfMatchResult) -> str:
    """Return a multi-line text summary suitable for notebook printout."""
    s = result.summary
    lines = [
        f"LWA target rows:               {int(s['n_lwa_target']):6d}",
        f"ATNF footprint (Dec box):      {int(s['n_atnf_footprint']):6d}",
        f"Meta matched (>=1 ATNF):       {int(s['n_meta_matched']):6d}",
        f"Match completeness:            {s['match_completeness']:.3f}",
        f"Meta unique match (n=1):       {int(s['n_meta_unique']):6d}",
        f"Unique match fraction:         {s['unique_match_fraction']:.3f}",
        f"ATNF matched (>=1 meta):       {int(s['n_atnf_matched']):6d}",
        f"ATNF recovery:                 {s['atnf_recovery']:.3f}",
        f"ATNF over-split (n_meta>1):    {int(s['n_atnf_oversplit']):6d}",
        f"Meta multi-ATNF (n>1):         {int(s['n_meta_multi_atnf']):6d}",
        f"Max ATNF hits per meta:        {int(s['meta_atnf_hits_max']):6d}",
        "",
        "ATNF: Manchester et al. 2005; E_RA/E_DEC from psrcat RA_error/Dec_error.",
    ]
    if result.warnings:
        lines.append("")
        lines.append("Warnings:")
        lines.extend(f"  - {w}" for w in result.warnings)
    return "\n".join(lines)
