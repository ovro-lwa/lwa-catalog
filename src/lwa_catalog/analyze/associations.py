"""Long-form metacatalog↔survey associations for classification aggregation.

Crossmatch notebooks write matches into ``metacatalog_associations.parquet`` via
replace-by-``catalog``. For radio surveys attached with PUMA ranking, the gate
is ``puma_p_{band} >=`` threshold (default 0.8) when that column exists; older
tables without ``puma_p_*`` still use forward-unique ``n_assoc_{band} == 1``.
Optical / X-ray / other match notebooks can pass ``ranking="puma"`` to
:func:`association_rows_from_match` for the same positional accept gate among
neighbors (library default remains ``ranking="unique"`` / ``n_* == 1``).
Harmonized labels and conflict flags are computed at aggregation time, not at
write.

``class_harmonized`` is a physical-object taxonomy (star, galaxy, agn, …).
Radio-survey association rows (``RADIO_ASSOCIATION_CATALOGS``) remain domain
evidence for census / Venn plots but contribute an empty harmonized label.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal

import numpy as np
import pandas as pd
from astropy import units as u
from astropy.coordinates import SkyCoord

from lwa_catalog.analyze.puma_bayes import (
    PumaBayesConfig,
    footprint_overlap_sr,
    iso_sigma_from_errors,
    scaled_density,
    score_neighbors,
    sigma_1d_deg_from_bmaj,
)
from lwa_catalog.constants import (
    ATNF_POSITION_ERROR_DEFAULT_ARCSEC,
    ERASS3_POSITION_ERROR_DEFAULT_ARCSEC,
    FREUND2022_POSITION_ERROR_DEFAULT_ARCSEC,
    MILLIQUAS_POSITION_ERROR_DEFAULT_ARCSEC,
    NEDLVS_CATALOG_POSITION_SIGMA_ARCSEC,
    RFC_POSITION_ERROR_DEFAULT_ARCSEC,
    TWORXS_POSITION_ERROR_DEFAULT_ARCSEC,
    UNVEIL_POSITION_ERROR_DEFAULT_ARCSEC,
    VLASS_BMAJ_ARCSEC,
)
from lwa_catalog.io import read_table, write_table
from lwa_catalog.paths import CatalogLayout

# Default isotropic ref 1σ (arcsec) when E_RA/E_DEC / POS_ERR are missing.
_MATCH_REF_SIG_DEFAULT_ARCSEC: dict[str, float] = {
    "eRASS3": ERASS3_POSITION_ERROR_DEFAULT_ARCSEC,
    "Freund2022": FREUND2022_POSITION_ERROR_DEFAULT_ARCSEC,
    "2RXS": TWORXS_POSITION_ERROR_DEFAULT_ARCSEC,
    "MilliQuas": MILLIQUAS_POSITION_ERROR_DEFAULT_ARCSEC,
    "NEDLVS": NEDLVS_CATALOG_POSITION_SIGMA_ARCSEC,
    "UNVEIL": UNVEIL_POSITION_ERROR_DEFAULT_ARCSEC,
    "RFC": RFC_POSITION_ERROR_DEFAULT_ARCSEC,
    "ATNF": ATNF_POSITION_ERROR_DEFAULT_ARCSEC,
    "RedMaPPer": 10.0,
    "Xu2022": 60.0,
    "TeVCat": 60.0,
    "MCXC": 60.0,
    "VLASS": VLASS_BMAJ_ARCSEC,
}

ASSOCIATION_REQUIRED_COLUMNS: tuple[str, ...] = (
    "meta_id",
    "catalog",
    "ref_id",
    "ref_ra",
    "ref_dec",
    "class_native",
    "sep_arcsec",
    "n_ref",
)

# Documented examples of native → harmonized mapping (actual logic is
# catalog-aware in :func:`harmonize_class_native`). Radio surveys are omitted
# here: they map to ``""`` (domain evidence only, not a physical class).
HARMONIZED_CLASS_MAP: dict[str, str] = {
    "Freund2022": "star",
    "S": "star",  # MilliQuas primary (Xu Class S is handled via catalog)
    "Q": "agn",
    "A": "agn",
    "B": "agn",
    "K": "agn",
    "N": "agn",
    "blazar": "agn",
    "NEDLVS": "galaxy",
    "G": "galaxy",
    "Xu2022": "cluster",
    "RedMaPPer": "cluster",
    "2RXS": "xray",
    "eRASS3": "xray",
    "TeVCat": "tev",
    "ATNF": "pulsar",
    "pulsar": "pulsar",
    # RFC NED ``type`` examples (actual logic is catalog-aware for RFC).
    "QSO": "agn",
    "QSOc": "agn",
    "BLLac": "agn",
    "BZ": "agn",
    "BZc": "agn",
    "GClstr": "cluster",
    "XrayS": "xray",
}

RADIO_ASSOCIATION_CATALOGS: tuple[str, ...] = (
    "VLSSR",
    "NVSS",
    "RACSmid",
    "RACSlow2",
    "RACShigh",
    "VLASS",
    "LoDeSS",
    "GLEAM",
)


@dataclass(frozen=True, slots=True)
class CatalogAssociationSpec:
    """How to extract unique association rows from a match-result footprint."""

    catalog: str
    id_column: str
    positions_col: str
    n_col: str
    class_column: str | None = None
    class_fallback_columns: tuple[str, ...] = ()
    class_detail_column: str | None = None
    id_fallback_columns: tuple[str, ...] = ()
    # Optional footprint columns for stored association positions (default RA/DEC).
    ref_ra_column: str = "RA"
    ref_dec_column: str = "DEC"


# Specs used by crossmatch notebooks (stable ``catalog`` ids).
ASSOCIATION_SPEC_MILLIQUAS = CatalogAssociationSpec(
    catalog="MilliQuas",
    id_column="Name",
    positions_col="milliquas_positions",
    n_col="n_milliquas",
    class_column="class_primary",
    class_fallback_columns=("Type",),
    class_detail_column="class_label",
)
ASSOCIATION_SPEC_NEDLVS = CatalogAssociationSpec(
    catalog="NEDLVS",
    id_column="objname",
    positions_col="nedlvs_positions",
    n_col="n_nedlvs",
    class_column="objtype",
)
ASSOCIATION_SPEC_UNVEIL = CatalogAssociationSpec(
    catalog="UNVEIL",
    id_column="Component_name_vlass",
    positions_col="unveil_positions",
    n_col="n_unveil",
    class_column="class_primary",
    # Match on VLASS2 RA/DEC; store UNIONS optical host in associations.
    ref_ra_column="ALPHA_J2000_unions",
    ref_dec_column="DELTA_J2000_unions",
)
ASSOCIATION_SPEC_ERASS3 = CatalogAssociationSpec(
    catalog="eRASS3",
    id_column="LS10_OBJID",
    positions_col="erass3_positions",
    n_col="n_erass3",
    class_column="class_gal_exgal",
    id_fallback_columns=("main_id_simbad",),
)
ASSOCIATION_SPEC_FREUND2022 = CatalogAssociationSpec(
    catalog="Freund2022",
    id_column="2RXS",
    positions_col="freund2022_positions",
    n_col="n_freund2022",
    class_column=None,
)
ASSOCIATION_SPEC_XU2022 = CatalogAssociationSpec(
    catalog="Xu2022",
    id_column="RXGCC",
    positions_col="xu2022_positions",
    n_col="n_xu2022",
    class_column="Class",
)
ASSOCIATION_SPEC_MCXC = CatalogAssociationSpec(
    catalog="MCXC",
    id_column="common_name",
    positions_col="mcxc_positions",
    n_col="n_mcxc",
    class_column="class_native",
    id_fallback_columns=("AName", "OName", "MCXC"),
    class_detail_column="name_aliases",
)
ASSOCIATION_SPEC_REDMAPPER = CatalogAssociationSpec(
    catalog="RedMaPPer",
    id_column="NAME",
    positions_col="redmapper_positions",
    n_col="n_redmapper",
    class_column="class_native",
    id_fallback_columns=("ID",),
)
ASSOCIATION_SPEC_TWORXS = CatalogAssociationSpec(
    catalog="2RXS",
    id_column="2RXS",
    positions_col="tworxs_positions",
    n_col="n_2rxs",
    class_column=None,
)
ASSOCIATION_SPEC_TEVCAT = CatalogAssociationSpec(
    catalog="TeVCat",
    id_column="tevcat_name",
    positions_col="tevcat_positions",
    n_col="n_tevcat",
    class_column="source_type",
    id_fallback_columns=("canonical_name", "id"),
)
ASSOCIATION_SPEC_RFC = CatalogAssociationSpec(
    catalog="RFC",
    id_column="Name",
    positions_col="rfc_positions",
    n_col="n_rfc",
    class_column="type",
    id_fallback_columns=("Comnam",),
)
ASSOCIATION_SPEC_ATNF = CatalogAssociationSpec(
    catalog="ATNF",
    id_column="Name",
    positions_col="atnf_positions",
    n_col="n_atnf",
    class_column="class_native",
    id_fallback_columns=("PSRJ", "PSRB"),
    class_detail_column="Type",
)


def ra_dec_key(ra: float, dec: float) -> str:
    """Stable string key from degrees for catalogs without a name column."""
    return f"{float(ra):.6f},{float(dec):.6f}"


def empty_associations_frame() -> pd.DataFrame:
    """Return an empty associations table with the required schema."""
    return pd.DataFrame(
        {
            "meta_id": pd.Series(dtype="int64"),
            "catalog": pd.Series(dtype="string"),
            "ref_id": pd.Series(dtype="string"),
            "ref_ra": pd.Series(dtype="float64"),
            "ref_dec": pd.Series(dtype="float64"),
            "class_native": pd.Series(dtype="string"),
            "sep_arcsec": pd.Series(dtype="float64"),
            "n_ref": pd.Series(dtype="int64"),
        }
    )


def validate_associations(df: pd.DataFrame) -> None:
    """Raise ``ValueError`` if required association columns are missing."""
    missing = [c for c in ASSOCIATION_REQUIRED_COLUMNS if c not in df.columns]
    if missing:
        msg = f"associations table missing required columns: {missing}"
        raise ValueError(msg)


def _as_str(value: object) -> str:
    if value is None or (isinstance(value, float) and not np.isfinite(value)):
        return ""
    if isinstance(value, (bytes, bytearray)):
        return bytes(value).decode("utf-8", errors="replace").strip()
    text = str(value).strip()
    if text.lower() in {"nan", "none", "<na>", "nat"}:
        return ""
    return text


def _sep_arcsec(meta_ra: float, meta_dec: float, ref_ra: float, ref_dec: float) -> float:
    if not all(np.isfinite(v) for v in (meta_ra, meta_dec, ref_ra, ref_dec)):
        return float("nan")
    meta = SkyCoord(ra=meta_ra * u.deg, dec=meta_dec * u.deg)
    ref = SkyCoord(ra=ref_ra * u.deg, dec=ref_dec * u.deg)
    return float(meta.separation(ref).arcsec)


def _ref_id_from_hit(hit: pd.Series, spec: CatalogAssociationSpec, ra: float, dec: float) -> str:
    for col in (spec.id_column, *spec.id_fallback_columns):
        if col in hit.index:
            text = _as_str(hit.get(col))
            if text:
                return text
    if np.isfinite(ra) and np.isfinite(dec):
        return ra_dec_key(ra, dec)
    return spec.catalog


def _class_native_from_hit(hit: pd.Series, spec: CatalogAssociationSpec) -> str:
    """Resolve native class; eRASS3 encodes blazar / gal-exgal specially."""
    if spec.catalog == "eRASS3":
        blazar = hit.get("is_blazar_in_simbad")
        if blazar is True or (isinstance(blazar, str) and blazar.strip().lower() in {"true", "1"}):
            return "blazar"
        code = pd.to_numeric(hit.get("class_gal_exgal"), errors="coerce")
        if np.isfinite(code):
            return str(int(code))
        return spec.catalog

    columns: list[str] = []
    if spec.class_column:
        columns.append(spec.class_column)
    columns.extend(spec.class_fallback_columns)
    for col in columns:
        if col in hit.index:
            text = _as_str(hit.get(col))
            if text:
                return text
    return spec.catalog


def _flag_sky_coords(flag: pd.Series) -> tuple[float, float]:
    """Prefer cascaded ``match_RA``/``match_DEC`` when finite, else ``RA``/``DEC``."""
    mra = float(pd.to_numeric(flag.get("match_RA"), errors="coerce"))
    mdec = float(pd.to_numeric(flag.get("match_DEC"), errors="coerce"))
    if np.isfinite(mra) and np.isfinite(mdec):
        return mra, mdec
    return (
        float(pd.to_numeric(flag.get("RA"), errors="coerce")),
        float(pd.to_numeric(flag.get("DEC"), errors="coerce")),
    )


def _lwa_sig_deg_from_flags(
    meta_flags: pd.DataFrame,
    config: PumaBayesConfig,
) -> np.ndarray:
    """1σ LWA proxy from flag columns (beam proxy, else match_sigma, else ~6′ beam)."""
    n = len(meta_flags)
    for col in ("BMAJ_precise", "BMAJ", "BMAJ_match"):
        if col in meta_flags.columns:
            b = pd.to_numeric(meta_flags[col], errors="coerce").to_numpy(float)
            med = float(np.nanmedian(b)) if n else float("nan")
            if not np.isfinite(med) or med <= 0.0:
                med = 0.1
            b = np.where(np.isfinite(b) & (b > 0.0), b, med)
            return sigma_1d_deg_from_bmaj(
                b, f_beam=config.f_beam, sigma_sys_arcsec=config.sigma_sys_arcsec
            )
    if "match_sigma_deg" in meta_flags.columns:
        s = pd.to_numeric(meta_flags["match_sigma_deg"], errors="coerce").to_numpy(float)
        default = float(
            sigma_1d_deg_from_bmaj(
                np.array([0.1]),
                f_beam=config.f_beam,
                sigma_sys_arcsec=config.sigma_sys_arcsec,
            )[0]
        )
        return np.where(np.isfinite(s) & (s > 0.0), s, default)
    return sigma_1d_deg_from_bmaj(
        np.full(n, 0.1, dtype=float),
        f_beam=config.f_beam,
        sigma_sys_arcsec=config.sigma_sys_arcsec,
    )


def _footprint_sig_deg(footprint: pd.DataFrame, catalog: str) -> np.ndarray:
    """Isotropic ref 1σ (degrees) from POS_ERR / E_RA·E_DEC / catalog default."""
    default_as = float(_MATCH_REF_SIG_DEFAULT_ARCSEC.get(catalog, 3.0))
    default_deg = default_as / 3600.0
    n = len(footprint)
    if "POS_ERR" in footprint.columns:
        # eRASS:3 Main POS_ERR is arcsec.
        pos = pd.to_numeric(footprint["POS_ERR"], errors="coerce").to_numpy(float)
        out = np.full(n, default_deg, dtype=float)
        ok = np.isfinite(pos) & (pos > 0.0)
        out[ok] = pos[ok] / 3600.0
        return out
    if "E_RA" in footprint.columns and "E_DEC" in footprint.columns:
        return iso_sigma_from_errors(
            pd.to_numeric(footprint["E_RA"], errors="coerce").to_numpy(float),
            pd.to_numeric(footprint["E_DEC"], errors="coerce").to_numpy(float),
            default_deg,
        )
    return np.full(n, default_deg, dtype=float)


def _hit_ref_coords(
    hit: pd.Series,
    spec: CatalogAssociationSpec,
) -> tuple[float, float]:
    ref_ra = float(pd.to_numeric(hit.get(spec.ref_ra_column), errors="coerce"))
    ref_dec = float(pd.to_numeric(hit.get(spec.ref_dec_column), errors="coerce"))
    if not (np.isfinite(ref_ra) and np.isfinite(ref_dec)):
        ref_ra = float(pd.to_numeric(hit.get("RA"), errors="coerce"))
        ref_dec = float(pd.to_numeric(hit.get("DEC"), errors="coerce"))
    return ref_ra, ref_dec


def _association_record_from_hit(
    flag: pd.Series,
    hit: pd.Series,
    spec: CatalogAssociationSpec,
    *,
    meta_ra: float,
    meta_dec: float,
    puma_p: float | None = None,
) -> dict[str, Any]:
    ref_ra, ref_dec = _hit_ref_coords(hit, spec)
    class_native = _class_native_from_hit(hit, spec)
    row: dict[str, Any] = {
        "meta_id": int(flag["meta_id"]),
        "catalog": spec.catalog,
        "ref_id": _ref_id_from_hit(hit, spec, ref_ra, ref_dec),
        "ref_ra": ref_ra,
        "ref_dec": ref_dec,
        "class_native": class_native,
        "sep_arcsec": _sep_arcsec(meta_ra, meta_dec, ref_ra, ref_dec),
        "n_ref": 1,
    }
    if spec.class_detail_column and spec.class_detail_column in hit.index:
        detail = _as_str(hit.get(spec.class_detail_column))
        if detail:
            row["class_native_detail"] = detail
    if puma_p is not None and np.isfinite(puma_p):
        row["puma_p"] = float(puma_p)
    return row


def association_rows_from_match(
    meta_flags: pd.DataFrame,
    footprint: pd.DataFrame,
    spec: CatalogAssociationSpec,
    *,
    ranking: Literal["unique", "puma"] = "unique",
    puma_config: PumaBayesConfig | None = None,
    prob_thresh: float | None = None,
) -> pd.DataFrame:
    """Build association rows from match ``meta_flags`` + footprint.

    Parameters
    ----------
    ranking
        ``"unique"`` (default): keep ``n_col == 1`` and the first position index
        (legacy). ``"puma"``: among all neighbors in ``positions_col``, store the
        best positional ``P(H|D)`` when ``P >=`` threshold (default 0.8).
    puma_config / prob_thresh
        Used only when ``ranking="puma"``. ``prob_thresh`` overrides
        ``puma_config.prob_thresh`` when set.
    """
    if ranking not in ("unique", "puma"):
        raise ValueError(f"ranking must be 'unique' or 'puma', got {ranking!r}")
    if meta_flags is None or meta_flags.empty:
        return empty_associations_frame()
    if "meta_id" not in meta_flags.columns:
        msg = "meta_flags missing meta_id column"
        raise ValueError(msg)
    if spec.n_col not in meta_flags.columns:
        msg = f"meta_flags missing n-count column {spec.n_col!r}"
        raise ValueError(msg)
    if spec.positions_col not in meta_flags.columns:
        msg = f"meta_flags missing positions column {spec.positions_col!r}"
        raise ValueError(msg)
    if footprint is None or footprint.empty:
        return empty_associations_frame()

    fp = footprint.reset_index(drop=True)

    if ranking == "unique":
        work = meta_flags.loc[
            pd.to_numeric(meta_flags[spec.n_col], errors="coerce").fillna(0).astype(int)
            == 1
        ]
        if work.empty:
            return empty_associations_frame()
        records: list[dict[str, Any]] = []
        for _, flag in work.iterrows():
            positions = flag.get(spec.positions_col, [])
            if not isinstance(positions, (list, tuple)) or not positions:
                continue
            pos = int(positions[0])
            if pos < 0 or pos >= len(fp):
                continue
            meta_ra, meta_dec = _flag_sky_coords(flag)
            records.append(
                _association_record_from_hit(
                    flag,
                    fp.iloc[pos],
                    spec,
                    meta_ra=meta_ra,
                    meta_dec=meta_dec,
                )
            )
        if not records:
            return empty_associations_frame()
        out = pd.DataFrame.from_records(records)
        validate_associations(out)
        return out.reset_index(drop=True)

    cfg = puma_config or PumaBayesConfig()
    thresh = float(cfg.prob_thresh if prob_thresh is None else prob_thresh)
    if not (0.0 < thresh <= 1.0):
        raise ValueError("prob_thresh must be in (0, 1]")

    work = meta_flags.loc[
        pd.to_numeric(meta_flags[spec.n_col], errors="coerce").fillna(0).astype(int) >= 1
    ].copy()
    if work.empty:
        return empty_associations_frame()

    # Build hit map + coordinate arrays for score_neighbors.
    hits: dict[int, list[int]] = {}
    base_ra = np.empty(len(work), dtype=float)
    base_dec = np.empty(len(work), dtype=float)
    work = work.reset_index(drop=True)
    for i, flag in work.iterrows():
        positions = flag.get(spec.positions_col, [])
        js: list[int] = []
        if isinstance(positions, (list, tuple)):
            for p in positions:
                jj = int(p)
                if 0 <= jj < len(fp):
                    js.append(jj)
        hits[int(i)] = js
        base_ra[i], base_dec[i] = _flag_sky_coords(flag)

    base_sig = _lwa_sig_deg_from_flags(work, cfg)
    # Footprint coords for scoring use RA/DEC (match geometry); stored ref may
    # still come from spec.ref_* columns in the record builder.
    other_ra = pd.to_numeric(fp["RA"], errors="coerce").to_numpy(float)
    other_dec = pd.to_numeric(fp["DEC"], errors="coerce").to_numpy(float)
    other_sig = _footprint_sig_deg(fp, spec.catalog)

    dens_base = pd.DataFrame({"RA": base_ra, "DEC": base_dec})
    dens_other = pd.DataFrame({"RA": other_ra, "DEC": other_dec})
    nu_base = max(float(scaled_density(dens_base, cfg.ra_lim, cfg.dec_lim)), 1.0)
    nu_other = max(float(scaled_density(dens_other, cfg.ra_lim, cfg.dec_lim)), 1.0)
    omega = footprint_overlap_sr(cfg.dec_lim)
    scores = score_neighbors(
        base_ra,
        base_dec,
        base_sig,
        other_ra,
        other_dec,
        other_sig,
        hits,
        nu_base=nu_base,
        nu_other=nu_other,
        omega_overlap_sr=omega,
        config=cfg,
    )

    records = []
    for i, flag in work.iterrows():
        j_best = int(scores.best_j[i])
        p_best = float(scores.best_p[i])
        if j_best < 0 or not np.isfinite(p_best) or p_best < thresh:
            continue
        meta_ra, meta_dec = float(base_ra[i]), float(base_dec[i])
        records.append(
            _association_record_from_hit(
                flag,
                fp.iloc[j_best],
                spec,
                meta_ra=meta_ra,
                meta_dec=meta_dec,
                puma_p=p_best,
            )
        )

    if not records:
        return empty_associations_frame()
    out = pd.DataFrame.from_records(records)
    validate_associations(out)
    return out.reset_index(drop=True)


def association_rows_from_survey_attach(
    meta_df: pd.DataFrame,
    band: str,
    *,
    prob_thresh: float | None = None,
) -> pd.DataFrame:
    """Build radio-survey association rows from an attached metacatalog.

    When ``puma_p_{band}`` is present, keep rows with
    ``puma_p_{band} >=`` *prob_thresh* (default
    :attr:`PumaBayesConfig.prob_thresh`) and a finite stored survey position.
    Otherwise fall back to forward-unique ``n_assoc_{band} == 1`` (legacy
    tables). Uses ``RA_{band}``/``DEC_{band}`` when present, else
    ``match_RA``/``match_DEC`` when ``match_source`` equals *band*, else LWA
    ``RA``/``DEC``. ``class_native`` is the band name. ``ref_id`` prefers
    ``Component_name`` / ``Source_id`` columns when present, else a RA/DEC key.
    When ``puma_p_{band}`` exists it is copied onto output rows as ``puma_p``.
    """
    if meta_df is None or meta_df.empty:
        return empty_associations_frame()
    if "meta_id" not in meta_df.columns:
        msg = "meta_df missing meta_id column"
        raise ValueError(msg)

    n_col = f"n_assoc_{band}"
    puma_col = f"puma_p_{band}"
    if n_col not in meta_df.columns and puma_col not in meta_df.columns:
        return empty_associations_frame()

    thresh = float(PumaBayesConfig().prob_thresh if prob_thresh is None else prob_thresh)
    if not (0.0 < thresh <= 1.0):
        raise ValueError("prob_thresh must be in (0, 1]")

    ra_band = f"RA_{band}"
    dec_band = f"DEC_{band}"

    if puma_col in meta_df.columns:
        p = pd.to_numeric(meta_df[puma_col], errors="coerce")
        gate = np.isfinite(p.to_numpy(float)) & (p.to_numpy(float) >= thresh)
        if ra_band in meta_df.columns:
            ra_ok = np.isfinite(
                pd.to_numeric(meta_df[ra_band], errors="coerce").to_numpy(float)
            )
            gate = gate & ra_ok
        work = meta_df.loc[gate].copy()
    elif n_col in meta_df.columns:
        work = meta_df.loc[
            pd.to_numeric(meta_df[n_col], errors="coerce").fillna(0).astype(int) == 1
        ].copy()
    else:
        return empty_associations_frame()

    if work.empty:
        return empty_associations_frame()

    records: list[dict[str, Any]] = []
    for _, row in work.iterrows():
        meta_ra = float(pd.to_numeric(row.get("RA"), errors="coerce"))
        meta_dec = float(pd.to_numeric(row.get("DEC"), errors="coerce"))
        ref_ra = float("nan")
        ref_dec = float("nan")
        if ra_band in work.columns and dec_band in work.columns:
            ref_ra = float(pd.to_numeric(row.get(ra_band), errors="coerce"))
            ref_dec = float(pd.to_numeric(row.get(dec_band), errors="coerce"))
        if (not np.isfinite(ref_ra) or not np.isfinite(ref_dec)) and "match_source" in work.columns:
            if _as_str(row.get("match_source")) == band:
                ref_ra = float(pd.to_numeric(row.get("match_RA"), errors="coerce"))
                ref_dec = float(pd.to_numeric(row.get("match_DEC"), errors="coerce"))
        if not np.isfinite(ref_ra) or not np.isfinite(ref_dec):
            # PUMA accept requires a stored survey position; skip orphans.
            if puma_col in work.columns:
                continue
            ref_ra, ref_dec = meta_ra, meta_dec

        ref_id = ""
        for col in (f"Component_name_{band}", "Component_name", f"Source_id_{band}", "Source_id"):
            if col in work.columns:
                ref_id = _as_str(row.get(col))
                if ref_id:
                    break
        if not ref_id:
            ref_id = ra_dec_key(ref_ra, ref_dec) if np.isfinite(ref_ra) else band

        rec: dict[str, Any] = {
            "meta_id": int(row["meta_id"]),
            "catalog": band,
            "ref_id": ref_id,
            "ref_ra": ref_ra,
            "ref_dec": ref_dec,
            "class_native": band,
            "sep_arcsec": _sep_arcsec(meta_ra, meta_dec, ref_ra, ref_dec),
            "n_ref": 1,
        }
        if puma_col in work.columns:
            rec["puma_p"] = float(pd.to_numeric(row.get(puma_col), errors="coerce"))
        records.append(rec)

    if not records:
        return empty_associations_frame()
    out = pd.DataFrame.from_records(records)
    validate_associations(out)
    return out.reset_index(drop=True)


def _resolve_associations_path(path_or_layout: Path | str | CatalogLayout) -> Path:
    if isinstance(path_or_layout, CatalogLayout):
        return path_or_layout.metacatalog_associations()
    return Path(path_or_layout)


def read_associations(path_or_layout: Path | str | CatalogLayout) -> pd.DataFrame:
    """Load associations Parquet; return empty schema frame if missing."""
    path = _resolve_associations_path(path_or_layout)
    if not path.is_file():
        return empty_associations_frame()
    df = read_table(path, as_pandas=True)
    validate_associations(df)
    return df.reset_index(drop=True)


def write_associations(
    path_or_layout: Path | str | CatalogLayout,
    df: pd.DataFrame,
) -> Path:
    """Rewrite the full associations table."""
    path = _resolve_associations_path(path_or_layout)
    if df is None or df.empty:
        out = empty_associations_frame()
    else:
        validate_associations(df)
        out = df.reset_index(drop=True)
    return write_table(out, path, include_extras=True)


def replace_catalog_associations(
    path_or_layout: Path | str | CatalogLayout,
    catalog: str,
    rows: pd.DataFrame,
) -> Path:
    """Replace all rows for *catalog* with *rows* (idempotent re-run).

    Empty *rows* drops prior rows for that catalog so stale associations do not
    linger after a zero-unique re-run.
    """
    catalog_id = str(catalog).strip()
    if not catalog_id:
        msg = "catalog must be a non-empty string"
        raise ValueError(msg)

    existing = read_associations(path_or_layout)
    if not existing.empty:
        kept = existing.loc[existing["catalog"].astype(str) != catalog_id].copy()
    else:
        kept = empty_associations_frame()

    if rows is None or rows.empty:
        incoming = empty_associations_frame()
    else:
        validate_associations(rows)
        incoming = rows.copy()
        incoming["catalog"] = catalog_id
        if not (incoming["n_ref"] == 1).all():
            msg = "association rows must have n_ref == 1"
            raise ValueError(msg)

    if kept.empty and incoming.empty:
        combined = empty_associations_frame()
    elif kept.empty:
        combined = incoming.reset_index(drop=True)
    elif incoming.empty:
        combined = kept.reset_index(drop=True)
    else:
        combined = pd.concat([kept, incoming], ignore_index=True)

    return write_associations(path_or_layout, combined)


def harmonize_class_native(catalog: str, class_native: str) -> str:
    """Map ``(catalog, class_native)`` to a coarse physical-object label.

    Radio-survey catalogs return ``""`` (domain evidence only). Conflict
    aggregation and class pies ignore empty labels.
    """
    cat = _as_str(catalog)
    native = _as_str(class_native)

    if cat in RADIO_ASSOCIATION_CATALOGS:
        return ""
    if cat == "Freund2022":
        return "star"
    if cat == "Xu2022":
        return "cluster"
    if cat == "MCXC":
        return "cluster"
    if cat == "RedMaPPer":
        return "cluster"
    if cat == "2RXS":
        return "xray"
    if cat == "TeVCat":
        # TeVCat ``source_type`` (Wakely & Horan 2008 + updates).
        key = native.upper()
        if key in {"HBL", "IBL", "FSRQ", "BLAZAR", "FRI"}:
            return "agn"
        if key in {"", "TEVCAT", "UNID", "DARK"}:
            return "tev"
        if key in {
            "PWN",
            "SHELL",
            "SNR/MOLEC. CLOUD",
            "COMPOSITE SNR",
            "PWN/TEV HALO",
            "TEV HALO",
            "SUPERBUBBLE",
            "PSR",
            "BINARY",
            "XRB",
            "MICROQUASAR",
            "MASSIVE STAR CLUSTER",
            "GRB",
        }:
            return "tev"
        return HARMONIZED_CLASS_MAP.get(native, "tev")
    if cat == "NEDLVS":
        return "galaxy"
    if cat == "MilliQuas":
        primary = native[:1].upper() if native else ""
        if primary == "S":
            return "star"
        if primary in {"Q", "A", "B", "K", "N"}:
            return "agn"
        return HARMONIZED_CLASS_MAP.get(native, "unknown")
    if cat == "UNVEIL":
        # RLAGN-derived class_primary from Zhong et al. 2025 §IV.
        key = native.strip().lower()
        if key == "agn":
            return "agn"
        if key == "galaxy":
            return "galaxy"
        return "galaxy" if native in {"", "UNVEIL"} else HARMONIZED_CLASS_MAP.get(native, "unknown")
    if cat == "RFC":
        # NED ``type`` from rfc_*_cross_match.txt (blank → unknown, not a class).
        if native in {"", "RFC"}:
            return "unknown"
        if native in {"QSO", "QSOc", "BLLac", "BZ", "BZc", "Q_Lens"}:
            return "agn"
        if native in {"G", "GPair", "GTrpl", "GGroup", "G_Lens", "PofG"}:
            return "galaxy"
        if native == "GClstr":
            return "cluster"
        if native in {"*", "Blue*", "Red*", "V*", "!V*", "!*"}:
            return "star"
        if native == "XrayS":
            return "xray"
        return HARMONIZED_CLASS_MAP.get(native, "unknown")
    if cat == "ATNF":
        return "pulsar"
    if cat == "eRASS3":
        if native.lower() == "blazar":
            return "agn"
        try:
            code = int(native)
        except (TypeError, ValueError):
            return "xray" if native in {"", "eRASS3"} else "unknown"
        if code < 0:
            return "star"
        if code > 0:
            return "galaxy"
        return "xray"

    if native in HARMONIZED_CLASS_MAP:
        return HARMONIZED_CLASS_MAP[native]
    if cat in HARMONIZED_CLASS_MAP:
        return HARMONIZED_CLASS_MAP[cat]
    return "unknown"


def harmonize_associations(assoc_df: pd.DataFrame) -> pd.DataFrame:
    """Return a copy with ``class_harmonized`` column filled."""
    if assoc_df is None or assoc_df.empty:
        out = empty_associations_frame()
        out["class_harmonized"] = pd.Series(dtype="string")
        return out
    validate_associations(assoc_df)
    out = assoc_df.copy()
    out["class_harmonized"] = [
        harmonize_class_native(str(c), str(n))
        for c, n in zip(out["catalog"], out["class_native"], strict=True)
    ]
    return out


def flag_association_conflicts(assoc_df: pd.DataFrame) -> pd.DataFrame:
    """Per-``meta_id`` conflict summary from harmonized labels.

    Returns columns ``meta_id``, ``n_associations``, ``n_harmonized``,
    ``harmonized_labels`` (sorted unique joined by ``,``), and ``conflict``
    (True when ≥2 distinct harmonized labels).
    """
    work = harmonize_associations(assoc_df)
    if work.empty:
        return pd.DataFrame(
            {
                "meta_id": pd.Series(dtype="int64"),
                "n_associations": pd.Series(dtype="int64"),
                "n_harmonized": pd.Series(dtype="int64"),
                "harmonized_labels": pd.Series(dtype="string"),
                "conflict": pd.Series(dtype="boolean"),
            }
        )

    rows: list[dict[str, Any]] = []
    for meta_id, group in work.groupby("meta_id", sort=True):
        labels = sorted({str(x) for x in group["class_harmonized"].tolist() if str(x)})
        rows.append(
            {
                "meta_id": int(meta_id),
                "n_associations": int(len(group)),
                "n_harmonized": int(len(labels)),
                "harmonized_labels": ",".join(labels),
                "conflict": len(labels) >= 2,
            }
        )
    return pd.DataFrame.from_records(rows)


def meta_ids_for_classes(
    assoc_df: pd.DataFrame,
    classes: str | Sequence[str],
    *,
    column: str = "class_harmonized",
    exclusive: bool = False,
    catalogs: Sequence[str] | None = None,
    exclude_conflicts: bool = False,
) -> np.ndarray:
    """Return sorted unique ``meta_id`` values matching crossmatch class labels.

    Parameters
    ----------
    assoc_df
        Long-form associations (typically after :func:`harmonize_associations`).
    classes
        One label or a sequence of labels to match in *column*.
    column
        Class column to match: ``class_harmonized`` (default) or ``class_native``.
    exclusive
        If False (default), keep any ``meta_id`` with ≥1 matching association.
        If True, keep only ``meta_id``s whose distinct *column* labels are a
        non-empty subset of *classes*.
    catalogs
        Optional association ``catalog`` filter (e.g. ``(\"MilliQuas\",)``).
    exclude_conflicts
        If True, drop ``meta_id``s with ≥2 distinct harmonized labels
        (:func:`flag_association_conflicts`).

    Returns
    -------
    np.ndarray
        Sorted unique integer ``meta_id`` values (empty if nothing matches).
    """
    if assoc_df is None or assoc_df.empty:
        return np.array([], dtype=np.int64)
    if "meta_id" not in assoc_df.columns:
        msg = "assoc_df missing meta_id column"
        raise ValueError(msg)
    if column == "class_harmonized":
        work = harmonize_associations(assoc_df)
    elif column not in assoc_df.columns:
        msg = f"assoc_df missing class column {column!r}"
        raise ValueError(msg)
    else:
        work = assoc_df

    if isinstance(classes, str):
        wanted = {classes}
    else:
        wanted = {str(c) for c in classes}
    if not wanted:
        return np.array([], dtype=np.int64)

    if catalogs is not None:
        cat_wanted = {str(c) for c in catalogs}
        work = work.loc[work["catalog"].astype(str).isin(cat_wanted)]
        if work.empty:
            return np.array([], dtype=np.int64)

    labels = work[column].map(lambda x: str(x) if pd.notna(x) else "")
    matched = work.loc[labels.isin(wanted)]
    if matched.empty:
        return np.array([], dtype=np.int64)

    if exclusive:
        # Distinct labels on *column* for each meta_id must be ⊆ wanted.
        keep: list[int] = []
        for meta_id, group in work.groupby("meta_id", sort=True):
            group_labels = {str(x) for x in group[column].tolist() if pd.notna(x) and str(x)}
            if group_labels and group_labels <= wanted:
                keep.append(int(meta_id))
        ids = np.array(keep, dtype=np.int64)
    else:
        ids = (
            matched["meta_id"]
            .dropna()
            .astype(np.int64)
            .drop_duplicates()
            .sort_values()
            .to_numpy(dtype=np.int64)
        )

    if exclude_conflicts and ids.size:
        conflicts = flag_association_conflicts(assoc_df)
        conflict_ids = set(
            conflicts.loc[conflicts["conflict"], "meta_id"].astype(int).tolist()
        )
        ids = np.array([i for i in ids if i not in conflict_ids], dtype=np.int64)

    return ids


def _in_closed_range(values: pd.Series, bounds: tuple[float | None, float | None]) -> pd.Series:
    """Boolean mask for *values* inside inclusive ``(lo, hi)`` (``None`` = open)."""
    lo, hi = bounds
    out = pd.Series(True, index=values.index)
    if lo is not None:
        out &= values >= float(lo)
    if hi is not None:
        out &= values <= float(hi)
    return out


def meta_ids_for_class_and_spectral(
    assoc_df: pd.DataFrame,
    metacatalog: pd.DataFrame,
    classes: str | Sequence[str],
    *,
    column: str = "class_harmonized",
    exclusive: bool = False,
    catalogs: Sequence[str] | None = None,
    exclude_conflicts: bool = False,
    n_terms: int | Sequence[int] | None = None,
    a1: tuple[float | None, float | None] | None = None,
    a2: tuple[float | None, float | None] | None = None,
    a3: tuple[float | None, float | None] | None = None,
    a3_sign: str | None = None,
    min_n_flux: int | None = None,
    prefix: str = "spec_",
) -> np.ndarray:
    """Select ``meta_id``s by crossmatch class and spectral-fit cuts.

    Starts from :func:`meta_ids_for_classes`, then keeps only ids whose
    ``metacatalog`` row satisfies the optional ``spec_model_*`` filters.

    Parameters
    ----------
    n_terms
        Required ``{prefix}model_n_terms`` value(s), or ``None`` to skip.
    a1, a2, a3
        Inclusive ``(lo, hi)`` ranges on the corresponding coefficient
        (``None`` endpoint = open).
    a3_sign
        ``\">\"`` / ``\"pos\"`` keeps ``a3 > 0``; ``\"<\"`` / ``\"neg\"`` keeps
        ``a3 < 0``; ``None`` skips.
    min_n_flux
        Minimum ``{prefix}model_n_flux`` when that column exists.
    """
    ids = meta_ids_for_classes(
        assoc_df,
        classes,
        column=column,
        exclusive=exclusive,
        catalogs=catalogs,
        exclude_conflicts=exclude_conflicts,
    )
    if ids.size == 0:
        return ids
    if metacatalog is None or metacatalog.empty or "meta_id" not in metacatalog.columns:
        msg = "metacatalog must be a non-empty frame with meta_id"
        raise ValueError(msg)

    n_col = f"{prefix}model_n_terms"
    a1_col = f"{prefix}model_a1"
    a2_col = f"{prefix}model_a2"
    a3_col = f"{prefix}model_a3"
    n_flux_col = f"{prefix}model_n_flux"

    sub = metacatalog.loc[metacatalog["meta_id"].isin(set(ids.tolist()))].copy()
    sub = sub.drop_duplicates(subset=["meta_id"], keep="first")
    if sub.empty:
        return np.array([], dtype=np.int64)

    mask = pd.Series(True, index=sub.index)

    if n_terms is not None:
        if n_col not in sub.columns:
            msg = f"metacatalog missing {n_col}"
            raise ValueError(msg)
        wanted_n = {int(n_terms)} if isinstance(n_terms, (int, np.integer)) else {int(x) for x in n_terms}
        n_vals = pd.to_numeric(sub[n_col], errors="coerce")
        mask &= n_vals.isin(wanted_n)

    for bounds, col in ((a1, a1_col), (a2, a2_col), (a3, a3_col)):
        if bounds is None:
            continue
        if col not in sub.columns:
            msg = f"metacatalog missing {col}"
            raise ValueError(msg)
        vals = pd.to_numeric(sub[col], errors="coerce")
        mask &= np.isfinite(vals.to_numpy()) & _in_closed_range(vals, bounds)

    if a3_sign is not None:
        if a3_col not in sub.columns:
            msg = f"metacatalog missing {a3_col}"
            raise ValueError(msg)
        sign = str(a3_sign).strip().lower()
        a3_vals = pd.to_numeric(sub[a3_col], errors="coerce")
        if sign in {">", "pos", "positive", "+"}:
            mask &= a3_vals > 0
        elif sign in {"<", "neg", "negative", "-"}:
            mask &= a3_vals < 0
        else:
            msg = f"a3_sign must be '>'/'pos' or '<'/'neg', got {a3_sign!r}"
            raise ValueError(msg)

    if min_n_flux is not None:
        if n_flux_col not in sub.columns:
            msg = f"metacatalog missing {n_flux_col}"
            raise ValueError(msg)
        n_flux = pd.to_numeric(sub[n_flux_col], errors="coerce")
        mask &= n_flux >= int(min_n_flux)

    kept = (
        sub.loc[mask, "meta_id"]
        .dropna()
        .astype(np.int64)
        .sort_values()
        .to_numpy(dtype=np.int64)
    )
    return kept


def summarize_classifications(assoc_df: pd.DataFrame) -> dict[str, Any]:
    """Return counts suitable for logging / notebook display."""
    work = harmonize_associations(assoc_df)
    conflicts = flag_association_conflicts(work)
    summary: dict[str, Any] = {
        "n_associations": int(len(work)),
        "n_meta_ids": int(work["meta_id"].nunique()) if not work.empty else 0,
        "n_catalogs": int(work["catalog"].nunique()) if not work.empty else 0,
        "n_conflict_meta_ids": int(conflicts["conflict"].sum()) if not conflicts.empty else 0,
        "native_counts": {},
        "harmonized_counts": {},
        "catalog_counts": {},
    }
    if work.empty:
        return summary
    summary["catalog_counts"] = (
        work["catalog"].astype(str).value_counts(dropna=False).to_dict()
    )
    summary["native_counts"] = (
        work.groupby(["catalog", "class_native"], dropna=False)
        .size()
        .to_dict()
    )
    # Flatten tuple keys for JSON-ish display.
    summary["native_counts"] = {
        f"{cat}|{native}": int(n) for (cat, native), n in summary["native_counts"].items()
    }
    harm_labels = work["class_harmonized"].astype(str)
    summary["harmonized_counts"] = (
        harm_labels[harm_labels.str.len() > 0].value_counts(dropna=False).to_dict()
    )
    return summary


def metacatalog_with_erass3_association_columns(
    meta_df: pd.DataFrame,
    assoc_df: pd.DataFrame,
) -> pd.DataFrame:
    """Left-join unique ``eRASS3`` association rows onto *meta_df* for Visual QA.

    Synthesizes ``n_erass3``, ``sep_arcsec_eRASS3``, ``eRASS3_LS10_OBJID`` /
    ``eRASS3_main_id_simbad``-style id, ``eRASS3_class_gal_exgal`` (when
    ``class_native`` parses as int), and ``eRASS3_RA`` / ``eRASS3_DEC`` from
    association ``ref_*``. Does not restore full attach columns (DET_LIKE, etc.).
    """
    if meta_df is None or meta_df.empty:
        return meta_df.copy() if meta_df is not None else pd.DataFrame()
    if "meta_id" not in meta_df.columns:
        msg = "meta_df missing meta_id column"
        raise ValueError(msg)

    out = meta_df.reset_index(drop=True).copy()
    out["n_erass3"] = 0
    out["in_erass_footprint"] = False
    out["sep_arcsec_eRASS3"] = np.nan
    out["eRASS3_LS10_OBJID"] = pd.NA
    out["eRASS3_class_gal_exgal"] = np.nan
    out["eRASS3_RA"] = np.nan
    out["eRASS3_DEC"] = np.nan
    out["eRASS3_POS_ERR"] = np.nan

    if assoc_df is None or assoc_df.empty or "catalog" not in assoc_df.columns:
        return out

    erass = assoc_df.loc[assoc_df["catalog"].astype(str) == "eRASS3"].copy()
    if erass.empty:
        return out
    validate_associations(erass)
    # One row per meta_id (unique-only writers).
    erass = erass.drop_duplicates(subset=["meta_id"], keep="first")
    by_id = erass.set_index("meta_id", drop=False)

    for i, meta_id in enumerate(out["meta_id"].tolist()):
        if meta_id not in by_id.index:
            continue
        hit = by_id.loc[meta_id]
        if isinstance(hit, pd.DataFrame):
            hit = hit.iloc[0]
        out.at[i, "n_erass3"] = 1
        out.at[i, "sep_arcsec_eRASS3"] = float(
            pd.to_numeric(hit.get("sep_arcsec"), errors="coerce")
        )
        out.at[i, "eRASS3_RA"] = float(pd.to_numeric(hit.get("ref_ra"), errors="coerce"))
        out.at[i, "eRASS3_DEC"] = float(pd.to_numeric(hit.get("ref_dec"), errors="coerce"))
        ref_id = _as_str(hit.get("ref_id"))
        out.at[i, "eRASS3_LS10_OBJID"] = ref_id if ref_id else pd.NA
        native = _as_str(hit.get("class_native"))
        if native == "blazar":
            out.at[i, "eRASS3_is_blazar_in_simbad"] = True
        else:
            try:
                out.at[i, "eRASS3_class_gal_exgal"] = int(native)
            except (TypeError, ValueError):
                pass
    if "eRASS3_is_blazar_in_simbad" not in out.columns:
        out["eRASS3_is_blazar_in_simbad"] = pd.NA
    return out


def summarize_classifications_text(assoc_df: pd.DataFrame) -> str:
    """Human-readable classification summary."""
    s = summarize_classifications(assoc_df)
    lines = [
        f"Associations:                 {int(s['n_associations']):6d}",
        f"Unique meta_id:               {int(s['n_meta_ids']):6d}",
        f"Catalogs:                     {int(s['n_catalogs']):6d}",
        f"Conflict meta_ids:            {int(s['n_conflict_meta_ids']):6d}",
    ]
    if s["harmonized_counts"]:
        lines.append("Harmonized:")
        for label, n in sorted(s["harmonized_counts"].items(), key=lambda kv: (-kv[1], kv[0])):
            lines.append(f"  {label:12s} {int(n):6d}")
    return "\n".join(lines)
