"""Helpers for cluster-focused spectral notebooks.

Thin-notebook utilities for:
- per-band flux cube assembly
- alpha-plane derivation
- MCXC / Xu+2022 cluster parameters + DSA shock spectral-index prediction
- association/object metadata rendering
- sky survey choice resolution (public + local HiPS roots)
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

from lwa_catalog.analyze.spectral import expand_survey_fit_bands, resolve_flux_scale
from lwa_catalog.constants import (
    GLEAM_BANDS,
    RACS_BANDS,
    SUBBAND_BANDS_MHZ,
    SUBBAND_REF_FREQ_MHZ,
    band_frequency_hz,
)
from lwa_catalog.viz.hips import discover_local_hips_surveys, hips_survey_url, survey_hips_url

MISSING = 0
CONFUSED = 1
UNCONFUSED = 2

ALPHA_PLANE_CLASS_PRIORITY = (
    ("tev", "vhe"),
    ("star", "star"),
    ("cluster", "galaxy cluster"),
    ("agn", "agn"),
    ("galaxy", "galaxy"),
    ("xray", "x-ray"),
)
ALPHA_PLANE_UNCLASSIFIED = "unclassified"


@dataclass(frozen=True)
class FluxCubeContext:
    """Band-level metadata shared by flux-cube and alpha-plane calculations."""

    flux_prefix: str
    lwa_bands: tuple[str, ...]
    all_bands: tuple[str, ...]
    band_index: dict[str, int]
    nu_mhz: np.ndarray
    x_band: np.ndarray
    telescope: np.ndarray
    n_lwa: int
    stored_fit_bands: tuple[str, ...]
    in_stored_fit: np.ndarray
    lwa_scale: str


def resolve_flux_cube_context(
    parent: pd.DataFrame,
    *,
    flux_kind: str,
    qa_surveys: tuple[str, ...],
    stored_fit_surveys: tuple[str, ...],
    flux_scale: str,
) -> FluxCubeContext:
    """Resolve shared band context for notebook flux-cube operations."""
    flux_prefix = "Peak_flux" if flux_kind == "peak" else "Total_flux"
    lwa_bands = tuple(SUBBAND_BANDS_MHZ)
    all_bands = lwa_bands + tuple(
        b for b in expand_survey_fit_bands(qa_surveys) if f"{flux_prefix}_{b}" in parent.columns
    )
    band_index = {b: j for j, b in enumerate(all_bands)}
    nu_mhz = np.array([band_frequency_hz(b) / 1e6 for b in all_bands])
    x_band = np.log(nu_mhz / SUBBAND_REF_FREQ_MHZ)
    telescope = np.array(
        [
            "LWA"
            if b in lwa_bands
            else "GLEAM"
            if b in GLEAM_BANDS
            else "RACS"
            if b in RACS_BANDS
            else b
            for b in all_bands
        ]
    )
    n_lwa = len(lwa_bands)
    stored_fit_bands = lwa_bands + tuple(
        b for b in expand_survey_fit_bands(stored_fit_surveys) if b in band_index
    )
    in_stored_fit = np.isin(all_bands, stored_fit_bands)
    lwa_scale = resolve_flux_scale(parent.columns, all_bands, flux_kind=flux_kind, flux_scale=flux_scale)
    return FluxCubeContext(
        flux_prefix=flux_prefix,
        lwa_bands=lwa_bands,
        all_bands=all_bands,
        band_index=band_index,
        nu_mhz=nu_mhz,
        x_band=x_band,
        telescope=telescope,
        n_lwa=n_lwa,
        stored_fit_bands=stored_fit_bands,
        in_stored_fit=in_stored_fit,
        lwa_scale=lwa_scale,
    )


def build_band_cube(
    df: pd.DataFrame,
    *,
    context: FluxCubeContext,
    flux_sys_frac: float,
    missing_err_frac: float,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Return (flux, sigma_ln, state, snr) arrays for *df* and *context*."""
    n = len(df)
    flux = np.full((n, len(context.all_bands)), np.nan)
    err = np.full_like(flux, np.nan)
    n_conf = np.full_like(flux, np.nan)
    for j, band in enumerate(context.all_bands):
        calibrated = band in context.lwa_bands and context.lwa_scale == "calibrated"
        prefix = f"{context.flux_prefix}_cal" if calibrated else context.flux_prefix
        conf_col = "n_confused_GLEAM" if band in GLEAM_BANDS else f"n_confused_{band}"
        for arr, col in (
            (flux, f"{prefix}_{band}"),
            (err, f"E_{prefix}_{band}"),
            (n_conf, conf_col),
        ):
            if col in df.columns:
                arr[:, j] = pd.to_numeric(df[col], errors="coerce").to_numpy(dtype=float)
    ok = np.isfinite(flux) & (flux > 0)
    flux[~ok] = np.nan
    with np.errstate(invalid="ignore", divide="ignore"):
        frac = np.where(np.isfinite(err) & (err > 0), err / flux, float(missing_err_frac))
    sigma_ln = np.where(ok, np.hypot(frac, float(flux_sys_frac)), np.nan)
    state = np.where(ok, np.where(n_conf == 1, UNCONFUSED, CONFUSED), MISSING)
    snr = np.where(ok, 1.0 / frac, np.nan)
    return flux, sigma_ln, state, snr


def flux_cube_preview(
    df: pd.DataFrame,
    flux: np.ndarray,
    state: np.ndarray,
    *,
    context: FluxCubeContext,
    n_rows: int = 12,
) -> pd.DataFrame:
    """Small table preview of per-band flux + state for notebook display."""
    head = min(int(n_rows), len(df))
    cols: dict[str, np.ndarray] = {}
    if "meta_id" in df.columns:
        cols["meta_id"] = pd.to_numeric(df["meta_id"], errors="coerce").to_numpy()[:head]
    for j, band in enumerate(context.all_bands):
        cols[f"{band}_flux"] = flux[:head, j]
        cols[f"{band}_state"] = state[:head, j]
    return pd.DataFrame(cols)


def _powerlaw_wls(x: np.ndarray, y: np.ndarray, sig: np.ndarray) -> tuple[float, float, float]:
    w = 1.0 / sig**2
    design = np.column_stack([np.ones_like(x), x])
    cov = np.linalg.inv(design.T @ (design * w[:, None]))
    beta = cov @ (design.T @ (w * y))
    chi2 = float(np.sum(w * (y - design @ beta) ** 2))
    dof = x.size - 2
    return float(beta[1]), float(np.sqrt(cov[1, 1])), chi2 / dof if dof > 0 else np.nan


def _hf_lwa_anchor(
    flux_arr: np.ndarray,
    sigma_arr: np.ndarray,
    state_arr: np.ndarray,
    *,
    context: FluxCubeContext,
    alpha_high_hf_bands: tuple[str, ...],
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    n = flux_arr.shape[0]
    anchor_flux = np.full(n, np.nan)
    anchor_nu = np.full(n, np.nan)
    anchor_sig = np.full(n, np.nan)
    for band in reversed([b for b in alpha_high_hf_bands if b in context.band_index]):
        j = context.band_index[band]
        m = state_arr[:, j] == UNCONFUSED
        anchor_flux[m] = flux_arr[m, j]
        anchor_nu[m] = context.nu_mhz[j]
        anchor_sig[m] = sigma_arr[m, j]
    return anchor_flux, anchor_nu, anchor_sig


def _two_point_to_survey(
    anchor_flux: np.ndarray,
    anchor_nu: np.ndarray,
    anchor_sig: np.ndarray,
    flux_arr: np.ndarray,
    sigma_arr: np.ndarray,
    state_arr: np.ndarray,
    survey: str,
    *,
    context: FluxCubeContext,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    n = flux_arr.shape[0]
    alpha = np.full(n, np.nan)
    err = np.full(n, np.nan)
    ok = np.zeros(n, dtype=bool)
    if survey not in context.band_index:
        return alpha, err, ok
    j = context.band_index[survey]
    ok = (
        (state_arr[:, j] == UNCONFUSED)
        & np.isfinite(anchor_flux)
        & (anchor_flux > 0)
        & np.isfinite(anchor_nu)
        & (anchor_nu > 0)
    )
    lever = np.log(context.nu_mhz[j] / anchor_nu)
    with np.errstate(invalid="ignore", divide="ignore"):
        alpha = np.where(ok, (np.log(flux_arr[:, j]) - np.log(anchor_flux)) / lever, np.nan)
        err = np.where(ok, np.hypot(anchor_sig, sigma_arr[:, j]) / np.abs(lever), np.nan)
    return alpha, err, ok


def _plot_class_from_labels(labels: object) -> str:
    present = set(str(labels).split(",")) - {"", "nan", "<NA>"}
    for harmonized, display_name in ALPHA_PLANE_CLASS_PRIORITY:
        if harmonized in present:
            return display_name
    return ALPHA_PLANE_UNCLASSIFIED


def build_alpha_plane(
    parent: pd.DataFrame,
    conflicts: pd.DataFrame,
    *,
    p_flux: np.ndarray,
    p_sigma_ln: np.ndarray,
    p_state: np.ndarray,
    context: FluxCubeContext,
    alpha_high_hf_bands: tuple[str, ...],
    alpha_high_surveys: tuple[str, ...],
    alpha_low_min_bands: int,
    alpha_low_min_freq_ratio: float,
    alpha_plane_max_err: float,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.Series, pd.DataFrame]:
    """Build alpha-plane tables and diagnostics."""
    anchor_flux, anchor_nu, anchor_sig = _hf_lwa_anchor(
        p_flux,
        p_sigma_ln,
        p_state,
        context=context,
        alpha_high_hf_bands=alpha_high_hf_bands,
    )
    n = p_flux.shape[0]
    a_hi = np.full(n, np.nan)
    a_hi_err = np.full(n, np.nan)
    a_hi_survey = np.full(n, "", dtype=object)
    filled = np.zeros(n, dtype=bool)
    for survey in alpha_high_surveys:
        a, e, ok = _two_point_to_survey(
            anchor_flux,
            anchor_nu,
            anchor_sig,
            p_flux,
            p_sigma_ln,
            p_state,
            survey,
            context=context,
        )
        take = ok & ~filled
        a_hi[take] = a[take]
        a_hi_err[take] = e[take]
        a_hi_survey[take] = survey
        filled |= take

    a_lo = np.full(n, np.nan)
    a_lo_err = np.full(n, np.nan)
    a_lo_chi2 = np.full(n, np.nan)
    lwa_ok = p_state[:, : context.n_lwa] == UNCONFUSED
    row_mask = np.isfinite(a_hi)
    for i in np.flatnonzero(row_mask):
        use = lwa_ok[i]
        if int(use.sum()) < int(alpha_low_min_bands):
            continue
        nu = context.nu_mhz[: context.n_lwa][use]
        if float(nu.max() / nu.min()) < float(alpha_low_min_freq_ratio):
            continue
        a, e, c = _powerlaw_wls(
            context.x_band[: context.n_lwa][use],
            np.log(p_flux[i, : context.n_lwa][use]),
            p_sigma_ln[i, : context.n_lwa][use],
        )
        a_lo[i], a_lo_err[i], a_lo_chi2[i] = a, e, c

    alpha_plane = pd.DataFrame(
        {
            "meta_id": parent["meta_id"].to_numpy(dtype="int64"),
            "alpha_low": a_lo,
            "alpha_low_err": a_lo_err,
            "alpha_low_chi2_red": a_lo_chi2,
            "alpha_high": a_hi,
            "alpha_high_err": a_hi_err,
            "alpha_high_survey": a_hi_survey,
        }
    )
    alpha_plane["class_labels"] = alpha_plane["meta_id"].map(conflicts["harmonized_labels"]).fillna("").astype(str)
    alpha_plane["plot_class"] = alpha_plane["class_labels"].map(_plot_class_from_labels)
    err_ok = (alpha_plane["alpha_low_err"] <= alpha_plane_max_err) & (
        alpha_plane["alpha_high_err"] <= alpha_plane_max_err
    )
    both = alpha_plane["alpha_low"].notna() & alpha_plane["alpha_high"].notna()
    alpha_plane_plot = alpha_plane.loc[both & err_ok].copy()

    n_lwa_unconf = (p_state[:, : context.n_lwa] == UNCONFUSED).sum(axis=1)
    funnel = pd.Series(
        {
            "parent rows": len(parent),
            "alpha_high finite (HF LWA -> survey)": int(np.isfinite(a_hi).sum()),
            (
                f"+ alpha_low finite (>={int(alpha_low_min_bands)} unconfused LWA, "
                f"nu ratio >={float(alpha_low_min_freq_ratio):g})"
            ): int(both.sum()),
            f"+ sigma(alpha_high) <= {float(alpha_plane_max_err):g}": int(
                (both & (alpha_plane["alpha_high_err"] <= alpha_plane_max_err)).sum()
            ),
            f"+ sigma(alpha_low) <= {float(alpha_plane_max_err):g} -> plane": int(len(alpha_plane_plot)),
            f"(reference) rows with >={int(alpha_low_min_bands)} unconfused LWA": int(
                (n_lwa_unconf >= int(alpha_low_min_bands)).sum()
            ),
        },
        name="n",
    )
    survey_counts = (
        pd.DataFrame(
            {
                "n with alpha_high": alpha_plane.loc[np.isfinite(a_hi), "alpha_high_survey"].value_counts(),
                "n on plane": alpha_plane_plot["alpha_high_survey"].value_counts(),
            }
        )
        .reindex([b for b in alpha_high_surveys if b in context.band_index])
        .fillna(0)
        .astype(int)
    )
    return alpha_plane, alpha_plane_plot, funnel, survey_counts


# Display-name priority for cluster sky panes (familiar → survey IDs).
_CLUSTER_DISPLAY_CATALOG_PRIORITY: tuple[str, ...] = (
    "MCXC",
    "RedMaPPer",
    "RFC",
    "Xu2022",
)


def association_rows_for_meta(assoc: pd.DataFrame, meta_id: int) -> pd.DataFrame:
    """Association rows for one meta_id (deduplicated, catalog-sorted)."""
    if assoc is None or assoc.empty or "meta_id" not in assoc.columns:
        return pd.DataFrame()
    rows = assoc.loc[pd.to_numeric(assoc["meta_id"], errors="coerce") == int(meta_id)].copy()
    if rows.empty:
        return rows
    keep = [c for c in ("catalog", "ref_id", "class_native", "class_harmonized", "class_native_detail") if c in rows.columns]
    if keep:
        rows = rows.loc[:, keep]
    sort_cols = [c for c in ("catalog", "ref_id") if c in rows.columns]
    if sort_cols:
        rows = rows.sort_values(sort_cols)
    return rows.drop_duplicates()


def preferred_cluster_display_name(assoc: pd.DataFrame, meta_id: int) -> str:
    """Best human-facing name for a cluster meta_id from association rows.

    Preference order: MCXC common name → RedMaPPer → RFC → Xu2022 RXGCC id.
    """
    rows = association_rows_for_meta(assoc, meta_id)
    if rows.empty or "catalog" not in rows.columns or "ref_id" not in rows.columns:
        return ""
    by_cat = {
        str(cat): str(ref).strip()
        for cat, ref in zip(rows["catalog"], rows["ref_id"], strict=True)
        if str(ref).strip() and str(ref).strip().lower() not in {"nan", "none", "<na>"}
    }
    for catalog in _CLUSTER_DISPLAY_CATALOG_PRIORITY:
        name = by_cat.get(catalog, "")
        if name:
            return name
    # Fall back to any non-empty ref_id.
    for ref in rows["ref_id"]:
        text = str(ref).strip()
        if text and text.lower() not in {"nan", "none", "<na>"}:
            return text
    return ""


def association_markdown(
    assoc: pd.DataFrame,
    conflicts: pd.DataFrame,
    meta_id: int,
    *,
    max_rows: int = 14,
) -> str:
    """Readable cross-match identifier summary for notebook panes."""
    rows = association_rows_for_meta(assoc, meta_id)
    display = preferred_cluster_display_name(assoc, meta_id)
    header = f"**{display}** (`meta_id={int(meta_id)}`)" if display else f"**meta_id={int(meta_id)}**"
    if rows.empty:
        return f"{header}  \n_No association rows found in `metacatalog_associations.parquet`._"

    lines = [f"{header} cross-match identifiers"]
    labels = ""
    if conflicts is not None and not conflicts.empty and "harmonized_labels" in conflicts.columns:
        try:
            labels = str(conflicts["harmonized_labels"].get(int(meta_id), "")).strip()
        except Exception:
            labels = ""
    if labels and labels not in {"nan", "<NA>"}:
        lines.append(f"Harmonized labels: `{labels}`")
    lines.append("")

    shown = rows.head(int(max_rows))
    for _, r in shown.iterrows():
        catalog = str(r.get("catalog", "")).strip() or "?"
        ref_id = str(r.get("ref_id", "")).strip() or "(no ref_id)"
        native = str(r.get("class_native", "")).strip()
        harm = str(r.get("class_harmonized", "")).strip()
        detail = str(r.get("class_native_detail", "")).strip() if "class_native_detail" in shown.columns else ""
        # Prefer aliases over repeating class_native="cluster" for MCXC.
        if catalog == "MCXC" and detail and detail not in {"nan", "<NA>"}:
            tail_bits = [x for x in (harm, detail) if x and x not in {"nan", "<NA>"}]
        else:
            tail_bits = [x for x in (native, harm, detail) if x and x not in {"nan", "<NA>"}]
        tail = f" - {' / '.join(tail_bits)}" if tail_bits else ""
        lines.append(f"- `{catalog}`: `{ref_id}`{tail}")
    if len(rows) > int(max_rows):
        lines.append(f"- ... plus {len(rows) - int(max_rows)} more association row(s)")
    return "  \n".join(lines)


_G_SI = 6.674_30e-11  # m^3 kg^-1 s^-2
_MSUN_KG = 1.988_92e30
_MPC_M = 3.085_677_581e22
_KEV_J = 1.602_176_634e-16
_MP_KG = 1.672_621_924e-27
_MCXC_ID_RE = re.compile(r"MCXC\s+(J\d{4}\.\d[+-]\d{4})")


def dsa_injection_index(mach: np.ndarray | float) -> np.ndarray:
    """DSA injection index ``α_inj = -(M²+1)/(M²-1) + 0.5`` (``S ∝ ν^α``).

    Undefined (NaN) for ``M ≤ 1``; tends to −0.5 as ``M → ∞``.
    """
    m2 = np.asarray(mach, dtype=float) ** 2
    with np.errstate(divide="ignore", invalid="ignore"):
        alpha = -(m2 + 1.0) / (m2 - 1.0) + 0.5
    return np.where(m2 > 1.0, alpha, np.nan)


def dsa_mach_from_injection_index(alpha_inj: np.ndarray | float) -> np.ndarray:
    """Invert :func:`dsa_injection_index`; NaN when ``α_inj ≥ −0.5`` (no DSA shock)."""
    q = 0.5 - np.asarray(alpha_inj, dtype=float)
    with np.errstate(divide="ignore", invalid="ignore"):
        m2 = np.where(q > 1.0, (q + 1.0) / (q - 1.0), np.nan)
        return np.sqrt(m2)


def cluster_sound_speed_kms(
    kt_kev: np.ndarray | float,
    *,
    gamma: float = 5.0 / 3.0,
    mu: float = 0.6,
) -> np.ndarray:
    """ICM adiabatic sound speed ``c_s = sqrt(γ kT / (μ m_p))`` in km/s."""
    kt = np.asarray(kt_kev, dtype=float) * _KEV_J
    with np.errstate(invalid="ignore"):
        return np.sqrt(gamma * kt / (mu * _MP_KG)) / 1e3


def mt_temperature_kev(m500_1e14: np.ndarray | float, z: np.ndarray | float) -> np.ndarray:
    """kT from M500 via the Arnaud+2005 M–T relation (h=0.7, Ωm=0.3, ΩΛ=0.7).

    ``M500 E(z) = 3.84e14 (kT / 5 keV)^1.71 M☉`` — the MCXC cosmology.
    """
    m = np.asarray(m500_1e14, dtype=float)
    zz = np.asarray(z, dtype=float)
    ez = np.sqrt(0.3 * (1.0 + zz) ** 3 + 0.7)
    with np.errstate(invalid="ignore"):
        return 5.0 * (m * ez / 3.84) ** (1.0 / 1.71)


def infall_mach_number(
    m500_1e14: np.ndarray | float,
    r500_mpc: np.ndarray | float,
    kt_kev: np.ndarray | float,
    *,
    preshock_t_frac: float = 1.0 / 3.0,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Toy merger/accretion shock Mach number from catalog cluster parameters.

    Shock speed is free-fall from rest at infinity onto ``R500``,
    ``v = sqrt(2 G M500 / R500)``; the upstream sound speed uses
    ``preshock_t_frac × kT`` (outskirts gas is cooler than the ``T500``
    average). Self-similar clusters give a nearly constant ``M``, so
    scatter mostly reflects measured-``kT`` deviations from the M–T relation.

    Returns ``(mach, v_shock_kms, c_s_kms)``.
    """
    m = np.asarray(m500_1e14, dtype=float) * 1e14 * _MSUN_KG
    r = np.asarray(r500_mpc, dtype=float) * _MPC_M
    with np.errstate(invalid="ignore", divide="ignore"):
        v = np.sqrt(2.0 * _G_SI * m / r) / 1e3
    c_s = cluster_sound_speed_kms(np.asarray(kt_kev, dtype=float) * float(preshock_t_frac))
    with np.errstate(invalid="ignore", divide="ignore"):
        mach = v / c_s
    return mach, v, c_s


def _angular_diameter_distance_mpc(z: np.ndarray) -> np.ndarray:
    from astropy.cosmology import FlatLambdaCDM

    cosmo = FlatLambdaCDM(H0=70.0, Om0=0.3)
    z = np.asarray(z, dtype=float)
    out = np.full(z.shape, np.nan)
    ok = np.isfinite(z) & (z > 0)
    if ok.any():
        out[ok] = cosmo.angular_diameter_distance(z[ok]).value
    return out


def _r500_arcmin(r500_mpc: np.ndarray, z: np.ndarray) -> np.ndarray:
    da_mpc = _angular_diameter_distance_mpc(z)
    with np.errstate(invalid="ignore", divide="ignore"):
        return np.degrees(np.asarray(r500_mpc, dtype=float) / da_mpc) * 60.0


def mcxc_angular_size(mcxc: pd.DataFrame) -> pd.DataFrame:
    """Add ``theta500_arcmin`` (R500 on the sky; MCXC cosmology h=0.7, Ωm=0.3)."""
    out = mcxc.copy()
    out["theta500_arcmin"] = _r500_arcmin(
        out["R500_Mpc"].to_numpy(dtype=float), out["z"].to_numpy(dtype=float)
    )
    return out


def largest_mcxc_lwa_size_table(
    mcxc: pd.DataFrame,
    metacatalog: pd.DataFrame,
    *,
    top_n: int = 25,
    dec_min: float | None = -30.0,
    layout=None,
) -> pd.DataFrame:
    """Largest MCXC clusters (by ``θ500``) vs the size of the associated LWA source.

    Clusters are ranked by ``theta500_arcmin`` (optionally ``DEC ≥ dec_min``).
    The associated LWA row uses the standard MCXC matcher
    (:func:`~lwa_catalog.analyze.mcxc.match_catalog_to_mcxc`, LWA beam vs 3′)
    on the **full** *metacatalog*; among hits the source nearest the X-ray
    centre is kept. ``n_lwa_within_theta500`` counts every LWA row inside
    ``θ500`` (``associate_catalogs`` with the cluster ``BMAJ = θ500``) — PyBDSF
    splits extended emission and includes unrelated background sources.

    LWA sizes are top-level ``Maj`` / ``Min`` / ``DC_Maj`` (astrometry band,
    image-plane FWHM and deconvolved) in arcmin; ``beam_arcmin`` is that band's
    attached beam ``BMAJ_precise``. When the column is absent (fusion
    ``metacatalog.parquet``) and *layout* is given, it is attached for the
    matched rows only via
    :func:`~lwa_catalog.analyze.crossmatch_radius.attach_bmaj_precise_from_lst`;
    otherwise ``beam_arcmin`` is NaN (``BMAJ_match`` is the multi-band union,
    not the ``Maj`` band's beam). Pass the unfiltered fusion table: bright
    cluster AGN (Virgo A, 3C 84) are often quality-flagged out of the spectral
    product.
    """
    from lwa_catalog.analyze.mcxc import match_catalog_to_mcxc
    from lwa_catalog.create.merge import associate_catalogs

    ranked = mcxc_angular_size(mcxc)
    if dec_min is not None:
        ranked = ranked.loc[ranked["DEC"] >= float(dec_min)]
    top = (
        ranked.loc[np.isfinite(ranked["theta500_arcmin"])]
        .sort_values("theta500_arcmin", ascending=False)
        .head(int(top_n))
        .reset_index(drop=True)
    )
    if top.empty:
        return pd.DataFrame()

    meta = metacatalog.reset_index(drop=True)
    res = match_catalog_to_mcxc(meta, mcxc=top)
    flags = res.mcxc_flags.set_index("mcxc_pos") if not res.mcxc_flags.empty else pd.DataFrame()

    inside = top[["RA", "DEC"]].copy()
    inside["BMAJ"] = top["theta500_arcmin"] / 60.0
    points = meta[["RA", "DEC"]].copy()
    points["BMAJ"] = 0.0
    within_hits, _ = associate_catalogs(inside, points)

    ra_c = np.radians(top["RA"].to_numpy(dtype=float))
    dec_c = np.radians(top["DEC"].to_numpy(dtype=float))
    ra_m = np.radians(meta["RA"].to_numpy(dtype=float))
    dec_m = np.radians(meta["DEC"].to_numpy(dtype=float))

    records: list[dict] = []
    for i, cl in top.iterrows():
        rec: dict = {
            "common_name": cl["common_name"],
            "MCXC": cl["MCXC"],
            "z": cl["z"],
            "R500_Mpc": cl["R500_Mpc"],
            "theta500_arcmin": cl["theta500_arcmin"],
            "n_lwa_within_theta500": len(within_hits.get(i, [])),
            "n_lwa_matched": 0,
        }
        hit_rows = []
        if not flags.empty and i in flags.index:
            if "meta_ids" in flags.columns:
                hit_rows = [int(h) for h in flags.at[i, "meta_ids"]]
            rec["n_lwa_matched"] = int(flags.at[i, "n_meta"])
        if hit_rows:
            pos = np.flatnonzero(meta["meta_id"].isin(hit_rows).to_numpy())
            cos_sep = np.sin(dec_c[i]) * np.sin(dec_m[pos]) + np.cos(dec_c[i]) * np.cos(
                dec_m[pos]
            ) * np.cos(ra_m[pos] - ra_c[i])
            sep_arcmin = np.degrees(np.arccos(np.clip(cos_sep, -1.0, 1.0))) * 60.0
            k = int(np.argmin(sep_arcmin))
            row = meta.iloc[pos[k]]
            rec.update(
                {
                    "meta_id": int(row["meta_id"]),
                    "sep_arcmin": float(sep_arcmin[k]),
                    "Maj_arcmin": float(row["Maj"]) * 60.0,
                    "Min_arcmin": float(row["Min"]) * 60.0,
                    "DC_Maj_arcmin": float(row.get("DC_Maj", np.nan)) * 60.0,
                    "astrometry_band": row.get("astrometry_band", row.get("origin_band", "")),
                }
            )
        records.append(rec)

    out = pd.DataFrame(records)
    out["beam_arcmin"] = np.nan
    if "meta_id" in out.columns:
        matched = meta.loc[meta["meta_id"].isin(out["meta_id"].dropna().astype(int))]
        if "BMAJ_precise" not in matched.columns and layout is not None and not matched.empty:
            from lwa_catalog.analyze.crossmatch_radius import attach_bmaj_precise_from_lst

            matched = attach_bmaj_precise_from_lst(matched, layout)
        if "BMAJ_precise" in matched.columns:
            beam = matched.drop_duplicates("meta_id").set_index("meta_id")["BMAJ_precise"] * 60.0
            out["beam_arcmin"] = out["meta_id"].map(beam).astype(float)
    for col in ("meta_id", "sep_arcmin", "Maj_arcmin", "Min_arcmin", "DC_Maj_arcmin"):
        if col not in out.columns:
            out[col] = np.nan
    out["meta_id"] = out["meta_id"].astype("Int64")
    with np.errstate(invalid="ignore", divide="ignore"):
        out["sep_over_theta500"] = out["sep_arcmin"] / out["theta500_arcmin"]
        out["Maj_over_beam"] = out["Maj_arcmin"] / out["beam_arcmin"]
        out["lwa_over_cluster_diam"] = out["Maj_arcmin"] / (2.0 * out["theta500_arcmin"])
        kpc_per_arcmin = _angular_diameter_distance_mpc(out["z"].to_numpy(dtype=float)) * 1e3 * (
            np.pi / 180.0 / 60.0
        )
        out["DC_Maj_kpc"] = out["DC_Maj_arcmin"] * kpc_per_arcmin
    out["resolved"] = out["DC_Maj_arcmin"] > 0
    return out


def build_cluster_parameter_table(
    assoc: pd.DataFrame,
    *,
    mcxc: pd.DataFrame | None = None,
    xu2022: pd.DataFrame | None = None,
    meta_ids: np.ndarray | list[int] | None = None,
    preshock_t_frac: float = 1.0 / 3.0,
) -> pd.DataFrame:
    """One row per ``meta_id`` with MCXC / Xu+2022 cluster parameters + DSA prediction.

    Joins via unique associations: Xu2022 ``ref_id`` = RXGCC number; MCXC id
    parsed from ``class_native_detail`` (``MCXC J…``). Xu2022 is preferred
    (measured ``TX``); MCXC rows use the Arnaud+05 M–T ``kT``. Adds
    ``sep_r500`` (LWA–cluster offset in ``R500``), ``mach_pred``,
    ``alpha_inj_pred`` and ``alpha_int_pred = α_inj − 0.5`` (steady-state
    integrated relic spectrum).
    """
    cols = [
        "meta_id", "cluster_name", "param_source", "z", "M500", "R500_Mpc", "L500",
        "kT", "kT_source", "sep_arcsec", "R500_arcmin", "sep_r500",
        "mach_pred", "v_shock_kms", "c_s_kms", "alpha_inj_pred", "alpha_int_pred",
    ]
    if assoc is None or assoc.empty:
        return pd.DataFrame(columns=cols)
    a = assoc.loc[assoc["catalog"].isin(["MCXC", "Xu2022"])].copy()
    if meta_ids is not None:
        a = a.loc[a["meta_id"].isin(list(meta_ids))]
    a["meta_id"] = pd.to_numeric(a["meta_id"], errors="coerce").astype("int64")

    frames: list[pd.DataFrame] = []
    if xu2022 is not None and not xu2022.empty:
        xa = a.loc[a["catalog"] == "Xu2022", ["meta_id", "ref_id", "sep_arcsec"]].copy()
        xa["RXGCC"] = pd.to_numeric(xa["ref_id"], errors="coerce")
        xcat = xu2022[["RXGCC", "z", "M500", "R500_Mpc", "R500_arcmin", "L500", "TX"]].copy()
        xcat["RXGCC"] = pd.to_numeric(xcat["RXGCC"], errors="coerce")
        xj = xa.merge(xcat, on="RXGCC", how="inner")
        xj["cluster_name"] = "RXGCC " + xj["RXGCC"].astype("Int64").astype(str)
        xj["param_source"] = "Xu2022"
        xj["kT"] = xj["TX"]
        xj["kT_source"] = "Xu2022 TX"
        frames.append(xj)
    if mcxc is not None and not mcxc.empty:
        ma = a.loc[
            a["catalog"] == "MCXC", ["meta_id", "ref_id", "sep_arcsec", "class_native_detail"]
        ].copy()
        ma["MCXC"] = ma["class_native_detail"].astype(str).str.extract(_MCXC_ID_RE, expand=False)
        mcat = mcxc[["MCXC", "z", "M500", "R500_Mpc", "L500"]].copy()
        mj = ma.merge(mcat, on="MCXC", how="inner")
        mj["cluster_name"] = mj["ref_id"].astype(str)
        mj["param_source"] = "MCXC"
        mj["R500_arcmin"] = np.nan
        mj["kT"] = mt_temperature_kev(mj["M500"].to_numpy(), mj["z"].to_numpy())
        mj["kT_source"] = "M-T (Arnaud+05)"
        frames.append(mj)
    if not frames:
        return pd.DataFrame(columns=cols)

    both = pd.concat(frames, ignore_index=True)
    both["_rank"] = (both["param_source"] != "Xu2022").astype(int)
    out = both.sort_values(["meta_id", "_rank"]).drop_duplicates("meta_id").reset_index(drop=True)
    # Prefer the familiar MCXC name when both catalogs claim the source.
    mcxc_names = (
        both.loc[both["param_source"] == "MCXC"]
        .drop_duplicates("meta_id")
        .set_index("meta_id")["cluster_name"]
    )
    out["cluster_name"] = out["meta_id"].map(mcxc_names).fillna(out["cluster_name"])

    r500_arc = out["R500_arcmin"].to_numpy(dtype=float)
    fill = ~np.isfinite(r500_arc)
    if fill.any():
        r500_arc[fill] = _r500_arcmin(
            out["R500_Mpc"].to_numpy(dtype=float)[fill], out["z"].to_numpy(dtype=float)[fill]
        )
    out["R500_arcmin"] = r500_arc
    with np.errstate(invalid="ignore", divide="ignore"):
        out["sep_r500"] = out["sep_arcsec"].to_numpy(dtype=float) / 60.0 / r500_arc

    mach, v, c_s = infall_mach_number(
        out["M500"].to_numpy(dtype=float),
        out["R500_Mpc"].to_numpy(dtype=float),
        out["kT"].to_numpy(dtype=float),
        preshock_t_frac=preshock_t_frac,
    )
    out["mach_pred"] = mach
    out["v_shock_kms"] = v
    out["c_s_kms"] = c_s
    out["alpha_inj_pred"] = dsa_injection_index(mach)
    out["alpha_int_pred"] = out["alpha_inj_pred"] - 0.5
    return out.loc[:, cols]


def spearman_correlation_table(
    df: pd.DataFrame,
    x_cols: list[str] | tuple[str, ...],
    y_cols: list[str] | tuple[str, ...],
    *,
    min_n: int = 5,
) -> pd.DataFrame:
    """Long table of Spearman ρ / p / n for every finite ``(y, x)`` pair."""
    from scipy.stats import spearmanr

    records: list[dict] = []
    for y in y_cols:
        for x in x_cols:
            if x not in df.columns or y not in df.columns:
                continue
            xv = pd.to_numeric(df[x], errors="coerce").to_numpy(dtype=float)
            yv = pd.to_numeric(df[y], errors="coerce").to_numpy(dtype=float)
            ok = np.isfinite(xv) & np.isfinite(yv)
            n = int(ok.sum())
            rho = p = float("nan")
            if n >= min_n:
                res = spearmanr(xv[ok], yv[ok])
                rho, p = float(res.statistic), float(res.pvalue)
            records.append({"alpha": y, "parameter": x, "n": n, "spearman_rho": rho, "p_value": p})
    return pd.DataFrame(records)


def build_sky_survey_options(
    catalog_dir: Path | str,
    *,
    hips_server: str,
    public_surveys: tuple[str, ...] = ("NVSS", "VLASS", "VLSSR", "GLEAM", "ERASS3"),
) -> tuple[dict[str, str], str]:
    """Survey label->URL options including locally served OVRO-LWA HiPS trees."""
    options: dict[str, str] = {}
    root = Path(catalog_dir)
    local = discover_local_hips_surveys(root)
    for name in local:
        options[f"Local: {name}"] = hips_survey_url(name, base=hips_server)
    for survey in public_surveys:
        try:
            options[f"Public: {survey}"] = survey_hips_url(survey)
        except Exception:
            continue
    if not options:
        options["Public: NVSS"] = survey_hips_url("NVSS")
    default_label = next(iter(options))
    if local:
        default_label = f"Local: {local[0]}"
    return options, default_label

