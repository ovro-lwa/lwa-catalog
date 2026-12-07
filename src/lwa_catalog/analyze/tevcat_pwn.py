"""Relic-PWN candidate search on TeVCat-matched LWA sources.

A *relic* pulsar-wind nebula (reverse-shock-crushed, electron-aged) keeps its
TeV inverse-Compton emission (long-lived ~TeV electrons) but has lost its
X-ray synchrotron emission (short-lived ~100 TeV electrons), so it shows a
large ``F_TeV / F_X``. The radio-emitting electrons are the longest lived, so
the low-frequency radio spectrum stays **flat** (``α ≈ -0.1 … -0.3``,
``S ∝ ν^α``).

This module holds the pure conversions and the selection logic used by
``notebooks/tevcat_analysis.ipynb``:

- TeVCat ``flux_crab`` (fraction of the Crab integral flux above
  ``energy_threshold``) → energy flux in ``[E_min, E_max]`` (default 1–100 TeV).
- LWA in-band spectral index and a low-frequency ``ν F_ν`` radio flux.
- X-ray energy fluxes from eRASS:3 (``ML_FLUX_1``) and 2RXS (count rate × the
  Voges et al. 1999 hardness-ratio ECF), summed inside the LWA match radius,
  with eRASS/2RXS flux limits as lower limits on the ratio.
- Tiered candidate selection (:class:`RelicPwnConfig`).

Everything is report-only: nothing here writes catalog products. Catalog
matching stays on ``associate_catalogs`` (via the survey ``match_catalog_to_*``
helpers); do not add a second matcher here.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from typing import TYPE_CHECKING

import numpy as np
import pandas as pd

if TYPE_CHECKING:
    # ``cluster_spectral`` pulls ``viz`` (and so ``analyze``) at import time; it is
    # imported lazily inside the functions below to avoid a circular import.
    from lwa_catalog.analyze.cluster_spectral import FluxCubeContext

# --- Crab reference (H.E.S.S. 2006, A&A 457, 899) -----------------------------
# dN/dE = PHI0 (E/TeV)^-GAMMA exp(-E/E_CUT)   [cm^-2 s^-1 TeV^-1]
CRAB_PHI0_PER_TEV_CM2_S: float = 3.76e-11
CRAB_PHOTON_INDEX: float = 2.39
CRAB_ECUT_TEV: float = 14.3
TEV_TO_ERG: float = 1.602176634

# TeVCat ``energy_threshold`` is in GeV; values below this are catalog typos.
TEVCAT_MIN_PLAUSIBLE_THRESHOLD_GEV: float = 10.0

# TeVCat ``source_type`` values that are extragalactic (cannot be a Galactic
# relic PWN; blazar cores also have flat radio spectra and would swamp the list).
TEVCAT_EXTRAGALACTIC_TYPES: tuple[str, ...] = (
    "HBL",
    "IBL",
    "LBL",
    "FSRQ",
    "FRI",
    "Blazar",
    "BL Lac (class unclear)",
    "AGN (unknown type)",
    "LLAGN",
    "Starburst",
    "GRB",
    "Cat. Var.",
)

# Coarse physical groups for colouring distributions (TeVCat ``source_type``).
TEVCAT_TYPE_GROUPS: dict[str, tuple[str, ...]] = {
    "AGN": TEVCAT_EXTRAGALACTIC_TYPES,
    "PWN / pulsar": ("PWN", "PWN/TeV Halo", "TeV Halo", "TeV Halo Candidate", "PSR"),
    "SNR": ("Shell", "SNR", "Composite SNR", "SNR/Molec. Cloud"),
    "unidentified": ("UNID", "DARK"),
}


def tevcat_type_group(source_type: pd.Series | Sequence[str]) -> pd.Series:
    """Map TeVCat ``source_type`` labels to :data:`TEVCAT_TYPE_GROUPS` (else ``other``)."""
    lookup = {t: g for g, types in TEVCAT_TYPE_GROUPS.items() for t in types}
    ser = pd.Series(source_type)
    return ser.astype(str).str.strip().map(lookup).fillna("other")


XRAY_PRIORITY: tuple[str, ...] = ("eRASS3", "2RXS")
# Assumed soft-band point-source flux limits [erg cm^-2 s^-1] used for lower
# limits on F_TeV / F_X when the covering catalog has no counterpart. These are
# order-of-magnitude survey depths; edit in the notebook for your own choice.
DEFAULT_XRAY_FLUX_LIMITS: dict[str, float] = {"eRASS3": 3e-14, "2RXS": 2e-13}


# --- TeV ----------------------------------------------------------------------

TEVCAT_PROPERTY_COLUMNS: tuple[str, ...] = (
    "canonical_name",
    "source_type",
    "subcatalog",
    "glon",
    "glat",
    "distance_kpc",
    "redshift",
    "size_x",
    "size_y",
    "flux_crab",
    "energy_threshold",
    "spectral_index",
)


def attach_tevcat_properties(
    tevcat_assoc: pd.DataFrame,
    tevcat: pd.DataFrame,
) -> pd.DataFrame:
    """Join TeVCat columns onto ``catalog == "TeVCat"`` association rows.

    TeVCat repeats a ``tevcat_name`` for separate measurements (e.g. an H.E.S.S.
    entry and a LHAASO entry with a 100 TeV threshold), so the name is not a
    key. Each association (``ref_id`` = name, ``ref_ra`` / ``ref_dec``) is
    resolved to the entry with that name nearest the stored position; ties go to
    the entry with a finite ``flux_crab`` and the lowest ``energy_threshold``.

    Returns one row per ``meta_id`` with ``tevcat_name`` (= ``ref_id``),
    ``tev_class_native`` and ``tev_sep_arcsec`` plus the TeVCat columns.
    """
    keep = [c for c in TEVCAT_PROPERTY_COLUMNS if c in tevcat.columns]
    cat = tevcat[["tevcat_name", "RA", "DEC", *keep]].copy()
    cat["_has_flux"] = pd.to_numeric(cat.get("flux_crab"), errors="coerce").notna()
    cat["_thr"] = pd.to_numeric(cat.get("energy_threshold"), errors="coerce").fillna(np.inf)
    rows = []
    for _, a in tevcat_assoc.iterrows():
        cand = cat.loc[cat["tevcat_name"] == str(a["ref_id"])]
        if cand.empty:
            rows.append(pd.Series(dtype=object))
            continue
        d2 = (cand["RA"] - a["ref_ra"]) ** 2 * np.cos(np.deg2rad(a["ref_dec"])) ** 2 + (
            cand["DEC"] - a["ref_dec"]
        ) ** 2
        order = (
            cand.assign(_d2=d2.round(10))
            .sort_values(["_d2", "_has_flux", "_thr"], ascending=[True, False, True])
        )
        rows.append(order.iloc[0][keep])
    props = pd.DataFrame(rows).reset_index(drop=True)
    base = tevcat_assoc.reset_index(drop=True)
    out = pd.DataFrame(
        {
            "meta_id": base["meta_id"].to_numpy(),
            "tevcat_name": base["ref_id"].astype(str).to_numpy(),
            "tev_class_native": base["class_native"].astype(str).to_numpy(),
            "tev_sep_arcsec": base["sep_arcsec"].to_numpy(dtype=float),
        }
    )
    for col in keep:
        out[col] = props[col].to_numpy() if col in props.columns else np.nan
    return out.drop_duplicates("meta_id").reset_index(drop=True)


def crab_integral_photon_flux(e_min_tev: np.ndarray | float) -> np.ndarray:
    """Crab integral photon flux ``N(>E_min)`` in ``cm^-2 s^-1`` (numeric)."""
    e_min = np.atleast_1d(np.asarray(e_min_tev, dtype=float))
    out = np.full(e_min.shape, np.nan)
    for i, e0 in enumerate(e_min):
        if not (np.isfinite(e0) and e0 > 0.0):
            continue
        grid = np.geomspace(e0, max(e0 * 1e3, 1e3), 4000)
        dnde = CRAB_PHI0_PER_TEV_CM2_S * grid**-CRAB_PHOTON_INDEX * np.exp(-grid / CRAB_ECUT_TEV)
        out[i] = float(np.sum(0.5 * (dnde[1:] + dnde[:-1]) * np.diff(grid)))
    return out


def powerlaw_energy_integral(
    index: np.ndarray, e_lo_tev: float, e_hi_tev: float
) -> np.ndarray:
    """``∫ E^{1-Γ} dE`` from *e_lo_tev* to *e_hi_tev* (``Γ=2`` → ``ln`` ratio)."""
    g = np.asarray(index, dtype=float)
    p = 2.0 - g
    with np.errstate(divide="ignore", invalid="ignore"):
        power = (e_hi_tev**p - e_lo_tev**p) / p
    return np.where(np.abs(p) < 1e-9, np.log(e_hi_tev / e_lo_tev), power)


def tevcat_vhe_energy_flux(
    tevcat: pd.DataFrame,
    *,
    e_min_tev: float = 1.0,
    e_max_tev: float = 100.0,
    default_index: float = 2.4,
) -> pd.DataFrame:
    """Energy flux in ``[e_min_tev, e_max_tev]`` for each TeVCat row.

    TeVCat gives ``flux_crab`` = fraction of the Crab integral photon flux above
    ``energy_threshold`` [GeV]. The photon flux ``N(>E_th)`` of the source is
    ``flux_crab × N_Crab(>E_th)``; a power law with photon index ``Γ`` (TeVCat
    ``spectral_index``, else *default_index*) is normalised to it, then
    integrated over the band.

    Returned columns (same index as *tevcat*): ``tev_flux_erg`` [erg cm^-2 s^-1],
    ``tev_index`` (index used), ``tev_index_assumed`` (``default_index`` used),
    ``tev_e_th_tev``, ``tev_extrapolated`` (threshold above *e_min_tev*, so the
    band bottom is an extrapolation). Rows without a positive finite
    ``flux_crab`` / threshold get NaN flux.
    """
    if e_max_tev <= e_min_tev:
        msg = "e_max_tev must exceed e_min_tev"
        raise ValueError(msg)
    n = len(tevcat)
    flux_crab = (
        pd.to_numeric(tevcat["flux_crab"], errors="coerce").to_numpy(dtype=float)
        if "flux_crab" in tevcat.columns
        else np.full(n, np.nan)
    )
    e_th = (
        pd.to_numeric(tevcat["energy_threshold"], errors="coerce").to_numpy(dtype=float)
        if "energy_threshold" in tevcat.columns
        else np.full(n, np.nan)
    )
    gamma = (
        pd.to_numeric(tevcat["spectral_index"], errors="coerce").to_numpy(dtype=float)
        if "spectral_index" in tevcat.columns
        else np.full(n, np.nan)
    )
    e_th_tev = np.where(e_th >= TEVCAT_MIN_PLAUSIBLE_THRESHOLD_GEV, e_th / 1e3, np.nan)
    assumed = ~(np.isfinite(gamma) & (gamma > 1.0))
    index = np.where(assumed, float(default_index), gamma)

    n_crab = crab_integral_photon_flux(e_th_tev)
    n_src = flux_crab * n_crab  # cm^-2 s^-1 above E_th
    with np.errstate(invalid="ignore", divide="ignore"):
        # N(>E_th) = K E_th^{1-Γ} / (Γ-1)  ->  K [cm^-2 s^-1 TeV^-1 at 1 TeV]
        k_norm = n_src * (index - 1.0) / e_th_tev ** (1.0 - index)
        energy = k_norm * powerlaw_energy_integral(index, e_min_tev, e_max_tev)  # TeV cm^-2 s^-1
    ok = np.isfinite(energy) & (energy > 0.0) & (flux_crab > 0.0)
    flux_erg = np.where(ok, energy * TEV_TO_ERG, np.nan)
    return pd.DataFrame(
        {
            "tev_flux_erg": flux_erg,
            "tev_index": index,
            "tev_index_assumed": assumed,
            "tev_e_th_tev": e_th_tev,
            "tev_extrapolated": np.isfinite(e_th_tev) & (e_th_tev > e_min_tev),
        },
        index=tevcat.index,
    )


# --- radio --------------------------------------------------------------------


def radio_nufnu_erg(flux_jy: np.ndarray | float, nu_mhz: np.ndarray | float) -> np.ndarray:
    """``ν F_ν`` in erg cm^-2 s^-1 from Jy and MHz (``1 Jy = 1e-23 erg cm^-2 s^-1 Hz^-1``)."""
    return np.asarray(flux_jy, dtype=float) * np.asarray(nu_mhz, dtype=float) * 1e6 * 1e-23


def lwa_spectral_index(
    flux: np.ndarray,
    sigma_ln: np.ndarray,
    state: np.ndarray,
    *,
    context: FluxCubeContext,
    min_bands: int = 4,
    min_freq_ratio: float = 1.5,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Weighted log-log LWA-only index ``S ∝ ν^α`` from unconfused subbands.

    Returns ``(alpha, alpha_err, n_bands)``; rows with fewer than *min_bands*
    unconfused LWA bands or a frequency lever arm below *min_freq_ratio* are NaN.
    Surveys are not used, so the index is the in-band LWA slope.
    """
    from lwa_catalog.analyze.cluster_spectral import UNCONFUSED, _powerlaw_wls

    n = flux.shape[0]
    alpha = np.full(n, np.nan)
    err = np.full(n, np.nan)
    n_used = np.zeros(n, dtype=int)
    lwa_ok = state[:, : context.n_lwa] == UNCONFUSED
    nu = context.nu_mhz[: context.n_lwa]
    x = context.x_band[: context.n_lwa]
    for i in range(n):
        use = lwa_ok[i]
        n_used[i] = int(use.sum())
        if n_used[i] < int(min_bands):
            continue
        if float(nu[use].max() / nu[use].min()) < float(min_freq_ratio):
            continue
        a, e, _ = _powerlaw_wls(
            x[use],
            np.log(flux[i, : context.n_lwa][use]),
            sigma_ln[i, : context.n_lwa][use],
        )
        alpha[i], err[i] = a, e
    return alpha, err, n_used


def radio_reference_flux(
    flux: np.ndarray,
    state: np.ndarray,
    *,
    context: FluxCubeContext,
    ref_bands: Sequence[str],
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """First **unconfused** flux per row from *ref_bands* (in preference order).

    Returns ``(flux_jy, nu_mhz, band)``; rows with no unconfused reference band
    are NaN / ``""``. Confused-band flux is a blend and is never used.
    """
    from lwa_catalog.analyze.cluster_spectral import UNCONFUSED

    n = flux.shape[0]
    out_flux = np.full(n, np.nan)
    out_nu = np.full(n, np.nan)
    out_band = np.full(n, "", dtype=object)
    for band in reversed([b for b in ref_bands if b in context.band_index]):
        j = context.band_index[band]
        m = state[:, j] == UNCONFUSED
        out_flux[m] = flux[m, j]
        out_nu[m] = context.nu_mhz[j]
        out_band[m] = band
    return out_flux, out_nu, out_band


# --- X-ray --------------------------------------------------------------------


def rosat_energy_conversion_factor(hr1: np.ndarray | float) -> np.ndarray:
    """ROSAT PSPC ECF [erg cm^-2 ct^-1] for 0.1–2.4 keV (Voges+1999).

    ``ECF = (8.31 + 5.30 HR1) × 1e-12`` with ``HR1`` clipped to ``[-1, 1]``;
    a missing ``HR1`` uses ``HR1 = 0``.
    """
    h = np.nan_to_num(np.asarray(hr1, dtype=float), nan=0.0)
    return (8.31 + 5.30 * np.clip(h, -1.0, 1.0)) * 1e-12


def rosat_energy_flux(crate: np.ndarray | float, hr1: np.ndarray | float) -> np.ndarray:
    """2RXS energy flux [erg cm^-2 s^-1] from ``CRate`` [ct/s] and ``HR1``."""
    return np.asarray(crate, dtype=float) * rosat_energy_conversion_factor(hr1)


def sum_xray_flux(
    meta_flags: pd.DataFrame,
    footprint: pd.DataFrame,
    *,
    positions_col: str,
    flux_col: str,
    covered_col: str | None = None,
) -> pd.DataFrame:
    """Sum catalog X-ray fluxes over each meta row's matched sources.

    *meta_flags* / *footprint* come from a ``match_catalog_to_*`` result;
    ``positions_col`` holds row positions into *footprint*. The **sum** is used
    (not the brightest hit) because it maximises ``F_X`` and so minimises
    ``F_TeV / F_X`` — the conservative choice for an under-luminosity search.

    Columns: ``meta_id``, ``covered`` (inside the survey footprint), ``n``
    (matched sources), ``flux_sum`` / ``flux_max`` (NaN without a finite
    positive flux).
    """
    fp = footprint.reset_index(drop=True)
    flux = (
        pd.to_numeric(fp[flux_col], errors="coerce").to_numpy(dtype=float)
        if flux_col in fp.columns and len(fp)
        else np.empty(0)
    )
    rows: list[dict] = []
    for _, flag in meta_flags.iterrows():
        pos = flag.get(positions_col, [])
        pos = [int(p) for p in pos] if isinstance(pos, (list, tuple)) else []
        vals = flux[pos] if pos else np.empty(0)
        vals = vals[np.isfinite(vals) & (vals > 0.0)]
        covered = bool(flag[covered_col]) if covered_col is not None else True
        rows.append(
            {
                "meta_id": flag["meta_id"],
                "covered": covered,
                "n": len(pos),
                "flux_sum": float(vals.sum()) if vals.size else np.nan,
                "flux_max": float(vals.max()) if vals.size else np.nan,
            }
        )
    return pd.DataFrame(rows, columns=["meta_id", "covered", "n", "flux_sum", "flux_max"])


def combine_xray_fluxes(
    parts: Mapping[str, pd.DataFrame],
    *,
    priority: Sequence[str] = XRAY_PRIORITY,
    flux_limits: Mapping[str, float] | None = None,
) -> pd.DataFrame:
    """One X-ray flux (or upper limit) per ``meta_id`` from several catalogs.

    *parts* maps catalog label → :func:`sum_xray_flux` output. The first
    catalog in *priority* with a detection supplies ``xray_flux``. With no
    detection, the **deepest** (smallest) flux limit among the catalogs that
    cover the row becomes ``xray_flux`` with ``xray_is_limit=True``; rows no
    catalog covers stay NaN.

    Columns (indexed by ``meta_id``): ``xray_source``, ``xray_flux``,
    ``xray_n``, ``xray_is_limit``, ``xray_covered_by`` (comma list).
    """
    limits = dict(DEFAULT_XRAY_FLUX_LIMITS if flux_limits is None else flux_limits)
    cats = [c for c in priority if c in parts]
    ids = sorted({m for c in cats for m in parts[c]["meta_id"].tolist()})
    indexed = {c: parts[c].drop_duplicates("meta_id").set_index("meta_id") for c in cats}
    records = []
    for mid in ids:
        rec = {
            "meta_id": mid,
            "xray_source": "",
            "xray_flux": np.nan,
            "xray_n": 0,
            "xray_is_limit": False,
            "xray_covered_by": "",
        }
        covered = [
            c for c in cats if mid in indexed[c].index and bool(indexed[c].at[mid, "covered"])
        ]
        rec["xray_covered_by"] = ",".join(covered)
        det = next(
            (c for c in covered if np.isfinite(indexed[c].at[mid, "flux_sum"])),
            None,
        )
        if det is not None:
            rec.update(
                xray_source=det,
                xray_flux=float(indexed[det].at[mid, "flux_sum"]),
                xray_n=int(indexed[det].at[mid, "n"]),
            )
        elif covered:
            lim = {c: float(limits[c]) for c in covered if c in limits}
            if lim:
                best = min(lim, key=lim.get)
                rec.update(xray_source=best, xray_flux=lim[best], xray_is_limit=True)
        records.append(rec)
    cols = ["meta_id", "xray_source", "xray_flux", "xray_n", "xray_is_limit", "xray_covered_by"]
    return pd.DataFrame(records, columns=cols).set_index("meta_id")


# --- ratios + selection -------------------------------------------------------


def compute_flux_ratios(table: pd.DataFrame) -> pd.DataFrame:
    """Add ``radio_nufnu_erg``, ``ratio_tev_radio`` and ``ratio_tev_xray``.

    Needs ``tev_flux_erg``, ``radio_flux_jy`` + ``radio_nu_mhz`` and
    ``xray_flux`` (an upper limit when ``xray_is_limit``, which turns
    ``ratio_tev_xray`` into a **lower limit**). Missing inputs give NaN.
    """
    out = table.copy()
    out["radio_nufnu_erg"] = radio_nufnu_erg(out["radio_flux_jy"], out["radio_nu_mhz"])
    tev = pd.to_numeric(out["tev_flux_erg"], errors="coerce").to_numpy(dtype=float)
    with np.errstate(invalid="ignore", divide="ignore"):
        out["ratio_tev_radio"] = tev / out["radio_nufnu_erg"].to_numpy(dtype=float)
        xr = pd.to_numeric(out["xray_flux"], errors="coerce").to_numpy(dtype=float)
        out["ratio_tev_xray"] = np.where(xr > 0.0, tev / xr, np.nan)
    return out


@dataclass(frozen=True)
class RelicPwnConfig:
    """Selection thresholds for :func:`select_relic_pwn_candidates`."""

    alpha_column: str = "alpha_lwa"
    alpha_min: float = -0.3
    alpha_max: float = -0.1
    # alpha is accepted when [alpha - n*err, alpha + n*err] overlaps the window.
    alpha_nsigma: float = 0.0
    alpha_max_err: float = 0.5
    tev_xray_min: float = 100.0
    tev_xray_marginal: float = 10.0
    accept_lower_limits: bool = True
    exclude_source_types: tuple[str, ...] = TEVCAT_EXTRAGALACTIC_TYPES
    # Optional allow-list of TeVCat types (``None`` = everything not excluded).
    include_source_types: tuple[str, ...] | None = None


@dataclass
class RelicPwnResult:
    """Flagged table, candidate subset, funnel counts and warnings."""

    summary: dict[str, int]
    table: pd.DataFrame
    candidates: pd.DataFrame
    warnings: list[str] = field(default_factory=list)


def select_relic_pwn_candidates(
    table: pd.DataFrame,
    config: RelicPwnConfig | None = None,
) -> RelicPwnResult:
    """Flag flat-spectrum, TeV-bright / X-ray-faint rows.

    Adds ``galactic_type``, ``alpha_ok``, ``has_tev``, ``has_xray``,
    ``xray_tier`` (``"strong"`` ≥ ``tev_xray_min``, ``"marginal"`` ≥
    ``tev_xray_marginal``, else ``""``; lower limits count only when
    ``accept_lower_limits``) and ``candidate`` (galactic ∧ flat ∧ tiered).
    ``candidates`` is sorted by ``ratio_tev_xray`` descending.
    """
    cfg = config or RelicPwnConfig()
    warnings: list[str] = []
    for col in (
        cfg.alpha_column,
        "tev_flux_erg",
        "ratio_tev_xray",
        "xray_is_limit",
        "source_type",
    ):
        if col not in table.columns:
            msg = f"table missing required column {col!r}"
            raise ValueError(msg)
    out = table.copy()

    stype = out["source_type"].astype(str).str.strip()
    galactic = ~stype.isin(cfg.exclude_source_types)
    if cfg.include_source_types is not None:
        galactic &= stype.isin(cfg.include_source_types)
    out["galactic_type"] = galactic

    alpha = pd.to_numeric(out[cfg.alpha_column], errors="coerce").to_numpy(dtype=float)
    err_col = f"{cfg.alpha_column}_err"
    err = (
        pd.to_numeric(out[err_col], errors="coerce").to_numpy(dtype=float)
        if err_col in out.columns
        else np.zeros(len(out))
    )
    n_err = np.nan_to_num(err, nan=0.0) * float(cfg.alpha_nsigma)
    err_ok = ~(err > cfg.alpha_max_err) if err_col in out.columns else np.ones(len(out), bool)
    out["alpha_ok"] = (
        np.isfinite(alpha)
        & err_ok
        & (alpha + n_err >= cfg.alpha_min)
        & (alpha - n_err <= cfg.alpha_max)
    )

    out["has_tev"] = np.isfinite(pd.to_numeric(out["tev_flux_erg"], errors="coerce"))
    ratio = pd.to_numeric(out["ratio_tev_xray"], errors="coerce").to_numpy(dtype=float)
    is_limit = out["xray_is_limit"].fillna(False).to_numpy(dtype=bool)
    out["has_xray"] = np.isfinite(ratio)
    usable = np.isfinite(ratio) & (cfg.accept_lower_limits | ~is_limit)
    tier = np.full(len(out), "", dtype=object)
    tier[usable & (ratio >= cfg.tev_xray_marginal)] = "marginal"
    tier[usable & (ratio >= cfg.tev_xray_min)] = "strong"
    out["xray_tier"] = tier
    out["candidate"] = out["galactic_type"] & out["alpha_ok"] & (out["xray_tier"] != "")

    cand = out.loc[out["candidate"]].sort_values("ratio_tev_xray", ascending=False)
    flat_gal = out["galactic_type"] & out["alpha_ok"]
    summary = {
        "n_input": len(out),
        "n_galactic_type": int(out["galactic_type"].sum()),
        "n_alpha_finite": int((out["galactic_type"] & np.isfinite(alpha)).sum()),
        "n_flat": int(flat_gal.sum()),
        "n_flat_with_tev": int((flat_gal & out["has_tev"]).sum()),
        "n_flat_with_xray_ratio": int((flat_gal & out["has_tev"] & out["has_xray"]).sum()),
        "n_candidate_marginal_or_better": len(cand),
        "n_candidate_strong": int((cand["xray_tier"] == "strong").sum()),
        "n_candidate_lower_limit": int(cand["xray_is_limit"].fillna(False).sum()),
    }
    if summary["n_flat"] and not summary["n_flat_with_xray_ratio"]:
        warnings.append(
            "no flat-spectrum Galactic row has an X-ray flux or limit "
            "(outside eRASS:3 coverage and 2RXS unmatched?)"
        )
    return RelicPwnResult(summary=summary, table=out, candidates=cand, warnings=warnings)


def summarize_relic_pwn(result: RelicPwnResult, config: RelicPwnConfig | None = None) -> str:
    """Multi-line funnel summary for notebook printout."""
    cfg = config or RelicPwnConfig()
    s = result.summary
    rows = [
        ("TeVCat-matched LWA rows", s["n_input"]),
        ("  non-extragalactic source_type", s["n_galactic_type"]),
        (f"  + finite {cfg.alpha_column}", s["n_alpha_finite"]),
        (f"  + flat ({cfg.alpha_min:g} <= alpha <= {cfg.alpha_max:g})", s["n_flat"]),
        ("  + TeV energy flux", s["n_flat_with_tev"]),
        ("  + X-ray flux or limit (ratio defined)", s["n_flat_with_xray_ratio"]),
        (
            f"  F_TeV/F_X >= {cfg.tev_xray_marginal:g} (marginal or better)",
            s["n_candidate_marginal_or_better"],
        ),
        (f"  F_TeV/F_X >= {cfg.tev_xray_min:g} (strong)", s["n_candidate_strong"]),
        ("  candidates resting on an X-ray limit only", s["n_candidate_lower_limit"]),
    ]
    width = max(len(label) for label, _ in rows) + 2
    lines = [f"{label + ':':<{width}}{value:6d}" for label, value in rows]
    if result.warnings:
        lines += ["", "Warnings:", *(f"  - {w}" for w in result.warnings)]
    return "\n".join(lines)
