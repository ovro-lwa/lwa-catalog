"""Stack Compton-y maps at OVRO-LWA ultra-steep-spectrum (USS) positions.

Question: do sources with a steep *in-band* LWA spectrum (``α_low``, 18–82 MHz)
sit in thermal-SZ-bright environments (merging-cluster fossils / radio phoenices)?

Pipeline (post-hoc, report-only — nothing is written onto the metacatalog):

1. :func:`build_uss_table` — weighted power-law ``α_low`` over unconfused
   ``Total_flux_cal_{band}``, USS flags, contaminant flags (flat-spectrum NVSS
   two-point α, z>2 MilliQuas / RFC / UNVEIL AGN) and PSZ2 proximity.
2. :func:`select_stack_samples` — USS pools, strata-matched non-USS controls,
   random-sky nulls (DR6 footprint and all-sky), PSZ2 positive control.
3. :func:`fetch_cutouts` — CDS hips2fits cutouts (cached on disk) of
   ``CDS/P/ACT/Planck/DR6/Compton-y`` (real y, 22.5 % of the sky) and the
   Planck R2 HFI 100/143/217/353 GHz maps (all-sky, K_CMB).
4. :func:`measure_apertures` — disc-minus-ring photometry at several radii.
5. :func:`fit_cilc` / :func:`add_hfi_y` — constrained ILC on the HFI aperture
   values (tSZ response analytic, CMB nulled, optional dust null).
6. :func:`stack_means`, :func:`compare_samples`, :func:`dose_response`,
   :func:`psz2_calibration`, :func:`stacked_radial_profile`.

Caveats baked into the design: the Planck SZ catalog (PSZ2) tops out at
``z≈0.97`` so it cannot identify ``z>2`` AGN — AGN exclusion uses MilliQuas
``z``, RFC and UNVEIL instead. HFI bandpasses are ignored (band-centre
responses), so the HFI estimator is checked against DR6 at PSZ2 clusters.
"""

from __future__ import annotations

import io
import json
import math
import time
import urllib.parse
import urllib.request
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd

from lwa_catalog.constants import SUBBAND_BANDS_MHZ, SUBBAND_REF_FREQ_MHZ, band_frequency_hz
from lwa_catalog.create.merge import associate_catalogs

HIPS2FITS_URL = "https://alasky.cds.unistra.fr/hips-image-services/hips2fits"
VIZIER_PSZ2_URL = (
    "https://vizier.cfa.harvard.edu/viz-bin/asu-tsv?-source=J/A%2BA/594/A27/psz2"
    "&-out.max=unlimited&-out.add=_RAJ2000,_DEJ2000"
)
DR6_HIPS = "CDS/P/ACT/Planck/DR6/Compton-y"
DR6_BEAM_ARCMIN = 1.6
#: channel GHz -> (HiPS id, native beam FWHM arcmin)
HFI_CHANNELS: dict[int, tuple[str, float]] = {
    100: ("CDS/P/PLANCK/R2/HFI100", 9.66),
    143: ("CDS/P/PLANCK/R2/HFI143", 7.22),
    217: ("CDS/P/PLANCK/R2/HFI217", 4.90),
    353: ("CDS/P/PLANCK/R2/HFI353", 4.92),
}
NVSS_5SIGMA_JY = 2.5e-3
T_CMB_K = 2.7255
H_OVER_K_K_PER_GHZ = 0.04799243

#: Sample names produced by :func:`select_stack_samples`.
USS_POOLS = ("L1", "L1s")


@dataclass(frozen=True)
class YStackConfig:
    """Selection, sampling and photometry settings for the y stack."""

    # USS selection (in-band LWA power law, S ∝ ν^α)
    alpha_max: float = -1.2
    alpha_steep: float = -1.5
    max_alpha_sigma: float = 0.4
    min_bands: int = 5
    min_lever_ln: float = math.log(2.0)
    control_alpha_min: float = -1.0
    dec_min: float = -30.0
    min_abs_b: float = 25.0
    # contaminant flags
    flat_alpha_min: float = -0.5  # NVSS 78 MHz→1.4 GHz α above this is "flat"
    hiz_agn_z_min: float = 2.0
    hiz_match_arcsec: float = 15.0  # fixed MilliQuas gate (optical-purity ≈0.97 at 15″)
    psz2_match_arcmin: float = 5.0
    psz2_min_snr: float = 5.0
    # known-cluster exclusion (PSZ2 / ACT DR5 positions + harmonized 'cluster' associations)
    cluster_exclude_arcmin: float = 15.0
    cluster_search_arcmin: float = 30.0  # separations are stored out to this radius
    # sampling
    cap: int | None = None  # per-pool cap (None = every selected source)
    control_ratio: float = 1.0
    n_random: int = 400
    n_cov: int = 800
    seed: int = 7
    # photometry
    aperture_radii_arcmin: tuple[float, ...] = (5.0, 10.0, 15.0, 20.0)
    primary_radius_arcmin: float = 10.0
    annulus_arcmin: tuple[float, float] = (30.0, 50.0)
    common_fwhm_arcmin: float = 10.0
    fov_deg: float = 2.0
    npix: int = 100
    workers: int = 8

    def __post_init__(self) -> None:
        if self.primary_radius_arcmin not in self.aperture_radii_arcmin:
            raise ValueError("primary_radius_arcmin must be one of aperture_radii_arcmin")
        if max(self.aperture_radii_arcmin) >= self.annulus_arcmin[0]:
            raise ValueError("aperture radii must lie inside the background annulus")
        if self.annulus_arcmin[1] * 2.0 > self.fov_deg * 60.0:
            raise ValueError("background annulus does not fit in the cutout FOV")


@dataclass(frozen=True)
class CilcModel:
    """Constrained-ILC weights per aperture radius (arcmin)."""

    channels: tuple[int, ...]
    weights4: dict[float, np.ndarray]  # tSZ=1, CMB=0, dust=0
    weights3: dict[float, np.ndarray]  # first three channels, tSZ=1, CMB=0
    noise4: dict[float, float]  # σ_y per aperture from random-sky covariance
    noise3: dict[float, float]
    n_cov: int


@dataclass
class YStackResult:
    """Tables from :func:`stack_ystack` (y in units of 1e-6)."""

    measurements: pd.DataFrame
    cilc: CilcModel
    means: pd.DataFrame
    vs_control: pd.DataFrame
    vs_random: pd.DataFrame
    dose: pd.DataFrame
    calibration: pd.DataFrame
    summary: dict[str, float | int | str] = field(default_factory=dict)
    warnings: list[str] = field(default_factory=list)


def rtag(radius_arcmin: float) -> str:
    """Column suffix for an aperture radius, e.g. ``10.0`` → ``"10"``."""
    return f"{radius_arcmin:g}"


# ---------------------------------------------------------------------------
# USS list
# ---------------------------------------------------------------------------
def fit_inband_powerlaw(spec: pd.DataFrame, config: YStackConfig | None = None) -> pd.DataFrame:
    """Weighted ``ln S`` vs ``ln ν`` fit over unconfused calibrated Total-flux subbands.

    Uses ``Total_flux_cal_{band}`` / ``E_Total_flux_cal_{band}`` where
    ``n_confused_{band} == 1``. Returns ``alpha_lwa``, ``alpha_lwa_err``
    (χ²-inflated), ``alpha_lwa_chi2r``, ``alpha_lwa_nb``, ``alpha_lwa_lever``
    (ln-frequency lever arm) and ``S78`` (78 MHz calibrated Total flux, NaN when
    unusable). Rows failing ``min_bands`` or a degenerate fit are NaN.
    """
    cfg = config or YStackConfig()
    n = len(spec)
    sw = np.zeros(n)
    sx = np.zeros(n)
    sy = np.zeros(n)
    sxx = np.zeros(n)
    sxy = np.zeros(n)
    nb = np.zeros(n, dtype=int)
    xmin = np.full(n, np.inf)
    xmax = np.full(n, -np.inf)
    used: list[tuple[float, np.ndarray, np.ndarray, np.ndarray, np.ndarray]] = []
    for band in SUBBAND_BANDS_MHZ:
        s_col, e_col, c_col = (
            f"Total_flux_cal_{band}",
            f"E_Total_flux_cal_{band}",
            f"n_confused_{band}",
        )
        if s_col not in spec or e_col not in spec or c_col not in spec:
            continue
        s = spec[s_col].to_numpy(float)
        e = spec[e_col].to_numpy(float)
        ok = np.isfinite(s) & np.isfinite(e) & (s > 0) & (e > 0) & (spec[c_col].to_numpy() == 1)
        x = math.log(band_frequency_hz(band) / 1e6 / SUBBAND_REF_FREQ_MHZ)
        s_safe = np.where(ok, s, 1.0)
        sig = np.where(ok, e / s_safe, np.inf)
        w = np.where(ok, 1.0 / sig**2, 0.0)
        y = np.where(ok, np.log(s_safe), 0.0)
        sw += w
        sx += w * x
        sy += w * y
        sxx += w * x * x
        sxy += w * x * y
        nb += ok
        xmin = np.where(ok, np.minimum(xmin, x), xmin)
        xmax = np.where(ok, np.maximum(xmax, x), xmax)
        used.append((x, ok, y, sig, w))
    det = sw * sxx - sx**2
    good = (nb >= cfg.min_bands) & (det > 0)
    with np.errstate(invalid="ignore", divide="ignore"):
        alpha = (sw * sxy - sx * sy) / det
        a0 = (sy - alpha * sx) / sw
        sig_alpha = np.sqrt(sw / det)
        chi2 = np.zeros(n)
        for x, ok, y, sig, _w in used:
            chi2 += np.where(ok, ((y - a0 - alpha * x) / sig) ** 2, 0.0)
        chi2r = chi2 / np.maximum(nb - 2, 1)
        err = sig_alpha * np.sqrt(np.maximum(1.0, chi2r))
    s78_col = "Total_flux_cal_78MHz"
    s78 = spec[s78_col].to_numpy(float) if s78_col in spec else np.full(n, np.nan)
    s78 = np.where(np.isfinite(s78) & (s78 > 0), s78, np.nan)
    return pd.DataFrame(
        {
            "alpha_lwa": np.where(good, alpha, np.nan),
            "alpha_lwa_err": np.where(good, err, np.nan),
            "alpha_lwa_chi2r": np.where(good, chi2r, np.nan),
            "alpha_lwa_nb": nb,
            "alpha_lwa_lever": np.where(good, xmax - xmin, np.nan),
            "S78": s78,
        },
        index=spec.index,
    )


def nvss_two_point_alpha(spec: pd.DataFrame) -> pd.DataFrame:
    """Two-point α(78 MHz → 1.4 GHz); an NVSS non-detection is an upper limit.

    ``alpha_nvss_kind`` is ``"det"`` (unique NVSS hit), ``"upper"`` (no NVSS
    source above ``NVSS_5SIGMA_JY``) or ``"none"``. Only ``"det"`` rows can be
    flagged flat-spectrum.
    """
    n = len(spec)
    need = (
        "Total_flux_cal_78MHz",
        "n_confused_78MHz",
        "n_assoc_NVSS",
        "Total_flux_NVSS",
    )
    if any(c not in spec for c in need):
        return pd.DataFrame(
            {"alpha_nvss": np.full(n, np.nan), "alpha_nvss_kind": np.full(n, "none")},
            index=spec.index,
        )
    s78 = spec["Total_flux_cal_78MHz"].to_numpy(float)
    ok78 = np.isfinite(s78) & (s78 > 0) & (spec["n_confused_78MHz"].to_numpy() == 1)
    nas = spec["n_assoc_NVSS"].to_numpy(float)
    snv = spec["Total_flux_NVSS"].to_numpy(float)
    lr = math.log(1400.0 / 78.0)
    det = ok78 & (nas == 1) & np.isfinite(snv) & (snv > 0)
    ul = ok78 & (nas == 0)
    with np.errstate(invalid="ignore", divide="ignore"):
        a_det = np.log(snv / s78) / lr
        a_ul = np.log(NVSS_5SIGMA_JY / s78) / lr
    return pd.DataFrame(
        {
            "alpha_nvss": np.where(det, a_det, np.where(ul, a_ul, np.nan)),
            "alpha_nvss_kind": np.where(det, "det", np.where(ul, "upper", "none")),
        },
        index=spec.index,
    )


def load_psz2(cache_dir: Path | str, *, refresh: bool = False) -> pd.DataFrame:
    """Planck PSZ2 (Planck 2015 XXVII) from VizieR; cached as TSV under *cache_dir*."""
    cache = Path(cache_dir) / "psz2_raw.tsv"
    if refresh or not cache.is_file():
        cache.parent.mkdir(parents=True, exist_ok=True)
        with urllib.request.urlopen(VIZIER_PSZ2_URL, timeout=120) as resp:
            cache.write_bytes(resp.read())
    lines = [ln for ln in cache.read_text().splitlines() if ln and not ln.startswith("#")]
    hdr = lines[0].split("\t")
    rows = [ln.split("\t") for ln in lines[2:] if len(ln.split("\t")) == len(hdr)]
    df = pd.DataFrame(rows, columns=hdr)
    out = pd.DataFrame(
        {
            "name": df["Name"].str.strip(),
            "ra": pd.to_numeric(df["_RAJ2000"], errors="coerce"),
            "dec": pd.to_numeric(df["_DEJ2000"], errors="coerce"),
            "snr": pd.to_numeric(df["SNR"], errors="coerce"),
            "z": pd.to_numeric(df["z"], errors="coerce"),
        }
    )
    return out.dropna(subset=["ra", "dec"]).reset_index(drop=True)


def _nearest_within(
    ra_deg: np.ndarray, dec_deg: np.ndarray, ref: pd.DataFrame, *, radius_arcmin: float
) -> tuple[np.ndarray, np.ndarray]:
    """Index (``-1`` = none) and separation (arcmin, NaN = none) of the nearest *ref* row.

    *ref* needs ``ra`` / ``dec`` columns. Reuses
    :func:`~lwa_catalog.create.merge.associate_catalogs` with a fixed ``BMAJ`` on both sides.
    """
    from astropy import units as u
    from astropy.coordinates import SkyCoord

    n = len(ra_deg)
    idx = np.full(n, -1, dtype=int)
    sep = np.full(n, np.nan)
    if n == 0 or ref.empty:
        return idx, sep
    bmaj = radius_arcmin / 60.0
    base = pd.DataFrame({"RA": ra_deg, "DEC": dec_deg, "BMAJ": bmaj})
    refm = pd.DataFrame({"RA": ref.ra.to_numpy(), "DEC": ref.dec.to_numpy(), "BMAJ": bmaj})
    hits, _ = associate_catalogs(base, refm)
    if not hits:
        return idx, sep
    base_sc = SkyCoord(np.asarray(ra_deg) * u.deg, np.asarray(dec_deg) * u.deg)
    ref_sc = SkyCoord(refm.RA.to_numpy() * u.deg, refm.DEC.to_numpy() * u.deg)
    for i, js in hits.items():
        d = base_sc[i].separation(ref_sc[js]).arcmin
        k = int(np.argmin(d))
        idx[i] = js[k]
        sep[i] = float(d[k])
    return idx, sep


def match_psz2(
    ra_deg: np.ndarray,
    dec_deg: np.ndarray,
    psz2: pd.DataFrame,
    *,
    radius_arcmin: float,
) -> pd.DataFrame:
    """Nearest PSZ2 cluster within *radius_arcmin* of each position.

    Returns ``psz2_sep_arcmin``, ``psz2_name``, ``psz2_z``, ``psz2_snr``
    (NaN / empty when unmatched) and ``has_psz2``.
    """
    idx, sep = _nearest_within(
        np.asarray(ra_deg), np.asarray(dec_deg), psz2, radius_arcmin=radius_arcmin
    )
    hit = idx >= 0
    safe = np.where(hit, idx, 0)

    def pick(col: str, fill: object) -> np.ndarray:
        if psz2.empty:
            return np.full(len(idx), fill, dtype=object if isinstance(fill, str) else float)
        return np.where(hit, psz2[col].to_numpy()[safe], fill)

    return pd.DataFrame(
        {
            "psz2_sep_arcmin": sep,
            "psz2_name": pick("name", ""),
            "psz2_z": pick("z", np.nan),
            "psz2_snr": pick("snr", np.nan),
            "has_psz2": hit,
        }
    )


ACT_DR5_URL = (
    "https://lambda.gsfc.nasa.gov/data/suborbital/ACT/ACT_dr5/DR5_cluster-catalog_v1.1.fits"
)


def load_act_dr5(cache_dir: Path | str, *, refresh: bool = False) -> pd.DataFrame:
    """ACT DR5 SZ cluster catalog (Hilton+2021); cached under *cache_dir*.

    Returns ``name``, ``ra``, ``dec``, ``snr``, ``z`` (NaN when no redshift).
    """
    from astropy.table import Table

    path = Path(cache_dir) / "act_dr5_clusters.fits"
    if refresh or not path.is_file():
        path.parent.mkdir(parents=True, exist_ok=True)
        with urllib.request.urlopen(ACT_DR5_URL, timeout=300) as resp:
            path.write_bytes(resp.read())
    t = Table.read(path)
    z = np.ma.filled(np.ma.asarray(t["redshift"]).astype(float), np.nan)
    return pd.DataFrame(
        {
            "name": [str(x).strip() for x in t["name"]],
            "ra": np.asarray(t["RADeg"], float),
            "dec": np.asarray(t["decDeg"], float),
            "snr": np.asarray(t["SNR"], float),
            "z": z,
        }
    )


def nearest_known_cluster(
    ra_deg: np.ndarray,
    dec_deg: np.ndarray,
    known_clusters: dict[str, pd.DataFrame] | None,
    *,
    search_arcmin: float,
) -> pd.DataFrame:
    """Nearest cluster over several catalogs (each needs ``ra`` / ``dec`` / ``name``).

    Returns ``known_cluster_sep_arcmin`` (NaN when nothing within *search_arcmin*),
    ``known_cluster_name`` and ``known_cluster_catalog``.
    """
    n = len(ra_deg)
    sep = np.full(n, np.nan)
    name = np.full(n, "", dtype=object)
    cat = np.full(n, "", dtype=object)
    for label, ref in (known_clusters or {}).items():
        idx, d = _nearest_within(
            np.asarray(ra_deg), np.asarray(dec_deg), ref, radius_arcmin=search_arcmin
        )
        better = np.isfinite(d) & (~np.isfinite(sep) | (d < sep))
        sep = np.where(better, d, sep)
        name = np.where(better, ref["name"].to_numpy()[np.where(idx >= 0, idx, 0)], name)
        cat = np.where(better, label, cat)
    return pd.DataFrame(
        {
            "known_cluster_sep_arcmin": sep,
            "known_cluster_name": name,
            "known_cluster_catalog": cat,
        }
    )


def _unique_assoc_flag(assoc: pd.DataFrame, meta_ids: pd.Series, catalog: str) -> np.ndarray:
    sel = assoc[(assoc["catalog"] == catalog) & (assoc["n_ref"] == 1)]
    return meta_ids.isin(set(sel["meta_id"])).to_numpy()


def milliquas_redshift_match(
    base: pd.DataFrame, milliquas: pd.DataFrame | None, *, radius_arcsec: float
) -> pd.DataFrame:
    """Highest MilliQuas ``z`` within *radius_arcsec* of each LWA position.

    Direct :func:`~lwa_catalog.create.merge.associate_catalogs` match (fixed
    radius on both sides) so AGN exclusion is not limited to the
    radio-adopted-only optical associations. Returns ``mq_z`` / ``mq_class``
    (NaN / ``""`` when nothing within the radius or no redshift).
    """
    n = len(base)
    out = pd.DataFrame({"mq_z": np.full(n, np.nan), "mq_class": np.full(n, "", dtype=object)})
    if milliquas is None or milliquas.empty or n == 0:
        return out
    mq = milliquas[np.isfinite(milliquas["z"].to_numpy(float))].reset_index(drop=True)
    if mq.empty:
        return out
    rad = radius_arcsec / 3600.0
    lwa = pd.DataFrame({"RA": base.RA.to_numpy(), "DEC": base.DEC.to_numpy(), "BMAJ": rad})
    ref = pd.DataFrame({"RA": mq.RA.to_numpy(), "DEC": mq.DEC.to_numpy(), "BMAJ": rad})
    hits, _ = associate_catalogs(lwa, ref)
    z_all = mq["z"].to_numpy(float)
    cls_all = mq["class_primary"].astype(str).to_numpy()
    for i, js in hits.items():
        k = js[int(np.argmax(z_all[js]))]
        out.iloc[i, 0] = z_all[k]
        out.iloc[i, 1] = cls_all[k]
    return out


def build_uss_table(
    spec: pd.DataFrame,
    assoc: pd.DataFrame,
    config: YStackConfig | None = None,
    *,
    milliquas: pd.DataFrame | None = None,
    psz2: pd.DataFrame | None = None,
    known_clusters: dict[str, pd.DataFrame] | None = None,
) -> pd.DataFrame:
    """Per-source table: in-band α, USS flags, contaminant flags, PSZ2 proximity.

    *spec* is ``metacatalog_spectral.parquet`` (needs ``Total_flux_cal_*``,
    ``E_Total_flux_cal_*``, ``n_confused_*``); *assoc* is
    ``metacatalog_associations.parquet``. Flags:

    - ``uss`` / ``uss_steep`` — α_low < ``alpha_max`` / ``alpha_steep`` with
      ``alpha_lwa_err < max_alpha_sigma`` and a lever arm ≥ ``min_lever_ln``.
    - ``flat_radio`` — NVSS two-point α (a detection) > ``flat_alpha_min``.
    - ``hiz_agn`` — MilliQuas ``z > hiz_agn_z_min`` within ``hiz_match_arcsec`` (direct
      match, not the radio-adopted-only associations) or a unique RFC / UNVEIL association.
    - ``clean`` — neither of the above.
    - ``has_psz2`` — within ``psz2_match_arcmin`` of a PSZ2 cluster.
    - ``assoc_cluster`` — harmonized ``cluster`` class in the associations (RedMaPPer,
      Xu2022, MCXC, ...).
    - ``known_cluster`` — ``assoc_cluster`` or within ``cluster_exclude_arcmin`` of any
      catalog in *known_clusters* (e.g. PSZ2, ACT DR5); the nearest one is in
      ``known_cluster_sep_arcmin`` / ``known_cluster_name`` / ``known_cluster_catalog``.
    """
    from astropy import units as u
    from astropy.coordinates import SkyCoord

    cfg = config or YStackConfig()
    base = spec[["meta_id", "RA", "DEC"]].reset_index(drop=True).copy()
    fit = fit_inband_powerlaw(spec, cfg).reset_index(drop=True)
    nv = nvss_two_point_alpha(spec).reset_index(drop=True)
    base = pd.concat([base, fit, nv], axis=1)
    gal = SkyCoord(base.RA.to_numpy() * u.deg, base.DEC.to_numpy() * u.deg).galactic
    base["glon"] = gal.l.deg
    base["glat"] = gal.b.deg

    base["uss"] = (
        (base.alpha_lwa < cfg.alpha_max)
        & (base.alpha_lwa_err < cfg.max_alpha_sigma)
        & (base.alpha_lwa_lever >= cfg.min_lever_ln)
    )
    base["uss_steep"] = base.uss & (base.alpha_lwa < cfg.alpha_steep)

    for catalog, col in (
        ("RFC", "has_rfc"),
        ("UNVEIL", "has_unveil"),
        ("MilliQuas", "has_milliquas"),
        ("RedMaPPer", "has_redmapper"),
        ("MCXC", "has_mcxc"),
        ("Xu2022", "has_xu2022"),
        ("eRASS3", "has_erass3"),
    ):
        base[col] = _unique_assoc_flag(assoc, base.meta_id, catalog)
    mq = milliquas_redshift_match(base, milliquas, radius_arcsec=cfg.hiz_match_arcsec)
    base["mq_z"] = mq["mq_z"].to_numpy()
    base["mq_class"] = mq["mq_class"].to_numpy()

    base["flat_radio"] = (base.alpha_nvss_kind == "det") & (base.alpha_nvss > cfg.flat_alpha_min)
    base["hiz_agn"] = (base.mq_z > cfg.hiz_agn_z_min) | base.has_rfc | base.has_unveil
    base["clean"] = ~base.flat_radio & ~base.hiz_agn

    if psz2 is not None:
        m = match_psz2(
            base.RA.to_numpy(), base.DEC.to_numpy(), psz2, radius_arcmin=cfg.psz2_match_arcmin
        )
        base = pd.concat([base, m], axis=1)
    else:
        base["has_psz2"] = False

    from lwa_catalog.analyze.associations import harmonize_associations, meta_ids_for_classes

    cluster_ids = meta_ids_for_classes(harmonize_associations(assoc), "cluster")
    base["assoc_cluster"] = base.meta_id.isin(set(cluster_ids)).to_numpy()
    kc = nearest_known_cluster(
        base.RA.to_numpy(),
        base.DEC.to_numpy(),
        known_clusters,
        search_arcmin=cfg.cluster_search_arcmin,
    )
    base = pd.concat([base, kc], axis=1)
    base["known_cluster"] = base.assoc_cluster | (
        base.known_cluster_sep_arcmin <= cfg.cluster_exclude_arcmin
    )
    return base


def summarize_uss_table(base: pd.DataFrame, config: YStackConfig | None = None) -> pd.DataFrame:
    """Counts and contaminant fractions for ALL / USS / steep USS (Dec and |b| cuts)."""
    cfg = config or YStackConfig()
    foot = (base.DEC > cfg.dec_min) & (base.glat.abs() > cfg.min_abs_b)
    rows = []
    for name, m in (
        ("all (Dec,|b| cut)", foot),
        ("USS", foot & base.uss),
        ("USS steep", foot & base.uss_steep),
    ):
        sub = base[m]
        rows.append(
            {
                "list": name,
                "N": len(sub),
                "flat_radio": int(sub.flat_radio.sum()),
                "hiz_agn": int(sub.hiz_agn.sum()),
                "mq_z>zmin": int((sub.mq_z > cfg.hiz_agn_z_min).sum()),
                "mq_z_known": int(sub.mq_z.notna().sum()),
                "has_psz2": int(sub.has_psz2.sum()),
                "assoc_cluster": int(sub.assoc_cluster.sum()) if "assoc_cluster" in sub else 0,
                "known_cluster": int(sub.known_cluster.sum()) if "known_cluster" in sub else 0,
                "clean": int(sub.clean.sum()),
                "clean, no known cluster": int(
                    (sub.clean & ~sub.known_cluster).sum()
                    if "known_cluster" in sub
                    else sub.clean.sum()
                ),
            }
        )
    return pd.DataFrame(rows)


# ---------------------------------------------------------------------------
# Footprint + samples
# ---------------------------------------------------------------------------
class Dr6Footprint:
    """ACT+Planck DR6 y-map footprint (finite pixels of an all-sky CAR image)."""

    def __init__(self, cache_dir: Path | str) -> None:
        from astropy.io import fits
        from astropy.wcs import WCS

        path = Path(cache_dir) / "dr6_footprint.fits"
        if not path.is_file():
            path.parent.mkdir(parents=True, exist_ok=True)
            params = {
                "hips": DR6_HIPS,
                "width": 1440,
                "height": 720,
                "fov": 360,
                "projection": "CAR",
                "coordsys": "icrs",
                "ra": 180,
                "dec": 0,
                "format": "fits",
            }
            url = f"{HIPS2FITS_URL}?{urllib.parse.urlencode(params)}"
            with urllib.request.urlopen(url, timeout=300) as resp:
                path.write_bytes(resp.read())
        with fits.open(path) as hdul:
            self._wcs = WCS(hdul[0].header).celestial
            self._finite = np.isfinite(np.squeeze(hdul[0].data))

    def contains(self, ra_deg: np.ndarray, dec_deg: np.ndarray) -> np.ndarray:
        x, y = self._wcs.world_to_pixel_values(np.asarray(ra_deg) % 360.0, np.asarray(dec_deg))
        ok_xy = np.isfinite(x) & np.isfinite(y)
        xi = np.rint(np.where(ok_xy, x, -1)).astype(int)
        yi = np.rint(np.where(ok_xy, y, -1)).astype(int)
        ny, nx = self._finite.shape
        ok = ok_xy & (xi >= 0) & (xi < nx) & (yi >= 0) & (yi < ny)
        out = np.zeros(len(xi), dtype=bool)
        out[ok] = self._finite[yi[ok], xi[ok]]
        return out


def _strata_keys(df: pd.DataFrame) -> pd.Series:
    ls = np.log10(df["S78"].clip(lower=1e-3))
    return pd.Series(
        [
            f"{a}|{b}|{c}"
            for a, b, c in zip(
                np.floor(ls / 0.3).astype(int),
                np.digitize(df["glat"].abs(), [40, 60]),
                np.digitize(df["DEC"], [-10, 5]),
                strict=True,
            )
        ],
        index=df.index,
    )


def _random_positions(
    rng: np.random.Generator,
    n: int,
    *,
    dec_range: tuple[float, float],
    min_abs_b: float,
    footprint: Dr6Footprint | None = None,
) -> pd.DataFrame:
    from astropy import units as u
    from astropy.coordinates import SkyCoord

    m = n * 30 if footprint is not None else n * 6
    ra = rng.uniform(0, 360, m)
    dec = np.degrees(
        np.arcsin(
            rng.uniform(np.sin(np.radians(dec_range[0])), np.sin(np.radians(dec_range[1])), m)
        )
    )
    keep = np.abs(SkyCoord(ra * u.deg, dec * u.deg).galactic.b.deg) > min_abs_b
    if footprint is not None:
        keep &= footprint.contains(ra, dec)
    return pd.DataFrame({"RA": ra[keep][:n], "DEC": dec[keep][:n]})


_CARRY_COLUMNS = (
    "alpha_lwa",
    "alpha_lwa_err",
    "S78",
    "glat",
    "flat_radio",
    "hiz_agn",
    "clean",
    "has_psz2",
    "mq_z",
    "assoc_cluster",
    "known_cluster",
    "known_cluster_sep_arcmin",
)


def select_stack_samples(
    base: pd.DataFrame,
    psz2: pd.DataFrame,
    footprint: Dr6Footprint,
    config: YStackConfig | None = None,
    *,
    known_clusters: dict[str, pd.DataFrame] | None = None,
) -> pd.DataFrame:
    """Positions to stack: USS pools, matched controls, random nulls, PSZ2 positives.

    Samples (column ``sample``):

    - ``L1`` / ``L1s`` — USS and steep USS (``cap`` applied per pool; contaminant
      flags are carried, **not** applied: filter by ``clean`` at analysis time).
    - ``ctrl_L1`` / ``ctrl_L1s`` — non-USS (``alpha_lwa > control_alpha_min``,
      small σ) drawn in the same ``log10 S78`` / ``|b|`` / Dec strata,
      ``control_ratio`` × the pool size where available.
    - ``random`` — random sky inside the DR6 footprint (Dec −30…+20°).
    - ``random_cov`` — all-sky random positions (Dec > ``dec_min``); also supplies
      the HFI cILC covariance.
    - ``psz2`` — PSZ2 clusters with SNR ≥ ``psz2_min_snr`` in the DR6 footprint.

    The returned table has ``in_dr6`` and the carried flag columns for every row
    (neutral values for random / PSZ2 rows). Random and PSZ2 positions get
    ``known_cluster_sep_arcmin`` / ``known_cluster`` from *known_clusters* so the same
    exclusion can be applied to nulls and controls.
    """
    cfg = config or YStackConfig()
    rng = np.random.default_rng(cfg.seed)
    b = base[np.isfinite(base.S78) & (base.S78 > 0)].copy()
    b["in_dr6"] = footprint.contains(b.RA.to_numpy(), b.DEC.to_numpy())
    foot = (b.DEC > cfg.dec_min) & (b.glat.abs() > cfg.min_abs_b)
    pools = {"L1": b.uss, "L1s": b.uss_steep}

    frames: list[pd.DataFrame] = []
    uss_frames: dict[str, pd.DataFrame] = {}
    for name, mask in pools.items():
        sel = b[mask & foot]
        if cfg.cap is not None and len(sel) > cfg.cap:
            sel = sel.sample(cfg.cap, random_state=int(rng.integers(1_000_000_000)))
        uss_frames[name] = sel
        frames.append(sel.assign(sample=name, kind="uss"))

    ctrl_pool = b[
        foot & (b.alpha_lwa > cfg.control_alpha_min) & (b.alpha_lwa_err < cfg.max_alpha_sigma)
    ]
    ctrl_pool = ctrl_pool[~ctrl_pool.uss]
    groups = {k: g for k, g in ctrl_pool.groupby(_strata_keys(ctrl_pool))}
    for name, tgt in uss_frames.items():
        picks = []
        for key, grp in tgt.groupby(_strata_keys(tgt)):
            cands = groups.get(key)
            if cands is None or len(cands) == 0:
                continue
            k = min(int(math.ceil(len(grp) * cfg.control_ratio)), len(cands))
            picks.append(cands.sample(k, random_state=int(rng.integers(1_000_000_000))))
        if picks:
            frames.append(pd.concat(picks).assign(sample=f"ctrl_{name}", kind="ctrl"))

    n_rand = cfg.n_random if cfg.cap is None else min(cfg.cap, cfg.n_random)
    rnd = _random_positions(
        rng, n_rand, dec_range=(-30.0, 20.0), min_abs_b=cfg.min_abs_b, footprint=footprint
    )
    frames.append(rnd.assign(sample="random", kind="random", meta_id=-1))
    cov = _random_positions(rng, cfg.n_cov, dec_range=(cfg.dec_min, 90.0), min_abs_b=cfg.min_abs_b)
    frames.append(cov.assign(sample="random_cov", kind="random", meta_id=-2))

    pz = psz2[(psz2.dec > cfg.dec_min) & (psz2.snr >= cfg.psz2_min_snr)]
    pz = pz[footprint.contains(pz.ra.to_numpy(), pz.dec.to_numpy())]
    pz = pz.sort_values("snr", ascending=False)
    if cfg.cap is not None:
        pz = pz.head(cfg.cap)
    frames.append(
        pd.DataFrame(
            {
                "RA": pz.ra.to_numpy(),
                "DEC": pz.dec.to_numpy(),
                "sample": "psz2",
                "kind": "psz2",
                "meta_id": -3,
            }
        )
    )

    out = pd.concat(frames, ignore_index=True)
    out["in_dr6"] = footprint.contains(out.RA.to_numpy(), out.DEC.to_numpy())
    neutral = {
        "alpha_lwa": np.nan,
        "alpha_lwa_err": np.nan,
        "S78": np.nan,
        "glat": np.nan,
        "flat_radio": False,
        "hiz_agn": False,
        "clean": True,
        "has_psz2": False,
        "mq_z": np.nan,
        "assoc_cluster": False,
        "known_cluster": False,
        "known_cluster_sep_arcmin": np.nan,
    }
    # Separations to known clusters: recomputed for every row when catalogs are passed
    # (so USS / controls / nulls share one definition); otherwise only the random / PSZ2
    # rows are filled and the USS / control rows keep what *base* carried.
    unmatched = (
        np.ones(len(out), dtype=bool)
        if known_clusters is not None
        else ~out["kind"].isin(["uss", "ctrl"]).to_numpy()
    )
    if unmatched.any():
        kc = nearest_known_cluster(
            out.RA.to_numpy()[unmatched],
            out.DEC.to_numpy()[unmatched],
            known_clusters,
            search_arcmin=cfg.cluster_search_arcmin,
        )
        if "known_cluster_sep_arcmin" not in out:
            out["known_cluster_sep_arcmin"] = np.nan
        out.loc[unmatched, "known_cluster_sep_arcmin"] = kc["known_cluster_sep_arcmin"].to_numpy()
        if "assoc_cluster" not in out:
            out["assoc_cluster"] = False
        out["assoc_cluster"] = (
            out["assoc_cluster"].where(out["assoc_cluster"].notna(), False).astype(bool)
        )
        out["known_cluster"] = out["assoc_cluster"] | (
            out["known_cluster_sep_arcmin"] <= cfg.cluster_exclude_arcmin
        )
    for col in _CARRY_COLUMNS:
        if col not in out:
            out[col] = neutral[col]
        else:
            out[col] = out[col].where(out[col].notna(), neutral[col])
    for col in (
        "flat_radio",
        "hiz_agn",
        "clean",
        "has_psz2",
        "assoc_cluster",
        "known_cluster",
        "in_dr6",
    ):
        out[col] = out[col].astype(bool)
    cols = ["sample", "kind", "meta_id", "RA", "DEC", "in_dr6", *_CARRY_COLUMNS]
    return out[cols].reset_index(drop=True)


# ---------------------------------------------------------------------------
# Cutouts
# ---------------------------------------------------------------------------
def cutout_path(cache_dir: Path | str, hips: str, ra: float, dec: float, cfg: YStackConfig) -> Path:
    """Cache path for one hips2fits cutout."""
    tag = hips.replace("/", "_")
    return Path(cache_dir) / "cutouts" / tag / f"{ra:.5f}_{dec:+.5f}_{cfg.fov_deg:g}_{cfg.npix}.npy"


def _fetch_one(
    cache_dir: Path | str, hips: str, ra: float, dec: float, cfg: YStackConfig, retries: int = 4
) -> bool:
    from astropy.io import fits

    path = cutout_path(cache_dir, hips, ra, dec, cfg)
    if path.is_file():
        return True
    path.parent.mkdir(parents=True, exist_ok=True)
    params = {
        "hips": hips,
        "width": cfg.npix,
        "height": cfg.npix,
        "fov": cfg.fov_deg,
        "projection": "TAN",
        "coordsys": "icrs",
        "ra": ra,
        "dec": dec,
        "format": "fits",
    }
    url = f"{HIPS2FITS_URL}?{urllib.parse.urlencode(params)}"
    for k in range(retries):
        try:
            with urllib.request.urlopen(url, timeout=120) as resp:
                payload = resp.read()
            with fits.open(io.BytesIO(payload)) as hdul:
                data = np.squeeze(hdul[0].data).astype("float32")
            np.save(path, data)
            return True
        except Exception:  # noqa: BLE001 — network/FITS errors all mean "retry"
            time.sleep(1.5 * (k + 1))
    return False


def cutout_jobs(samples: pd.DataFrame) -> list[tuple[str, float, float]]:
    """Unique ``(hips, ra, dec)`` jobs: HFI everywhere, DR6 only inside its footprint."""
    uniq = samples[["RA", "DEC"]].round(5).drop_duplicates()
    uniq_dr6 = samples.loc[samples.in_dr6, ["RA", "DEC"]].round(5).drop_duplicates()
    jobs = [(DR6_HIPS, float(r), float(d)) for r, d in uniq_dr6.itertuples(index=False)]
    for hips, _beam in HFI_CHANNELS.values():
        jobs += [(hips, float(r), float(d)) for r, d in uniq.itertuples(index=False)]
    return jobs


def fetch_cutouts(
    samples: pd.DataFrame,
    cache_dir: Path | str,
    config: YStackConfig | None = None,
    *,
    verbose: bool = True,
) -> dict[str, int]:
    """Download missing cutouts (threaded; cache is path existence). Returns counts."""
    cfg = config or YStackConfig()
    jobs = cutout_jobs(samples)
    todo = [j for j in jobs if not cutout_path(cache_dir, *j, cfg).is_file()]
    if verbose:
        print(f"{len(jobs)} cutouts requested, {len(todo)} to fetch, {cfg.workers} workers")
    t0 = time.time()
    fails = 0
    with ThreadPoolExecutor(max_workers=cfg.workers) as ex:
        futs = [ex.submit(_fetch_one, cache_dir, h, r, d, cfg) for h, r, d in todo]
        for i, f in enumerate(as_completed(futs), 1):
            if not f.result():
                fails += 1
            if verbose and i % 500 == 0:
                print(f"  {i}/{len(todo)}  fails={fails}  {time.time() - t0:.0f}s", flush=True)
    if verbose:
        print(f"done in {time.time() - t0:.0f}s, failures={fails}")
    return {"requested": len(jobs), "fetched": len(todo) - fails, "failed": fails}


# ---------------------------------------------------------------------------
# Aperture photometry
# ---------------------------------------------------------------------------
def _gaussian_smooth(img: np.ndarray, sigma_pix: float) -> np.ndarray:
    if sigma_pix <= 0:
        return img
    rad = int(math.ceil(4.0 * sigma_pix))
    x = np.arange(-rad, rad + 1)
    k = np.exp(-0.5 * (x / sigma_pix) ** 2)
    k /= k.sum()
    win = np.lib.stride_tricks.sliding_window_view
    padded = np.pad(img, rad, mode="edge")
    cols = win(padded, 2 * rad + 1, axis=1) @ k  # (H + 2r, W)
    return np.einsum("ijk,k->ij", win(cols, 2 * rad + 1, axis=0), k)  # (H, W)


def smooth_to_common_beam(
    img: np.ndarray, fwhm_native_arcmin: float, config: YStackConfig
) -> np.ndarray:
    """Smooth *img* from its native beam to ``common_fwhm_arcmin`` (NaN if >10 % blank)."""
    pix = config.fov_deg * 60.0 / config.npix
    extra = math.sqrt(max(config.common_fwhm_arcmin**2 - fwhm_native_arcmin**2, 0.0))
    fin = np.isfinite(img)
    if fin.mean() < 0.9:
        return np.full(img.shape, np.nan, dtype=float)
    filled = np.where(fin, img, np.nanmedian(img)).astype(float)
    return _gaussian_smooth(filled, extra / 2.3548 / pix)


def _radius_grid(config: YStackConfig) -> np.ndarray:
    n = config.npix
    pix = config.fov_deg * 60.0 / n
    yy, xx = np.mgrid[0:n, 0:n]
    return np.hypot(xx - (n - 1) / 2, yy - (n - 1) / 2) * pix


def aperture_values(
    smoothed: np.ndarray, config: YStackConfig, radii: tuple[float, ...] | None = None
) -> dict[float, float]:
    """Disc mean minus annulus mean for each radius (NaN if *smoothed* is blank)."""
    radii = radii or config.aperture_radii_arcmin
    if not np.isfinite(smoothed).any():
        return {r: float("nan") for r in radii}
    r = _radius_grid(config)
    ring = smoothed[(r > config.annulus_arcmin[0]) & (r < config.annulus_arcmin[1])].mean()
    return {rad: float(smoothed[r < rad].mean() - ring) for rad in radii}


def measure_apertures(
    samples: pd.DataFrame, cache_dir: Path | str, config: YStackConfig | None = None
) -> pd.DataFrame:
    """Aperture photometry per sample row.

    Columns ``y_dr6_r{R}`` (NaN outside the DR6 footprint / uncached) and
    ``T{ch}_r{R}`` (K_CMB, HFI channels), ``R`` in arcmin (:func:`rtag`).
    """
    cfg = config or YStackConfig()
    out = samples.reset_index(drop=True).copy()
    cols: dict[str, np.ndarray] = {}
    for rad in cfg.aperture_radii_arcmin:
        cols[f"y_dr6_r{rtag(rad)}"] = np.full(len(out), np.nan)
        for ch in HFI_CHANNELS:
            cols[f"T{ch}_r{rtag(rad)}"] = np.full(len(out), np.nan)
    maps = [("y_dr6", DR6_HIPS, DR6_BEAM_ARCMIN)] + [
        (f"T{ch}", hips, beam) for ch, (hips, beam) in HFI_CHANNELS.items()
    ]
    for i, (ra, dec) in enumerate(zip(out.RA.round(5), out.DEC.round(5), strict=True)):
        for prefix, hips, beam in maps:
            p = cutout_path(cache_dir, hips, float(ra), float(dec), cfg)
            if not p.is_file():
                continue
            vals = aperture_values(smooth_to_common_beam(np.load(p), beam, cfg), cfg)
            for rad, v in vals.items():
                cols[f"{prefix}_r{rtag(rad)}"][i] = v
    return pd.concat([out, pd.DataFrame(cols, index=out.index)], axis=1)


def stacked_radial_profile(
    samples: pd.DataFrame,
    hips: str,
    native_fwhm_arcmin: float,
    cache_dir: Path | str,
    config: YStackConfig | None = None,
    *,
    edges_arcmin: np.ndarray | None = None,
    subtract_ring: bool = True,
) -> pd.DataFrame:
    """Mean radial profile (``r_arcmin``, ``mean``, ``err``, ``n``) of smoothed cutouts.

    Each source is smoothed to the common beam, optionally minus its own
    annulus mean, binned in radius, then averaged over sources (error =
    standard error of the per-source bin means).
    """
    cfg = config or YStackConfig()
    edges = np.arange(0.0, 31.0, 3.0) if edges_arcmin is None else np.asarray(edges_arcmin, float)
    r = _radius_grid(cfg)
    idx = np.digitize(r, edges) - 1
    profiles = []
    for ra, dec in zip(samples.RA.round(5), samples.DEC.round(5), strict=True):
        p = cutout_path(cache_dir, hips, float(ra), float(dec), cfg)
        if not p.is_file():
            continue
        sm = smooth_to_common_beam(np.load(p), native_fwhm_arcmin, cfg)
        if not np.isfinite(sm).any():
            continue
        if subtract_ring:
            sm = sm - sm[(r > cfg.annulus_arcmin[0]) & (r < cfg.annulus_arcmin[1])].mean()
        profiles.append(
            [sm[idx == k].mean() if (idx == k).any() else np.nan for k in range(len(edges) - 1)]
        )
    arr = np.asarray(profiles, float).reshape(-1, len(edges) - 1)
    n = np.isfinite(arr).sum(axis=0)
    with np.errstate(invalid="ignore", divide="ignore"):
        err = (
            np.nanstd(arr, axis=0, ddof=1) / np.sqrt(n)
            if len(arr) > 1
            else np.full(n.shape, np.nan)
        )
    return pd.DataFrame(
        {
            "r_arcmin": 0.5 * (edges[:-1] + edges[1:]),
            "mean": np.nanmean(arr, axis=0) if len(arr) else np.full(n.shape, np.nan),
            "err": err,
            "n": n,
        }
    )


# ---------------------------------------------------------------------------
# Constrained ILC on HFI aperture photometry
# ---------------------------------------------------------------------------
def tsz_response(nu_ghz: float) -> float:
    """``dT_CMB / y`` in K at the band centre (non-relativistic; bandpass ignored)."""
    x = H_OVER_K_K_PER_GHZ * nu_ghz / T_CMB_K
    return T_CMB_K * (x / math.tanh(x / 2.0) - 4.0)


def dust_response(nu_ghz: float, beta: float = 1.6, t_dust_k: float = 19.6) -> float:
    """Relative modified-blackbody dust response in K_CMB (arbitrary normalisation)."""
    x = H_OVER_K_K_PER_GHZ * nu_ghz / T_CMB_K
    xd = H_OVER_K_K_PER_GHZ * nu_ghz / t_dust_k
    mbb = nu_ghz**beta / math.expm1(xd)
    dbdt = nu_ghz**4 * math.exp(x) / math.expm1(x) ** 2
    return mbb / dbdt


def cilc_weights(cov: np.ndarray, channels: tuple[int, ...], *, null_dust: bool) -> np.ndarray:
    """``C⁻¹A(AᵀC⁻¹A)⁻¹e``: unit tSZ response, CMB (and optionally dust) nulled."""
    resp_y = np.array([tsz_response(c) for c in channels])
    cols = [resp_y, np.ones(len(channels))]
    if null_dust:
        d = np.array([dust_response(c) for c in channels])
        cols.append(d / d.max())
    a = np.stack(cols, axis=1)
    e = np.zeros(a.shape[1])
    e[0] = 1.0
    ci = np.linalg.inv(cov)
    return ci @ a @ np.linalg.inv(a.T @ ci @ a) @ e


def fit_cilc(measurements: pd.DataFrame, config: YStackConfig | None = None) -> CilcModel:
    """cILC weights per aperture radius from the ``random_cov`` sample's covariance.

    The 4-channel version nulls CMB and dust; the 3-channel version (100/143/217)
    nulls CMB only (``y_hfi3``; dust-contaminated, less noisy).
    """
    cfg = config or YStackConfig()
    chans = tuple(HFI_CHANNELS)
    rnd = measurements[measurements["sample"] == "random_cov"]
    w4, w3, s4, s3 = {}, {}, {}, {}
    n_cov = 0
    for rad in cfg.aperture_radii_arcmin:
        tcols = [f"T{ch}_r{rtag(rad)}" for ch in chans]
        t = rnd[tcols].dropna()
        n_cov = len(t)
        if n_cov < 50:
            raise ValueError(f"need >=50 random_cov positions with HFI cutouts, got {n_cov}")
        cov = np.cov(t.to_numpy().T)
        w4[rad] = cilc_weights(cov, chans, null_dust=True)
        w3[rad] = cilc_weights(cov[:3, :3], chans[:3], null_dust=False)
        s4[rad] = float(np.sqrt(w4[rad] @ cov @ w4[rad]))
        s3[rad] = float(np.sqrt(w3[rad] @ cov[:3, :3] @ w3[rad]))
    return CilcModel(chans, w4, w3, s4, s3, n_cov)


def add_hfi_y(measurements: pd.DataFrame, model: CilcModel) -> pd.DataFrame:
    """Add ``y_hfi_r{R}`` (4-channel) and ``y_hfi3_r{R}`` (3-channel) columns."""
    out = measurements.copy()
    for rad, w4 in model.weights4.items():
        t = out[[f"T{ch}_r{rtag(rad)}" for ch in model.channels]].to_numpy(float)
        out[f"y_hfi_r{rtag(rad)}"] = t @ w4
        out[f"y_hfi3_r{rtag(rad)}"] = t[:, :3] @ model.weights3[rad]
    return out


# ---------------------------------------------------------------------------
# Statistics
# ---------------------------------------------------------------------------
def bootstrap_mean(
    values: np.ndarray, n_boot: int = 2000, seed: int = 3
) -> tuple[float, float, int]:
    """``(mean, bootstrap σ of the mean, N finite)``; NaN error when N < 3."""
    x = np.asarray(values, float)
    x = x[np.isfinite(x)]
    if len(x) < 3:
        return (float(x.mean()) if len(x) else float("nan")), float("nan"), len(x)
    rng = np.random.default_rng(seed)
    means = x[rng.integers(0, len(x), size=(n_boot, len(x)))].mean(axis=1)
    return float(x.mean()), float(means.std()), len(x)


MAPS = ("y_dr6", "y_hfi", "y_hfi3")


def stack_means(
    measurements: pd.DataFrame,
    config: YStackConfig | None = None,
    *,
    maps: tuple[str, ...] = MAPS,
    radii: tuple[float, ...] | None = None,
    subset: pd.Series | None = None,
) -> pd.DataFrame:
    """Per-sample, per-map, per-radius stacked mean y (units of 1e-6) ± bootstrap σ."""
    cfg = config or YStackConfig()
    radii = radii or cfg.aperture_radii_arcmin
    m = measurements if subset is None else measurements[subset]
    rows = []
    for name, g in m.groupby("sample", sort=False):
        for mp in maps:
            for rad in radii:
                col = f"{mp}_r{rtag(rad)}"
                if col not in g:
                    continue
                mean, err, n = bootstrap_mean(g[col].to_numpy())
                rows.append(
                    {
                        "sample": name,
                        "map": mp,
                        "radius_arcmin": rad,
                        "N": n,
                        "y_1e6": mean * 1e6,
                        "err_1e6": err * 1e6,
                        "snr": mean / err if err and np.isfinite(err) else np.nan,
                    }
                )
    return pd.DataFrame(rows)


def default_subsets(measurements: pd.DataFrame) -> dict[str, pd.Series]:
    """Named row masks used by :func:`compare_samples`."""
    m = measurements
    clean = m.clean.astype(bool)
    known = (
        m.known_cluster.astype(bool) if "known_cluster" in m else pd.Series(False, index=m.index)
    )
    in_dr6 = m.in_dr6.astype(bool)
    return {
        "all": pd.Series(True, index=m.index),
        "clean": clean,
        "clean, no PSZ2": clean & ~m.has_psz2.astype(bool),
        "clean, no known cluster": clean & ~known,
        "DR6 fp": in_dr6,
        "DR6 fp, clean": in_dr6 & clean,
        "DR6 fp, clean, no known cluster": in_dr6 & clean & ~known,
    }


def compare_samples(
    measurements: pd.DataFrame,
    sample_a: str,
    sample_b: str,
    config: YStackConfig | None = None,
    *,
    subsets: dict[str, pd.Series] | None = None,
    maps: tuple[str, ...] = MAPS,
    radii: tuple[float, ...] | None = None,
) -> pd.DataFrame:
    """Mean-y difference ``a − b`` (units of 1e-6) per subset / map / radius."""
    cfg = config or YStackConfig()
    radii = radii or (cfg.primary_radius_arcmin,)
    subsets = subsets or default_subsets(measurements)
    ga = measurements[measurements["sample"] == sample_a]
    gb = measurements[measurements["sample"] == sample_b]
    rows = []
    for sname, mask in subsets.items():
        sa = ga[mask.reindex(ga.index, fill_value=False)]
        sb = gb[mask.reindex(gb.index, fill_value=False)]
        for mp in maps:
            for rad in radii:
                col = f"{mp}_r{rtag(rad)}"
                if col not in measurements:
                    continue
                ma, ea, na = bootstrap_mean(sa[col].to_numpy())
                mb, eb, nb = bootstrap_mean(sb[col].to_numpy())
                err = float(np.hypot(ea, eb))
                diff = ma - mb
                rows.append(
                    {
                        "a": sample_a,
                        "b": sample_b,
                        "subset": sname,
                        "map": mp,
                        "radius_arcmin": rad,
                        "N_a": na,
                        "N_b": nb,
                        "y_a_1e6": ma * 1e6,
                        "y_b_1e6": mb * 1e6,
                        "diff_1e6": diff * 1e6,
                        "err_1e6": err * 1e6,
                        "snr": diff / err if err and np.isfinite(err) else np.nan,
                    }
                )
    return pd.DataFrame(rows)


def exclusion_sweep(
    measurements: pd.DataFrame,
    config: YStackConfig | None = None,
    *,
    sample_a: str = "L1",
    sample_b: str = "random",
    exclude_arcmin: tuple[float, ...] = (0.0, 5.0, 10.0, 15.0, 20.0, 30.0),
    maps: tuple[str, ...] = ("y_dr6", "y_hfi"),
    radius_arcmin: float | None = None,
) -> pd.DataFrame:
    """``a − b`` stacked y (1e-6) as known clusters are excluded out to a growing radius.

    Every row of ``exclude_arcmin`` applies ``clean`` and drops ``assoc_cluster``
    rows plus anything within that radius of a *known_clusters* position
    (``known_cluster_sep_arcmin``); ``0`` keeps the clean sample untouched. The same
    mask is applied to both samples.
    """
    cfg = config or YStackConfig()
    rad = cfg.primary_radius_arcmin if radius_arcmin is None else radius_arcmin
    m = measurements
    clean = m.clean.astype(bool)
    sep = m["known_cluster_sep_arcmin"].to_numpy(float)
    assoc = m["assoc_cluster"].astype(bool).to_numpy()
    rows = []
    for ex in exclude_arcmin:
        if ex <= 0:
            mask = clean
        else:
            near = np.isfinite(sep) & (sep <= ex)
            mask = clean & pd.Series(~(near | assoc), index=m.index)
        tab = compare_samples(
            m, sample_a, sample_b, cfg, subsets={"s": mask}, maps=maps, radii=(rad,)
        )
        tab.insert(0, "exclude_arcmin", ex)
        rows.append(tab.drop(columns=["subset"]))
    return pd.concat(rows, ignore_index=True)


def dose_response(
    measurements: pd.DataFrame,
    config: YStackConfig | None = None,
    *,
    sample: str = "L1",
    bins: tuple[float, ...] = (-9.0, -2.0, -1.6, -1.4, -1.2),
    maps: tuple[str, ...] = MAPS,
    subset: pd.Series | None = None,
) -> pd.DataFrame:
    """Stacked y (1e-6) in bins of in-band α within one USS sample."""
    cfg = config or YStackConfig()
    g = measurements[measurements["sample"] == sample]
    if subset is not None:
        g = g[subset.reindex(g.index, fill_value=False)]
    g = g.dropna(subset=["alpha_lwa"])
    cats = pd.cut(g.alpha_lwa, list(bins))
    rows = []
    for interval, gg in g.groupby(cats, observed=True):
        for mp in maps:
            col = f"{mp}_r{rtag(cfg.primary_radius_arcmin)}"
            mean, err, n = bootstrap_mean(gg[col].to_numpy())
            rows.append(
                {
                    "alpha_bin": str(interval),
                    "map": mp,
                    "N": n,
                    "y_1e6": mean * 1e6,
                    "err_1e6": err * 1e6,
                }
            )
    return pd.DataFrame(rows)


def psz2_calibration(
    measurements: pd.DataFrame, config: YStackConfig | None = None
) -> pd.DataFrame:
    """HFI estimators vs DR6 y at PSZ2 positives (through-origin slope, Pearson r)."""
    cfg = config or YStackConfig()
    ps = measurements[measurements["sample"] == "psz2"]
    rows = []
    for rad in cfg.aperture_radii_arcmin:
        x_col = f"y_dr6_r{rtag(rad)}"
        for mp in ("y_hfi", "y_hfi3"):
            y_col = f"{mp}_r{rtag(rad)}"
            g = ps.dropna(subset=[x_col, y_col])
            if len(g) < 10:
                continue
            x = g[x_col].to_numpy()
            y = g[y_col].to_numpy()
            rows.append(
                {
                    "map": mp,
                    "radius_arcmin": rad,
                    "N": len(g),
                    "slope": float(np.sum(x * y) / np.sum(x * x)),
                    "pearson_r": float(np.corrcoef(x, y)[0, 1]),
                    "mean_dr6_1e6": float(x.mean() * 1e6),
                    "mean_hfi_1e6": float(y.mean() * 1e6),
                }
            )
    return pd.DataFrame(rows)


def stack_ystack(measurements: pd.DataFrame, config: YStackConfig | None = None) -> YStackResult:
    """Fit the cILC, add HFI y and tabulate stacks, comparisons, dose response, calibration."""
    cfg = config or YStackConfig()
    warns: list[str] = []
    model = fit_cilc(measurements, cfg)
    meas = add_hfi_y(measurements, model)
    means = stack_means(meas, cfg)
    vs_ctrl = pd.concat(
        [
            compare_samples(meas, pool, f"ctrl_{pool}", cfg, radii=cfg.aperture_radii_arcmin)
            for pool in USS_POOLS
            if (meas["sample"] == pool).any() and (meas["sample"] == f"ctrl_{pool}").any()
        ],
        ignore_index=True,
    )
    vs_rand = pd.concat(
        [
            compare_samples(meas, pool, "random", cfg, radii=cfg.aperture_radii_arcmin)
            for pool in USS_POOLS
            if (meas["sample"] == pool).any()
        ],
        ignore_index=True,
    )
    dose = dose_response(meas, cfg)
    calib = psz2_calibration(meas, cfg)

    prim = rtag(cfg.primary_radius_arcmin)
    summary: dict[str, float | int | str] = {"primary_radius_arcmin": cfg.primary_radius_arcmin}
    for pool in USS_POOLS:
        for mp in ("y_dr6", "y_hfi"):
            row = means[
                (means["sample"] == pool)
                & (means["map"] == mp)
                & (means.radius_arcmin == cfg.primary_radius_arcmin)
            ]
            if len(row):
                summary[f"{pool}_{mp}_1e6"] = float(row.y_1e6.iloc[0])
                summary[f"{pool}_{mp}_err_1e6"] = float(row.err_1e6.iloc[0])
                summary[f"{pool}_{mp}_N"] = int(row.N.iloc[0])
    cal = calib[(calib["map"] == "y_hfi") & (calib.radius_arcmin == cfg.primary_radius_arcmin)]
    if len(cal):
        summary["psz2_hfi_slope"] = float(cal.slope.iloc[0])
        summary["psz2_hfi_pearson_r"] = float(cal.pearson_r.iloc[0])
    summary["cilc_sigma4_1e6"] = model.noise4[cfg.primary_radius_arcmin] * 1e6
    summary["n_cov"] = model.n_cov
    pz = meas[(meas["sample"] == "psz2")][f"y_dr6_r{prim}"]
    if pz.notna().sum() >= 10:
        mean, err, _ = bootstrap_mean(pz.to_numpy())
        if not err > 0 or mean / err < 5:
            warns.append("PSZ2 positive control is below 5σ in DR6; check cutouts.")
    ctrl = means[(means["sample"].str.startswith("ctrl_")) & (means["map"] == "y_dr6")]
    if len(ctrl) and (ctrl.snr < -2).any():
        warns.append(
            "A matched control stack is negative at >2σ in DR6 (radio-source bias?); "
            "prefer USS − random or the 'clean' subset."
        )
    return YStackResult(meas, model, means, vs_ctrl, vs_rand, dose, calib, summary, warns)


def summarize_ystack(result: YStackResult) -> str:
    """Short text summary of the primary-aperture stacks."""
    s = result.summary
    r = s.get("primary_radius_arcmin")
    lines = [f"y stack (primary aperture {r:g}', y x1e-6)"]
    for pool in USS_POOLS:
        for mp in ("y_dr6", "y_hfi"):
            if f"{pool}_{mp}_1e6" in s:
                lines.append(
                    f"  {pool:<4} {mp:<6} N={s[f'{pool}_{mp}_N']:>4}  "
                    f"{s[f'{pool}_{mp}_1e6']:+.3f} ± {s[f'{pool}_{mp}_err_1e6']:.3f}"
                )
    if "psz2_hfi_slope" in s:
        lines.append(
            f"  PSZ2 calibration y_hfi vs y_dr6: slope {s['psz2_hfi_slope']:.2f}, "
            f"r = {s['psz2_hfi_pearson_r']:.2f}"
        )
    lines.append(f"  cILC σ_y per aperture: {s['cilc_sigma4_1e6']:.2f}e-6 (n_cov={s['n_cov']})")
    lines += [f"  WARNING: {w}" for w in result.warnings]
    return "\n".join(lines)


def save_measurements(result: YStackResult, cache_dir: Path | str) -> Path:
    """Write ``ystack_measurements.parquet`` (+ cILC weights JSON) under *cache_dir*."""
    out = Path(cache_dir)
    out.mkdir(parents=True, exist_ok=True)
    path = out / "ystack_measurements.parquet"
    result.measurements.to_parquet(path, index=False)
    model = result.cilc
    (out / "ystack_cilc.json").write_text(
        json.dumps(
            {
                "channels": list(model.channels),
                "weights4": {f"{k:g}": v.tolist() for k, v in model.weights4.items()},
                "weights3": {f"{k:g}": v.tolist() for k, v in model.weights3.items()},
                "n_cov": model.n_cov,
            },
            indent=2,
        )
    )
    return path
