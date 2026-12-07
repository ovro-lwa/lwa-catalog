"""Broadband radio spectral indices and minimum-energy (equipartition) fields.

Pure helpers for ``notebooks/tevcat_analysis.ipynb`` (part 2). Report-only:
nothing here reads or writes catalog products.

Conventions: ``S ∝ ν^α`` (``α`` negative for synchrotron). Fluxes are Jy,
frequencies MHz unless a name says ``_hz``, everything physical is cgs.

**Minimum-energy field.** For power-law electrons ``N(γ) = C γ^{-p}`` with
``p = 1 - 2α`` radiating isotropically in a tangled field, the synchrotron
emissivity (Rybicki & Lightman 1979, eq. 6.36, pitch-angle averaged) is

``J_ν = √3 q³ C B / (m c² (p+1)) · Γ(p/4+19/12) Γ(p/4-1/12) · ⟨sin^{(p+1)/2}θ⟩
(2π m c ν / 3 q B)^α``.

Fixing the observed radio band ``[ν1, ν2]`` (classic Pacholczyk
10 MHz–10 GHz), electron energies follow ``γ_i = (ν_i / ν_c1)^{1/2}`` with
``ν_c1 = 3 q B / 4π m c``, which makes ``U_e ∝ B^{-3/2}`` exactly for fixed
``L_ν``. Minimising ``(1+k) U_e + B²/8π`` gives ``B_eq = (6π (1+k) U_e B^{3/2})^{2/7}``.
``k`` is the proton-to-electron energy ratio and ``φ`` the filling factor
(``B_eq ∝ φ^{-2/7}``). The result is a *minimum-energy* estimate, accurate to
the usual factor ~2 only for resolved, optically thin sources.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from typing import TYPE_CHECKING

import numpy as np
import pandas as pd

if TYPE_CHECKING:
    # ``cluster_spectral`` pulls ``viz`` (and so ``analyze``) at import time; keep
    # it type-only to avoid a circular import.
    from lwa_catalog.analyze.cluster_spectral import FluxCubeContext

# --- cgs constants ------------------------------------------------------------
Q_ESU = 4.803204712570263e-10
M_E_G = 9.1093837015e-28
C_CM_S = 2.99792458e10
KPC_CM = 3.0856775814913673e21
MPC_CM = 3.0856775814913673e24
ARCMIN_RAD = math.pi / (180.0 * 60.0)

# Classic Pacholczyk radio band for the minimum-energy integral.
BEQ_NU_MIN_HZ = 1e7
BEQ_NU_MAX_HZ = 1e10
_B_REF_GAUSS = 1e-6


# --- spectral index -----------------------------------------------------------


def fit_powerlaw_cube(
    flux: np.ndarray,
    sigma_ln: np.ndarray,
    state: np.ndarray,
    *,
    context: FluxCubeContext,
    band_mask: np.ndarray,
    nu_ref_mhz: float,
    min_points: int = 2,
    min_freq_ratio: float = 1.5,
) -> pd.DataFrame:
    """Weighted log-log power-law fit over the **unconfused** bands in *band_mask*.

    *band_mask* is a boolean vector over ``context.all_bands`` (e.g. LWA only,
    or surveys above 800 MHz). Returns a frame with ``alpha``, ``alpha_err``,
    ``ln_s_ref`` (natural log of the model flux in Jy at *nu_ref_mhz*), ``n``
    (unconfused points in the mask), ``chi2_red`` (NaN for 2 points). Rows with
    fewer than *min_points* or a frequency lever arm below *min_freq_ratio* are
    NaN.
    """
    from lwa_catalog.analyze.cluster_spectral import UNCONFUSED

    mask = np.asarray(band_mask, dtype=bool)
    n_rows = flux.shape[0]
    out = {k: np.full(n_rows, np.nan) for k in ("alpha", "alpha_err", "ln_s_ref", "chi2_red")}
    n_used = np.zeros(n_rows, dtype=int)
    nu = np.asarray(context.nu_mhz, dtype=float)
    x_all = np.log(nu / float(nu_ref_mhz))
    for i in range(n_rows):
        use = mask & (state[i] == UNCONFUSED)
        n_used[i] = int(use.sum())
        if n_used[i] < int(min_points) or n_used[i] < 2:
            continue
        if float(nu[use].max() / nu[use].min()) < float(min_freq_ratio):
            continue
        x = x_all[use]
        y = np.log(flux[i, use])
        w = 1.0 / sigma_ln[i, use] ** 2
        design = np.column_stack([np.ones_like(x), x])
        cov = np.linalg.inv(design.T @ (design * w[:, None]))
        beta = cov @ (design.T @ (w * y))
        dof = x.size - 2
        out["alpha"][i] = beta[1]
        out["alpha_err"][i] = math.sqrt(cov[1, 1])
        out["ln_s_ref"][i] = beta[0]
        if dof > 0:
            out["chi2_red"][i] = float(np.sum(w * (y - design @ beta) ** 2) / dof)
    frame = pd.DataFrame(out)
    frame["n"] = n_used
    return frame


ALPHA_CLASS_ORDER: tuple[str, ...] = ("inverted", "flat", "intermediate", "steep")


def classify_alpha(
    alpha: np.ndarray | pd.Series,
    *,
    flat_min: float = -0.3,
    flat_max: float = -0.1,
    steep_max: float = -0.5,
) -> pd.Series:
    """Label indices ``inverted`` (> flat_max), ``flat`` ([flat_min, flat_max]),
    ``intermediate`` (steep_max … flat_min) and ``steep`` (< steep_max); NaN → ``""``.
    """
    a = np.asarray(alpha, dtype=float)
    lab = np.full(a.shape, "", dtype=object)
    ok = np.isfinite(a)
    lab[ok & (a > flat_max)] = "inverted"
    lab[ok & (a <= flat_max) & (a >= flat_min)] = "flat"
    lab[ok & (a < flat_min) & (a >= steep_max)] = "intermediate"
    lab[ok & (a < steep_max)] = "steep"
    return pd.Series(lab, index=getattr(alpha, "index", None))


def spectral_break(
    alpha_low: np.ndarray,
    ln_s_low: np.ndarray,
    alpha_hf: np.ndarray,
    ln_s_hf: np.ndarray,
    *,
    nu_ref_mhz: float,
    min_delta_alpha: float = 0.3,
    nu_range_mhz: tuple[float, float] = (80.0, 1000.0),
) -> pd.DataFrame:
    """Shape and break frequency from a low-frequency and a high-frequency power law.

    Both fits must share *nu_ref_mhz*. ``delta_alpha = α_HF − α_low``;
    ``|delta_alpha| < min_delta_alpha`` is a single ``power law``. Otherwise the
    shape is ``steepening`` (α_HF < α_low), ``flattening`` (α_HF > α_low) or
    ``peaked`` (α_low > 0 and α_HF < 0, a turnover). ``nu_break_mhz`` is where the
    two power laws cross (``NaN`` when parallel); ``break_in_range`` says whether
    it lies inside *nu_range_mhz* (between the LWA and the survey points, i.e.
    actually bracketed by data).
    """
    al = np.asarray(alpha_low, dtype=float)
    ah = np.asarray(alpha_hf, dtype=float)
    delta = ah - al
    with np.errstate(invalid="ignore", divide="ignore"):
        ln_ratio = (np.asarray(ln_s_hf, float) - np.asarray(ln_s_low, float)) / (al - ah)
        nu_b = float(nu_ref_mhz) * np.exp(ln_ratio)
    nu_b = np.where(np.isfinite(delta) & (np.abs(delta) > 1e-9), nu_b, np.nan)
    shape = np.full(al.shape, "", dtype=object)
    both = np.isfinite(delta)
    shape[both] = "power law"
    shape[both & (delta <= -min_delta_alpha)] = "steepening"
    shape[both & (delta >= min_delta_alpha)] = "flattening"
    shape[both & (al > 0.0) & (ah < 0.0) & (delta <= -min_delta_alpha)] = "peaked"
    lo, hi = nu_range_mhz
    in_range = np.isfinite(nu_b) & (nu_b >= lo) & (nu_b <= hi) & (shape != "power law")
    return pd.DataFrame(
        {
            "delta_alpha": delta,
            "spectral_shape": shape,
            "nu_break_mhz": nu_b,
            "break_in_range": in_range,
        }
    )


# --- geometry -----------------------------------------------------------------


def angular_diameter_distance_mpc(z: np.ndarray) -> np.ndarray:
    """Flat ΛCDM (H0 = 70, Ωm = 0.3) angular-diameter distance in Mpc."""
    from astropy.cosmology import FlatLambdaCDM

    cosmo = FlatLambdaCDM(H0=70.0, Om0=0.3)
    z = np.asarray(z, dtype=float)
    out = np.full(z.shape, np.nan)
    ok = np.isfinite(z) & (z > 0.0)
    if ok.any():
        out[ok] = cosmo.angular_diameter_distance(z[ok]).value
    return out


def source_distances(
    distance_kpc: np.ndarray,
    redshift: np.ndarray,
    *,
    default_kpc: float | None = None,
) -> pd.DataFrame:
    """Angular-diameter and luminosity distances in cm.

    A finite ``distance_kpc`` (Galactic; ``z`` = 0, ``D_A = D_L``) wins, else a
    redshift (flat ΛCDM), else *default_kpc* (``None`` leaves NaN).
    ``distance_origin`` is ``"kpc"``, ``"z"``, ``"default"`` or ``""``.
    """
    d_kpc = np.asarray(distance_kpc, dtype=float)
    z_in = np.asarray(redshift, dtype=float)
    n = d_kpc.shape[0]
    d_a = np.full(n, np.nan)
    d_l = np.full(n, np.nan)
    z = np.zeros(n)
    origin = np.full(n, "", dtype=object)
    has_z = np.isfinite(z_in) & (z_in > 0.0)
    if has_z.any():
        da_mpc = angular_diameter_distance_mpc(np.where(has_z, z_in, np.nan))
        d_a[has_z] = da_mpc[has_z] * MPC_CM
        d_l[has_z] = d_a[has_z] * (1.0 + z_in[has_z]) ** 2
        z[has_z] = z_in[has_z]
        origin[has_z] = "z"
    has_d = np.isfinite(d_kpc) & (d_kpc > 0.0)
    d_a[has_d] = d_kpc[has_d] * KPC_CM
    d_l[has_d] = d_a[has_d]
    z[has_d] = 0.0
    origin[has_d] = "kpc"
    if default_kpc is not None:
        miss = ~(has_z | has_d)
        d_a[miss] = default_kpc * KPC_CM
        d_l[miss] = d_a[miss]
        origin[miss] = "default"
    return pd.DataFrame({"d_a_cm": d_a, "d_l_cm": d_l, "z_used": z, "distance_origin": origin})


def source_sizes_deg(
    maj: np.ndarray,
    min_: np.ndarray,
    dc_maj: np.ndarray,
    dc_min: np.ndarray,
    *,
    tev_size_deg: np.ndarray | None = None,
    tev_size_is_radius: bool = True,
    priority: Sequence[str] = ("lwa", "tevcat", "limit"),
) -> pd.DataFrame:
    """Geometric-mean angular diameter of each source and how it was obtained.

    Sources, tried in *priority* order:

    - ``"lwa"``: both deconvolved axes ``DC_Maj``/``DC_Min`` positive — a
      measured size (``size_kind="resolved"``).
    - ``"tevcat"``: the TeVCat extent as a proxy for the radio nebula (radius →
      diameter when *tev_size_is_radius*); ``size_kind="tevcat"``.
    - ``"limit"``: the fitted image-plane FWHM (``Maj``, ``Min``; deconvolved
      axis substituted where resolved) is an **upper limit** on the size
      (``size_kind="limit"``), making ``B_eq`` a lower limit.

    Returns ``theta_deg`` (``sqrt(major × minor)``) and ``size_kind``.
    """
    maj = np.asarray(maj, dtype=float)
    min_ = np.asarray(min_, dtype=float)
    dmaj = np.nan_to_num(np.asarray(dc_maj, dtype=float), nan=0.0)
    dmin = np.nan_to_num(np.asarray(dc_min, dtype=float), nan=0.0)
    n = maj.shape[0]
    tev = np.full(n, np.nan) if tev_size_deg is None else np.asarray(tev_size_deg, dtype=float)
    tev_diam = tev * (2.0 if tev_size_is_radius else 1.0)
    theta = np.full(n, np.nan)
    kind = np.full(n, "", dtype=object)
    for src in priority:
        free = ~np.isfinite(theta)
        if src == "lwa":
            m = free & (dmaj > 0.0) & (dmin > 0.0)
            theta[m] = np.sqrt(dmaj[m] * dmin[m])
            kind[m] = "resolved"
        elif src == "tevcat":
            m = free & np.isfinite(tev_diam) & (tev_diam > 0.0)
            theta[m] = tev_diam[m]
            kind[m] = "tevcat"
        elif src == "limit":
            major = np.where(dmaj > 0.0, dmaj, maj)
            minor = np.where(dmin > 0.0, dmin, min_)
            m = free & np.isfinite(major) & np.isfinite(minor) & (major > 0.0) & (minor > 0.0)
            theta[m] = np.sqrt(major[m] * minor[m])
            kind[m] = "limit"
        else:
            msg = f"unknown size source {src!r} (use 'lwa', 'tevcat', 'limit')"
            raise ValueError(msg)
    return pd.DataFrame({"theta_deg": theta, "size_kind": kind})


# --- equipartition ------------------------------------------------------------


def _isotropic_pitch_factor(p: float) -> float:
    """``⟨sin^{(p+1)/2}θ⟩`` over an isotropic pitch-angle distribution."""
    return 0.5 * math.sqrt(math.pi) * math.gamma((p + 5.0) / 4.0) / math.gamma((p + 7.0) / 4.0)


def synchrotron_emissivity_per_c(
    alpha: float, nu_hz: float, b_gauss: float, *, isotropic: bool = True
) -> float:
    """``J_ν / C`` [erg s⁻¹ cm⁻³ Hz⁻¹ per unit ``C``] for ``N(γ) = C γ^{-p}``.

    RL79 eq. 6.36 at ``sin θ = 1`` (``isotropic=False``) or pitch-angle averaged.
    Needs ``p = 1 - 2α > 1/3``.
    """
    p = 1.0 - 2.0 * alpha
    if p <= 1.0 / 3.0:
        msg = f"p = {p:g} too small for the power-law emissivity (need alpha < 1/3)"
        raise ValueError(msg)
    mc2 = M_E_G * C_CM_S**2
    pitch = _isotropic_pitch_factor(p) if isotropic else 1.0
    gam = math.gamma(p / 4.0 + 19.0 / 12.0) * math.gamma(p / 4.0 - 1.0 / 12.0)
    arg = 2.0 * math.pi * M_E_G * C_CM_S * nu_hz / (3.0 * Q_ESU * b_gauss)
    return math.sqrt(3.0) * Q_ESU**3 * b_gauss / (mc2 * (p + 1.0)) * gam * pitch * arg**alpha


def equipartition_field_gauss(
    l_nu_erg_s_hz: float,
    alpha: float,
    volume_cm3: float,
    *,
    nu_hz: float,
    nu_min_hz: float = BEQ_NU_MIN_HZ,
    nu_max_hz: float = BEQ_NU_MAX_HZ,
    k: float = 1.0,
    filling: float = 1.0,
) -> float:
    """Minimum-energy field [G] for a source of spectral luminosity *l_nu*.

    *l_nu* is the rest-frame ``L_ν`` at *nu_hz*; *alpha* (``S ∝ ν^α``) sets
    the electron slope ``p = 1 − 2α`` and extrapolates the band ``[nu_min_hz,
    nu_max_hz]`` that bounds the electron energies. Returns NaN for a
    non-finite / non-positive input or ``α ≥ 1/3`` (``p ≤ 1/3``).
    """
    vals = (l_nu_erg_s_hz, alpha, volume_cm3, nu_hz)
    if not all(np.isfinite(v) for v in vals):
        return float("nan")
    if l_nu_erg_s_hz <= 0.0 or volume_cm3 <= 0.0 or nu_hz <= 0.0 or filling <= 0.0:
        return float("nan")
    p = 1.0 - 2.0 * alpha
    if p <= 1.0 / 3.0:
        return float("nan")
    b0 = _B_REF_GAUSS
    j = l_nu_erg_s_hz / (filling * volume_cm3)
    c_norm = j / synchrotron_emissivity_per_c(alpha, nu_hz, b0)
    nu_c1 = 3.0 * Q_ESU * b0 / (4.0 * math.pi * M_E_G * C_CM_S)
    g1 = math.sqrt(nu_min_hz / nu_c1)
    g2 = math.sqrt(nu_max_hz / nu_c1)
    expo = 2.0 - p
    integral = math.log(g2 / g1) if abs(expo) < 1e-9 else (g2**expo - g1**expo) / expo
    u_e = M_E_G * C_CM_S**2 * c_norm * integral
    return (6.0 * math.pi * (1.0 + k) * u_e * b0**1.5) ** (2.0 / 7.0)


def sphere_volume_cm3(theta_deg: np.ndarray, d_a_cm: np.ndarray) -> np.ndarray:
    """Volume of a sphere whose diameter subtends *theta_deg* at *d_a_cm*."""
    diam = np.deg2rad(np.asarray(theta_deg, dtype=float)) * np.asarray(d_a_cm, dtype=float)
    return np.pi / 6.0 * diam**3


def equipartition_table(
    table: pd.DataFrame,
    *,
    flux_jy_col: str,
    nu_mhz: float,
    alpha_col: str,
    theta_col: str = "theta_deg",
    d_a_col: str = "d_a_cm",
    d_l_col: str = "d_l_cm",
    z_col: str = "z_used",
    k: float = 1.0,
    filling: float = 1.0,
    nu_min_hz: float = BEQ_NU_MIN_HZ,
    nu_max_hz: float = BEQ_NU_MAX_HZ,
    alpha_range: tuple[float, float] = (-3.0, 0.0),
) -> pd.DataFrame:
    """Row-by-row ``B_eq`` for a table (returns new columns, same index).

    Columns: ``l_nu`` (rest-frame ``L_ν`` at *nu_mhz*, with the ``(1+z)^{-(1+α)}``
    K-correction), ``volume_cm3``, ``size_pc`` (sphere diameter), ``beq_ug`` (μG)
    and ``u_b_erg_cm3`` (``B²/8π`` at ``B_eq``). An ``alpha`` outside
    *alpha_range* (inverted spectra are self-absorbed, not optically thin power
    laws) or a missing distance / size gives NaN.
    """
    n = len(table)
    s = pd.to_numeric(table[flux_jy_col], errors="coerce").to_numpy(dtype=float)
    a = pd.to_numeric(table[alpha_col], errors="coerce").to_numpy(dtype=float)
    z = pd.to_numeric(table[z_col], errors="coerce").to_numpy(dtype=float)
    d_l = pd.to_numeric(table[d_l_col], errors="coerce").to_numpy(dtype=float)
    d_a = pd.to_numeric(table[d_a_col], errors="coerce").to_numpy(dtype=float)
    theta = pd.to_numeric(table[theta_col], errors="coerce").to_numpy(dtype=float)
    with np.errstate(invalid="ignore", divide="ignore"):
        l_nu = 4.0 * np.pi * d_l**2 * s * 1e-23 * (1.0 + z) ** (-(1.0 + a))
        vol = sphere_volume_cm3(theta, d_a)
        size_pc = np.deg2rad(theta) * d_a / (KPC_CM / 1e3)
    beq = np.full(n, np.nan)
    nu_hz = float(nu_mhz) * 1e6
    lo, hi = alpha_range
    for i in range(n):
        if not (lo <= a[i] <= hi):
            continue
        beq[i] = equipartition_field_gauss(
            l_nu[i],
            a[i],
            vol[i],
            nu_hz=nu_hz,
            nu_min_hz=nu_min_hz,
            nu_max_hz=nu_max_hz,
            k=k,
            filling=filling,
        )
    return pd.DataFrame(
        {
            "l_nu": l_nu,
            "volume_cm3": vol,
            "size_pc": size_pc,
            "beq_ug": beq * 1e6,
            "u_b_erg_cm3": beq**2 / (8.0 * np.pi),
        },
        index=table.index,
    )
