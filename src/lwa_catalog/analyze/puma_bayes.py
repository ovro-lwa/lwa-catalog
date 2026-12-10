"""Positional Budavári–Szalay Bayes ranking for radio survey attach (PUMA Approach B).

Scores ``associate_catalogs`` neighbors with the App-2 / Line+2017 positional
posterior P(H|D). Production attach stores the best-P survey row when
P >= :attr:`PumaBayesConfig.prob_thresh` (default 0.8) and always writes
``puma_p_{band}``.

No spectral ε/χ² gates and no JLBLine / STILTS CLI — pure NumPy/Astropy on
existing match geometry (``sep ≤ max(BMAJ_i, BMAJ_j)``).
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field

import numpy as np
import pandas as pd
from astropy import units as u
from astropy.coordinates import SkyCoord

__all__ = [
    "PumaBayesConfig",
    "PumaScoreResult",
    "accept_mask",
    "bayes_factor_positions",
    "footprint_overlap_sr",
    "iso_sigma_from_errors",
    "posterior",
    "prior_ph",
    "scaled_density",
    "score_neighbors",
    "sigma_1d_deg_from_bmaj",
    "summarize_puma_scores",
]


@dataclass(frozen=True)
class PumaBayesConfig:
    """Positional PUMA Bayes settings for survey attach ranking."""

    prob_thresh: float = 0.8
    f_beam: float = 0.03
    sigma_sys_arcsec: float = 8.0
    dec_lim: tuple[float, float] = (-30.0, 90.0)
    ra_lim: tuple[float, float] = (0.0, 360.0)

    def __post_init__(self) -> None:
        if not (0.0 < float(self.prob_thresh) <= 1.0):
            raise ValueError("prob_thresh must be in (0, 1]")
        if float(self.f_beam) < 0.0:
            raise ValueError("f_beam must be >= 0")
        if float(self.sigma_sys_arcsec) < 0.0:
            raise ValueError("sigma_sys_arcsec must be >= 0")
        if self.dec_lim[0] >= self.dec_lim[1]:
            raise ValueError("dec_lim must be (lo, hi) with lo < hi")
        if self.ra_lim[0] >= self.ra_lim[1]:
            raise ValueError("ra_lim must be (lo, hi) with lo < hi")


@dataclass
class PumaScoreResult:
    """Per-base best neighbor scores from :func:`score_neighbors`."""

    best_p: np.ndarray
    best_j: np.ndarray
    n_hits: np.ndarray
    best_sep_arcsec: np.ndarray
    prior_ph: float
    summary: dict[str, float | int | str] = field(default_factory=dict)
    warnings: list[str] = field(default_factory=list)


def sigma_1d_deg_from_bmaj(
    bmaj_deg: np.ndarray,
    *,
    f_beam: float = 0.03,
    sigma_sys_arcsec: float = 8.0,
) -> np.ndarray:
    """LWA 1σ proxy: ``hypot(f_beam · BMAJ, σ_sys)`` in degrees."""
    b_as = np.asarray(bmaj_deg, dtype=float) * 3600.0
    sig_as = np.hypot(float(f_beam) * b_as, float(sigma_sys_arcsec))
    return sig_as / 3600.0


def iso_sigma_from_errors(
    e_ra: np.ndarray,
    e_dec: np.ndarray,
    default_deg: float,
) -> np.ndarray:
    """Isotropic 1σ from ``E_RA``/``E_DEC`` (degrees): hypot/√2; else ``default_deg``."""
    er = np.asarray(e_ra, dtype=float)
    ed = np.asarray(e_dec, dtype=float)
    ok = np.isfinite(er) & np.isfinite(ed) & (er > 0) & (ed > 0)
    out = np.full(len(er), float(default_deg), dtype=float)
    out[ok] = np.hypot(er[ok], ed[ok]) / np.sqrt(2.0)
    return out


def bayes_factor_positions(
    ras: np.ndarray,
    decs: np.ndarray,
    sigs: np.ndarray,
) -> float:
    """Budavári & Szalay Bayes factor for *n* positions (BS2008 eq. 2 / PUMA)."""
    n = len(ras)
    if n < 2:
        return 1.0
    sig_rad = np.deg2rad(sigs) * np.sqrt(2.0)
    w = 1.0 / np.maximum(sig_rad**2, 1e-30)
    sc = SkyCoord(ra=ras * u.deg, dec=decs * u.deg)
    sum_w = float(np.sum(w))
    prod_w = float(np.prod(w))
    exp_arg = 0.0
    for i in range(n):
        for j in range(i + 1, n):
            psi = sc[i].separation(sc[j]).rad
            exp_arg += w[i] * w[j] * psi * psi
    exp_arg /= 2.0 * sum_w
    return float(2.0 ** (n - 1) * (prod_w / sum_w) * np.exp(-exp_arg))


def prior_ph(
    densities: Sequence[float],
    *,
    nu_star: float,
    omega_overlap_sr: float,
) -> float:
    """Hypothesis prior P(H) from scaled densities and overlap solid angle."""
    n = len(densities)
    prod = float(np.prod(densities))
    if prod <= 0.0 or omega_overlap_sr <= 0.0:
        return 1e-6
    ph = (nu_star / prod) * (omega_overlap_sr / (4.0 * np.pi)) ** (1 - n)
    return float(np.clip(ph, 1e-12, 1.0 - 1e-12))


def posterior(bayes: float, ph: float) -> float:
    """P(H|D) = [1 + (1-P(H))/(B P(H))]^{-1}."""
    denom = float(bayes) * float(ph)
    if denom <= 0.0 or not np.isfinite(denom):
        return 0.0
    return float(1.0 / (1.0 + (1.0 - ph) / denom))


def scaled_density(
    df: pd.DataFrame,
    ra_lim: tuple[float, float],
    dec_lim: tuple[float, float],
) -> float:
    """Sky density scaled to full-sphere equivalent (PUMA / App-2 convention)."""
    ra = df["RA"].to_numpy(float)
    dec = df["DEC"].to_numpy(float)
    m = (
        (ra >= ra_lim[0])
        & (ra <= ra_lim[1])
        & (dec >= dec_lim[0])
        & (dec <= dec_lim[1])
    )
    n = int(m.sum())
    ra1, ra2 = np.deg2rad(ra_lim)
    d1, d2 = np.deg2rad(dec_lim)
    omega = abs((ra2 - ra1) * (np.sin(d2) - np.sin(d1)))
    if omega <= 0.0:
        return 0.0
    return float(4.0 * np.pi * n / omega)


def footprint_overlap_sr(dec_lim: tuple[float, float]) -> float:
    """Overlap solid angle (sr) for full-RA × Dec strip."""
    d1, d2 = np.deg2rad(dec_lim)
    return float(2.0 * np.pi * abs(np.sin(d2) - np.sin(d1)))


def score_neighbors(
    base_ra: np.ndarray,
    base_dec: np.ndarray,
    base_sig_deg: np.ndarray,
    other_ra: np.ndarray,
    other_dec: np.ndarray,
    other_sig_deg: np.ndarray,
    hits: Mapping[int, Sequence[int]],
    *,
    nu_base: float,
    nu_other: float,
    omega_overlap_sr: float,
    config: PumaBayesConfig | None = None,
) -> PumaScoreResult:
    """Score each base row's hit list; keep best P(H|D) neighbor index.

    Parameters
    ----------
    hits
        Mapping ``base_i → [other_j, ...]`` as returned by
        :func:`~lwa_catalog.create.merge.associate_catalogs`.
    """
    cfg = config or PumaBayesConfig()
    bra = np.asarray(base_ra, dtype=float)
    bdec = np.asarray(base_dec, dtype=float)
    bsig = np.asarray(base_sig_deg, dtype=float)
    ora = np.asarray(other_ra, dtype=float)
    odec = np.asarray(other_dec, dtype=float)
    osig = np.asarray(other_sig_deg, dtype=float)
    n = len(bra)
    if not (len(bdec) == n == len(bsig)):
        raise ValueError("base_ra/dec/sig lengths must match")
    if not (len(ora) == len(odec) == len(osig)):
        raise ValueError("other_ra/dec/sig lengths must match")

    ph = prior_ph([nu_base, nu_other], nu_star=nu_base, omega_overlap_sr=omega_overlap_sr)
    best_p = np.full(n, np.nan, dtype=float)
    n_hits = np.zeros(n, dtype=int)
    best_sep = np.full(n, np.nan, dtype=float)
    best_j = np.full(n, -1, dtype=int)

    bsc = SkyCoord(ra=bra * u.deg, dec=bdec * u.deg)
    osc = SkyCoord(ra=ora * u.deg, dec=odec * u.deg)

    for i, js in hits.items():
        ii = int(i)
        if ii < 0 or ii >= n:
            continue
        js_list = list(js)
        n_hits[ii] = len(js_list)
        if not js_list:
            continue
        p_best = -1.0
        sep_best = np.nan
        j_best = -1
        for j in js_list:
            jj = int(j)
            B = bayes_factor_positions(
                np.array([bra[ii], ora[jj]]),
                np.array([bdec[ii], odec[jj]]),
                np.array([bsig[ii], osig[jj]]),
            )
            p = posterior(B, ph)
            sep = float(bsc[ii].separation(osc[jj]).arcsec)
            if p > p_best:
                p_best = p
                sep_best = sep
                j_best = jj
        best_p[ii] = p_best if j_best >= 0 else np.nan
        best_sep[ii] = sep_best
        best_j[ii] = j_best

    # Bases never present in hits stay NaN / 0 / -1
    result = PumaScoreResult(
        best_p=best_p,
        best_j=best_j,
        n_hits=n_hits,
        best_sep_arcsec=best_sep,
        prior_ph=ph,
    )
    result.summary = summarize_puma_scores(result, thresh=cfg.prob_thresh)
    return result


def accept_mask(
    best_p: np.ndarray,
    n_hits: np.ndarray,
    *,
    thresh: float = 0.8,
) -> np.ndarray:
    """Boolean accept: has hits and ``best_p >= thresh`` (finite)."""
    p = np.asarray(best_p, dtype=float)
    nh = np.asarray(n_hits, dtype=int)
    has = nh > 0
    if thresh <= 0:
        return has
    return has & np.isfinite(p) & (p >= float(thresh))


def summarize_puma_scores(
    scores: PumaScoreResult,
    *,
    thresh: float = 0.8,
) -> dict[str, float | int | str]:
    """Compact accept / hit summary for :class:`PumaScoreResult`."""
    p = scores.best_p
    n_hits = scores.n_hits
    has = n_hits > 0
    accept = accept_mask(p, n_hits, thresh=thresh)
    return {
        "n_base": int(len(p)),
        "n_with_hit": int(has.sum()),
        "n_accept": int(accept.sum()),
        "frac_hit": float(has.mean()) if len(p) else float("nan"),
        "frac_accept_of_base": float(accept.mean()) if len(p) else float("nan"),
        "frac_accept_of_hits": (
            float(accept.sum() / has.sum()) if has.any() else float("nan")
        ),
        "med_p_among_hits": float(np.median(p[has])) if has.any() else float("nan"),
        "prior_ph": float(scores.prior_ph),
        "prob_thresh": float(thresh),
    }
