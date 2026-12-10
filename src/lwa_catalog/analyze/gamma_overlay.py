"""Radio map with smoothed gamma-ray contours for one cross-matched source.

Report-only helpers for ``notebooks/tevcat_analysis.ipynb`` (part 3). The radio
image is a TAN stamp reprojected from an imaging ``healpix_{band}_nside*.fits``
coadd (:func:`~lwa_catalog.analyze.healpix_cutout.healpix_cutout`, apparent
Jy/beam). The gamma-ray image is a ``hips2fits`` cutout of a CDS Fermi-LAT HiPS
survey, Gaussian-smoothed and contoured at multiples of a robust background
scatter. Nothing is written except an optional on-disk cutout cache.

The gamma-ray contours are drawn on the radio axes through the gamma-ray WCS
(``ax.get_transform``), so the two images need not share a pixel grid.
"""

from __future__ import annotations

import io
import time
import urllib.parse
import urllib.request
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
from astropy.io import fits
from astropy.wcs import WCS

__all__ = [
    "GAMMA_HIPS_FERMI_3_300GEV",
    "GammaCutout",
    "GammaOverlayConfig",
    "build_gamma_cutout",
    "fetch_gamma_cutout",
    "gamma_contour_levels",
    "gamma_overlay_summary",
    "plot_gamma_panel",
    "plot_radio_gamma_overlay",
    "smooth_image",
]

HIPS2FITS_URL = "https://alasky.cds.unistra.fr/hips-image-services/hips2fits"
GAMMA_HIPS_FERMI_3_300GEV = "CDS/P/Fermi/5"
_FWHM_TO_SIGMA = 1.0 / (2.0 * np.sqrt(2.0 * np.log(2.0)))


@dataclass(frozen=True)
class GammaOverlayConfig:
    """Cutout, smoothing and contouring choices for the gamma-ray overlay.

    ``smooth_fwhm_deg`` is the Gaussian FWHM applied to the gamma-ray image
    (it is added in quadrature to whatever resolution the survey already has).
    Contours sit at ``median + k × sigma`` for each ``k`` in ``levels_sigma``,
    where ``sigma`` is a robust (MAD) scatter of the smoothed cutout.
    """

    hips: str = GAMMA_HIPS_FERMI_3_300GEV
    fov_deg: float = 4.0
    npix: int = 400
    smooth_fwhm_deg: float = 0.25
    levels_sigma: tuple[float, ...] = (3.0, 5.0, 7.0, 9.0)
    timeout_s: float = 120.0
    retries: int = 4

    def __post_init__(self) -> None:
        if not (np.isfinite(self.fov_deg) and self.fov_deg > 0):
            msg = "fov_deg must be positive and finite"
            raise ValueError(msg)
        if self.npix < 16:
            msg = "npix must be at least 16"
            raise ValueError(msg)
        if self.smooth_fwhm_deg < 0:
            msg = "smooth_fwhm_deg must be >= 0"
            raise ValueError(msg)
        if not self.levels_sigma or any(k <= 0 for k in self.levels_sigma):
            msg = "levels_sigma must be non-empty and positive"
            raise ValueError(msg)

    @property
    def pixscale_deg(self) -> float:
        return float(self.fov_deg) / float(self.npix)


@dataclass(frozen=True)
class GammaCutout:
    """Gamma-ray cutout: raw and smoothed images, WCS and contour levels."""

    raw: np.ndarray
    smoothed: np.ndarray
    wcs: WCS
    levels: np.ndarray
    background: float
    sigma: float
    peak: float
    peak_ra_deg: float
    peak_dec_deg: float
    hips: str
    smooth_fwhm_deg: float
    warnings: tuple[str, ...] = ()
    # Presentation (defaults describe the Fermi HiPS σ-levels used by part 3).
    legend_label: str = "γ-ray"
    level_labels: tuple[str, ...] = ()  # empty: label levels as ``kσ`` from sigma/background
    unit_label: str = "survey units"

    @property
    def peak_snr(self) -> float:
        """Peak of the smoothed image in units of the robust scatter."""
        return (self.peak - self.background) / self.sigma if self.sigma > 0 else float("nan")


def _cache_file(
    cache_dir: Path | str, hips: str, ra: float, dec: float, cfg: GammaOverlayConfig
) -> Path:
    tag = hips.replace("/", "_")
    name = f"{ra:.5f}_{dec:+.5f}_{cfg.fov_deg:g}_{cfg.npix}.fits"
    return Path(cache_dir) / "gamma_cutouts" / tag / name


def fetch_gamma_cutout(
    ra_deg: float,
    dec_deg: float,
    config: GammaOverlayConfig | None = None,
    *,
    cache_dir: Path | str | None = None,
) -> tuple[np.ndarray, fits.Header]:
    """``hips2fits`` TAN cutout of ``config.hips`` centred on the position.

    With *cache_dir* the FITS payload is cached by path (existence, not content).
    Raises ``RuntimeError`` after ``config.retries`` failed requests.
    """
    cfg = config or GammaOverlayConfig()
    path = None if cache_dir is None else _cache_file(cache_dir, cfg.hips, ra_deg, dec_deg, cfg)
    if path is not None and path.is_file():
        with fits.open(path) as hdul:
            return np.squeeze(hdul[0].data).astype("float64"), hdul[0].header.copy()
    params = {
        "hips": cfg.hips,
        "width": cfg.npix,
        "height": cfg.npix,
        "fov": cfg.fov_deg,
        "projection": "TAN",
        "coordsys": "icrs",
        "ra": float(ra_deg),
        "dec": float(dec_deg),
        "format": "fits",
    }
    url = f"{HIPS2FITS_URL}?{urllib.parse.urlencode(params)}"
    last: Exception | None = None
    for k in range(int(cfg.retries)):
        try:
            with urllib.request.urlopen(url, timeout=cfg.timeout_s) as resp:
                payload = resp.read()
            with fits.open(io.BytesIO(payload)) as hdul:
                data = np.squeeze(hdul[0].data).astype("float64")
                header = hdul[0].header.copy()
            if path is not None:
                path.parent.mkdir(parents=True, exist_ok=True)
                fits.PrimaryHDU(data=data.astype("float32"), header=header).writeto(
                    path, overwrite=True
                )
            return data, header
        except Exception as exc:  # noqa: BLE001 — network/FITS errors all mean "retry"
            last = exc
            time.sleep(1.5 * (k + 1))
    msg = f"hips2fits failed for {cfg.hips} at ({ra_deg:.4f}, {dec_deg:+.4f}): {last}"
    raise RuntimeError(msg)


def smooth_image(image: np.ndarray, fwhm_deg: float, pixscale_deg: float) -> np.ndarray:
    """Gaussian smoothing with NaN-aware normalisation (NaN stays NaN).

    ``fwhm_deg == 0`` returns a copy. Edges are renormalised by the kernel mass
    that lies on valid pixels, so no dark rim is introduced.
    """
    img = np.asarray(image, dtype=float)
    if fwhm_deg <= 0:
        return img.copy()
    sigma_pix = float(fwhm_deg) * _FWHM_TO_SIGMA / float(pixscale_deg)
    rad = int(np.ceil(4.0 * sigma_pix))
    x = np.arange(-rad, rad + 1, dtype=float)
    kern = np.exp(-0.5 * (x / sigma_pix) ** 2)
    kern /= kern.sum()

    def blur(a: np.ndarray) -> np.ndarray:
        out = np.apply_along_axis(lambda v: np.convolve(v, kern, mode="same"), 0, a)
        return np.apply_along_axis(lambda v: np.convolve(v, kern, mode="same"), 1, out)

    valid = np.isfinite(img)
    num = blur(np.where(valid, img, 0.0))
    den = blur(valid.astype(float))
    with np.errstate(invalid="ignore", divide="ignore"):
        out = np.where(den > 1e-6, num / den, np.nan)
    out[~valid] = np.nan
    return out


def gamma_contour_levels(
    smoothed: np.ndarray, levels_sigma: tuple[float, ...]
) -> tuple[np.ndarray, float, float]:
    """``(levels, background, sigma)``: median and MAD-scatter based contour levels.

    The median and ``1.4826 × MAD`` are taken over the finite pixels of the
    whole cutout, so a source filling a small fraction of it barely moves them.
    Levels at or above the image maximum are dropped.
    """
    vals = np.asarray(smoothed, dtype=float)
    vals = vals[np.isfinite(vals)]
    if vals.size == 0:
        return np.array([]), float("nan"), float("nan")
    bkg = float(np.median(vals))
    sigma = float(1.4826 * np.median(np.abs(vals - bkg)))
    levels = bkg + sigma * np.asarray(levels_sigma, dtype=float)
    levels = levels[levels < float(vals.max())] if sigma > 0 else np.array([])
    return levels, bkg, sigma


def build_gamma_cutout(
    ra_deg: float,
    dec_deg: float,
    config: GammaOverlayConfig | None = None,
    *,
    cache_dir: Path | str | None = None,
) -> GammaCutout:
    """Fetch, smooth and contour the gamma-ray map around one position."""
    cfg = config or GammaOverlayConfig()
    raw, header = fetch_gamma_cutout(ra_deg, dec_deg, cfg, cache_dir=cache_dir)
    wcs = WCS(header, naxis=2)
    warns: list[str] = []
    if not np.isfinite(raw).any():
        msg = f"gamma-ray cutout has no finite pixels ({cfg.hips})"
        raise ValueError(msg)
    pix = float(np.mean(np.abs(wcs.wcs.cdelt))) if wcs.wcs.cdelt is not None else cfg.pixscale_deg
    if not np.isfinite(pix) or pix <= 0:
        pix = cfg.pixscale_deg
    smooth = smooth_image(raw, cfg.smooth_fwhm_deg, pix)
    levels, bkg, sigma = gamma_contour_levels(smooth, cfg.levels_sigma)
    if levels.size == 0:
        warns.append("no contour level lies below the smoothed maximum")
    iy, ix = np.unravel_index(int(np.nanargmax(smooth)), smooth.shape)
    peak_ra, peak_dec = (float(v) for v in wcs.wcs_pix2world(ix, iy, 0))
    return GammaCutout(
        raw=raw,
        smoothed=smooth,
        wcs=wcs,
        levels=levels,
        background=bkg,
        sigma=sigma,
        peak=float(np.nanmax(smooth)),
        peak_ra_deg=peak_ra,
        peak_dec_deg=peak_dec,
        hips=cfg.hips,
        smooth_fwhm_deg=float(cfg.smooth_fwhm_deg),
        warnings=tuple(warns),
    )


def gamma_overlay_summary(gamma: GammaCutout, *, ra_deg: float, dec_deg: float) -> pd.Series:
    """Offset of the smoothed gamma-ray peak from the source and its significance."""
    from astropy.coordinates import SkyCoord

    sep = SkyCoord(ra_deg, dec_deg, unit="deg").separation(
        SkyCoord(gamma.peak_ra_deg, gamma.peak_dec_deg, unit="deg")
    )
    return pd.Series(
        {
            "hips": gamma.hips,
            "smooth_fwhm_deg": gamma.smooth_fwhm_deg,
            "peak_snr": gamma.peak_snr,
            "peak_offset_deg": float(sep.deg),
            "n_levels": int(gamma.levels.size),
            "background": gamma.background,
            "sigma": gamma.sigma,
        }
    )


def plot_radio_gamma_overlay(
    radio: fits.PrimaryHDU,
    gamma: GammaCutout,
    *,
    ra_deg: float,
    dec_deg: float,
    title: str = "",
    radio_label: str = "radio",
    tev_radius_deg: float | None = None,
    lwa_ellipses: Sequence[tuple[float, float, float, float, float]] = (),
    beam: tuple[float, float, float] | None = None,
    fig=None,
    ax=None,
    stretch: str = "asinh",
    vmin_sigma: float = -1.0,
    vmax_percentile: float = 99.5,
    cmap: str = "gray_r",
    contour_cmap: str = "autumn",
):
    """Radio image (grey) with smoothed gamma-ray contours; returns ``(fig, ax)``.

    *radio* is a TAN stamp (e.g. from ``healpix_cutout``). *tev_radius_deg*
    draws the gamma-ray source extent circle, *lwa_ellipses* are
    ``(ra, dec, maj_deg, min_deg, pa_deg)`` fitted LWA Gaussians (FWHM, PA N→E)
    and *beam* ``(bmaj_deg, bmin_deg, bpa_deg)`` an optional restoring-beam patch
    (lower-left).
    """
    import matplotlib.pyplot as plt
    from astropy.visualization import (
        AsinhStretch,
        ImageNormalize,
        LinearStretch,
    )
    from matplotlib.patches import Circle, Ellipse

    wcs = WCS(radio.header, naxis=2)
    img = np.squeeze(np.asarray(radio.data, dtype=float))
    finite = img[np.isfinite(img)]
    if finite.size == 0:
        msg = "radio cutout has no finite pixels"
        raise ValueError(msg)
    if fig is None and ax is None:
        fig = plt.figure(figsize=(7.5, 6.5))
    if ax is None:
        ax = fig.add_subplot(111, projection=wcs)
    if fig is None:
        fig = ax.figure

    med = float(np.median(finite))
    rms = float(1.4826 * np.median(np.abs(finite - med)))
    lo = med + vmin_sigma * rms
    hi = float(np.percentile(finite, vmax_percentile))
    norm = ImageNormalize(
        vmin=lo,
        vmax=max(hi, lo + 1e-12),
        stretch=AsinhStretch(a=0.1) if stretch == "asinh" else LinearStretch(),
    )
    im = ax.imshow(img, origin="lower", cmap=cmap, norm=norm, interpolation="nearest")
    cbar = fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    cbar.set_label(f"{radio_label}  [Jy/beam, apparent]")

    if gamma.levels.size:
        cs = ax.contour(
            gamma.smoothed,
            levels=gamma.levels,
            transform=ax.get_transform(gamma.wcs),
            cmap=contour_cmap,
            linewidths=1.5,
        )
        if gamma.level_labels and len(gamma.level_labels) == len(gamma.levels):
            labels = list(gamma.level_labels)
        else:
            k = (gamma.levels - gamma.background) / gamma.sigma
            labels = [f"{kk:g}σ" for kk in k]
        colors = cs.get_cmap()(np.linspace(0.0, 1.0, len(labels)))
        handles = [
            plt.Line2D([], [], color=c, lw=1.8, label=lab)
            for c, lab in zip(colors, labels, strict=True)
        ]
        ax.legend(
            handles=handles,
            title=f"{gamma.legend_label} ({gamma.smooth_fwhm_deg:g}° smooth)",
            loc="upper right",
            fontsize=8,
            title_fontsize=8,
            framealpha=0.85,
        )
    ax.plot(
        [ra_deg],
        [dec_deg],
        marker="+",
        ms=14,
        mew=1.5,
        color="tab:cyan",
        transform=ax.get_transform("world"),
        ls="none",
    )
    if tev_radius_deg is not None and np.isfinite(tev_radius_deg) and tev_radius_deg > 0:
        ax.add_patch(
            Circle(
                (ra_deg, dec_deg),
                float(tev_radius_deg),
                transform=ax.get_transform("world"),
                fill=False,
                ec="tab:cyan",
                ls="--",
                lw=1.2,
            )
        )
    pix = float(np.mean(np.abs(wcs.wcs.cdelt)))
    ny, nx = img.shape
    for ra_e, dec_e, maj, mn, pa in lwa_ellipses:
        if not all(np.isfinite(v) for v in (ra_e, dec_e, maj, mn)):
            continue
        x, y = wcs.world_to_pixel_values(ra_e, dec_e)
        ax.add_patch(
            Ellipse(
                (float(x), float(y)),
                width=float(maj) / pix,
                height=float(mn) / pix,
                angle=90.0 - (float(pa) if np.isfinite(pa) else 0.0),
                fill=False,
                ec="tab:blue",
                lw=1.4,
            )
        )
    if beam is not None and all(np.isfinite(v) for v in beam[:2]):
        bmaj, bmin, bpa = beam
        ax.add_patch(
            Ellipse(
                (0.08 * nx, 0.08 * ny),
                width=float(bmaj) / pix,
                height=float(bmin) / pix,
                angle=90.0 - (float(bpa) if np.isfinite(bpa) else 0.0),
                fc="tab:blue",
                ec="k",
                alpha=0.6,
            )
        )
    # contour(transform=...) feeds untransformed pixel coordinates to the autoscaler.
    ax.set_xlim(-0.5, nx - 0.5)
    ax.set_ylim(-0.5, ny - 0.5)
    ax.set_xlabel("RA")
    ax.set_ylabel("Dec")
    ax.coords.grid(color="k", alpha=0.15, ls=":")
    if title:
        ax.set_title(title, fontsize=10)
    return fig, ax


def plot_gamma_panel(
    gamma: GammaCutout,
    *,
    ra_deg: float,
    dec_deg: float,
    title: str = "",
    fig=None,
    ax=None,
    cmap: str = "magma",
):
    """Smoothed gamma-ray image with its contour levels; returns ``(fig, ax)``."""
    import matplotlib.pyplot as plt

    if fig is None and ax is None:
        fig = plt.figure(figsize=(6.5, 6.0))
    if ax is None:
        ax = fig.add_subplot(111, projection=gamma.wcs)
    if fig is None:
        fig = ax.figure
    lo = gamma.background
    hi = float(np.nanmax(gamma.smoothed))
    im = ax.imshow(gamma.smoothed, origin="lower", cmap=cmap, vmin=lo, vmax=max(hi, lo + 1e-12))
    cbar = fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    cbar.set_label(f"{gamma.hips} (smoothed, {gamma.unit_label})")
    if gamma.levels.size:
        ax.contour(gamma.smoothed, levels=gamma.levels, colors="w", linewidths=0.8)
    ax.plot(
        [ra_deg],
        [dec_deg],
        marker="+",
        ms=14,
        mew=1.5,
        color="tab:cyan",
        transform=ax.get_transform("world"),
        ls="none",
    )
    ax.set_xlabel("RA")
    ax.set_ylabel("Dec")
    if title:
        ax.set_title(title, fontsize=10)
    return fig, ax
