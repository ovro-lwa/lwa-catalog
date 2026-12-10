"""H.E.S.S. Galactic Plane Survey (HGPS) contours on OVRO-LWA maps.

Report-only helpers for ``notebooks/tevcat_analysis.ipynb`` (part 5). The TeV
image is a cutout of a public HGPS FITS sky map (Galactic CAR, 0.02° pixels,
:data:`HGPS_BASE_URL`), Gaussian-smoothed and contoured on top of an LWA TAN
stamp with :func:`~lwa_catalog.analyze.gamma_overlay.plot_radio_gamma_overlay`.
Nothing is written except the downloaded HGPS files under *cache_dir*.

The HGPS flux map is the integral flux above 1 TeV inside a 0.1° (or 0.2°)
top-hat; its PSF (~0.08°) is comparable to the LWA beam at 78 MHz (~0.13° ×
0.11°), which is what makes the two good partners. Coverage is the inner plane,
roughly ``l = -113°…+60°`` with ``|b| ≤ 5°``; Cygnus X (``l ≈ 76–82°``) lies
outside it.

Contour levels are either multiples of a robust scatter of the *smoothed*
cutout (``levels_mode="sigma"``, same convention as part 3, **not** a detection
significance) or fractions of the smoothed peak above the cutout median
(``levels_mode="peak"``). The calibrated HGPS detection significance is reported
separately by :func:`hgps_peak_significance` from the unsmoothed significance map.
"""

from __future__ import annotations

import urllib.request
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING

import numpy as np
import pandas as pd
from astropy.io import fits
from astropy.wcs import WCS

from lwa_catalog.analyze.gamma_overlay import (
    GammaCutout,
    gamma_contour_levels,
    smooth_image,
)

if TYPE_CHECKING:
    from collections.abc import Sequence

__all__ = [
    "HGPS_BASE_URL",
    "HGPS_CATALOG_FILE",
    "HGPS_MAP_KINDS",
    "HgpsOverlayConfig",
    "HgpsStrip",
    "HgpsStripConfig",
    "HgpsTargetConfig",
    "annotate_hgps_sources",
    "build_hgps_cutout",
    "build_hgps_strip",
    "galactic_strip_header",
    "fetch_hgps_products",
    "hgps_lwa_stats",
    "hgps_peak_significance",
    "load_hgps_catalog",
    "load_hgps_map",
    "plot_hgps_strip",
    "radio_galactic_strip",
    "select_hgps_targets",
    "summarize_hgps_targets",
]

HGPS_BASE_URL = "https://www.mpi-hd.mpg.de/hfm/HESS/hgps/data"
HGPS_CATALOG_FILE = "hgps_catalog_v1.fits.gz"
HGPS_MAP_KINDS = ("flux", "significance", "sensitivity", "flux_err", "flux_ul")
_FLUX_UNIT = "cm⁻² s⁻¹"


def _map_file(kind: str, resolution_deg: float) -> str:
    return f"hgps_map_{kind}_{resolution_deg:g}deg_v1.fits.gz"


@dataclass(frozen=True)
class HgpsOverlayConfig:
    """TeV cutout, smoothing and contouring choices.

    ``smooth_fwhm_deg`` is added on top of the HGPS correlation radius
    (``resolution_deg``); ``0`` contours the map as released. ``fov_deg`` is the
    side of the radio stamp the contours will be drawn on (the HGPS cutout is
    made larger so it covers a rotated stamp).
    """

    map_kind: str = "flux"
    resolution_deg: float = 0.1
    fov_deg: float = 2.0
    smooth_fwhm_deg: float = 0.1
    levels_mode: str = "peak"
    levels_sigma: tuple[float, ...] = (3.0, 5.0, 8.0, 12.0, 20.0)
    levels_peak_frac: tuple[float, ...] = (0.25, 0.5, 0.75, 0.9)
    peak_search_deg: float = 0.5

    def __post_init__(self) -> None:
        if self.map_kind not in HGPS_MAP_KINDS:
            msg = f"map_kind must be one of {HGPS_MAP_KINDS}"
            raise ValueError(msg)
        if self.resolution_deg not in (0.1, 0.2):
            msg = "resolution_deg must be 0.1 or 0.2 (the released HGPS maps)"
            raise ValueError(msg)
        if not (np.isfinite(self.fov_deg) and self.fov_deg > 0):
            msg = "fov_deg must be positive and finite"
            raise ValueError(msg)
        if self.smooth_fwhm_deg < 0 or self.peak_search_deg <= 0:
            msg = "smooth_fwhm_deg must be >= 0 and peak_search_deg > 0"
            raise ValueError(msg)
        if self.levels_mode not in ("sigma", "peak"):
            msg = "levels_mode must be 'sigma' or 'peak'"
            raise ValueError(msg)
        if not self.levels_sigma or any(k <= 0 for k in self.levels_sigma):
            msg = "levels_sigma must be non-empty and positive"
            raise ValueError(msg)
        if not self.levels_peak_frac or any(not 0 < f < 1 for f in self.levels_peak_frac):
            msg = "levels_peak_frac must be non-empty and inside (0, 1)"
            raise ValueError(msg)


@dataclass(frozen=True)
class HgpsTargetConfig:
    """What makes an HGPS source a good partner for an LWA map.

    A source is ``suitable`` when it is **resolved** (a fitted ``Size`` of at least
    ``min_size_deg`` — about the LWA beam, so the two images show structure rather
    than two blobs), **significant** (``Sqrt_TS`` of at least ``min_sqrt_ts``),
    **north of** ``dec_min`` (the LWA footprint; the primary beam is already weak
    near the limit), and its LWA stamp is **populated** (finite fraction) with a
    peak of at least ``min_lwa_snr`` robust σ inside the TeV aperture. The last
    gate is a "something to compare with" check, not a counterpart claim: the
    aperture can contain an unrelated bright source.
    """

    min_size_deg: float = 0.15
    min_sqrt_ts: float = 10.0
    allow_unfitted: bool = True
    dec_min: float = -28.0
    min_finite_frac: float = 0.9
    min_lwa_snr: float = 5.0
    aperture_factor: float = 1.5
    min_aperture_deg: float = 0.25
    stamp_min_deg: float = 3.0
    stamp_size_factor: float = 8.0


# ---------------------------------------------------------------------------
# Downloads and loading
# ---------------------------------------------------------------------------
def fetch_hgps_products(
    cache_dir: Path | str,
    kinds: Sequence[str] = ("flux", "significance"),
    *,
    resolution_deg: float = 0.1,
    timeout: float = 300.0,
) -> dict[str, Path]:
    """Download the HGPS catalog and the requested maps once (cache = path existence).

    Returns ``{"catalog": path, kind: path, ...}``. Files go to *cache_dir* under
    their released names; an existing file is never re-downloaded.
    """
    bad = [k for k in kinds if k not in HGPS_MAP_KINDS]
    if bad:
        msg = f"unknown HGPS map kind(s) {bad}; choose from {HGPS_MAP_KINDS}"
        raise ValueError(msg)
    if resolution_deg not in (0.1, 0.2):
        msg = "resolution_deg must be 0.1 or 0.2"
        raise ValueError(msg)
    root = Path(cache_dir)
    root.mkdir(parents=True, exist_ok=True)
    wanted = {"catalog": HGPS_CATALOG_FILE} | {k: _map_file(k, resolution_deg) for k in kinds}
    out: dict[str, Path] = {}
    for key, name in wanted.items():
        path = root / name
        if not path.is_file():
            tmp = path.with_suffix(path.suffix + ".part")
            with urllib.request.urlopen(f"{HGPS_BASE_URL}/{name}", timeout=timeout) as resp:
                tmp.write_bytes(resp.read())
            tmp.replace(path)
        out[key] = path
    return out


def _text(values: pd.Series) -> pd.Series:
    return values.map(lambda v: v.decode().strip() if isinstance(v, bytes) else str(v).strip())


def load_hgps_catalog(path: Path | str) -> pd.DataFrame:
    """The ``HGPS_SOURCES`` table with scalar columns and tidy names.

    Columns: ``name``, ``source_class``, ``identified_object`` (empty when none),
    ``ra``, ``dec`` (J2000, deg), ``glon`` (wrapped to ``-180…180``), ``glat``,
    ``spatial_model``, ``n_components``, ``size_deg`` (Gaussian σ, or the shell
    radius; ``NaN`` when only an upper limit exists), ``size_ul_deg``, ``r70_deg``,
    ``sqrt_ts`` (``NaN`` for the literature entries added outside the HGPS fit)
    and ``flux_map`` (integral flux above 1 TeV, cm⁻² s⁻¹). ``resolved`` is True
    where ``size_deg`` is finite.
    """
    from astropy.table import Table

    tab = Table.read(str(path), hdu="HGPS_SOURCES")
    flat = tab[[n for n in tab.colnames if len(tab[n].shape) <= 1]].to_pandas()
    out = pd.DataFrame(
        {
            "name": _text(flat["Source_Name"]),
            "source_class": _text(flat["Source_Class"]),
            "identified_object": _text(flat["Identified_Object"]).replace("nan", ""),
            "ra": flat["RAJ2000"].astype(float),
            "dec": flat["DEJ2000"].astype(float),
            "glon": flat["GLON"].astype(float),
            "glat": flat["GLAT"].astype(float),
            "spatial_model": _text(flat["Spatial_Model"]),
            "n_components": _text(flat["Components"])
            .replace("nan", "")
            .map(lambda s: len([c for c in s.split(",") if c.strip()])),
            "size_deg": flat["Size"].astype(float),
            "size_ul_deg": flat["Size_UL"].astype(float),
            "r70_deg": flat["R70"].astype(float),
            "sqrt_ts": flat["Sqrt_TS"].astype(float),
            "flux_map": flat["Flux_Map"].astype(float),
        }
    )
    out["glon"] = np.where(out["glon"] > 180.0, out["glon"] - 360.0, out["glon"])
    out["resolved"] = np.isfinite(out["size_deg"])
    return out


def load_hgps_map(path: Path | str) -> tuple[np.ndarray, WCS]:
    """HGPS sky map as ``(data, celestial WCS)`` (Galactic CAR, float64)."""
    with fits.open(path) as hdul:
        data = np.squeeze(np.asarray(hdul[0].data, dtype=float))
        wcs = WCS(hdul[0].header).celestial
    return data, wcs


# ---------------------------------------------------------------------------
# Cutouts and contour levels
# ---------------------------------------------------------------------------
def _resample_to_wcs(data: np.ndarray, wcs: WCS, target: WCS, shape: tuple[int, int]) -> np.ndarray:
    """Bilinearly resample a Galactic map onto the *target* WCS grid of *shape* ``(ny, nx)``.

    Pixels outside the map (or touching a NaN) are NaN.
    """
    yy, xx = np.mgrid[0 : shape[0], 0 : shape[1]]
    gal = target.pixel_to_world(xx, yy).galactic
    px, py = wcs.wcs_world2pix(np.asarray(gal.l.deg) % 360.0, np.asarray(gal.b.deg), 0)
    ny, nx = data.shape
    ok = (px >= 0) & (px <= nx - 1) & (py >= 0) & (py <= ny - 1)
    x0 = np.clip(np.floor(px).astype(int), 0, nx - 2)
    y0 = np.clip(np.floor(py).astype(int), 0, ny - 2)
    fx, fy = px - x0, py - y0
    out = (
        data[y0, x0] * (1 - fx) * (1 - fy)
        + data[y0, x0 + 1] * fx * (1 - fy)
        + data[y0 + 1, x0] * (1 - fx) * fy
        + data[y0 + 1, x0 + 1] * fx * fy
    )
    out[~ok] = np.nan
    return out


def _resample_tan(
    data: np.ndarray, wcs: WCS, ra_deg: float, dec_deg: float, size_deg: float
) -> tuple[np.ndarray, WCS]:
    """Resample a Galactic map onto an equatorial TAN grid at the same pixel scale.

    The HGPS maps are Galactic CAR, which is awkward to overlay on (and annotate
    with) equatorial LWA stamps; the TAN grid is centred on the target, so contours,
    panels and separations all live in the same RA/Dec frame as the radio stamp.
    """
    pix = float(np.mean(np.abs(wcs.wcs.cdelt)))
    n = int(round(size_deg / pix)) // 2 * 2 + 1
    tan = WCS(naxis=2)
    tan.wcs.ctype = ["RA---TAN", "DEC--TAN"]
    tan.wcs.crval = [ra_deg, dec_deg]
    tan.wcs.crpix = [(n + 1) / 2, (n + 1) / 2]
    tan.wcs.cdelt = [-pix, pix]
    return _resample_to_wcs(data, wcs, tan, (n, n)), tan


def _separation_deg(wcs: WCS, shape: tuple[int, int], ra_deg: float, dec_deg: float) -> np.ndarray:
    from astropy.coordinates import SkyCoord

    yy, xx = np.mgrid[0 : shape[0], 0 : shape[1]]
    sky = wcs.pixel_to_world(xx, yy)
    return np.asarray(SkyCoord(ra_deg, dec_deg, unit="deg").separation(sky).deg)


def build_hgps_cutout(
    data: np.ndarray,
    wcs: WCS,
    ra_deg: float,
    dec_deg: float,
    config: HgpsOverlayConfig | None = None,
    *,
    label: str | None = None,
) -> GammaCutout:
    """Cut, smooth and contour an HGPS map around one position.

    Returns a :class:`~lwa_catalog.analyze.gamma_overlay.GammaCutout` so the result
    plugs into ``plot_radio_gamma_overlay`` / ``plot_gamma_panel`` / ``gamma_overlay_summary``.
    The peak is searched within ``config.peak_search_deg`` of the position, so a
    brighter neighbour in the cutout does not take over the summary or the
    ``peak``-mode levels.
    """
    cfg = config or HgpsOverlayConfig()
    raw, tan = _resample_tan(data, wcs, ra_deg, dec_deg, cfg.fov_deg * 1.5)
    if not np.isfinite(raw).any():
        msg = (
            f"HGPS cutout has no finite pixels at ({ra_deg:.3f}, {dec_deg:+.3f}); "
            "outside the survey"
        )
        raise ValueError(msg)
    pix = float(np.mean(np.abs(tan.wcs.cdelt)))
    smooth = smooth_image(raw, cfg.smooth_fwhm_deg, pix)
    warns: list[str] = []
    near = _separation_deg(tan, smooth.shape, ra_deg, dec_deg) <= cfg.peak_search_deg
    local = np.where(near, smooth, np.nan)
    if not np.isfinite(local).any():
        msg = "no finite pixel within peak_search_deg of the position"
        raise ValueError(msg)
    iy, ix = np.unravel_index(int(np.nanargmax(local)), local.shape)
    peak = float(local[iy, ix])
    peak_ra, peak_dec = (float(v) for v in tan.wcs_pix2world(ix, iy, 0))
    _, bkg, sigma = gamma_contour_levels(smooth, cfg.levels_sigma)
    if cfg.levels_mode == "sigma":
        levels = bkg + sigma * np.asarray(cfg.levels_sigma, dtype=float)
        keep = levels < peak if sigma > 0 else np.zeros(len(levels), dtype=bool)
        labels = tuple(f"{k:g}σ" for k in np.asarray(cfg.levels_sigma)[keep])
    else:
        fracs = np.asarray(cfg.levels_peak_frac, dtype=float)
        levels = bkg + fracs * (peak - bkg)
        keep = np.ones(len(levels), dtype=bool) if peak > bkg else np.zeros(len(levels), dtype=bool)
        labels = tuple(f"{100 * f:.0f}% of peak" for f in fracs[keep])
    levels = levels[keep]
    if levels.size == 0:
        warns.append("no contour level lies below the smoothed peak")
    kind = cfg.map_kind.replace("_", " ")
    return GammaCutout(
        raw=raw,
        smoothed=smooth,
        wcs=tan,
        levels=levels,
        background=bkg,
        sigma=sigma,
        peak=peak,
        peak_ra_deg=peak_ra,
        peak_dec_deg=peak_dec,
        hips=label or f"HGPS {kind} {cfg.resolution_deg:g}°",
        smooth_fwhm_deg=float(cfg.smooth_fwhm_deg),
        warnings=tuple(warns),
        legend_label="H.E.S.S.",
        level_labels=labels,
        unit_label=_FLUX_UNIT if cfg.map_kind.startswith("flux") else "map units",
    )


def hgps_peak_significance(
    significance: np.ndarray, wcs: WCS, ra_deg: float, dec_deg: float, radius_deg: float
) -> float:
    """Maximum of the (unsmoothed) HGPS significance map within *radius_deg*.

    The significance map is a Li & Ma statistic in the correlation radius of the
    released map; neighbouring pixels are correlated.
    """
    img, tan = _resample_tan(significance, wcs, ra_deg, dec_deg, 2.0 * radius_deg + 0.1)
    near = _separation_deg(tan, img.shape, ra_deg, dec_deg) <= radius_deg
    vals = img[near & np.isfinite(img)]
    return float(vals.max()) if vals.size else float("nan")


# ---------------------------------------------------------------------------
# Target selection
# ---------------------------------------------------------------------------
def hgps_lwa_stats(
    catalog: pd.DataFrame,
    radio_map: np.ndarray,
    radio_weight: np.ndarray | None,
    *,
    nside: int,
    nested: bool = True,
    coord_frame: str = "icrs",
    config: HgpsTargetConfig | None = None,
) -> pd.DataFrame:
    """LWA stamp statistics per HGPS source (indexed like *catalog*).

    ``lwa_peak`` is the maximum apparent Jy/beam inside the TeV aperture
    (``max(aperture_factor × size, min_aperture_deg)``), ``lwa_rms`` the robust
    scatter of the whole stamp, ``lwa_snr`` their ratio above the stamp median and
    ``lwa_finite`` the finite fraction. Sources whose stamp cannot be made get NaN.
    """
    from lwa_catalog.analyze.healpix_cutout import healpix_cutout

    cfg = config or HgpsTargetConfig()
    rows = []
    for idx, r in catalog.iterrows():
        size = float(r["size_deg"]) if np.isfinite(r["size_deg"]) else 0.0
        box = max(cfg.stamp_min_deg, cfg.stamp_size_factor * size)
        nan_row = {"lwa_peak": np.nan, "lwa_rms": np.nan, "lwa_snr": np.nan, "lwa_finite": np.nan}
        try:
            hdu = healpix_cutout(
                radio_map,
                radio_weight,
                float(r["ra"]),
                float(r["dec"]),
                size_deg=box,
                nside=nside,
                nested=nested,
                coord_frame=coord_frame,
            )
        except Exception:  # noqa: BLE001 — a source outside the map simply has no stats
            rows.append((idx, nan_row))
            continue
        img = np.squeeze(np.asarray(hdu.data, dtype=float))
        fin = np.isfinite(img)
        if not fin.any():
            rows.append((idx, nan_row))
            continue
        wcs = WCS(hdu.header).celestial
        sep = _separation_deg(wcs, img.shape, float(r["ra"]), float(r["dec"]))
        ap = (sep <= max(cfg.aperture_factor * size, cfg.min_aperture_deg)) & fin
        med = float(np.nanmedian(img))
        rms = float(1.4826 * np.nanmedian(np.abs(img[fin] - med)))
        peak = float(np.nanmax(img[ap])) if ap.any() else np.nan
        rows.append(
            (
                idx,
                {
                    "lwa_peak": peak,
                    "lwa_rms": rms,
                    "lwa_snr": (peak - med) / rms if rms > 0 else np.nan,
                    "lwa_finite": float(fin.mean()),
                },
            )
        )
    return pd.DataFrame([v for _, v in rows], index=[i for i, _ in rows])


def select_hgps_targets(
    catalog: pd.DataFrame,
    stats: pd.DataFrame | None = None,
    config: HgpsTargetConfig | None = None,
) -> pd.DataFrame:
    """Catalog (+ LWA *stats*) with a ``suitable`` flag and a ``fail`` reason string.

    Sorted with the suitable sources first, then by ``sqrt_ts`` descending. Without
    *stats* the LWA gates (``min_finite_frac``, ``min_lwa_snr``) are skipped.
    """
    cfg = config or HgpsTargetConfig()
    tab = catalog.copy() if stats is None else catalog.join(stats)
    gates = {
        "unresolved": tab["size_deg"] >= cfg.min_size_deg,
        "low_ts": (tab["sqrt_ts"] >= cfg.min_sqrt_ts)
        | (tab["sqrt_ts"].isna() & cfg.allow_unfitted),
        "south": tab["dec"] >= cfg.dec_min,
    }
    if stats is not None:
        gates["lwa_blank"] = tab["lwa_finite"] >= cfg.min_finite_frac
        gates["lwa_faint"] = tab["lwa_snr"] >= cfg.min_lwa_snr
    ok = np.ones(len(tab), dtype=bool)
    reasons: list[list[str]] = [[] for _ in range(len(tab))]
    for name, g in gates.items():
        passed = g.fillna(False).to_numpy(dtype=bool)
        ok &= passed
        for i in np.flatnonzero(~passed):
            reasons[i].append(name)
    tab["suitable"] = ok
    tab["fail"] = [",".join(r) for r in reasons]
    return tab.sort_values(["suitable", "sqrt_ts"], ascending=[False, False], na_position="last")


def summarize_hgps_targets(table: pd.DataFrame, config: HgpsTargetConfig | None = None) -> str:
    """One-screen funnel text for :func:`select_hgps_targets`."""
    cfg = config or HgpsTargetConfig()
    lines = [
        f"HGPS sources: {len(table)}",
        f"  north of Dec {cfg.dec_min:g}°: {int((table['dec'] >= cfg.dec_min).sum())}",
        f"  … and resolved (size ≥ {cfg.min_size_deg:g}°): "
        f"{int(((table['dec'] >= cfg.dec_min) & (table['size_deg'] >= cfg.min_size_deg)).sum())}",
        f"  suitable (all gates): {int(table['suitable'].sum())}",
    ]
    return "\n".join(lines)


# ---------------------------------------------------------------------------
# Plot helper
# ---------------------------------------------------------------------------
def annotate_hgps_sources(
    ax,
    catalog: pd.DataFrame,
    *,
    exclude: str | Sequence[str] = (),
    color: str = "tab:cyan",
    fontsize: float = 7.0,
) -> int:
    """Mark the other HGPS sources that fall inside the axes (``+`` and the name).

    *ax* must carry a celestial WCS. Returns the number of sources drawn; the
    axis limits are left untouched.
    """
    skip = {exclude} if isinstance(exclude, str) else set(exclude)
    xlim, ylim = ax.get_xlim(), ax.get_ylim()
    n = 0
    for r in catalog.itertuples():
        if r.name in skip:
            continue
        x, y = ax.wcs.world_to_pixel_values(r.ra, r.dec)
        if not (min(xlim) <= x <= max(xlim) and min(ylim) <= y <= max(ylim)):
            continue
        ax.plot(
            [r.ra],
            [r.dec],
            marker="+",
            ms=9,
            mew=1.2,
            color=color,
            ls="none",
            transform=ax.get_transform("world"),
        )
        ax.text(
            r.ra,
            r.dec,
            "  " + r.name.replace("HESS ", ""),
            color=color,
            fontsize=fontsize,
            transform=ax.get_transform("world"),
        )
        n += 1
    ax.set_xlim(xlim)
    ax.set_ylim(ylim)
    return n


# ---------------------------------------------------------------------------
# Horizontal Galactic strips
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class HgpsStripConfig:
    """A horizontal Galactic-plane strip: ``l_span`` degrees wide, ``±b_half`` tall.

    Both the LWA map and the HGPS map are put on the same Galactic CAR grid
    (longitude increasing to the left). ``levels_mode="peak"`` contours at
    fractions of the strip's smoothed peak (default geometric, so faint sources
    show next to a bright one); ``"absolute"`` contours at ``levels_abs`` in the
    map's own units (e.g. ``3, 5, 8, 12`` for ``map_kind="significance"``, which is
    smoothed after the fact and therefore a display aid, not a significance).
    """

    l_center: float = 25.0
    l_span: float = 10.0
    b_half: float = 1.5
    pixscale_deg: float = 0.02
    map_kind: str = "flux"
    resolution_deg: float = 0.1
    smooth_fwhm_deg: float = 0.15
    levels_mode: str = "peak"
    levels_peak_frac: tuple[float, ...] = (0.12, 0.25, 0.5, 0.8)
    levels_abs: tuple[float, ...] = ()

    def __post_init__(self) -> None:
        if self.map_kind not in HGPS_MAP_KINDS:
            msg = f"map_kind must be one of {HGPS_MAP_KINDS}"
            raise ValueError(msg)
        if not (0.0 < self.l_span <= 40.0 and 0.0 < self.b_half <= 5.0):
            msg = "need 0 < l_span <= 40 and 0 < b_half <= 5 (the HGPS latitude range)"
            raise ValueError(msg)
        if not (0.0 <= self.l_center < 360.0) or self.pixscale_deg <= 0:
            msg = "l_center must be in [0, 360) and pixscale_deg positive"
            raise ValueError(msg)
        if self.smooth_fwhm_deg < 0 or self.resolution_deg not in (0.1, 0.2):
            msg = "smooth_fwhm_deg must be >= 0 and resolution_deg 0.1 or 0.2"
            raise ValueError(msg)
        if self.levels_mode not in ("peak", "absolute"):
            msg = "levels_mode must be 'peak' or 'absolute'"
            raise ValueError(msg)
        if any(not 0 < f < 1 for f in self.levels_peak_frac) or not self.levels_peak_frac:
            msg = "levels_peak_frac must be non-empty and inside (0, 1)"
            raise ValueError(msg)
        if self.levels_mode == "absolute" and not self.levels_abs:
            msg = "levels_mode='absolute' needs levels_abs"
            raise ValueError(msg)


@dataclass(frozen=True)
class HgpsStrip:
    """Smoothed HGPS strip on the Galactic CAR grid of ``galactic_strip_header``.

    ``peak_l_deg`` / ``peak_b_deg`` locate the smoothed maximum.
    """

    raw: np.ndarray
    smoothed: np.ndarray
    wcs: WCS
    levels: np.ndarray
    level_labels: tuple[str, ...]
    peak: float
    peak_l_deg: float
    peak_b_deg: float
    unit_label: str
    label: str
    smooth_fwhm_deg: float
    warnings: tuple[str, ...] = ()


def galactic_strip_header(config: HgpsStripConfig) -> fits.Header:
    """Galactic CAR header (``GLON-CAR`` / ``GLAT-CAR``) for the strip, longitude to the left."""
    pix = float(config.pixscale_deg)
    nx = int(np.ceil(config.l_span / pix)) // 2 * 2 + 1
    ny = int(np.ceil(2.0 * config.b_half / pix)) // 2 * 2 + 1
    hdr = fits.Header()
    hdr["NAXIS"] = 2
    hdr["NAXIS1"] = nx
    hdr["NAXIS2"] = ny
    hdr["CTYPE1"] = "GLON-CAR"
    hdr["CTYPE2"] = "GLAT-CAR"
    hdr["CRVAL1"] = float(config.l_center)
    hdr["CRVAL2"] = 0.0
    hdr["CRPIX1"] = (nx + 1) / 2.0
    hdr["CRPIX2"] = (ny + 1) / 2.0
    hdr["CDELT1"] = -pix
    hdr["CDELT2"] = pix
    hdr["CUNIT1"] = "deg"
    hdr["CUNIT2"] = "deg"
    return hdr


def radio_galactic_strip(
    radio_map: np.ndarray,
    radio_weight: np.ndarray | None,
    config: HgpsStripConfig,
    *,
    nside: int | None = None,
    nested: bool = True,
    coord_frame: str = "icrs",
) -> fits.PrimaryHDU:
    """Reproject an LWA HEALPix map onto the strip's Galactic CAR grid (apparent Jy/beam)."""
    from lwa_catalog.analyze.healpix_cutout import _import_lwa_healpix

    del nside  # the map size defines it; kept so the call mirrors ``healpix_cutout``
    return _import_lwa_healpix().healpix_to_hdu(
        np.asarray(radio_map),
        galactic_strip_header(config),
        weight=None if radio_weight is None else np.asarray(radio_weight),
        coord_frame=coord_frame,
        nested=nested,
    )


def build_hgps_strip(
    data: np.ndarray, wcs: WCS, config: HgpsStripConfig | None = None
) -> HgpsStrip:
    """Resample, smooth and contour an HGPS map on the strip grid."""
    cfg = config or HgpsStripConfig()
    hdr = galactic_strip_header(cfg)
    target = WCS(hdr, naxis=2)
    shape = (int(hdr["NAXIS2"]), int(hdr["NAXIS1"]))
    raw = _resample_to_wcs(data, wcs, target, shape)
    if not np.isfinite(raw).any():
        msg = (
            f"HGPS strip l={cfg.l_center:g}±{cfg.l_span / 2:g} has no finite pixels "
            "(outside the survey)"
        )
        raise ValueError(msg)
    smooth = smooth_image(raw, cfg.smooth_fwhm_deg, float(cfg.pixscale_deg))
    iy, ix = np.unravel_index(int(np.nanargmax(smooth)), smooth.shape)
    peak = float(smooth[iy, ix])
    pl, pb = (float(v) for v in target.wcs_pix2world(ix, iy, 0))
    warns: list[str] = []
    if cfg.levels_mode == "peak":
        fracs = np.asarray(cfg.levels_peak_frac, dtype=float)
        levels = fracs * peak if peak > 0 else np.array([])
        labels = tuple(f"{100 * f:g}% of strip peak" for f in fracs) if peak > 0 else ()
    else:
        absl = np.asarray(cfg.levels_abs, dtype=float)
        keep = absl < peak
        levels, labels = absl[keep], tuple(f"{v:g}" for v in absl[keep])
    if levels.size == 0:
        warns.append("no contour level lies below the smoothed peak")
    unit = _FLUX_UNIT if cfg.map_kind.startswith("flux") else "map units"
    return HgpsStrip(
        raw=raw,
        smoothed=smooth,
        wcs=target,
        levels=np.asarray(levels, dtype=float),
        level_labels=tuple(labels),
        peak=peak,
        peak_l_deg=pl,
        peak_b_deg=pb,
        unit_label=unit,
        label=f"HGPS {cfg.map_kind.replace('_', ' ')} {cfg.resolution_deg:g}°",
        smooth_fwhm_deg=float(cfg.smooth_fwhm_deg),
        warnings=tuple(warns),
    )


def _mark_strip_sources(
    ax,
    catalog: pd.DataFrame,
    wcs: WCS,
    shape: tuple[int, int],
    *,
    names: bool,
    extent: bool,
    min_sqrt_ts: float,
    color: str,
) -> int:
    from matplotlib.patches import Ellipse

    ny, nx = shape
    pix = float(abs(wcs.wcs.cdelt[1]))
    n = 0
    for r in catalog.itertuples():
        x, y = wcs.wcs_world2pix(r.glon % 360.0, r.glat, 0)
        if not (0 <= x <= nx - 1 and 0 <= y <= ny - 1):
            continue
        n += 1
        if extent and np.isfinite(r.size_deg):
            ax.add_patch(
                Ellipse(
                    (x, y),
                    2 * r.size_deg / pix,
                    2 * r.size_deg / pix,
                    fill=False,
                    ec=color,
                    lw=0.8,
                    ls="--",
                    alpha=0.8,
                )
            )
        ax.plot([x], [y], marker="+", ms=7, mew=1.0, color=color, ls="none")
        loud = (np.isfinite(r.sqrt_ts) and r.sqrt_ts >= min_sqrt_ts) or not np.isfinite(r.sqrt_ts)
        if names and loud:
            ax.text(
                x,
                ny - 1 - 0.01 * ny,
                r.name.replace("HESS ", ""),
                rotation=90,
                color=color,
                fontsize=7,
                ha="center",
                va="top",
                clip_on=True,
            )
    return n


def plot_hgps_strip(
    radio: fits.PrimaryHDU,
    strip: HgpsStrip,
    catalog: pd.DataFrame | None = None,
    *,
    radio_label: str = "LWA",
    beam_fwhm_deg: float | None = None,
    tev_psf_deg: float | None = 0.1,
    title: str = "",
    show_tev_panel: bool = True,
    label_sources: bool = True,
    show_extent: bool = True,
    min_label_sqrt_ts: float = 8.0,
    vmin_sigma: float = -1.0,
    vmax_percentile: float = 99.7,
    cmap: str = "gray_r",
    contour_cmap: str = "autumn",
    source_color: str = "tab:cyan",
    fig_width: float = 15.0,
    fig=None,
):
    """Horizontal Galactic strip: LWA map with smoothed H.E.S.S. contours (+ optional TeV panel).

    *radio* and *strip* must share the grid of :func:`galactic_strip_header`. The
    top axes carry the overlay; with ``show_tev_panel`` the smoothed HGPS map with
    the same contours is stacked underneath (shared longitude axis). *catalog*
    (``load_hgps_catalog``) adds ``+`` markers, names and dashed Gaussian-size
    circles. ``beam_fwhm_deg`` / ``tev_psf_deg`` draw two FWHM circles at the lower
    left (equatorial LWA beam orientation is not carried into Galactic). Returns
    ``(fig, axes)``.
    """
    import matplotlib.pyplot as plt
    from astropy.visualization import AsinhStretch, ImageNormalize
    from matplotlib.patches import Circle

    img = np.squeeze(np.asarray(radio.data, dtype=float))
    if img.shape != strip.smoothed.shape:
        msg = f"radio {img.shape} and strip {strip.smoothed.shape} are not on the same grid"
        raise ValueError(msg)
    finite = img[np.isfinite(img)]
    if finite.size == 0:
        msg = "radio strip has no finite pixels"
        raise ValueError(msg)
    wcs = strip.wcs
    ny, nx = img.shape
    pix = float(abs(wcs.wcs.cdelt[1]))
    nrow = 2 if show_tev_panel else 1
    if fig is None:
        ax_w = 0.86 * fig_width
        row_h = ax_w * ny / nx + 0.55
        fig = plt.figure(figsize=(fig_width, nrow * row_h + 0.7))
    axes = [fig.add_subplot(nrow, 1, i + 1, projection=wcs) for i in range(nrow)]

    med = float(np.median(finite))
    rms = float(1.4826 * np.median(np.abs(finite - med)))
    lo = med + vmin_sigma * rms
    hi = float(np.percentile(finite, vmax_percentile))
    norm = ImageNormalize(vmin=lo, vmax=max(hi, lo + 1e-12), stretch=AsinhStretch(a=0.1))
    ax = axes[0]
    im = ax.imshow(
        img, origin="lower", cmap=cmap, norm=norm, interpolation="nearest", aspect="equal"
    )
    cb = fig.colorbar(im, ax=ax, fraction=0.025, pad=0.01)
    cb.set_label(f"{radio_label} [Jy/beam, apparent]")
    if strip.levels.size:
        cs = ax.contour(strip.smoothed, levels=strip.levels, cmap=contour_cmap, linewidths=1.3)
        colors = cs.get_cmap()(np.linspace(0.0, 1.0, len(strip.levels)))
        handles = [
            plt.Line2D([], [], color=c, lw=1.8, label=lab)
            for c, lab in zip(colors, strip.level_labels, strict=True)
        ]
        ax.legend(
            handles=handles,
            title=f"H.E.S.S. ({strip.smooth_fwhm_deg:g}° smooth)",
            loc="lower right",
            fontsize=7,
            title_fontsize=8,
            ncol=len(handles),
        )
    if beam_fwhm_deg:
        ax.add_patch(
            Circle(
                (0.025 * nx, 0.12 * ny),
                beam_fwhm_deg / 2 / pix,
                fc="tab:blue",
                ec="k",
                alpha=0.6,
                label="LWA beam",
            )
        )
    if tev_psf_deg:
        ax.add_patch(
            Circle(
                (0.025 * nx + 0.0 * nx, 0.30 * ny),
                tev_psf_deg / 2 / pix,
                fc="none",
                ec="tab:red",
                lw=1.5,
            )
        )
    if beam_fwhm_deg or tev_psf_deg:
        ax.text(
            0.045 * nx, 0.12 * ny, "LWA beam (mean FWHM)", fontsize=7, va="center", color="tab:blue"
        )
        if tev_psf_deg:
            ax.text(
                0.045 * nx,
                0.30 * ny,
                "HGPS map correlation radius",
                fontsize=7,
                va="center",
                color="tab:red",
            )

    if show_tev_panel:
        ax2 = axes[1]
        im2 = ax2.imshow(
            strip.smoothed,
            origin="lower",
            cmap="magma",
            aspect="equal",
            interpolation="nearest",
            vmin=0.0,
        )
        cb2 = fig.colorbar(im2, ax=ax2, fraction=0.025, pad=0.01)
        cb2.set_label(f"{strip.label}, smoothed [{strip.unit_label}]")
        if strip.levels.size:
            ax2.contour(strip.smoothed, levels=strip.levels, colors="w", linewidths=0.7)
    for a in axes:
        if catalog is not None:
            _mark_strip_sources(
                a,
                catalog,
                wcs,
                (ny, nx),
                names=label_sources and a is axes[0],
                extent=show_extent,
                min_sqrt_ts=min_label_sqrt_ts,
                color=source_color,
            )
        a.set_xlim(-0.5, nx - 0.5)
        a.set_ylim(-0.5, ny - 0.5)
        a.coords[0].set_axislabel("Galactic longitude $l$ [deg]")
        a.coords[1].set_axislabel("$b$ [deg]")
        a.coords[0].set_major_formatter("d")
        a.coords[1].set_major_formatter("d.d")
        a.coords.grid(color="k", alpha=0.15, ls=":")
    if show_tev_panel:
        axes[0].coords[0].set_ticklabel_visible(False)
        axes[0].coords[0].set_axislabel("")
    if title:
        axes[0].set_title(title, fontsize=11)
    fig.tight_layout()
    return fig, axes
