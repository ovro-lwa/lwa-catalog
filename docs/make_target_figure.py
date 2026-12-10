"""Radio / optical / X-ray figure for any named target (cluster, galaxy, ...).

    PYTHONPATH=src MPLCONFIGDIR=/tmp/mpl python docs/make_target_figure.py "coma cluster"
    PYTHONPATH=src MPLCONFIGDIR=/tmp/mpl python docs/make_target_figure.py "ophiuchus cluster"
    PYTHONPATH=src MPLCONFIGDIR=/tmp/mpl python docs/make_target_figure.py --ra 187.7 --dec 12.4

Nearby galaxies (radio + optical only, low-level LWA contours, PHAT outline):

    ... make_target_figure.py "M31" --no-xray --d25 178 --lwa-sigmas 3,5,8,16 --footprint phat
    ... make_target_figure.py "M33" --no-xray --d25 71 --lwa-sigmas 3,5,8,16

The target is resolved from MCXC common names first (offline; also gives
z and theta500 for the field of view), then CDS Sesame (SIMBAD/NED). The
default layout has four panels on one north-up TAN grid centred on the target:

1. OVRO-LWA 78 MHz imaging coadd with X-ray contours.
2. The same LWA image with the catalog Gaussian of the nearest LWA source.
3. X-ray image (blank where the survey has no data).
4. Optical image with LWA (cyan) and X-ray (orange) contours, zoomed.

``--no-xray`` gives a two-panel radio + optical figure over the full field
(LWA image; optical with LWA contours). LWA contours are ``--lwa-sigmas``
multiples of the robust field noise above the field median, plus one dashed
negative contour at minus the lowest level as a noise check; use 3,5,8,... to
catch faint extended emission. ``--footprint KEY`` outlines another optical
survey's coverage (e.g. HST PHAT) on the optical panel.

Field of view: ``--fov`` (deg), else ``--d25`` (galaxy D25 major axis in arcmin,
from RC3/HyperLEDA; FOV = 1.5 x D25), else 6 x theta500 for MCXC clusters,
else 4 deg. Sizes are not looked up online: SIMBAD, VizieR and NED are not
reachable from every network.

Surveys come from the registries below and are chosen per target. ``auto``
takes the first entry whose central region has data, so every target ends on an
all-sky fallback (DSS2 red, ROSAT RASS). To add a survey, append a ``HipsSurvey``
to ``OPTICAL_SURVEYS`` or ``XRAY_SURVEYS`` (any CDS HiPS id; single-band only).

* Optical: SDSS DR9 r (clean, but northern/SDSS footprint only), else DSS2 red
  (all-sky, background-flattened here because of plate offsets). ``phat``
  (HST PHAT F814W, ~0.55 deg^2 over M31) is never chosen by ``auto``; request it
  with ``--optical phat`` for a zoom, or ``--footprint phat`` for its outline.
* X-ray: eROSITA-DE eRASS1 rate (public DR1 covers Galactic l > 180 deg only),
  else XMM-Newton PN 0.5-1 keV (5XMM-DR15 mosaic, patchy), else ROSAT RASS
  0.5-2.4 keV (all-sky).
* Radio: OVRO-LWA 78 MHz from the catalog tree (Dec >~ -30 deg).

Read-only on the catalog tree. Downloads are cached under ``--cache``.
"""

from __future__ import annotations

import argparse
import re
from dataclasses import dataclass
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import requests
from astropy.coordinates import SkyCoord
from astropy.io import fits
from astropy.visualization import AsinhStretch, ImageNormalize, PercentileInterval
from astropy.wcs import WCS
from matplotlib.patches import Ellipse
from scipy.ndimage import binary_closing, binary_fill_holes, gaussian_filter

from lwa_catalog import CatalogLayout, read_metacatalog
from lwa_catalog.analyze import load_mcxc_catalog
from lwa_catalog.analyze.cluster_spectral import mcxc_angular_size

HIPS2FITS = "https://alasky.cds.unistra.fr/hips-image-services/hips2fits"
BAND = "78MHz"
LWA_NSIDE = 2048

# Field of view: FOV_PER_THETA500 x theta500 when the target is an MCXC cluster,
# clipped to [FOV_MIN_DEG, FOV_MAX_DEG]; DEFAULT_FOV_DEG otherwise.
FOV_PER_THETA500 = 6.0
FOV_MIN_DEG, FOV_MAX_DEG, DEFAULT_FOV_DEG = 2.0, 10.0, 4.0
D25_FOV_FACTOR = 1.5  # FOV = factor x D25 for galaxies (--d25)
D25_FOV_MIN_DEG = 0.5
ZOOM_HALF_FRAC = 0.3  # overlay panel half-width as a fraction of the FOV
# A survey "covers" the target when this fraction of the central box is finite.
COVERAGE_MIN = 0.9
COVERAGE_BOX_FRAC = 0.1  # central box half-width as a fraction of the FOV
LWA_SIGMA_LEVELS = (8, 16, 32, 64)
XRAY_PERCENTILES = (95, 98, 99.5, 99.9)


@dataclass(frozen=True)
class HipsSurvey:
    key: str
    label: str
    hips: str  # CDS HiPS id served by hips2fits
    smooth_arcmin: float = 0.0  # Gaussian smoothing for display / contours
    flatten: bool = False  # subtract a large-scale background (plate offsets)
    # Display stretch (optical): black point = sky + black_sigma*sigma, asinh softening.
    black_sigma: float = 0.5
    asinh_a: float = 0.1
    vmax_pct: float = 99.8


OPTICAL_SURVEYS = (
    HipsSurvey("sdss", "SDSS DR9 r", "CDS/P/SDSS9/r"),
    HipsSurvey(
        "dss2",
        "DSS2 red",
        "CDS/P/DSS2/red",
        0.25,
        flatten=True,
        black_sigma=0.0,
        asinh_a=0.3,
        vmax_pct=99.5,
    ),
    # HST PHAT (M31 NE disc, ~0.55 deg^2): footprint / zoom only, never chosen by auto.
    HipsSurvey(
        "phat",
        "HST PHAT F814W",
        "CDS/P/HST/PHAT/F814W",
        black_sigma=0.0,
        asinh_a=0.3,
        vmax_pct=99.5,
    ),
    # All-sky IR / UV alternatives for nearby galaxies (opt-in via --optical;
    # appended after DSS2, so ``auto`` never reaches them). 2MASS and PS1 were
    # tried and rejected: their sky subtraction removes extended galaxy light.
    HipsSurvey(
        "wise1", "WISE W1 3.4um", "CDS/P/allWISE/W1", black_sigma=0.0, asinh_a=0.3, vmax_pct=99.5
    ),
    HipsSurvey(
        "wise3", "WISE W3 12um", "CDS/P/allWISE/W3", black_sigma=0.0, asinh_a=0.3, vmax_pct=99.7
    ),
    HipsSurvey(
        "galex", "GALEX NUV", "CDS/P/GALEXGR6_7/NUV", black_sigma=0.0, asinh_a=0.3, vmax_pct=99.7
    ),
)

XRAY_SURVEYS = (
    HipsSurvey("erosita", "eROSITA eRASS1 0.2-2.3 keV", "erosita/dr1/rate/024", 1.5),
    HipsSurvey("xmm", "XMM-Newton PN 0.5-1 keV", "xcatdb/P/XMM/PN/eb2", 1.0),
    HipsSurvey("rosat", "ROSAT RASS 0.5-2.4 keV", "ov-gso/P/RASS/HardBand", 3.0),
)


# ----------------------------------------------------------------------------
# Target resolution
# ----------------------------------------------------------------------------
@dataclass(frozen=True)
class Target:
    label: str
    ra: float
    dec: float
    z: float | None = None
    theta500_deg: float | None = None


def _norm_name(text: str) -> str:
    s = re.sub(r"\b(galaxy )?(cluster|group)( of galaxies)?\b", "", text.lower())
    return re.sub(r"[^a-z0-9]", "", s)


def _load_mcxc_or_none() -> pd.DataFrame | None:
    try:
        return load_mcxc_catalog()
    except (FileNotFoundError, OSError):
        return None


def _mcxc_extras(mcxc: pd.DataFrame, row: pd.Series) -> tuple[float | None, float | None]:
    sized = mcxc_angular_size(row.to_frame().T.reset_index(drop=True))
    theta = float(sized["theta500_arcmin"].iloc[0]) / 60.0
    return float(row["z"]), theta if np.isfinite(theta) else None


def resolve_target(query: str, mcxc: pd.DataFrame | None, *, match_deg: float = 0.25) -> Target:
    """Resolve *query*: MCXC common name, else Sesame, then attach nearby MCXC info."""
    if mcxc is not None:
        key = _norm_name(query)
        names = mcxc["common_name"].astype(str).map(_norm_name)
        hit = mcxc.loc[(names == key).to_numpy() & bool(key)]
        if len(hit):
            row = hit.iloc[0]
            z, theta = _mcxc_extras(mcxc, row)
            return Target(str(row["common_name"]), float(row["RA"]), float(row["DEC"]), z, theta)
    coord = SkyCoord.from_name(query)
    return _attach_nearby_mcxc(
        Target(query.strip().title(), float(coord.ra.deg), float(coord.dec.deg)),
        mcxc,
        match_deg,
    )


def _attach_nearby_mcxc(tgt: Target, mcxc: pd.DataFrame | None, match_deg: float) -> Target:
    if mcxc is None:
        return tgt
    dra = (mcxc["RA"] - tgt.ra + 180.0) % 360.0 - 180.0
    d = np.hypot(dra * np.cos(np.radians(tgt.dec)), mcxc["DEC"] - tgt.dec)
    if not (d.min() < match_deg):
        return tgt
    row = mcxc.loc[d.idxmin()]
    z, theta = _mcxc_extras(mcxc, row)
    return Target(tgt.label, tgt.ra, tgt.dec, z, theta)


# ----------------------------------------------------------------------------
# Data access
# ----------------------------------------------------------------------------
def _fetch_hips(survey: HipsSurvey, tgt: Target, fov: float, npix: int, cache: Path):
    tag = f"{tgt.ra:.4f}_{tgt.dec:.4f}_{fov:g}_{npix}"
    path = cache / f"{survey.hips.replace('/', '_')}_{tag}.fits"
    if not path.is_file():
        resp = requests.get(
            HIPS2FITS,
            params={
                "hips": survey.hips,
                "width": npix,
                "height": npix,
                "fov": fov,
                "projection": "TAN",
                "coordsys": "icrs",
                "ra": tgt.ra,
                "dec": tgt.dec,
                "format": "fits",
            },
            timeout=180,
        )
        resp.raise_for_status()
        cache.mkdir(parents=True, exist_ok=True)
        path.write_bytes(resp.content)
    with fits.open(path) as hl:
        data = np.asarray(hl[0].data, dtype=float)
        return (data[0] if data.ndim > 2 else data), hl[0].header.copy()


def _central_coverage(img: np.ndarray) -> float:
    n = img.shape[0]
    h = max(2, int(COVERAGE_BOX_FRAC * n))
    c = n // 2
    return float(np.isfinite(img[c - h : c + h, c - h : c + h]).mean())


def _pick_survey(
    surveys: tuple[HipsSurvey, ...], choice: str, tgt: Target, fov: float, npix: int, cache: Path
):
    """First survey with central data (``auto``) or the named one."""
    by_key = {s.key: s for s in surveys}
    if choice != "auto" and choice not in by_key:
        msg = f"unknown survey {choice!r}; choose from auto, {', '.join(by_key)}"
        raise SystemExit(msg)
    candidates = surveys if choice == "auto" else (by_key[choice],)
    for s in candidates:
        try:
            img, hdr = _fetch_hips(s, tgt, fov, npix, cache)
        except requests.RequestException as exc:
            print(f"  {s.label}: unavailable ({type(exc).__name__})")
            continue
        cov = _central_coverage(img)
        print(f"  {s.label}: central coverage {cov:.0%}")
        if cov >= COVERAGE_MIN or choice != "auto":
            return s, img, hdr
    msg = f"no survey in {[s.key for s in surveys]} covers the target"
    raise SystemExit(msg)


def _lwa_cutout(layout: CatalogLayout, header: fits.Header) -> np.ndarray:
    import lwa_healpix

    from lwa_catalog.analyze.healpix_cutout import healpix_coadd_path

    with fits.open(healpix_coadd_path(layout.root, BAND, nside=LWA_NSIDE)) as hl:
        mp = hl["MAP"].data.astype(np.float32)
        wt = hl["WEIGHT"].data.astype(np.float32)
    hdu = lwa_healpix.healpix_to_hdu(mp, header, weight=wt, coord_frame="icrs", nested=True)
    return np.asarray(hdu.data, dtype=float)


# ----------------------------------------------------------------------------
# Image helpers
# ----------------------------------------------------------------------------
def _robust_sigma(a: np.ndarray) -> float:
    v = a[np.isfinite(a)]
    return float(1.4826 * np.median(np.abs(v - np.median(v))))


def _smooth_masked(img: np.ndarray, sigma_pix: float) -> np.ndarray:
    """Gaussian-smooth ignoring NaN pixels; NaN stays NaN outside the footprint."""
    if sigma_pix <= 0:
        return img
    good = np.isfinite(img)
    num = gaussian_filter(np.where(good, img, 0.0), sigma_pix)
    den = gaussian_filter(good.astype(float), sigma_pix)
    out = np.where(den > 0.5, num / np.maximum(den, 1e-12), np.nan)
    out[~good] = np.nan
    return out


def _flatten(img: np.ndarray) -> np.ndarray:
    """Remove large-scale offsets (photographic plate edges) before display."""
    filled = np.where(np.isfinite(img), img, np.nanmedian(img))
    clipped = np.minimum(filled, np.percentile(filled, 70))
    return filled - gaussian_filter(clipped, 0.05 * img.shape[0])


def _contour_levels(levels: np.ndarray, data: np.ndarray) -> np.ndarray:
    """Finite, strictly increasing levels below the data maximum (else empty)."""
    lv = np.unique(levels[np.isfinite(levels)])
    return lv[lv < np.nanmax(data)]


def _ellipse_patch(wcs, ra, dec, maj_deg, min_deg, pa_deg, **kw):
    """Sky ellipse (PA N->E, FWHM axes) as a pixel patch on a north-up TAN grid."""
    x, y = wcs.world_to_pixel_values(ra, dec)
    pix = abs(wcs.wcs.cdelt[0])
    return Ellipse(
        (float(x), float(y)), width=min_deg / pix, height=maj_deg / pix, angle=float(pa_deg), **kw
    )


def _slug(text: str) -> str:
    return re.sub(r"[^a-z0-9]+", "_", text.lower()).strip("_")


def _parse_sigmas(text: str) -> tuple[float, ...]:
    try:
        vals = tuple(sorted({float(t) for t in text.split(",") if t.strip()}))
    except ValueError as exc:
        raise argparse.ArgumentTypeError(f"bad sigma list {text!r}") from exc
    if not vals or vals[0] <= 0:
        raise argparse.ArgumentTypeError("sigma levels must be positive numbers")
    return vals


def _footprint_mask(img: np.ndarray) -> np.ndarray:
    """Solid coverage mask of an image (finite, non-zero), gaps between tiles closed."""
    m = np.isfinite(img) & (img != 0)
    return binary_fill_holes(binary_closing(m, iterations=3))


# ----------------------------------------------------------------------------
# Drawing helpers
# ----------------------------------------------------------------------------
def _add_beam(ax, npix: int, bmaj: float, bmin: float, pix_deg: float) -> None:
    """Beam icon, bottom-left (E-W major axis, BPA = 90 deg)."""
    ax.add_patch(
        Ellipse(
            (0.07 * npix, 0.07 * npix),
            width=bmaj / pix_deg,
            height=bmin / pix_deg,
            fc="w",
            ec="k",
            lw=0.8,
        )
    )


def _add_catalog_ellipse(ax, wcs, src) -> None:
    ax.add_patch(
        _ellipse_patch(
            wcs,
            float(src["RA"]),
            float(src["DEC"]),
            float(src["Maj"]),
            float(src["Min"]),
            float(src.get("PA", 0.0)),
            fill=False,
            ec="c",
            lw=1.2,
        )
    )
    ax.text(
        0.02,
        0.97,
        f"cyan: catalog Gaussian meta_id {int(src['meta_id'])}\n"
        f"Maj×Min = {src['Maj'] * 60:.0f}′×{src['Min'] * 60:.0f}′",
        transform=ax.transAxes,
        va="top",
        fontsize=8,
        color="c",
    )


def _lwa_contours(ax, lwa, base: float, sig: float, sigmas: tuple[float, ...]) -> str:
    """Positive LWA contours at base + k*sigma, one dashed negative contour as a noise check."""
    lv = _contour_levels(base + sig * np.asarray(sigmas, float), lwa)
    if len(lv):
        ax.contour(lwa, levels=lv, colors="c", linewidths=1.0)
    neg = base - sigmas[0] * sig
    dashed = ""
    if np.nanmin(lwa) < neg:
        ax.contour(lwa, levels=[neg], colors="c", linestyles="dashed", linewidths=0.7)
        dashed = f"; dashed −{sigmas[0]:g}σ"
    sigs = ",".join(f"{k:g}" for k in sigmas)
    return f"LWA: {sigs}σ (σ={sig * 1e3:.0f} mJy/beam{dashed})"


def _pick_fov(args, tgt: Target) -> float:
    if args.fov:
        return float(args.fov)
    if args.d25:
        fov = np.round(D25_FOV_FACTOR * args.d25 / 60.0, 1)
        return float(np.clip(fov, D25_FOV_MIN_DEG, FOV_MAX_DEG))
    if tgt.theta500_deg:
        fov = np.round(2 * FOV_PER_THETA500 * tgt.theta500_deg) / 2  # nearest 0.5 deg
        return float(np.clip(fov, FOV_MIN_DEG, FOV_MAX_DEG))
    return DEFAULT_FOV_DEG


# ----------------------------------------------------------------------------
# Figure
# ----------------------------------------------------------------------------
def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("target", nargs="*", help='name, e.g. "coma cluster" (or use --ra/--dec)')
    ap.add_argument("--ra", type=float, help="RA (deg, ICRS); skips name resolution")
    ap.add_argument("--dec", type=float, help="Dec (deg, ICRS)")
    ap.add_argument("--label", help="figure label (default: the target name)")
    ap.add_argument("--fov", type=float, help="field of view (deg); overrides --d25 / theta500")
    ap.add_argument(
        "--d25", type=float, help=f"galaxy D25 major axis (arcmin); FOV = {D25_FOV_FACTOR} x D25"
    )
    ap.add_argument("--npix", type=int, default=800)
    ap.add_argument(
        "--optical", default="auto", help="auto | " + " | ".join(s.key for s in OPTICAL_SURVEYS)
    )
    ap.add_argument(
        "--xray", default="auto", help="auto | " + " | ".join(s.key for s in XRAY_SURVEYS)
    )
    ap.add_argument(
        "--no-xray", action="store_true", help="radio + optical only (two panels, full field)"
    )
    ap.add_argument(
        "--lwa-sigmas",
        type=_parse_sigmas,
        default=LWA_SIGMA_LEVELS,
        help="LWA contour levels in robust sigma, e.g. 3,5,8,16 (default 8,16,32,64)",
    )
    ap.add_argument(
        "--footprint",
        help="outline this optical survey's coverage on the optical panel: "
        + " | ".join(s.key for s in OPTICAL_SURVEYS),
    )
    ap.add_argument(
        "--catalog-dir",
        type=Path,
        default=Path("/fast/claw/metacatalog_healpix_IdTR-0.75s_subband5"),
    )
    ap.add_argument("--cache", type=Path, default=Path("/tmp/target_figure_cache"))
    ap.add_argument("--out", type=Path, default=Path(__file__).parent / "figures")
    args = ap.parse_args()

    query = " ".join(args.target).strip()
    mcxc = _load_mcxc_or_none()
    if args.ra is not None and args.dec is not None:
        tgt = _attach_nearby_mcxc(
            Target(
                args.label or query or f"RA {args.ra:.2f} Dec {args.dec:+.2f}", args.ra, args.dec
            ),
            mcxc,
            0.25,
        )
    elif query:
        tgt = resolve_target(query, mcxc)
        if args.label:
            tgt = Target(args.label, tgt.ra, tgt.dec, tgt.z, tgt.theta500_deg)
    else:
        ap.error("give a target name or --ra/--dec")

    fov = _pick_fov(args, tgt)
    print(f"{tgt.label}: RA {tgt.ra:.4f} Dec {tgt.dec:+.4f}, FOV {fov:g} deg")

    print("optical:")
    opt_s, opt, hdr = _pick_survey(OPTICAL_SURVEYS, args.optical, tgt, fov, args.npix, args.cache)
    xr_s_ = xr = None
    if not args.no_xray:
        print("X-ray:")
        xr_s_, xr, _ = _pick_survey(XRAY_SURVEYS, args.xray, tgt, fov, args.npix, args.cache)
    foot = foot_label = None
    if args.footprint:
        by_key = {s.key: s for s in OPTICAL_SURVEYS}
        if args.footprint not in by_key:
            ap.error(f"--footprint must be one of {', '.join(by_key)}")
        fs = by_key[args.footprint]
        foot = _footprint_mask(_fetch_hips(fs, tgt, fov, args.npix, args.cache)[0])
        foot_label = f"{fs.label} footprint"
        print(f"footprint: {fs.label}: {foot.mean() * fov**2:.2f} deg^2 in field")

    layout = CatalogLayout(args.catalog_dir)
    lwa = _lwa_cutout(layout, hdr)
    if _central_coverage(lwa) < 0.5:
        msg = (
            f"OVRO-LWA {BAND} has no data at Dec {tgt.dec:+.1f} deg "
            "(elevation cut; coverage is Dec >~ -30 deg)"
        )
        raise SystemExit(msg)
    wcs = WCS(hdr)
    pix_deg = abs(wcs.wcs.cdelt[0])
    pix_arcmin = pix_deg * 60.0

    # Attached beam (degrees; BPA = 90 deg on the HEALPix-tile path).
    lst_df = pd.read_parquet(layout.lst_merged(BAND), columns=["BMAJ", "BMIN"])
    bmaj, bmin = float(lst_df["BMAJ"].median()), float(lst_df["BMIN"].median())

    # Nearest LWA catalog source (unfiltered fusion table), as in the size helper.
    fus = read_metacatalog(layout, quality_mask=None)
    dra = (fus["RA"] - tgt.ra + 180.0) % 360.0 - 180.0
    d = np.hypot(dra * np.cos(np.radians(tgt.dec)), fus["DEC"] - tgt.dec)
    src = fus.loc[d.idxmin()] if d.min() < 0.2 else None

    # ---- images -----------------------------------------------------------
    sig_lwa = _robust_sigma(lwa)
    base = np.nanmedian(lwa)
    if opt_s.flatten:
        opt = _flatten(opt)
    opt = _smooth_masked(opt, opt_s.smooth_arcmin / pix_arcmin)  # plate grain
    opt_norm = ImageNormalize(
        opt,
        vmin=np.nanmedian(opt) + opt_s.black_sigma * _robust_sigma(opt),
        vmax=np.nanpercentile(opt, opt_s.vmax_pct),
        stretch=AsinhStretch(opt_s.asinh_a),
    )
    lwa_norm = ImageNormalize(
        lwa, vmin=base - 3 * sig_lwa, vmax=np.nanpercentile(lwa, 99.9), stretch=AsinhStretch(0.1)
    )
    band_label = BAND.replace("MHz", " MHz")
    cx, cy = wcs.world_to_pixel_values(tgt.ra, tgt.dec)

    if args.no_xray:
        fig = plt.figure(figsize=(15, 7.2))
        ax_lwa, ax_ov = axes = [fig.add_subplot(1, 2, i + 1, projection=wcs) for i in range(2)]
        ax_rx = ax_xr = None
    else:
        xr_sm = _smooth_masked(xr, xr_s_.smooth_arcmin / pix_arcmin)
        xr_norm = ImageNormalize(
            xr_sm, interval=PercentileInterval(99.8), stretch=AsinhStretch(0.05)
        )
        lv_x = _contour_levels(np.nanpercentile(xr_sm, XRAY_PERCENTILES), xr_sm)
        pct = "/".join(f"{p:g}" for p in XRAY_PERCENTILES)
        fig = plt.figure(figsize=(13.5, 13))
        ax_rx, ax_lwa, ax_xr, ax_ov = axes = [
            fig.add_subplot(2, 2, i + 1, projection=wcs) for i in range(4)
        ]

        ax_rx.imshow(lwa, origin="lower", cmap="inferno", norm=lwa_norm)
        if len(lv_x):
            ax_rx.contour(xr_sm, levels=lv_x, colors="w", linewidths=1.0)
        ax_rx.set_title(f"OVRO-LWA {band_label} + {xr_s_.label} contours", fontsize=10)
        ax_rx.plot([], [], c="w", label=f"X-ray: {pct}th pct")
        ax_rx.legend(loc="upper left", fontsize=8, framealpha=0.5)

        ax_xr.imshow(xr_sm, origin="lower", cmap="magma", norm=xr_norm)
        smooth_txt = f" (smoothed {xr_s_.smooth_arcmin:g}′)" if xr_s_.smooth_arcmin else ""
        ax_xr.set_title(f"{xr_s_.label}{smooth_txt}", fontsize=10)

    # LWA image (+ catalog Gaussian)
    im = ax_lwa.imshow(lwa, origin="lower", cmap="inferno", norm=lwa_norm)
    ax_lwa.set_title(f"OVRO-LWA {band_label} (coadd, Jy/beam)", fontsize=10)
    fig.colorbar(im, ax=ax_lwa, fraction=0.046, pad=0.02, label="Jy/beam")
    if src is not None:
        _add_catalog_ellipse(ax_lwa, wcs, src)

    # Optical + LWA contours (+ X-ray contours, + footprint outline)
    ax_ov.imshow(opt, origin="lower", cmap="gray_r", norm=opt_norm)
    lwa_label = _lwa_contours(ax_ov, lwa, base, sig_lwa, args.lwa_sigmas)
    ax_ov.plot([], [], c="c", label=lwa_label)
    title = f"{opt_s.label} + LWA {band_label} (cyan)"
    if not args.no_xray:
        if len(lv_x):
            ax_ov.contour(xr_sm, levels=lv_x, colors="orange", linewidths=1.0)
        ax_ov.plot([], [], c="orange", label=f"X-ray: {pct}th pct")
        title += " + X-ray (orange), zoom"
        half = ZOOM_HALF_FRAC * fov / pix_deg
        ax_ov.set_xlim(cx - half, cx + half)
        ax_ov.set_ylim(cy - half, cy + half)
    if foot is not None:
        ax_ov.contour(foot.astype(float), levels=[0.5], colors="lime", linewidths=1.3)
        ax_ov.plot([], [], c="lime", label=foot_label)
    ax_ov.set_title(title, fontsize=10)
    ax_ov.legend(loc="lower left", fontsize=8, framealpha=0.8)

    for ax in axes:
        ax.coords[0].set_axislabel("RA (J2000)")
        ax.coords[1].set_axislabel("Dec (J2000)")
        ax.coords.grid(color="w", alpha=0.15)
    for ax in (ax_rx, ax_lwa):
        if ax is not None:
            _add_beam(ax, args.npix, bmaj, bmin, pix_deg)

    z_txt = f", z = {tgt.z:.4f}" if tgt.z else ""
    kind = "radio / optical" if args.no_xray else "radio / optical / X-ray"
    fig.suptitle(f"{tgt.label}{z_txt}: {kind}, {fov:g}° field", y=0.995)
    fig.tight_layout()
    args.out.mkdir(parents=True, exist_ok=True)
    out = (
        args.out
        / f"{_slug(tgt.label)}{'_radio_optical' if args.no_xray else '_multiwavelength'}.png"
    )
    fig.savefig(out, dpi=140)
    print("wrote", out)


if __name__ == "__main__":
    main()
