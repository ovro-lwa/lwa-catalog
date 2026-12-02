"""Catalog → HEALPix map helpers, with HiPS export via ``lwa-healpix``.

Also provides **point-source blanking** for diffuse / filament work:

* :func:`catalog_disc_mask` — fixed-radius or ``BMAJ``-scaled circular discs
* :func:`source_blank_mask` — compact Peak/BMAJ layer OR'd with artifact zones
  (defaults ``Peak≥2`` Jy × ``1×BMAJ`` and ``Peak≥100`` Jy × ``5°``)
* :func:`blank_healpix_map` — set invalid pixels to NaN (or another fill)

See ``notebooks/ovro_lwa_diffuse_source_blank.ipynb``.
"""

from __future__ import annotations

from pathlib import Path
from typing import TYPE_CHECKING

import numpy as np
import pandas as pd

if TYPE_CHECKING:
    from lwa_catalog.paths import CatalogLayout

# FWHM → Gaussian σ (degrees): σ = FWHM / (2 √(2 ln 2))
_FWHM_TO_SIGMA = 1.0 / (2.0 * np.sqrt(2.0 * np.log(2.0)))

# Columns passed to :func:`metacatalog_to_healpix` for Gaussian painting.
_HEALPIX_GAUSSIAN_COLUMNS: tuple[str, ...] = (
    "RA",
    "DEC",
    "Peak_flux",
    "Maj",
    "Min",
    "PA",
)

# Extra columns kept when converting Total_flux → Jy/beam peak for painting.
_HEALPIX_TOTAL_COLUMNS: tuple[str, ...] = (
    "Total_flux",
    "BMAJ",
    "BMIN",
)


def _bmaj_array_for_associate(df: pd.DataFrame) -> np.ndarray:
    """Per-row BMAJ (degrees) for :func:`associate_catalogs`, else 0."""
    out = np.zeros(len(df), dtype=float)
    for key in ("BMAJ_match", "BMAJ_full", "BMAJ"):
        if key not in df.columns:
            continue
        vals = pd.to_numeric(df[key], errors="coerce").to_numpy(dtype=float)
        need = out <= 0.0
        take = need & np.isfinite(vals) & (vals > 0.0)
        out[take] = vals[take]
    return out


def _resolve_beam_axes_deg(
    df: pd.DataFrame,
) -> tuple[np.ndarray, np.ndarray]:
    """Per-row restoring-beam FWHM ``(BMAJ, BMIN)`` in degrees.

    Prefers ``BMAJ`` / ``BMIN``, then ``BMAJ_match`` / ``BMIN_match``, then
    ``BMAJ_full``. Missing ``BMIN*`` falls back to the resolved major axis
    (circular beam).
    """
    n = len(df)
    bmaj = np.full(n, np.nan, dtype=float)
    for key in ("BMAJ", "BMAJ_match", "BMAJ_full"):
        if key not in df.columns:
            continue
        vals = pd.to_numeric(df[key], errors="coerce").to_numpy(dtype=float)
        need = ~np.isfinite(bmaj) | (bmaj <= 0.0)
        take = need & np.isfinite(vals) & (vals > 0.0)
        bmaj[take] = vals[take]

    bmin = np.full(n, np.nan, dtype=float)
    for key in ("BMIN", "BMIN_match", "BMIN_full"):
        if key not in df.columns:
            continue
        vals = pd.to_numeric(df[key], errors="coerce").to_numpy(dtype=float)
        need = ~np.isfinite(bmin) | (bmin <= 0.0)
        take = need & np.isfinite(vals) & (vals > 0.0)
        bmin[take] = vals[take]
    need_min = ~np.isfinite(bmin) | (bmin <= 0.0)
    bmin[need_min] = bmaj[need_min]
    return bmaj, bmin


def peak_jy_beam_from_total_flux(
    total_flux: np.ndarray | pd.Series,
    maj_fwhm: np.ndarray | pd.Series,
    min_fwhm: np.ndarray | pd.Series,
    bmaj: np.ndarray | pd.Series,
    bmin: np.ndarray | pd.Series | None = None,
) -> np.ndarray:
    """Convert integrated flux (Jy) to Gaussian peak amplitude (Jy/beam).

    For elliptical Gaussians with FWHM axes in the same angular units:

    ``Peak = Total_flux * (BMAJ * BMIN) / (Maj * Min)``.

    When *bmin* is omitted, *bmaj* is used (circular beam). Rows with
    non-finite / non-positive total, source axes, or beam axes yield NaN.
    """
    tot = np.asarray(total_flux, dtype=float)
    maj = np.asarray(maj_fwhm, dtype=float)
    minor = np.asarray(min_fwhm, dtype=float)
    beam_maj = np.asarray(bmaj, dtype=float)
    if bmin is None:
        beam_min = beam_maj
    else:
        beam_min = np.asarray(bmin, dtype=float)

    src_area = np.asarray(maj * minor, dtype=float)
    beam_area = np.asarray(beam_maj * beam_min, dtype=float)
    ok = (
        np.isfinite(tot)
        & np.isfinite(src_area)
        & np.isfinite(beam_area)
        & (src_area > 0.0)
        & (beam_area > 0.0)
    )
    out = np.full(np.asarray(tot, dtype=float).shape, np.nan, dtype=float)
    out[ok] = tot[ok] * beam_area[ok] / src_area[ok]
    return out


def catalog_with_peak_from_total_flux(
    catalog: pd.DataFrame,
    *,
    total_col: str = "Total_flux",
    maj_col: str = "Maj",
    min_col: str = "Min",
) -> pd.DataFrame:
    """Return a copy with ``Peak_flux`` = Jy/beam amplitude from *total_col*.

    Uses :func:`peak_jy_beam_from_total_flux` with ``Maj``/``Min`` FWHM and
    restoring beam from ``BMAJ``/``BMIN`` (or ``*_match`` / ``*_full``;
    circular fallback when ``BMIN`` is missing).
    """
    if catalog is None or catalog.empty:
        out = catalog.copy() if catalog is not None else pd.DataFrame()
        if not out.empty and "Peak_flux" not in out.columns:
            out["Peak_flux"] = np.nan
        return out
    if total_col not in catalog.columns:
        msg = f"catalog missing total-flux column {total_col!r}"
        raise KeyError(msg)
    for col in (maj_col, min_col):
        if col not in catalog.columns:
            msg = f"catalog missing shape column {col!r}"
            raise KeyError(msg)

    out = catalog.copy()
    bmaj, bmin = _resolve_beam_axes_deg(out)
    out["Peak_flux"] = peak_jy_beam_from_total_flux(
        pd.to_numeric(out[total_col], errors="coerce"),
        pd.to_numeric(out[maj_col], errors="coerce"),
        pd.to_numeric(out[min_col], errors="coerce"),
        bmaj,
        bmin,
    )
    return out


def lst_merged_catalog_for_healpix(
    metacatalog: pd.DataFrame,
    *,
    band: str,
    layout: CatalogLayout | None = None,
    lst_merged: pd.DataFrame | None = None,
) -> pd.DataFrame:
    """Select unique LST-merged Gaussians for band-native HiPS painting.

    Subband fusion stores ``Total_flux_{band}`` / ``Peak_flux_{band}`` but
    top-level ``Maj``/``Min``/``PA`` come from ``astrometry_band`` (often a
    different frequency). For a residual against ``healpix_{band}``, paint the
    LST-merged catalog for *band* instead: rematch each metacatalog row that
    has a finite ``Total_flux_{band}`` (else ``Peak_flux_{band}``) onto
    ``metacatalog_lst_{band}`` with the same beam matcher / seeded-flux pick as
    :func:`~lwa_catalog.analyze.trace.rematch_meta_source`, then collapse
    duplicate LST rows (confused reverse claims) so each Gaussian is painted
    once.

    When LST rows have ``Total_flux`` plus shape and beam axes, ``Peak_flux``
    is set to the Jy/beam amplitude
    ``Total_flux * (BMAJ * BMIN) / (Maj * Min)`` for
    :func:`metacatalog_to_healpix`.

    Parameters
    ----------
    metacatalog
        Fused rows to include (e.g. quality-filtered ``core_clean``). Needs
        ``RA``, ``DEC``, ``Total_flux_{band}`` or ``Peak_flux_{band}``, and a
        BMAJ column (``BMAJ_match`` / ``BMAJ_full`` / ``BMAJ``).
    band
        LST / coadd band label (e.g. ``\"78MHz\"``).
    layout
        Catalog tree used to load ``metacatalog_lst_{band}`` when *lst_merged*
        is omitted.
    lst_merged
        Optional in-memory LST-merged table for *band* (skips disk read).

    Returns
    -------
    DataFrame
        Unique LST rows with ``RA``, ``DEC``, ``Peak_flux``, ``Maj``, ``Min``,
        ``PA`` suitable for :func:`metacatalog_to_healpix`. Empty if nothing
        rematches.
    """
    from lwa_catalog.analyze.trace import _pick_rematch_lst_row
    from lwa_catalog.create.merge import associate_catalogs
    from lwa_catalog.io import read_lst_merged

    if metacatalog is None or metacatalog.empty:
        return pd.DataFrame(columns=list(_HEALPIX_GAUSSIAN_COLUMNS))

    total_col = f"Total_flux_{band}"
    peak_col = f"Peak_flux_{band}"
    if total_col in metacatalog.columns:
        flux_col = total_col
    elif peak_col in metacatalog.columns:
        flux_col = peak_col
    else:
        msg = (
            f"metacatalog missing {total_col!r} or {peak_col!r} "
            f"(needed to rematch LST band {band!r})"
        )
        raise KeyError(msg)
    for col in ("RA", "DEC"):
        if col not in metacatalog.columns:
            msg = f"metacatalog missing {col!r}"
            raise KeyError(msg)

    if lst_merged is None:
        if layout is None:
            msg = "pass layout= or lst_merged= to load the LST-merged band catalog"
            raise ValueError(msg)
        loaded = read_lst_merged(layout, band, as_pandas=True)
        if not isinstance(loaded, pd.DataFrame):
            msg = f"expected DataFrame from read_lst_merged({band!r})"
            raise TypeError(msg)
        lst_merged = loaded

    if lst_merged.empty:
        return pd.DataFrame(columns=list(_HEALPIX_GAUSSIAN_COLUMNS))
    for col in ("RA", "DEC", "Peak_flux"):
        if col not in lst_merged.columns:
            msg = f"LST-merged catalog for {band!r} missing {col!r}"
            raise KeyError(msg)

    flux = pd.to_numeric(metacatalog[flux_col], errors="coerce")
    base = metacatalog.loc[np.isfinite(flux)].copy()
    if base.empty:
        return pd.DataFrame(columns=list(_HEALPIX_GAUSSIAN_COLUMNS))
    base = base.reset_index(drop=True)
    base["BMAJ"] = _bmaj_array_for_associate(base)

    lst = lst_merged.reset_index(drop=True).copy()
    if "BMAJ" in lst.columns:
        lst["BMAJ"] = pd.to_numeric(lst["BMAJ"], errors="coerce").fillna(0.0)
    else:
        lst["BMAJ"] = 0.0

    matches, _matched = associate_catalogs(base, lst)
    chosen_ilocs: list[int] = []
    for base_i, band_ilocs in matches.items():
        ilocs = list(band_ilocs)
        if not ilocs:
            continue
        hits = lst.iloc[ilocs].reset_index(drop=True)
        pick = _pick_rematch_lst_row(hits, base.iloc[int(base_i)], band)
        chosen_ilocs.append(int(ilocs[int(pick.name)]))

    if not chosen_ilocs:
        return pd.DataFrame(columns=list(_HEALPIX_GAUSSIAN_COLUMNS))

    uniq = sorted(set(chosen_ilocs))
    out = lst.iloc[uniq].copy()
    keep_cols = list(_HEALPIX_GAUSSIAN_COLUMNS) + list(_HEALPIX_TOTAL_COLUMNS)
    keep = [c for c in keep_cols if c in out.columns]
    # Maj/Min/PA may be absent on odd tables; metacatalog_to_healpix floors them.
    for col in _HEALPIX_GAUSSIAN_COLUMNS:
        if col not in out.columns and col in {"Maj", "Min", "PA"}:
            out[col] = np.nan
            keep.append(col)
    out = out.loc[:, keep].reset_index(drop=True)
    if "Total_flux" in out.columns and "Maj" in out.columns and "Min" in out.columns:
        out = catalog_with_peak_from_total_flux(out)
    return out


def _require_healpy():
    try:
        import healpy as hp
    except ImportError as exc:  # pragma: no cover - exercised when healpy absent
        msg = (
            "healpy is required for HEALPix maps; "
            "install with: pip install 'lwa-catalog[analyze]'"
        )
        raise ImportError(msg) from exc
    return hp


def _require_lwa_healpix():
    try:
        from lwa_healpix import healpix_to_hips
    except ImportError as exc:  # pragma: no cover
        msg = (
            "lwa-healpix is required for HiPS export; "
            "install with: pip install 'lwa-catalog[analyze]' "
            "(or pip install /path/to/lwa-healpix)"
        )
        raise ImportError(msg) from exc
    return healpix_to_hips


def _point_healpix(
    ra: np.ndarray,
    dec: np.ndarray,
    amp: np.ndarray,
    *,
    nside: int,
    nest: bool,
) -> np.ndarray:
    """Deposit each source amplitude into a single HEALPix pixel."""
    hp = _require_healpy()
    out = np.zeros(hp.nside2npix(int(nside)), dtype=float)
    theta = np.deg2rad(90.0 - dec)
    phi = np.deg2rad(ra)
    pix = hp.ang2pix(int(nside), theta, phi, nest=bool(nest))
    np.add.at(out, pix, amp)
    return out


def _gaussian_healpix(
    ra: np.ndarray,
    dec: np.ndarray,
    amp: np.ndarray,
    maj_fwhm: np.ndarray,
    min_fwhm: np.ndarray,
    pa_deg: np.ndarray,
    *,
    nside: int,
    nest: bool,
    n_sigma: float = 5.0,
    min_fwhm_deg: float | None = None,
) -> np.ndarray:
    """Paint elliptical Gaussians (Peak amplitude, Maj/Min FWHM, PA) onto HEALPix.

    ``Maj`` / ``Min`` are FWHM in degrees (PyBDSF convention). ``PA`` is the
    position angle of the major axis in degrees, measured from North toward East.
    """
    hp = _require_healpy()
    nside_i = int(nside)
    out = np.zeros(hp.nside2npix(nside_i), dtype=float)
    pix_deg = float(hp.nside2resol(nside_i, arcmin=True) / 60.0)
    floor = float(min_fwhm_deg) if min_fwhm_deg is not None else pix_deg

    for i in range(len(ra)):
        peak = float(amp[i])
        if not np.isfinite(peak) or peak == 0.0:
            continue
        ra0 = float(ra[i])
        dec0 = float(dec[i])
        if not (np.isfinite(ra0) and np.isfinite(dec0)):
            continue

        maj = float(maj_fwhm[i]) if np.isfinite(maj_fwhm[i]) else floor
        minor = float(min_fwhm[i]) if np.isfinite(min_fwhm[i]) else maj
        maj = max(abs(maj), floor)
        minor = max(abs(minor), floor)
        if minor > maj:
            maj, minor = minor, maj
        pa = float(pa_deg[i]) if np.isfinite(pa_deg[i]) else 0.0

        sig_maj = maj * _FWHM_TO_SIGMA
        sig_min = minor * _FWHM_TO_SIGMA
        radius_deg = float(n_sigma) * sig_maj
        radius_deg = max(radius_deg, 2.0 * pix_deg)
        radius_rad = np.deg2rad(radius_deg)

        theta0 = np.deg2rad(90.0 - dec0)
        phi0 = np.deg2rad(ra0)
        vec = hp.ang2vec(theta0, phi0)
        pixs = hp.query_disc(nside_i, vec, radius_rad, nest=bool(nest))
        if pixs.size == 0:
            continue

        th, ph = hp.pix2ang(nside_i, pixs, nest=bool(nest))
        dec_p = 90.0 - np.rad2deg(th)
        ra_p = np.rad2deg(ph)
        # Local offsets (degrees): East, North
        cos_dec = np.cos(np.deg2rad(dec0))
        d_east = (ra_p - ra0) * cos_dec
        d_north = dec_p - dec0

        pa_rad = np.deg2rad(pa)
        sin_pa = np.sin(pa_rad)
        cos_pa = np.cos(pa_rad)
        # u along major axis, v along minor (PA from N toward E)
        u = d_east * sin_pa + d_north * cos_pa
        v = d_east * cos_pa - d_north * sin_pa
        val = peak * np.exp(-0.5 * ((u / sig_maj) ** 2 + (v / sig_min) ** 2))
        out[pixs] += val

    return out


def metacatalog_to_healpix(
    catalog: pd.DataFrame,
    *,
    nside: int = 64,
    weight_col: str | None = "Peak_flux",
    nest: bool = False,
    profile: str = "gaussian",
    maj_col: str = "Maj",
    min_col: str = "Min",
    pa_col: str = "PA",
    n_sigma: float = 5.0,
    min_fwhm_deg: float | None = None,
) -> np.ndarray:
    """Project metacatalog sources onto an equatorial HEALPix map.

    Default ``profile="gaussian"`` paints each source as an elliptical Gaussian
    with amplitude from *weight_col* (typically ``Peak_flux``), FWHM axes from
    ``Maj`` / ``Min`` (degrees), and major-axis PA from ``PA`` (degrees, N→E).
    Use ``profile="point"`` to deposit amplitude into a single pixel (legacy).

    Parameters
    ----------
    catalog
        Table with ``RA``, ``DEC`` in degrees; shape columns for Gaussians.
    nside
        HEALPix NSIDE.
    weight_col
        Amplitude column; ``None`` uses unit amplitude (counts for point mode).
    nest
        If True, use NESTED numbering; else RING.
    profile
        ``\"gaussian\"`` (default) or ``\"point\"``.
    maj_col, min_col, pa_col
        Gaussian FWHM / PA column names (ignored for ``point``).
    n_sigma
        Paint extent in units of major-axis σ.
    min_fwhm_deg
        Floor for Maj/Min; default is one HEALPix pixel.

    Returns
    -------
    ndarray
        Length ``12 * nside**2`` map (zeros where empty).
    """
    hp = _require_healpy()
    npix = hp.nside2npix(int(nside))
    if catalog is None or catalog.empty:
        return np.zeros(npix, dtype=float)
    if "RA" not in catalog.columns or "DEC" not in catalog.columns:
        msg = "catalog needs RA and DEC columns"
        raise ValueError(msg)

    profile_key = str(profile).lower()
    if profile_key not in {"gaussian", "point"}:
        msg = f"profile must be 'gaussian' or 'point', got {profile!r}"
        raise ValueError(msg)

    ra = pd.to_numeric(catalog["RA"], errors="coerce").to_numpy(dtype=float)
    dec = pd.to_numeric(catalog["DEC"], errors="coerce").to_numpy(dtype=float)
    if weight_col is None:
        amp = np.ones(len(catalog), dtype=float)
    else:
        if weight_col not in catalog.columns:
            msg = f"weight column {weight_col!r} not in catalog"
            raise ValueError(msg)
        amp = pd.to_numeric(catalog[weight_col], errors="coerce").to_numpy(dtype=float)

    ok = np.isfinite(ra) & np.isfinite(dec) & np.isfinite(amp)
    if not ok.any():
        return np.zeros(npix, dtype=float)
    ra = ra[ok]
    dec = dec[ok]
    amp = amp[ok]

    if profile_key == "point":
        return _point_healpix(ra, dec, amp, nside=nside, nest=nest)

    def _col_or_nan(name: str) -> np.ndarray:
        if name in catalog.columns:
            return pd.to_numeric(catalog[name], errors="coerce").to_numpy(dtype=float)[ok]
        return np.full(int(ok.sum()), np.nan, dtype=float)

    maj = _col_or_nan(maj_col)
    minor = _col_or_nan(min_col)
    pa = _col_or_nan(pa_col)
    return _gaussian_healpix(
        ra,
        dec,
        amp,
        maj,
        minor,
        pa,
        nside=nside,
        nest=nest,
        n_sigma=n_sigma,
        min_fwhm_deg=min_fwhm_deg,
    )


def write_healpix_hips(
    m: np.ndarray,
    output_directory: str | Path,
    *,
    nest: bool = False,
    coord_frame: str = "equatorial",
    threads: bool = True,
    cut_percentiles: tuple[float, float] | None = (1.0, 99.0),
    properties: dict[str, str] | None = None,
) -> Path:
    """Write a HEALPix map as a HiPS tile set via :func:`lwa_healpix.healpix_to_hips`.

    Catalog maps from :func:`metacatalog_to_healpix` use equatorial RA/Dec, so the
    default ``coord_frame`` is ``\"equatorial\"``.

    Parameters
    ----------
    m
        1-D HEALPix map.
    output_directory
        Directory for HiPS tiles, ``properties``, and Aladin Lite ``index.html``.
    nest
        If True, *m* uses NESTED ordering.
    coord_frame
        Coordinate frame of *m* (``\"equatorial\"``, ``\"galactic\"``, …).
    threads
        Multi-threaded reprojection (set ``False`` in tests).
    cut_percentiles, properties
        Forwarded to :func:`lwa_healpix.healpix_to_hips`.

    Returns
    -------
    Path
        Resolved HiPS output directory.
    """
    healpix_to_hips = _require_lwa_healpix()
    out = Path(output_directory)
    # reproject_to_hips creates the directory itself (exist_ok=False)
    if out.exists() and any(out.iterdir()):
        msg = f"HiPS output directory is not empty: {out}"
        raise FileExistsError(msg)
    healpix_to_hips(
        np.asarray(m, dtype=float),
        coord_frame=coord_frame,
        output_directory=out,
        nested=bool(nest),
        threads=bool(threads),
        cut_percentiles=cut_percentiles,
        properties=properties,
    )
    return out.resolve()


def metacatalog_to_hips(
    catalog: pd.DataFrame,
    output_directory: str | Path,
    *,
    nside: int = 64,
    weight_col: str | None = "Peak_flux",
    nest: bool = False,
    coord_frame: str = "equatorial",
    threads: bool = True,
    properties: dict[str, str] | None = None,
    profile: str = "gaussian",
    **healpix_kwargs,
) -> Path:
    """Project a metacatalog to HEALPix (default Gaussian shapes) and write HiPS."""
    m = metacatalog_to_healpix(
        catalog,
        nside=nside,
        weight_col=weight_col,
        nest=nest,
        profile=profile,
        **healpix_kwargs,
    )
    return write_healpix_hips(
        m,
        output_directory,
        nest=nest,
        coord_frame=coord_frame,
        threads=threads,
        properties=properties,
    )


def catalog_disc_mask(
    nside: int,
    nest: bool,
    sources: pd.DataFrame,
    *,
    radius_deg: float | None = None,
    bmaj_factor: float | None = None,
    bmaj_col: str = "BMAJ",
) -> np.ndarray:
    """Boolean invalid mask (``True`` = blank) from circular sky discs.

    Exactly one of *radius_deg* (fixed radius for every row) or *bmaj_factor*
    (per-row radius ``factor × BMAJ``) must be set.

    When *bmaj_factor* is used, rows with non-finite / non-positive ``BMAJ``
    fall back to the median finite ``BMAJ`` of the catalog; if none are
    finite, the HEALPix pixel scale is used. Radius is floored at one pixel.

    Parameters
    ----------
    nside, nest
        HEALPix resolution and nesting of the output mask.
    sources
        Catalog with ``RA`` / ``DEC`` (degrees); needs *bmaj_col* when using
        *bmaj_factor*.
    radius_deg
        Fixed disc radius in degrees (artifact zones).
    bmaj_factor
        Multiplier of per-row restoring-beam major axis (compact blank).
    bmaj_col
        Column holding FWHM major axis in degrees.

    Returns
    -------
    ndarray of bool
        Length ``12 * nside**2``; ``True`` where pixels fall inside any disc.
    """
    hp = _require_healpy()
    nside_i = int(nside)
    nest_b = bool(nest)
    npix = hp.nside2npix(nside_i)
    invalid = np.zeros(npix, dtype=bool)

    use_fixed = radius_deg is not None
    use_bmaj = bmaj_factor is not None
    if use_fixed == use_bmaj:
        msg = "pass exactly one of radius_deg= or bmaj_factor="
        raise ValueError(msg)

    if sources is None or sources.empty:
        return invalid
    if "RA" not in sources.columns or "DEC" not in sources.columns:
        msg = "sources need RA and DEC columns"
        raise ValueError(msg)

    ra = pd.to_numeric(sources["RA"], errors="coerce").to_numpy(dtype=float)
    dec = pd.to_numeric(sources["DEC"], errors="coerce").to_numpy(dtype=float)
    pix_deg = float(hp.nside2resol(nside_i, arcmin=True) / 60.0)

    if use_fixed:
        r_fixed = float(radius_deg)
        if not np.isfinite(r_fixed) or r_fixed <= 0.0:
            return invalid
        r_fixed = max(r_fixed, pix_deg)
        for i in range(len(sources)):
            if not (np.isfinite(ra[i]) and np.isfinite(dec[i])):
                continue
            vec = hp.ang2vec(np.deg2rad(90.0 - dec[i]), np.deg2rad(ra[i]))
            pix = hp.query_disc(nside_i, vec, np.deg2rad(r_fixed), nest=nest_b)
            invalid[pix] = True
        return invalid

    # Per-row BMAJ × factor
    factor = float(bmaj_factor)
    if not np.isfinite(factor) or factor <= 0.0:
        return invalid
    if bmaj_col in sources.columns:
        bmaj = pd.to_numeric(sources[bmaj_col], errors="coerce").to_numpy(dtype=float)
    else:
        bmaj = np.full(len(sources), np.nan, dtype=float)
    finite_bmaj = bmaj[np.isfinite(bmaj) & (bmaj > 0.0)]
    med_bmaj = float(np.median(finite_bmaj)) if finite_bmaj.size else pix_deg

    for i in range(len(sources)):
        if not (np.isfinite(ra[i]) and np.isfinite(dec[i])):
            continue
        r_row = float(bmaj[i]) if np.isfinite(bmaj[i]) and bmaj[i] > 0.0 else med_bmaj
        r_deg = max(r_row * factor, pix_deg)
        vec = hp.ang2vec(np.deg2rad(90.0 - dec[i]), np.deg2rad(ra[i]))
        pix = hp.query_disc(nside_i, vec, np.deg2rad(r_deg), nest=nest_b)
        invalid[pix] = True
    return invalid


def combine_invalid_masks(*masks: np.ndarray) -> np.ndarray:
    """Logical OR of boolean invalid masks (same length)."""
    if not masks:
        msg = "pass at least one mask"
        raise ValueError(msg)
    out = np.asarray(masks[0], dtype=bool).copy()
    for m in masks[1:]:
        arr = np.asarray(m, dtype=bool)
        if arr.shape != out.shape:
            msg = f"mask shape {arr.shape} != {out.shape}"
            raise ValueError(msg)
        out |= arr
    return out


def blank_healpix_map(
    m: np.ndarray,
    invalid: np.ndarray,
    *,
    fill: float = np.nan,
) -> np.ndarray:
    """Return a copy of *m* with *invalid* pixels set to *fill* (default NaN)."""
    out = np.asarray(m, dtype=float).copy()
    mask = np.asarray(invalid, dtype=bool)
    if mask.shape != out.shape:
        msg = f"invalid shape {mask.shape} != map shape {out.shape}"
        raise ValueError(msg)
    out[mask] = fill
    return out


def source_blank_mask(
    nside: int,
    nest: bool,
    sources: pd.DataFrame,
    *,
    peak_blank_jy: float = 2.0,
    blank_bmaj_factor: float = 1.0,
    artifact_peak_jy: float = 100.0,
    artifact_radius_deg: float = 5.0,
    peak_col: str = "Peak_flux",
    bmaj_col: str = "BMAJ",
) -> tuple[np.ndarray, dict[str, float | int]]:
    """Two-layer catalog blank: compact BMAJ discs + fixed artifact zones.

    **Compact layer** — discs of radius ``blank_bmaj_factor × BMAJ`` around
    sources with ``Peak_flux ≥ peak_blank_jy`` (experiment defaults 2 Jy /
    ``1×BMAJ``).

    **Artifact layer** — discs of radius ``artifact_radius_deg`` around
    sources with ``Peak_flux ≥ artifact_peak_jy`` (defaults 100 Jy / 5°).

    Layers are OR'd. Summary counts unique invalid pixels after the union
    (overlaps are not double-counted in ``n_invalid_*`` pixel fractions).

    Parameters
    ----------
    nside, nest
        Target HEALPix grid.
    sources
        Band-native catalog (typically LST-merged) with ``RA``, ``DEC``,
        *peak_col*, and *bmaj_col* for the compact layer.
    peak_blank_jy, blank_bmaj_factor
        Compact blank threshold and beam-radius factor.
    artifact_peak_jy, artifact_radius_deg
        Artifact-zone Peak cut and fixed radius (degrees).
    peak_col, bmaj_col
        Flux / beam column names.

    Returns
    -------
    invalid : ndarray of bool
        Combined blank mask (``True`` = blank).
    summary : dict
        Source counts, skipped rows, and fractional sky coverage per layer.
    """
    hp = _require_healpy()
    nside_i = int(nside)
    nest_b = bool(nest)
    npix = hp.nside2npix(nside_i)
    empty = np.zeros(npix, dtype=bool)
    summary: dict[str, float | int] = {
        "n_sources_total": 0 if sources is None else int(len(sources)),
        "n_compact": 0,
        "n_artifact": 0,
        "n_skipped_position": 0,
        "n_skipped_bmaj": 0,
        "frac_compact": 0.0,
        "frac_artifact": 0.0,
        "frac_combined": 0.0,
        "peak_blank_jy": float(peak_blank_jy),
        "blank_bmaj_factor": float(blank_bmaj_factor),
        "artifact_peak_jy": float(artifact_peak_jy),
        "artifact_radius_deg": float(artifact_radius_deg),
    }
    if sources is None or sources.empty:
        return empty, summary
    if peak_col not in sources.columns:
        msg = f"sources missing peak column {peak_col!r}"
        raise KeyError(msg)

    peak = pd.to_numeric(sources[peak_col], errors="coerce")
    ra = pd.to_numeric(sources["RA"], errors="coerce") if "RA" in sources.columns else None
    dec = pd.to_numeric(sources["DEC"], errors="coerce") if "DEC" in sources.columns else None
    if ra is None or dec is None:
        msg = "sources need RA and DEC columns"
        raise ValueError(msg)
    pos_ok = np.isfinite(ra.to_numpy(dtype=float)) & np.isfinite(dec.to_numpy(dtype=float))
    summary["n_skipped_position"] = int((~pos_ok).sum())

    compact_sel = sources.loc[pos_ok & (peak >= float(peak_blank_jy))].copy()
    artifact_sel = sources.loc[pos_ok & (peak >= float(artifact_peak_jy))].copy()
    summary["n_compact"] = int(len(compact_sel))
    summary["n_artifact"] = int(len(artifact_sel))

    if bmaj_col in compact_sel.columns and not compact_sel.empty:
        bmaj = pd.to_numeric(compact_sel[bmaj_col], errors="coerce")
        summary["n_skipped_bmaj"] = int((~np.isfinite(bmaj) | (bmaj <= 0)).sum())

    compact_invalid = (
        catalog_disc_mask(
            nside_i,
            nest_b,
            compact_sel,
            bmaj_factor=float(blank_bmaj_factor),
            bmaj_col=bmaj_col,
        )
        if not compact_sel.empty and float(blank_bmaj_factor) > 0.0
        else empty.copy()
    )
    artifact_invalid = (
        catalog_disc_mask(
            nside_i,
            nest_b,
            artifact_sel,
            radius_deg=float(artifact_radius_deg),
        )
        if not artifact_sel.empty and float(artifact_radius_deg) > 0.0
        else empty.copy()
    )
    combined = combine_invalid_masks(compact_invalid, artifact_invalid)
    summary["frac_compact"] = float(compact_invalid.mean())
    summary["frac_artifact"] = float(artifact_invalid.mean())
    summary["frac_combined"] = float(combined.mean())
    return combined, summary
