"""Stack Fermi-LAT gamma-ray intensity at flat- and steep-spectrum radio sources.

Question: do OVRO-LWA sources with a *flat* radio spectrum at both low
(``α_low``, LWA ≤ 85 MHz) and high (``α_high``, NVSS/RACS/VLASS) frequency —
the blazar-like population — sit on excess GeV emission compared with steeper
radio sources and with blank sky?

Pipeline (post-hoc, report-only — nothing is written onto the metacatalog):

1. :func:`build_alpha_table` — ``α_low`` / ``α_high`` power-law fits over
   **unconfused** bands (:func:`~lwa_catalog.analyze.equipartition.fit_powerlaw_cube`),
   78 MHz model flux, Galactic latitude.
2. :func:`select_gamma_stack_samples` — ``flat`` positives, a flux/latitude/Dec
   matched ``steep`` control, ``mixed`` (one flat, one steep index), uniform
   ``random`` blank sky matched in (|b|, Dec), and ``shifted`` (the flat
   positions displaced by a few degrees, which keeps their sky clustering).
3. :func:`fetch_fermi_map` — CDS Fermi-LAT HiPS tiles (counts / exposure,
   0.3–1, 1–3, 3–300 GeV) assembled once into a nested HEALPix map; no
   per-source network traffic.
4. :func:`measure_sources` — disc-minus-annulus photometry, radial profile and
   stacked image per sample.
5. :func:`stack_means`, :func:`compare_stacks`, :func:`null_z_scores`.

The HiPS pixel values are survey intensities in arbitrary units (SkyView
counts / exposure on a Cartesian projection, 2008–2012 data), so the stack
excess is meaningful only relative to the controls and the blank-sky scatter.
The Galactic plane and bright individual blazars dominate Fermi intensity
fluctuations: sources are restricted to ``|b| ≥ min_abs_b``, the background is
subtracted per source from a local annulus, and the median and a clipped mean are
reported next to the mean.
"""

from __future__ import annotations

import io
import math
import time
import urllib.error
import urllib.request
import warnings
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd

__all__ = [
    "FERMI_HIPS_URLS",
    "GammaStackConfig",
    "GammaStackResult",
    "build_alpha_table",
    "compare_stacks",
    "fetch_fermi_map",
    "measure_sources",
    "null_z_scores",
    "select_gamma_stack_samples",
    "shifted_positions",
    "stack_gamma",
    "stack_means",
    "summarize_gamma_stack",
    "tangent_plane_radec",
    "uniform_sky_positions",
]

#: HiPS base URLs (CDS/HEASARC Fermi intensity surveys, counts / exposure).
FERMI_HIPS_URLS: dict[str, str] = {
    "0.3-1GeV": "https://alasky.cds.unistra.fr/Fermi/300-1000MeV",
    "1-3GeV": "https://alasky.cds.unistra.fr/Fermi/1-3GeV",
    "3-300GeV": "https://alasky.cds.unistra.fr/Fermi/3-300GeV",
}
_TILE_WIDTH = 512
_TILE_BITS = 9


@dataclass(frozen=True)
class GammaStackConfig:
    """Selection, sampling and photometry settings for the gamma-ray stack."""

    # spectral indices (S ∝ ν^α)
    alpha_split: float = -0.3  # flat: every index in ``indices`` above, steep: all below
    # Which indices define flat/steep: ("low", "high") is the strict both-indices
    # definition; ("low",) or ("high",) relax it to one index (far larger samples).
    indices: tuple[str, ...] = ("low", "high")
    max_alpha_sigma: float | None = 1.0  # drop rows whose used index error exceeds this
    low_max_mhz: float = 85.0
    low_min_points: int = 3
    low_min_freq_ratio: float = 1.5
    high_bands: tuple[str, ...] = ("NVSS", "RACSlow2", "RACSmid", "RACShigh", "VLASS")
    high_min_points: int = 2
    high_min_freq_ratio: float = 1.3
    flux_kind: str = "total"
    flux_scale: str = "auto"
    flux_sys_frac: float = 0.10
    missing_err_frac: float = 0.20
    ref_mhz: float = 78.0
    # footprint and matching
    dec_min: float = -30.0
    min_abs_b: float = 15.0
    abs_b_edges: tuple[float, ...] = (15.0, 25.0, 40.0, 60.0, 90.0)
    dec_edges: tuple[float, ...] = (-90.0, -10.0, 20.0, 45.0, 90.0)
    n_flux_bins: int = 3
    control_ratio: float = 3.0
    random_ratio: float = 3.0
    shift_deg: tuple[float, float] = (3.0, 6.0)
    seed: int = 11
    # gamma-ray maps and photometry
    gamma_bands: tuple[str, ...] = ("1-3GeV", "3-300GeV")
    hips_order: int = 1  # nside = 2**(order + 9); order 1 → 1024 (0.057°)
    aperture_radii_deg: tuple[float, ...] = (0.2, 0.3, 0.5)
    primary_radius_deg: float = 0.3
    annulus_deg: tuple[float, float] = (1.5, 2.4)
    profile_edges_deg: tuple[float, ...] = (0.0, 0.1, 0.2, 0.3, 0.45, 0.6, 0.8, 1.0, 1.3)
    stamp_pix_deg: float = 0.05
    stamp_half_deg: float = 2.5
    chunk: int = 400
    # statistics
    n_boot: int = 400
    n_null: int = 2000
    clip_sigma: float = 5.0
    workers: int = 8

    def __post_init__(self) -> None:
        if self.primary_radius_deg not in self.aperture_radii_deg:
            msg = "primary_radius_deg must be one of aperture_radii_deg"
            raise ValueError(msg)
        if max(self.aperture_radii_deg) >= self.annulus_deg[0]:
            msg = "aperture radii must lie inside the background annulus"
            raise ValueError(msg)
        if self.annulus_deg[1] > self.stamp_half_deg:
            msg = "background annulus does not fit in the stamp"
            raise ValueError(msg)
        if max(self.profile_edges_deg) > self.annulus_deg[0]:
            msg = "profile edges must stay inside the background annulus"
            raise ValueError(msg)
        if not self.indices or any(i not in ("low", "high") for i in self.indices):
            msg = "indices must be a non-empty subset of ('low', 'high')"
            raise ValueError(msg)
        unknown = [b for b in self.gamma_bands if b not in FERMI_HIPS_URLS]
        if unknown:
            msg = f"unknown gamma band(s) {unknown}; choose from {sorted(FERMI_HIPS_URLS)}"
            raise ValueError(msg)
        if self.stamp_pix_deg <= 0 or self.stamp_half_deg <= 0:
            msg = "stamp_pix_deg and stamp_half_deg must be positive"
            raise ValueError(msg)


@dataclass
class GammaStackResult:
    """Tables from :func:`stack_gamma`."""

    samples: pd.DataFrame
    measurements: pd.DataFrame
    means: pd.DataFrame
    comparisons: pd.DataFrame
    null: pd.DataFrame
    profiles: pd.DataFrame
    images: dict[tuple[str, str], np.ndarray]
    summary: dict[str, float | int | str] = field(default_factory=dict)
    warnings: list[str] = field(default_factory=list)


# ---------------------------------------------------------------------------
# Fermi HiPS → nested HEALPix map
# ---------------------------------------------------------------------------
def _interleave(x: np.ndarray, y: np.ndarray) -> np.ndarray:
    out = np.zeros(x.shape, dtype=np.int64)
    for b in range(_TILE_BITS):
        out |= ((x >> b) & 1) << (2 * b)
        out |= ((y >> b) & 1) << (2 * b + 1)
    return out


def _tile_pixel_index() -> np.ndarray:
    """Nested index (within a tile) of every ``[row, col]`` pixel of a HiPS FITS tile.

    Orientation (``x = 511 − row``, ``y = col``) was verified against
    ``hips2fits`` cutouts of the same survey (correlation 0.986).
    """
    row, col = np.mgrid[:_TILE_WIDTH, :_TILE_WIDTH]
    return _interleave((_TILE_WIDTH - 1 - row).astype(np.int64), col.astype(np.int64))


def _fetch_tile(url: str, path: Path, *, timeout: float, retries: int) -> np.ndarray | None:
    from astropy.io import fits

    if path.is_file():
        return np.load(path)
    last: Exception | None = None
    for k in range(retries):
        try:
            with urllib.request.urlopen(url, timeout=timeout) as resp:
                payload = resp.read()
            with warnings.catch_warnings():  # some tiles lack the final FITS block padding
                warnings.simplefilter("ignore")
                with fits.open(io.BytesIO(payload), ignore_missing_end=True) as hdul:
                    data = np.asarray(hdul[0].data, dtype="float32")
            if data.shape != (_TILE_WIDTH, _TILE_WIDTH):
                msg = f"unexpected tile shape {data.shape} from {url}"
                raise ValueError(msg)  # noqa: TRY301
            path.parent.mkdir(parents=True, exist_ok=True)
            np.save(path, data)
            return data
        except urllib.error.HTTPError as exc:
            if exc.code == 404:  # an empty tile is simply absent from the HiPS
                return None
            last = exc
        except Exception as exc:  # noqa: BLE001 — network / FITS errors all mean "retry"
            last = exc
        time.sleep(1.5 * (k + 1))
    msg = f"failed to fetch {url}: {last}"
    raise RuntimeError(msg)


def fetch_fermi_map(
    band: str,
    cache_dir: Path | str,
    *,
    order: int = 1,
    workers: int = 8,
    timeout: float = 120.0,
    retries: int = 4,
) -> np.ndarray:
    """All-sky Fermi-LAT intensity as a **nested** HEALPix map (``float32``).

    Downloads the ``Norder{order}`` HiPS FITS tiles (48 tiles of ~1 MB at the
    default order 1), caches them under *cache_dir*, and writes the assembled
    map next to them. ``nside = 2**(order + 9)``. Absent tiles are NaN.
    """
    if band not in FERMI_HIPS_URLS:
        msg = f"unknown gamma band {band!r}; choose from {sorted(FERMI_HIPS_URLS)}"
        raise ValueError(msg)
    nside = 2 ** (int(order) + _TILE_BITS)
    root = Path(cache_dir) / "fermi" / band
    map_path = root / f"map_order{order}_nside{nside}.npy"
    if map_path.is_file():
        return np.load(map_path)
    n_tiles = 12 * 4 ** int(order)
    base = FERMI_HIPS_URLS[band]
    idx = _tile_pixel_index()
    npix_tile = _TILE_WIDTH * _TILE_WIDTH

    def one(k: int) -> tuple[int, np.ndarray | None]:
        url = f"{base}/Norder{order}/Dir{(k // 10000) * 10000}/Npix{k}.fits"
        return k, _fetch_tile(
            url, root / f"Norder{order}" / f"Npix{k}.npy", timeout=timeout, retries=retries
        )

    full = np.full(n_tiles * npix_tile, np.nan, dtype="float32")
    with ThreadPoolExecutor(max_workers=workers) as ex:
        for k, tile in ex.map(one, range(n_tiles)):
            if tile is not None:
                full[k * npix_tile + idx] = tile
    map_path.parent.mkdir(parents=True, exist_ok=True)
    np.save(map_path, full)
    return full


# ---------------------------------------------------------------------------
# Geometry
# ---------------------------------------------------------------------------
def tangent_plane_radec(
    ra0_deg: np.ndarray, dec0_deg: np.ndarray, dx_deg: np.ndarray, dy_deg: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    """Inverse gnomonic projection: ``(ra, dec)`` of tangent-plane offsets (degrees).

    ``dx`` is east, ``dy`` north. Broadcasts ``(m, 1)`` tangent points against
    ``(1, p)`` offsets and returns ``(m, p)`` arrays.
    """
    ra0 = np.deg2rad(np.asarray(ra0_deg, dtype=float))[:, None]
    dec0 = np.deg2rad(np.asarray(dec0_deg, dtype=float))[:, None]
    xi = np.deg2rad(np.asarray(dx_deg, dtype=float))[None, :]
    eta = np.deg2rad(np.asarray(dy_deg, dtype=float))[None, :]
    rho = np.hypot(xi, eta)
    c = np.arctan(rho)
    sin_c, cos_c = np.sin(c), np.cos(c)
    with np.errstate(invalid="ignore", divide="ignore"):
        ratio = np.where(rho > 0, eta * sin_c * np.cos(dec0) / rho, 0.0)
    dec = np.arcsin(np.clip(cos_c * np.sin(dec0) + ratio, -1.0, 1.0))
    ra = ra0 + np.arctan2(xi * sin_c, rho * np.cos(dec0) * cos_c - eta * np.sin(dec0) * sin_c)
    return np.rad2deg(ra) % 360.0, np.rad2deg(dec)


def uniform_sky_positions(
    n: int, rng: np.random.Generator, *, dec_min: float = -90.0
) -> tuple[np.ndarray, np.ndarray]:
    """*n* positions uniform on the sphere above declination *dec_min*."""
    z_min = math.sin(math.radians(dec_min))
    z = rng.uniform(z_min, 1.0, n)
    return rng.uniform(0.0, 360.0, n), np.rad2deg(np.arcsin(z))


def shifted_positions(
    ra_deg: np.ndarray,
    dec_deg: np.ndarray,
    rng: np.random.Generator,
    *,
    min_deg: float,
    max_deg: float,
) -> tuple[np.ndarray, np.ndarray]:
    """Displace each position by a random great-circle offset in ``[min_deg, max_deg]``."""
    ra = np.deg2rad(np.asarray(ra_deg, dtype=float))
    dec = np.deg2rad(np.asarray(dec_deg, dtype=float))
    d = np.deg2rad(rng.uniform(min_deg, max_deg, ra.size))
    pa = rng.uniform(0.0, 2.0 * np.pi, ra.size)
    dec2 = np.arcsin(np.sin(dec) * np.cos(d) + np.cos(dec) * np.sin(d) * np.cos(pa))
    ra2 = ra + np.arctan2(
        np.sin(pa) * np.sin(d) * np.cos(dec), np.cos(d) - np.sin(dec) * np.sin(dec2)
    )
    return np.rad2deg(ra2) % 360.0, np.rad2deg(dec2)


def _galactic_b(ra_deg: np.ndarray, dec_deg: np.ndarray) -> np.ndarray:
    from astropy.coordinates import SkyCoord

    return SkyCoord(np.asarray(ra_deg) * 1.0, np.asarray(dec_deg) * 1.0, unit="deg").galactic.b.deg


# ---------------------------------------------------------------------------
# Radio spectral indices
# ---------------------------------------------------------------------------
def build_alpha_table(spec: pd.DataFrame, config: GammaStackConfig | None = None) -> pd.DataFrame:
    """Per-row ``alpha_low`` / ``alpha_high`` and the 78 MHz model flux.

    Both indices are weighted log–log slopes over **unconfused** bands only
    (:func:`~lwa_catalog.analyze.equipartition.fit_powerlaw_cube`): ``alpha_low``
    over the LWA subbands up to ``low_max_mhz`` and ``alpha_high`` over the
    ``high_bands`` surveys that exist in *spec*. Returned columns: ``meta_id``,
    ``RA``, ``DEC``, ``b``, ``alpha_low`` (+ ``_err``, ``n_low``), ``alpha_high``
    (+ ``_err``, ``n_high``) and ``S_ref`` (Jy, power-law model at ``ref_mhz``).
    """
    from lwa_catalog.analyze.cluster_spectral import (
        build_band_cube,
        resolve_flux_cube_context,
    )
    from lwa_catalog.analyze.equipartition import fit_powerlaw_cube

    cfg = config or GammaStackConfig()
    surveys = tuple(b for b in cfg.high_bands if f"n_confused_{b}" in spec.columns)
    ctx = resolve_flux_cube_context(
        spec,
        flux_kind=cfg.flux_kind,
        qa_surveys=surveys,
        stored_fit_surveys=(),
        flux_scale=cfg.flux_scale,
    )
    flux, sigma, state, _ = build_band_cube(
        spec,
        context=ctx,
        flux_sys_frac=cfg.flux_sys_frac,
        missing_err_frac=cfg.missing_err_frac,
    )
    bands = np.array(ctx.all_bands)
    nu = np.asarray(ctx.nu_mhz)
    low_mask = np.isin(bands, ctx.lwa_bands) & (nu <= cfg.low_max_mhz)
    high_mask = np.isin(bands, surveys)
    low = fit_powerlaw_cube(
        flux,
        sigma,
        state,
        context=ctx,
        band_mask=low_mask,
        nu_ref_mhz=cfg.ref_mhz,
        min_points=cfg.low_min_points,
        min_freq_ratio=cfg.low_min_freq_ratio,
    )
    if high_mask.any():
        high = fit_powerlaw_cube(
            flux,
            sigma,
            state,
            context=ctx,
            band_mask=high_mask,
            nu_ref_mhz=cfg.ref_mhz,
            min_points=cfg.high_min_points,
            min_freq_ratio=cfg.high_min_freq_ratio,
        )
    else:
        high = pd.DataFrame({"alpha": np.nan, "alpha_err": np.nan, "n": 0}, index=range(len(spec)))
    ra = spec["RA"].to_numpy(float)
    dec = spec["DEC"].to_numpy(float)
    return pd.DataFrame(
        {
            "meta_id": spec["meta_id"].to_numpy(),
            "RA": ra,
            "DEC": dec,
            "b": _galactic_b(ra, dec),
            "alpha_low": low["alpha"].to_numpy(),
            "alpha_low_err": low["alpha_err"].to_numpy(),
            "n_low": low["n"].to_numpy(),
            "alpha_high": high["alpha"].to_numpy(),
            "alpha_high_err": high["alpha_err"].to_numpy(),
            "n_high": high["n"].to_numpy(),
            "S_ref": np.exp(low["ln_s_ref"].to_numpy()),
        }
    )


# ---------------------------------------------------------------------------
# Sample selection
# ---------------------------------------------------------------------------
def _stratum_keys(
    abs_b: np.ndarray,
    dec: np.ndarray,
    cfg: GammaStackConfig,
    s_ref: np.ndarray | None = None,
    s_edges: np.ndarray | None = None,
) -> np.ndarray:
    ib = np.clip(np.digitize(abs_b, cfg.abs_b_edges[1:-1]), 0, len(cfg.abs_b_edges) - 2)
    idec = np.clip(np.digitize(dec, cfg.dec_edges[1:-1]), 0, len(cfg.dec_edges) - 2)
    key = ib * 100 + idec
    if s_ref is not None and s_edges is not None:
        isf = np.clip(np.digitize(s_ref, s_edges[1:-1]), 0, len(s_edges) - 2)
        key = key * 100 + isf
    return key


def _draw_matched(
    pool_keys: np.ndarray,
    target_keys: np.ndarray,
    ratio: float,
    rng: np.random.Generator,
) -> tuple[np.ndarray, np.ndarray]:
    """Indices into the pool and weights so the pool reproduces the target strata.

    Per stratum, ``min(pool, ratio × target)`` pool members are drawn without
    replacement and weighted ``n_target / n_drawn``, so the weighted stratum mix
    equals the target's. Strata absent from the pool are dropped (the target
    count that could not be matched is reported by the caller).
    """
    picks: list[np.ndarray] = []
    weights: list[np.ndarray] = []
    for key in np.unique(target_keys):
        n_t = int((target_keys == key).sum())
        members = np.flatnonzero(pool_keys == key)
        if members.size == 0:
            continue
        n_d = min(members.size, max(1, int(round(ratio * n_t))))
        chosen = rng.choice(members, size=n_d, replace=False)
        picks.append(chosen)
        weights.append(np.full(n_d, n_t / n_d))
    if not picks:
        return np.array([], dtype=int), np.array([], dtype=float)
    return np.concatenate(picks), np.concatenate(weights)


def select_gamma_stack_samples(
    table: pd.DataFrame, config: GammaStackConfig | None = None
) -> tuple[pd.DataFrame, dict[str, float | int]]:
    """Stack samples as one long table plus a dict of selection counts.

    Samples: ``flat`` (every index in ``config.indices`` above ``alpha_split``;
    by default both ``α_low`` and ``α_high``), ``steep`` (all below;
    strata-matched control, weights), ``mixed`` (some above, some below; only
    with two indices), ``random`` (uniform blank sky matched in (|b|, Dec)) and
    ``shifted`` (the flat positions displaced by ``shift_deg``). Columns:
    ``sample``, ``meta_id`` (``-1`` for synthetic positions), ``RA``, ``DEC``,
    ``weight``, ``S_ref``, ``alpha_low``, ``alpha_high``, ``b``.
    """
    cfg = config or GammaStackConfig()
    rng = np.random.default_rng(cfg.seed)
    t = table.copy()
    ok = np.isfinite(t["S_ref"])
    for ix in cfg.indices:
        ok &= np.isfinite(t[f"alpha_{ix}"])
        if cfg.max_alpha_sigma is not None:
            ok &= t[f"alpha_{ix}_err"] <= cfg.max_alpha_sigma
    ok &= (t["DEC"] >= cfg.dec_min) & (t["b"].abs() >= cfg.min_abs_b)
    pool = t.loc[ok].reset_index(drop=True)
    split = cfg.alpha_split
    above = np.ones(len(pool), dtype=bool)
    below = np.ones(len(pool), dtype=bool)
    for ix in cfg.indices:
        above &= (pool[f"alpha_{ix}"] > split).to_numpy()
        below &= (pool[f"alpha_{ix}"] < split).to_numpy()
    flat_m = pd.Series(above)
    steep_m = pd.Series(below)
    mixed_m = ~flat_m & ~steep_m if len(cfg.indices) > 1 else pd.Series(False, index=flat_m.index)
    counts: dict[str, float | int] = {
        "n_table": len(t),
        "n_eligible": len(pool),
        "n_flat": int(flat_m.sum()),
        "n_steep_pool": int(steep_m.sum()),
        "n_mixed_pool": int(mixed_m.sum()),
    }
    flat = pool.loc[flat_m].reset_index(drop=True)
    if flat.empty:
        msg = "no flat-spectrum sources pass the selection"
        raise ValueError(msg)
    steep = pool.loc[steep_m].reset_index(drop=True)
    mixed = pool.loc[mixed_m].reset_index(drop=True)

    cols = ["meta_id", "RA", "DEC", "S_ref", "alpha_low", "alpha_high", "b"]
    frames = [flat[cols].assign(sample="flat", weight=1.0)]

    s_edges = np.quantile(np.log10(flat["S_ref"]), np.linspace(0, 1, cfg.n_flux_bins + 1))
    s_edges[0], s_edges[-1] = -np.inf, np.inf
    flat_keys = _stratum_keys(
        flat["b"].abs().to_numpy(), flat["DEC"].to_numpy(), cfg, np.log10(flat["S_ref"]), s_edges
    )
    if len(steep):
        steep_keys = _stratum_keys(
            steep["b"].abs().to_numpy(),
            steep["DEC"].to_numpy(),
            cfg,
            np.log10(steep["S_ref"]),
            s_edges,
        )
        pick, w = _draw_matched(steep_keys, flat_keys, cfg.control_ratio, rng)
        counts["n_steep"] = int(pick.size)
        counts["steep_weight_sum"] = float(w.sum())
        frames.append(steep.iloc[pick][cols].assign(sample="steep", weight=w))
    if len(mixed):
        frames.append(mixed[cols].assign(sample="mixed", weight=1.0))
        counts["n_mixed"] = len(mixed)

    # blank sky matched on (|b|, Dec) only (radio flux is meaningless for random positions)
    flat_bd = _stratum_keys(flat["b"].abs().to_numpy(), flat["DEC"].to_numpy(), cfg)
    n_cand = int(40 * cfg.random_ratio * len(flat)) + 2000
    ra_c, dec_c = uniform_sky_positions(n_cand, rng, dec_min=cfg.dec_min)
    b_c = _galactic_b(ra_c, dec_c)
    keep = np.abs(b_c) >= cfg.min_abs_b
    ra_c, dec_c, b_c = ra_c[keep], dec_c[keep], b_c[keep]
    cand_keys = _stratum_keys(np.abs(b_c), dec_c, cfg)
    pick, w = _draw_matched(cand_keys, flat_bd, cfg.random_ratio, rng)
    counts["n_random"] = int(pick.size)
    frames.append(
        pd.DataFrame(
            {
                "meta_id": -1,
                "RA": ra_c[pick],
                "DEC": dec_c[pick],
                "S_ref": np.nan,
                "alpha_low": np.nan,
                "alpha_high": np.nan,
                "b": b_c[pick],
                "sample": "random",
                "weight": w,
            }
        )
    )

    ra_s, dec_s = shifted_positions(
        flat["RA"].to_numpy(),
        flat["DEC"].to_numpy(),
        rng,
        min_deg=cfg.shift_deg[0],
        max_deg=cfg.shift_deg[1],
    )
    frames.append(
        pd.DataFrame(
            {
                "meta_id": -1,
                "RA": ra_s,
                "DEC": dec_s,
                "S_ref": flat["S_ref"].to_numpy(),
                "alpha_low": np.nan,
                "alpha_high": np.nan,
                "b": _galactic_b(ra_s, dec_s),
                "sample": "shifted",
                "weight": 1.0,
            }
        )
    )
    counts["n_shifted"] = len(flat)
    return pd.concat(frames, ignore_index=True), counts


# ---------------------------------------------------------------------------
# Photometry
# ---------------------------------------------------------------------------
def _stamp_grid(cfg: GammaStackConfig) -> tuple[np.ndarray, np.ndarray, np.ndarray, int]:
    n = int(round(2.0 * cfg.stamp_half_deg / cfg.stamp_pix_deg)) + 1
    off = (np.arange(n) - (n - 1) / 2.0) * cfg.stamp_pix_deg
    dy, dx = np.meshgrid(off, off, indexing="ij")
    return dx.ravel(), dy.ravel(), np.hypot(dx, dy).ravel(), n


def measure_sources(
    gamma_map: np.ndarray,
    ra_deg: np.ndarray,
    dec_deg: np.ndarray,
    weights: np.ndarray,
    config: GammaStackConfig | None = None,
) -> tuple[pd.DataFrame, np.ndarray, np.ndarray]:
    """Disc-minus-annulus excess per source, profile per source, weighted stacked image.

    *gamma_map* is a nested HEALPix map. Each source gets a north-aligned
    tangent-plane stamp (``stamp_pix_deg`` pixels, ±``stamp_half_deg``),
    bilinearly interpolated; the local background is the **median** of the
    ``annulus_deg`` ring. Returns ``(table, profile, image_sum)``:

    - ``table``: ``exc_{r}`` (disc mean − background, one column per aperture
      radius), ``bkg`` and ``n_disc``;
    - ``profile``: ``(n_sources, n_bins)`` ring means minus background;
    - ``image_sum``: Σ wᵢ (stampᵢ − bkgᵢ) as an ``(n, n)`` image (divide by Σ w).
    """
    import healpy as hp

    cfg = config or GammaStackConfig()
    ra = np.asarray(ra_deg, dtype=float)
    dec = np.asarray(dec_deg, dtype=float)
    w_all = np.asarray(weights, dtype=float)
    dx, dy, rr, npix_side = _stamp_grid(cfg)
    ann = (rr >= cfg.annulus_deg[0]) & (rr < cfg.annulus_deg[1])
    discs = {r: rr < r for r in cfg.aperture_radii_deg}
    edges = np.asarray(cfg.profile_edges_deg)
    rings = [(rr >= lo) & (rr < hi) for lo, hi in zip(edges[:-1], edges[1:], strict=True)]
    n = ra.size
    out = {f"exc_{r:g}": np.full(n, np.nan) for r in cfg.aperture_radii_deg}
    bkg = np.full(n, np.nan)
    n_disc = np.zeros(n, dtype=int)
    profile = np.full((n, len(rings)), np.nan)
    image = np.zeros(dx.size)
    for lo in range(0, n, cfg.chunk):
        sl = slice(lo, min(lo + cfg.chunk, n))
        ra_s, dec_s = tangent_plane_radec(ra[sl], dec[sl], dx, dy)
        vals = hp.get_interp_val(
            gamma_map, np.deg2rad(90.0 - dec_s), np.deg2rad(ra_s), nest=True
        ).astype(float)
        vals[~np.isfinite(vals) | (vals < -1e20)] = np.nan
        b = np.nanmedian(vals[:, ann], axis=1)
        sub = vals - b[:, None]
        bkg[sl] = b
        for r, mask in discs.items():
            out[f"exc_{r:g}"][sl] = np.nanmean(sub[:, mask], axis=1)
        n_disc[sl] = int(discs[cfg.primary_radius_deg].sum())
        for j, mask in enumerate(rings):
            profile[sl, j] = np.nanmean(sub[:, mask], axis=1)
        w = w_all[sl][:, None]
        image += np.nansum(np.where(np.isfinite(sub), sub, 0.0) * w, axis=0)
    table = pd.DataFrame({**out, "bkg": bkg, "n_disc": n_disc})
    return table, profile, image.reshape(npix_side, npix_side)


# ---------------------------------------------------------------------------
# Statistics
# ---------------------------------------------------------------------------
def _weighted_mean(v: np.ndarray, w: np.ndarray) -> float:
    return float(np.sum(v * w) / np.sum(w))


def _weighted_median(v: np.ndarray, w: np.ndarray) -> float:
    order = np.argsort(v)
    cw = np.cumsum(w[order])
    return float(v[order][np.searchsorted(cw, 0.5 * cw[-1])])


def stack_means(
    values: np.ndarray,
    weights: np.ndarray,
    *,
    n_boot: int = 400,
    clip_sigma: float = 5.0,
    seed: int = 0,
) -> dict[str, float]:
    """Weighted mean, bootstrap error, median and a ``clip_sigma``-clipped mean.

    The clipped mean drops sources more than ``clip_sigma`` robust (MAD) widths
    from the median, so a handful of individually bright γ-ray sources cannot
    carry the stack on their own; ``frac_clipped`` reports how many were dropped.
    """
    v = np.asarray(values, dtype=float)
    w = np.asarray(weights, dtype=float)
    ok = np.isfinite(v) & np.isfinite(w) & (w > 0)
    v, w = v[ok], w[ok]
    n = v.size
    if n == 0:
        return dict.fromkeys(
            (
                "n",
                "n_eff",
                "mean",
                "mean_err",
                "median",
                "median_err",
                "clipped_mean",
                "clipped_err",
                "frac_clipped",
            ),
            np.nan,
        ) | {"n": 0.0}
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, n, (n_boot, n))
    bw, bv = w[idx], v[idx]
    boot_mean = (bv * bw).sum(axis=1) / bw.sum(axis=1)
    boot_med = np.array([_weighted_median(bv[i], bw[i]) for i in range(min(n_boot, 200))])
    med = _weighted_median(v, w)
    mad = 1.4826 * _weighted_median(np.abs(v - med), w)
    keep = np.abs(v - med) <= clip_sigma * mad if mad > 0 else np.ones(n, dtype=bool)
    ck, cw = v[keep], w[keep]
    cidx = rng.integers(0, ck.size, (n_boot, ck.size))
    boot_clip = (ck[cidx] * cw[cidx]).sum(axis=1) / cw[cidx].sum(axis=1)
    return {
        "n": float(n),
        "n_eff": float(w.sum() ** 2 / np.sum(w**2)),
        "mean": _weighted_mean(v, w),
        "mean_err": float(boot_mean.std(ddof=1)),
        "median": med,
        "median_err": float(boot_med.std(ddof=1)),
        "clipped_mean": _weighted_mean(ck, cw),
        "clipped_err": float(boot_clip.std(ddof=1)),
        "frac_clipped": float(1.0 - keep.mean()),
    }


def compare_stacks(
    a: np.ndarray,
    wa: np.ndarray,
    b: np.ndarray,
    wb: np.ndarray,
    *,
    n_boot: int = 400,
    seed: int = 0,
) -> dict[str, float]:
    """Difference of weighted means (``a − b``) with an independent-bootstrap error."""
    sa = stack_means(a, wa, n_boot=n_boot, seed=seed)
    sb = stack_means(b, wb, n_boot=n_boot, seed=seed + 1)
    diff = sa["mean"] - sb["mean"]
    err = math.hypot(sa["mean_err"], sb["mean_err"])
    return {
        "diff": diff,
        "err": err,
        "z": diff / err if err > 0 else float("nan"),
        "diff_clipped": sa["clipped_mean"] - sb["clipped_mean"],
        "err_clipped": math.hypot(sa["clipped_err"], sb["clipped_err"]),
    }


def null_z_scores(
    values: np.ndarray,
    weights: np.ndarray,
    blank_values: np.ndarray,
    blank_weights: np.ndarray,
    *,
    n_null: int = 2000,
    seed: int = 0,
) -> dict[str, float]:
    """Significance of a stack against equal-size subsets of the blank-sky sample.

    ``n_null`` subsets of ``len(values)`` blank positions are drawn (probability
    ∝ weight, with replacement); *z* is the stack mean over the scatter of those
    subset means and *p* the fraction of blank subsets with a mean at least as
    large (one-sided, floored at ``1/(n_null+1)``). ``z_median`` / ``p_median``
    repeat the test on the median, which a few bright γ-ray blazars cannot
    carry: a mean-only excess with a null median points at individual sources
    rather than a population-wide signal.
    """
    v = np.asarray(values, dtype=float)
    w = np.asarray(weights, dtype=float)
    ok = np.isfinite(v) & (w > 0)
    mean = _weighted_mean(v[ok], w[ok])
    bv = np.asarray(blank_values, dtype=float)
    bw = np.asarray(blank_weights, dtype=float)
    bok = np.isfinite(bv) & (bw > 0)
    bv, bw = bv[bok], bw[bok]
    rng = np.random.default_rng(seed)
    draws = rng.choice(bv.size, size=(n_null, int(ok.sum())), p=bw / bw.sum())
    null_means = bv[draws].mean(axis=1)
    scatter = float(null_means.std(ddof=1))
    median = _weighted_median(v[ok], w[ok])
    null_medians = np.median(bv[draws], axis=1)
    med_scatter = float(null_medians.std(ddof=1))
    return {
        "median": median,
        "null_median": float(null_medians.mean()),
        "z_median": (median - float(null_medians.mean())) / med_scatter
        if med_scatter > 0
        else float("nan"),
        "p_median": float((1 + np.sum(null_medians >= median)) / (n_null + 1)),
        "mean": mean,
        "null_mean": float(null_means.mean()),
        "null_sigma": scatter,
        "z": (mean - float(null_means.mean())) / scatter if scatter > 0 else float("nan"),
        "p": float((1 + np.sum(null_means >= mean)) / (n_null + 1)),
    }


def stack_gamma(
    samples: pd.DataFrame,
    cache_dir: Path | str,
    config: GammaStackConfig | None = None,
    *,
    maps: dict[str, np.ndarray] | None = None,
    verbose: bool = True,
) -> GammaStackResult:
    """Measure every sample on every gamma band and build the comparison tables."""
    cfg = config or GammaStackConfig()
    warns: list[str] = []
    gamma_maps = dict(maps or {})
    for band in cfg.gamma_bands:
        if band not in gamma_maps:
            if verbose:
                print(f"fetching Fermi {band} (order {cfg.hips_order}) ...", flush=True)
            gamma_maps[band] = fetch_fermi_map(
                band, cache_dir, order=cfg.hips_order, workers=cfg.workers
            )
    meas = samples.reset_index(drop=True).copy()
    profiles: list[pd.DataFrame] = []
    images: dict[tuple[str, str], np.ndarray] = {}
    edges = np.asarray(cfg.profile_edges_deg)
    centers = 0.5 * (edges[:-1] + edges[1:])
    for band in cfg.gamma_bands:
        for name in samples["sample"].unique():
            rows = np.flatnonzero((meas["sample"] == name).to_numpy())
            if verbose:
                print(f"  {band:9s} {name:8s} n={rows.size}", flush=True)
            tab, prof, img = measure_sources(
                gamma_maps[band],
                meas["RA"].to_numpy()[rows],
                meas["DEC"].to_numpy()[rows],
                meas["weight"].to_numpy()[rows],
                cfg,
            )
            for col in tab.columns:
                meas.loc[rows, f"{col}_{band}"] = tab[col].to_numpy()
            w = meas["weight"].to_numpy()[rows]
            ok = np.isfinite(prof).all(axis=1)
            wm = (prof[ok] * w[ok, None]).sum(axis=0) / w[ok].sum()
            err = np.sqrt((w[ok, None] ** 2 * (prof[ok] - wm) ** 2).sum(axis=0)) / w[ok].sum()
            profiles.append(
                pd.DataFrame(
                    {"band": band, "sample": name, "r_deg": centers, "mean": wm, "err": err}
                )
            )
            images[(band, name)] = img / w.sum()

    primary = f"exc_{cfg.primary_radius_deg:g}"
    mean_rows, cmp_rows, null_rows = [], [], []
    for band in cfg.gamma_bands:
        for r in cfg.aperture_radii_deg:
            col = f"exc_{r:g}_{band}"
            per = {
                s: (g[col].to_numpy(), g["weight"].to_numpy()) for s, g in meas.groupby("sample")
            }
            for s, (v, w) in per.items():
                mean_rows.append(
                    {
                        "band": band,
                        "radius_deg": r,
                        "sample": s,
                        **stack_means(
                            v, w, n_boot=cfg.n_boot, clip_sigma=cfg.clip_sigma, seed=cfg.seed
                        ),
                    }
                )
            if "flat" not in per:
                continue
            for other in per:
                if other == "flat":
                    continue
                cmp_rows.append(
                    {
                        "band": band,
                        "radius_deg": r,
                        "versus": other,
                        **compare_stacks(
                            *per["flat"], *per[other], n_boot=cfg.n_boot, seed=cfg.seed
                        ),
                    }
                )
            if "random" in per:
                for s in per:
                    if s == "random":
                        continue
                    null_rows.append(
                        {
                            "band": band,
                            "radius_deg": r,
                            "sample": s,
                            **null_z_scores(
                                *per[s], *per["random"], n_null=cfg.n_null, seed=cfg.seed
                            ),
                        }
                    )
    means = pd.DataFrame(mean_rows)
    comparisons = pd.DataFrame(cmp_rows)
    null = pd.DataFrame(null_rows)
    result = GammaStackResult(
        samples=samples.reset_index(drop=True),
        measurements=meas,
        means=means,
        comparisons=comparisons,
        null=null,
        profiles=pd.concat(profiles, ignore_index=True),
        images=images,
        warnings=warns,
    )
    result.summary = {
        "primary_column": primary,
        "n_flat": int((samples["sample"] == "flat").sum()),
    }
    return result


def summarize_gamma_stack(result: GammaStackResult, config: GammaStackConfig | None = None) -> str:
    """One-screen text summary of the primary-aperture stacks."""
    cfg = config or GammaStackConfig()
    r = cfg.primary_radius_deg
    lines = [
        f"Gamma-ray stack at flat-spectrum radio sources (aperture {r:g}°, local annulus "
        f"{cfg.annulus_deg[0]:g}–{cfg.annulus_deg[1]:g}°)"
    ]
    for band in cfg.gamma_bands:
        m = result.means[(result.means["band"] == band) & (result.means["radius_deg"] == r)]
        lines.append(f"  [{band}]")
        for row in m.itertuples():
            lines.append(
                f"    {row.sample:8s} n={int(row.n):6d}  mean={row.mean:+.4f} ± {row.mean_err:.4f}"
                f"  median={row.median:+.4f}  clipped={row.clipped_mean:+.4f}"
            )
        c = result.comparisons[
            (result.comparisons["band"] == band) & (result.comparisons["radius_deg"] == r)
        ]
        for row in c.itertuples():
            lines.append(
                f"    flat − {row.versus:8s} = {row.diff:+.4f} ± {row.err:.4f}  (z={row.z:+.1f})"
            )
        nl = result.null[
            (result.null["band"] == band)
            & (result.null["radius_deg"] == r)
            & (result.null["sample"] == "flat")
        ]
        for row in nl.itertuples():
            lines.append(
                f"    vs blank sky: mean z={row.z:+.1f} (p={row.p:.3g});"
                f" median z={row.z_median:+.1f} (p={row.p_median:.3g})"
            )
    for w in result.warnings:
        lines.append(f"  warning: {w}")
    return "\n".join(lines)
