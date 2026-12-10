"""Synthetic tests for ``lwa_catalog.analyze.hess_overlay`` (no network, no /fast/claw)."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest
from astropy.io import fits
from astropy.table import Table
from astropy.wcs import WCS

from lwa_catalog.analyze.hess_overlay import (
    HGPS_CATALOG_FILE,
    HgpsOverlayConfig,
    HgpsStripConfig,
    HgpsTargetConfig,
    build_hgps_cutout,
    build_hgps_strip,
    fetch_hgps_products,
    galactic_strip_header,
    hgps_lwa_stats,
    hgps_peak_significance,
    load_hgps_catalog,
    load_hgps_map,
    plot_hgps_strip,
    select_hgps_targets,
    summarize_hgps_targets,
)

L0, B0 = 30.0, 0.0
PIX = 0.02


def _car_wcs(nx: int = 800, ny: int = 500) -> WCS:
    w = WCS(naxis=2)
    w.wcs.ctype = ["GLON-CAR", "GLAT-CAR"]
    w.wcs.crval = [L0, B0]
    w.wcs.crpix = [(nx + 1) / 2, (ny + 1) / 2]
    w.wcs.cdelt = [-PIX, PIX]
    return w


def _blob_map(peak: float = 10.0, sigma_deg: float = 0.15, dl: float = 0.0, db: float = 0.0):
    """Galactic CAR map with one Gaussian blob at (L0 + dl, B0 + db) on a quiet floor."""
    nx, ny = 800, 500
    w = _car_wcs(nx, ny)
    yy, xx = np.mgrid[0:ny, 0:nx]
    ll, bb = w.wcs_pix2world(xx, yy, 0)
    ll = (ll - L0 + 180.0) % 360.0 - 180.0 + L0
    r2 = ((ll - (L0 + dl)) * np.cos(np.deg2rad(bb))) ** 2 + (bb - (B0 + db)) ** 2
    rng = np.random.default_rng(0)
    data = peak * np.exp(-0.5 * r2 / sigma_deg**2) + rng.normal(0.0, 0.05, (ny, nx))
    return data, w


def _radec_of(l_deg: float, b_deg: float) -> tuple[float, float]:
    from astropy.coordinates import SkyCoord

    c = SkyCoord(l_deg, b_deg, unit="deg", frame="galactic").icrs
    return float(c.ra.deg), float(c.dec.deg)


def _write_catalog(path, rows):
    n = len(rows)
    tab = Table(
        {
            "Source_Name": [r["name"] for r in rows],
            "Source_Class": [r.get("cls", "Unid") for r in rows],
            "Identified_Object": [r.get("ident", "") for r in rows],
            "RAJ2000": [r["ra"] for r in rows],
            "DEJ2000": [r["dec"] for r in rows],
            "GLON": [r["glon"] for r in rows],
            "GLAT": [r["glat"] for r in rows],
            "Spatial_Model": [r.get("model", "Gaussian") for r in rows],
            "Components": [r.get("comp", "") for r in rows],
            "Size": np.array([r.get("size", np.nan) for r in rows], dtype=np.float32),
            "Size_UL": np.array([r.get("size_ul", np.nan) for r in rows], dtype=np.float32),
            "R70": np.array([r.get("r70", np.nan) for r in rows], dtype=np.float32),
            "Sqrt_TS": np.array([r.get("ts", np.nan) for r in rows], dtype=np.float32),
            "Flux_Map": np.array([r.get("flux", 1e-12) for r in rows], dtype=np.float32),
            # Multi-dimensional flux-point array that breaks ``to_pandas()``.
            "Flux_Points_Energy": np.zeros((n, 3), dtype=np.float32),
        }
    )
    hdul = fits.HDUList([fits.PrimaryHDU(), fits.table_to_hdu(tab)])
    hdul[1].name = "HGPS_SOURCES"
    hdul.writeto(path)


def _catalog_rows():
    return [
        {
            "name": "HESS J0001+000",
            "ra": 10.0,
            "dec": 5.0,
            "glon": 190.0,
            "glat": 0.0,
            "size": 0.3,
            "ts": 20.0,
            "r70": 0.4,
            "comp": "A, B",
        },
        {
            "name": "HESS J0002+000",
            "ra": 20.0,
            "dec": -40.0,
            "glon": 10.0,
            "glat": 0.0,
            "size": 0.3,
            "ts": 30.0,
        },
        {
            "name": "HESS J0003+000",
            "ra": 30.0,
            "dec": 0.0,
            "glon": 20.0,
            "glat": 0.0,
            "size_ul": 0.05,
            "ts": 40.0,
        },
        {
            "name": "HESS J0004+000",
            "ra": 40.0,
            "dec": 0.0,
            "glon": 30.0,
            "glat": 0.0,
            "size": 0.4,
            "ts": 4.0,
        },
        {
            "name": "HESS J0005+000",
            "cls": "SNR",
            "ra": 50.0,
            "dec": 0.0,
            "glon": 40.0,
            "glat": 0.0,
            "size": 0.4,
        },
    ]


def test_config_validation():
    with pytest.raises(ValueError, match="map_kind"):
        HgpsOverlayConfig(map_kind="bogus")
    with pytest.raises(ValueError, match="resolution_deg"):
        HgpsOverlayConfig(resolution_deg=0.3)
    with pytest.raises(ValueError, match="levels_mode"):
        HgpsOverlayConfig(levels_mode="mad")
    with pytest.raises(ValueError, match="levels_peak_frac"):
        HgpsOverlayConfig(levels_peak_frac=(0.5, 1.2))
    with pytest.raises(ValueError, match="fov_deg"):
        HgpsOverlayConfig(fov_deg=0.0)


def test_load_hgps_catalog_drops_array_columns_and_wraps_longitude(tmp_path):
    path = tmp_path / HGPS_CATALOG_FILE.replace(".gz", "")
    _write_catalog(path, _catalog_rows())
    cat = load_hgps_catalog(path)
    assert list(cat["name"]) == [f"HESS J000{i}+000" for i in range(1, 6)]
    assert cat.loc[0, "glon"] == pytest.approx(-170.0)  # 190° wrapped
    assert list(cat["resolved"]) == [True, True, False, True, True]
    assert cat.loc[0, "n_components"] == 2
    assert cat.loc[1, "n_components"] == 0
    assert np.isnan(cat.loc[4, "sqrt_ts"])
    assert "Flux_Points_Energy" not in cat.columns


def test_fetch_hgps_products_uses_cache_without_network(tmp_path, monkeypatch):
    def boom(*a, **k):  # pragma: no cover - must not be called
        raise AssertionError("network used")

    monkeypatch.setattr("urllib.request.urlopen", boom)
    for name in (HGPS_CATALOG_FILE, "hgps_map_flux_0.1deg_v1.fits.gz"):
        (tmp_path / name).write_bytes(b"x")
    got = fetch_hgps_products(tmp_path, ("flux",))
    assert got["flux"].name == "hgps_map_flux_0.1deg_v1.fits.gz"
    assert got["catalog"].name == HGPS_CATALOG_FILE
    with pytest.raises(ValueError, match="unknown HGPS map kind"):
        fetch_hgps_products(tmp_path, ("nope",))


def test_load_hgps_map_roundtrip(tmp_path):
    data, wcs = _blob_map()
    path = tmp_path / "m.fits"
    fits.PrimaryHDU(data.astype(np.float32), header=wcs.to_header()).writeto(path)
    back, bwcs = load_hgps_map(path)
    assert back.shape == data.shape
    assert bwcs.wcs.ctype[0] == "GLON-CAR"


def test_cutout_recovers_peak_position_and_levels():
    data, wcs = _blob_map(peak=10.0, dl=0.1, db=0.05)
    ra, dec = _radec_of(L0, B0)
    cfg = HgpsOverlayConfig(fov_deg=1.5, smooth_fwhm_deg=0.1, levels_mode="peak")
    g = build_hgps_cutout(data, wcs, ra, dec, cfg)
    assert g.wcs.wcs.ctype[0] == "RA---TAN"
    exp_ra, exp_dec = _radec_of(L0 + 0.1, B0 + 0.05)
    sep = np.hypot((g.peak_ra_deg - exp_ra) * np.cos(np.deg2rad(dec)), g.peak_dec_deg - exp_dec)
    assert sep < 0.05
    assert len(g.levels) == len(g.level_labels) == 4
    assert np.all(np.diff(g.levels) > 0)
    assert g.level_labels[0] == "25% of peak"
    assert g.levels[-1] == pytest.approx(g.background + 0.9 * (g.peak - g.background))
    assert g.legend_label == "H.E.S.S."
    assert "flux" in g.hips


def test_smoothing_lowers_peak_and_zero_smoothing_keeps_it():
    data, wcs = _blob_map(peak=10.0, sigma_deg=0.05)
    ra, dec = _radec_of(L0, B0)
    raw = build_hgps_cutout(data, wcs, ra, dec, HgpsOverlayConfig(smooth_fwhm_deg=0.0))
    smooth = build_hgps_cutout(data, wcs, ra, dec, HgpsOverlayConfig(smooth_fwhm_deg=0.3))
    assert raw.peak > smooth.peak
    assert raw.peak == pytest.approx(10.0, rel=0.15)


def test_sigma_mode_labels_and_unreachable_levels_warn():
    data, wcs = _blob_map(peak=10.0)
    ra, dec = _radec_of(L0, B0)
    g = build_hgps_cutout(
        data,
        wcs,
        ra,
        dec,
        HgpsOverlayConfig(levels_mode="sigma", levels_sigma=(3.0, 1e6), smooth_fwhm_deg=0.1),
    )
    assert g.level_labels == ("3σ",)
    assert len(g.levels) == 1
    flat = np.zeros_like(data)
    g2 = build_hgps_cutout(flat, wcs, ra, dec, HgpsOverlayConfig(levels_mode="sigma"))
    assert len(g2.levels) == 0
    assert any("no contour level" in w for w in g2.warnings)


def test_peak_search_ignores_brighter_neighbour():
    data, wcs = _blob_map(peak=5.0)
    far, _ = _blob_map(peak=50.0, dl=0.6)
    ra, dec = _radec_of(L0, B0)
    cfg = HgpsOverlayConfig(fov_deg=2.0, peak_search_deg=0.3, smooth_fwhm_deg=0.1)
    g = build_hgps_cutout(np.maximum(data, far), wcs, ra, dec, cfg)
    assert g.peak < 10.0  # the 50-unit neighbour is outside the search radius


def test_cutout_outside_survey_raises():
    data, wcs = _blob_map()
    ra, dec = _radec_of(L0 + 120.0, 0.0)
    with pytest.raises(ValueError, match="outside the survey"):
        build_hgps_cutout(data, wcs, ra, dec)


def test_peak_significance_inside_radius():
    data, wcs = _blob_map(peak=8.0)
    ra, dec = _radec_of(L0, B0)
    assert hgps_peak_significance(data, wcs, ra, dec, 0.3) == pytest.approx(8.0, rel=0.1)
    ra2, dec2 = _radec_of(L0 + 1.5, B0)
    assert hgps_peak_significance(data, wcs, ra2, dec2, 0.2) < 1.0


def test_select_targets_gates_and_ordering():
    cat = pd.DataFrame(
        {
            "name": ["good", "small", "south", "weak", "shell", "faint_radio", "blank"],
            "size_deg": [0.3, 0.05, 0.3, 0.3, 0.4, 0.3, 0.3],
            "sqrt_ts": [20.0, 30.0, 25.0, 4.0, np.nan, 40.0, 15.0],
            "dec": [0.0, 0.0, -40.0, 0.0, 0.0, 0.0, 0.0],
        }
    )
    stats = pd.DataFrame(
        {
            "lwa_snr": [9.0, 9.0, 9.0, 9.0, 9.0, 1.0, 9.0],
            "lwa_finite": [1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 0.2],
        }
    )
    cfg = HgpsTargetConfig()
    tab = select_hgps_targets(cat, stats, cfg).set_index("name")
    assert set(tab.index[tab["suitable"]]) == {"good", "shell"}  # shell has no TS: allowed
    assert tab.loc["small", "fail"] == "unresolved"
    assert tab.loc["south", "fail"] == "south"
    assert tab.loc["weak", "fail"] == "low_ts"
    assert tab.loc["faint_radio", "fail"] == "lwa_faint"
    assert tab.loc["blank", "fail"] == "lwa_blank"
    assert tab["suitable"].iloc[:2].all()  # suitable sources sorted first
    strict = select_hgps_targets(cat, stats, HgpsTargetConfig(allow_unfitted=False))
    assert "shell" not in set(strict.loc[strict["suitable"], "name"])
    nostats = select_hgps_targets(cat, None, cfg).set_index("name")
    assert nostats.loc["faint_radio", "suitable"]
    text = summarize_hgps_targets(select_hgps_targets(cat, stats, cfg), cfg)
    assert "HGPS sources: 7" in text
    assert "suitable (all gates): 2" in text


def test_lwa_stats_on_synthetic_healpix_map():
    hp = pytest.importorskip("healpy")
    nside = 128
    npix = hp.nside2npix(nside)
    ra0, dec0 = 40.0, 20.0
    vec = hp.ang2vec(ra0, dec0, lonlat=True)
    ipix = np.arange(npix)
    v = np.array(hp.pix2vec(nside, ipix, nest=True)).T
    sep = np.degrees(np.arccos(np.clip(v @ vec, -1, 1)))
    rng = np.random.default_rng(1)
    skymap = rng.normal(0.0, 0.1, npix) + 5.0 * np.exp(-0.5 * (sep / 1.0) ** 2)
    cat = pd.DataFrame(
        {"name": ["on"], "ra": [ra0], "dec": [dec0], "size_deg": [1.0], "sqrt_ts": [20.0]}
    )
    st = hgps_lwa_stats(cat, skymap, None, nside=nside, nested=True)
    assert st.loc[0, "lwa_peak"] > 2.0
    assert st.loc[0, "lwa_snr"] > 10.0
    assert st.loc[0, "lwa_finite"] == pytest.approx(1.0)
    off = pd.DataFrame(
        {"name": ["off"], "ra": [ra0 + 90.0], "dec": [dec0], "size_deg": [1.0], "sqrt_ts": [20.0]}
    )
    assert hgps_lwa_stats(off, skymap, None, nside=nside, nested=True).loc[0, "lwa_snr"] < 8.0


def test_strip_config_validation():
    with pytest.raises(ValueError, match="l_span"):
        HgpsStripConfig(l_span=60.0)
    with pytest.raises(ValueError, match="levels_mode"):
        HgpsStripConfig(levels_mode="sigma")
    with pytest.raises(ValueError, match="levels_abs"):
        HgpsStripConfig(levels_mode="absolute")
    with pytest.raises(ValueError, match="map_kind"):
        HgpsStripConfig(map_kind="x")


def test_strip_header_is_galactic_car_longitude_to_the_left():
    cfg = HgpsStripConfig(l_center=25.0, l_span=8.0, b_half=1.5)
    hdr = galactic_strip_header(cfg)
    assert hdr["CTYPE1"] == "GLON-CAR"
    assert hdr["CDELT1"] < 0 < hdr["CDELT2"]
    assert hdr["NAXIS1"] % 2 == 1
    assert hdr["NAXIS1"] * PIX >= 8.0
    assert hdr["NAXIS2"] * PIX >= 3.0
    wcs = WCS(hdr, naxis=2)
    l0, b0 = wcs.wcs_pix2world((hdr["NAXIS1"] - 1) / 2, (hdr["NAXIS2"] - 1) / 2, 0)
    assert float(l0) == pytest.approx(25.0)
    assert float(b0) == pytest.approx(0.0)


def test_build_strip_locates_peak_and_levels():
    data, wcs = _blob_map(peak=10.0, dl=1.0, db=0.2)
    cfg = HgpsStripConfig(l_center=L0, l_span=6.0, b_half=1.5, smooth_fwhm_deg=0.1)
    st = build_hgps_strip(data, wcs, cfg)
    assert st.smoothed.shape == (int(galactic_strip_header(cfg)["NAXIS2"]),) + (
        int(galactic_strip_header(cfg)["NAXIS1"]),
    )
    assert st.peak_l_deg == pytest.approx(L0 + 1.0, abs=0.1)
    assert st.peak_b_deg == pytest.approx(0.2, abs=0.1)
    assert len(st.levels) == len(st.level_labels) == 4
    assert st.levels[-1] == pytest.approx(0.8 * st.peak)
    absolute = build_hgps_strip(
        data,
        wcs,
        HgpsStripConfig(
            l_center=L0, l_span=6.0, levels_mode="absolute", levels_abs=(2.0, 5.0, 1e3)
        ),
    )
    assert list(absolute.level_labels) == ["2", "5"]
    with pytest.raises(ValueError, match="outside the survey"):
        build_hgps_strip(data, wcs, HgpsStripConfig(l_center=L0 + 120.0))


def test_plot_strip_runs_headless_and_checks_grid():
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    data, wcs = _blob_map(peak=10.0)
    cfg = HgpsStripConfig(l_center=L0, l_span=6.0, b_half=1.5)
    st = build_hgps_strip(data, wcs, cfg)
    hdr = galactic_strip_header(cfg)
    radio = fits.PrimaryHDU(np.random.default_rng(2).normal(0, 1, st.smoothed.shape), header=hdr)
    cat = pd.DataFrame(
        {
            "name": ["HESS J0001+000"],
            "glon": [L0],
            "glat": [0.0],
            "size_deg": [0.2],
            "sqrt_ts": [20.0],
        }
    )
    fig, axes = plot_hgps_strip(radio, st, cat, beam_fwhm_deg=0.12)
    assert len(axes) == 2
    plt.close(fig)
    fig1, axes1 = plot_hgps_strip(radio, st, show_tev_panel=False)
    assert len(axes1) == 1
    plt.close(fig1)
    with pytest.raises(ValueError, match="same grid"):
        plot_hgps_strip(fits.PrimaryHDU(np.zeros((5, 5)), header=hdr), st)
