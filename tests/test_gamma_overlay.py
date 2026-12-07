"""Tests for the radio + gamma-ray contour overlay helpers (no network)."""

from __future__ import annotations

import numpy as np
import pytest
from astropy.io import fits

import lwa_catalog.analyze  # noqa: F401  (import order: avoids analyze<->viz cycle)
from lwa_catalog.analyze import gamma_overlay as go
from lwa_catalog.analyze.gamma_overlay import (
    GammaOverlayConfig,
    build_gamma_cutout,
    gamma_contour_levels,
    gamma_overlay_summary,
    smooth_image,
)
from lwa_catalog.analyze.healpix_cutout import tan_cutout_header


def _blob(npix: int = 101, amp: float = 10.0, sigma_pix: float = 4.0, noise: float = 0.2):
    rng = np.random.default_rng(0)
    y, x = np.mgrid[:npix, :npix]
    c = (npix - 1) / 2.0
    img = amp * np.exp(-((x - c) ** 2 + (y - c) ** 2) / (2 * sigma_pix**2))
    return img + rng.normal(0.0, noise, img.shape)


def test_config_validation() -> None:
    with pytest.raises(ValueError, match="fov_deg"):
        GammaOverlayConfig(fov_deg=0.0)
    with pytest.raises(ValueError, match="npix"):
        GammaOverlayConfig(npix=4)
    with pytest.raises(ValueError, match="smooth_fwhm_deg"):
        GammaOverlayConfig(smooth_fwhm_deg=-1.0)
    with pytest.raises(ValueError, match="levels_sigma"):
        GammaOverlayConfig(levels_sigma=())
    assert GammaOverlayConfig(fov_deg=4.0, npix=400).pixscale_deg == pytest.approx(0.01)


def test_smooth_image_conserves_flux_and_width() -> None:
    img = np.zeros((101, 101))
    img[50, 50] = 1.0
    out = smooth_image(img, fwhm_deg=0.2, pixscale_deg=0.02)  # sigma = 10 / 2.355 pix
    assert out.sum() == pytest.approx(1.0, rel=1e-3)
    sigma_pix = 0.2 / (2 * np.sqrt(2 * np.log(2))) / 0.02
    profile = out[50]
    k = 4
    assert profile[50 + k] / profile[50] == pytest.approx(
        np.exp(-0.5 * (k / sigma_pix) ** 2), rel=1e-3
    )
    assert np.array_equal(smooth_image(img, 0.0, 0.02), img)


def test_smooth_image_nan_aware() -> None:
    img = np.ones((40, 40))
    img[:, :10] = np.nan
    out = smooth_image(img, fwhm_deg=0.1, pixscale_deg=0.02)
    assert np.isnan(out[:, :10]).all()
    # Normalising by valid kernel mass keeps the plateau flat up to the NaN edge.
    assert np.nanmax(np.abs(out - 1.0)) < 1e-9


def test_contour_levels_use_median_and_mad() -> None:
    rng = np.random.default_rng(1)
    img = rng.normal(5.0, 2.0, (200, 200))
    levels, bkg, sigma = gamma_contour_levels(img, (1.0, 3.0))
    assert bkg == pytest.approx(5.0, abs=0.05)
    assert sigma == pytest.approx(2.0, rel=0.05)
    assert levels == pytest.approx([bkg + sigma, bkg + 3 * sigma])
    # Levels above the map maximum are dropped; all-NaN input is empty.
    assert gamma_contour_levels(img, (1.0, 100.0))[0].size == 1
    empty, b, s = gamma_contour_levels(np.full((4, 4), np.nan), (3.0,))
    assert empty.size == 0 and np.isnan(b) and np.isnan(s)


def test_build_gamma_cutout_locates_peak(monkeypatch: pytest.MonkeyPatch) -> None:
    cfg = GammaOverlayConfig(fov_deg=2.0, npix=101, smooth_fwhm_deg=0.1)
    header = tan_cutout_header(120.0, 30.0, size_deg=2.0, pixscale_deg=cfg.pixscale_deg)
    calls = []

    def fake_fetch(ra, dec, config, *, cache_dir=None):
        calls.append((ra, dec, config.hips))
        return _blob(npix=int(header["NAXIS1"])), header

    monkeypatch.setattr(go, "fetch_gamma_cutout", fake_fetch)
    cut = build_gamma_cutout(120.0, 30.0, cfg)
    assert calls == [(120.0, 30.0, cfg.hips)]
    assert cut.levels.size >= 1 and cut.peak > cut.background
    summ = gamma_overlay_summary(cut, ra_deg=120.0, dec_deg=30.0)
    assert summ["peak_offset_deg"] < 0.05
    assert summ["peak_snr"] > 10
    assert summ["n_levels"] == cut.levels.size


def test_build_gamma_cutout_flat_map_warns(monkeypatch: pytest.MonkeyPatch) -> None:
    cfg = GammaOverlayConfig(fov_deg=2.0, npix=64, smooth_fwhm_deg=0.0)
    header = tan_cutout_header(10.0, 10.0, size_deg=2.0, pixscale_deg=cfg.pixscale_deg)
    flat = np.ones((int(header["NAXIS2"]), int(header["NAXIS1"])))
    monkeypatch.setattr(go, "fetch_gamma_cutout", lambda *a, **k: (flat, header))
    cut = build_gamma_cutout(10.0, 10.0, cfg)
    assert cut.levels.size == 0 and cut.warnings

    nan = np.full_like(flat, np.nan)
    monkeypatch.setattr(go, "fetch_gamma_cutout", lambda *a, **k: (nan, header))
    with pytest.raises(ValueError, match="no finite pixels"):
        build_gamma_cutout(10.0, 10.0, cfg)


def test_fetch_gamma_cutout_cache_roundtrip(tmp_path) -> None:
    cfg = GammaOverlayConfig(fov_deg=1.0, npix=32)
    header = tan_cutout_header(5.0, 6.0, size_deg=1.0, pixscale_deg=cfg.pixscale_deg)
    data = np.arange(32 * 32, dtype="float32").reshape(32, 32)
    path = go._cache_file(tmp_path, cfg.hips, 5.0, 6.0, cfg)
    path.parent.mkdir(parents=True)
    fits.PrimaryHDU(data=data, header=header).writeto(path)
    out, hdr = go.fetch_gamma_cutout(5.0, 6.0, cfg, cache_dir=tmp_path)  # no network needed
    assert np.array_equal(out, data) and hdr["CRVAL1"] == 5.0


def test_plot_overlay_runs_headless(monkeypatch: pytest.MonkeyPatch) -> None:
    mpl = pytest.importorskip("matplotlib")
    mpl.use("Agg")
    import matplotlib.pyplot as plt

    cfg = GammaOverlayConfig(fov_deg=2.0, npix=101, smooth_fwhm_deg=0.1)
    header = tan_cutout_header(120.0, 30.0, size_deg=2.0, pixscale_deg=cfg.pixscale_deg)
    monkeypatch.setattr(
        go, "fetch_gamma_cutout", lambda *a, **k: (_blob(int(header["NAXIS1"])), header)
    )
    cut = build_gamma_cutout(120.0, 30.0, cfg)
    radio_hdr = tan_cutout_header(120.0, 30.0, size_deg=2.0, pixscale_deg=0.03)
    n = int(radio_hdr["NAXIS1"])
    radio = fits.PrimaryHDU(data=_blob(n, noise=0.05), header=radio_hdr)
    fig, ax = go.plot_radio_gamma_overlay(
        radio,
        cut,
        ra_deg=120.0,
        dec_deg=30.0,
        tev_radius_deg=0.2,
        lwa_ellipses=[(120.0, 30.0, 0.2, 0.1, 30.0)],
        beam=(0.1, 0.08, 90.0),
    )
    # The autoscaler must not be stretched by the gamma-ray pixel grid.
    assert ax.get_xlim() == pytest.approx((-0.5, n - 0.5))
    fig2, _ = go.plot_gamma_panel(cut, ra_deg=120.0, dec_deg=30.0)
    plt.close(fig)
    plt.close(fig2)
