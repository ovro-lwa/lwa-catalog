"""Tests for the Fermi-LAT stack at flat-spectrum radio sources (no network)."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

import lwa_catalog.analyze  # noqa: F401  (import order: avoids analyze<->viz cycle)
from lwa_catalog.analyze import gammastack as gs
from lwa_catalog.analyze.gammastack import (
    GammaStackConfig,
    compare_stacks,
    measure_sources,
    null_z_scores,
    select_gamma_stack_samples,
    shifted_positions,
    stack_means,
    tangent_plane_radec,
    uniform_sky_positions,
)

hp = pytest.importorskip("healpy")


def _cfg(**kw) -> GammaStackConfig:
    base = {
        "stamp_pix_deg": 0.25,
        "stamp_half_deg": 5.0,
        "aperture_radii_deg": (0.5, 1.0),
        "primary_radius_deg": 1.0,
        "annulus_deg": (2.5, 4.5),
        "profile_edges_deg": (0.0, 0.5, 1.0, 2.0),
        "n_boot": 100,
        "n_null": 300,
        "chunk": 50,
    }
    base.update(kw)
    return GammaStackConfig(**base)


def _blob_map(nside: int, ra: float, dec: float, amp: float, fwhm: float, bkg: float = 0.0):
    vec = hp.ang2vec(np.deg2rad(90.0 - dec), np.deg2rad(ra))
    pix = np.array(hp.pix2vec(nside, np.arange(12 * nside**2), nest=True)).T
    sep = np.arccos(np.clip(pix @ vec, -1.0, 1.0))
    sig = np.deg2rad(fwhm) / 2.3548
    return (bkg + amp * np.exp(-0.5 * (sep / sig) ** 2)).astype("float32")


def test_config_validation() -> None:
    with pytest.raises(ValueError, match="primary_radius_deg"):
        GammaStackConfig(primary_radius_deg=0.31)
    with pytest.raises(ValueError, match="inside the background annulus"):
        GammaStackConfig(aperture_radii_deg=(0.3, 1.6), primary_radius_deg=0.3)
    with pytest.raises(ValueError, match="does not fit"):
        GammaStackConfig(annulus_deg=(1.5, 3.0), stamp_half_deg=2.5)
    with pytest.raises(ValueError, match="unknown gamma band"):
        GammaStackConfig(gamma_bands=("nope",))


def test_tile_pixel_index_is_a_permutation_with_zcurve_structure() -> None:
    idx = gs._tile_pixel_index()
    assert idx.shape == (512, 512)
    assert np.array_equal(np.sort(idx.ravel()), np.arange(512 * 512))
    # Moving one column changes y (odd bits); moving up one row changes x (even bits).
    assert idx[511, 0] == 0 and idx[511, 1] == 2 and idx[510, 0] == 1


def test_tangent_plane_radec_identity_and_offsets() -> None:
    ra, dec = tangent_plane_radec(
        np.array([120.0]), np.array([30.0]), np.array([0.0, 1.0, 0.0]), np.array([0.0, 0.0, 1.0])
    )
    assert ra[0, 0] == pytest.approx(120.0) and dec[0, 0] == pytest.approx(30.0)
    assert dec[0, 2] == pytest.approx(31.0, abs=2e-3)  # north offset
    assert ra[0, 1] > 120.0  # east offset
    from astropy.coordinates import SkyCoord

    sep = SkyCoord(ra[0], dec[0], unit="deg").separation(SkyCoord(120.0, 30.0, unit="deg"))
    assert sep.deg[1] == pytest.approx(1.0, abs=2e-3)
    # Poles are finite.
    rp, dp = tangent_plane_radec(
        np.array([10.0]), np.array([89.9]), np.array([0.5]), np.array([0.5])
    )
    assert np.isfinite(rp).all() and np.isfinite(dp).all()


def test_uniform_and_shifted_positions() -> None:
    rng = np.random.default_rng(0)
    ra, dec = uniform_sky_positions(20000, rng, dec_min=-30.0)
    assert dec.min() >= -30.0 and 0 <= ra.min() and ra.max() < 360
    assert 0.3 < np.mean(dec < 0) < 0.5  # area-uniform: south of equator is the minority
    ra2, dec2 = shifted_positions(ra[:500], dec[:500], rng, min_deg=3.0, max_deg=6.0)
    from astropy.coordinates import SkyCoord

    sep = SkyCoord(ra[:500], dec[:500], unit="deg").separation(SkyCoord(ra2, dec2, unit="deg"))
    assert sep.deg.min() >= 3.0 - 1e-6 and sep.deg.max() <= 6.0 + 1e-6


def test_measure_sources_recovers_blob_and_zero_background() -> None:
    nside = 64
    ra0, dec0 = 150.0, 20.0
    gmap = _blob_map(nside, ra0, dec0, amp=2.0, fwhm=1.5, bkg=5.0)
    cfg = _cfg()
    ra = np.array([ra0, ra0 + 30.0, ra0 - 30.0])
    dec = np.array([dec0, dec0 + 20.0, dec0 - 25.0])
    tab, prof, img = measure_sources(gmap, ra, dec, np.ones(3), cfg)
    # On the blob: positive; the constant background of 5 is removed elsewhere.
    assert tab["exc_1"].iloc[0] > 0.5
    assert np.abs(tab["exc_1"].iloc[1:]).max() < 1e-3
    assert tab["bkg"].iloc[1] == pytest.approx(5.0, abs=1e-3)
    assert prof.shape == (3, 3) and prof[0, 0] > prof[0, 1] > prof[0, 2]
    assert img.shape == (41, 41)
    pk = np.unravel_index(np.argmax(img), img.shape)
    assert abs(pk[0] - 20) <= 2 and abs(pk[1] - 20) <= 2
    # Weighted image: sum of weights × per-source stamps.
    _, _, img2 = measure_sources(gmap, ra, dec, np.array([2.0, 0.0, 0.0]), cfg)
    assert img2[20, 20] == pytest.approx(2.0 * img[20, 20], rel=1e-3)


def test_stack_means_weights_clipping_and_empty() -> None:
    rng = np.random.default_rng(3)
    v = np.r_[rng.normal(0.0, 1.0, 500), 1000.0]  # one huge outlier
    out = stack_means(v, np.ones(v.size), n_boot=200)
    assert out["mean"] > 1.0  # dragged by the outlier
    assert abs(out["clipped_mean"]) < 0.2 and out["frac_clipped"] > 0
    assert abs(out["median"]) < 0.2 and out["mean_err"] > 0 and out["n"] == 501
    w = stack_means(np.array([1.0, 3.0]), np.array([3.0, 1.0]), n_boot=50)
    assert w["mean"] == pytest.approx(1.5)
    assert w["n_eff"] == pytest.approx(16.0 / 10.0)
    empty = stack_means(np.array([np.nan]), np.array([1.0]))
    assert empty["n"] == 0 and np.isnan(empty["mean"])


def test_compare_and_null_scores_detect_signal() -> None:
    rng = np.random.default_rng(5)
    blank = rng.normal(0.0, 1.0, 5000)
    signal = rng.normal(0.3, 1.0, 400)
    c = compare_stacks(signal, np.ones(400), blank[:2000], np.ones(2000), n_boot=200)
    assert c["diff"] == pytest.approx(0.3, abs=0.12) and c["z"] > 2
    nz = null_z_scores(signal, np.ones(400), blank, np.ones(blank.size), n_null=500)
    assert nz["z"] > 3 and nz["p"] < 0.01
    noise = null_z_scores(
        rng.normal(0, 1, 400), np.ones(400), blank, np.ones(blank.size), n_null=500
    )
    assert abs(noise["z"]) < 3.5


def _table(n: int = 3000, seed: int = 0) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    ra, dec = uniform_sky_positions(n, rng, dec_min=-30.0)
    b = np.abs(gs._galactic_b(ra, dec)) * np.where(rng.random(n) < 0.5, -1, 1)
    a_low = rng.normal(-0.7, 0.5, n)
    a_high = rng.normal(-0.7, 0.5, n)
    return pd.DataFrame(
        {
            "meta_id": np.arange(n),
            "RA": ra,
            "DEC": dec,
            "b": b,
            "alpha_low": a_low,
            "alpha_low_err": rng.uniform(0.05, 0.7, n),
            "alpha_high": a_high,
            "alpha_high_err": rng.uniform(0.05, 0.7, n),
            "S_ref": 10 ** rng.uniform(-0.5, 1.5, n),
        }
    )


def test_select_samples_definitions_matching_and_weights() -> None:
    cfg = GammaStackConfig(min_abs_b=15.0, max_alpha_sigma=0.5)
    tab = _table()
    samples, counts = select_gamma_stack_samples(tab, cfg)
    flat = samples[samples["sample"] == "flat"]
    steep = samples[samples["sample"] == "steep"]
    mixed = samples[samples["sample"] == "mixed"]
    assert (flat["alpha_low"] > -0.3).all() and (flat["alpha_high"] > -0.3).all()
    assert (steep["alpha_low"] < -0.3).all() and (steep["alpha_high"] < -0.3).all()
    assert ((mixed["alpha_low"] > -0.3) != (mixed["alpha_high"] > -0.3)).all()
    assert (flat["b"].abs() >= 15.0).all() and (flat["DEC"] >= -30.0).all()
    assert counts["n_flat"] == len(flat) and counts["n_eligible"] >= len(flat)
    # Controls reproduce the flat sample's total weight (strata can be dropped, never inflated).
    assert steep["weight"].sum() <= len(flat) + 1e-9
    assert steep["weight"].sum() > 0.8 * len(flat)
    rand = samples[samples["sample"] == "random"]
    assert rand["weight"].sum() <= len(flat) + 1e-9 and (rand["meta_id"] == -1).all()
    assert (rand["b"].abs() >= 15.0).all()
    shifted = samples[samples["sample"] == "shifted"]
    assert len(shifted) == len(flat)
    # Reproducible for a fixed seed.
    again, _ = select_gamma_stack_samples(tab, cfg)
    assert again.equals(samples)


def test_select_samples_errors_and_error_cut() -> None:
    tab = _table(500)
    tab["alpha_low"] = -1.0  # nothing is flat
    with pytest.raises(ValueError, match="no flat-spectrum"):
        select_gamma_stack_samples(tab, GammaStackConfig())
    tab = _table()
    loose, c1 = select_gamma_stack_samples(tab, GammaStackConfig(max_alpha_sigma=None))
    tight, c2 = select_gamma_stack_samples(tab, GammaStackConfig(max_alpha_sigma=0.2))
    assert c2["n_flat"] < c1["n_flat"]


def test_stack_gamma_end_to_end_detects_flat_blob_not_controls(tmp_path) -> None:
    nside = 64
    cfg = _cfg(
        gamma_bands=("1-3GeV",),
        min_abs_b=0.0,
        max_alpha_sigma=None,
        dec_min=-40.0,
        abs_b_edges=(0.0, 90.0),
        dec_edges=(-90.0, 90.0),
        n_flux_bins=1,
        random_ratio=1.0,
        control_ratio=1.0,
    )
    rng = np.random.default_rng(2)
    n = 400
    ra, dec = uniform_sky_positions(n, rng, dec_min=-40.0)
    flat = np.arange(n) < 100
    tab = pd.DataFrame(
        {
            "meta_id": np.arange(n),
            "RA": ra,
            "DEC": dec,
            "b": gs._galactic_b(ra, dec),
            "alpha_low": np.where(flat, -0.1, -0.9),
            "alpha_low_err": 0.1,
            "alpha_high": np.where(flat, -0.1, -0.9),
            "alpha_high_err": 0.1,
            "S_ref": 1.0,
        }
    )
    samples, _ = select_gamma_stack_samples(tab, cfg)
    # Gamma map: a bump on every flat source, nothing elsewhere.
    gmap = np.zeros(12 * nside**2, dtype="float32")
    for r, d in zip(ra[flat], dec[flat], strict=True):
        gmap += _blob_map(nside, r, d, amp=1.0, fwhm=1.0)
    res = gs.stack_gamma(samples, tmp_path, cfg, maps={"1-3GeV": gmap}, verbose=False)
    m = res.means[(res.means["radius_deg"] == 1.0)].set_index("sample")["mean"]
    assert m["flat"] > 0.2 and abs(m["steep"]) < 0.1 and abs(m["random"]) < 0.1
    cmp = res.comparisons[res.comparisons["radius_deg"] == 1.0].set_index("versus")
    assert cmp.loc["steep", "z"] > 5 and cmp.loc["random", "z"] > 5
    nul = res.null[(res.null["radius_deg"] == 1.0) & (res.null["sample"] == "flat")]
    assert nul["z"].iloc[0] > 5
    assert ("1-3GeV", "flat") in res.images
    text = gs.summarize_gamma_stack(res, cfg)
    assert "flat" in text and "vs blank sky" in text


def test_fetch_fermi_map_uses_cached_map(tmp_path) -> None:
    order = 1
    root = tmp_path / "fermi" / "1-3GeV"
    root.mkdir(parents=True)
    fake = np.arange(12 * 4**order * 512 * 512, dtype="float32")
    np.save(root / f"map_order{order}_nside1024.npy", fake)
    out = gs.fetch_fermi_map("1-3GeV", tmp_path, order=order)
    assert np.array_equal(out, fake)
    with pytest.raises(ValueError, match="unknown gamma band"):
        gs.fetch_fermi_map("bogus", tmp_path)


def test_single_index_definition_enlarges_flat_sample() -> None:
    tab = _table(4000, seed=4)
    both, c_both = select_gamma_stack_samples(tab, GammaStackConfig(max_alpha_sigma=None))
    low, c_low = select_gamma_stack_samples(
        tab, GammaStackConfig(indices=("low",), max_alpha_sigma=None)
    )
    assert c_low["n_flat"] > c_both["n_flat"]
    flat = low[low["sample"] == "flat"]
    assert (flat["alpha_low"] > -0.3).all()
    assert not (low["sample"] == "mixed").any()
    with pytest.raises(ValueError, match="indices"):
        GammaStackConfig(indices=("mid",))


def test_null_median_ignores_single_bright_outlier() -> None:
    rng = np.random.default_rng(8)
    blank = rng.normal(0.0, 1.0, 4000)
    v = np.r_[rng.normal(0.0, 1.0, 100), 500.0]
    nz = null_z_scores(v, np.ones(v.size), blank, np.ones(blank.size), n_null=400)
    assert nz["z"] > 5 and abs(nz["z_median"]) < 3.5
