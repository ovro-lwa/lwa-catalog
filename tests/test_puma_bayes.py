"""Unit tests for positional PUMA Bayes (Approach B library core)."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from lwa_catalog.analyze.puma_bayes import (
    PumaBayesConfig,
    accept_mask,
    bayes_factor_positions,
    footprint_overlap_sr,
    iso_sigma_from_errors,
    posterior,
    prior_ph,
    scaled_density,
    score_neighbors,
    sigma_1d_deg_from_bmaj,
)


def test_config_rejects_bad_thresh() -> None:
    with pytest.raises(ValueError, match="prob_thresh"):
        PumaBayesConfig(prob_thresh=0.0)
    with pytest.raises(ValueError, match="prob_thresh"):
        PumaBayesConfig(prob_thresh=1.5)


def test_sigma_proxy_matches_harness() -> None:
    bmaj = np.array([0.1, 0.2])  # deg
    sig = sigma_1d_deg_from_bmaj(bmaj, f_beam=0.03, sigma_sys_arcsec=8.0)
    expected = np.hypot(0.03 * bmaj * 3600.0, 8.0) / 3600.0
    np.testing.assert_allclose(sig, expected)


def test_iso_sigma_from_errors() -> None:
    e_ra = np.array([1e-3, np.nan, 0.0])
    e_dec = np.array([1e-3, 1e-3, 1e-3])
    out = iso_sigma_from_errors(e_ra, e_dec, default_deg=2.0 / 3600.0)
    assert out[0] == pytest.approx(np.hypot(1e-3, 1e-3) / np.sqrt(2.0))
    assert out[1] == pytest.approx(2.0 / 3600.0)
    assert out[2] == pytest.approx(2.0 / 3600.0)


def test_identical_positions_high_posterior() -> None:
    ras = np.array([180.0, 180.0])
    decs = np.array([10.0, 10.0])
    sigs = np.array([10.0 / 3600.0, 3.0 / 3600.0])
    B = bayes_factor_positions(ras, decs, sigs)
    assert B > 1.0
    omega = footprint_overlap_sr((-30.0, 90.0))
    ph = prior_ph([1e5, 1e6], nu_star=1e5, omega_overlap_sr=omega)
    p = posterior(B, ph)
    assert p > 0.9


def test_large_separation_low_posterior() -> None:
    ras = np.array([180.0, 181.0])  # 1 deg
    decs = np.array([10.0, 10.0])
    sigs = np.array([10.0 / 3600.0, 3.0 / 3600.0])
    B = bayes_factor_positions(ras, decs, sigs)
    omega = footprint_overlap_sr((-30.0, 90.0))
    ph = prior_ph([1e5, 1e6], nu_star=1e5, omega_overlap_sr=omega)
    p = posterior(B, ph)
    assert p < 0.1


def test_score_neighbors_picks_closer() -> None:
    # One base; two neighbors — closer wins
    base_ra = np.array([180.0])
    base_dec = np.array([20.0])
    base_sig = sigma_1d_deg_from_bmaj(np.array([0.15]))
    other_ra = np.array([180.0 + 5.0 / 3600.0, 180.0 + 40.0 / 3600.0])
    other_dec = np.array([20.0, 20.0])
    other_sig = np.full(2, 3.0 / 3600.0)
    hits = {0: [0, 1]}
    omega = footprint_overlap_sr((-30.0, 90.0))
    # Dense catalogs → modest prior; still closer should win
    nu_b = scaled_density(
        pd.DataFrame({"RA": base_ra, "DEC": base_dec}),
        (0.0, 360.0),
        (-30.0, 90.0),
    )
    # Fake a larger other density strip
    other_df = pd.DataFrame(
        {
            "RA": np.linspace(0, 359, 5000),
            "DEC": np.full(5000, 20.0),
        }
    )
    nu_o = scaled_density(other_df, (0.0, 360.0), (-30.0, 90.0))
    result = score_neighbors(
        base_ra,
        base_dec,
        base_sig,
        other_ra,
        other_dec,
        other_sig,
        hits,
        nu_base=max(nu_b, 1.0),
        nu_other=max(nu_o, 1.0),
        omega_overlap_sr=omega,
    )
    assert result.n_hits[0] == 2
    assert result.best_j[0] == 0
    assert result.best_p[0] > result.best_p[0] * 0 + 0  # finite
    assert np.isfinite(result.best_p[0])


def test_accept_mask_threshold() -> None:
    p = np.array([0.9, 0.5, np.nan])
    n = np.array([1, 2, 0])
    m = accept_mask(p, n, thresh=0.8)
    np.testing.assert_array_equal(m, [True, False, False])


def test_empty_hits_nan_p() -> None:
    result = score_neighbors(
        np.array([10.0]),
        np.array([5.0]),
        np.array([0.01]),
        np.array([10.0]),
        np.array([5.0]),
        np.array([0.001]),
        hits={},
        nu_base=1e4,
        nu_other=1e5,
        omega_overlap_sr=footprint_overlap_sr((-30.0, 90.0)),
    )
    assert result.n_hits[0] == 0
    assert np.isnan(result.best_p[0])
    assert result.best_j[0] == -1
