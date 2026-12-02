"""Tests for catalog disc blanking helpers."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

healpy = pytest.importorskip("healpy")

from lwa_catalog.analyze.healpix_map import (  # noqa: E402
    blank_healpix_map,
    catalog_disc_mask,
    combine_invalid_masks,
    source_blank_mask,
)


def _pixel_center_radec(nside: int, pix: int, *, nest: bool = False) -> tuple[float, float]:
    th, ph = healpy.pix2ang(nside, pix, nest=nest)
    return float(np.rad2deg(ph)), float(90.0 - np.rad2deg(th))


def test_catalog_disc_mask_fixed_radius_matches_query_disc() -> None:
    nside = 32
    nest = False
    pix0 = healpy.ang2pix(nside, np.deg2rad(90.0), np.deg2rad(0.0), nest=nest)
    ra0, dec0 = _pixel_center_radec(nside, pix0, nest=nest)
    radius_deg = 2.0
    sources = pd.DataFrame({"RA": [ra0], "DEC": [dec0]})
    invalid = catalog_disc_mask(nside, nest, sources, radius_deg=radius_deg)
    vec = healpy.ang2vec(np.deg2rad(90.0 - dec0), np.deg2rad(ra0))
    expected = np.zeros(healpy.nside2npix(nside), dtype=bool)
    expected[healpy.query_disc(nside, vec, np.deg2rad(radius_deg), nest=nest)] = True
    assert np.array_equal(invalid, expected)
    assert invalid.any()


def test_catalog_disc_mask_bmaj_factor_uses_row_bmaj() -> None:
    nside = 64
    nest = True
    pix0 = healpy.ang2pix(nside, np.deg2rad(60.0), np.deg2rad(40.0), nest=nest)
    ra0, dec0 = _pixel_center_radec(nside, pix0, nest=nest)
    bmaj = 1.5
    sources = pd.DataFrame({"RA": [ra0], "DEC": [dec0], "BMAJ": [bmaj]})
    invalid = catalog_disc_mask(nside, nest, sources, bmaj_factor=1.0)
    vec = healpy.ang2vec(np.deg2rad(90.0 - dec0), np.deg2rad(ra0))
    expected = np.zeros(healpy.nside2npix(nside), dtype=bool)
    expected[healpy.query_disc(nside, vec, np.deg2rad(bmaj), nest=nest)] = True
    assert np.array_equal(invalid, expected)


def test_catalog_disc_mask_rejects_both_or_neither_radius_modes() -> None:
    sources = pd.DataFrame({"RA": [0.0], "DEC": [0.0], "BMAJ": [0.5]})
    with pytest.raises(ValueError, match="exactly one"):
        catalog_disc_mask(8, False, sources, radius_deg=1.0, bmaj_factor=1.0)
    with pytest.raises(ValueError, match="exactly one"):
        catalog_disc_mask(8, False, sources)


def test_catalog_disc_mask_empty_catalog() -> None:
    invalid = catalog_disc_mask(16, False, pd.DataFrame(), radius_deg=5.0)
    assert invalid.shape == (healpy.nside2npix(16),)
    assert not invalid.any()


def test_combine_invalid_masks_or() -> None:
    a = np.array([True, False, False])
    b = np.array([False, True, False])
    assert np.array_equal(combine_invalid_masks(a, b), np.array([True, True, False]))


def test_blank_healpix_map_sets_nan_only_on_invalid() -> None:
    m = np.arange(8, dtype=float)
    invalid = np.array([False, True, False, True, False, False, False, False])
    out = blank_healpix_map(m, invalid)
    assert np.isnan(out[1]) and np.isnan(out[3])
    assert out[0] == 0.0 and out[2] == 2.0
    assert m[1] == 1.0  # original unchanged


def test_source_blank_mask_summary_counts_and_disjoint_peaks() -> None:
    nside = 32
    nest = False
    # Compact-only (Peak 3), artifact (Peak 150), below both (Peak 0.5)
    ras = [0.0, 90.0, 180.0]
    decs = [0.0, 20.0, -10.0]
    sources = pd.DataFrame(
        {
            "RA": ras,
            "DEC": decs,
            "Peak_flux": [3.0, 150.0, 0.5],
            "BMAJ": [0.5, 0.5, 0.5],
        }
    )
    invalid, summary = source_blank_mask(
        nside,
        nest,
        sources,
        peak_blank_jy=2.0,
        blank_bmaj_factor=1.0,
        artifact_peak_jy=100.0,
        artifact_radius_deg=5.0,
    )
    assert summary["n_compact"] == 2  # Peak 3 and 150
    assert summary["n_artifact"] == 1  # Peak 150 only
    assert summary["n_sources_total"] == 3
    assert summary["frac_combined"] >= summary["frac_compact"]
    assert summary["frac_combined"] >= summary["frac_artifact"]
    assert invalid.any()
    # Peak 0.5 source center should remain valid
    pix_faint = healpy.ang2pix(
        nside, np.deg2rad(90.0 - decs[2]), np.deg2rad(ras[2]), nest=nest
    )
    assert not invalid[pix_faint]


def test_source_blank_mask_empty_and_zero_artifact_radius() -> None:
    nside = 16
    empty_inv, empty_sum = source_blank_mask(nside, False, pd.DataFrame())
    assert not empty_inv.any()
    assert empty_sum["n_compact"] == 0

    sources = pd.DataFrame(
        {
            "RA": [10.0],
            "DEC": [5.0],
            "Peak_flux": [200.0],
            "BMAJ": [0.3],
        }
    )
    inv, summary = source_blank_mask(
        nside,
        False,
        sources,
        peak_blank_jy=2.0,
        artifact_peak_jy=100.0,
        artifact_radius_deg=0.0,
    )
    assert summary["n_artifact"] == 1
    assert summary["frac_artifact"] == 0.0
    # Compact layer still blanks
    assert inv.any()
    assert summary["frac_compact"] > 0.0
