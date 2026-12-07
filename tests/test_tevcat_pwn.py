"""Tests for the TeVCat relic-PWN candidate search helpers."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

import lwa_catalog.analyze  # noqa: F401  (import order: avoids analyze<->viz cycle)
from lwa_catalog.analyze.tevcat_pwn import (
    TEV_TO_ERG,
    RelicPwnConfig,
    attach_tevcat_properties,
    combine_xray_fluxes,
    compute_flux_ratios,
    crab_integral_photon_flux,
    lwa_spectral_index,
    radio_nufnu_erg,
    radio_reference_flux,
    rosat_energy_conversion_factor,
    select_relic_pwn_candidates,
    sum_xray_flux,
    summarize_relic_pwn,
    tevcat_vhe_energy_flux,
)
from lwa_catalog.constants import SUBBAND_BANDS_MHZ, band_frequency_hz


def test_crab_integral_flux_above_1_tev() -> None:
    n = float(crab_integral_photon_flux(1.0)[0])
    assert 2.0e-11 < n < 2.5e-11  # H.E.S.S. Crab: ~2.1e-11 cm^-2 s^-1


def test_tevcat_energy_flux_power_law_gamma_two() -> None:
    tev = pd.DataFrame({"flux_crab": [0.1], "energy_threshold": [1000.0], "spectral_index": [2.0]})
    out = tevcat_vhe_energy_flux(tev, e_min_tev=1.0, e_max_tev=100.0)
    expected = 0.1 * float(crab_integral_photon_flux(1.0)[0]) * np.log(100.0) * TEV_TO_ERG
    assert out["tev_flux_erg"].iloc[0] == pytest.approx(expected, rel=1e-6)
    assert not bool(out["tev_index_assumed"].iloc[0])
    assert not bool(out["tev_extrapolated"].iloc[0])


def test_tevcat_energy_flux_flags_assumed_index_and_extrapolation() -> None:
    tev = pd.DataFrame(
        {
            "flux_crab": [0.1, 0.1, np.nan, 0.0],
            "energy_threshold": [3500.0, 0.4, 1000.0, 1000.0],
            "spectral_index": [np.nan, 2.0, 2.0, 2.0],
        }
    )
    out = tevcat_vhe_energy_flux(tev, default_index=2.4)
    assert bool(out["tev_index_assumed"].iloc[0])
    assert out["tev_index"].iloc[0] == pytest.approx(2.4)
    assert bool(out["tev_extrapolated"].iloc[0])
    assert np.isfinite(out["tev_flux_erg"].iloc[0])
    # Implausible threshold (0.4 GeV typo), missing flux, zero flux -> NaN.
    assert out["tev_flux_erg"].iloc[1:].isna().all()


def test_tevcat_energy_flux_rejects_bad_band() -> None:
    with pytest.raises(ValueError, match="e_max_tev"):
        tevcat_vhe_energy_flux(pd.DataFrame({"flux_crab": [1.0]}), e_min_tev=5.0, e_max_tev=1.0)


def test_radio_nufnu_and_rosat_ecf() -> None:
    assert float(radio_nufnu_erg(1.0, 100.0)) == pytest.approx(1e-15)
    ecf = rosat_energy_conversion_factor(np.array([np.nan, 1.0, -1.0, 5.0]))
    np.testing.assert_allclose(ecf, np.array([8.31, 13.61, 3.01, 13.61]) * 1e-12)


def _cube_inputs(alpha: float, n_conf_bands: int = 0):
    from lwa_catalog.analyze.cluster_spectral import build_band_cube, resolve_flux_cube_context

    cols: dict[str, list[float]] = {}
    for i, band in enumerate(SUBBAND_BANDS_MHZ):
        nu = band_frequency_hz(band) / 1e6
        cols[f"Total_flux_{band}"] = [10.0 * (nu / 55.0) ** alpha]
        cols[f"n_confused_{band}"] = [2 if i < n_conf_bands else 1]
    df = pd.DataFrame(cols)
    ctx = resolve_flux_cube_context(
        df, flux_kind="total", qa_surveys=(), stored_fit_surveys=(), flux_scale="apparent"
    )
    flux, sig, state, _ = build_band_cube(df, context=ctx, flux_sys_frac=0.1, missing_err_frac=0.2)
    return ctx, flux, sig, state


def test_lwa_spectral_index_recovers_power_law() -> None:
    ctx, flux, sig, state = _cube_inputs(-0.2)
    alpha, err, n = lwa_spectral_index(flux, sig, state, context=ctx, min_bands=4)
    assert alpha[0] == pytest.approx(-0.2, abs=1e-6)
    assert err[0] > 0
    assert n[0] == len(SUBBAND_BANDS_MHZ)


def test_lwa_spectral_index_skips_confused_and_short_lever() -> None:
    ctx, flux, sig, state = _cube_inputs(-0.2, n_conf_bands=len(SUBBAND_BANDS_MHZ) - 2)
    alpha, _, n = lwa_spectral_index(flux, sig, state, context=ctx, min_bands=4)
    assert np.isnan(alpha[0]) and n[0] == 2


def test_radio_reference_flux_prefers_listed_band_and_skips_confused() -> None:
    ctx, flux, _, state = _cube_inputs(-0.5)
    j78 = ctx.band_index["78MHz"]
    j82 = ctx.band_index["82MHz"]
    state[0, j78] = 1  # confused -> not usable
    f, nu, band = radio_reference_flux(flux, state, context=ctx, ref_bands=("78MHz", "82MHz"))
    assert band[0] == "82MHz"
    assert f[0] == pytest.approx(flux[0, j82])
    assert nu[0] == pytest.approx(band_frequency_hz("82MHz") / 1e6)
    state[0, j82] = 1
    f, _, band = radio_reference_flux(flux, state, context=ctx, ref_bands=("78MHz", "82MHz"))
    assert np.isnan(f[0]) and band[0] == ""


def _match_flags(positions: dict[int, list[int]], covered: dict[int, bool] | None = None):
    rows = []
    for mid, pos in positions.items():
        rows.append(
            {
                "meta_id": mid,
                "positions": pos,
                "covered": True if covered is None else covered[mid],
            }
        )
    return pd.DataFrame(rows)


def test_sum_xray_flux_sums_hits_and_ignores_bad_flux() -> None:
    fp = pd.DataFrame({"flux": [1e-12, 2e-12, np.nan, -1.0]})
    flags = _match_flags({1: [0, 1, 2, 3], 2: [], 3: [2]})
    out = sum_xray_flux(
        flags, fp, positions_col="positions", flux_col="flux", covered_col="covered"
    )
    by = out.set_index("meta_id")
    assert by.at[1, "flux_sum"] == pytest.approx(3e-12)
    assert by.at[1, "flux_max"] == pytest.approx(2e-12)
    assert by.at[1, "n"] == 4
    assert np.isnan(by.at[2, "flux_sum"]) and by.at[2, "n"] == 0
    assert np.isnan(by.at[3, "flux_sum"])


def test_combine_xray_prefers_priority_detection_then_deepest_limit() -> None:
    ero = pd.DataFrame(
        {
            "meta_id": [1, 2, 3],
            "covered": [True, True, False],
            "n": [1, 0, 0],
            "flux_sum": [5e-13, np.nan, np.nan],
            "flux_max": [5e-13, np.nan, np.nan],
        }
    )
    ros = pd.DataFrame(
        {
            "meta_id": [1, 2, 3],
            "covered": [True, True, True],
            "n": [1, 0, 1],
            "flux_sum": [9e-12, np.nan, 4e-12],
            "flux_max": [9e-12, np.nan, 4e-12],
        }
    )
    out = combine_xray_fluxes(
        {"eRASS3": ero, "2RXS": ros}, flux_limits={"eRASS3": 3e-14, "2RXS": 2e-13}
    )
    assert out.at[1, "xray_source"] == "eRASS3" and out.at[1, "xray_flux"] == pytest.approx(5e-13)
    assert not bool(out.at[1, "xray_is_limit"])
    assert bool(out.at[2, "xray_is_limit"]) and out.at[2, "xray_flux"] == pytest.approx(3e-14)
    assert out.at[2, "xray_covered_by"] == "eRASS3,2RXS"
    assert out.at[3, "xray_source"] == "2RXS" and out.at[3, "xray_flux"] == pytest.approx(4e-12)


def test_combine_xray_uncovered_row_stays_nan() -> None:
    ero = pd.DataFrame(
        {"meta_id": [1], "covered": [False], "n": [0], "flux_sum": [np.nan], "flux_max": [np.nan]}
    )
    out = combine_xray_fluxes({"eRASS3": ero})
    assert np.isnan(out.at[1, "xray_flux"]) and not bool(out.at[1, "xray_is_limit"])


def _candidate_table() -> pd.DataFrame:
    base = {
        "meta_id": [1, 2, 3, 4, 5, 6],
        "source_type": ["PWN", "PWN", "PWN", "HBL", "UNID", "PWN"],
        "alpha_lwa": [-0.2, -0.2, -0.8, -0.2, -0.15, np.nan],
        "alpha_lwa_err": [0.1, 0.1, 0.1, 0.1, 0.1, np.nan],
        "tev_flux_erg": [1e-11] * 6,
        "radio_flux_jy": [10.0] * 6,
        "radio_nu_mhz": [78.0] * 6,
        # F_TeV/F_X: 200, 20, 500, 500, 30 (lower limit), 500
        "xray_flux": [5e-14, 5e-13, 2e-14, 2e-14, 3.3e-13, 2e-14],
        "xray_is_limit": [False, False, False, False, True, False],
    }
    return compute_flux_ratios(pd.DataFrame(base))


def test_select_candidates_tiers_and_galactic_alpha_gates() -> None:
    res = select_relic_pwn_candidates(_candidate_table())
    t = res.table.set_index("meta_id")
    assert t.at[1, "xray_tier"] == "strong" and bool(t.at[1, "candidate"])
    assert t.at[2, "xray_tier"] == "marginal" and bool(t.at[2, "candidate"])
    assert not bool(t.at[3, "alpha_ok"]) and not bool(t.at[3, "candidate"])  # steep
    assert not bool(t.at[4, "galactic_type"]) and not bool(t.at[4, "candidate"])  # HBL
    assert t.at[5, "xray_tier"] == "marginal" and bool(t.at[5, "candidate"])  # limit
    assert not bool(t.at[6, "alpha_ok"])  # NaN alpha
    assert list(res.candidates["meta_id"]) == [1, 5, 2]  # ratio 200, 30, 20
    assert res.summary["n_candidate_strong"] == 1
    assert res.summary["n_candidate_marginal_or_better"] == 3
    assert res.summary["n_candidate_lower_limit"] == 1
    assert "strong" in summarize_relic_pwn(res)


def test_select_candidates_can_reject_lower_limits() -> None:
    cfg = RelicPwnConfig(accept_lower_limits=False)
    res = select_relic_pwn_candidates(_candidate_table(), cfg)
    assert not bool(res.table.set_index("meta_id").at[5, "candidate"])


def test_select_candidates_alpha_nsigma_widens_window() -> None:
    table = _candidate_table()
    table.loc[table["meta_id"] == 3, "alpha_lwa"] = -0.45  # 1.5 sigma below window
    strict = select_relic_pwn_candidates(table, RelicPwnConfig(alpha_nsigma=0.0))
    wide = select_relic_pwn_candidates(table, RelicPwnConfig(alpha_nsigma=2.0))
    assert not bool(strict.table.set_index("meta_id").at[3, "alpha_ok"])
    assert bool(wide.table.set_index("meta_id").at[3, "alpha_ok"])


def test_select_candidates_requires_columns() -> None:
    with pytest.raises(ValueError, match="alpha_lwa"):
        select_relic_pwn_candidates(pd.DataFrame({"source_type": ["PWN"]}))


def test_attach_tevcat_properties_resolves_duplicate_names_by_position() -> None:
    tevcat = pd.DataFrame(
        {
            "tevcat_name": ["TeV J1825-134", "TeV J1825-134", "TeV J0001+000"],
            "RA": [276.4, 276.5, 0.1],
            "DEC": [-13.4, -13.4, 0.0],
            "source_type": ["PWN", "PWN/TeV Halo", "HBL"],
            "flux_crab": [0.5, np.nan, 0.01],
            "energy_threshold": [300.0, 100000.0, 200.0],
            "spectral_index": [2.4, np.nan, 3.0],
        }
    )
    assoc = pd.DataFrame(
        {
            "meta_id": [10, 11],
            "ref_id": ["TeV J1825-134", "TeV J1825-134"],
            "ref_ra": [276.4, 276.5],
            "ref_dec": [-13.4, -13.4],
            "class_native": ["PWN", "PWN/TeV Halo"],
            "sep_arcsec": [5.0, 7.0],
        }
    )
    out = attach_tevcat_properties(assoc, tevcat).set_index("meta_id")
    assert out.at[10, "flux_crab"] == pytest.approx(0.5)
    assert out.at[10, "energy_threshold"] == pytest.approx(300.0)
    assert out.at[11, "source_type"] == "PWN/TeV Halo"
    assert np.isnan(out.at[11, "flux_crab"])
