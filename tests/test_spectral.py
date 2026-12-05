"""Tests for post-hoc Taylor spectral modeling."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from lwa_catalog.analyze.spectral import (
    SpectralFitConfig,
    evaluate_taylor_spectrum,
    expand_survey_fit_bands,
    fit_metacatalog_spectra,
    fit_single_spectrum,
    gather_band_flux_measurements,
    resolve_flux_scale,
    summarize_spectral_fit,
)
from lwa_catalog.constants import (
    GLEAM_BANDS,
    SUBBAND_BANDS_MHZ,
    SUBBAND_REF_FREQ_MHZ,
    band_frequency_hz,
)


def _power_law_flux(nu_hz: np.ndarray, *, alpha: float, s_ref: float, nu_ref_hz: float) -> np.ndarray:
    return s_ref * (nu_hz / nu_ref_hz) ** alpha


def test_fit_power_law_selects_two_terms() -> None:
    bands = ("18MHz", "32MHz", "46MHz", "59MHz", "82MHz")
    nu_hz = np.array([float(b.removesuffix("MHz")) * 1e6 for b in bands])
    nu_ref = SUBBAND_REF_FREQ_MHZ * 1e6
    alpha_true = -0.7
    flux = _power_law_flux(nu_hz, alpha=alpha_true, s_ref=1.0, nu_ref_hz=nu_ref)
    err = 0.05 * flux

    fit = fit_single_spectrum(
        nu_hz,
        flux,
        err,
        config=SpectralFitConfig(bands=bands, use_flux_errors=False),
    )
    assert fit.n_terms == 2
    assert fit.n_flux == 5
    assert fit.coeffs[1] == pytest.approx(alpha_true, abs=1e-6)


def test_fit_single_point_returns_empty() -> None:
    nu_hz = np.array([55e6])
    flux = np.array([2.5])
    err = np.array([0.1])

    fit = fit_single_spectrum(nu_hz, flux, err)
    assert fit.n_terms == 0
    assert fit.n_flux == 0
    assert np.isnan(fit.bic)


def test_fit_two_points_selects_two_terms() -> None:
    nu_hz = np.array([18e6, 82e6])
    nu_ref = SUBBAND_REF_FREQ_MHZ * 1e6
    flux = _power_law_flux(nu_hz, alpha=-0.8, s_ref=1.0, nu_ref_hz=nu_ref)
    fit = fit_single_spectrum(
        nu_hz,
        flux,
        0.05 * flux,
        config=SpectralFitConfig(use_flux_errors=False),
    )
    assert fit.n_terms == 2
    assert fit.n_flux == 2
    assert fit.coeffs[1] == pytest.approx(-0.8, abs=1e-6)


def test_fit_insufficient_points() -> None:
    fit = fit_single_spectrum(np.array([]), np.array([]), np.array([]))
    assert fit.n_flux == 0
    assert fit.n_terms == 0
    assert np.isnan(fit.bic)
    assert all(np.isnan(c) for c in fit.coeffs)


def test_fit_curvature_selects_three_terms() -> None:
    nu0_hz = SUBBAND_REF_FREQ_MHZ * 1e6
    bands = SUBBAND_BANDS_MHZ
    nu_hz = np.array([float(b.removesuffix("MHz")) * 1e6 for b in bands])
    x = np.log(nu_hz / nu0_hz)
    a0, a1, a2 = 0.5, -0.3, 0.15
    log_flux = a0 + a1 * x + a2 * x**2
    flux = np.exp(log_flux)

    fit = fit_single_spectrum(
        nu_hz,
        flux,
        np.zeros_like(flux),
        config=SpectralFitConfig(use_flux_errors=False),
    )
    assert fit.n_terms == 3
    assert fit.coeffs[0] == pytest.approx(a0, abs=1e-6)
    assert fit.coeffs[1] == pytest.approx(a1, abs=1e-6)
    assert fit.coeffs[2] == pytest.approx(a2, abs=1e-6)


def test_expand_survey_fit_bands_gleam_alias() -> None:
    assert expand_survey_fit_bands(("NVSS",)) == ("NVSS",)
    expanded = expand_survey_fit_bands(("NVSS", "GLEAM", "VLASS"))
    assert expanded[0] == "NVSS"
    assert expanded[-1] == "VLASS"
    assert expanded[1:-1] == GLEAM_BANDS
    # Explicit narrowband + alias does not duplicate.
    assert expand_survey_fit_bands(("GLEAM", "GLEAM76")) == GLEAM_BANDS


def test_resolve_sed_bands_includes_survey_columns() -> None:
    from lwa_catalog.analyze.spectral import resolve_sed_bands

    row = pd.Series(
        {
            "Total_flux_55MHz": 1.0,
            "Total_flux_NVSS": 0.2,
            "Peak_flux_NVSS": 0.2,
            "n_assoc_NVSS": 1,
        }
    )
    bands = resolve_sed_bands(row)
    assert "55MHz" in bands
    assert "NVSS" in bands
    assert "VLSSR" not in bands  # column absent


def test_resolve_sed_bands_expands_gleam_alias() -> None:
    from lwa_catalog.analyze.spectral import resolve_sed_bands

    row = pd.Series(
        {
            "Total_flux_55MHz": 1.0,
            "Total_flux_GLEAM76": 0.9,
            "Total_flux_GLEAM227": 0.3,
            "Total_flux_GLEAM": 5.0,  # wide sentinel must not become an SED band
        }
    )
    bands = resolve_sed_bands(row, survey_bands=("GLEAM",))
    assert "55MHz" in bands
    assert "GLEAM76" in bands
    assert "GLEAM227" in bands
    assert "GLEAM" not in bands


def test_gather_gleam_uses_shared_n_confused() -> None:
    row = pd.Series(
        {
            "Total_flux_55MHz": 1.0,
            "Total_flux_GLEAM76": 0.9,
            "Total_flux_GLEAM84": 0.85,
            "n_confused_55MHz": 1,
            "n_confused_GLEAM": 1,
        }
    )
    _, _, _, used = gather_band_flux_measurements(
        row,
        bands=("55MHz", "GLEAM76", "GLEAM84"),
        flux_kind="total",
        unconfused_only=True,
    )
    assert used == ("55MHz", "GLEAM76", "GLEAM84")

    row_confused = row.copy()
    row_confused["n_confused_GLEAM"] = 2
    _, _, _, used_conf = gather_band_flux_measurements(
        row_confused,
        bands=("55MHz", "GLEAM76", "GLEAM84"),
        flux_kind="total",
        unconfused_only=True,
    )
    assert used_conf == ("55MHz",)


def test_gather_band_flux_origin_fallback() -> None:
    row = pd.Series(
        {
            "origin_band": "55MHz",
            "Total_flux": 3.2,
            "E_Total_flux": 0.2,
            "Total_flux_18MHz": 1.0,
            "E_Total_flux_18MHz": 0.1,
        }
    )
    nu_hz, flux, err, used = gather_band_flux_measurements(
        row,
        bands=("18MHz", "55MHz"),
        flux_kind="total",
    )
    assert used == ("18MHz", "55MHz")
    assert nu_hz.size == 2
    assert 18e6 in nu_hz
    assert 55e6 in nu_hz
    assert 3.2 in flux
    assert 1.0 in flux
    assert 0.2 in err


def test_gather_includes_radio_survey_bands() -> None:
    row = pd.Series(
        {
            "Total_flux_55MHz": 1.0,
            "Total_flux_VLSSR": 0.8,
            "Total_flux_NVSS": 0.15,
            "Total_flux_VLASS": 0.05,
        }
    )
    nu_hz, flux, _, used = gather_band_flux_measurements(
        row,
        bands=("55MHz", "VLSSR", "NVSS", "VLASS"),
        flux_kind="total",
    )
    assert used == ("55MHz", "VLSSR", "NVSS", "VLASS")
    assert list(nu_hz) == pytest.approx([55e6, 74e6, 1.4e9, 3e9])
    assert list(flux) == pytest.approx([1.0, 0.8, 0.15, 0.05])


def test_bic_prefers_simpler_model() -> None:
    rng = np.random.default_rng(42)
    bands = SUBBAND_BANDS_MHZ
    nu_hz = np.array([float(b.removesuffix("MHz")) * 1e6 for b in bands])
    nu_ref = SUBBAND_REF_FREQ_MHZ * 1e6
    flux = _power_law_flux(nu_hz, alpha=-0.6, s_ref=1.0, nu_ref_hz=nu_ref)
    flux_noisy = flux * (1.0 + rng.normal(0.0, 0.02, size=flux.shape))
    err = 0.05 * flux_noisy

    fit = fit_single_spectrum(
        nu_hz,
        flux_noisy,
        err,
        config=SpectralFitConfig(use_flux_errors=False, max_terms=4),
    )
    assert fit.n_terms <= 2


def test_evaluate_taylor_spectrum_roundtrip() -> None:
    nu_hz = np.array([18e6, 55e6, 82e6])
    flux = _power_law_flux(
        nu_hz,
        alpha=-0.5,
        s_ref=1.0,
        nu_ref_hz=SUBBAND_REF_FREQ_MHZ * 1e6,
    )
    fit = fit_single_spectrum(
        nu_hz,
        flux,
        np.zeros_like(flux),
        config=SpectralFitConfig(use_flux_errors=False),
    )
    recovered = evaluate_taylor_spectrum(nu_hz, fit)
    np.testing.assert_allclose(recovered, flux, rtol=1e-6)


def _mini_metacatalog_rows() -> pd.DataFrame:
    bands = ("18MHz", "23MHz", "27MHz")
    nu_ref = SUBBAND_REF_FREQ_MHZ * 1e6
    rows = []
    for idx in range(3):
        nu_hz = np.array([float(b.removesuffix("MHz")) * 1e6 for b in bands])
        flux = _power_law_flux(nu_hz, alpha=-0.5 - 0.1 * idx, s_ref=1.0, nu_ref_hz=nu_ref)
        row = {
            "meta_id": idx,
            "origin_band": bands[0],
            "bands_present": ",".join(bands),
        }
        for band, value in zip(bands, flux, strict=True):
            row[f"Total_flux_{band}"] = float(value)
            row[f"E_Total_flux_{band}"] = 0.05 * float(value)
            row[f"n_confused_{band}"] = 1
        rows.append(row)
    return pd.DataFrame(rows)


def test_fit_metacatalog_spectra_columns() -> None:
    meta = _mini_metacatalog_rows()
    result = fit_metacatalog_spectra(
        meta,
        config=SpectralFitConfig(bands=("18MHz", "23MHz", "27MHz"), use_flux_errors=False),
    )
    expected = {
        "spec_model_n_terms",
        "spec_model_bic",
        "spec_model_chi2_red",
        "spec_model_n_flux",
        "spec_model_nu0_mhz",
        "spec_model_a0",
        "spec_model_a1",
        "spec_model_a2",
        "spec_model_a3",
    }
    assert expected.issubset(result.metacatalog.columns)
    assert len(result.metacatalog) == 3
    n_flux = result.metacatalog["spec_model_n_flux"]
    assert n_flux.notna().all()
    assert (n_flux >= 2).all()
    assert not (n_flux == 0).any()
    assert not (n_flux == 1).any()


def test_fit_metacatalog_skips_single_band_rows() -> None:
    meta = pd.DataFrame(
        [
            {
                "meta_id": 0,
                "origin_band": "18MHz",
                "bands_present": "18MHz",
                "Total_flux_18MHz": 1.0,
                "E_Total_flux_18MHz": 0.05,
                "n_confused_18MHz": 1,
            },
            {
                "meta_id": 1,
                "origin_band": "18MHz",
                "bands_present": "18MHz,23MHz",
                "Total_flux_18MHz": 1.0,
                "E_Total_flux_18MHz": 0.05,
                "n_confused_18MHz": 1,
                "Total_flux_23MHz": 0.9,
                "E_Total_flux_23MHz": 0.05,
                "n_confused_23MHz": 1,
            },
        ]
    )
    result = fit_metacatalog_spectra(
        meta,
        config=SpectralFitConfig(bands=("18MHz", "23MHz"), use_flux_errors=False),
    )
    assert result.summary["n_sources"] == 2
    assert result.summary["n_fitted"] == 1
    assert np.isnan(result.metacatalog.loc[0, "spec_model_n_flux"])
    assert np.isnan(result.metacatalog.loc[0, "spec_model_n_terms"])
    assert int(result.metacatalog.loc[1, "spec_model_n_flux"]) == 2
    assert int(result.metacatalog.loc[1, "spec_model_n_terms"]) == 2
    assert not (result.metacatalog["spec_model_n_flux"] == 0).any()
    assert not (result.metacatalog["spec_model_n_flux"] == 1).any()


def test_gather_unconfused_only_skips_confused_bands() -> None:
    row = pd.Series(
        {
            "Total_flux_18MHz": 1.0,
            "Total_flux_23MHz": 0.9,
            "Total_flux_27MHz": 0.8,
            "n_confused_18MHz": 1,
            "n_confused_23MHz": 3,
            # 27MHz missing n_confused → excluded when unconfused_only
        }
    )
    nu_all, flux_all, _, used_all = gather_band_flux_measurements(
        row,
        bands=("18MHz", "23MHz", "27MHz"),
        flux_kind="total",
        unconfused_only=False,
    )
    assert used_all == ("18MHz", "23MHz", "27MHz")
    assert list(nu_all) == pytest.approx([18e6, 23e6, 27e6])
    assert list(flux_all) == pytest.approx([1.0, 0.9, 0.8])

    nu_ok, flux_ok, _, used_ok = gather_band_flux_measurements(
        row,
        bands=("18MHz", "23MHz", "27MHz"),
        flux_kind="total",
        unconfused_only=True,
    )
    assert used_ok == ("18MHz",)
    assert list(nu_ok) == pytest.approx([18e6])
    assert list(flux_ok) == pytest.approx([1.0])


def test_fit_metacatalog_unconfused_only_drops_confused_channels() -> None:
    meta = pd.DataFrame(
        [
            {
                "meta_id": 0,
                "origin_band": "18MHz",
                "bands_present": "18MHz,23MHz,27MHz",
                "Total_flux_18MHz": 1.0,
                "E_Total_flux_18MHz": 0.05,
                "n_confused_18MHz": 1,
                "Total_flux_23MHz": 0.9,
                "E_Total_flux_23MHz": 0.05,
                "n_confused_23MHz": 2,
                "Total_flux_27MHz": 0.8,
                "E_Total_flux_27MHz": 0.05,
                "n_confused_27MHz": 1,
            }
        ]
    )
    bands = ("18MHz", "23MHz", "27MHz")
    result_strict = fit_metacatalog_spectra(
        meta,
        config=SpectralFitConfig(bands=bands, use_flux_errors=False, unconfused_only=True),
    )
    result_all = fit_metacatalog_spectra(
        meta,
        config=SpectralFitConfig(bands=bands, use_flux_errors=False, unconfused_only=False),
    )
    assert int(result_strict.metacatalog.loc[0, "spec_model_n_flux"]) == 2
    assert int(result_all.metacatalog.loc[0, "spec_model_n_flux"]) == 3


def test_fit_metacatalog_spectra_summary() -> None:
    meta = _mini_metacatalog_rows()
    result = fit_metacatalog_spectra(
        meta,
        config=SpectralFitConfig(bands=("18MHz", "23MHz", "27MHz"), use_flux_errors=False),
    )
    assert result.summary["n_sources"] == 3
    assert result.summary["n_fitted"] == 3
    assert sum(result.summary["n_terms_hist"].values()) == 3
    text = summarize_spectral_fit(result)
    assert "Sources:" in text
    assert "Fitted" in text


def test_fit_metacatalog_empty() -> None:
    result = fit_metacatalog_spectra(pd.DataFrame())
    assert result.metacatalog.empty
    assert result.summary["n_sources"] == 0
    assert result.summary["n_fitted"] == 0
    assert result.warnings
    assert "empty" in result.warnings[0].lower()


def test_fit_metacatalog_spectra_ten_rows_under_one_second() -> None:
    import time

    rows = [_mini_metacatalog_rows().iloc[0].copy() for _ in range(10)]
    meta = pd.DataFrame(rows)
    start = time.perf_counter()
    result = fit_metacatalog_spectra(
        meta,
        config=SpectralFitConfig(bands=("18MHz", "23MHz", "27MHz"), use_flux_errors=False),
    )
    elapsed = time.perf_counter() - start
    assert result.summary["n_sources"] == 10
    assert elapsed < 1.0


def _calibrated_row(*, alpha: float = -0.7, calibrate_32: bool = True) -> pd.Series:
    """LWA bands with raw = apparent × PB and ``*_cal`` = true flux; one survey band."""
    nu_ref = SUBBAND_REF_FREQ_MHZ * 1e6
    lwa = ("82MHz", "55MHz", "32MHz")
    true = {
        b: float(
            _power_law_flux(np.array([band_frequency_hz(b)]), alpha=alpha, s_ref=10.0,
                            nu_ref_hz=nu_ref)[0]
        )
        for b in (*lwa, "VLSSR")
    }
    pb = {"82MHz": 0.3, "55MHz": 0.5, "32MHz": 0.7}
    row: dict[str, object] = {"origin_band": "82MHz"}
    for band in lwa:
        row[f"Total_flux_{band}"] = true[band] * pb[band]
        row[f"E_Total_flux_{band}"] = 0.05 * true[band] * pb[band]
        if band != "32MHz" or calibrate_32:
            row[f"Total_flux_cal_{band}"] = true[band]
            row[f"E_Total_flux_cal_{band}"] = 0.05 * true[band]
    row["Total_flux_VLSSR"] = true["VLSSR"]
    row["E_Total_flux_VLSSR"] = 0.05 * true["VLSSR"]
    for band in (*lwa, "VLSSR"):
        row[f"n_confused_{band}"] = 1
    return pd.Series(row)


_CAL_BANDS = ("82MHz", "55MHz", "32MHz", "VLSSR")


def test_gather_calibrated_scale_for_all_lwa_bands() -> None:
    row = _calibrated_row()
    _, flux, err, used = gather_band_flux_measurements(row, bands=_CAL_BANDS)
    assert used == _CAL_BANDS
    assert flux[0] == pytest.approx(row["Total_flux_cal_82MHz"])
    assert err[1] == pytest.approx(row["E_Total_flux_cal_55MHz"])
    assert flux[2] == pytest.approx(row["Total_flux_cal_32MHz"])
    assert flux[3] == pytest.approx(row["Total_flux_VLSSR"])

    _, raw_flux, _, _ = gather_band_flux_measurements(row, bands=_CAL_BANDS, flux_scale="apparent")
    assert raw_flux[0] == pytest.approx(row["Total_flux_82MHz"])
    assert raw_flux[2] == pytest.approx(row["Total_flux_32MHz"])


def test_gather_nan_calibrated_skips_band() -> None:
    row = _calibrated_row()
    row["Total_flux_cal_55MHz"] = np.nan
    _, _, _, used = gather_band_flux_measurements(row, bands=("82MHz", "55MHz", "32MHz"))
    assert used == ("82MHz", "32MHz")


def test_gather_rejects_partially_calibrated_row() -> None:
    row = _calibrated_row(calibrate_32=False)
    with pytest.raises(ValueError, match="partially calibrated LWA flux.*32MHz"):
        gather_band_flux_measurements(row, bands=_CAL_BANDS)
    _, _, _, used = gather_band_flux_measurements(row, bands=_CAL_BANDS, flux_scale="apparent")
    assert used == _CAL_BANDS


def test_fit_metacatalog_uses_calibrated_flux() -> None:
    meta = pd.DataFrame([_calibrated_row(alpha=-0.8)])
    cal = fit_metacatalog_spectra(meta, SpectralFitConfig(bands=_CAL_BANDS))
    assert cal.metacatalog["spec_model_a1"].iloc[0] == pytest.approx(-0.8, abs=1e-6)
    assert cal.metacatalog["spec_model_n_terms"].iloc[0] == 2
    assert cal.summary["flux_scale"] == "calibrated"
    assert "LWA flux scale:               calibrated" in summarize_spectral_fit(cal)
    assert cal.warnings == []

    raw = fit_metacatalog_spectra(meta, SpectralFitConfig(bands=_CAL_BANDS, flux_scale="apparent"))
    assert raw.summary["flux_scale"] == "apparent"
    assert abs(raw.metacatalog["spec_model_a1"].iloc[0] + 0.8) > 0.1


def test_fit_metacatalog_rejects_partial_calibration() -> None:
    meta = pd.DataFrame([_calibrated_row(calibrate_32=False)])
    with pytest.raises(ValueError, match="32MHz"):
        fit_metacatalog_spectra(meta, SpectralFitConfig(bands=_CAL_BANDS))


def test_resolve_flux_scale() -> None:
    cal = ["Total_flux_82MHz", "Total_flux_cal_82MHz", "Total_flux_VLSSR"]
    raw = ["Total_flux_82MHz", "Total_flux_VLSSR"]
    bands = ("82MHz", "VLSSR")
    assert resolve_flux_scale(cal, bands) == "calibrated"
    assert resolve_flux_scale(raw, bands) == "apparent"
    assert resolve_flux_scale(cal, bands, flux_scale="apparent") == "apparent"
    assert resolve_flux_scale(cal, bands, flux_kind="peak") == "apparent"
    with pytest.raises(ValueError, match="no Total_flux_cal"):
        resolve_flux_scale(raw, bands, flux_scale="calibrated")
    with pytest.raises(ValueError, match="flux_scale must be"):
        resolve_flux_scale(cal, bands, flux_scale="both")  # type: ignore[arg-type]

def test_row_to_spectrum_fit_roundtrip() -> None:
    from lwa_catalog.analyze.spectral import row_to_spectrum_fit

    row = pd.Series(
        {
            "spec_model_n_terms": 2,
            "spec_model_bic": 1.0,
            "spec_model_chi2_red": 0.5,
            "spec_model_n_flux": 4,
            "spec_model_a0": 0.0,
            "spec_model_a1": -0.7,
            "spec_model_a2": float("nan"),
            "spec_model_a3": float("nan"),
            "spec_model_nu0_mhz": SUBBAND_REF_FREQ_MHZ,
        }
    )
    fit = row_to_spectrum_fit(row)
    assert fit is not None
    assert fit.n_terms == 2
    assert fit.coeffs[1] == pytest.approx(-0.7)
    assert row_to_spectrum_fit(pd.Series({"spec_model_n_terms": 1})) is None
    assert row_to_spectrum_fit(pd.Series({"meta_id": 1})) is None


def test_plot_spectra_for_meta_ids_overlay() -> None:
    matplotlib = pytest.importorskip("matplotlib")
    matplotlib.use("Agg")
    from lwa_catalog.analyze import plot_spectra_for_meta_ids

    rows = []
    for mid, s0 in ((10, 1.0), (11, 2.0)):
        row = {
            "meta_id": mid,
            "Total_flux_46MHz": s0,
            "E_Total_flux_46MHz": 0.05 * s0,
            "n_confused_46MHz": 1,
            "Total_flux_73MHz": s0 * (73 / 46) ** -0.7,
            "E_Total_flux_73MHz": 0.05 * s0,
            "n_confused_73MHz": 1,
            "spec_model_n_terms": 2,
            "spec_model_bic": 1.0,
            "spec_model_chi2_red": 0.5,
            "spec_model_n_flux": 2,
            "spec_model_a0": float(np.log(s0 * (55 / 46) ** -0.7)),
            "spec_model_a1": -0.7,
            "spec_model_a2": float("nan"),
            "spec_model_a3": float("nan"),
            "spec_model_nu0_mhz": SUBBAND_REF_FREQ_MHZ,
        }
        rows.append(row)
    meta = pd.DataFrame(rows)
    fig, used = plot_spectra_for_meta_ids(
        [10, 11, 999],
        meta,
        max_n=10,
        layout="overlay",
    )
    assert fig is not None
    assert used == [10, 11]
    fig2, used2 = plot_spectra_for_meta_ids([10], meta, layout="gallery", max_n=1)
    assert fig2 is not None
    assert used2 == [10]
