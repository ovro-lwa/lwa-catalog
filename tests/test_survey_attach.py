"""Tests for photometric survey attach onto LWA metacatalogs."""

from __future__ import annotations

import numpy as np
import pandas as pd

from lwa_catalog.analyze.crossmatch_radius import CrossmatchRadiusSpec
from lwa_catalog.analyze.survey_attach import (
    CASCADE_SURVEY_BANDS,
    attach_radio_surveys_to_metacatalog,
    attach_survey_to_metacatalog,
    normalize_survey_band_catalog,
)
from lwa_catalog.constants import (
    LODES_BMAJ_DEG,
    NVSS_BMAJ_DEG,
    RACS_BMAJ_DEG,
    VLASS_BMAJ_DEG,
    VLSSR_BMAJ_DEG,
)


def _meta_row(
    *,
    ra: float = 10.0,
    dec: float = 20.0,
    bmaj: float = 0.5,
    bands_present: str = "82MHz,18MHz",
    origin_band: str = "82MHz",
) -> dict:
    return {
        "meta_id": 0,
        "RA": ra,
        "DEC": dec,
        "Maj": 0.2,
        "Min": 0.1,
        "PA": 0.0,
        "BMAJ_match": bmaj,
        "origin_band": origin_band,
        "astrometry_band": origin_band,
        "bands_present": bands_present,
        "Peak_flux_82MHz": 2.0,
        "Peak_flux_18MHz": 1.0,
    }


def test_normalize_survey_maps_nvss_peak_intensity() -> None:
    raw = pd.DataFrame(
        {
            "RA": [10.0],
            "DEC": [20.0],
            "Peak_intensity": [0.05],
            "Field": ["C0100P20"],
        }
    )
    out = normalize_survey_band_catalog(raw)
    assert float(out.iloc[0]["Peak_flux"]) == 0.05
    assert float(out.iloc[0]["Total_flux"]) == 0.05
    assert out.iloc[0]["source_file"] == "C0100P20"


def test_attach_survey_does_not_seed_unmatched_or_rewrite_astrometry() -> None:
    meta = pd.DataFrame([_meta_row()])
    nvss = pd.DataFrame(
        [
            {
                "RA": 10.01,
                "DEC": 20.0,
                "Peak_intensity": 0.04,
                "BMAJ": NVSS_BMAJ_DEG,
                "Field": "hit",
            },
            {
                "RA": 80.0,
                "DEC": 0.0,
                "Peak_intensity": 9.0,
                "BMAJ": NVSS_BMAJ_DEG,
                "Field": "miss",
            },
        ]
    )
    out = attach_survey_to_metacatalog(
        meta,
        nvss,
        "NVSS",
        lwa_radius=CrossmatchRadiusSpec(mode="fixed", fixed_arcsec=1800.0),
        reference_radius=CrossmatchRadiusSpec(mode="fixed", fixed_arcsec=45.0),
        footprint_filter=False,
    )
    assert len(out) == 1
    row = out.iloc[0]
    assert float(row["RA"]) == 10.0
    assert row["origin_band"] == "82MHz"
    assert row["astrometry_band"] == "82MHz"
    assert float(row["BMAJ_match"]) == 0.5
    assert int(row["n_assoc_NVSS"]) == 1
    assert float(row["Peak_flux_NVSS"]) == 0.04
    present = str(row["bands_present"]).split(",")
    assert "82MHz" in present
    assert "18MHz" in present
    assert "NVSS" in present


def test_attach_survey_picks_brightest_total_when_available() -> None:
    meta = pd.DataFrame([_meta_row(bmaj=1.0)])
    vlass = pd.DataFrame(
        [
            {
                "RA": 10.02,
                "DEC": 20.0,
                "Peak_flux": 0.9,
                "Total_flux": 0.2,
                "BMAJ": VLASS_BMAJ_DEG,
            },
            {
                "RA": 10.03,
                "DEC": 20.0,
                "Peak_flux": 0.1,
                "Total_flux": 0.8,
                "BMAJ": VLASS_BMAJ_DEG,
            },
        ]
    )
    out = attach_survey_to_metacatalog(
        meta,
        vlass,
        "VLASS",
        lwa_radius=CrossmatchRadiusSpec(mode="fixed", fixed_arcsec=3600.0),
        reference_radius=CrossmatchRadiusSpec(mode="fixed", fixed_arcsec=2.5),
        footprint_filter=False,
        ranking="peak_flux",
    )
    row = out.iloc[0]
    assert int(row["n_assoc_VLASS"]) == 2
    assert float(row["Total_flux_VLASS"]) == 0.8
    assert float(row["Peak_flux_VLASS"]) == 0.1


def test_attach_survey_picks_brightest_of_multiple_hits() -> None:
    meta = pd.DataFrame([_meta_row(bmaj=1.0)])
    nvss = pd.DataFrame(
        [
            {"RA": 10.02, "DEC": 20.0, "Peak_intensity": 0.01, "BMAJ": NVSS_BMAJ_DEG},
            {"RA": 10.03, "DEC": 20.0, "Peak_intensity": 0.08, "BMAJ": NVSS_BMAJ_DEG},
        ]
    )
    out = attach_survey_to_metacatalog(
        meta,
        nvss,
        "NVSS",
        lwa_radius=CrossmatchRadiusSpec(mode="fixed", fixed_arcsec=3600.0),
        reference_radius=CrossmatchRadiusSpec(mode="fixed", fixed_arcsec=45.0),
        footprint_filter=False,
        ranking="peak_flux",
    )
    row = out.iloc[0]
    assert int(row["n_assoc_NVSS"]) == 2
    assert float(row["Peak_flux_NVSS"]) == 0.08


def test_attach_survey_puma_prefers_closer_over_brighter() -> None:
    from lwa_catalog.analyze.puma_bayes import PumaBayesConfig

    meta = pd.DataFrame([_meta_row(bmaj=1.0)])
    # Closer faint neighbor vs farther bright neighbor
    nvss = pd.DataFrame(
        [
            {
                "RA": 10.0 + 5.0 / 3600.0,
                "DEC": 20.0,
                "Peak_intensity": 0.01,
                "BMAJ": NVSS_BMAJ_DEG,
            },
            {
                "RA": 10.0 + 80.0 / 3600.0,
                "DEC": 20.0,
                "Peak_intensity": 0.5,
                "BMAJ": NVSS_BMAJ_DEG,
            },
        ]
    )
    out = attach_survey_to_metacatalog(
        meta,
        nvss,
        "NVSS",
        lwa_radius=CrossmatchRadiusSpec(mode="fixed", fixed_arcsec=3600.0),
        reference_radius=CrossmatchRadiusSpec(mode="fixed", fixed_arcsec=45.0),
        footprint_filter=False,
        ranking="puma",
        puma_config=PumaBayesConfig(prob_thresh=0.5),
    )
    row = out.iloc[0]
    assert int(row["n_assoc_NVSS"]) == 2
    assert float(row["Peak_flux_NVSS"]) == 0.01
    assert float(row["puma_p_NVSS"]) >= 0.5


def test_attach_survey_puma_below_threshold_keeps_nan_flux() -> None:
    from lwa_catalog.analyze.puma_bayes import PumaBayesConfig

    meta = pd.DataFrame([_meta_row(bmaj=1.0)])
    # Half-degree offset → Bayes factor underflows to ~0 → P≈0, still inside a
    # huge fixed match gate so n_assoc stays 1.
    nvss = pd.DataFrame(
        [
            {
                "RA": 10.5,
                "DEC": 20.0,
                "Peak_intensity": 0.08,
                "BMAJ": NVSS_BMAJ_DEG,
            },
        ]
    )
    out = attach_survey_to_metacatalog(
        meta,
        nvss,
        "NVSS",
        lwa_radius=CrossmatchRadiusSpec(mode="fixed", fixed_arcsec=7200.0),
        reference_radius=CrossmatchRadiusSpec(mode="fixed", fixed_arcsec=45.0),
        footprint_filter=False,
        ranking="puma",
        puma_config=PumaBayesConfig(prob_thresh=0.8),
    )
    row = out.iloc[0]
    assert int(row["n_assoc_NVSS"]) == 1
    assert np.isnan(float(row["Peak_flux_NVSS"]))
    assert float(row["puma_p_NVSS"]) < 0.8
    assert "NVSS" not in str(row["bands_present"])


def test_attach_survey_default_ranking_is_puma() -> None:
    meta = pd.DataFrame([_meta_row()])
    nvss = pd.DataFrame(
        [
            {
                "RA": 10.01,
                "DEC": 20.0,
                "Peak_intensity": 0.04,
                "BMAJ": NVSS_BMAJ_DEG,
            },
        ]
    )
    out = attach_survey_to_metacatalog(
        meta,
        nvss,
        "NVSS",
        lwa_radius=CrossmatchRadiusSpec(mode="fixed", fixed_arcsec=1800.0),
        reference_radius=CrossmatchRadiusSpec(mode="fixed", fixed_arcsec=45.0),
        footprint_filter=False,
    )
    assert "puma_p_NVSS" in out.columns
    assert float(out.iloc[0]["Peak_flux_NVSS"]) == 0.04


def test_attach_survey_respects_small_match_radius() -> None:
    meta = pd.DataFrame([_meta_row()])
    nvss = pd.DataFrame([{"RA": 10.2, "DEC": 20.0, "Peak_intensity": 0.05, "BMAJ": NVSS_BMAJ_DEG}])
    out = attach_survey_to_metacatalog(
        meta,
        nvss,
        "NVSS",
        lwa_radius=CrossmatchRadiusSpec(mode="fixed", fixed_arcsec=1.0),
        reference_radius=CrossmatchRadiusSpec(mode="fixed", fixed_arcsec=1.0),
        footprint_filter=False,
    )
    row = out.iloc[0]
    assert int(row["n_assoc_NVSS"]) == 0
    assert np.isnan(float(row["Peak_flux_NVSS"]))
    assert "NVSS" not in str(row["bands_present"])


def test_attach_radio_surveys_preserves_row_count_and_lwa_columns() -> None:
    meta = pd.DataFrame(
        [
            _meta_row(),
            _meta_row(ra=50.0, dec=0.0, bands_present="18MHz", origin_band="18MHz"),
        ]
    )
    surveys = {
        "VLASS": pd.DataFrame(
            [
                {
                    "RA": 10.0,
                    "DEC": 20.0,
                    "Peak_flux": 0.02,
                    "Total_flux": 0.03,
                    "BMAJ": VLASS_BMAJ_DEG,
                    "Component_name": "J004000+200000",
                }
            ]
        ),
        "NVSS": pd.DataFrame(
            [
                {
                    "RA": 10.0,
                    "DEC": 20.0,
                    "Peak_intensity": 0.05,
                    "BMAJ": NVSS_BMAJ_DEG,
                }
            ]
        ),
        "VLSSR": pd.DataFrame(
            [
                {
                    "RA": 50.0,
                    "DEC": 0.0,
                    "Peak_flux": 1.2,
                    "BMAJ": VLSSR_BMAJ_DEG,
                }
            ]
        ),
    }
    out = attach_radio_surveys_to_metacatalog(
        meta,
        surveys,
        lwa_radius=CrossmatchRadiusSpec(mode="fixed", fixed_arcsec=1800.0),
        footprint_filter=False,
    )
    assert len(out) == 2
    first = out.iloc[0]
    second = out.iloc[1]
    assert float(first["RA"]) == 10.0
    assert float(second["RA"]) == 50.0
    assert first["astrometry_band"] == "82MHz"
    assert second["astrometry_band"] == "18MHz"
    assert int(first["n_assoc_VLASS"]) == 1
    assert int(first["n_assoc_NVSS"]) == 1
    assert int(first["n_assoc_VLSSR"]) == 0
    assert int(second["n_assoc_VLSSR"]) == 1
    assert "VLASS" in str(first["bands_present"])
    assert "18MHz" in str(second["bands_present"])
    assert "VLSSR" in str(second["bands_present"])


def test_attach_empty_metacatalog_stays_empty() -> None:
    survey = pd.DataFrame([{"RA": 10.0, "DEC": 20.0, "Peak_flux": 1.0, "BMAJ": VLSSR_BMAJ_DEG}])
    out = attach_survey_to_metacatalog(
        pd.DataFrame(),
        survey,
        "VLSSR",
        footprint_filter=False,
    )
    assert len(out) == 0


def test_attach_survey_passes_calibrated_lwa_columns_through() -> None:
    meta = pd.DataFrame(
        [{**_meta_row(), "Peak_flux_cal_82MHz": 6.0, "Total_flux_cal_82MHz": 6.2}]
    )
    vlssr = pd.DataFrame(
        [{"RA": 10.01, "DEC": 20.0, "Peak_flux": 1.2, "BMAJ": VLSSR_BMAJ_DEG}]
    )
    out = attach_survey_to_metacatalog(
        meta,
        vlssr,
        "VLSSR",
        lwa_radius=CrossmatchRadiusSpec(mode="fixed", fixed_arcsec=1800.0),
        reference_radius=CrossmatchRadiusSpec(mode="fixed", fixed_arcsec=80.0),
        footprint_filter=False,
    )
    assert len(out) == 1
    row = out.iloc[0]
    assert float(row["Peak_flux_cal_82MHz"]) == 6.0
    assert float(row["Total_flux_cal_82MHz"]) == 6.2
    assert float(row["Peak_flux_VLSSR"]) == 1.2
    assert "Peak_flux_cal_VLSSR" not in out.columns


def test_cascade_attach_writes_lodess_without_requiring_cascade_membership() -> None:
    """LoDeSS attaches after the PSF cascade even though it is not in CASCADE."""
    assert "LoDeSS" not in CASCADE_SURVEY_BANDS
    meta = pd.DataFrame([_meta_row(ra=10.0, dec=25.0, bmaj=0.5)])
    # Keep survey positions within ~1″ so tightened post-VLSSR bootstrap radii
    # still associate (cascade adopts ~3″ VLSSR / ~1″ RACS localization).
    surveys = {
        "VLSSR": pd.DataFrame(
            [{"RA": 10.0, "DEC": 25.0, "Peak_flux": 2.0, "BMAJ": VLSSR_BMAJ_DEG}]
        ),
        "RACSmid": pd.DataFrame(
            [
                {
                    "RA": 10.0001,
                    "DEC": 25.0,
                    "Peak_flux": 0.3,
                    "Total_flux": 0.35,
                    "E_RA": 0.0002,
                    "E_DEC": 0.0002,
                    "BMAJ": RACS_BMAJ_DEG["RACSmid"],
                    "Name": "RACS-mid-hit",
                }
            ]
        ),
        "LoDeSS": pd.DataFrame(
            [
                {
                    "RA": 10.00005,
                    "DEC": 25.0,
                    "Peak_flux": 0.8,
                    "Total_flux": 1.0,
                    "E_RA": 0.0003,
                    "E_DEC": 0.0003,
                    "BMAJ": LODES_BMAJ_DEG,
                }
            ]
        ),
    }
    out = attach_radio_surveys_to_metacatalog(
        meta,
        surveys,
        lwa_radius=CrossmatchRadiusSpec(mode="fixed", fixed_arcsec=1800.0),
        cascade_bootstrap=True,
        footprint_filter=False,
    )
    assert len(out) == 1
    row = out.iloc[0]
    assert float(row["RA"]) == 10.0
    assert int(row["n_assoc_VLSSR"]) == 1
    assert int(row["n_assoc_RACSmid"]) == 1
    assert int(row["n_assoc_LoDeSS"]) == 1
    assert float(row["Peak_flux_LoDeSS"]) == 0.8
    assert float(row["Total_flux_LoDeSS"]) == 1.0
    assert "LoDeSS" in str(row["bands_present"])
    assert "RACSmid" in str(row["bands_present"])


def test_normalize_survey_maps_name_to_source_file() -> None:
    raw = pd.DataFrame(
        {"RA": [10.0], "DEC": [20.0], "Peak_flux": [0.1], "Name": ["J004000+200000"]}
    )
    out = normalize_survey_band_catalog(raw)
    assert out.iloc[0]["source_file"] == "J004000+200000"
