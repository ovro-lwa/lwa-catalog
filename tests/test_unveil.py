"""Tests for UNVEIL (UNIONS–VLASS) optical-ID cross-match."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from lwa_catalog.analyze.associations import (
    ASSOCIATION_SPEC_UNVEIL,
    association_rows_from_match,
    harmonize_class_native,
)
from lwa_catalog.analyze.crossmatch_radius import (
    LWA_CROSSMATCH_RADIUS_BEAM,
    UNVEIL_REFERENCE_RADIUS_LOCALIZATION,
    CrossmatchRadiusSpec,
)
from lwa_catalog.analyze.unveil import (
    UnveilMatchConfig,
    derive_unveil_class_primary,
    load_unveil_catalog,
    match_catalog_to_unveil,
    select_unique_unveil_matches,
    select_unique_vlass_lwa_rows,
    summarize_unveil_match,
    unveil_parquet_cache_path,
)


def _mini_unveil_csv(path) -> None:
    """Write a tiny Zenodo-shaped CSV for loader tests."""
    df = pd.DataFrame(
        {
            "Component_name_vlass": [
                "VLASS2QLCIR J120000.00+400000.0",
                "VLASS2QLCIR J120012.00+400000.0",
                "VLASS2QLCIR J004000.00+000000.0",
            ],
            "RA_vlass": [180.0, 180.05, 10.0],
            "DEC_vlass": [40.0, 40.0, 0.0],
            "E_RA_vlass": [0.0002, 0.0002, 0.0002],
            "E_DEC_vlass": [0.0002, 0.0002, 0.0002],
            "ALPHA_J2000_unions": [180.001, 180.051, 10.001],
            "DELTA_J2000_unions": [40.001, 40.001, 0.001],
            # Row 0: valid z + luminous → agn; row 1: valid z faint → galaxy;
            # row 2: no valid z, radio-loud r_obs → agn.
            "flag_z_photo": [0, 0, -1],
            "luminosity_1p4": [1.5e24, 1.0e23, 1.0e30],
            "r_obs": [0.5, 0.5, 2.0],
            "z_ref": [0.5, 0.1, np.nan],
            "extended": [0, 0, 1],
            "sep_guc_vlass": [0.5, 0.4, 0.8],
        }
    )
    df.to_csv(path, index=False)


def _meta_row(
    *,
    meta_id: int,
    ra: float,
    dec: float,
    bmaj: float = 0.2,
    n_assoc_vlass: int = 1,
    n_confused_vlass: int = 1,
) -> dict:
    return {
        "meta_id": meta_id,
        "RA": ra,
        "DEC": dec,
        "BMAJ_match": bmaj,
        "bands_present": "73MHz",
        "Peak_flux": 1.0,
        "origin_band": "73MHz",
        "n_assoc_VLASS": n_assoc_vlass,
        "n_confused_VLASS": n_confused_vlass,
    }


def test_derive_unveil_class_primary() -> None:
    assert derive_unveil_class_primary(0, 2e24, 0.0) == "agn"
    assert derive_unveil_class_primary(1, 1e23, 3.0) == "galaxy"
    assert derive_unveil_class_primary(-1, 1e30, 2.0) == "agn"
    assert derive_unveil_class_primary(-1, 1e30, 0.5) == "galaxy"


def test_load_unveil_catalog_csv_and_parquet_cache(tmp_path) -> None:
    path = tmp_path / "unveil_radio_galaxy_catalog.csv"
    _mini_unveil_csv(path)
    df = load_unveil_catalog(path, use_parquet_cache=True)
    assert len(df) == 3
    assert "RA" in df.columns and "DEC" in df.columns
    assert df["class_primary"].tolist() == ["agn", "galaxy", "agn"]
    assert df.loc[0, "Component_name_vlass"].startswith("VLASS2")
    cache = unveil_parquet_cache_path(path)
    assert cache.is_file()

    # Second load should prefer Parquet and stay normalized.
    again = load_unveil_catalog(path, use_parquet_cache=True)
    assert len(again) == 3
    assert again["class_primary"].tolist() == ["agn", "galaxy", "agn"]


def test_load_unveil_missing_file(tmp_path) -> None:
    with pytest.raises(FileNotFoundError, match="UNVEIL catalog not found"):
        load_unveil_catalog(tmp_path / "missing.csv", use_parquet_cache=False)


def test_select_unique_vlass_lwa_rows() -> None:
    meta = pd.DataFrame(
        [
            _meta_row(meta_id=1, ra=180.0, dec=40.0, n_assoc_vlass=1, n_confused_vlass=1),
            _meta_row(meta_id=2, ra=181.0, dec=40.0, n_assoc_vlass=2, n_confused_vlass=1),
            _meta_row(meta_id=3, ra=182.0, dec=40.0, n_assoc_vlass=1, n_confused_vlass=2),
        ]
    )
    kept = select_unique_vlass_lwa_rows(meta)
    assert kept["meta_id"].tolist() == [1]


def test_match_unveil_and_associations(tmp_path) -> None:
    path = tmp_path / "unveil.csv"
    _mini_unveil_csv(path)
    ref = load_unveil_catalog(path, use_parquet_cache=False)
    meta = pd.DataFrame(
        [
            _meta_row(meta_id=1, ra=180.0, dec=40.0),
            _meta_row(meta_id=2, ra=10.0, dec=0.0),
            _meta_row(meta_id=3, ra=0.0, dec=-80.0),
            # Non-unique VLASS — excluded by default filter.
            _meta_row(
                meta_id=4,
                ra=180.05,
                dec=40.0,
                n_assoc_vlass=2,
                n_confused_vlass=1,
            ),
        ]
    )
    result = match_catalog_to_unveil(
        meta,
        unveil=ref,
        config=UnveilMatchConfig(
            catalog_path=path,
            lwa_radius=LWA_CROSSMATCH_RADIUS_BEAM,
            reference_radius=UNVEIL_REFERENCE_RADIUS_LOCALIZATION,
            require_unique_vlass=True,
            use_parquet_cache=False,
        ),
    )
    assert result.summary["n_lwa_input"] == 4
    assert result.summary["n_lwa_target"] == 3
    assert int(result.meta_flags.loc[0, "n_unveil"]) >= 1
    unique = select_unique_unveil_matches(result.meta_flags)
    assert len(unique) >= 1
    text = summarize_unveil_match(result)
    assert "UNVEIL footprint" in text

    rows = association_rows_from_match(
        result.meta_flags, result.unveil_footprint, ASSOCIATION_SPEC_UNVEIL
    )
    assert not rows.empty
    assert set(rows["catalog"]) == {"UNVEIL"}
    assert (rows["n_ref"] == 1).all()
    # Stored positions are optical hosts, not VLASS match coords.
    first = rows.iloc[0]
    assert first["ref_id"].startswith("VLASS2")
    assert first["class_native"] in {"agn", "galaxy"}
    optical_ras = {180.001, 180.051, 10.001}
    assert any(float(first["ref_ra"]) == pytest.approx(r, abs=1e-6) for r in optical_ras)
    # Not the VLASS match RA (offset by ~0.001° from optical in fixture).
    assert float(first["ref_ra"]) not in {180.0, 180.05, 10.0}


def test_match_uses_match_ra_dec_over_native(tmp_path) -> None:
    path = tmp_path / "unveil.csv"
    _mini_unveil_csv(path)
    ref = load_unveil_catalog(path, use_parquet_cache=False)
    meta = pd.DataFrame(
        [
            {
                **_meta_row(meta_id=1, ra=179.0, dec=40.0, bmaj=0.01),
                "match_RA": 180.0,
                "match_DEC": 40.0,
                "match_source": "VLASS",
                "match_sigma_deg": 1.0 / 3600.0,
            }
        ]
    )
    tight = CrossmatchRadiusSpec(
        mode="localization",
        sigma_scale=3.0,
        default_arcsec=0.036,
    )
    result = match_catalog_to_unveil(
        meta,
        unveil=ref,
        config=UnveilMatchConfig(
            catalog_path=path,
            lwa_radius=tight,
            reference_radius=UNVEIL_REFERENCE_RADIUS_LOCALIZATION,
            require_unique_vlass=True,
            use_parquet_cache=False,
        ),
    )
    assert int(result.meta_flags.loc[0, "n_unveil"]) >= 1

    meta_native = pd.DataFrame(
        [_meta_row(meta_id=1, ra=179.0, dec=40.0, bmaj=0.01)]
    )
    meta_native["match_sigma_deg"] = [1.0 / 3600.0]
    miss = match_catalog_to_unveil(
        meta_native,
        unveil=ref,
        config=UnveilMatchConfig(
            catalog_path=path,
            lwa_radius=tight,
            reference_radius=UNVEIL_REFERENCE_RADIUS_LOCALIZATION,
            require_unique_vlass=True,
            use_parquet_cache=False,
        ),
    )
    assert int(miss.meta_flags.loc[0, "n_unveil"]) == 0


def test_harmonize_unveil_classes() -> None:
    assert harmonize_class_native("UNVEIL", "agn") == "agn"
    assert harmonize_class_native("UNVEIL", "galaxy") == "galaxy"
    assert harmonize_class_native("UNVEIL", "") == "galaxy"
    assert ASSOCIATION_SPEC_UNVEIL.catalog == "UNVEIL"
    assert ASSOCIATION_SPEC_UNVEIL.ref_ra_column == "ALPHA_J2000_unions"
