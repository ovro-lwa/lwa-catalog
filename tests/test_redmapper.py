"""Tests for DES Y1 redMaPPer galaxy-cluster cross-match."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest
from astropy.table import Table

from lwa_catalog.analyze.associations import (
    ASSOCIATION_SPEC_REDMAPPER,
    association_rows_from_match,
    harmonize_class_native,
)
from lwa_catalog.analyze.crossmatch_radius import (
    LWA_CROSSMATCH_RADIUS_BEAM,
    REDMAPPER_REFERENCE_RADIUS_BEAM,
)
from lwa_catalog.analyze.redmapper import (
    RedmapperMatchConfig,
    filter_redmapper_footprint,
    load_redmapper_catalog,
    match_catalog_to_redmapper,
    select_unique_redmapper_matches,
    summarize_redmapper_match,
)


def _write_mini_redmapper_fits(path) -> None:
    table = Table(
        {
            "ID": [1, 2, 3],
            "NAME": ["RMJ120000.0+400000.0", "RMJ120100.0+400000.0", "RMJ003000.0-500000.0"],
            "RA": [180.0, 180.5, 7.5],
            "DEC": [40.0, 40.0, -50.0],
            "Z_LAMBDA": [0.25, 0.30, 0.40],
            "Z_LAMBDA_ERR": [0.01, 0.01, 0.01],
            "LAMBDA": [40.0, 25.0, 80.0],
            "LAMBDA_ERR": [2.0, 2.0, 3.0],
            "S": [1.0, 1.0, 1.0],
            "Z_SPEC": [-1.0, -1.0, 0.41],
            "COADD_OBJECTS_ID": [10, 20, 30],
            "ZLUM": [1.0, 1.0, 1.0],
        }
    )
    table.write(path, format="fits", overwrite=True)


def _meta_row(*, meta_id: int, ra: float, dec: float, bmaj: float = 0.2) -> dict:
    return {
        "meta_id": meta_id,
        "RA": ra,
        "DEC": dec,
        "BMAJ_match": bmaj,
        "bands_present": "73MHz",
        "Peak_flux": 1.0,
        "origin_band": "73MHz",
    }


def test_load_redmapper_catalog_fits(tmp_path) -> None:
    path = tmp_path / "redmapper_mini.fits"
    _write_mini_redmapper_fits(path)
    df = load_redmapper_catalog(path)
    assert len(df) == 3
    assert "RA" in df.columns and "DEC" in df.columns
    assert "R_LAMBDA_ARCMIN" in df.columns
    assert float(df["BMAJ"].iloc[0]) > 0.0
    assert df["class_native"].iloc[0] == "cluster"
    assert df["NAME"].iloc[0].startswith("RMJ")


def test_load_redmapper_missing_file(tmp_path) -> None:
    with pytest.raises(FileNotFoundError, match="redMaPPer catalog not found"):
        load_redmapper_catalog(tmp_path / "missing.fits")


def test_filter_redmapper_footprint(tmp_path) -> None:
    path = tmp_path / "redmapper_mini.fits"
    _write_mini_redmapper_fits(path)
    df = load_redmapper_catalog(path)
    rich = filter_redmapper_footprint(df, min_lambda=50.0)
    assert len(rich) == 1
    assert float(rich["LAMBDA"].iloc[0]) == pytest.approx(80.0)
    north = filter_redmapper_footprint(df, dec_min_deg=-10.0)
    assert len(north) == 2


def test_match_catalog_to_redmapper(tmp_path) -> None:
    path = tmp_path / "redmapper_mini.fits"
    _write_mini_redmapper_fits(path)
    ref = load_redmapper_catalog(path)
    meta = pd.DataFrame(
        [
            _meta_row(meta_id=1, ra=180.0, dec=40.0),
            _meta_row(meta_id=2, ra=0.0, dec=-20.0),
        ]
    )
    result = match_catalog_to_redmapper(
        meta,
        redmapper=ref,
        config=RedmapperMatchConfig(
            catalog_path=path,
            lwa_radius=LWA_CROSSMATCH_RADIUS_BEAM,
            reference_radius=REDMAPPER_REFERENCE_RADIUS_BEAM,
        ),
    )
    assert result.summary["n_redmapper_footprint"] == 3
    assert int(result.meta_flags.loc[0, "n_redmapper"]) >= 1
    assert int(result.meta_flags.loc[1, "n_redmapper"]) == 0
    unique = select_unique_redmapper_matches(result.meta_flags)
    assert len(unique) >= 1
    text = summarize_redmapper_match(result)
    assert "redMaPPer" in text
    assert np.isfinite(float(result.redmapper_footprint["POS_ERR"].iloc[0]))

    rows = association_rows_from_match(
        result.meta_flags,
        result.redmapper_footprint,
        ASSOCIATION_SPEC_REDMAPPER,
    )
    assert not rows.empty
    assert (rows["catalog"] == "RedMaPPer").all()
    assert (rows["class_native"] == "cluster").all()
    assert harmonize_class_native("RedMaPPer", "cluster") == "cluster"
