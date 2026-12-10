"""Tests for ATNF Pulsar Catalogue cross-match."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from lwa_catalog.analyze.associations import (
    ASSOCIATION_SPEC_ATNF,
    association_rows_from_match,
    harmonize_class_native,
)
from lwa_catalog.analyze.atnf import (
    AtnfMatchConfig,
    download_atnf_catalog,
    load_atnf_catalog,
    match_catalog_to_atnf,
    select_unique_atnf_matches,
    summarize_atnf_match,
)
from lwa_catalog.analyze.crossmatch_radius import LWA_CROSSMATCH_RADIUS_BEAM
from lwa_catalog.analyze.puma_bayes import PumaBayesConfig


def _write_mini_atnf_db(path: Path) -> None:
    """Two equatorial pulsars near (10°, +25°) and one far south."""
    text = """#CATALOGUE test
#
PSRJ     J0040+2500
RAJ      00:40:00.0               1
DECJ     +25:00:00.0              1
P0       0.5
DM       10.0
TYPE     RADIO
@
PSRJ     J0040+2501
RAJ      00:40:02.4               1
DECJ     +25:00:00.0              1
P0       0.2
DM       12.0
@
PSRJ     J0040-4000
RAJ      00:40:00.0               1
DECJ     -40:00:00.0              1
P0       1.0
DM       50.0
@
"""
    path.write_text(text, encoding="latin1")


def _write_mini_atnf_parquet(path: Path) -> None:
    pd.DataFrame(
        {
            "Name": ["J0040+2500", "J0040+2501", "J0040-4000"],
            "PSRJ": ["J0040+2500", "J0040+2501", "J0040-4000"],
            "RA": [10.0, 10.01, 10.0],
            "DEC": [25.0, 25.0, -40.0],
            "P0_s": [0.5, 0.2, 1.0],
            "DM": [10.0, 12.0, 50.0],
            "Type": ["RADIO", "", ""],
        }
    ).to_parquet(path, index=False)


def _meta_row(
    *,
    meta_id: int = 0,
    ra: float = 10.0,
    dec: float = 25.0,
    bmaj: float = 0.5,
) -> dict:
    return {
        "meta_id": meta_id,
        "RA": ra,
        "DEC": dec,
        "BMAJ_match": bmaj,
        "bands_present": "73MHz",
        "Peak_flux": 1.0,
        "origin_band": "73MHz",
    }


def test_load_atnf_catalog_db(tmp_path: Path) -> None:
    db = tmp_path / "psrcat.db"
    _write_mini_atnf_db(db)
    df = load_atnf_catalog(db)
    assert len(df) == 3
    assert set(
        ["RA", "DEC", "Name", "E_RA", "E_DEC", "RA_error", "Dec_error", "class_native"]
    ).issubset(df.columns)
    assert (df["class_native"] == "pulsar").all()
    row = df.loc[df["Name"] == "J0040+2500"].iloc[0]
    assert abs(float(row["RA"]) - 10.0) < 0.01
    assert abs(float(row["DEC"]) - 25.0) < 0.01
    # RAJ 00:40:00.0 ±1 last digit → 0.1 s of time; DecJ ±1 → 0.1 arcsec.
    assert abs(float(row["RA_error"]) - 0.1) < 1e-9
    assert abs(float(row["Dec_error"]) - 0.1) < 1e-9
    assert abs(float(row["E_RA"]) - (0.1 * 15.0 / 3600.0)) < 1e-12
    assert abs(float(row["E_DEC"]) - (0.1 / 3600.0)) < 1e-12


def test_load_atnf_accepts_heasarc_error_columns(tmp_path: Path) -> None:
    path = tmp_path / "atnf.parquet"
    pd.DataFrame(
        {
            "Name": ["J0040+2500"],
            "RA": [10.0],
            "DEC": [25.0],
            "RA_error": [0.2],  # seconds of time
            "Dec_error": [0.5],  # arcsec
        }
    ).to_parquet(path, index=False)
    df = load_atnf_catalog(path)
    assert abs(float(df.iloc[0]["E_RA"]) - (0.2 * 15.0 / 3600.0)) < 1e-12
    assert abs(float(df.iloc[0]["E_DEC"]) - (0.5 / 3600.0)) < 1e-12


def test_load_atnf_catalog_parquet(tmp_path: Path) -> None:
    path = tmp_path / "atnf.parquet"
    _write_mini_atnf_parquet(path)
    df = load_atnf_catalog(path)
    assert len(df) == 3
    assert df.loc[df["Name"] == "J0040+2500", "class_native"].iloc[0] == "pulsar"


def test_load_atnf_missing_file(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError, match="ATNF catalog not found"):
        load_atnf_catalog(tmp_path / "missing.db")


def test_download_atnf_catalog_skips_existing(tmp_path: Path) -> None:
    db = tmp_path / "psrcat.db"
    _write_mini_atnf_db(db)
    out = download_atnf_catalog(dest=db, force=False)
    assert out == db
    assert out.is_file()


def test_match_catalog_to_atnf_unique_hit(tmp_path: Path) -> None:
    path = tmp_path / "atnf.parquet"
    _write_mini_atnf_parquet(path)
    atnf = load_atnf_catalog(path)
    atnf = atnf.loc[atnf["Name"] == "J0040+2500"].reset_index(drop=True)
    meta = pd.DataFrame([_meta_row(meta_id=7, ra=10.0, dec=25.0, bmaj=0.5)])
    result = match_catalog_to_atnf(
        meta,
        atnf=atnf,
        config=AtnfMatchConfig(
            catalog_path=path,
            lwa_radius=LWA_CROSSMATCH_RADIUS_BEAM,
        ),
    )
    assert int(result.summary["n_meta_matched"]) == 1
    assert int(result.meta_flags.iloc[0]["n_atnf"]) == 1
    assert int(select_unique_atnf_matches(result.meta_flags).iloc[0]["meta_id"]) == 7
    text = summarize_atnf_match(result)
    assert "ATNF" in text


def test_match_dec_footprint_excludes_south(tmp_path: Path) -> None:
    path = tmp_path / "atnf.parquet"
    _write_mini_atnf_parquet(path)
    atnf = load_atnf_catalog(path)
    meta = pd.DataFrame([_meta_row(meta_id=1, ra=10.0, dec=25.0, bmaj=0.5)])
    result = match_catalog_to_atnf(meta, atnf=atnf, config=AtnfMatchConfig(catalog_path=path))
    names = set(result.atnf_footprint["Name"].astype(str))
    assert "J0040-4000" not in names
    assert "J0040+2500" in names


def test_association_rows_puma_and_harmonize(tmp_path: Path) -> None:
    path = tmp_path / "atnf.parquet"
    _write_mini_atnf_parquet(path)
    atnf = load_atnf_catalog(path)
    atnf = atnf.loc[atnf["Name"] == "J0040+2500"].reset_index(drop=True)
    meta = pd.DataFrame([_meta_row(meta_id=3, ra=10.0, dec=25.0, bmaj=0.5)])
    result = match_catalog_to_atnf(meta, atnf=atnf, config=AtnfMatchConfig(catalog_path=path))
    rows = association_rows_from_match(
        result.meta_flags,
        result.atnf_footprint,
        ASSOCIATION_SPEC_ATNF,
        ranking="puma",
        puma_config=PumaBayesConfig(prob_thresh=0.5),
        prob_thresh=0.5,
    )
    assert len(rows) == 1
    assert rows.iloc[0]["catalog"] == "ATNF"
    assert rows.iloc[0]["ref_id"] == "J0040+2500"
    assert rows.iloc[0]["class_native"] == "pulsar"
    assert np.isfinite(float(rows.iloc[0]["puma_p"]))
    assert harmonize_class_native("ATNF", "pulsar") == "pulsar"
    assert ASSOCIATION_SPEC_ATNF.catalog == "ATNF"
