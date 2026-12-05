"""Tests for MCXC common-name cluster cross-match."""

from __future__ import annotations

from pathlib import Path

import pandas as pd
import pytest

from lwa_catalog.analyze.associations import (
    ASSOCIATION_SPEC_MCXC,
    association_rows_from_match,
    harmonize_class_native,
)
from lwa_catalog.analyze.cluster_spectral import (
    association_markdown,
    preferred_cluster_display_name,
)
from lwa_catalog.analyze.mcxc import (
    McxcMatchConfig,
    load_mcxc_catalog,
    match_catalog_to_mcxc,
    preferred_mcxc_common_name,
    select_unique_mcxc_matches,
    summarize_mcxc_match,
)
from lwa_catalog.constants import MCXC_DEFAULT_MATCH_ARCMIN


def _pad(text: str, width: int) -> str:
    return text.ljust(width)[:width]


def _write_mini_mcxc(path: Path) -> None:
    """Write three fixed-width MCXC rows (VizieR J/A+A/534/A109 layout)."""
    rows = [
        # MCXC, OName, AName, RAdeg, DEdeg, z, Cat — byte positions from ReadMe.
        (
            "J1144.6+1945",
            "A1367",
            "A1367",
            176.152,
            19.759,
            0.0220,
            "BCS",
        ),
        (
            "J1259.7+2756",
            "RXC J1259.7+2756",
            "Coma",
            194.929,
            27.939,
            0.0231,
            "NORAS/REFLEX",
        ),
        (
            "J0000.4-0237",
            "RXC J0000.4-0237",
            "",
            0.103,
            -2.625,
            0.0379,
            "SGP",
        ),
    ]
    lines: list[str] = []
    for mcxc, oname, aname, ra, dec, z, cat in rows:
        # Build a 323-char record with only the fields we parse.
        buf = [" "] * 323
        buf[0:12] = list(_pad(mcxc, 12))
        buf[13:31] = list(_pad(oname, 18))
        buf[32:86] = list(_pad(aname, 54))
        buf[108:115] = list(f"{ra:7.3f}")
        buf[116:123] = list(f"{dec:7.3f}")
        buf[140:146] = list(f"{z:6.4f}")
        buf[147:159] = list(_pad(cat, 12))
        lines.append("".join(buf))
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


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


def test_preferred_mcxc_common_name() -> None:
    assert preferred_mcxc_common_name("A1367, Coma", "RXC J1", "J1") == "A1367"
    assert preferred_mcxc_common_name("Coma", "RXC J1259.7+2756", "J1259.7+2756") == "Coma"
    assert preferred_mcxc_common_name("", "RXC J0000.4-0237", "J0000.4-0237") == "RXC J0000.4-0237"
    assert preferred_mcxc_common_name("nan", "None", "J0001.0+0000") == "MCXC J0001.0+0000"


def test_load_mcxc_catalog(tmp_path: Path) -> None:
    path = tmp_path / "mcxc.dat"
    _write_mini_mcxc(path)
    df = load_mcxc_catalog(path)
    assert len(df) == 3
    assert list(df["common_name"]) == ["A1367", "Coma", "RXC J0000.4-0237"]
    assert (df["class_native"] == "cluster").all()
    assert float(df["BMAJ"].iloc[0]) == pytest.approx(MCXC_DEFAULT_MATCH_ARCMIN / 60.0)
    assert "nan" not in set(df["common_name"])
    assert "nan" not in set(df["AName"])


def test_load_mcxc_missing_file(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError, match="MCXC catalog not found"):
        load_mcxc_catalog(tmp_path / "missing.dat")


def test_match_catalog_to_mcxc(tmp_path: Path) -> None:
    path = tmp_path / "mcxc.dat"
    _write_mini_mcxc(path)
    ref = load_mcxc_catalog(path)
    meta = pd.DataFrame(
        [
            _meta_row(meta_id=1, ra=176.152, dec=19.759),
            _meta_row(meta_id=2, ra=0.0, dec=-20.0),
        ]
    )
    result = match_catalog_to_mcxc(
        meta,
        mcxc=ref,
        config=McxcMatchConfig(catalog_path=path),
    )
    assert int(result.summary["n_meta_matched"]) == 1
    unique = select_unique_mcxc_matches(result.meta_flags)
    assert list(unique["meta_id"]) == [1]
    text = summarize_mcxc_match(result)
    assert "MCXC footprint" in text

    rows = association_rows_from_match(
        result.meta_flags,
        result.mcxc_footprint,
        ASSOCIATION_SPEC_MCXC,
    )
    assert len(rows) == 1
    assert rows.iloc[0]["ref_id"] == "A1367"
    assert rows.iloc[0]["class_native"] == "cluster"
    assert "A1367" in str(rows.iloc[0].get("class_native_detail", ""))
    assert harmonize_class_native("MCXC", "cluster") == "cluster"


def test_preferred_cluster_display_name_prefers_mcxc() -> None:
    assoc = pd.DataFrame(
        [
            {
                "meta_id": 10,
                "catalog": "Xu2022",
                "ref_id": "42",
                "class_native": "G",
                "class_harmonized": "cluster",
            },
            {
                "meta_id": 10,
                "catalog": "MCXC",
                "ref_id": "Coma",
                "class_native": "cluster",
                "class_harmonized": "cluster",
                "class_native_detail": "Coma | RXC J1259.7+2756",
            },
            {
                "meta_id": 10,
                "catalog": "RedMaPPer",
                "ref_id": "RMJ1259",
                "class_native": "cluster",
                "class_harmonized": "cluster",
            },
        ]
    )
    assert preferred_cluster_display_name(assoc, 10) == "Coma"
    md = association_markdown(assoc, pd.DataFrame(), 10)
    assert md.startswith("**Coma**")
    assert "`MCXC`: `Coma`" in md
