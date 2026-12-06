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


def test_dsa_injection_index_roundtrip_and_limits() -> None:
    import numpy as np

    from lwa_catalog.analyze.cluster_spectral import (
        dsa_injection_index,
        dsa_mach_from_injection_index,
    )

    mach = np.array([1.5, 2.0, 3.0, 5.0])
    alpha = dsa_injection_index(mach)
    assert alpha[1] == pytest.approx(-(4 + 1) / (4 - 1) + 0.5)
    assert np.all(alpha < -0.5)
    assert np.allclose(dsa_mach_from_injection_index(alpha), mach)
    assert np.isnan(dsa_injection_index(1.0))
    assert np.isnan(dsa_mach_from_injection_index(-0.4))
    assert dsa_injection_index(1e4) == pytest.approx(-0.5, abs=1e-6)


def test_sound_speed_and_mt_temperature() -> None:
    from lwa_catalog.analyze.cluster_spectral import (
        cluster_sound_speed_kms,
        infall_mach_number,
        mt_temperature_kev,
    )

    assert float(cluster_sound_speed_kms(5.0)) == pytest.approx(1154.0, rel=0.01)
    # Arnaud+05 pivot: 3.84e14 Msun at z=0 ↔ 5 keV.
    assert float(mt_temperature_kev(3.84, 0.0)) == pytest.approx(5.0)
    mach, v, c_s = infall_mach_number(5.0, 1.2, 5.0, preshock_t_frac=1.0)
    assert float(v) == pytest.approx(1893.0, rel=0.01)
    assert float(mach) == pytest.approx(float(v / c_s))


def test_build_cluster_parameter_table_prefers_xu2022() -> None:
    import numpy as np

    from lwa_catalog.analyze.cluster_spectral import build_cluster_parameter_table

    assoc = pd.DataFrame(
        {
            "meta_id": [1, 1, 2],
            "catalog": ["Xu2022", "MCXC", "MCXC"],
            "ref_id": ["7", "A2199", "A0115"],
            "sep_arcsec": [30.0, 20.0, 60.0],
            "class_native_detail": [
                None,
                "A2199 | MCXC J1628.6+3932",
                "A0115 | MCXC J0055.9+2622",
            ],
        }
    )
    xu = pd.DataFrame(
        {
            "RXGCC": [7],
            "z": [0.03],
            "M500": [3.7],
            "R500_Mpc": [1.08],
            "R500_arcmin": [29.4],
            "L500": [2.3],
            "TX": [4.9],
        }
    )
    mcxc = pd.DataFrame(
        {
            "MCXC": ["J1628.6+3932", "J0055.9+2622"],
            "z": [0.03, 0.19],
            "M500": [3.5, 6.0],
            "R500_Mpc": [1.05, 1.2],
            "L500": [2.0, 4.9],
        }
    )
    t = build_cluster_parameter_table(assoc, mcxc=mcxc, xu2022=xu).set_index("meta_id")
    assert t.loc[1, "param_source"] == "Xu2022"
    assert t.loc[1, "cluster_name"] == "A2199"
    assert t.loc[1, "kT"] == pytest.approx(4.9)
    assert t.loc[1, "sep_r500"] == pytest.approx(0.5 / 29.4)
    assert t.loc[2, "param_source"] == "MCXC"
    assert t.loc[2, "kT_source"].startswith("M-T")
    assert np.isfinite(t.loc[2, "R500_arcmin"])
    assert np.all(t["alpha_int_pred"] == t["alpha_inj_pred"] - 0.5)


def test_spearman_correlation_table() -> None:
    import numpy as np

    from lwa_catalog.analyze.cluster_spectral import spearman_correlation_table

    x = np.arange(10.0)
    df = pd.DataFrame({"x": x, "y": -x, "y2": np.r_[x[:3], [np.nan] * 7]})
    tbl = spearman_correlation_table(df, ["x"], ["y", "y2"]).set_index("alpha")
    assert tbl.loc["y", "spearman_rho"] == pytest.approx(-1.0)
    assert tbl.loc["y2", "n"] == 3
    assert np.isnan(tbl.loc["y2", "spearman_rho"])


def test_largest_mcxc_lwa_size_table() -> None:
    import numpy as np

    from lwa_catalog.analyze.cluster_spectral import largest_mcxc_lwa_size_table

    mcxc = pd.DataFrame(
        {
            "MCXC": ["J1230.7+1220", "J0319.7+4130", "J1628.6+3932"],
            "common_name": ["Virgo", "A0426", "A2199"],
            "RA": [187.7, 49.95, 247.16],
            "DEC": [12.3, 41.5, 39.5],
            "z": [0.0036, 0.0179, 0.0302],
            "R500_Mpc": [0.75, 1.29, 1.0],
        }
    )
    base = {"bands_present": "82MHz", "Peak_flux": 1.0, "origin_band": "82MHz"}
    meta = pd.DataFrame(
        [
            {
                **base,
                "meta_id": 12,
                "RA": 187.70,
                "DEC": 12.38,
                "BMAJ_match": 0.5,
                "Maj": 0.18,
                "Min": 0.14,
                "DC_Maj": 0.12,
                "BMAJ_precise": 0.14,
                "astrometry_band": "82MHz",
            },
            {
                **base,
                "meta_id": 13,
                "RA": 188.9,
                "DEC": 12.3,
                "BMAJ_match": 0.5,
                "Maj": 0.13,
                "Min": 0.12,
                "DC_Maj": 0.0,
                "BMAJ_precise": 0.13,
                "astrometry_band": "82MHz",
            },
            {
                **base,
                "meta_id": 7,
                "RA": 49.95,
                "DEC": 41.51,
                "BMAJ_match": 0.5,
                "Maj": 0.125,
                "Min": 0.1,
                "DC_Maj": 0.0,
                "BMAJ_precise": 0.12,
                "astrometry_band": "82MHz",
            },
        ]
    )
    t = largest_mcxc_lwa_size_table(mcxc, meta, top_n=2, dec_min=None)
    assert list(t["common_name"]) == ["Virgo", "A0426"]
    assert t["theta500_arcmin"].is_monotonic_decreasing
    v = t.iloc[0]
    assert v["meta_id"] == 12
    assert v["n_lwa_within_theta500"] == 2
    assert v["Maj_arcmin"] == pytest.approx(0.18 * 60)
    assert v["beam_arcmin"] == pytest.approx(0.14 * 60)
    assert v["Maj_over_beam"] == pytest.approx(0.18 / 0.14)
    assert v["lwa_over_cluster_diam"] == pytest.approx(0.18 * 60 / (2 * v["theta500_arcmin"]))
    assert bool(v["resolved"])
    assert not bool(t.iloc[1]["resolved"])
    assert np.isfinite(t.iloc[1]["DC_Maj_kpc"])
