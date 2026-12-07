"""Tests for broadband index fits and minimum-energy field helpers."""

from __future__ import annotations

import math

import numpy as np
import pandas as pd
import pytest

import lwa_catalog.analyze  # noqa: F401  (import order: avoids analyze<->viz cycle)
from lwa_catalog.analyze import equipartition as eq
from lwa_catalog.analyze.equipartition import (
    classify_alpha,
    equipartition_field_gauss,
    equipartition_table,
    fit_powerlaw_cube,
    source_distances,
    source_sizes_deg,
    spectral_break,
    sphere_volume_cm3,
)
from lwa_catalog.analyze.tevcat_pwn import tevcat_type_group
from lwa_catalog.constants import SUBBAND_BANDS_MHZ, band_frequency_hz


def _kernel_f(x: np.ndarray) -> np.ndarray:
    """Synchrotron kernel ``F(x) = x ∫_x^∞ K_{5/3}`` (numpy-only integral form)."""
    t = np.linspace(0.0, 12.0, 20001)
    x = np.atleast_1d(x)[:, None]
    f = np.cosh(5.0 * t / 3.0) * np.exp(-x * np.cosh(t)) / np.cosh(t)
    return x[:, 0] * np.trapezoid(f, t, axis=1)


@pytest.mark.parametrize("alpha", [-0.5, -0.8, -1.2])
def test_emissivity_coefficient_matches_exact_kernel(alpha: float) -> None:
    """RL79 eq. 6.36 equals the exact kernel integrated over a power law (90° pitch)."""
    q, m, c = eq.Q_ESU, eq.M_E_G, eq.C_CM_S
    nu, b = 1e8, 1e-5
    p = 1.0 - 2.0 * alpha
    g = np.geomspace(1e-1, 1e9, 4000)
    x = 2.0 * np.pi * nu / (1.5 * g**2 * q * b / (m * c))
    power = math.sqrt(3.0) * q**3 * b / (2.0 * np.pi * m * c**2) * _kernel_f(x)
    numeric = 2.0 * np.pi * np.trapezoid(g**-p * power * g, np.log(g))
    analytic = eq.synchrotron_emissivity_per_c(alpha, nu, b, isotropic=False)
    assert numeric == pytest.approx(analytic, rel=5e-3)


def test_isotropic_pitch_factor_matches_integral() -> None:
    th = np.linspace(1e-6, math.pi - 1e-6, 4001)
    for p in (1.4, 2.0, 3.0):
        numeric = np.trapezoid(0.5 * np.sin(th) ** (1.0 + (p + 1.0) / 2.0), th)
        assert eq._isotropic_pitch_factor(p) == pytest.approx(numeric, rel=1e-6)


def _cas_a():
    d = 3.4 * eq.KPC_CM
    lum = 4.0 * math.pi * d**2 * 2720.0 * 1e-23  # 2720 Jy at 1 GHz
    vol = float(sphere_volume_cm3(np.array([5.0 / 60.0]), np.array([d]))[0])
    return lum, vol


def test_equipartition_matches_numerical_minimum_of_total_energy() -> None:
    lum, vol = _cas_a()
    alpha, nu, k = -0.75, 1e9, 1.0
    p = 1.0 - 2.0 * alpha

    def u_tot(b: float) -> float:
        c_norm = (lum / vol) / eq.synchrotron_emissivity_per_c(alpha, nu, b)
        nu_c1 = 3.0 * eq.Q_ESU * b / (4.0 * math.pi * eq.M_E_G * eq.C_CM_S)
        g1, g2 = math.sqrt(1e7 / nu_c1), math.sqrt(1e10 / nu_c1)
        u_e = eq.M_E_G * eq.C_CM_S**2 * c_norm * (g2 ** (2 - p) - g1 ** (2 - p)) / (2 - p)
        return (1.0 + k) * u_e + b**2 / (8.0 * math.pi)

    grid = np.geomspace(1e-5, 1e-2, 3000)
    numeric = grid[int(np.argmin([u_tot(b) for b in grid]))]
    b_eq = equipartition_field_gauss(lum, alpha, vol, nu_hz=nu, k=k)
    assert b_eq == pytest.approx(numeric, rel=0.02)
    # Cas A: sub-mG equipartition field for a filled sphere (literature ~0.3-1 mG).
    assert 2e-4 < b_eq < 4e-4
    # Smaller filling factor raises the field as phi^(-2/7).
    b_phi = equipartition_field_gauss(lum, alpha, vol, nu_hz=nu, k=k, filling=0.1)
    assert b_phi / b_eq == pytest.approx(0.1 ** (-2.0 / 7.0), rel=1e-9)


def test_equipartition_scalings_and_invalid_inputs() -> None:
    lum, vol = _cas_a()
    b1 = equipartition_field_gauss(lum, -0.75, vol, nu_hz=1e9)
    b2 = equipartition_field_gauss(2.0 * lum, -0.75, vol, nu_hz=1e9)
    assert b2 / b1 == pytest.approx(2.0 ** (2.0 / 7.0), rel=1e-9)  # B ∝ L^{2/7}
    b3 = equipartition_field_gauss(lum, -0.75, 8.0 * vol, nu_hz=1e9)
    assert b3 / b1 == pytest.approx(8.0 ** (-2.0 / 7.0), rel=1e-9)  # B ∝ V^{-2/7}
    # alpha = -0.5 (p = 2) takes the logarithmic branch and stays finite.
    assert np.isfinite(equipartition_field_gauss(lum, -0.5, vol, nu_hz=1e9))
    for bad in (
        equipartition_field_gauss(np.nan, -0.7, vol, nu_hz=1e9),
        equipartition_field_gauss(-1.0, -0.7, vol, nu_hz=1e9),
        equipartition_field_gauss(lum, 0.5, vol, nu_hz=1e9),
        equipartition_field_gauss(lum, -0.7, 0.0, nu_hz=1e9),
    ):
        assert np.isnan(bad)


def test_equipartition_table_k_correction_and_alpha_range() -> None:
    d_kpc = np.array([3400.0, np.nan, 3400.0])
    dist = source_distances(d_kpc, np.array([np.nan, np.nan, np.nan]))
    tab = pd.DataFrame(
        {
            "s_jy": [2720.0, 10.0, 2720.0],
            "alpha": [-0.75, -0.75, 0.2],  # row 3 inverted -> outside the range
            "theta_deg": [5.0 / 60.0] * 3,
        }
    ).join(dist)
    out = equipartition_table(tab, flux_jy_col="s_jy", nu_mhz=1000.0, alpha_col="alpha")
    assert np.isfinite(out["beq_ug"].iloc[0]) and out["beq_ug"].iloc[0] > 0
    assert np.isnan(out["beq_ug"].iloc[1])  # no distance
    assert np.isnan(out["beq_ug"].iloc[2])  # inverted
    assert out["u_b_erg_cm3"].iloc[0] == pytest.approx(
        (out["beq_ug"].iloc[0] * 1e-6) ** 2 / (8.0 * math.pi)
    )
    # Redshifted source: L_nu carries (1+z)^-(1+alpha) relative to 4 pi D_L^2 S.
    dz = source_distances(np.array([np.nan]), np.array([0.5]))
    row = pd.DataFrame({"s_jy": [1.0], "alpha": [-0.7], "theta_deg": [0.01]}).join(dz)
    lz = equipartition_table(row, flux_jy_col="s_jy", nu_mhz=1000.0, alpha_col="alpha")["l_nu"][0]
    expected = 4 * math.pi * dz["d_l_cm"][0] ** 2 * 1e-23 * 1.5 ** (-(1 - 0.7))
    assert lz == pytest.approx(expected, rel=1e-12)


def test_source_distances_priority_and_default() -> None:
    d = source_distances(
        np.array([2.0, np.nan, np.nan, 5.0]),
        np.array([np.nan, 0.1, np.nan, 0.2]),
        default_kpc=10.0,
    )
    assert list(d["distance_origin"]) == ["kpc", "z", "default", "kpc"]  # kpc beats z
    assert d["d_a_cm"][0] == pytest.approx(2.0 * eq.KPC_CM)
    assert d["d_l_cm"][1] == pytest.approx(d["d_a_cm"][1] * 1.1**2)
    assert d["z_used"][3] == 0.0
    none = source_distances(np.array([np.nan]), np.array([np.nan]))
    assert np.isnan(none["d_a_cm"][0]) and none["distance_origin"][0] == ""


def test_source_sizes_priority_order() -> None:
    maj = np.array([0.30, 0.20, 0.15, 0.10])
    mn = np.array([0.20, 0.15, 0.12, 0.09])
    dmaj = np.array([0.20, 0.10, 0.0, 0.0])
    dmin = np.array([0.05, 0.0, 0.0, 0.0])
    tev = np.array([np.nan, 0.25, 0.25, np.nan])
    out = source_sizes_deg(maj, mn, dmaj, dmin, tev_size_deg=tev, tev_size_is_radius=True)
    assert list(out["size_kind"]) == ["resolved", "tevcat", "tevcat", "limit"]
    assert out["theta_deg"][0] == pytest.approx(math.sqrt(0.20 * 0.05))
    assert out["theta_deg"][1] == pytest.approx(0.5)  # radius -> diameter
    assert out["theta_deg"][3] == pytest.approx(math.sqrt(0.10 * 0.09))
    no_tev = source_sizes_deg(maj, mn, dmaj, dmin, priority=("limit",))
    # Resolved major axis is substituted into the upper limit.
    assert no_tev["theta_deg"][1] == pytest.approx(math.sqrt(0.10 * 0.15))
    with pytest.raises(ValueError, match="unknown size source"):
        source_sizes_deg(maj, mn, dmaj, dmin, priority=("nope",))


def _cube(rows: list[tuple[float, float]], states: list[list[int]] | None = None):
    """Cube over the LWA subbands: each row is ``(alpha, s_at_55MHz)``."""
    from lwa_catalog.analyze.cluster_spectral import build_band_cube, resolve_flux_cube_context

    cols: dict[str, list[float]] = {}
    for j, band in enumerate(SUBBAND_BANDS_MHZ):
        nu = band_frequency_hz(band) / 1e6
        cols[f"Total_flux_{band}"] = [s0 * (nu / 55.0) ** a for a, s0 in rows]
        cols[f"n_confused_{band}"] = [
            (1 if states is None else states[i][j]) for i in range(len(rows))
        ]
    df = pd.DataFrame(cols)
    ctx = resolve_flux_cube_context(
        df, flux_kind="total", qa_surveys=(), stored_fit_surveys=(), flux_scale="apparent"
    )
    flux, sig, state, _ = build_band_cube(df, context=ctx, flux_sys_frac=0.1, missing_err_frac=0.2)
    return ctx, flux, sig, state


def test_fit_powerlaw_cube_recovers_index_and_reference_flux() -> None:
    ctx, flux, sig, state = _cube([(-0.2, 10.0), (-0.9, 3.0)])
    mask = np.ones(len(ctx.all_bands), dtype=bool)
    fit = fit_powerlaw_cube(flux, sig, state, context=ctx, band_mask=mask, nu_ref_mhz=78.0)
    assert fit["alpha"].to_numpy() == pytest.approx([-0.2, -0.9], abs=1e-9)
    expected = [np.log(10.0 * (78.0 / 55.0) ** -0.2), np.log(3.0 * (78.0 / 55.0) ** -0.9)]
    assert fit["ln_s_ref"].to_numpy() == pytest.approx(expected, abs=1e-9)
    assert (fit["n"] == len(SUBBAND_BANDS_MHZ)).all()


def test_fit_powerlaw_cube_mask_confusion_and_lever_arm() -> None:
    n_b = len(SUBBAND_BANDS_MHZ)
    states = [[1] * n_b, [1 if j in (7, 8) else 2 for j in range(n_b)]]
    ctx, flux, sig, state = _cube([(-0.5, 5.0), (-0.5, 5.0)], states=states)
    all_bands = np.ones(n_b, dtype=bool)
    fit = fit_powerlaw_cube(flux, sig, state, context=ctx, band_mask=all_bands, nu_ref_mhz=55.0)
    assert fit["n"].tolist() == [n_b, 2]
    # Two adjacent bands: lever arm < 1.5 -> NaN even though min_points=2 is met.
    assert np.isfinite(fit["alpha"][0]) and np.isnan(fit["alpha"][1])
    # A band mask restricts the points used.
    high = np.array([band_frequency_hz(b) / 1e6 >= 59.0 for b in ctx.all_bands])
    sub = fit_powerlaw_cube(
        flux, sig, state, context=ctx, band_mask=high, nu_ref_mhz=55.0, min_freq_ratio=1.1
    )
    assert sub["n"][0] == int(high.sum())
    assert sub["alpha"][0] == pytest.approx(-0.5, abs=1e-9)


def test_classify_alpha_bins() -> None:
    lab = classify_alpha(np.array([0.2, -0.05, -0.1, -0.2, -0.3, -0.4, -0.5, -0.8, np.nan]))
    assert list(lab) == [
        "inverted",
        "inverted",
        "flat",
        "flat",
        "flat",
        "intermediate",
        "intermediate",
        "steep",
        "",
    ]


def test_spectral_break_frequency_and_shapes() -> None:
    # Low: S = 10 (nu/78)^-0.2.  High: S = 4 (nu/78)^-1.0 -> crossing at ln(nu/78) = ln(0.4)/0.8.
    al, ah = np.array([-0.2, -0.2, 0.5, -0.5]), np.array([-1.0, -0.3, -0.8, 0.1])
    ls_l = np.log([10.0, 10.0, 10.0, 10.0])
    ls_h = np.log([4.0, 10.0, 4.0, 10.0])
    out = spectral_break(al, ls_l, ah, ls_h, nu_ref_mhz=78.0)
    assert out["nu_break_mhz"][0] == pytest.approx(78.0 * math.exp(math.log(0.4) / 0.8))
    assert list(out["spectral_shape"]) == ["steepening", "power law", "peaked", "flattening"]
    assert out["break_in_range"].tolist()[1] is False  # power law: no break claimed
    # Low-frequency break: crosses below the LWA band, so not bracketed by data.
    assert not out["break_in_range"][0]


def test_tevcat_type_group() -> None:
    g = tevcat_type_group(["HBL", "PWN", "Shell", "UNID", "Binary"])
    assert list(g) == ["AGN", "PWN / pulsar", "SNR", "unidentified", "other"]
