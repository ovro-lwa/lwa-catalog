"""Tests for the USS y-map stacking helpers (synthetic data only)."""

from __future__ import annotations

import math

import numpy as np
import pandas as pd
import pytest

from lwa_catalog.analyze.ystack import (
    HFI_CHANNELS,
    YStackConfig,
    add_hfi_y,
    aperture_values,
    bootstrap_mean,
    build_uss_table,
    cilc_weights,
    compare_samples,
    dust_response,
    exclusion_sweep,
    fit_cilc,
    fit_inband_powerlaw,
    match_psz2,
    measure_apertures,
    nvss_two_point_alpha,
    rtag,
    select_stack_samples,
    smooth_to_common_beam,
    stack_ystack,
    summarize_ystack,
    tsz_response,
)
from lwa_catalog.constants import SUBBAND_BANDS_MHZ, band_frequency_hz

CFG = YStackConfig(aperture_radii_arcmin=(10.0,), primary_radius_arcmin=10.0)


def _spec(alphas, *, err_frac=0.05, confused=None, s55=1.0) -> pd.DataFrame:
    n = len(alphas)
    rows = {"meta_id": np.arange(n), "RA": np.linspace(10, 350, n), "DEC": np.full(n, 20.0)}
    for band in SUBBAND_BANDS_MHZ:
        nu = band_frequency_hz(band) / 1e6
        flux = s55 * (nu / 55.0) ** np.asarray(alphas, float)
        rows[f"Total_flux_cal_{band}"] = flux
        rows[f"E_Total_flux_cal_{band}"] = err_frac * flux
        rows[f"n_confused_{band}"] = 1 if confused is None else confused[band]
    return pd.DataFrame(rows)


def test_fit_inband_powerlaw_recovers_alpha() -> None:
    spec = _spec([-1.5, -0.7, 0.0])
    fit = fit_inband_powerlaw(spec, CFG)
    np.testing.assert_allclose(fit.alpha_lwa, [-1.5, -0.7, 0.0], atol=1e-6)
    assert (fit.alpha_lwa_nb == 15).all()
    assert fit.alpha_lwa_lever.iloc[0] == pytest.approx(math.log(82 / 18), rel=1e-6)
    np.testing.assert_allclose(fit.S78, 1.0 * (78 / 55) ** np.array([-1.5, -0.7, 0.0]))


def test_fit_inband_powerlaw_requires_unconfused_bands() -> None:
    conf = {b: (2 if i % 2 else 1) for i, b in enumerate(SUBBAND_BANDS_MHZ)}  # 8 usable
    assert fit_inband_powerlaw(_spec([-1.5], confused=conf), CFG).alpha_lwa.notna().all()
    conf4 = {b: (1 if i < 4 else 2) for i, b in enumerate(SUBBAND_BANDS_MHZ)}  # 4 < min_bands
    assert fit_inband_powerlaw(_spec([-1.5], confused=conf4), CFG).alpha_lwa.isna().all()


def test_nvss_alpha_kinds() -> None:
    spec = _spec([-0.8, -0.8, -0.8]).assign(
        n_assoc_NVSS=[1, 0, 1], Total_flux_NVSS=[0.05, np.nan, np.nan]
    )
    nv = nvss_two_point_alpha(spec)
    assert list(nv.alpha_nvss_kind) == ["det", "upper", "none"]
    assert nv.alpha_nvss.iloc[0] == pytest.approx(
        math.log(0.05 / (78 / 55) ** -0.8) / math.log(1400 / 78), rel=1e-6
    )


def _assoc(rows) -> pd.DataFrame:
    df = pd.DataFrame(rows, columns=["meta_id", "catalog", "ref_ra", "ref_dec", "n_ref"])
    df = df.astype({"meta_id": int})
    return df.assign(ref_id="x", class_native="", sep_arcsec=1.0)


def test_build_uss_table_flags() -> None:
    spec = _spec([-1.6, -0.5, -1.6, -1.6])
    # source 3: NVSS detection gives alpha ~ -0.3 (flat) despite the in-band USS fit
    spec = spec.assign(
        n_assoc_NVSS=[0, 0, 0, 1],
        Total_flux_NVSS=[np.nan, np.nan, np.nan, 3.0],
    )
    spec["RA"] = [10.0, 20.0, 30.0, 40.0]
    assoc = _assoc(
        [
            (2, "MilliQuas", 30.0, 20.0, 1),
            (1, "RFC", 20.0, 20.0, 1),
            (3, "RedMaPPer", 40.0, 20.0, 1),
        ]
    )
    mq = pd.DataFrame(  # 5" from source 2, within the 15" gate; 120" from source 0 (z=0.5, ignored)
        {
            "RA": [30.0, 10.0],
            "DEC": [20.0 + 5 / 3600, 20.0 + 120 / 3600],
            "z": [2.5, 0.5],
            "class_primary": ["Q", "Q"],
        }
    )
    psz2 = pd.DataFrame(
        {"name": ["PSZ2 G1"], "ra": [10.0], "dec": [20.0 + 2 / 60], "snr": [8.0], "z": [0.3]}
    )
    act = pd.DataFrame(
        {"name": ["ACT-CL J1"], "ra": [20.0], "dec": [20.0 + 12 / 60], "snr": [6.0], "z": [0.5]}
    )
    base = build_uss_table(
        spec, assoc, CFG, milliquas=mq, psz2=psz2, known_clusters={"PSZ2": psz2, "ACT": act}
    )
    assert list(base.uss) == [True, False, True, True]
    assert list(base.uss_steep) == [True, False, True, True]
    assert list(base.hiz_agn) == [False, True, True, False]  # RFC (1), MilliQuas z=2.5 (2)
    assert base.mq_z.iloc[2] == pytest.approx(2.5)
    assert list(base.flat_radio) == [False, False, False, True]
    assert list(base.clean) == [True, False, False, False]
    assert list(base.has_psz2) == [True, False, False, False]
    assert base.psz2_sep_arcmin.iloc[0] == pytest.approx(2.0, abs=0.01)
    # known clusters: PSZ2 at 2' (0), ACT at 12' (1), RedMaPPer association (3); source 2 has none
    assert list(base.assoc_cluster) == [False, False, False, True]
    assert list(base.known_cluster) == [True, True, False, True]
    assert base.known_cluster_catalog.iloc[0] == "PSZ2"
    assert base.known_cluster_catalog.iloc[1] == "ACT"
    assert base.known_cluster_sep_arcmin.iloc[1] == pytest.approx(12.0, abs=0.01)
    assert np.isnan(base.known_cluster_sep_arcmin.iloc[2])


def test_match_psz2_nearest_within_radius() -> None:
    psz2 = pd.DataFrame(
        {
            "name": ["A", "B"],
            "ra": [100.0, 100.0],
            "dec": [10.0, 10.0 + 4 / 60],
            "snr": [6.0, 9.0],
            "z": [0.2, 0.5],
        }
    )
    m = match_psz2(np.array([100.0, 50.0]), np.array([10.0 + 3.5 / 60, 0.0]), psz2, radius_arcmin=5)
    assert list(m.has_psz2) == [True, False]
    assert m.psz2_name.iloc[0] == "B"  # 0.5' vs 3.5'
    assert m.psz2_z.iloc[0] == pytest.approx(0.5)


def test_tsz_response_null_near_217_ghz() -> None:
    assert tsz_response(100.0) < 0 < tsz_response(353.0)
    assert abs(tsz_response(217.0)) < 0.05  # tSZ null (band centre)
    assert dust_response(353.0) > dust_response(100.0)


@pytest.mark.parametrize("null_dust", [True, False])
def test_cilc_weights_satisfy_constraints(null_dust: bool) -> None:
    chans = tuple(HFI_CHANNELS) if null_dust else tuple(HFI_CHANNELS)[:3]
    rng = np.random.default_rng(0)
    a = rng.normal(size=(len(chans), len(chans)))
    cov = a @ a.T + len(chans) * np.eye(len(chans))
    w = cilc_weights(cov, chans, null_dust=null_dust)
    resp = np.array([tsz_response(c) for c in chans])
    assert w @ resp == pytest.approx(1.0)
    assert w.sum() == pytest.approx(0.0, abs=1e-9)
    if null_dust:
        d = np.array([dust_response(c) for c in chans])
        assert w @ d == pytest.approx(0.0, abs=1e-9 * abs(d).max())


def _gaussian_image(cfg: YStackConfig, fwhm_arcmin: float, amp: float, offset: float = 0.0):
    n = cfg.npix
    pix = cfg.fov_deg * 60.0 / n
    yy, xx = np.mgrid[0:n, 0:n]
    r = np.hypot(xx - (n - 1) / 2, yy - (n - 1) / 2) * pix
    sig = fwhm_arcmin / 2.3548
    return (offset + amp * np.exp(-0.5 * (r / sig) ** 2)).astype("float32")


def test_smooth_preserves_constant_and_blank_returns_nan() -> None:
    img = np.full((CFG.npix, CFG.npix), 3.0, dtype="float32")
    np.testing.assert_allclose(smooth_to_common_beam(img, 1.6, CFG), 3.0, atol=1e-5)
    blank = img.copy()
    blank[:, :20] = np.nan
    assert np.isnan(smooth_to_common_beam(blank, 1.6, CFG)).all()


def test_aperture_offset_invariant_and_recovers_signal() -> None:
    flat = smooth_to_common_beam(_gaussian_image(CFG, 12.0, 1e-5, offset=4e-5), 1.6, CFG)
    no_off = smooth_to_common_beam(_gaussian_image(CFG, 12.0, 1e-5), 1.6, CFG)
    v_flat = aperture_values(flat, CFG)[10.0]
    v_none = aperture_values(no_off, CFG)[10.0]
    assert v_flat == pytest.approx(v_none, rel=1e-6)
    assert 0.3e-5 < v_flat < 1e-5
    assert (
        aperture_values(np.full((100, 100), np.nan), CFG)[10.0]
        != aperture_values(no_off, CFG)[10.0]
    )


def test_bootstrap_mean_basic() -> None:
    mean, err, n = bootstrap_mean(np.array([1.0, 2.0, 3.0, np.nan, 4.0]))
    assert (mean, n) == (2.5, 4)
    assert 0.2 < err < 1.0
    assert math.isnan(bootstrap_mean(np.array([1.0, 2.0]))[1])


class _Footprint:
    def contains(self, ra, dec):
        return (np.asarray(ra) % 360.0 < 200.0) & (np.asarray(dec) < 20.0)


def _base(n: int = 600) -> pd.DataFrame:
    rng = np.random.default_rng(1)
    alpha = rng.normal(-0.8, 0.5, n)
    return pd.DataFrame(
        {
            "meta_id": np.arange(n),
            "RA": rng.uniform(0, 360, n),
            "DEC": rng.uniform(-25, 60, n),
            "alpha_lwa": alpha,
            "alpha_lwa_err": np.full(n, 0.1),
            "S78": 10 ** rng.uniform(-0.5, 1.0, n),
            "glat": rng.choice([-1, 1], n) * rng.uniform(30, 80, n),
            "uss": alpha < -1.2,
            "uss_steep": alpha < -1.5,
            "flat_radio": rng.random(n) < 0.1,
            "hiz_agn": rng.random(n) < 0.05,
            "has_psz2": False,
            "mq_z": np.nan,
        }
    ).assign(clean=lambda d: ~d.flat_radio & ~d.hiz_agn)


def _psz2(n: int = 80) -> pd.DataFrame:
    rng = np.random.default_rng(2)
    return pd.DataFrame(
        {
            "name": [f"P{i}" for i in range(n)],
            "ra": rng.uniform(0, 360, n),
            "dec": rng.uniform(-25, 60, n),
            "snr": rng.uniform(4, 15, n),
            "z": rng.uniform(0.05, 0.9, n),
        }
    )


def test_select_stack_samples_pools_controls_and_nulls() -> None:
    cfg = YStackConfig(
        aperture_radii_arcmin=(10.0,), primary_radius_arcmin=10.0, n_random=50, n_cov=60
    )
    base = _base()
    s = select_stack_samples(base, _psz2(), _Footprint(), cfg)
    counts = s["sample"].value_counts()
    assert {"L1", "L1s", "ctrl_L1", "ctrl_L1s", "random", "random_cov", "psz2"} <= set(counts.index)
    foot = (base.DEC > cfg.dec_min) & (base.glat.abs() > cfg.min_abs_b)
    assert counts["L1"] == int((base.uss & foot).sum())
    uss_ids = set(s.loc[s["sample"] == "L1", "meta_id"])
    ctrl = s[s["sample"] == "ctrl_L1"]
    assert not uss_ids & set(ctrl.meta_id)
    assert (ctrl.alpha_lwa > cfg.control_alpha_min).all()
    rnd = s[s["sample"] == "random"]
    assert rnd.in_dr6.all() and (rnd.DEC < 20).all()
    assert (s.loc[s["sample"] == "psz2", "in_dr6"]).all()
    assert (s.loc[s["sample"] == "psz2", "RA"] % 360 < 200).all()
    assert s.flat_radio.dtype == bool and s.clean.dtype == bool
    # contaminant flags are carried, not applied
    assert s.loc[s["sample"] == "L1", "flat_radio"].any()


def test_select_stack_samples_cap() -> None:
    cfg = YStackConfig(
        aperture_radii_arcmin=(10.0,), primary_radius_arcmin=10.0, cap=20, n_random=50, n_cov=30
    )
    s = select_stack_samples(_base(), _psz2(), _Footprint(), cfg)
    assert (s["sample"] == "L1").sum() == 20


def _fake_measurements(
    y_uss: float, seed: int = 0, *, y_cluster_hosts: float | None = None
) -> pd.DataFrame:
    """Synthetic aperture table: HFI T = y·g(ν) + shared CMB + noise; DR6 y + noise.

    With *y_cluster_hosts*, 30 L1 sources get a known cluster 3' away and that y.
    """
    rng = np.random.default_rng(seed)
    cfg = CFG
    base = _base(1500)
    scfg = YStackConfig(
        aperture_radii_arcmin=(10.0,), primary_radius_arcmin=10.0, n_random=300, n_cov=500
    )
    s = select_stack_samples(base, _psz2(), _Footprint(), scfg)
    clusters = None
    if y_cluster_hosts is not None:
        hosts = s[s["sample"] == "L1"].head(30)
        clusters = {
            "ACT": pd.DataFrame(
                {
                    "name": [f"C{i}" for i in range(len(hosts))],
                    "ra": hosts.RA.to_numpy(),
                    "dec": hosts.DEC.to_numpy() + 3 / 60,
                    "snr": 6.0,
                    "z": 0.4,
                }
            )
        }
        s = select_stack_samples(base, _psz2(), _Footprint(), scfg, known_clusters=clusters)
    y_true = np.zeros(len(s))
    y_true[s["sample"].isin(["L1", "L1s"]).to_numpy()] = y_uss
    if y_cluster_hosts is not None:
        y_true[(s["sample"].isin(["L1", "L1s"]) & s.known_cluster).to_numpy()] = y_cluster_hosts
    y_true[(s["sample"] == "psz2").to_numpy()] = 5e-6
    cmb = rng.normal(0, 3e-6, len(s))  # same in every channel (K_CMB)
    for ch in HFI_CHANNELS:
        s[f"T{ch}_r10"] = y_true * tsz_response(ch) + cmb + rng.normal(0, 1e-6, len(s))
    s["y_dr6_r10"] = np.where(s.in_dr6, y_true + rng.normal(0, 3e-7, len(s)), np.nan)
    assert cfg.primary_radius_arcmin == 10.0
    return s


def test_stack_pipeline_recovers_injected_y() -> None:
    meas = _fake_measurements(y_uss=2e-6)
    res = stack_ystack(meas, CFG)
    row = res.means[
        (res.means["sample"] == "L1")
        & (res.means["map"] == "y_hfi")
        & (res.means.radius_arcmin == 10)
    ].iloc[0]
    assert row.y_1e6 == pytest.approx(2.0, abs=4 * row.err_1e6 + 0.1)
    null = res.means[(res.means["sample"] == "random_cov") & (res.means["map"] == "y_hfi")].iloc[0]
    assert abs(null.y_1e6) < 4 * null.err_1e6 + 0.1
    dr6 = res.vs_random[
        (res.vs_random.a == "L1")
        & (res.vs_random["map"] == "y_dr6")
        & (res.vs_random["subset"] == "all")
    ].iloc[0]
    assert dr6.diff_1e6 == pytest.approx(2.0, abs=0.3)
    assert dr6.snr > 5
    assert not res.calibration.empty
    cal = res.calibration[res.calibration["map"] == "y_hfi"].iloc[0]
    assert cal.slope == pytest.approx(1.0, abs=0.3)
    assert "y stack" in summarize_ystack(res)
    assert res.summary["psz2_hfi_slope"] == pytest.approx(cal.slope)


def test_stack_pipeline_null_when_no_signal() -> None:
    res = stack_ystack(_fake_measurements(y_uss=0.0, seed=5), CFG)
    row = res.vs_random[
        (res.vs_random.a == "L1")
        & (res.vs_random["map"] == "y_dr6")
        & (res.vs_random["subset"] == "all")
    ].iloc[0]
    assert abs(row.snr) < 4


def test_compare_samples_subsets_filter_flags() -> None:
    meas = _fake_measurements(y_uss=2e-6)
    meas = add_hfi_y(meas, fit_cilc(meas, CFG))
    out = compare_samples(meas, "L1", "ctrl_L1", CFG)
    sub = out[out["map"] == "y_hfi"].set_index("subset")
    n_all = sub.loc["all", "N_a"]
    n_clean = sub.loc["clean", "N_a"]
    l1 = meas[meas["sample"] == "L1"]
    assert n_all == len(l1)
    assert n_clean == int(l1.clean.sum()) < n_all
    assert sub.loc["DR6 fp", "N_a"] == int(l1.in_dr6.sum())


def test_measure_apertures_reads_cache_and_skips_missing(tmp_path) -> None:
    from lwa_catalog.analyze.ystack import DR6_HIPS, cutout_path

    samples = pd.DataFrame({"RA": [10.0, 20.0], "DEC": [5.0, 6.0], "sample": ["a", "a"]})
    p = cutout_path(tmp_path, DR6_HIPS, 10.0, 5.0, CFG)
    p.parent.mkdir(parents=True)
    np.save(p, _gaussian_image(CFG, 12.0, 1e-5))
    out = measure_apertures(samples, tmp_path, CFG)
    assert out.y_dr6_r10.iloc[0] > 0
    assert np.isnan(out.y_dr6_r10.iloc[1])
    assert out.T100_r10.isna().all()
    assert rtag(7.5) == "7.5" and rtag(10.0) == "10"


def test_config_validates_geometry() -> None:
    with pytest.raises(ValueError, match="primary_radius"):
        YStackConfig(aperture_radii_arcmin=(5.0,), primary_radius_arcmin=10.0)
    with pytest.raises(ValueError, match="inside the background annulus"):
        YStackConfig(aperture_radii_arcmin=(10.0, 35.0), primary_radius_arcmin=10.0)
    with pytest.raises(ValueError, match="does not fit"):
        YStackConfig(annulus_arcmin=(30.0, 70.0))


def test_known_cluster_columns_on_samples_and_exclusion_sweep() -> None:
    meas = _fake_measurements(y_uss=0.0, y_cluster_hosts=4e-6)
    l1 = meas[meas["sample"] == "L1"]
    assert l1.known_cluster.sum() == 30  # exactly the 30 seeded hosts (3' < 15')
    assert (l1.loc[l1.known_cluster, "known_cluster_sep_arcmin"] < 3.1).all()
    assert not meas.loc[meas["sample"].isin(["random", "random_cov"]), "known_cluster"].any()
    res = stack_ystack(meas, CFG)
    sub = res.vs_random[
        (res.vs_random.a == "L1")
        & (res.vs_random["map"] == "y_dr6")
        & (res.vs_random["subset"].isin(["all", "clean, no known cluster"]))
    ].set_index("subset")
    assert sub.loc["all", "diff_1e6"] > 0.1
    assert sub.loc["all", "snr"] > 3
    assert abs(sub.loc["clean, no known cluster", "snr"]) < 3
    in_map = (
        ~l1.known_cluster & l1.clean & l1.y_dr6_r10.notna()
    )  # y_dr6 only exists in the footprint
    assert sub.loc["clean, no known cluster", "N_a"] == int(in_map.sum())
    sweep = exclusion_sweep(res.measurements, CFG, exclude_arcmin=(0.0, 2.0, 5.0))
    d = sweep[sweep["map"] == "y_dr6"].set_index("exclude_arcmin")
    assert d.loc[0.0, "N_a"] > d.loc[5.0, "N_a"]
    assert d.loc[0.0, "diff_1e6"] > d.loc[5.0, "diff_1e6"]
    assert d.loc[2.0, "N_a"] == d.loc[0.0, "N_a"]  # hosts are 3' away: nothing removed at 2'
