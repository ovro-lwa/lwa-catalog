"""Regenerate the figures for ``docs/ovro_lwa_metacatalog_summary.md``.

Read-only on the catalog trees: nothing is written under ``/fast/claw``.

Defaults use the same tree for detect and crossmatch products
(``subband5``). Override with ``--detect-dir`` / ``--crossmatch-dir`` only
when comparing trees. Spectral panels prefer saved ``spec_*`` columns when
present; otherwise they fit in memory with the library defaults. LWA flux
panels prefer ``*_cal_*`` when the tree is FEATHER3-calibrated.

    PYTHONPATH=src MPLCONFIGDIR=/tmp/mpl python docs/make_summary_figures.py
"""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from astropy import units as u
from astropy.coordinates import SkyCoord
from matplotlib.patches import Patch

from lwa_catalog import CatalogLayout
from lwa_catalog.analyze import (
    CORE_CLEAN_EXCLUDE_MASK,
    SpectralFitConfig,
    fit_metacatalog_spectra,
    harmonize_associations,
    read_associations,
)
from lwa_catalog.constants import (
    BAND_FREQ_HZ,
    GLEAM_NARROW_MHZ,
    NVSS_FREQ_HZ,
    OVRO_LATITUDE_DEG,
    SUBBAND_BANDS_MHZ,
    SUBBAND_REF_FREQ_MHZ,
)

# Continuum / VLBI references for the Fig. 4a separation panel, high → low ν.
# RFC has no single continuum ν in BAND_FREQ_HZ; place it above VLASS so the
# rainbow starts violet→blue at VLASS, then lower frequencies toward red.
_ASTROMETRY_CATALOG_FREQ_HZ: dict[str, float] = {
    "RFC": 8.0e9,
    "VLASS": BAND_FREQ_HZ["VLASS"],
    "RACShigh": BAND_FREQ_HZ["RACShigh"],
    "NVSS": BAND_FREQ_HZ["NVSS"],
    "RACSmid": BAND_FREQ_HZ["RACSmid"],
    "RACSlow2": BAND_FREQ_HZ["RACSlow2"],
    "GLEAM": float(np.median(GLEAM_NARROW_MHZ)) * 1e6,
    "VLSSR": BAND_FREQ_HZ["VLSSR"],
    "LoDeSS": BAND_FREQ_HZ["LoDeSS"],
}

TREE_FMT = "/fast/claw/metacatalog_healpix_IdTR-0.75s_{}"
DEFAULT_DETECT_DIR = Path(TREE_FMT.format("subband5"))
DEFAULT_CROSSMATCH_DIR = Path(TREE_FMT.format("subband5"))
FIG_DIR = Path(__file__).resolve().parent / "figures"

BANDS = tuple(SUBBAND_BANDS_MHZ)
FREQ_MHZ = np.array([float(b.removesuffix("MHz")) for b in BANDS])

DOMAIN = {
    "VLSSR": "radio",
    "NVSS": "radio",
    "VLASS": "radio",
    "LoDeSS": "radio",
    "GLEAM": "radio",
    "RACSlow2": "radio",
    "RACSmid": "radio",
    "RACShigh": "radio",
    "RFC": "radio",
    "NEDLVS": "optical",
    "MilliQuas": "optical",
    "UNVEIL": "optical",
    "RedMaPPer": "optical",
    "eRASS3": "X-ray",
    "2RXS": "X-ray",
    "Freund2022": "X-ray",
    "Xu2022": "X-ray",
    "MCXC": "X-ray",
    "TeVCat": "VHE",
}
DOMAIN_COLOR = {"radio": "#4c72b0", "optical": "#55a868", "X-ray": "#c44e52", "VHE": "#8172b2"}
CLASS_COLOR = {
    "agn": "#c44e52",
    "galaxy": "#4c72b0",
    "cluster": "#8172b2",
    "star": "#ccb974",
    "tev": "#dd8452",
    "radio": "#bbbbbb",
    "xray": "#64b5cd",
    "unknown": "#dddddd",
}


def _tree_label(path: Path) -> str:
    return path.name.rsplit("_", 1)[-1]


def _flux_col(df: pd.DataFrame, prefix: str, band: str) -> str:
    """Prefer FEATHER3 ``{prefix}_cal_{band}`` when present."""
    cal = f"{prefix}_cal_{band}"
    raw = f"{prefix}_{band}"
    if cal in df.columns:
        return cal
    if raw in df.columns:
        return raw
    raise KeyError(f"neither {cal} nor {raw} in columns")


def _save(fig: plt.Figure, name: str) -> None:
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    out = FIG_DIR / name
    fig.savefig(out, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"wrote {out}")


# --------------------------------------------------------------------------
# Detect-tree figures
# --------------------------------------------------------------------------


def load_band_catalogs(layout: CatalogLayout) -> dict[str, pd.DataFrame]:
    cols = [
        "RA",
        "DEC",
        "Peak_flux",
        "Total_flux",
        "Maj",
        "Min",
        "BMAJ",
        "BMIN",
        "S_Code",
        "detect_stage",
        "Resid_Isl_rms",
    ]
    return {b: pd.read_parquet(layout.lst_merged(b), columns=cols) for b in BANDS}


def band_summary(layout: CatalogLayout, cats: dict[str, pd.DataFrame]) -> pd.DataFrame:
    """Per-band counts, depth proxies and zenith size / flux ratios."""
    beam_json = layout.beam_scale_json()
    # beam_scale.json is rewritten when PHOTOMETRY is added, often after detect,
    # so allow a one-day slack before treating an LST catalog as the old prior.
    beam_mtime = (
        beam_json.stat().st_mtime - 86400.0 if beam_json.is_file() else -np.inf
    )
    rows = []
    for band, df in cats.items():
        stage = pd.to_numeric(df["detect_stage"], errors="coerce")
        compact = (df["S_Code"].astype(str) == "S") & (df["Peak_flux"] >= 1.0)
        zen = compact & ((df["DEC"] - OVRO_LATITUDE_DEG).abs() <= 20.0)
        rows.append(
            {
                "band": band,
                "current_beam": layout.lst_merged(band).stat().st_mtime >= beam_mtime,
                "n": len(df),
                "tier1": int((stage == 1).sum()),
                "tier2": int((stage == 2).sum()),
                "tier3": int((stage == 3).sum()),
                "frac_M": float((df["S_Code"].astype(str) == "M").mean()),
                "peak_p5": float(df["Peak_flux"].quantile(0.05)),
                "peak_med": float(df["Peak_flux"].median()),
                "isl_rms_med": float(df["Resid_Isl_rms"].median()),
                "maj_bmaj_zen": float((df.loc[zen, "Maj"] / df.loc[zen, "BMAJ"]).median()),
                "min_bmin_zen": float((df.loc[zen, "Min"] / df.loc[zen, "BMIN"]).median()),
                "total_peak_zen": float(
                    (df.loc[zen, "Total_flux"] / df.loc[zen, "Peak_flux"]).median()
                ),
            }
        )
    return pd.DataFrame(rows).set_index("band")


def fig_detect_by_band(summary: pd.DataFrame, tree: str) -> None:
    fig, (ax0, ax1) = plt.subplots(1, 2, figsize=(12.5, 4.3), layout="constrained")
    x = np.arange(len(summary))
    stale = ~summary["current_beam"].to_numpy()
    bottom = np.zeros(len(summary))
    for col, label, color in (
        ("tier1", "tier 1 (bright, on observed map)", "#1b4f72"),
        ("tier2", "tier 2 (on residual)", "#2e86c1"),
        ("tier3", "tier 3 (deep, on residual)", "#aed6f1"),
    ):
        vals = summary[col].to_numpy() / 1e3
        ax0.bar(x, vals, bottom=bottom, color=color, label=label, width=0.8)
        bottom += vals
    if stale.any():
        ax0.bar(
            x[stale],
            bottom[stale],
            width=0.8,
            facecolor="none",
            edgecolor="k",
            hatch="//",
            lw=0.6,
            label="previous beam prior (re-detect pending)",
        )
    ax0.set_xticks(x, [b.removesuffix("MHz") for b in summary.index])
    ax0.set_xlabel("Subband (MHz)")
    ax0.set_ylabel("Sources per band (thousands)")
    ax0.set_title(f"Per-band catalogs after tile merge ({tree})")
    ax0.legend(fontsize=8, loc="upper left")

    ax1.plot(FREQ_MHZ, summary["peak_med"], "o-", color="#1b4f72", label="median peak flux")
    ax1.plot(FREQ_MHZ, summary["peak_p5"], "s-", color="#2e86c1", label="5th-percentile peak flux")
    ax1.plot(
        FREQ_MHZ,
        summary["isl_rms_med"],
        "^--",
        color="#c0392b",
        label="median island residual rms",
    )
    ref = summary["peak_p5"].iloc[-1] * (FREQ_MHZ / FREQ_MHZ[-1]) ** -2.5
    ax1.plot(FREQ_MHZ, ref, ":", color="0.5", label=r"$\propto \nu^{-2.5}$ (guide)")
    ax1.set_xscale("log")
    ax1.set_yscale("log")
    ax1.set_xticks([20, 30, 40, 50, 60, 80], ["20", "30", "40", "50", "60", "80"])
    ax1.set_xlabel("Frequency (MHz)")
    ax1.set_ylabel("Jy / beam")
    ax1.set_title("Catalog depth vs frequency")
    ax1.grid(alpha=0.3, which="both")
    ax1.legend(fontsize=8)
    _save(fig, "fig1_detect_by_band.png")


def _binned_median(x: pd.Series, y: pd.Series, edges: np.ndarray, min_n: int = 30):
    idx = np.digitize(x.to_numpy(), edges) - 1
    centers = 0.5 * (edges[:-1] + edges[1:])
    yv = y.to_numpy()
    med = np.full(len(centers), np.nan)
    for i in range(len(centers)):
        sel = yv[idx == i]
        sel = sel[np.isfinite(sel)]
        if len(sel) >= min_n:
            med[i] = np.median(sel)
    return centers, med


def fig_beam_model(
    layout: CatalogLayout,
    cats: dict[str, pd.DataFrame],
    summary: pd.DataFrame,
) -> None:
    tree = _tree_label(layout.root)
    beam = pd.read_parquet(layout.root / "beam_alpha_kappa_by_band.parquet").set_index("band")
    fig, (ax0, ax1, ax2) = plt.subplots(1, 3, figsize=(15.5, 4.3), layout="constrained")

    ax0.plot(
        FREQ_MHZ,
        beam.loc[list(BANDS), "alpha"],
        "o-",
        color="#1b4f72",
        label=rf"{tree}: probe-tile prior ($\kappa$={beam['kappa'].iloc[0]:.4f}/deg)",
    )
    if "med_min_over_bmin_zenith" in beam.columns:
        ax0.plot(
            FREQ_MHZ,
            beam.loc[list(BANDS), "med_min_over_bmin_zenith"],
            "s--",
            color="#2e86c1",
            label="probe zenith Min/BMIN (α is Maj-matched)",
        )
    ax0.axhline(1.0, color="k", lw=0.8, ls=":")
    ax0.set_xlabel("Frequency (MHz)")
    ax0.set_ylabel(r"isotropic beam scale $\alpha$ (applied / header)")
    ax0.set_title(r"Restoring-beam correction $\alpha(\nu)$")
    ax0.set_ylim(0.95, 1.5)
    ax0.legend(fontsize=8, loc="lower left")
    ax0.grid(alpha=0.3)

    edges = np.arange(-40, 91, 10)
    for band, color in (("82MHz", "#1b4f72"), ("55MHz", "#2e86c1"), ("36MHz", "#e67e22")):
        df = cats[band]
        sel = (df["S_Code"].astype(str) == "S") & (df["Peak_flux"] >= 1.0)
        d = df.loc[sel]
        cen, med = _binned_median(d["DEC"], d["Maj"] / d["BMAJ"], edges)
        ax1.plot(cen, med, "o-", color=color, label=f"{band} Maj/BMAJ")
        cen, med = _binned_median(d["DEC"], d["Min"] / d["BMIN"], edges)
        ax1.plot(cen, med, "s:", color=color, alpha=0.8, label=f"{band} Min/BMIN")
    ax1.axhline(1.0, color="k", lw=0.8, ls=":")
    ax1.axvline(OVRO_LATITUDE_DEG, color="0.6", lw=0.8)
    ax1.set_xlabel("Dec (deg)")
    ax1.set_ylabel("median fitted size / attached beam")
    ax1.set_title(r"Compact sources after $(\alpha,\kappa)$: size vs Dec")
    ax1.set_ylim(0.6, 1.8)
    ax1.legend(fontsize=7, ncol=3, loc="upper center")
    ax1.grid(alpha=0.3)

    cur = summary["current_beam"].to_numpy()
    for col, marker, color, label in (
        ("maj_bmaj_zen", "o", "#1b4f72", "Maj / BMAJ"),
        ("min_bmin_zen", "s", "#2e86c1", "Min / BMIN"),
        ("total_peak_zen", "D", "#c0392b", "Total / Peak"),
    ):
        y = summary[col].to_numpy()
        ax2.plot(FREQ_MHZ, y, "-", color=color, lw=1)
        ax2.plot(FREQ_MHZ[cur], y[cur], marker, color=color, label=label)
        ax2.plot(FREQ_MHZ[~cur], y[~cur], marker, mfc="none", color=color)
    if (~cur).any():
        ax2.plot([], [], "o", mfc="none", color="k", label="open: older than beam_scale.json")
    ax2.axhline(1.0, color="k", lw=0.8, ls=":")
    ax2.set_xlabel("Frequency (MHz)")
    ax2.set_ylabel(r"zenith median ($|\delta-\phi|\leq 20^\circ$)")
    ax2.set_title("Point-source closure: compact S, Peak ≥ 1 Jy")
    ax2.set_ylim(0.8, 1.2)
    ax2.legend(fontsize=8)
    ax2.grid(alpha=0.3)
    _save(fig, "fig2_beam_model.png")


def fig_sky_and_multiplicity(layout: CatalogLayout) -> None:
    meta = pd.read_parquet(layout.metacatalog(), columns=["RA", "DEC", "bands_present"])
    tree = _tree_label(layout.root)
    n_ra, n_sin = 180, 90
    ra_edges = np.linspace(0, 360, n_ra + 1)
    sin_edges = np.linspace(-1, 1, n_sin + 1)
    counts, _, _ = np.histogram2d(
        meta["RA"] % 360.0, np.sin(np.deg2rad(meta["DEC"])), bins=[ra_edges, sin_edges]
    )
    cell_deg2 = (4 * np.pi * (180 / np.pi) ** 2) / (n_ra * n_sin)
    density = np.where(counts > 0, counts / cell_deg2, np.nan)

    fig = plt.figure(figsize=(14, 4.6))
    ax0 = fig.add_axes([0.02, 0.05, 0.56, 0.86], projection="mollweide")
    lon = -np.deg2rad(ra_edges - 180.0)  # RA increases to the left, centred on 12h
    lat = np.arcsin(sin_edges)
    mesh = ax0.pcolormesh(
        lon, lat, density.T, cmap="viridis", vmin=0, vmax=np.nanpercentile(density, 99)
    )
    ax0.set_xticks(np.deg2rad([-120, -60, 0, 60, 120]), ["20h", "16h", "12h", "8h", "4h"])
    ax0.grid(alpha=0.3)
    ax0.set_title(f"Fused metacatalog sky density ({tree}, {len(meta):,} sources)", pad=14)
    fig.colorbar(
        mesh, ax=ax0, orientation="horizontal", pad=0.06, fraction=0.05, label=r"sources deg$^{-2}$"
    )

    ax1 = fig.add_axes([0.66, 0.16, 0.32, 0.72])
    n_bands = meta["bands_present"].str.count(",") + 1
    vc = n_bands.value_counts().reindex(range(1, len(BANDS) + 1), fill_value=0)
    ax1.bar(vc.index, vc.to_numpy() / 1e3, color="#2e86c1")
    ax1.set_xlabel("Number of subbands in which the source is detected")
    ax1.set_ylabel("Sources (thousands)")
    ax1.set_title("Spectral coverage per source")
    ax1.set_xticks(range(1, len(BANDS) + 1))
    _save(fig, "fig3_sky_and_multiplicity.png")
    print(
        f"[{tree}] fused rows={len(meta):,}; >=8 bands={(n_bands >= 8).mean():.3f}; "
        f"all 15={(n_bands == 15).mean():.3f}; median density={np.nanmedian(density):.2f}/deg2"
    )


# --------------------------------------------------------------------------
# Crossmatch-tree figures
# --------------------------------------------------------------------------


def fig_crossmatch_summary(assoc: pd.DataFrame, n_core: int, tree: str) -> None:
    counts = assoc.groupby("catalog").size()
    order = sorted(
        counts.index, key=lambda c: (list(DOMAIN_COLOR).index(DOMAIN.get(c, "radio")), -counts[c])
    )
    fig, (ax0, ax1) = plt.subplots(
        1, 2, figsize=(13.5, 4.8), gridspec_kw={"width_ratios": [1, 1.15]}, layout="constrained"
    )
    y = np.arange(len(order))[::-1]
    ax0.barh(
        y, [counts[c] for c in order], color=[DOMAIN_COLOR[DOMAIN.get(c, "radio")] for c in order]
    )
    for yi, c in zip(y, order, strict=True):
        ax0.text(counts[c] * 1.08, yi, f"{counts[c]:,}", va="center", fontsize=8)
    ax0.set_yticks(y, order)
    ax0.set_xscale("log")
    ax0.set_xlim(30, counts.max() * 4)
    ax0.set_xlabel("LWA sources with exactly one counterpart")
    n_any = assoc["meta_id"].nunique()
    ax0.set_title(f"Unique associations ({tree}; {n_any:,} of {n_core:,} core-clean sources)")
    handles = [Patch(color=color, label=dom) for dom, color in DOMAIN_COLOR.items()]
    ax0.legend(handles=handles, fontsize=8, loc="lower right")

    classifiers = [
        c
        for c in (
            "RFC",
            "MilliQuas",
            "NEDLVS",
            "eRASS3",
            "Xu2022",
            "Freund2022",
            "TeVCat",
        )
        if c in counts.index
    ]
    if not classifiers:
        ax1.set_axis_off()
        ax1.text(0.5, 0.5, "no classifying catalogs in associations", ha="center", va="center")
        _save(fig, "fig5_crossmatch_summary.png")
        return
    tab = (
        assoc[assoc["catalog"].isin(classifiers)]
        .groupby(["catalog", "class_harmonized"])
        .size()
        .unstack(fill_value=0)
        .reindex(classifiers)
    )
    frac = tab.div(tab.sum(axis=1), axis=0)
    yy = np.arange(len(classifiers))[::-1]
    left = np.zeros(len(classifiers))
    for cls in [c for c in CLASS_COLOR if c in frac.columns]:
        ax1.barh(yy, frac[cls], left=left, color=CLASS_COLOR[cls], label=cls, edgecolor="w", lw=0.5)
        left += frac[cls].to_numpy()
    ax1.set_yticks(yy, [f"{c}\n(n={int(tab.loc[c].sum()):,})" for c in classifiers], fontsize=8)
    ax1.set_xlim(0, 1)
    ax1.set_xlabel("Fraction of unique matches by harmonized class")
    ax1.set_title("What the classifying catalogs say the LWA sources are")
    ax1.legend(
        fontsize=8,
        ncol=8,
        loc="upper center",
        bbox_to_anchor=(0.5, -0.12),
        columnspacing=1.0,
        handlelength=1.2,
    )
    _save(fig, "fig5_crossmatch_summary.png")


def fig_flux_and_astrometry(spec: pd.DataFrame, tree: str) -> None:
    fig, (ax0, ax1) = plt.subplots(1, 2, figsize=(11.5, 4.6), layout="constrained")
    total_col = _flux_col(spec, "Total_flux", "73MHz")
    peak_col = _flux_col(spec, "Peak_flux", "73MHz")
    cal_note = "calibrated" if "_cal_" in total_col else "apparent"
    uniq = spec["n_assoc_VLSSR"] == 1
    d = spec.loc[uniq & (spec[total_col] > 0) & (spec["Peak_flux_VLSSR"] > 0)]
    hb = ax0.hexbin(
        d["Peak_flux_VLSSR"],
        d[total_col],
        xscale="log",
        yscale="log",
        gridsize=60,
        bins="log",
        cmap="viridis",
        mincnt=1,
    )
    lim = [0.2, 300]
    ax0.plot(lim, lim, "k--", lw=1)
    ax0.set_xlim(lim)
    ax0.set_ylim(lim)
    ax0.set_xlabel("VLSSR 74 MHz peak (Jy/beam)")
    ax0.set_ylabel(f"OVRO-LWA 73 MHz total ({cal_note}, Jy)")
    ax0.set_title(f"Flux scale: unique VLSSR matches (n={len(d):,})")
    fig.colorbar(hb, ax=ax0, label="sources per bin")

    bins = np.linspace(-0.6, 0.8, 71)
    for kind, col, color in (
        ("Total", total_col, "#c0392b"),
        ("Peak", peak_col, "#1b4f72"),
    ):
        r = np.log10(d[col] / d["Peak_flux_VLSSR"])
        r = r[np.isfinite(r)]
        ax1.hist(
            r,
            bins=bins,
            histtype="step",
            color=color,
            lw=1.5,
            label=f"{kind}: median ×{10 ** r.median():.2f}, "
            f"68% [{10 ** r.quantile(0.16):.2f}, {10 ** r.quantile(0.84):.2f}]",
        )
        print(
            f"[{tree}] {kind}73({cal_note})/VLSSR peak: "
            f"n={len(r)} median={10 ** r.median():.3f}"
        )
    ax1.axvline(0, color="k", lw=0.8, ls=":")
    ax1.set_xlabel(rf"$\log_{{10}}$(LWA 73 MHz {cal_note} / VLSSR peak)")
    ax1.set_ylabel("sources")
    ax1.set_title("LWA / VLSSR flux ratio")
    ax1.set_ylim(0, ax1.get_ylim()[1] * 1.25)
    ax1.legend(fontsize=8, loc="upper right")
    _save(fig, "fig4_flux_and_astrometry.png")


def _rainbow_catalog_colors(
    catalogs: list[str],
    *,
    blue_catalog: str | None = None,
) -> dict[str, tuple[float, ...]]:
    """Assign ``rainbow`` colours in the given order; pin ``blue_catalog`` to blue.

    ``matplotlib``'s ``rainbow`` maps 0→violet, ~0.2→blue, 1→red. Catalogs
    before the blue anchor stretch toward violet; those after stretch to red.
    With no anchor, samples run blue→red across the list.
    """
    cmap = plt.colormaps["rainbow"]
    blue = 0.2
    if not catalogs:
        return {}
    if blue_catalog is None or blue_catalog not in catalogs:
        samples = np.linspace(blue, 1.0, len(catalogs))
        return {c: cmap(s) for c, s in zip(catalogs, samples, strict=True)}
    i_blue = catalogs.index(blue_catalog)
    samples = np.empty(len(catalogs))
    samples[i_blue] = blue
    if i_blue > 0:
        samples[:i_blue] = np.linspace(0.0, blue, i_blue + 1, endpoint=True)[:-1]
    n_lo = len(catalogs) - i_blue - 1
    if n_lo > 0:
        samples[i_blue + 1 :] = np.linspace(blue, 1.0, n_lo + 1, endpoint=True)[1:]
    return {c: cmap(s) for c, s in zip(catalogs, samples, strict=True)}


def _astrometry_catalog_colors(catalogs: list[str]) -> dict[str, tuple[float, ...]]:
    """Rainbow colours in frequency order; VLASS lands on blue."""
    ordered = sorted(
        catalogs,
        key=lambda c: _ASTROMETRY_CATALOG_FREQ_HZ[c],
        reverse=True,
    )
    return _rainbow_catalog_colors(ordered, blue_catalog="VLASS")


# Optical / X-ray / VHE catalogs for Fig. 4b, TeVCat→MilliQuas along rainbow
# (TeVCat pinned to blue like VLASS in Fig. 4a; MilliQuas lands on red).
_MWL_ASTROMETRY_CATALOGS: tuple[str, ...] = (
    "TeVCat",
    "eRASS3",
    "2RXS",
    "Xu2022",
    "MCXC",
    "RedMaPPer",
    "Freund2022",
    "UNVEIL",
    "NEDLVS",
    "MilliQuas",
)


def _sep_by_catalog(
    meta_pos: pd.DataFrame, assoc: pd.DataFrame, catalogs: list[str]
) -> tuple[pd.DataFrame, list[str]]:
    """Unique-assoc separations (arcsec) vs fused LWA position; drop empty catalogs."""
    pos = assoc.merge(meta_pos, on="meta_id", how="inner")
    sep = (
        SkyCoord(pos["RA"].to_numpy() * u.deg, pos["DEC"].to_numpy() * u.deg)
        .separation(SkyCoord(pos["ref_ra"].to_numpy() * u.deg, pos["ref_dec"].to_numpy() * u.deg))
        .arcsec
    )
    pos = pos.assign(lwa_sep_arcsec=sep)
    present = [c for c in catalogs if not pos.loc[pos["catalog"] == c, "lwa_sep_arcsec"].empty]
    return pos, present


def _plot_sep_histograms(
    pos: pd.DataFrame,
    catalogs: list[str],
    colors: dict[str, object],
    *,
    tree: str,
    title: str,
    outfile: str,
    sbins: np.ndarray | None = None,
    ylog: bool = False,
) -> None:
    if sbins is None:
        # Default for Fig. 4b: ~2× coarser than the radio panel's 60 edges.
        sbins = np.logspace(-0.5, 3.5, 33)
    fig = plt.figure(figsize=(10.5, 4.8), layout="constrained")
    gs = fig.add_gridspec(1, 2, width_ratios=[3.4, 1.15])
    ax = fig.add_subplot(gs[0, 0])
    ax_leg = fig.add_subplot(gs[0, 1])
    ax_leg.set_axis_off()
    for cat in catalogs:
        s = pos.loc[pos["catalog"] == cat, "lwa_sep_arcsec"]
        ax.hist(
            s,
            bins=sbins,
            histtype="step",
            lw=1.5,
            color=colors[cat],
            density=False,
            label=f"{cat}: median {s.median():.0f}″ (n={len(s):,})",
        )
        print(
            f"[{tree}] LWA fused position vs {cat}: median={s.median():.1f} arcsec "
            f"p90={s.quantile(0.9):.1f}"
        )
    ax.set_xscale("log")
    if ylog:
        ax.set_yscale("log")
        ax.set_ylim(bottom=0.8)
    ax.set_xlabel("LWA fused position − reference position (arcsec)")
    ax.set_ylabel("unique matches")
    ax.set_title(title)
    handles, labels = ax.get_legend_handles_labels()
    ax_leg.legend(handles, labels, loc="upper left", fontsize=8, frameon=True)
    _save(fig, outfile)


def fig_astrometry(meta_pos: pd.DataFrame, assoc: pd.DataFrame, tree: str) -> None:
    catalogs = list(_ASTROMETRY_CATALOG_FREQ_HZ)
    pos, present = _sep_by_catalog(meta_pos, assoc, catalogs)
    colors = _astrometry_catalog_colors(present)
    _plot_sep_histograms(
        pos,
        present,
        colors,
        tree=tree,
        title="Astrometry against radio / VLBI catalogs",
        outfile="fig4a_astrometry.png",
        sbins=np.logspace(-0.5, 3, 60),
        ylog=True,
    )


def fig_astrometry_mwl(meta_pos: pd.DataFrame, assoc: pd.DataFrame, tree: str) -> None:
    pos, present = _sep_by_catalog(meta_pos, assoc, list(_MWL_ASTROMETRY_CATALOGS))
    # Keep the declared TeVCat→MilliQuas order (not re-sorted by n).
    colors = _rainbow_catalog_colors(present, blue_catalog="TeVCat")
    _plot_sep_histograms(
        pos,
        present,
        colors,
        tree=tree,
        title="Astrometry against optical / X-ray / VHE catalogs",
        outfile="fig4b_astrometry_mwl.png",
        ylog=True,
    )


def fig_spectra(spec: pd.DataFrame, assoc: pd.DataFrame, tree: str) -> None:
    """Spectral-index panels from saved ``spec_*`` columns, else an in-memory fit."""
    if "spec_model_a1" in spec.columns and spec["spec_model_a1"].notna().any():
        fit = spec
        print(f"[{tree}] using saved spec_* columns from metacatalog_spectral.parquet")
    else:
        cfg = SpectralFitConfig(
            bands=BANDS,
            ref_freq_mhz=SUBBAND_REF_FREQ_MHZ,
            flux_kind="total",
            unconfused_only=True,
        )
        fit = fit_metacatalog_spectra(spec, config=cfg).metacatalog
        print(f"[{tree}] no saved spec_*; fitted in memory with library defaults")

    good = fit["spec_model_n_flux"] >= 8
    a1 = fit["spec_model_a1"]
    print(
        f"[{tree}] fitted(>=2)={(fit['spec_model_n_flux'] >= 2).sum():,} "
        f"n_flux>=8={good.sum():,} median a1={a1[good].median():.3f} "
        f"terms={fit.loc[good, 'spec_model_n_terms'].value_counts().sort_index().to_dict()}"
    )

    sample_defs = [
        ("all core-clean", fit["meta_id"], "0.4"),
        ("VLBI-compact (RFC)", assoc.loc[assoc["catalog"] == "RFC", "meta_id"], "#c0392b"),
        (
            "RFC AGN/QSO",
            assoc.loc[
                (assoc["catalog"] == "RFC") & (assoc["class_harmonized"] == "agn"), "meta_id"
            ],
            "#8172b2",
        ),
        (
            "QSO/AGN (MilliQuas)",
            assoc.loc[
                (assoc["catalog"] == "MilliQuas") & (assoc["class_harmonized"] == "agn"),
                "meta_id",
            ],
            "#9467bd",
        ),
        (
            "nearby galaxies (NED-LVS)",
            assoc.loc[assoc["catalog"] == "NEDLVS", "meta_id"],
            "#2e86c1",
        ),
        (
            "eRASS extragalactic",
            assoc.loc[
                (assoc["catalog"] == "eRASS3") & (assoc["class_harmonized"] == "galaxy"),
                "meta_id",
            ],
            "#e67e22",
        ),
        ("TeVCat", assoc.loc[assoc["catalog"] == "TeVCat", "meta_id"], "#8c564b"),
        (
            "X-ray clusters (Xu+22)",
            assoc.loc[assoc["catalog"] == "Xu2022", "meta_id"],
            "#17becf",
        ),
    ]
    samples = [(label, ids, color) for label, ids, color in sample_defs if len(ids) > 0]

    fig, (ax0, ax1, ax2) = plt.subplots(1, 3, figsize=(15.5, 4.6), layout="constrained")
    bins = np.linspace(-2.5, 1.0, 50)
    for label, ids, color in samples:
        sel = good & fit["meta_id"].isin(set(ids))
        v = a1[sel].dropna()
        if v.empty:
            continue
        text = f"{label}: median {v.median():+.2f} (n={len(v):,})"
        if len(v) >= 200:
            ax0.hist(
                v,
                bins=bins,
                histtype="step",
                density=True,
                color=color,
                lw=2.2 if label.startswith("all") else 1.4,
                label=text,
            )
        else:
            ax0.axvline(v.median(), color=color, ls="--", lw=1.4, label=text)
        print(
            f"[{tree}] a1 {label}: n={len(v)} median={v.median():.3f} "
            f"p16={v.quantile(0.16):.3f} p84={v.quantile(0.84):.3f} "
            f"frac(a1>-0.5)={(v > -0.5).mean():.3f}"
        )
    ax0.set_xlabel(r"spectral index at 55 MHz, $a_1$  ($S\propto\nu^{a_1}$)")
    ax0.set_ylabel("normalized density")
    ax0.set_title("In-band (18–82 MHz) spectral index by class")
    ax0.set_ylim(0, ax0.get_ylim()[1] * 1.3)
    ax0.legend(fontsize=7.5, loc="upper left")

    total_73 = _flux_col(fit, "Total_flux", "73MHz")
    nv = good & (fit["n_assoc_NVSS"] == 1) & (fit["n_confused_73MHz"] == 1)
    nv &= (fit[total_73] > 0) & (fit["Total_flux_NVSS"] > 0)
    a_hi = np.log(fit.loc[nv, "Total_flux_NVSS"] / fit.loc[nv, total_73]) / np.log(
        NVSS_FREQ_HZ / 73e6
    )
    hb = ax1.hexbin(
        a_hi,
        a1[nv],
        gridsize=45,
        extent=(-1.8, 0.4, -2.2, 0.8),
        bins="log",
        cmap="viridis",
        mincnt=1,
    )
    ax1.plot([-1.8, 0.4], [-1.8, 0.4], "k--", lw=1, label="pure power law")
    ax1.set_xlabel(r"two-point index $\alpha$(73 MHz → 1.4 GHz, NVSS)")
    ax1.set_ylabel(r"in-band index at 55 MHz, $a_1$")
    ax1.set_title(f"In-band vs LWA–NVSS index (unique NVSS, n={int(nv.sum()):,})")
    ax1.legend(fontsize=8, loc="lower right")
    fig.colorbar(hb, ax=ax1, label="sources per bin")
    d_alpha = a1[nv] - a_hi
    print(
        f"[{tree}] NVSS two-point alpha median={a_hi.median():.3f}; "
        f"a1-alpha median={d_alpha.median():+.3f}; "
        f"frac flatter in band by >0.3: {(d_alpha > 0.3).mean():.3f}"
    )

    s55 = np.exp(fit["spec_model_a0"].to_numpy())
    for label, ids, color in samples:
        sel = (good & fit["meta_id"].isin(set(ids))).to_numpy()
        med, lo, hi = [], [], []
        for band in BANDS:
            col = _flux_col(fit, "Total_flux", band)
            f = fit[col].to_numpy()
            ok = sel & (f > 0) & (fit[f"n_confused_{band}"].to_numpy() == 1)
            r = f[ok] / s55[ok]
            enough = len(r) >= 20
            med.append(np.median(r) if enough else np.nan)
            lo.append(np.percentile(r, 16) if enough else np.nan)
            hi.append(np.percentile(r, 84) if enough else np.nan)
        ax2.plot(
            FREQ_MHZ,
            med,
            "o-",
            color=color,
            ms=4,
            lw=2.2 if label.startswith("all") else 1.3,
            label=label,
        )
        if label.startswith("all"):
            ax2.fill_between(FREQ_MHZ, lo, hi, color=color, alpha=0.15, lw=0)
    ax2.plot(FREQ_MHZ, (FREQ_MHZ / SUBBAND_REF_FREQ_MHZ) ** -0.8, "k:", label=r"$\nu^{-0.8}$")
    ax2.set_xscale("log")
    ax2.set_yscale("log")
    ax2.set_xticks([20, 30, 40, 50, 60, 80], ["20", "30", "40", "50", "60", "80"])
    ax2.set_yticks([0.5, 1, 2, 3], ["0.5", "1", "2", "3"])
    ax2.set_xlabel("Frequency (MHz)")
    ax2.set_ylabel(r"$S_\nu$ / model $S_{55\,\mathrm{MHz}}$ (unconfused bands)")
    ax2.set_title("Median SED by class")
    ax2.grid(alpha=0.3, which="both")
    ax2.legend(fontsize=7.5, loc="lower left")
    _save(fig, "fig6_spectra.png")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--detect-dir", type=Path, default=DEFAULT_DETECT_DIR)
    parser.add_argument("--crossmatch-dir", type=Path, default=DEFAULT_CROSSMATCH_DIR)
    args = parser.parse_args()

    pd.set_option("display.width", 220)
    plt.rcParams.update(
        {"axes.titlesize": 10, "axes.labelsize": 9, "xtick.labelsize": 8, "ytick.labelsize": 8}
    )

    detect = CatalogLayout(args.detect_dir)
    cats = load_band_catalogs(detect)
    summary = band_summary(detect, cats)
    print(summary.round(3).to_string())
    fig_detect_by_band(summary, _tree_label(detect.root))
    fig_beam_model(detect, cats, summary)
    fig_sky_and_multiplicity(detect)

    xm = CatalogLayout(args.crossmatch_dir)
    tree = _tree_label(xm.root)
    meta = pd.read_parquet(xm.metacatalog(), columns=["meta_id", "RA", "DEC", "quality_flag"])
    n_core = int(((meta["quality_flag"] & CORE_CLEAN_EXCLUDE_MASK) == 0).sum())
    assoc = harmonize_associations(read_associations(xm))
    spec = pd.read_parquet(xm.metacatalog_spectral())
    fig_flux_and_astrometry(spec, tree)
    fig_astrometry(meta[["meta_id", "RA", "DEC"]], assoc, tree)
    fig_astrometry_mwl(meta[["meta_id", "RA", "DEC"]], assoc, tree)
    fig_crossmatch_summary(assoc, n_core, tree)
    fig_spectra(spec, assoc, tree)


if __name__ == "__main__":
    main()
