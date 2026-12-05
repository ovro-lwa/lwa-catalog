"""SED gallery / overlay plots for metacatalog ``meta_id`` samples."""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np
import pandas as pd

from lwa_catalog.analyze.spectral import (
    SingleSpectrumFit,
    evaluate_taylor_spectrum,
    gather_band_flux_measurements,
    resolve_sed_bands,
    row_to_spectrum_fit,
)
from lwa_catalog.constants import SUBBAND_BANDS_MHZ


def _flux_at_ref_mhz(
    nu_mhz: np.ndarray,
    flux_jy: np.ndarray,
    *,
    ref_mhz: float,
    fit: SingleSpectrumFit | None,
) -> float:
    """Positive finite S(ν_ref) from Taylor fit or log–log interpolation."""
    ref = float(ref_mhz)
    if fit is not None:
        s = float(evaluate_taylor_spectrum(np.array([ref * 1e6]), fit)[0])
        if np.isfinite(s) and s > 0:
            return s
    ok = np.isfinite(nu_mhz) & np.isfinite(flux_jy) & (flux_jy > 0) & (nu_mhz > 0)
    if ok.sum() == 0:
        return float("nan")
    x = nu_mhz[ok]
    y = flux_jy[ok]
    order = np.argsort(x)
    x, y = x[order], y[order]
    if x.size == 1:
        return float(y[0]) if np.isclose(x[0], ref, rtol=0.05) else float("nan")
    if ref < x[0] or ref > x[-1]:
        # Nearest in-band point if ref is outside the measured span.
        return float(y[np.argmin(np.abs(x - ref))])
    return float(np.exp(np.interp(np.log(ref), np.log(x), np.log(y))))


def _spectrum_arrays(
    row: pd.Series,
    *,
    flux_kind: str = "total",
    normalize_mhz: float | None = None,
    flux_scale: str = "auto",
) -> dict | None:
    """Return plotted arrays and metadata for one catalog row.

    Returns
    -------
    dict or None
        Keys: label, nu_mhz, flux, err, is_lwa, is_fit, fit, scale.
        ``scale`` is S(ν_ref) when normalizing, else 1.0. None if unusable.
    """
    meta_id = row.get("meta_id")
    label = f"meta_id={int(meta_id)}" if pd.notna(meta_id) else "source"

    sed_bands = resolve_sed_bands(row, flux_kind=flux_kind)
    nu_hz, flux_jy, err_jy, point_bands = gather_band_flux_measurements(
        row,
        bands=sed_bands,
        flux_kind=flux_kind,
        flux_scale=flux_scale,
    )
    if nu_hz.size == 0:
        return None

    _, _, _, fit_bands = gather_band_flux_measurements(
        row,
        bands=sed_bands,
        flux_kind=flux_kind,
        unconfused_only=True,
        flux_scale=flux_scale,
    )
    fit_band_set = set(fit_bands)
    nu_mhz = nu_hz / 1e6
    lwa_set = set(SUBBAND_BANDS_MHZ)
    is_lwa = np.array([b in lwa_set for b in point_bands], dtype=bool)
    is_fit = np.array([b in fit_band_set for b in point_bands], dtype=bool)
    fit = row_to_spectrum_fit(row)

    scale = 1.0
    if normalize_mhz is not None:
        # Prefer unconfused points for the reference scale.
        ref_flux = flux_jy.copy()
        ref_nu = nu_mhz.copy()
        if is_fit.any():
            ref_flux = flux_jy[is_fit]
            ref_nu = nu_mhz[is_fit]
        scale = _flux_at_ref_mhz(ref_nu, ref_flux, ref_mhz=float(normalize_mhz), fit=fit)
        if not (np.isfinite(scale) and scale > 0):
            return None

    return {
        "label": label,
        "meta_id": int(meta_id) if pd.notna(meta_id) else None,
        "nu_mhz": nu_mhz,
        "flux": flux_jy / scale,
        "err": err_jy / scale,
        "is_lwa": is_lwa,
        "is_fit": is_fit,
        "fit": fit,
        "scale": float(scale),
    }


def _ylim_from_data(
    flux: np.ndarray,
    err: np.ndarray,
    *,
    pad: float = 1.15,
) -> tuple[float, float] | None:
    """Positive y-limits from data ± errors only (ignore Taylor curves)."""
    err_finite = np.where(np.isfinite(err), err, 0.0)
    y_lo = flux - err_finite
    y_hi = flux + err_finite
    pos_lo = y_lo[np.isfinite(y_lo) & (y_lo > 0)]
    pos_hi = y_hi[np.isfinite(y_hi) & (y_hi > 0)]
    if pos_lo.size == 0:
        pos_lo = flux[np.isfinite(flux) & (flux > 0)]
    if pos_hi.size == 0:
        pos_hi = flux[np.isfinite(flux) & (flux > 0)]
    if pos_lo.size == 0 or pos_hi.size == 0:
        return None
    ymin = float(pos_lo.min())
    ymax = float(pos_hi.max())
    if not (ymin < ymax):
        return None
    return ymin / pad, ymax * pad


def _draw_spectrum(
    ax,
    spec: dict,
    *,
    color=None,
    normalize_mhz: float | None = None,
    show_label: bool = False,
    alpha: float = 0.9,
    y_clip: tuple[float, float] | None = None,
) -> None:
    """Draw one prepared spectrum dict onto *ax*.

    *y_clip* (ymin, ymax) limits Taylor curve samples so extreme fits do not
    stretch a shared log axis (data ± errors still set the limits).
    """
    nu_mhz = spec["nu_mhz"]
    flux = spec["flux"]
    err = spec["err"]
    is_lwa = spec["is_lwa"]
    is_fit = spec["is_fit"]
    label = spec["label"] if show_label else None

    legend_used = False

    def _errorbar(mask: np.ndarray, *, fmt: str, markersize: float) -> None:
        nonlocal legend_used
        if not mask.any():
            return
        lbl = None
        if show_label and not legend_used:
            lbl = label
            legend_used = True
        ax.errorbar(
            nu_mhz[mask],
            flux[mask],
            yerr=err[mask],
            fmt=fmt,
            capsize=2,
            markersize=markersize,
            markeredgewidth=1.6 if fmt == "x" else 1.0,
            color=color,
            alpha=alpha,
            label=lbl,
        )

    _errorbar(is_lwa & is_fit, fmt="o", markersize=5)
    _errorbar(is_lwa & ~is_fit, fmt="x", markersize=6)
    _errorbar((~is_lwa) & is_fit, fmt="s", markersize=4)
    _errorbar((~is_lwa) & ~is_fit, fmt="x", markersize=6)

    fit = spec["fit"]
    if fit is not None:
        nu_curve = np.geomspace(float(nu_mhz.min()), float(nu_mhz.max()), 80)
        with np.errstate(over="ignore", invalid="ignore"):
            y_curve = evaluate_taylor_spectrum(nu_curve * 1e6, fit)
        if normalize_mhz is not None:
            y_curve = y_curve / spec["scale"]
        ok = np.isfinite(y_curve) & (y_curve > 0)
        if y_clip is not None:
            ok &= (y_curve >= y_clip[0]) & (y_curve <= y_clip[1])
        if ok.any():
            ax.plot(nu_curve[ok], y_curve[ok], "-", lw=1.2, color=color, alpha=alpha)


def _flux_ylabel(flux_kind: str, normalize_mhz: float | None) -> str:
    if normalize_mhz is not None:
        return rf"$S(\nu)/S({normalize_mhz:g}\,\mathrm{{MHz}})$"
    if flux_kind == "total":
        return "Total flux (Jy)"
    return "Peak flux (Jy/beam)"


def plot_spectra_for_meta_ids(
    meta_ids: Sequence[int],
    metacatalog: pd.DataFrame,
    *,
    max_n: int = 12,
    ncols: int = 3,
    flux_kind: str = "total",
    flux_scale: str = "auto",
    layout: str = "gallery",
    normalize_mhz: float | None = None,
    figsize_per: tuple[float, float] = (3.6, 2.8),
    figsize_overlay: tuple[float, float] = (8.0, 5.0),
):
    """Plot SEDs for a list of ``meta_id``s.

    Parameters
    ----------
    layout
        ``"gallery"`` — one subplot per source; ``"overlay"`` — all on one axes.
    normalize_mhz
        If set, divide each SED by ``S(ν_ref)`` (Taylor when available, else
        log–log interpolation of unconfused points). Sources without a usable
        scale are skipped.
    flux_scale
        Passed to :func:`gather_band_flux_measurements` (``"auto"`` prefers
        FEATHER3 ``*_cal`` when present).

    Y-limits follow the data (± errors), not the Taylor curves.
    Missing ids are skipped (printed). Returns ``(fig, used_ids)``.
    """
    import matplotlib.pyplot as plt

    if "meta_id" not in metacatalog.columns:
        raise ValueError("metacatalog missing meta_id column")
    layout = str(layout).strip().lower()
    if layout not in {"gallery", "overlay"}:
        raise ValueError(f"layout must be 'gallery' or 'overlay', got {layout!r}")

    wanted = [int(x) for x in list(meta_ids)[: int(max_n)]]
    by_id = metacatalog.drop_duplicates(subset=["meta_id"]).set_index("meta_id", drop=False)
    rows: list[pd.Series] = []
    missing: list[int] = []
    for mid in wanted:
        if mid in by_id.index:
            hit = by_id.loc[mid]
            rows.append(hit.iloc[0] if isinstance(hit, pd.DataFrame) else hit)
        else:
            missing.append(mid)
    if missing:
        print(
            f"meta_ids not in metacatalog ({len(missing)}): "
            f"{missing[:20]}{'…' if len(missing) > 20 else ''}"
        )

    specs: list[dict] = []
    skipped_norm: list[int] = []
    for row in rows:
        spec = _spectrum_arrays(
            row,
            flux_kind=flux_kind,
            normalize_mhz=normalize_mhz,
            flux_scale=flux_scale,
        )
        if spec is None:
            mid = int(row["meta_id"]) if pd.notna(row.get("meta_id")) else -1
            if normalize_mhz is not None:
                skipped_norm.append(mid)
            continue
        specs.append(spec)
    if skipped_norm:
        print(
            f"skipped (no S at {normalize_mhz:g} MHz): "
            f"{skipped_norm[:20]}{'…' if len(skipped_norm) > 20 else ''}"
        )
    if not specs:
        print("No matching rows to plot.")
        return None, []

    used_ids = [s["meta_id"] for s in specs if s["meta_id"] is not None]
    norm_note = (
        f", normalized @ {normalize_mhz:g} MHz" if normalize_mhz is not None else ""
    )
    ylabel = _flux_ylabel(flux_kind, normalize_mhz)

    if layout == "overlay":
        fig, ax = plt.subplots(figsize=figsize_overlay)
        cmap = plt.cm.viridis
        colors = cmap(np.linspace(0.15, 0.85, len(specs)))
        data_flux = [s["flux"] for s in specs]
        data_err = [s["err"] for s in specs]
        ylim = _ylim_from_data(np.concatenate(data_flux), np.concatenate(data_err))
        for spec, color in zip(specs, colors, strict=True):
            _draw_spectrum(
                ax,
                spec,
                color=color,
                normalize_mhz=normalize_mhz,
                show_label=len(specs) <= 20,
                alpha=0.85,
                y_clip=ylim,
            )
        if normalize_mhz is not None:
            ax.axvline(float(normalize_mhz), color="0.5", ls=":", lw=1)
            ax.axhline(1.0, color="0.5", ls=":", lw=1)
        ax.set_xscale("log")
        ax.set_yscale("log")
        if ylim is not None:
            ax.set_ylim(*ylim)
        ax.grid(True, which="both", alpha=0.3)
        ax.set_xlabel("Frequency (MHz)")
        ax.set_ylabel(ylabel)
        ax.set_title(f"SEDs for {len(specs)} meta_id(s){norm_note}")
        if len(specs) <= 20:
            ax.legend(fontsize=8, loc="best", frameon=False)
        fig.tight_layout()
        return fig, used_ids

    n = len(specs)
    ncols = max(1, int(ncols))
    nrows = int(np.ceil(n / ncols))
    fig, axes = plt.subplots(
        nrows,
        ncols,
        figsize=(figsize_per[0] * ncols, figsize_per[1] * nrows),
        squeeze=False,
    )
    for i, spec in enumerate(specs):
        r, c = divmod(i, ncols)
        ax = axes[r][c]
        ylim = _ylim_from_data(spec["flux"], spec["err"])
        _draw_spectrum(
            ax,
            spec,
            normalize_mhz=normalize_mhz,
            show_label=False,
            y_clip=ylim,
        )
        if normalize_mhz is not None:
            ax.axvline(float(normalize_mhz), color="0.5", ls=":", lw=1)
            ax.axhline(1.0, color="0.5", ls=":", lw=1)
        ax.set_xscale("log")
        ax.set_yscale("log")
        if ylim is not None:
            ax.set_ylim(*ylim)
        ax.grid(True, which="both", alpha=0.3)
        ax.set_title(spec["label"], fontsize=9)
    for j in range(n, nrows * ncols):
        r, c = divmod(j, ncols)
        axes[r][c].set_axis_off()

    for ax in axes[-1, :]:
        ax.set_xlabel("Frequency (MHz)")
    for ax in axes[:, 0]:
        ax.set_ylabel(ylabel)
    fig.suptitle(f"SEDs for {len(specs)} meta_id(s){norm_note}", y=1.01)
    fig.tight_layout()
    return fig, used_ids
