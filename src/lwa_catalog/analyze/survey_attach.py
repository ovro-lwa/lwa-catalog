"""Attach external radio surveys onto an LWA metacatalog as photometric bands.

Unmatched survey sources are not seeded as new rows. ``match_RA`` /
``match_DEC`` / ``match_source`` / ``match_sigma_deg`` record the best cascaded
match position and 1σ radius (survey coords after bijective
VLSSR→NVSS→RACSmid→RACSlow2→RACShigh→VLASS when enabled; otherwise native
LWA). Top-level LWA astrometry and ``BMAJ_match`` are left unchanged.

Default ranking is positional PUMA best-:math:`P(H|D)` (Approach B): among
``associate_catalogs`` hits, store the survey row with highest posterior when
``P >=`` :attr:`~lwa_catalog.analyze.puma_bayes.PumaBayesConfig.prob_thresh`
(default 0.8). Always write ``puma_p_{band}`` (best ``P``, or NaN if no hits).
Below threshold, photometric band columns stay empty / NaN and the band is
**not** added to ``bands_present``, but ``n_assoc_{band}`` still counts every
beam-gate hit. Opt out with ``ranking="peak_flux"`` (brightest Total/Peak).

``n_confused_{band}`` counts how many metacatalog rows claim the **stored**
survey source (0 when the PUMA accept gate rejects).

Do not treat ``n_assoc_{band} > 0`` alone as photometric accept — use finite
``Total_flux_{band}`` / ``Peak_flux_{band}`` or ``puma_p_{band} >=`` threshold.

LoDeSS is photometrically attached after the cascade (same PSF-ordered attach
list) but does **not** advance the bootstrap frame.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Literal

import numpy as np
import pandas as pd

from lwa_catalog.analyze.bootstrap import (
    advance_bootstrap_frame,
    bijective_map_from_hits,
    native_lwa_frame,
)
from lwa_catalog.analyze.crossmatch_radius import (
    LODES_REFERENCE_RADIUS_LOCALIZATION,
    LWA_CROSSMATCH_RADIUS_BEAM,
    NVSS_REFERENCE_RADIUS_LOCALIZATION,
    RACS_REFERENCE_RADIUS_LOCALIZATION,
    VLASS_REFERENCE_RADIUS_LOCALIZATION,
    VLSSR_REFERENCE_RADIUS_FIXED,
    CrossmatchRadiusSpec,
    apply_match_radius,
    match_radius_deg,
)
from lwa_catalog.analyze.lodess import _footprint_filter_lodess
from lwa_catalog.analyze.nvss import _footprint_filter_nvss
from lwa_catalog.analyze.puma_bayes import (
    PumaBayesConfig,
    footprint_overlap_sr,
    iso_sigma_from_errors,
    scaled_density,
    score_neighbors,
    sigma_1d_deg_from_bmaj,
)
from lwa_catalog.analyze.vlass import _footprint_filter_vlass
from lwa_catalog.analyze.vlssr import _footprint_filter_vlssr
from lwa_catalog.constants import (
    GLEAM_POSITION_ERROR_DEFAULT_ARCSEC,
    LODES_DEC_MIN_DEG,
    LODES_POSITION_ERROR_DEFAULT_ARCSEC,
    NVSS_DEC_MIN_DEG,
    NVSS_POSITION_ERROR_DEFAULT_ARCSEC,
    RACS_DEC_MAX_DEG,
    RACS_POSITION_ERROR_DEFAULT_ARCSEC,
    SUBBAND_METACATALOG_FLUX_FIELDS,
    VLASS_BMAJ_ARCSEC,
    VLASS_DEC_MIN_DEG,
    VLSSR_POSITION_ERROR_ARCSEC,
)
from lwa_catalog.create.merge import (
    _accumulate_n_lst_contributions,
    _attach_band_columns,
    _claimant_counts,
    _empty_band_cols,
    _update_bands_present,
    associate_band_into_metacatalog,
    associate_catalogs,
)

# Default isotropic survey position σ (arcsec) when E_RA/E_DEC are missing.
_SURVEY_SIG_DEFAULT_ARCSEC: dict[str, float] = {
    "VLSSR": VLSSR_POSITION_ERROR_ARCSEC,
    "NVSS": NVSS_POSITION_ERROR_DEFAULT_ARCSEC,
    "RACSlow2": RACS_POSITION_ERROR_DEFAULT_ARCSEC,
    "RACSmid": RACS_POSITION_ERROR_DEFAULT_ARCSEC,
    "RACShigh": RACS_POSITION_ERROR_DEFAULT_ARCSEC,
    "VLASS": VLASS_BMAJ_ARCSEC,
    "LoDeSS": LODES_POSITION_ERROR_DEFAULT_ARCSEC,
    "GLEAM": GLEAM_POSITION_ERROR_DEFAULT_ARCSEC,
}

# Photometric attach order (PSF coarse → fine, then LoDeSS).
RADIO_SURVEY_BANDS: tuple[str, ...] = (
    "VLSSR",
    "NVSS",
    "RACSmid",
    "RACSlow2",
    "RACShigh",
    "VLASS",
    "LoDeSS",
)
# Position-bootstrap advance order (PSF coarse → fine; LoDeSS excluded).
CASCADE_SURVEY_BANDS: tuple[str, ...] = (
    "VLSSR",
    "NVSS",
    "RACSmid",
    "RACSlow2",
    "RACShigh",
    "VLASS",
)

_DEFAULT_REFERENCE_RADIUS: dict[str, CrossmatchRadiusSpec] = {
    "VLASS": VLASS_REFERENCE_RADIUS_LOCALIZATION,
    "NVSS": NVSS_REFERENCE_RADIUS_LOCALIZATION,
    "VLSSR": VLSSR_REFERENCE_RADIUS_FIXED,
    "RACSlow2": RACS_REFERENCE_RADIUS_LOCALIZATION,
    "RACSmid": RACS_REFERENCE_RADIUS_LOCALIZATION,
    "RACShigh": RACS_REFERENCE_RADIUS_LOCALIZATION,
    "LoDeSS": LODES_REFERENCE_RADIUS_LOCALIZATION,
}

# Radius adopted on the LWA match frame after a bijective hit to this survey.
_BOOTSTRAP_ADOPT_RADIUS: dict[str, CrossmatchRadiusSpec] = {
    "VLSSR": VLSSR_REFERENCE_RADIUS_FIXED,
    "NVSS": NVSS_REFERENCE_RADIUS_LOCALIZATION,
    "RACSlow2": RACS_REFERENCE_RADIUS_LOCALIZATION,
    "RACSmid": RACS_REFERENCE_RADIUS_LOCALIZATION,
    "RACShigh": RACS_REFERENCE_RADIUS_LOCALIZATION,
    "VLASS": VLASS_REFERENCE_RADIUS_LOCALIZATION,
}


def normalize_survey_band_catalog(survey_df: pd.DataFrame) -> pd.DataFrame:
    """Return a copy with merge-ready ``Peak_flux`` / ``Total_flux`` / ``source_file``.

    Catalogs that only publish peak brightness (e.g. VLSSR) get ``Total_flux``
    filled from ``Peak_flux`` so photometric attach and ``flux_kind="total"``
    spectral fits see a usable column.
    """
    out = survey_df.copy()
    if "Peak_flux" not in out.columns and "Peak_intensity" in out.columns:
        out["Peak_flux"] = pd.to_numeric(out["Peak_intensity"], errors="coerce")
    if "Peak_flux" not in out.columns:
        out["Peak_flux"] = np.nan
    if "Total_flux" not in out.columns:
        out["Total_flux"] = out["Peak_flux"]
    if "source_file" not in out.columns:
        if "Component_name" in out.columns:
            out["source_file"] = out["Component_name"].astype(str)
        elif "Name" in out.columns:
            out["source_file"] = out["Name"].astype(str)
        elif "name" in out.columns:
            out["source_file"] = out["name"].astype(str)
        elif "Field" in out.columns:
            out["source_file"] = out["Field"].astype(str)
        else:
            out["source_file"] = ""
    return out


def _bands_present_order(meta_df: pd.DataFrame, extra_bands: Sequence[str]) -> tuple[str, ...]:
    seen: list[str] = []
    if "bands_present" in meta_df.columns:
        for val in meta_df["bands_present"].tolist():
            for part in str(val).split(","):
                text = part.strip()
                if text and text not in seen:
                    seen.append(text)
    for band in extra_bands:
        if band not in seen:
            seen.append(band)
    return tuple(seen)


def _footprint_filter_survey(
    band: str,
    survey_df: pd.DataFrame,
    meta_df: pd.DataFrame,
) -> pd.DataFrame:
    if band == "NVSS":
        return _footprint_filter_nvss(survey_df, meta_df, dec_min_deg=NVSS_DEC_MIN_DEG)
    if band == "VLASS":
        return _footprint_filter_vlass(survey_df, meta_df, dec_min_deg=VLASS_DEC_MIN_DEG)
    if band == "VLSSR":
        return _footprint_filter_vlssr(survey_df, meta_df)
    if band == "LoDeSS":
        return _footprint_filter_lodess(
            survey_df, meta_df, dec_min_deg=LODES_DEC_MIN_DEG
        )
    if band in RACS_DEC_MAX_DEG:
        # Lazy import so ``python -m lwa_catalog.analyze.racs`` is not
        # pre-loaded via this module's package ``__init__`` chain.
        from lwa_catalog.analyze.racs import _footprint_filter_racs

        return _footprint_filter_racs(
            survey_df, meta_df, dec_max_deg=float(RACS_DEC_MAX_DEG[band])
        )
    return survey_df


def _lwa_sig_deg_from_meta(
    meta_df: pd.DataFrame,
    config: PumaBayesConfig,
) -> np.ndarray:
    """1σ LWA proxy from ``BMAJ_precise`` / ``BMAJ`` / ``BMAJ_match`` (degrees)."""
    if "BMAJ_precise" in meta_df.columns:
        b = pd.to_numeric(meta_df["BMAJ_precise"], errors="coerce").to_numpy(float)
    elif "BMAJ" in meta_df.columns:
        b = pd.to_numeric(meta_df["BMAJ"], errors="coerce").to_numpy(float)
    else:
        b = pd.to_numeric(meta_df["BMAJ_match"], errors="coerce").to_numpy(float)
    med = float(np.nanmedian(b)) if len(b) else float("nan")
    if not np.isfinite(med) or med <= 0.0:
        med = 500.0 / 3600.0
    b = np.where(np.isfinite(b) & (b > 0.0), b, med)
    return sigma_1d_deg_from_bmaj(
        b, f_beam=config.f_beam, sigma_sys_arcsec=config.sigma_sys_arcsec
    )


def _survey_sig_deg(survey_df: pd.DataFrame, band: str) -> np.ndarray:
    """Isotropic survey 1σ (degrees) from ``E_RA``/``E_DEC`` or catalog default."""
    default_as = float(_SURVEY_SIG_DEFAULT_ARCSEC.get(band, 3.0))
    default_deg = default_as / 3600.0
    if "E_RA" in survey_df.columns and "E_DEC" in survey_df.columns:
        return iso_sigma_from_errors(
            pd.to_numeric(survey_df["E_RA"], errors="coerce").to_numpy(float),
            pd.to_numeric(survey_df["E_DEC"], errors="coerce").to_numpy(float),
            default_deg,
        )
    return np.full(len(survey_df), default_deg, dtype=float)


def attach_band_puma_ranked(
    meta_df: pd.DataFrame,
    survey_df: pd.DataFrame,
    band: str,
    *,
    band_fields: Sequence[str] = SUBBAND_METACATALOG_FLUX_FIELDS,
    color_bands: Sequence[str],
    base_ra: np.ndarray | None,
    base_dec: np.ndarray | None,
    base_bmaj: np.ndarray,
    puma_config: PumaBayesConfig | None = None,
) -> tuple[pd.DataFrame, np.ndarray]:
    """Attach *band* using best positional ``P`` among beam-gate hits.

    Returns ``(attached_df, accepted_j)`` where ``accepted_j[i]`` is the survey
    iloc of the stored hit (−1 when unmatched or below threshold). Always writes
    ``puma_p_{band}``. ``n_assoc_{band}`` counts all hits even when rejected.
    """
    cfg = puma_config or PumaBayesConfig()
    work = meta_df.reset_index(drop=True)
    survey = survey_df.reset_index(drop=True)
    n_meta = len(work)
    accepted_j = np.full(n_meta, -1, dtype=int)
    puma_col = f"puma_p_{band}"

    if work.empty:
        out = associate_band_into_metacatalog(
            work,
            survey,
            band,
            assoc_bands=(band,),
            band_fields=band_fields,
            color_bands=color_bands,
            primary_flux=False,
            astrometry_from_highest_frequency=False,
            append_unmatched=False,
            update_bmaj_match=False,
            representative="peak_flux",
        )
        out[puma_col] = pd.Series(dtype=float)
        return out, accepted_j

    if base_ra is None:
        ra = work["RA"].to_numpy(dtype=float)
        dec = work["DEC"].to_numpy(dtype=float)
    else:
        ra = np.asarray(base_ra, dtype=float)
        dec = np.asarray(base_dec, dtype=float)
    radii = np.asarray(base_bmaj, dtype=float)
    match_base = pd.DataFrame({"RA": ra, "DEC": dec, "BMAJ": radii})
    hits, _ = associate_catalogs(match_base, survey)
    claimants = _claimant_counts(hits)

    empty_cols = _empty_band_cols(assoc_bands=(band,), band_fields=band_fields)
    if survey.empty:
        rows: list[dict] = []
        for _, mrow in work.iterrows():
            entry = mrow.to_dict()
            for col, value in empty_cols.items():
                entry.setdefault(col, value)
            entry[puma_col] = np.nan
            rows.append(entry)
        return pd.DataFrame(rows), accepted_j

    base_sig = _lwa_sig_deg_from_meta(work, cfg)
    other_sig = _survey_sig_deg(survey, band)
    nu_base = scaled_density(work, cfg.ra_lim, cfg.dec_lim)
    nu_other = scaled_density(survey, cfg.ra_lim, cfg.dec_lim)
    omega = footprint_overlap_sr(cfg.dec_lim)
    scores = score_neighbors(
        ra,
        dec,
        base_sig,
        survey["RA"].to_numpy(dtype=float),
        survey["DEC"].to_numpy(dtype=float),
        other_sig,
        hits,
        nu_base=max(float(nu_base), 1.0),
        nu_other=max(float(nu_other), 1.0),
        omega_overlap_sr=omega,
        config=cfg,
    )

    rows = []
    for i, mrow in work.iterrows():
        entry = mrow.to_dict()
        for col, value in empty_cols.items():
            entry.setdefault(col, value)
        band_hits = hits.get(i, [])
        n_hits = len(band_hits)
        p_best = float(scores.best_p[i]) if n_hits else float("nan")
        entry[puma_col] = p_best
        entry[f"n_assoc_{band}"] = n_hits
        j_best = int(scores.best_j[i]) if n_hits else -1
        accept = (
            n_hits > 0
            and j_best >= 0
            and np.isfinite(p_best)
            and p_best >= float(cfg.prob_thresh)
        )
        if accept:
            best = survey.iloc[j_best]
            _attach_band_columns(
                entry,
                best,
                band,
                n_hits,
                n_confused=claimants.get(j_best, 1),
                band_fields=band_fields,
            )
            _accumulate_n_lst_contributions(entry, best)
            _update_bands_present(entry, band, color_bands=color_bands)
            accepted_j[i] = j_best
        else:
            entry[f"n_confused_{band}"] = 0
        rows.append(entry)
    return pd.DataFrame(rows), accepted_j


def attach_survey_to_metacatalog(
    meta_df: pd.DataFrame,
    survey_df: pd.DataFrame,
    band: str,
    *,
    lwa_radius: CrossmatchRadiusSpec = LWA_CROSSMATCH_RADIUS_BEAM,
    reference_radius: CrossmatchRadiusSpec | None = None,
    band_fields: Sequence[str] = SUBBAND_METACATALOG_FLUX_FIELDS,
    color_bands: Sequence[str] | None = None,
    footprint_filter: bool = True,
    match_base: pd.DataFrame | None = None,
    ranking: Literal["puma", "peak_flux"] = "puma",
    puma_config: PumaBayesConfig | None = None,
) -> pd.DataFrame:
    """Attach one external catalog onto *meta_df* as photometric band *band*.

    Unmatched survey rows are discarded. Top-level ``RA``/``DEC``/shape,
    ``BMAJ_match``, ``origin_band``, and ``astrometry_band`` are not updated.

    Parameters
    ----------
    match_base
        Optional ``RA``/``DEC``/``BMAJ`` frame (iloc-aligned with *meta_df*) used
        for association instead of metacatalog coordinates / *lwa_radius*.
    ranking
        ``"puma"`` (default) stores the best positional posterior neighbor when
        ``P >=`` threshold and writes ``puma_p_{band}``. ``"peak_flux"`` keeps
        the legacy brightest-Total/Peak pick (no ``puma_p_*`` column).
    puma_config
        Optional :class:`~lwa_catalog.analyze.puma_bayes.PumaBayesConfig`.
    """
    if ranking not in ("puma", "peak_flux"):
        raise ValueError(f"ranking must be 'puma' or 'peak_flux', got {ranking!r}")
    if reference_radius is None:
        reference_radius = _DEFAULT_REFERENCE_RADIUS.get(band, LWA_CROSSMATCH_RADIUS_BEAM)

    work = meta_df.reset_index(drop=True)
    if color_bands is None:
        color_bands = _bands_present_order(work, (band,))
    elif band not in color_bands:
        color_bands = tuple(color_bands) + (band,)

    survey = normalize_survey_band_catalog(survey_df)
    if footprint_filter:
        survey = _footprint_filter_survey(band, survey, work)
    survey = apply_match_radius(survey, reference_radius)

    if match_base is None:
        base_ra = None
        base_dec = None
        base_bmaj = np.asarray(
            [match_radius_deg(row, lwa_radius) for _, row in work.iterrows()],
            dtype=float,
        )
    else:
        if len(match_base) != len(work):
            msg = (
                f"match_base length {len(match_base)} does not match "
                f"metacatalog rows {len(work)}"
            )
            raise ValueError(msg)
        base_ra = match_base["RA"].to_numpy(dtype=float)
        base_dec = match_base["DEC"].to_numpy(dtype=float)
        base_bmaj = match_base["BMAJ"].to_numpy(dtype=float)

    if ranking == "puma":
        out, _ = attach_band_puma_ranked(
            work,
            survey,
            band,
            band_fields=band_fields,
            color_bands=color_bands,
            base_ra=base_ra,
            base_dec=base_dec,
            base_bmaj=base_bmaj,
            puma_config=puma_config,
        )
        return out

    return associate_band_into_metacatalog(
        work,
        survey,
        band,
        assoc_bands=(band,),
        band_fields=band_fields,
        color_bands=color_bands,
        primary_flux=False,
        astrometry_from_highest_frequency=False,
        append_unmatched=False,
        update_bmaj_match=False,
        representative="peak_flux",
        base_bmaj=base_bmaj,
        base_ra=base_ra,
        base_dec=base_dec,
    )


def _prepare_survey_for_attach(
    band: str,
    survey_df: pd.DataFrame,
    meta_df: pd.DataFrame,
    *,
    reference_radius: CrossmatchRadiusSpec,
    footprint_filter: bool,
) -> pd.DataFrame:
    survey = normalize_survey_band_catalog(survey_df)
    if footprint_filter:
        survey = _footprint_filter_survey(band, survey, meta_df)
    return apply_match_radius(survey, reference_radius)


def _write_match_positions(meta_df: pd.DataFrame, frame: pd.DataFrame) -> pd.DataFrame:
    """Copy bootstrap-frame coords onto *meta_df* as ``match_RA`` / ``match_DEC``.

    Also writes ``match_source`` (``LWA`` / survey band key) and
    ``match_sigma_deg`` from the frame ``BMAJ`` (adopted 1σ / fixed survey
    localization radius in degrees). Top-level ``RA``/``DEC`` are unchanged.
    """
    if len(frame) != len(meta_df):
        msg = (
            f"match frame length {len(frame)} does not match metacatalog rows "
            f"{len(meta_df)}"
        )
        raise ValueError(msg)
    out = meta_df.copy()
    out["match_RA"] = pd.to_numeric(frame["RA"], errors="coerce").to_numpy(dtype=float)
    out["match_DEC"] = pd.to_numeric(frame["DEC"], errors="coerce").to_numpy(dtype=float)
    out["match_sigma_deg"] = pd.to_numeric(frame["BMAJ"], errors="coerce").to_numpy(
        dtype=float
    )
    if "bootstrap_source" in frame.columns:
        out["match_source"] = frame["bootstrap_source"].astype(str).to_numpy()
    else:
        out["match_source"] = np.array(["LWA"] * len(out), dtype=object)
    return out


def attach_radio_surveys_to_metacatalog(
    meta_df: pd.DataFrame,
    surveys: Mapping[str, pd.DataFrame],
    *,
    lwa_radius: CrossmatchRadiusSpec = LWA_CROSSMATCH_RADIUS_BEAM,
    reference_radii: Mapping[str, CrossmatchRadiusSpec] | None = None,
    band_order: Sequence[str] = RADIO_SURVEY_BANDS,
    band_fields: Sequence[str] = SUBBAND_METACATALOG_FLUX_FIELDS,
    footprint_filter: bool = True,
    cascade_bootstrap: bool = False,
    ranking: Literal["puma", "peak_flux"] = "puma",
    puma_config: PumaBayesConfig | None = None,
) -> pd.DataFrame:
    """Attach radio surveys onto *meta_df* as photometric bands.

    Keys in *surveys* may include any of :data:`RADIO_SURVEY_BANDS`
    (``VLSSR``, ``NVSS``, ``RACSmid``, ``RACSlow2``, ``RACShigh``, ``VLASS``,
    ``LoDeSS``). Missing keys are skipped. Row count is unchanged.

    When *cascade_bootstrap* is True, surveys in :data:`CASCADE_SURVEY_BANDS`
    attach in PSF-coarse→fine order and the match frame advances after each
    bijective step (adopt survey position/error for the next survey) without
    rewriting metacatalog ``RA``/``DEC``. Any remaining keys that appear in both
    *surveys* and :data:`RADIO_SURVEY_BANDS` (typically ``LoDeSS``) are then
    attached using the final bootstrap frame **without** further advance.
    Cascade bijective advance still uses hit-map uniqueness (not PUMA ranking).

    Always adds ``match_RA`` / ``match_DEC`` / ``match_source`` /
    ``match_sigma_deg`` from the final match frame (cascaded survey position
    when bijective; otherwise LWA).

    See :func:`attach_survey_to_metacatalog` for *ranking* / *puma_config*.
    """
    radii = dict(_DEFAULT_REFERENCE_RADIUS)
    if reference_radii is not None:
        radii.update(reference_radii)

    if cascade_bootstrap:
        order = CASCADE_SURVEY_BANDS
    else:
        order = band_order

    present = [band for band in order if band in surveys]
    leftover = [
        band
        for band in RADIO_SURVEY_BANDS
        if band in surveys and band not in present
    ]
    color_bands = _bands_present_order(meta_df, (*present, *leftover))
    out = meta_df.reset_index(drop=True)
    attach_kw = {"ranking": ranking, "puma_config": puma_config}

    if not cascade_bootstrap:
        for band in present:
            out = attach_survey_to_metacatalog(
                out,
                surveys[band],
                band,
                lwa_radius=lwa_radius,
                reference_radius=radii[band],
                band_fields=band_fields,
                color_bands=color_bands,
                footprint_filter=footprint_filter,
                **attach_kw,
            )
        return _write_match_positions(out, native_lwa_frame(out, lwa_radius))

    frame = native_lwa_frame(out, lwa_radius)
    for band in present:
        survey = _prepare_survey_for_attach(
            band,
            surveys[band],
            out,
            reference_radius=radii[band],
            footprint_filter=footprint_filter,
        )
        match_base = frame[["RA", "DEC", "BMAJ"]].copy()
        meta_hits, _ = associate_catalogs(match_base, survey)
        ref_hits, _ = associate_catalogs(survey, match_base)
        bijective = bijective_map_from_hits(meta_hits, ref_hits)

        out = attach_survey_to_metacatalog(
            out,
            surveys[band],
            band,
            lwa_radius=lwa_radius,
            reference_radius=radii[band],
            band_fields=band_fields,
            color_bands=color_bands,
            footprint_filter=footprint_filter,
            match_base=match_base,
            **attach_kw,
        )

        adopt_radius = _BOOTSTRAP_ADOPT_RADIUS.get(band, radii[band])
        frame = advance_bootstrap_frame(
            frame,
            survey.reset_index(drop=True),
            bijective,
            radius_spec=adopt_radius,
            source=band,
        )

    # Attach leftover RADIO_SURVEY_BANDS (e.g. LoDeSS) without bootstrap advance.
    if leftover:
        match_base = frame[["RA", "DEC", "BMAJ"]].copy()
        for band in leftover:
            out = attach_survey_to_metacatalog(
                out,
                surveys[band],
                band,
                lwa_radius=lwa_radius,
                reference_radius=radii[band],
                band_fields=band_fields,
                color_bands=color_bands,
                footprint_filter=footprint_filter,
                match_base=match_base,
                **attach_kw,
            )

    return _write_match_positions(out, frame)
