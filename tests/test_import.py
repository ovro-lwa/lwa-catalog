"""Smoke tests for package import and public exports."""

from __future__ import annotations

import pandas as pd
import pyarrow.parquet as pq


def test_package_version_and_exports() -> None:
    import lwa_catalog

    assert isinstance(lwa_catalog.__version__, str)
    assert lwa_catalog.__version__
    assert hasattr(lwa_catalog, "CatalogLayout")
    assert hasattr(lwa_catalog, "read_metacatalog")
    assert hasattr(lwa_catalog, "resolve_metacatalog_path")
    assert hasattr(lwa_catalog, "write_metacatalog")
    assert hasattr(lwa_catalog, "inventory_catalogs")
    assert hasattr(lwa_catalog, "discover_catalog_dirs")
    assert hasattr(lwa_catalog, "apply_radio_qa_filter")
    assert hasattr(lwa_catalog, "is_metacatalog_parquet")


def test_pyarrow_parquet_importable() -> None:
    assert hasattr(pq, "read_table")
    assert hasattr(pq, "write_table")


def test_analyze_summary() -> None:
    from lwa_catalog.analyze import bands_present_counts, summarize_metacatalog

    catalog = pd.DataFrame(
        {
            "RA": [1.0, 2.0],
            "DEC": [0.0, 1.0],
            "Peak_flux": [10.0, 5.0],
            "origin_band": ["Full", "Blue"],
            "bands_present": ["Full,Blue", "Blue"],
        }
    )
    summary = summarize_metacatalog(catalog)
    assert summary["n_sources"] == 2
    counts = bands_present_counts(catalog)
    assert int(counts["Blue"]) == 2
    assert int(counts["Full"]) == 1


def test_analyze_survey_attach_exports() -> None:
    from lwa_catalog.analyze import (
        CASCADE_SURVEY_BANDS,
        RADIO_SURVEY_BANDS,
        advance_from_match,
        attach_radio_surveys_to_metacatalog,
        attach_survey_to_metacatalog,
        native_lwa_frame,
        normalize_survey_band_catalog,
    )
    from lwa_catalog.analyze.spectral import SURVEY_SED_BANDS

    assert RADIO_SURVEY_BANDS == (
        "VLSSR",
        "NVSS",
        "RACSmid",
        "RACSlow2",
        "RACShigh",
        "VLASS",
        "LoDeSS",
    )
    assert CASCADE_SURVEY_BANDS == (
        "VLSSR",
        "NVSS",
        "RACSmid",
        "RACSlow2",
        "RACShigh",
        "VLASS",
    )
    assert "LoDeSS" not in CASCADE_SURVEY_BANDS
    assert RADIO_SURVEY_BANDS[-1] == "LoDeSS"
    for band in ("RACSlow2", "RACSmid", "RACShigh"):
        assert band in SURVEY_SED_BANDS
    assert callable(attach_radio_surveys_to_metacatalog)
    assert callable(attach_survey_to_metacatalog)
    assert callable(normalize_survey_band_catalog)
    assert callable(native_lwa_frame)
    assert callable(advance_from_match)


def test_analyze_vlssr_exports() -> None:
    from lwa_catalog.analyze import (
        VlssrMatchConfig,
        VlssrMatchResult,
        load_vlssr_catalog,
        match_catalog_to_vlssr,
        select_blue_associated_rows,
        summarize_vlssr_match,
    )

    assert callable(load_vlssr_catalog)
    assert callable(match_catalog_to_vlssr)
    assert callable(select_blue_associated_rows)
    assert callable(summarize_vlssr_match)
    assert VlssrMatchConfig().target == "metacatalog_blue"
    assert hasattr(VlssrMatchResult, "__dataclass_fields__")


def test_analyze_nedlvs_exports() -> None:
    from lwa_catalog.analyze import (
        NedlvsMatchConfig,
        NedlvsMatchResult,
        load_nedlvs_catalog,
        match_catalog_to_nedlvs,
        summarize_nedlvs_match,
    )

    assert callable(load_nedlvs_catalog)
    assert callable(match_catalog_to_nedlvs)
    assert callable(summarize_nedlvs_match)
    assert NedlvsMatchConfig().target == "metacatalog"
    assert hasattr(NedlvsMatchResult, "__dataclass_fields__")


def test_analyze_nvss_exports() -> None:
    from lwa_catalog.analyze import (
        NvssMatchConfig,
        NvssMatchResult,
        load_nvss_catalog,
        match_catalog_to_nvss,
        summarize_nvss_match,
    )

    assert callable(load_nvss_catalog)
    assert callable(match_catalog_to_nvss)
    assert callable(summarize_nvss_match)
    assert NvssMatchConfig().target == "metacatalog"
    assert hasattr(NvssMatchResult, "__dataclass_fields__")


def test_analyze_lodess_exports() -> None:
    from lwa_catalog.analyze import (
        LodesMatchConfig,
        LodesMatchResult,
        load_lodess_catalog,
        match_catalog_to_lodess,
        summarize_lodess_match,
    )

    assert callable(load_lodess_catalog)
    assert callable(match_catalog_to_lodess)
    assert callable(summarize_lodess_match)
    assert LodesMatchConfig().target == "metacatalog"
    assert hasattr(LodesMatchResult, "__dataclass_fields__")


def test_analyze_racs_exports() -> None:
    from lwa_catalog.analyze import (
        RACS_REFERENCE_RADIUS_LOCALIZATION,
        RACS_TAP_TABLES,
        RacsMatchConfig,
        RacsMatchResult,
        default_path_for_band,
        download_racs_catalogs,
        load_racs_catalog,
        match_catalog_to_racs,
        summarize_racs_match,
    )
    from lwa_catalog.constants import RACS_BANDS, band_frequency_hz

    assert callable(load_racs_catalog)
    assert callable(match_catalog_to_racs)
    assert callable(summarize_racs_match)
    assert callable(download_racs_catalogs)
    assert callable(default_path_for_band)
    assert RacsMatchConfig().band == "RACSmid"
    assert hasattr(RacsMatchResult, "__dataclass_fields__")
    assert RACS_REFERENCE_RADIUS_LOCALIZATION.mode == "localization"
    assert set(RACS_TAP_TABLES) == set(RACS_BANDS)
    assert band_frequency_hz("RACSmid") == 1367.5e6
    assert RACS_TAP_TABLES["RACSmid"] == "AS110.racs_mid_25arcsec_sources_v01"
    assert RACS_TAP_TABLES["RACSlow2"] == "AS110.racs_low2_v01"
    assert "v02" not in RACS_TAP_TABLES["RACSlow2"]


def test_analyze_gleam_exports() -> None:
    from lwa_catalog.analyze import (
        GLEAM_ASSOC_BAND,
        GLEAM_REFERENCE_RADIUS_LOCALIZATION,
        GleamMatchConfig,
        GleamMatchResult,
        attach_gleam_to_metacatalog,
        load_gleam_catalog,
        match_catalog_to_gleam,
        summarize_gleam_match,
    )
    from lwa_catalog.constants import GLEAM_BANDS

    assert callable(load_gleam_catalog)
    assert callable(match_catalog_to_gleam)
    assert callable(attach_gleam_to_metacatalog)
    assert callable(summarize_gleam_match)
    assert GLEAM_ASSOC_BAND == "GLEAM"
    assert GleamMatchConfig().dec_max_deg == 30.0
    assert hasattr(GleamMatchResult, "__dataclass_fields__")
    assert GLEAM_REFERENCE_RADIUS_LOCALIZATION.mode == "localization"
    assert len(GLEAM_BANDS) == 20


def test_analyze_rfc_exports() -> None:
    from lwa_catalog.analyze import (
        ASSOCIATION_SPEC_RFC,
        RFC_REFERENCE_RADIUS_LOCALIZATION,
        RfcMatchConfig,
        RfcMatchResult,
        load_rfc_catalog,
        load_rfc_cross_match,
        match_catalog_to_rfc,
        summarize_rfc_match,
    )

    assert callable(load_rfc_catalog)
    assert callable(load_rfc_cross_match)
    assert callable(match_catalog_to_rfc)
    assert callable(summarize_rfc_match)
    assert RfcMatchConfig().target == "metacatalog"
    assert hasattr(RfcMatchResult, "__dataclass_fields__")
    assert ASSOCIATION_SPEC_RFC.catalog == "RFC"
    assert RFC_REFERENCE_RADIUS_LOCALIZATION.mode == "localization"


def test_analyze_atnf_exports() -> None:
    from lwa_catalog.analyze import (
        ASSOCIATION_SPEC_ATNF,
        ATNF_REFERENCE_RADIUS_LOCALIZATION,
        AtnfMatchConfig,
        AtnfMatchResult,
        download_atnf_catalog,
        load_atnf_catalog,
        match_catalog_to_atnf,
        summarize_atnf_match,
    )

    assert callable(download_atnf_catalog)
    assert callable(load_atnf_catalog)
    assert callable(match_catalog_to_atnf)
    assert callable(summarize_atnf_match)
    assert AtnfMatchConfig().target == "metacatalog"
    assert AtnfMatchConfig().reference_radius.mode == "localization"
    assert hasattr(AtnfMatchResult, "__dataclass_fields__")
    assert ASSOCIATION_SPEC_ATNF.catalog == "ATNF"
    assert ATNF_REFERENCE_RADIUS_LOCALIZATION.mode == "localization"


def test_analyze_erass3_exports() -> None:
    from lwa_catalog.analyze import (
        Erass3MatchConfig,
        Erass3MatchResult,
        attach_erass3_to_metacatalog,
        class_gal_exgal_counts,
        load_erass3_catalog,
        match_catalog_to_erass3,
        summarize_erass3_match,
    )

    assert callable(load_erass3_catalog)
    assert callable(match_catalog_to_erass3)
    assert callable(attach_erass3_to_metacatalog)
    assert callable(class_gal_exgal_counts)
    assert callable(summarize_erass3_match)
    assert Erass3MatchConfig().target == "metacatalog"
    assert hasattr(Erass3MatchResult, "__dataclass_fields__")


def test_analyze_freund2022_exports() -> None:
    from lwa_catalog.analyze import (
        FREUND2022_REFERENCE_RADIUS_LOCALIZATION,
        Freund2022MatchConfig,
        Freund2022MatchResult,
        filter_freund2022_science_sample,
        load_freund2022_catalog,
        match_catalog_to_freund2022,
        summarize_freund2022_match,
    )

    assert callable(load_freund2022_catalog)
    assert callable(match_catalog_to_freund2022)
    assert callable(filter_freund2022_science_sample)
    assert callable(summarize_freund2022_match)
    assert Freund2022MatchConfig().target == "metacatalog"
    assert hasattr(Freund2022MatchResult, "__dataclass_fields__")
    assert FREUND2022_REFERENCE_RADIUS_LOCALIZATION.mode == "localization"


def test_analyze_xu2022_exports() -> None:
    from lwa_catalog.analyze import (
        RXGCC_REFERENCE_RADIUS_BEAM,
        Xu2022MatchConfig,
        Xu2022MatchResult,
        filter_xu2022_by_class,
        load_xu2022_catalog,
        match_catalog_to_xu2022,
        summarize_xu2022_match,
    )

    assert callable(load_xu2022_catalog)
    assert callable(match_catalog_to_xu2022)
    assert callable(filter_xu2022_by_class)
    assert callable(summarize_xu2022_match)
    assert Xu2022MatchConfig().target == "metacatalog"
    assert hasattr(Xu2022MatchResult, "__dataclass_fields__")
    assert RXGCC_REFERENCE_RADIUS_BEAM.mode == "beam"


def test_analyze_mcxc_exports() -> None:
    from lwa_catalog.analyze import (
        ASSOCIATION_SPEC_MCXC,
        McxcMatchConfig,
        McxcMatchResult,
        harmonize_class_native,
        load_mcxc_catalog,
        match_catalog_to_mcxc,
        preferred_mcxc_common_name,
        summarize_mcxc_match,
    )

    assert callable(load_mcxc_catalog)
    assert callable(match_catalog_to_mcxc)
    assert callable(preferred_mcxc_common_name)
    assert callable(summarize_mcxc_match)
    assert McxcMatchConfig().target == "metacatalog"
    assert hasattr(McxcMatchResult, "__dataclass_fields__")
    assert ASSOCIATION_SPEC_MCXC.catalog == "MCXC"
    assert ASSOCIATION_SPEC_MCXC.id_column == "common_name"
    assert harmonize_class_native("MCXC", "cluster") == "cluster"


def test_analyze_redmapper_exports() -> None:
    from lwa_catalog.analyze import (
        ASSOCIATION_SPEC_REDMAPPER,
        REDMAPPER_REFERENCE_RADIUS_BEAM,
        RedmapperMatchConfig,
        RedmapperMatchResult,
        download_redmapper_catalog,
        filter_redmapper_footprint,
        harmonize_class_native,
        load_redmapper_catalog,
        match_catalog_to_redmapper,
        summarize_redmapper_match,
    )

    assert callable(load_redmapper_catalog)
    assert callable(match_catalog_to_redmapper)
    assert callable(filter_redmapper_footprint)
    assert callable(download_redmapper_catalog)
    assert callable(summarize_redmapper_match)
    assert RedmapperMatchConfig().target == "metacatalog"
    assert hasattr(RedmapperMatchResult, "__dataclass_fields__")
    assert REDMAPPER_REFERENCE_RADIUS_BEAM.mode == "beam"
    assert ASSOCIATION_SPEC_REDMAPPER.catalog == "RedMaPPer"
    assert harmonize_class_native("RedMaPPer", "cluster") == "cluster"


def test_analyze_tworxs_exports() -> None:
    from lwa_catalog.analyze import (
        TWORXS_REFERENCE_RADIUS_LOCALIZATION,
        TworxsMatchConfig,
        TworxsMatchResult,
        filter_tworxs_by_eximl,
        load_tworxs_catalog,
        match_catalog_to_tworxs,
        summarize_tworxs_match,
    )

    assert callable(load_tworxs_catalog)
    assert callable(match_catalog_to_tworxs)
    assert callable(filter_tworxs_by_eximl)
    assert callable(summarize_tworxs_match)
    assert TworxsMatchConfig().target == "metacatalog"
    assert hasattr(TworxsMatchResult, "__dataclass_fields__")
    assert TWORXS_REFERENCE_RADIUS_LOCALIZATION.mode == "localization"


def test_analyze_tevcat_exports() -> None:
    from lwa_catalog.analyze import (
        ASSOCIATION_SPEC_TEVCAT,
        TEVCAT_REFERENCE_RADIUS_FIXED,
        TevcatMatchConfig,
        TevcatMatchResult,
        filter_tevcat_by_subcatalog,
        load_tevcat_catalog,
        match_catalog_to_tevcat,
        summarize_tevcat_match,
    )

    assert callable(load_tevcat_catalog)
    assert callable(match_catalog_to_tevcat)
    assert callable(filter_tevcat_by_subcatalog)
    assert callable(summarize_tevcat_match)
    assert TevcatMatchConfig().target == "metacatalog"
    assert hasattr(TevcatMatchResult, "__dataclass_fields__")
    assert ASSOCIATION_SPEC_TEVCAT.catalog == "TeVCat"
    assert TEVCAT_REFERENCE_RADIUS_FIXED.mode == "fixed"
    assert TEVCAT_REFERENCE_RADIUS_FIXED.fixed_arcsec == 180.0


def test_analyze_associations_exports() -> None:
    from lwa_catalog.analyze import (
        ASSOCIATION_SPEC_MILLIQUAS,
        CatalogAssociationSpec,
        association_rows_from_match,
        flag_association_conflicts,
        harmonize_class_native,
        meta_ids_for_class_and_spectral,
        meta_ids_for_classes,
        read_associations,
        replace_catalog_associations,
        summarize_classifications,
    )
    from lwa_catalog.paths import CatalogLayout

    assert callable(association_rows_from_match)
    assert callable(replace_catalog_associations)
    assert callable(read_associations)
    assert callable(flag_association_conflicts)
    assert callable(meta_ids_for_classes)
    assert callable(meta_ids_for_class_and_spectral)
    assert callable(summarize_classifications)
    assert ASSOCIATION_SPEC_MILLIQUAS.catalog == "MilliQuas"
    assert hasattr(CatalogAssociationSpec, "__dataclass_fields__")
    assert harmonize_class_native("Freund2022", "Freund2022") == "star"
    assert CatalogLayout("/tmp").metacatalog_associations().name == (
        "metacatalog_associations.parquet"
    )


def test_analyze_milliquas_exports() -> None:
    from lwa_catalog.analyze import (
        MILLIQUAS_CLASS_LABELS,
        MILLIQUAS_REFERENCE_RADIUS_FIXED,
        MilliquasMatchConfig,
        MilliquasMatchResult,
        attach_milliquas_to_metacatalog,
        filter_milliquas_by_class,
        load_milliquas_catalog,
        match_catalog_to_milliquas,
        parse_milliquas_type,
        summarize_milliquas_match,
    )

    assert callable(load_milliquas_catalog)
    assert callable(match_catalog_to_milliquas)
    assert callable(attach_milliquas_to_metacatalog)
    assert callable(filter_milliquas_by_class)
    assert callable(parse_milliquas_type)
    assert callable(summarize_milliquas_match)
    assert MilliquasMatchConfig().target == "metacatalog"
    assert hasattr(MilliquasMatchResult, "__dataclass_fields__")
    assert MILLIQUAS_REFERENCE_RADIUS_FIXED.mode == "fixed"
    assert "Q" in MILLIQUAS_CLASS_LABELS


def test_analyze_unveil_exports() -> None:
    from lwa_catalog.analyze import (
        ASSOCIATION_SPEC_UNVEIL,
        UNVEIL_REFERENCE_RADIUS_LOCALIZATION,
        UnveilMatchConfig,
        UnveilMatchResult,
        derive_unveil_class_primary,
        harmonize_class_native,
        load_unveil_catalog,
        match_catalog_to_unveil,
        select_unique_unveil_matches,
        select_unique_vlass_lwa_rows,
        summarize_unveil_match,
    )

    assert callable(load_unveil_catalog)
    assert callable(match_catalog_to_unveil)
    assert callable(derive_unveil_class_primary)
    assert callable(select_unique_vlass_lwa_rows)
    assert callable(select_unique_unveil_matches)
    assert callable(summarize_unveil_match)
    assert UnveilMatchConfig().require_unique_vlass is True
    assert hasattr(UnveilMatchResult, "__dataclass_fields__")
    assert UNVEIL_REFERENCE_RADIUS_LOCALIZATION.mode == "localization"
    assert ASSOCIATION_SPEC_UNVEIL.catalog == "UNVEIL"
    assert harmonize_class_native("UNVEIL", "agn") == "agn"
    assert harmonize_class_native("UNVEIL", "galaxy") == "galaxy"


def test_analyze_vlass_exports() -> None:
    from lwa_catalog.analyze import (
        VlassMatchConfig,
        VlassMatchResult,
        load_vlass_catalog,
        match_catalog_to_vlass,
        summarize_vlass_match,
    )

    assert callable(load_vlass_catalog)
    assert callable(match_catalog_to_vlass)
    assert callable(summarize_vlass_match)
    assert VlassMatchConfig().target == "metacatalog"
    assert hasattr(VlassMatchResult, "__dataclass_fields__")


def test_analyze_spectral_exports() -> None:
    from lwa_catalog.analyze import (
        SingleSpectrumFit,
        SpectralFitConfig,
        SpectralFitResult,
        fit_metacatalog_spectra,
        fit_single_spectrum,
        gather_band_flux_measurements,
        plot_spectra_for_meta_ids,
        resolve_flux_scale,
        row_to_spectrum_fit,
        summarize_spectral_fit,
    )
    from lwa_catalog.constants import SUBBAND_REF_FREQ_MHZ

    assert callable(resolve_flux_scale)
    assert SpectralFitConfig().flux_scale == "auto"
    assert callable(fit_metacatalog_spectra)
    assert callable(fit_single_spectrum)
    assert callable(gather_band_flux_measurements)
    assert callable(plot_spectra_for_meta_ids)
    assert callable(row_to_spectrum_fit)
    assert callable(summarize_spectral_fit)
    assert SpectralFitConfig().flux_kind == "total"
    assert SpectralFitConfig().ref_freq_mhz == SUBBAND_REF_FREQ_MHZ
    assert SpectralFitConfig().column_prefix == "spec_"
    assert hasattr(SpectralFitResult, "__dataclass_fields__")
    assert hasattr(SingleSpectrumFit, "__dataclass_fields__")


def test_analyze_forced_photometry_exports() -> None:
    from lwa_catalog.analyze import (
        ForcedPhotometryConfig,
        ForcedPhotometryResult,
        discover_and_index_fits,
        filter_fits_by_elevation,
        fit_gaussian2d_cutout,
        index_discovered_fits,
        plot_forced_cutouts,
        resolve_forced_fits_path,
        seed_row_from_meta,
        select_forced_seed_row,
        summarize_forced_photometry,
    )

    assert callable(discover_and_index_fits)
    assert callable(filter_fits_by_elevation)
    assert callable(fit_gaussian2d_cutout)
    assert callable(index_discovered_fits)
    assert callable(plot_forced_cutouts)
    assert callable(resolve_forced_fits_path)
    assert callable(seed_row_from_meta)
    assert callable(select_forced_seed_row)
    assert callable(summarize_forced_photometry)
    assert ForcedPhotometryConfig().min_elevation_deg == 10.0
    assert ForcedPhotometryConfig().cutout_size_pix == 64
    assert hasattr(ForcedPhotometryResult, "__dataclass_fields__")


def test_analyze_band_merge_trace_exports() -> None:
    from lwa_catalog.analyze import (
        HealpixMapCache,
        band_merge_offsets,
        blank_healpix_map,
        catalog_disc_mask,
        catalog_with_peak_from_total_flux,
        combine_invalid_masks,
        confused_bands,
        healpix_coadd_path,
        healpix_cutout,
        lst_merged_catalog_for_healpix,
        peak_jy_beam_from_total_flux,
        plot_band_cutouts,
        plot_band_flux_vs_frequency,
        plot_band_position_offsets,
        source_blank_mask,
        tan_cutout_header,
    )

    assert callable(band_merge_offsets)
    assert callable(confused_bands)
    assert callable(plot_band_flux_vs_frequency)
    assert callable(plot_band_position_offsets)
    assert callable(blank_healpix_map)
    assert callable(catalog_disc_mask)
    assert callable(catalog_with_peak_from_total_flux)
    assert callable(combine_invalid_masks)
    assert callable(healpix_coadd_path)
    assert callable(healpix_cutout)
    assert callable(lst_merged_catalog_for_healpix)
    assert callable(peak_jy_beam_from_total_flux)
    assert callable(plot_band_cutouts)
    assert callable(source_blank_mask)
    assert callable(tan_cutout_header)
    assert HealpixMapCache is not None


def test_analyze_beam_alpha_bootstrap_exports() -> None:
    from lwa_catalog.analyze import (
        DEFAULT_ALPHA_KAPPA_PROBE_TILES,
        BeamAlphaBootstrapConfig,
        BeamAlphaBootstrapResult,
        BeamAlphaKappaEstimateConfig,
        BeamAlphaKappaEstimateResult,
        bootstrap_beam_alpha,
        estimate_beam_alpha_kappa,
        load_beam_alpha_mapping,
        load_beam_scale,
        predict_total_flux_for_beam_scale,
        summarize_beam_alpha_bootstrap,
        summarize_beam_alpha_kappa_estimate,
        write_beam_alpha_kappa_result,
        write_beam_alpha_table,
        write_beam_scale_json,
    )

    assert callable(bootstrap_beam_alpha)
    assert callable(estimate_beam_alpha_kappa)
    assert callable(load_beam_alpha_mapping)
    assert callable(load_beam_scale)
    assert callable(predict_total_flux_for_beam_scale)
    assert DEFAULT_ALPHA_KAPPA_PROBE_TILES == (28, 102, 189)
    assert callable(write_beam_alpha_table)
    assert callable(write_beam_alpha_kappa_result)
    assert callable(write_beam_scale_json)
    assert callable(summarize_beam_alpha_bootstrap)
    assert callable(summarize_beam_alpha_kappa_estimate)
    assert BeamAlphaBootstrapConfig is not None
    assert BeamAlphaBootstrapResult is not None
    assert BeamAlphaKappaEstimateConfig is not None
    assert BeamAlphaKappaEstimateResult is not None


def test_analyze_feather_photometry_exports() -> None:
    from lwa_catalog.analyze import (
        FEATHER_PHOTOMETRY_METHOD,
        BandKDiagnostics,
        FeatherPhotometryBatchResult,
        FeatherPhotometryConfig,
        FeatherPhotometryResult,
        PhotometryCalibration,
        PhotometryKModel,
        calibrate_layout_photometry,
        calibrate_lst_photometry,
        estimate_photometry_k_model,
        load_photometry_calibration,
        lst_bands_in_layout,
        sample_healpix_at,
        summarize_feather_photometry,
        verify_lst_photometry,
        write_photometry_calibration,
    )
    from lwa_catalog.constants import BAND_CAL_FLUX_FIELDS, CAL_DIAGNOSTIC_COLUMNS

    assert FEATHER_PHOTOMETRY_METHOD == "feather3_psfmap_joint_k"
    for fn in (
        calibrate_layout_photometry,
        calibrate_lst_photometry,
        estimate_photometry_k_model,
        load_photometry_calibration,
        lst_bands_in_layout,
        sample_healpix_at,
        summarize_feather_photometry,
        verify_lst_photometry,
        write_photometry_calibration,
    ):
        assert callable(fn)
    for cls in (
        BandKDiagnostics,
        FeatherPhotometryBatchResult,
        FeatherPhotometryConfig,
        FeatherPhotometryResult,
        PhotometryCalibration,
        PhotometryKModel,
    ):
        assert cls is not None
    assert "Total_flux_cal" in BAND_CAL_FLUX_FIELDS
    assert "Omega_eff" in CAL_DIAGNOSTIC_COLUMNS


def test_create_apis_importable() -> None:
    from lwa_catalog.create import (
        DEFAULT_BEAM_SCALE,
        DEFAULT_BEAM_SCALE_PROBE_TILES,
        DEFAULT_DETECT_TIER_THRESHOLDS,
        DEFAULT_TIER2_BDSF_KW,
        HEALPIX_ATTACH_BPA_DEG,
        BeamScaleEstimateConfig,
        BeamScaleModel,
        CrossbandForcedFillConfig,
        CrossbandForcedFillResult,
        ResidualStage3Config,
        ResidualStage3Result,
        attach_beam_and_freq,
        beam_and_restfreq_from_healpix_fits,
        blank_below_elevation,
        classify_crossband_actions,
        detect_sources,
        detect_sources_many,
        detect_sources_on_healpix_tiles,
        discover_fits_files,
        discover_prebuilt_healpix_maps,
        estimate_beam_scale,
        fill_band_crossband_forced,
        fill_interior_subbands_crossband_forced,
        filter_detections_near_transit,
        forced_fit_on_healpix_band,
        fuse_gaul_m_with_tier2_s,
        iter_detect_sources,
        list_mhz_subband_dirs,
        load_prebuilt_healpix_map,
        mark_resid_leftover_on_metacatalog,
        median_beam_from_paths,
        merge_lst_metacatalog,
        merge_residual_into_stage2,
        merge_shallow_then_deep,
        merge_tier2_bdsf_kw,
        normalize_tier_thresholds,
        resolve_beam_scale,
        resolve_beam_scale_model,
        restfreq_hz_from_header,
        summarize_crossband_forced_fill,
        summarize_residual_stage3,
        write_residual_healpix_fits,
    )

    assert callable(blank_below_elevation)
    assert callable(detect_sources)
    assert callable(detect_sources_many)
    assert callable(detect_sources_on_healpix_tiles)
    assert callable(attach_beam_and_freq)
    assert callable(median_beam_from_paths)
    assert callable(restfreq_hz_from_header)
    assert callable(iter_detect_sources)
    assert callable(discover_fits_files)
    assert callable(discover_prebuilt_healpix_maps)
    assert callable(beam_and_restfreq_from_healpix_fits)
    assert callable(list_mhz_subband_dirs)
    assert callable(load_prebuilt_healpix_map)
    assert callable(filter_detections_near_transit)
    assert callable(fuse_gaul_m_with_tier2_s)
    assert callable(merge_shallow_then_deep)
    assert callable(merge_tier2_bdsf_kw)
    assert callable(normalize_tier_thresholds)
    assert DEFAULT_DETECT_TIER_THRESHOLDS == ((9.0, 11.0), (5.0, 7.0), (2.0, 3.0))
    assert callable(estimate_beam_scale)
    assert callable(resolve_beam_scale)
    assert callable(resolve_beam_scale_model)
    assert BeamScaleModel.isotropic(1.0).kappa == 0.0
    assert HEALPIX_ATTACH_BPA_DEG == 90.0
    assert callable(classify_crossband_actions)
    assert callable(fill_band_crossband_forced)
    assert callable(fill_interior_subbands_crossband_forced)
    assert callable(forced_fit_on_healpix_band)
    assert callable(summarize_crossband_forced_fill)
    assert CrossbandForcedFillConfig().enable_phot_dip is True
    assert hasattr(CrossbandForcedFillResult, "__dataclass_fields__")
    assert callable(merge_residual_into_stage2)
    assert callable(mark_resid_leftover_on_metacatalog)
    assert callable(write_residual_healpix_fits)
    assert callable(summarize_residual_stage3)
    assert ResidualStage3Config().clip_negative is True
    assert hasattr(ResidualStage3Result, "__dataclass_fields__")
    assert isinstance(DEFAULT_TIER2_BDSF_KW, dict)
    assert DEFAULT_BEAM_SCALE == 1.0
    assert DEFAULT_BEAM_SCALE_PROBE_TILES == (28, 102, 189)
    assert BeamScaleEstimateConfig is not None
    assert merge_lst_metacatalog([], band="Full").empty


def test_analyze_ystack_exports() -> None:
    from lwa_catalog.analyze import (
        YStackConfig,
        build_uss_table,
        select_stack_samples,
        stack_ystack,
        summarize_ystack,
    )

    cfg = YStackConfig()
    assert cfg.alpha_max < 0 < cfg.psz2_match_arcmin
    assert callable(build_uss_table)
    assert callable(select_stack_samples)
    assert callable(stack_ystack)
    assert callable(summarize_ystack)


def test_analyze_puma_bayes_exports() -> None:
    from lwa_catalog.analyze import (
        PumaBayesConfig,
        PumaScoreResult,
        accept_mask,
        bayes_factor_positions,
        score_neighbors,
        sigma_1d_deg_from_bmaj,
        summarize_puma_scores,
    )

    cfg = PumaBayesConfig()
    assert cfg.prob_thresh == 0.8
    assert cfg.f_beam == 0.03
    assert hasattr(PumaScoreResult, "__dataclass_fields__")
    assert callable(bayes_factor_positions)
    assert callable(score_neighbors)
    assert callable(sigma_1d_deg_from_bmaj)
    assert callable(accept_mask)
    assert callable(summarize_puma_scores)


def test_analyze_tevcat_pwn_exports() -> None:
    from lwa_catalog.analyze import (
        TEVCAT_EXTRAGALACTIC_TYPES,
        RelicPwnConfig,
        RelicPwnResult,
        attach_tevcat_properties,
        combine_xray_fluxes,
        compute_flux_ratios,
        lwa_spectral_index,
        select_relic_pwn_candidates,
        sum_xray_flux,
        summarize_relic_pwn,
        tevcat_vhe_energy_flux,
    )

    cfg = RelicPwnConfig()
    assert cfg.alpha_min < cfg.alpha_max < 0
    assert cfg.tev_xray_marginal < cfg.tev_xray_min
    assert "HBL" in TEVCAT_EXTRAGALACTIC_TYPES
    assert hasattr(RelicPwnResult, "__dataclass_fields__")
    for fn in (
        attach_tevcat_properties,
        combine_xray_fluxes,
        compute_flux_ratios,
        lwa_spectral_index,
        select_relic_pwn_candidates,
        sum_xray_flux,
        summarize_relic_pwn,
        tevcat_vhe_energy_flux,
    ):
        assert callable(fn)


def test_analyze_equipartition_exports() -> None:
    from lwa_catalog import analyze

    for name in (
        "ALPHA_CLASS_ORDER",
        "TEVCAT_TYPE_GROUPS",
        "classify_alpha",
        "equipartition_field_gauss",
        "equipartition_table",
        "fit_powerlaw_cube",
        "source_distances",
        "source_sizes_deg",
        "spectral_break",
        "tevcat_type_group",
    ):
        assert hasattr(analyze, name)
        assert name in analyze.__all__


def test_analyze_gamma_overlay_exports() -> None:
    from lwa_catalog import analyze

    for name in (
        "GammaOverlayConfig",
        "GammaCutout",
        "build_gamma_cutout",
        "fetch_gamma_cutout",
        "gamma_contour_levels",
        "gamma_overlay_summary",
        "plot_gamma_panel",
        "plot_radio_gamma_overlay",
        "smooth_image",
    ):
        assert hasattr(analyze, name)
        assert name in analyze.__all__


def test_analyze_gammastack_exports() -> None:
    from lwa_catalog import analyze

    for name in (
        "FERMI_HIPS_URLS",
        "GammaStackConfig",
        "GammaStackResult",
        "build_alpha_table",
        "fetch_fermi_map",
        "select_gamma_stack_samples",
        "stack_gamma",
        "summarize_gamma_stack",
    ):
        assert hasattr(analyze, name)
        assert name in analyze.__all__


def test_analyze_hess_overlay_exports() -> None:
    from lwa_catalog import analyze

    for name in (
        "HgpsOverlayConfig",
        "HgpsStrip",
        "HgpsStripConfig",
        "HgpsTargetConfig",
        "build_hgps_strip",
        "galactic_strip_header",
        "plot_hgps_strip",
        "radio_galactic_strip",
        "annotate_hgps_sources",
        "build_hgps_cutout",
        "fetch_hgps_products",
        "hgps_lwa_stats",
        "hgps_peak_significance",
        "load_hgps_catalog",
        "load_hgps_map",
        "select_hgps_targets",
        "summarize_hgps_targets",
    ):
        assert hasattr(analyze, name)
        assert name in analyze.__all__
