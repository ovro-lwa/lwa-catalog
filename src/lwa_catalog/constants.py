"""Shared catalog constants (bands, column names)."""

from __future__ import annotations

import re
from pathlib import Path

COLOR_BANDS: tuple[str, ...] = ("Full", "Blue", "Green", "Red")
ASSOC_BANDS: tuple[str, ...] = ("Blue", "Green", "Red")

# HiPS / Aladin overlay colors (dark-sky friendly).
BAND_OVERLAY_COLORS: dict[str, str] = {
    "Red": "#ff5252",
    "Green": "#66bb6a",
    "Blue": "#42a5f5",
    "Full": "#fdd835",
}
BAND_OVERLAY_COLOR_UNKNOWN = "#bdbdbd"

# Owens Valley Radio Observatory / OVRO-LWA (geodetic latitude, degrees).
OVRO_LATITUDE_DEG: float = 37.239777

# External reference catalogs for cross-matching (download once under this tree).
REFERENCE_CATALOGS_DIR: Path = Path("/fast/claw/catalogs")

# VLSSR reference catalog (external; circular 80″ PSF, peak flux in Jy).
VLSSR_FREQ_HZ: float = 74e6
VLSSR_BMAJ_ARCSEC: float = 80.0
VLSSR_BMAJ_DEG: float = VLSSR_BMAJ_ARCSEC / 3600.0
# Quoted typical VLSSR position uncertainty (Lane et al. 2014).
VLSSR_POSITION_ERROR_ARCSEC: float = 3.0
VLSSR_DEFAULT_PATH: Path = REFERENCE_CATALOGS_DIR / "vlssr_radecpeak.txt"

# NVSS reference catalog (Condon et al. 1998; 1.4 GHz, 45″ FWHM; Dec > −40°).
# Default table is the VizieR VIII/65 packaging (includes RA/Dec errors).
NVSS_FREQ_HZ: float = 1.4e9
NVSS_BMAJ_ARCSEC: float = 45.0
NVSS_BMAJ_DEG: float = NVSS_BMAJ_ARCSEC / 3600.0
NVSS_DEC_MIN_DEG: float = -40.0
# Typical NVSS position uncertainty at the survey limit (Condon et al. 1998).
NVSS_POSITION_ERROR_DEFAULT_ARCSEC: float = 7.0
NVSS_DEFAULT_PATH: Path = REFERENCE_CATALOGS_DIR / "nvss" / "nvss_vizier.parquet"

# VLASS QL epoch 1 component table (Gordon et al. 2021; ~3 GHz; Dec > −40°).
VLASS_FREQ_HZ: float = 3.0e9
VLASS_BMAJ_ARCSEC: float = 2.5
VLASS_BMAJ_DEG: float = VLASS_BMAJ_ARCSEC / 3600.0
VLASS_DEC_MIN_DEG: float = -40.0
VLASS_DEFAULT_PATH: Path = (
    REFERENCE_CATALOGS_DIR / "vlass" / "CIRADA_VLASS1QLv3.1_table1_components.csv"
)

# LoDeSS (LOFAR Decametre Sky Survey DR1; Groeneveld et al. 2026; 15–30 MHz,
# ~45″ restoring beam, Dec ≳ 20°). Default is the PyBDSF Gaussian (gaul) catalog.
LODES_FREQ_HZ: float = 23e6
LODES_BMAJ_ARCSEC: float = 45.0
LODES_BMAJ_DEG: float = LODES_BMAJ_ARCSEC / 3600.0
LODES_DEC_MIN_DEG: float = 20.0
# Fallback 1σ when per-source E_RA/E_DEC are missing (~median hypot of LoDeSS gaul).
LODES_POSITION_ERROR_DEFAULT_ARCSEC: float = 2.5
LODES_DEFAULT_PATH: Path = (
    REFERENCE_CATALOGS_DIR / "LoDeSS_MFS-I-image-pb.pybdsf.gaul.fits"
)

# Radio Fundamental Catalogue (Petrov & Kovalev 2025; rfc_2026c release).
# VLBI absolute-astrometry positions of compact radio sources (mas-level).
RFC_DEFAULT_PATH: Path = REFERENCE_CATALOGS_DIR / "rfc_2026c_cat.txt"
RFC_CROSS_MATCH_DEFAULT_PATH: Path = (
    REFERENCE_CATALOGS_DIR / "rfc_2026c_cross_match.txt"
)
# Fallback 1σ when eRA/eDE are missing (~few mas; match is LWA-radius dominated).
RFC_POSITION_ERROR_DEFAULT_ARCSEC: float = 0.01

# GLEAM Extragalactic Catalog (Hurley-Walker et al. 2017; CDS VIII/100).
# Dec ≤ +30°, ~2′ resolution, 20 narrowband fluxes 72–231 MHz. Download once:
#   curl -L -o /fast/claw/catalogs/GLEAM_EGC_v2.fits.gz \
#     http://vizier.china-vo.org/ftp/cats/viii/100/GLEAM_EGC_v2.fits.gz
#   gunzip -f /fast/claw/catalogs/GLEAM_EGC_v2.fits.gz
GLEAM_DEFAULT_PATH: Path = REFERENCE_CATALOGS_DIR / "GLEAM_EGC_v2.fits"
GLEAM_DEC_MAX_DEG: float = 30.0
GLEAM_BMAJ_ARCSEC: float = 120.0
GLEAM_BMAJ_DEG: float = GLEAM_BMAJ_ARCSEC / 3600.0
# Fallback 1σ when per-source position errors are missing.
GLEAM_POSITION_ERROR_DEFAULT_ARCSEC: float = 3.0
# Narrowband channel midpoints (MHz); wide 170–231 MHz is not attached.
GLEAM_NARROW_MHZ: tuple[int, ...] = (
    76,
    84,
    92,
    99,
    107,
    115,
    122,
    130,
    143,
    151,
    158,
    166,
    174,
    181,
    189,
    197,
    204,
    212,
    220,
    227,
)
GLEAM_BANDS: tuple[str, ...] = tuple(f"GLEAM{mhz}" for mhz in GLEAM_NARROW_MHZ)
GLEAM_BAND_FREQ_HZ: dict[str, float] = {
    f"GLEAM{mhz}": float(mhz) * 1e6 for mhz in GLEAM_NARROW_MHZ
}

# ASKAP RACS Stokes I source catalogues (Duchesne+; CASDA AS110).
# Download once (requires astroquery):
#   python -m lwa_catalog.analyze.racs download --out /fast/claw/catalogs/racs
# RACSmid is the fixed 25″ auxiliary catalogue (Dec ≤ +30°), not the primary.
RACS_BANDS: tuple[str, ...] = ("RACSlow2", "RACSmid", "RACShigh")
RACS_LOW2_FREQ_HZ: float = 887.5e6
RACS_MID_FREQ_HZ: float = 1367.5e6
RACS_HIGH_FREQ_HZ: float = 1655.5e6
RACS_FREQ_HZ: dict[str, float] = {
    "RACSlow2": RACS_LOW2_FREQ_HZ,
    "RACSmid": RACS_MID_FREQ_HZ,
    "RACShigh": RACS_HIGH_FREQ_HZ,
}
# Median / fixed PSF major FWHM (arcsec) for defaults and overlays.
RACS_LOW2_BMAJ_ARCSEC: float = 14.2
RACS_MID_BMAJ_ARCSEC: float = 25.0
RACS_HIGH_BMAJ_ARCSEC: float = 11.8
RACS_BMAJ_ARCSEC: dict[str, float] = {
    "RACSlow2": RACS_LOW2_BMAJ_ARCSEC,
    "RACSmid": RACS_MID_BMAJ_ARCSEC,
    "RACShigh": RACS_HIGH_BMAJ_ARCSEC,
}
RACS_BMAJ_DEG: dict[str, float] = {
    band: arcsec / 3600.0 for band, arcsec in RACS_BMAJ_ARCSEC.items()
}
# Survey Declination ceilings (degrees).
RACS_LOW2_DEC_MAX_DEG: float = 49.0
RACS_MID_DEC_MAX_DEG: float = 30.0
RACS_HIGH_DEC_MAX_DEG: float = 49.0
RACS_DEC_MAX_DEG: dict[str, float] = {
    "RACSlow2": RACS_LOW2_DEC_MAX_DEG,
    "RACSmid": RACS_MID_DEC_MAX_DEG,
    "RACShigh": RACS_HIGH_DEC_MAX_DEG,
}
# Fallback 1σ when per-source E_RA/E_DEC are missing.
RACS_POSITION_ERROR_DEFAULT_ARCSEC: float = 1.0
RACS_CATALOG_DIR: Path = REFERENCE_CATALOGS_DIR / "racs"
RACS_LOW2_DEFAULT_PATH: Path = RACS_CATALOG_DIR / "racs_low2_sources.parquet"
RACS_MID_DEFAULT_PATH: Path = RACS_CATALOG_DIR / "racs_mid_25arcsec_sources.parquet"
RACS_HIGH_DEFAULT_PATH: Path = RACS_CATALOG_DIR / "racs_high_sources.parquet"
RACS_DEFAULT_PATHS: dict[str, Path] = {
    "RACSlow2": RACS_LOW2_DEFAULT_PATH,
    "RACSmid": RACS_MID_DEFAULT_PATH,
    "RACShigh": RACS_HIGH_DEFAULT_PATH,
}

# eROSITA eRASS:3 Main + Legacy Survey DR10 counterparts (Merloni et al.;
# German / western Galactic hemisphere, Galactic longitude 180°–360°).
ERASS3_DEFAULT_PATH: Path = (
    REFERENCE_CATALOGS_DIR / "eRASSc3_Main_LS10_Public_27Jul2026.fits"
)
# Footprint: western Galactic hemisphere (eROSITA German share).
ERASS3_GLON_MIN_DEG: float = 180.0
ERASS3_GLON_MAX_DEG: float = 360.0
# Fallback 1σ when POS_ERR is missing (~median of Main catalog).
ERASS3_POSITION_ERROR_DEFAULT_ARCSEC: float = 4.0

# Freund et al. 2022 stellar counterparts to ROSAT/2RXS (VizieR J/A+A/664/A105 main).
FREUND2022_DEFAULT_PATH: Path = REFERENCE_CATALOGS_DIR / "freund2022.dat"
# Fallback 1σ when ePos is missing (~catalog median).
FREUND2022_POSITION_ERROR_DEFAULT_ARCSEC: float = 12.0
# Paper science sample: p_stellar > 0.51, p_ij > 0.5, not subdwarf.
FREUND2022_DEFAULT_PSTELLAR_MIN: float = 0.51
FREUND2022_DEFAULT_PIJ_MIN: float = 0.5

# Xu et al. 2022 RXGCC ROSAT extended galaxy clusters (VizieR J/A+A/658/A59 table3).
# Operator file is FITS despite the ``.dat`` suffix.
RXGCC_DEFAULT_PATH: Path = REFERENCE_CATALOGS_DIR / "xu2022table3.dat"
# Fallback angular extent when R500* / Ext are missing (~catalog R500* median).
RXGCC_DEFAULT_EXTENT_ARCMIN: float = 9.0

# Piffaretti et al. 2011 MCXC meta-catalogue of X-ray clusters (VizieR J/A+A/534/A109).
# Provides familiar optical / survey names (Abell, MKW, RXC, …) for cluster display.
MCXC_DEFAULT_PATH: Path = REFERENCE_CATALOGS_DIR / "mcxc" / "mcxc.dat"
# Fixed match gate for MCXC ↔ LWA (pilot: ~3′ recovers most Xu2022 LWA clusters).
MCXC_DEFAULT_MATCH_ARCMIN: float = 3.0

# DES Y1 public redMaPPer optical galaxy clusters (Rykoff et al. 2016; v6.4).
# Download once:
#   python -c "from lwa_catalog.analyze import download_redmapper_catalog; download_redmapper_catalog()"
# or:
#   curl -L -o /fast/claw/catalogs/redmapper/redmapper_y1a1_public_v6.4_catalog.fits.gz \
#     https://desdr-server.ncsa.illinois.edu/despublic/y1a1_files/redmapper/redmapper_y1a1_public_v6.4_catalog.fits.gz
#   gunzip -f /fast/claw/catalogs/redmapper/redmapper_y1a1_public_v6.4_catalog.fits.gz
REDMAPPER_DOWNLOAD_URL: str = (
    "https://desdr-server.ncsa.illinois.edu/despublic/y1a1_files/redmapper/"
    "redmapper_y1a1_public_v6.4_catalog.fits.gz"
)
REDMAPPER_DEFAULT_PATH: Path = (
    REFERENCE_CATALOGS_DIR / "redmapper" / "redmapper_y1a1_public_v6.4_catalog.fits"
)
# Fallback angular R_λ when photo-z / richness cannot form a size (~catalog median).
REDMAPPER_DEFAULT_EXTENT_ARCMIN: float = 3.0

# Boller et al. 2016 2RXS compact source catalog (VizieR J/A+A/588/A103).
# CDS ASCII ``cat2rxs.dat`` (``.dat.gz`` also accepted by the loader).
TWORXS_DEFAULT_PATH: Path = REFERENCE_CATALOGS_DIR / "cat2rxs.dat"
# Fallback 1σ when XERR/YERR are missing (~median of 45″×hypot(XERR,YERR)).
TWORXS_POSITION_ERROR_DEFAULT_ARCSEC: float = 15.0
# Image pixel scale used for XERR/YERR → arcsec (ReadMe: 45 arcsec/pix).
TWORXS_IMAGE_PIXEL_ARCSEC: float = 45.0
# Paper recommendation: ExiML ≥ 9 ⇒ ~5% spurious (full catalog ~30%).
TWORXS_DEFAULT_EXIML_MIN: float = 9.0

# Wakely & Horan 2008 TeVCat VHE gamma-ray sources (VOTable export).
# https://ui.adsabs.harvard.edu/abs/2008ICRC....3.1341W/abstract
TEVCAT_DEFAULT_PATH: Path = REFERENCE_CATALOGS_DIR / "tevcat.vot"
# Fallback angular extent when size_x/size_y are missing (point-like TeV).
TEVCAT_DEFAULT_EXTENT_ARCMIN: float = 3.0

# ATNF Pulsar Catalogue (Manchester et al. 2005; live ``psrcat.db``).
# Download once:
#   python -c "from lwa_catalog.analyze import download_atnf_catalog; download_atnf_catalog()"
ATNF_DOWNLOAD_URL: str = (
    "https://www.atnf.csiro.au/research/pulsar/psrcat/downloads/psrcat_pkg.tar.gz"
)
ATNF_CATALOG_DIR: Path = REFERENCE_CATALOGS_DIR / "psrcat"
ATNF_DEFAULT_PATH: Path = ATNF_CATALOG_DIR / "psrcat.db"
ATNF_TARBALL_DEFAULT_PATH: Path = ATNF_CATALOG_DIR / "psrcat_pkg.tar.gz"
# Typical timing-position 1σ when per-source RAJ/DECJ errors are absent (arcsec).
# Match gate is LWA-beam dominated; this value feeds PUMA reference σ.
ATNF_POSITION_ERROR_DEFAULT_ARCSEC: float = 1.0

# MilliQUAS (Flesch) all-sky quasar/AGN catalog. Operator file is FITS despite
# the ``.dat`` suffix (e.g. ``/fast/claw/catalogs/milliquas.dat``).
MILLIQUAS_DEFAULT_PATH: Path = REFERENCE_CATALOGS_DIR / "milliquas.dat"
# Typical optical centroid uncertainty (Gaia/SDSS/Pan-STARRS; 1σ, arcsec).
MILLIQUAS_POSITION_ERROR_DEFAULT_ARCSEC: float = 1.0

# UNVEIL: UNIONS optical IDs for VLASS Epoch 2 (Zhong et al. 2025, ApJS 281, 22).
# Zenodo 15863123 CSV (survey-suffixed columns); optional Parquet cache beside it.
UNVEIL_DEFAULT_PATH: Path = (
    REFERENCE_CATALOGS_DIR / "unveil" / "unveil_radio_galaxy_catalog.csv"
)
# Fallback VLASS localization when E_RA_vlass / E_DEC_vlass are missing (arcsec).
UNVEIL_POSITION_ERROR_DEFAULT_ARCSEC: float = VLASS_BMAJ_ARCSEC
# Zhong et al. §IV RLAGN luminosity cut (W Hz^-1 at 1.4 GHz).
UNVEIL_RLAGN_LUMINOSITY_1P4_THRESH: float = 1.0e24
# Catalog ``r_obs`` stores log10(R); radio-loud when R > 10 ⇒ r_obs > 1.
UNVEIL_RADIO_LOUD_R_OBS_THRESH: float = 1.0

# NED Local Volume Sample (Cook et al. 2023; latest FITS from NED-LVS page).
NEDLVS_DEFAULT_PATH: Path = REFERENCE_CATALOGS_DIR / "NEDLVS_current.fits"
NEDLVS_DEFAULT_MAX_REDSHIFT: float = 0.2
NEDLVS_DEFAULT_POSITION_SIGMA_SCALE: float = 3.0
# Fallback 1σ centroid radius when ``E_RA``/``E_DEC`` and ``cluster_jitter_rms_deg`` are absent.
NEDLVS_DEFAULT_CENTROID_SIGMA_ARCSEC: float = 5.0
NEDLVS_DEFAULT_CENTROID_SIGMA_DEG: float = NEDLVS_DEFAULT_CENTROID_SIGMA_ARCSEC / 3600.0
# Typical NED catalog position uncertainty (1σ, arcsec).
NEDLVS_CATALOG_POSITION_SIGMA_ARCSEC: float = 1.0
NEDLVS_CATALOG_POSITION_SIGMA_DEG: float = NEDLVS_CATALOG_POSITION_SIGMA_ARCSEC / 3600.0
# Galaxy-size match floor: ``diam_scale * Diam_arcsec`` (None disables).
NEDLVS_DEFAULT_DIAM_SCALE: float | None = 0.5

_SUBBAND_FREQ_RE = re.compile(r"^(\d+)MHz$", re.IGNORECASE)

# OVRO-LWA frequency-subband range for red (low) → blue (high) overlay colors.
SUBBAND_FREQ_MHZ_MIN: float = 18.0
SUBBAND_FREQ_MHZ_MAX: float = 82.0

# 15 MHz subbands (low → high); matches ovro_lwa_metacatalog_subband.ipynb.
SUBBAND_BANDS_MHZ: tuple[str, ...] = (
    "18MHz",
    "23MHz",
    "27MHz",
    "32MHz",
    "36MHz",
    "41MHz",
    "46MHz",
    "50MHz",
    "55MHz",
    "59MHz",
    "64MHz",
    "69MHz",
    "73MHz",
    "78MHz",
    "82MHz",
)

# Taylor expansion reference frequency for post-hoc spectral modeling (MHz).
SUBBAND_REF_FREQ_MHZ: float = 55.0

# Boolean per-bit QA table written by ``metacatalog_reliability.ipynb`` (optional diagnostic).
METACATALOG_QUALITY_FLAGS_FILENAME: str = "metacatalog_quality_flags.parquet"

# Post-hoc analysis subset written by optional ``radio_crossmatch.ipynb``
# (quality-filtered + survey cols) and/or ``metacatalog_spectral_modeling.ipynb``
# (adds ``spec_*``; creates the file when radio was skipped).
METACATALOG_SPECTRAL_FILENAME: str = "metacatalog_spectral.parquet"
METACATALOG_XRAY_FILENAME: str = "metacatalog_xray.parquet"
# Legacy name kept for path helpers / old trees; new writes use the spectral file.
METACATALOG_RADIO_FILENAME: str = "metacatalog_radio.parquet"
# Long-form unique cross-match associations (replace-by-catalog writes).
METACATALOG_ASSOCIATIONS_FILENAME: str = "metacatalog_associations.parquet"
# Per-band restoring-beam α from ``beam_alpha_bootstrap.ipynb`` (feeds re-detect).
BEAM_ALPHA_BY_BAND_FILENAME: str = "beam_alpha_by_band.parquet"
# Detect-time / bootstrapped BEAM_SCALE sidecar (JSON next to catalog Parquets).
BEAM_SCALE_JSON_FILENAME: str = "beam_scale.json"
# Stage-3 residual leftover hits (matched to stage-2; not science catalog rows).
RESIDUAL_MATCHED_FILENAME_TEMPLATE: str = "residual_matched_{band}.parquet"

# Default analysis mask for ``(quality_flag & mask) == 0`` row selection.
# Requires clear: HAS_NAN, INVALID_ASTROMETRY, SINGLE_LST, UNPHYSICAL_FLUX,
# RESID_ABS_FAIL, RESID_PCTL_RMS, RESID_PCTL_MEAN (mask value 247).
DEFAULT_QUALITY_FLAG_MASK: int = 247


def normalize_band_label(label: str) -> str | None:
    """Return canonical color-band or ``{n}MHz`` subband label, else ``None``."""
    text = str(label).strip()
    if not text:
        return None
    for band in COLOR_BANDS:
        if text.lower() == band.lower():
            return band
    match = _SUBBAND_FREQ_RE.match(text)
    if match:
        return f"{int(match.group(1))}MHz"
    return None


def _hex_to_rgb(hex_color: str) -> tuple[int, int, int]:
    text = hex_color.lstrip("#")
    return int(text[0:2], 16), int(text[2:4], 16), int(text[4:6], 16)


def _rgb_to_hex(red: int, green: int, blue: int) -> str:
    return f"#{red:02x}{green:02x}{blue:02x}"


def lerp_hex(hex_low: str, hex_high: str, fraction: float) -> str:
    """Linearly interpolate between two ``#rrggbb`` colors."""
    t = max(0.0, min(1.0, float(fraction)))
    r0, g0, b0 = _hex_to_rgb(hex_low)
    r1, g1, b1 = _hex_to_rgb(hex_high)
    return _rgb_to_hex(
        round(r0 + (r1 - r0) * t),
        round(g0 + (g1 - g0) * t),
        round(b0 + (b1 - b0) * t),
    )


def subband_frequency_color(
    band: str,
    *,
    freq_mhz_min: float | None = None,
    freq_mhz_max: float | None = None,
    color_low: str = BAND_OVERLAY_COLORS["Red"],
    color_high: str = BAND_OVERLAY_COLORS["Blue"],
) -> str | None:
    """Map an ``{n}MHz`` subband label to a red (low) → blue (high) hex color."""
    normalized = normalize_band_label(band)
    if normalized is None:
        return None
    match = _SUBBAND_FREQ_RE.match(normalized)
    if match is None:
        return None
    mhz = float(match.group(1))
    lo = SUBBAND_FREQ_MHZ_MIN if freq_mhz_min is None else freq_mhz_min
    hi = SUBBAND_FREQ_MHZ_MAX if freq_mhz_max is None else freq_mhz_max
    if hi <= lo:
        fraction = 0.5
    else:
        fraction = (mhz - lo) / (hi - lo)
    return lerp_hex(color_low, color_high, fraction)


def band_frequency_hz(band: str) -> float:
    """Return rest-frame center frequency (Hz) for a color or subband label."""
    key = str(band).strip()
    if key in BAND_FREQ_HZ:
        return float(BAND_FREQ_HZ[key])
    match = _SUBBAND_FREQ_RE.match(key)
    if match:
        return float(match.group(1)) * 1e6
    return float("nan")


# Rest-frame center frequencies (Hz) from RESTFRQ on OVRO-LWA deep color products.
# External radio surveys use the catalog reference frequencies.
BAND_FREQ_HZ: dict[str, float] = {
    "Blue": 73_956_883.683421,
    "Green": 51_675_007.041984,
    "Red": 34_599_742.150104,
    "Full": 57_200_637.276411,
    "VLSSR": VLSSR_FREQ_HZ,
    "NVSS": NVSS_FREQ_HZ,
    "VLASS": VLASS_FREQ_HZ,
    "LoDeSS": LODES_FREQ_HZ,
    **RACS_FREQ_HZ,
    **GLEAM_BAND_FREQ_HZ,
}

# (label, band_lo_or_a, band_hi_or_b) for α = log(S_a/S_b) / log(ν_a/ν_b).
SPECTRAL_INDEX_PAIRS: tuple[tuple[str, str, str], ...] = (
    ("RG", "Red", "Green"),
    ("GB", "Green", "Blue"),
)

GAUL_COLUMNS: tuple[str, ...] = (
    "RA",
    "DEC",
    "Total_flux",
    "E_Total_flux",
    "Peak_flux",
    "E_Peak_flux",
    "Maj",
    "Min",
    "PA",
    "DC_Maj",
    "DC_Min",
    "DC_PA",
    "Resid_Isl_rms",
    "Resid_Isl_mean",
)

# PyBDSF Gaussian string columns kept alongside numeric GAUL fields.
GAUL_STRING_COLUMNS: tuple[str, ...] = ("S_Code",)

# Per-image PyBDSF identity columns (unique within one detect run / tile).
GAUL_ID_COLUMNS: tuple[str, ...] = (
    "Source_id",
    "Isl_id",
)

# Default columns requested from PyBDSF Gaussian catalogs.
GAUL_DETECTION_COLUMNS: tuple[str, ...] = (
    GAUL_COLUMNS + GAUL_STRING_COLUMNS + GAUL_ID_COLUMNS
)

# PyBDSF Gaussian numeric columns (currently the full GAUL list).
GAUL_FLOAT_COLUMNS: tuple[str, ...] = tuple(GAUL_COLUMNS)

# Former GAUL columns dropped from the detection default; rewrite helpers strip these.
# ``Source_id`` / ``Isl_id`` are kept for 2-tier detect fusion and rematch keys.
DROPPED_GAUL_COLUMNS: frozenset[str] = frozenset(
    {
        "E_RA",
        "E_DEC",
        "E_Maj",
        "E_Min",
        "E_PA",
        "Gaus_id",
    }
)

BAND_FLUX_FIELDS: tuple[str, ...] = (
    "Peak_flux",
    "Total_flux",
    "E_Peak_flux",
    "E_Total_flux",
    "Peak_flux_std",
)

# Per-subband flux columns in MHz metacatalogs (no LST scatter per channel).
SUBBAND_METACATALOG_FLUX_FIELDS: tuple[str, ...] = (
    "Peak_flux",
    "Total_flux",
    "E_Peak_flux",
    "E_Total_flux",
)

# FEATHER3 calibrated fluxes on ``metacatalog_lst_{band}`` (additive; raw
# ``Peak_flux`` / ``Total_flux`` stay apparent). See analyze.feather_photometry.
BAND_CAL_FLUX_FIELDS: tuple[str, ...] = (
    "Peak_flux_cal",
    "E_Peak_flux_cal",
    "Total_flux_cal",
    "E_Total_flux_cal",
)
CAL_DIAGNOSTIC_COLUMNS: tuple[str, ...] = ("PB_eff", "PKCORR", "Omega_eff", "k_phot")

BAND_SHAPE_FIELDS: tuple[str, ...] = (
    "RA",
    "DEC",
    "Maj",
    "Min",
    "PA",
    "DC_Maj",
    "DC_Min",
    "DC_PA",
)

ASTROMETRY_FIELDS: tuple[str, ...] = BAND_SHAPE_FIELDS

BAND_FIELDS: tuple[str, ...] = BAND_FLUX_FIELDS + BAND_SHAPE_FIELDS

METACATALOG_REQUIRED_COLUMNS: frozenset[str] = frozenset(
    {
        "RA",
        "DEC",
        "Peak_flux",
        "origin_band",
        "bands_present",
    }
)

SUBBAND_METACATALOG_REQUIRED_COLUMNS: frozenset[str] = frozenset(
    {
        "RA",
        "DEC",
        "origin_band",
        "bands_present",
        "astrometry_band",
    }
)

# Core columns for HAS_NAN on MHz-subband metacatalogs (no top-level flux).
SUBBAND_QUALITY_NAN_COLUMNS: tuple[str, ...] = (
    "RA",
    "DEC",
    "Maj",
    "Min",
    "PA",
    "DC_Maj",
    "DC_Min",
    "DC_PA",
    "n_lst_contributions",
    "origin_band",
    "bands_present",
    "astrometry_band",
    "Resid_Isl_rms",
    "Resid_Isl_mean",
)

SOURCES_REQUIRED_COLUMNS: frozenset[str] = frozenset({"RA", "DEC"})

# LST-merge QA columns propagated to metacatalog (origin-band row).
CLUSTER_JITTER_RMS_COL: str = "cluster_jitter_rms_deg"
LST_MERGE_QA_COLUMNS: tuple[str, ...] = (
    CLUSTER_JITTER_RMS_COL,
    "Resid_Isl_rms",
    "Resid_Isl_mean",
    "E_Peak_flux",
    "E_Total_flux",
    "S_Code",
)

SOURCES_PROVENANCE_COLUMNS: tuple[str, ...] = (
    "lst_hour",
    "band",
    "source_file",
    "BMAJ",
    "BMIN",
    "BPA",
    "time_key",
)
