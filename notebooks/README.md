# Notebooks

| Notebook | Role |
| -------- | ---- |
| `ovro_lwa_metacatalog.ipynb` | Discover FITS → PyBDSF → LST merge → global metacatalog (Parquet) |
| `ovro_lwa_metacatalog_subband.ipynb` | Same pipeline on 15 frequency subbands (18–82 MHz) |
| `ovro_lwa_mosaic_detect.ipynb` | Coadd hourly Full-band FITS to one SIN mosaic → PyBDSF → compare to LST-merged catalog |
| `ovro_lwa_healpix_tile_detect.ipynb` | HEALPix (`nside=2048`) → nested TAN tiles → residual-chained 3-tier PyBDSF / C3; hourly `coadd_fits` **or** `USE_PREBUILT_HEALPIX` mosaic dirs (`*MHz/I/healpix/`, prefer `ssub-rst8`) rewritten as MAP+WEIGHT under `OUTPUT_DIR` (beam/`RESTFRQ` from mosaic Primary); `(α,κ)` from `beam_scale.json`; attach BPA=90°; on FEATHER3 mosaics (`CALIBRATE_FEATHER_PHOTOMETRY`) calibrates every LST band with pbmap/psfmap/pkcorr + joint `k(δ, ν)` → `Peak_flux_cal`/`Total_flux_cal` and `PHOTOMETRY` in `beam_scale.json`; fuse tile-merged LST (forced fill is in reliability) |
| `ovro_lwa_healpix_36mhz_map_compare.ipynb` | 36 MHz only: tile-detect xhall Galactic-masked HEALPix vs current coadd; toggle HiPS + catalogs (no fusion) |
| `ovro_lwa_diffuse_source_blank.ipynb` | Point-source blank HEALPix coadds for 1–10° diffuse work: compact Peak/BMAJ discs + tunable artifact zones (`ARTIFACT_PEAK_JY` / `ARTIFACT_RADIUS_DEG`); writes `healpix_blanked_*` / keep-mask FITS (+ optional HiPS) and Eastwood-style \(C_\ell\) QA |
| `beam_alpha_kappa_probe.ipynb` | Fast size-only `(α, κ)` prior on Dec-ladder probe tiles (`α=1` detect, no VLSSR) → `beam_scale.json` for full-sky detect; not needed for FEATHER3 photometry (sets the association radius only) |
| `beam_alpha_kappa_estimate.ipynb` | FEATHER3 photometry validation: `Ω_fit/Ω_eff` vs joint `k` model and calibrated Total/Peak by Dec; GLEAM/VLSSR raw vs calibrated ratios by Dec/RA; optional `(α, κ)` re-estimate for non-FEATHER trees (`RUN_ALPHA_KAPPA`) |
| `beam_alpha_bootstrap.ipynb` | Scalar VLSSR-anchored + neighbor Total/Peak α → `beam_alpha_by_band.parquet` |
| `metacatalog_sky_view.ipynb` | Load quality metacatalog and explore on the sky |
| `metacatalog_query.ipynb` | Browse all Parquet catalogs, sortable table, nearest-source coordinate query |
| `metacatalog_reliability.ipynb` | `quality_flag` / HiPS / subsets; optional cross-band forced fill (`ENABLE_CROSSBAND_FORCED_FILL`) then re-fuse before flags; re-applies stored FEATHER3 `PHOTOMETRY` to rewritten LST tables |
| `metacatalog_summary.ipynb` | Post-reliability summary notebook: per-band calibrated flux/beam histograms and stage-count flow charts (including optional Sankey) |
| `metacatalog_vlssr_qa.ipynb` | VLSSR cross-match QA — Blue completeness, over-split, multiplicity diagnostics |
| `metacatalog_spectral_modeling.ipynb` | Post-hoc Taylor spectral fits — BIC model selection, SED diagnostics; `FLUX_SCALE="auto"` fits calibrated `*_cal` LWA fluxes on FEATHER3 trees (all bands or none) |
| `metacatalog_nedlvs_crossmatch.ipynb` | NED-LVS cross-match — galaxy host association, recovery vs distance |
| `optical_crossmatch.ipynb` | Optical cross-match — NED-LVS hosts + MilliQUAS + DES redMaPPer clusters + UNVEIL → `metacatalog_associations.parquet` |
| `radio_crossmatch.ipynb` | Radio survey attach (VLSSR/NVSS/RACS mid·low2·high/VLASS/LoDeSS/GLEAM) → `metacatalog_spectral.parquet` + associations; default **PUMA best-\(P\)** ranking (`PUMA_PROB_THRESH=0.8`, `puma_p_*` columns; `n_assoc` ≠ accept); PSF cascade then LoDeSS attach-only; download RACS with `python -m lwa_catalog.analyze.racs download --out /fast/claw/catalogs/racs`; LWA-vs-survey flux QA uses calibrated `Total_flux_cal_*` on FEATHER3 trees (`LWA_FLUX_SCALE`) |
| `pulsar_crossmatch.ipynb` | ATNF Pulsar Catalogue (Manchester et al. 2005) → PUMA associations (`catalog=ATNF`, `class_harmonized=pulsar`) in `metacatalog_associations.parquet`; download `psrcat.db` under `/fast/claw/catalogs/psrcat/` via `download_atnf_catalog()` |
| `xray_crossmatch.ipynb` | eRASS:3 / Freund / Xu / 2RXS → `metacatalog_associations.parquet`; in-memory pie + eRASS/LWA HiPS sky QA |
| `metacatalog_classifications.ipynb` | Harmonize associations, flag conflicts, class pies / stacked bars |
| `galaxy_spectral_analysis.ipynb` | Read-only `class_harmonized == "galaxy"` analysis: stored-fit distribution, reliability QA; all-source α_high vs α_low plane coloured by class + SED; NED-LVS radio–SFR law by galaxy selection plus SFG broken-PL / mass scaling, thermal-flattening test, radio excess by spectral-shape quadrant |
| `cluster_spectral_analysis.ipynb` | `class_harmonized == "cluster"` scaffold: sample + flux cube; optional MCXC Abell/MKW name associations; interactive α_high vs α_low plane coloured by class + SED (`alpha_sed_panel`, defaults to galaxy cluster) |
| `cluster-y-stacking.ipynb` | Report-only USS cluster-fossil search: in-band LWA α_low (<−1.2) selection with flat-radio / z>2 AGN flags and PSZ2 proximity; stacks ACT+Planck DR6 y and a Planck HFI aperture cILC at USS positions vs strata-matched controls, random sky and PSZ2 positives; aperture scan, radial profile, α dose-response (`analyze/ystack.py`; cutout cache under `CACHE_DIR`, nothing written to the catalog tree) |
| `tevcat_analysis.ipynb` | Report-only relic-PWN search on unique `TeVCat` associations: flat LWA in-band α (−0.3…−0.1, unconfused bands only), TeVCat Crab-fraction flux → 1–100 TeV energy flux, 78 MHz ν F_ν, eRASS:3 / 2RXS soft X-ray flux (summed in the LWA beam; flux limits give lower limits) → F_TeV/F_radio, F_TeV/F_X tiers (≥10 marginal, ≥100 strong); funnel, ratio plots, relaxed views, SEDs (`analyze/tevcat_pwn.py`); **part 2:** broadband indices `alpha_low` (LWA), `alpha_hf` (NVSS/RACS/VLASS), `alpha_bb`, `alpha_conn` + flat/steep class counts, α_low–α_HF plane, break frequencies, and minimum-energy (equipartition) field `B_eq` from radio luminosity + angular size (`analyze/equipartition.py`); **part 3:** LWA HEALPix stamp with smoothed Fermi-LAT (CDS HiPS via `hips2fits`) contours for a chosen TeVCat source (`analyze/gamma_overlay.py`); writes nothing but a gamma-ray cutout cache; **part 4 (sections 16–17):** Fermi-LAT stack at flat (α > −0.3) LWA sources of the whole spectral product vs a steep control (matched \|b\|/Dec/78 MHz flux) and blank-sky random / shifted backgrounds (`analyze/gammastack.py`; Fermi HiPS assembled into a local HEALPix map under `GAMMA_CACHE_DIR`); **part 5 (sections 18–19):** H.E.S.S. Galactic Plane Survey (HGPS) flux-map contours on the LWA 78 MHz map for resolved sources (`analyze/hess_overlay.py`; HGPS catalog + maps cached under `HGPS_CACHE_DIR`; Galactic CAR map resampled to the radio TAN frame, smoothed, contoured at fractions of the smoothed peak; `select_hgps_targets` shortlist; coverage ends at l≈58°, Cygnus X not covered); **part 5b (section 20):** horizontal Galactic-coordinate strips (5–10° of longitude, ±1.5° latitude; `HgpsStripConfig`, `radio_galactic_strip`, `build_hgps_strip`, `plot_hgps_strip`): LWA 78 MHz reprojected onto the HGPS Galactic CAR grid with smoothed H.E.S.S. contours (fractions of the strip's peak), HGPS source markers/sizes and a stacked TeV panel |
| `target_samples.ipynb` | Class samples (galaxies, clusters, giant radio sources, peaked-spectrum, SNRs, pulsars, PWNe, XRBs, X-ray/optical) for `metacatalog_query.ipynb` |

## Catalog storage

Catalogs are written and read as **Apache Parquet** through `lwa_catalog`:

| Artifact | Path under `OUTPUT_DIR` |
| -------- | ----------------------- |
| Per-image sources | `sources_{lst}_{band}.parquet` |
| LST-merged band | `metacatalog_lst_{band}.parquet` |
| Global metacatalog (fusion + optional `quality_flag`) | `metacatalog.parquet` |
| Analysis subset (`spec_*`, optional survey attach) | `metacatalog_spectral.parquet` |
| Unique cross-match associations (classification bus) | `metacatalog_associations.parquet` |
| Quality bit diagnostics | `metacatalog_quality_flags.parquet` |
| Per-band beam α (re-detect input) | `beam_alpha_by_band.parquet` |
| BEAM_SCALE documentation | `beam_scale.json` |
| Residual HEALPix MAP (QA; optional) | `healpix_residual_{band}_nside*.fits` |
| Point-source-blanked MAP+WEIGHT | `healpix_blanked_{band}_nside*.fits` |
| Blank keep mask (1=keep) | `healpix_blank_mask_{band}_nside*.fits` |
| PyBDSF background MAP | `healpix_background_{band}_nside*.fits` |

Pipeline: reliability stamps `quality_flag` on `metacatalog.parquet` → optional
`radio_crossmatch.ipynb` quality-filters and writes `metacatalog_spectral.parquet`
with survey columns → `metacatalog_spectral_modeling.ipynb` reads that file (or
creates it from fusion) and adds `spec_*`. Crossmatch notebooks also append
unique matches into `metacatalog_associations.parquet` (replace-by-catalog);
`metacatalog_classifications.ipynb` harmonizes labels and plots conflicts.
Analysis notebooks load fusion via `read_metacatalog(layout)` (or
`prefer_spectral=True` for the subset product). Set `quality_mask=None` to skip
the default fusion mask.

Image products remain FITS. Detection and merge live in `lwa_catalog.create`;
notebooks keep configuration constants and call library APIs for I/O.

### Migrating legacy CSV/FITS caches

```python
from lwa_catalog import CatalogLayout, migrate_output_dir

layout = CatalogLayout(OUTPUT_DIR)
migrate_output_dir(layout)  # writes Parquet; keeps legacy files by default
```

Or set `MIGRATE_LEGACY_CSV = True` in the build notebook config cell.
