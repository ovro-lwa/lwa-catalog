# Agent memory — lwa-catalog

Living design notes for agents working in this repository. Distilled from the
2026-08 through 2026-10 research/plan/implement/experiment trail and checked
against the code as of 2026-09-07 (PSF/α conclusions refreshed 2026-10-12;
78 MHz residual / background / rms_box + flux-reliability pilots distilled
2026-10-29). Older markdown sources for the 2026-08–09 trail were removed;
**this file is the memory** (plus retained `.agents/` research/plan/experiment
markdown and harness `*.py`). Experiment result Parquets/JSON are not kept —
re-run harnesses if needed. When this file and the code disagree, **trust the
code**, then update this file. Do not resurrect CSV dual-write, HEALPix FITS
maps, or compatibility shims.

---

## Working conventions

- **No backwards-compatibility shims.** On rename/remove, make a clean break.
  Tell the operator to reload the notebook from disk and restart the kernel.
  Mention the new name clearly.
- **Notebooks/kernels lag `src/`.** Tests set `pythonpath = ["src"]`. Jupyter
  and `nbconvert` often import site-packages instead. After API changes:
  `pip install -e .` (or `PYTHONPATH=src`) then restart the kernel.
- **Optional extras:** `detect` (PyBDSF/`bdsf`), `viz` (Panel, ipyaladin),
  `analyze` (healpy, `lwa-healpix`). Lazy-import viz/healpy; do not import
  ipyaladin at module import time.
- **Commits:** conventional commits (`feat`, `fix`, `chore`, `docs`, `refactor`,
  `test`). Reference GitLab issues with `#<n>`.
- **Python 3.11+.** Core deps: numpy, pandas, astropy, pyarrow. Do not add
  sklearn/hdbscan/lmfit unless a later plan explicitly requires them.

---

## What this package does

Pipeline: **detect per hourly FITS** → **LST-merge within a band** → **fuse
bands into one metacatalog row per sky source** → **persist Parquet** →
**post-hoc analyze / QA / sky view**.

It is **catalog-then-merge**, not image-then-detect on an all-sky mosaic.
`src/lwa_catalog/` does not write mosaics or regrid FITS. Mosaic detection lives
in `notebooks/ovro_lwa_mosaic_detect.ipynb` as a comparison experiment.

Shared library was extracted from workflows prototyped in
[ovro-lwa-portal](https://github.com/uw-ssec/ovro-lwa-portal).

---

## Catalog layers (on disk)

Under `CatalogLayout(root)` / `OUTPUT_DIR` / `CATALOG_DIR`:

| Layer | Path | Role |
| ----- | ---- | ---- |
| Per-image sources | `sources_{lst}_{band}.parquet` | One PyBDSF `gaul` catalog per FITS |
| LST-merged band | `metacatalog_lst_{band}.parquet` | Same-source identity within one band; FEATHER3 trees also carry additive `Peak_flux_cal` / `Total_flux_cal` (+ `E_*_cal`, diagnostics) |
| Global fusion | `metacatalog.parquet` | One row per unique sky source (+ `quality_flag` after reliability); carries `{field}_cal_{band}` when LST was calibrated |
| Analysis subset | `metacatalog_spectral.parquet` | Quality-filtered rows; optional radio survey attach then `spec_*` fits (LWA SED uses `*_cal` when present) |
| Associations | `metacatalog_associations.parquet` | Long-form unique cross-match evidence (`meta_id`↔`ref_id`); replace-by-`catalog` |
| Per-band beam α | `beam_alpha_by_band.parquet` | VLSSR+neighbor bootstrap; input to healpix re-detect `BEAM_SCALE` |
| α+κ size table | `beam_alpha_kappa_by_band.parquet` | Joint size α + shared κ (+ hybrid VLSSR `s`); association-radius prior, not FEATHER3 photometry |
| BEAM_SCALE JSON | `beam_scale.json` | `BEAM_SCALE`: scalar, `{band: α}`, or `{band: {alpha, kappa}}` + metadata; optional tree-level `PHOTOMETRY` (FEATHER3 joint `k(δ, ν)` + companion map paths) |
| Legacy residual matched | `residual_matched_{band}.parquet` | Older Stage-3 trees only — healpix notebook no longer writes; `resid_leftover` bit unused until rewired |
| PyBDSF background | `healpix_background_{band}_nside*.fits` | Tier-1 per-tile `mean_arr` sampled onto HEALPix (image product, MAP+WEIGHT); subtract in every residual |
| Legacy X-ray sidecar | `metacatalog_xray.parquet` | Older trees only — **do not write**; use associations |
| Quality bit table | `metacatalog_quality_flags.parquet` | Per-bit boolean diagnostics (optional) |
| Reliability HiPS | `hips_*_nside64/` | Peak-flux-weighted maps, not FITS |
| Sky PNGs | `sky_screenshots/` | `ipyaladin.save_view_as_image` |

**Catalog tables are Parquet only.** Image products stay FITS. Maps are HiPS
directories via `lwa-healpix`. Legacy CSV/FITS trees convert once with
`migrate_output_dir(layout)` (keeps legacy files by default). Do not dual-write
CSV/FITS catalogs or HEALPix FITS maps.

`read_metacatalog(layout)` reads `metacatalog.parquet` (or
`metacatalog_spectral.parquet` when `prefer_spectral=True`). Default
`quality_mask` keeps rows with `(quality_flag & mask) == 0`. Library default
`DEFAULT_QUALITY_FLAG_MASK = 247` (legacy); analysis notebooks use
`CORE_CLEAN_EXCLUDE_MASK` (`HAS_NAN`, `INVALID_ASTROMETRY`,
`RESID_ABS_FAIL`, `RESID_PCTL_RMS`, `RESID_PCTL_MEAN`, `LOW_ELEVATION`,
`LARGE_SINGLE`, `NEAR_BRIGHT_SIDELOBE`, `BAND_POSITION_INCONSISTENT`,
`COMPLEX_RESID`). Set `quality_mask=None` to skip filtering. Optional
`radio_crossmatch.ipynb`
quality-filters fusion and writes `metacatalog_spectral.parquet` with survey
columns; spectral modeling then reads that file (or creates it from fusion)
and adds `spec_*`. Crossmatch notebooks also write unique matches
(`n_*` / `n_assoc_*` == 1) into shared `metacatalog_associations.parquet`
(replace-by-`catalog`; `class_native` = survey class or catalog name). Do
**not** write `metacatalog_xray.parquet` or fold eRASS / class columns into
the spectral product. Harmonize + conflict viz:
`metacatalog_classifications.ipynb` (`analyze/associations.py`).

RGB color bands: `COLOR_BANDS = ("Full", "Blue", "Green", "Red")`.
Association order: Full+Blue seed, then Green, then Red (`ASSOC_BANDS`).
Subbands: 15 labels `18MHz`…`82MHz` (`SUBBAND_BANDS_MHZ`).

Cache is **path existence**, not content hashing.

---

## Module map

| Package | Owns |
| ------- | ---- |
| `lwa_catalog.paths.CatalogLayout` | All on-disk names |
| `lwa_catalog.catalog_index` | Discover catalog dirs; classify / inventory Parquets; row filters; display-column prefs |
| `lwa_catalog.schemas` | Arrow schemas per layer; extras via `include_extras=True` |
| `lwa_catalog.io` | Parquet `read_*` / `write_*`; pandas by default, `as_table=True` for Arrow |
| `lwa_catalog.constants` | Bands, beams, frequencies, required columns, overlay colors |
| `lwa_catalog.create` | Discover FITS, PyBDSF detect, LST merge, band fusion |
| `lwa_catalog.analyze` | Post-hoc science: reliability, FEATHER3 `*_cal` photometry, VLSSR/NVSS/VLASS/NED-LVS, spectral, forced photometry, attach, rematch, Mahalanobis, HiPS maps |
| `lwa_catalog.viz` | Aladin overlays, HiPS URLs, FOV filter/restore, coordinates, `CatalogBrowser` |

**Post-hoc science belongs in `analyze/` (and `viz/`), not in fusion.** Do not
attach Fit-QA flags, `spec_*`, survey match flags, overlay state, or Mahalanobis
scores onto `metacatalog_schema()` at fusion time. `quality_flag` is written
back onto `metacatalog.parquet` by the reliability notebook after fusion.
Spectral / radio products remain sidecars. Preserve `meta_id`.

Analyze API pattern (repeat this): frozen `*Config`, `*Result` with `summary` /
tables / `warnings`, a batch function, `summarize_*` text, re-export from
`analyze/__init__.py`, smoke test in `tests/test_import.py`.

---

## Detection

- One detection unit = one 2-D FITS HDU at one LST hour (`FitsMetadata`:
  `path`, `lst_hour` `00h`–`23h`, `band`, optional `time_key`).
- Mosaic filenames without LST are **not** discovered. `detect_sources` can
  still run on a hand-built `FitsMetadata`.
- `prepare_hdu`: squeeze to 2-D `float32`; keep **NaN** for unobserved pixels
  so PyBDSF blanks them. Do not convert mosaic holes to 0.
- Requires `BMAJ`/`BMIN` (degrees). `BPA` defaults 0. Needs `CDELT1`/`CDELT2`
  (PC-only headers fail). Beam→pixels uses **center CDELT only**.
- Default PyBDSF: `thresh="hard"`, `thresh_isl=4`, `thresh_pix=7`,
  `atrous_do=False`, `psf_vary_do=False`. `check_outsideuniv` is **unset
  (False)** — SIN all-sky invalid pixels are not blanked by default.
- **Do not pass 1-D HEALPix, nfreq>1 cubes, or beamless `coadd_fits` arrays
  into `detect_sources`.** Package a 2-D FITS with WCS + beam + frequency
  first. Experimental HEALPix-tile detect uses `lwa_healpix.healpix_to_hdu` +
  `lwa_catalog.create.healpix_detect.attach_beam_and_freq` /
  `detect_sources_on_healpix_tiles` → `run_pybdsf_on_hdu` (not
  `detect_sources`). Defaults: `nside_map=2048`, `nside_tile=4`, TAN, nested,
  `align="diamond"` with `margin=0.05` (HEALPix-edge-aligned tiles; use
  `align="celestial"` + `overlap` for legacy north-aligned squares).   Band-median header `BMAJ`/`BMIN` are scaled by a
  :class:`~lwa_catalog.create.BeamScaleModel` `(α, κ)` (library default
  isotropic **`DEFAULT_BEAM_SCALE = 1.0`**, `κ=0`) before both tiers.
  **α ≥ 1** is isotropic header understatement; **κ ≥ 0** is zenith-south Maj
  stretch `E=1+κ·max(0,φ−δ)` at tile-center Dec (`φ=OVRO_LATITUDE_DEG`).
  Attach/catalog **`BPA` is always 90°** on the HEALPix-tile path (E–W
  formation; ignore hourly-header BPA). Catalog `BMAJ`/`BMIN` follow the
  tile-effective beam (also the association radius). On **FEATHER3**
  prebuilt mosaics, `(α, κ)` is **not** the photometry path — use
  `analyze/feather_photometry.py` (`calibrate_layout_photometry`) after tile
  merge to write additive `*_cal` columns and tree-level `PHOTOMETRY` in
  `beam_scale.json` (raw `Peak_flux`/`Total_flux` stay apparent map
  measurements). α/κ from `estimate_beam_alpha_kappa` /
  `beam_alpha_kappa_probe.ipynb` / scalar `bootstrap_beam_alpha` still set
  the attached beam / association radius on non-FEATHER trees and for
  FEATHER3 matching. Residual-only **`estimate_beam_scale`**
  (`create/beam_scale.py`) is **not** photometry-optimal. Do **not**
  equal-weight Dec-probe Maj means or fit BPA from source PA. Detect loads
  `OUTPUT_DIR/beam_scale.json` via `load_beam_scale` /
  `resolve_beam_scale_model`. PyBDSF fits an **image-plane** Gaussian (not
  deconvolved⊗beam);
  `Total_flux = Peak_flux × (Maj×Min)/(BMAJ×BMIN)`.
  `Total < Peak` means fitted FWHM < attached beam (`fix_to_beam` is off).
  Default HEALPix-tile detect is **residual-chained 3-tier** (pilot
  **Scheme C3** — do not confuse with same-map “Scheme B” below)
  (`tier_thresholds`, library default `DEFAULT_DETECT_TIER_THRESHOLDS` =
  `(9,11)→(5,7)→(2,3)`): pass 1 on the observed tile; passes 2–3 on
  **obs − background − model** with **no** negative clip; catalogs combine
  via `merge_shallow_then_deep` (keep all earlier rows; append only
  beam-unmatched new rows). Length-2
  `tier_thresholds=((9,11),(2,3))` (pilot **Scheme C**) is supported but
  not the default. Shared non-threshold PyBDSF kwargs stay in `bdsf_kw`;
  per-tier `thresh_isl`/`thresh_pix` override. Rows carry `detect_stage` =
  1-based tier that first introduced them. Single-tier:
  `tier_thresholds=((2, 3),)`. Former `tier2_bdsf_kw` +
  `fuse_gaul_m_with_tier2_s` are **not** used on this path (fuse helper
  remains in the library for harnesses only). Notebook Stage-3 residual
  append (`ENABLE_RESIDUAL_STAGE3`) is **removed** — inter-tier residuals
  replace it; `write_residual_healpix_fits` remains for QA maps (detect
  does not persist inter-tier residual maps).
  **Cross-tile** overlap duplicates collapse via `merge_tile_metacatalog`
  (requires finite `tile_ipix`; brightest flux; `n_lst_contributions=1`).
  Same-tile beam neighbors — including `S_Code=M` island siblings — remain
  separate rows. Transitive hub chaining through a third tile (`A—X—B`) is
  accepted deferred debt. Output is LST-merged-shaped Parquets for
  `build_global_metacatalog`. Optional **cross-band forced fill**
  (`create/crossband_forced_fill.py`): neighbor-seeded forced Peak+Total on
  HEALPix cutouts — gap **insert** (reverse-confused / missing near-position
  detect) and phot-dip **replace** (unconfused Peak step). Not inside
  multi-tier merge. Lives in **`metacatalog_reliability.ipynb`**
  (`ENABLE_CROSSBAND_FORCED_FILL`, default off): updates `metacatalog_lst_*`
  (raw Peak/Total only), re-applies stored `PHOTOMETRY` when present, re-fuses,
  then quality flags. Detect notebooks: after tile-merged LST write, optional
  `CALIBRATE_FEATHER_PHOTOMETRY` (FEATHER3 companions required) then fuse;
  fusion raises on mixed or stale `*_cal`. Optional **prebuilt maps**
  (`USE_PREBUILT_HEALPIX`): discover `HEALPIX_ROOT/{band}/I/healpix/` via
  `create.healpix_prebuilt` (infer bands from `*MHz` dirs; prefer `ssub-rst8`
  when the jybeam glob matches twice), RING→NESTED + finite WEIGHT, rewrite
  canonical MAP+WEIGHT under `OUTPUT_DIR`; beam / restfreq from mosaic Primary
  (`beam_and_restfreq_from_healpix_fits`; `FITS_ROOT` unused in this mode).
  FEATHER3 companions via `companion_maps_for_jybeam` (strict: pbmap, psfmap,
  pkcorr in the same variant; missing → error).
  **Background + rms boxes:** PyBDSF fits Gaussians to `image − mean`; the
  coadd zero level is negative (≈ −0.04 Jy/beam), so `obs − model` alone
  reads as ~2× oversubtraction. Pass `background_out=` to
  `detect_sources_on_healpix_tiles` (tier-1 `mean_arr` via
  `run_pybdsf_on_hdu(return_background=True)` → `sample_tile_onto_healpix`)
  and write `healpix_background_path(...)`; residuals are
  **obs − background − model** (`residual_tile_from_catalog` /
  `build_residual_healpix_map(background=)`,
  `write_residual_healpix_fits(background_path=)`, reliability
  `residual_bkgsub` HiPS). `rms_box` must be **< min(tile shape)/4**
  (≈146 px at nside 2048 / `nside_tile=4`) or PyBDSF silently uses a
  constant rms+mean — the old `(256,64)` did this on every tile and caused
  sky-clustered bad fits near bright sources. Notebook: `rms_box=(120,30)`,
  `rms_box_bright=(40,10)`, `mean_map="map"` (all tiers inherit). →
  `.agents/experiment-pybdsf-background-rms-box.md`
  Coadd elevation blanking may be circular
  (`min_elevation`) or elliptical (`min_elevation_ns` / `min_elevation_ew`;
  notebook default 22.76° N/S ≈ Dec≥−30° at OVRO meridian, 55° E/W). Image HEALPix FITS (`write_healpix_fits` MAP+WEIGHT) is an
  **imaging** product — distinct from catalog→HiPS (`write_healpix_hips`).
- Prefer `RA---CAR`/`DEC--CAR` if detecting on a CAR mosaic.
  `GLON-CAR`/`GLAT-CAR` still write columns named `RA`/`DEC` but the numbers
  are Galactic.
- After `prepare_hdu`, `detect_sources` blanks pixels below
  `min_elevation_deg` (default **10°**, `None` to disable) to **NaN** via
  `blank_below_elevation` — same CRVAL-as-zenith model as lwa-healpix coadd
  (circular cut only on this detect path). Do not zero-fill. Valid for native hourly SIN; **wrong** when `CRVAL` is
  not zenith (NCP mosaic, reprojected CAR/HEALPix tiles). Mosaic / HEALPix-tile
  detect blanks in `coadd_fits` and calls `run_pybdsf_on_hdu` directly (skips
  this path).
- Missing hours are skipped, not filled. Merge does not require 24 hours.

`GAUL_COLUMNS` kept from PyBDSF: positions, fluxes, shapes, `Resid_Isl_rms`,
`Resid_Isl_mean`. `S_Code` is a string classification (`S`/`C`/`M`), not a
numeric residual. Per-image identity columns `Source_id` and `Isl_id` are kept
(`GAUL_ID_COLUMNS`) for rematch / 2-tier detect fusion. Former GAUL columns
(`E_RA`, `E_DEC`, shape errors, `Gaus_id`) are in `DROPPED_GAUL_COLUMNS` and
are stripped on rewrite.

---

## Association and merge (the hard invariants)

**“Cluster” almost always means beam-sized sky association**, not ML clustering.

The universal match scale is `sep ≤ max(BMAJ_i, BMAJ_j)` via
`associate_catalogs` (Astropy `search_around_sky`). There is **no project-wide
fixed arcsecond radius**. Matching uses **`BMAJ` only** (`BMIN` unused).
Non-finite RA/DEC are skipped; non-finite `BMAJ` is treated as `0.0`.

Always reuse `associate_catalogs` / `associate_band_into_metacatalog`. Do not
invent a second matcher for VLSSR, rematch, reliability seeding, or survey
attach.

### Three graphs, failure modes

| Step | Graph | Effect |
| ---- | ----- | ------ |
| LST merge (`merge_lst_metacatalog` / `_cluster_by_sky_position`) | Transitive **union-find** of all hours pooled together | A–B and B–C ⇒ one cluster even if A–C exceeds the beam (**over-merge**). Well-separated detections stay split (**over-split** persists as multiple `meta_id`s). |
| Tile merge (`merge_tile_metacatalog`) | Same beam union-find, but **no direct edges** between equal `tile_ipix` | Cross-tile overlap duplicates collapse (brightest flux). Same-tile multi-Gaussians stay separate. Hub chaining via a third tile remains possible (deferred). |
| Band fusion (`build_global_metacatalog`) | **Bipartite** attach onto existing base rows | Does **not** merge base rows. `n_assoc_{band}` = forward hits on this row; `n_confused_{band}` = how many meta rows claim the stored band source (reverse). `CONFUSED_ASSOC` uses `n_confused_* > 1`. The **seed** band also gets `n_assoc_{seed}=1` / `n_confused_{seed}=1` (one meta row per seed detection). Missing seed `n_confused_*` makes `unconfused_only` SED fits drop that channel. |

- Optional `transit_window_hr` on `merge_lst_metacatalog` drops detections
  **before** clustering unless `lst_hour` is within that many hours of transit
  (`RA / 15`, circular on 24 h, inclusive). `None` (default) keeps every
  detection. Subband notebook: `TRANSIT_WINDOW`. Changing it requires an LST
  re-merge (`REUSE_CACHED_CATALOGS` is path existence only).
- Pool all hours, then cluster. Do not sequential-match hour N onto hour 0.
- `normalize_ra_columns` before clustering — PyBDSF negative longitudes split
  clusters across the RA wrap.
- Intra-band only inside `_cluster_by_sky_position`.
- Output sorted by `Peak_flux` descending.

### What a merged row actually stores

The representative row is **not** a cluster aggregate. Positions, fluxes, and
`Resid_Isl_*` come from the chosen member. Cluster summaries at merge time:

- `n_lst_contributions` — unique LST **images** in the cluster (`len` of
  unique `lst_hour` labels). Same-hour Gaussians still cluster, but they
  count as one contribution. After band/subband fusion this is the **sum** of
  those per-band counts on the merged `meta_id`.
- `lst_hours` — sorted unique hours
- `representative_lst`
- `Peak_flux_std` (`ddof=1`; NaN if <2 finite)
- `cluster_jitter_rms_deg` — RMS of member–centroid great-circle offsets

Membership is **not persisted**. Recover with `rematch_meta_source` /
`associate_catalogs`. Durable detection key is
`(band, lst_hour, Source_id)` (+ `source_file` when present). `Source_id`
alone is not globally unique (per PyBDSF run / tile). Older rewritten trees
may lack `Source_id` / `Isl_id` until re-detect or a column rewrite that
keeps them.

`validate_metacatalog` / `validate_sources_catalog` are **schema** checks, not
scientific validation.

Required fusion columns: `RA`, `DEC`, `Peak_flux`, `origin_band`,
`bands_present`. Subband required set adds `astrometry_band` and has **no**
top-level `Peak_flux`.

---

## Pick rules (do not mix these up)

| Situation | Rule | Notes |
| --------- | ---- | ----- |
| LST representative | **Highest elevation** at cluster-median RA/DEC | Zenith at `RA = LST × 15°`, `Dec = OVRO_LATITUDE_DEG` (37.239777). Merged `Peak_flux` can be the **faintest** member. Tests lock this. |
| Band-fusion multi-match at **build** time | **Highest elevation** (`representative="elevation"`) | `n_assoc_*` still counts **all** forward hits; `n_confused_*` counts meta rows sharing the chosen band source. |
| LST cluster-center **nudge during clustering** | **Median flux** (`_pick_median_flux_row`) | Only this use. Not a seeder. |
| Survey photometric attach | **Best positional PUMA \(P(H\mid D)\)** (`ranking="puma"`, default thresh 0.8); opt-out `ranking="peak_flux"` | Writes `puma_p_{survey}`; `n_assoc_*` still counts all beam hits. NVSS `Peak_intensity` normalized first. |
| Rematch among beam neighbors | **Seeded `Peak_flux`, then sky separation** | Elevation at rematch recovered the wrong source in confused beams (`meta_id` 17776). |

Elevation is an **LST / LWA** concept. External surveys have no `lst_hour`.

---

## RGB vs subband vs survey columns

Wide layout: `{field}_{band}`, `origin_band`, comma-separated `bands_present`,
`n_assoc_{band}`, `n_confused_{band}`. Missing measurements are `NaN`. RGB schema is the typed core;
MHz extras persist via `include_extras=True`.

**`bands_present` is not a flux-validity mask.** A band can be listed while
`{flux}_{band}` is `NaN`. Modeling and SED work must require **positive finite**
flux per channel. On FEATHER3 trees prefer `Peak_flux_cal_*` /
`Total_flux_cal_*` (spectral `flux_scale="auto"|"calibrated"`); raw
`Peak_flux_*` / `Total_flux_*` remain the apparent map measurements used by
painters, residuals, forced fill, and rematch.

| Product | Flux layout | Spectral | Astrometry |
| ------- | ----------- | -------- | ---------- |
| RGB metacatalog | Top-level flux from `origin_band` + `{field}_{Blue,Green,Red}` (+ optional `*_cal`) | Merge-time two-point `alpha_RG` / `alpha_GB` on **Total_flux** (apparent; cal path deferred) | LWA `RA`/`DEC`; `BMAJ_match` grows with attached LWA bands |
| MHz subband | No top-level flux; `Peak_flux_{18MHz…82MHz}` (15×); FEATHER3 also `Peak_flux_cal_*` / `Total_flux_cal_*` | Post-hoc Taylor `spec_model_*` at ν₀ = **55 MHz** on `*_cal` when present | `astrometry_band`; no merge-time `alpha_*` |
| Radio attach | `Peak_flux_{VLASS,NVSS,VLSSR}` on **existing LWA rows** | Not in default spectral `bands` | LWA astrometry **frozen**; `BMAJ_match` not updated |

Two-point `alpha = log(S_a/S_b) / log(ν_a/ν_b)` is a 1-term log-power-law
between two frequencies, **not** a multi-point SED. `a₁` from the Taylor fit is
the spectral index **at ν₀**, not the mean across the bandpass.

Blue ≈ 74 MHz (`BAND_FREQ_HZ["Blue"]` ≈ 73.96 MHz) — natural VLSSR comparison
band. Target rows with `"Blue" in bands_present` (`select_blue_associated_rows`),
not `origin_band == "Blue"` only.

---

## Survey attach and cross-match QA

External catalogs live under `REFERENCE_CATALOGS_DIR = Path("/fast/claw/catalogs")`
(machine-specific; tests must not depend on it).

| Survey | Freq | Beam | Default path |
| ------ | ---- | ---- | ------------ |
| VLSSR | 74 MHz | circular 80″ | `vlssr_radecpeak.txt` |
| NVSS | 1.4 GHz | 45″ | `nvss/nvss_vizier.parquet` |
| RACS mid | 1367.5 MHz | fixed 25″ | `racs/racs_mid_25arcsec_sources.parquet` (Dec ≤ +30°) |
| RACS low2 | 887.5 MHz | ~14.2″ | `racs/racs_low2_sources.parquet` |
| RACS high | 1655.5 MHz | ~11.8″ | `racs/racs_high_sources.parquet` |
| VLASS | ~3 GHz | 2.5″ | CIRADA QL component CSV |
| LoDeSS | 15–30 MHz (ν₀≈23 MHz) | ~45″ | `LoDeSS_MFS-I-image-pb.pybdsf.gaul.fits` |
| RFC 2026c | VLBI (S–K) | mas | `rfc_2026c_cat.txt` (+ `rfc_2026c_cross_match.txt` NED `type`) |
| ATNF | pulsars | timing (~1″) | `psrcat/psrcat.db` (`download_atnf_catalog()`) |
| GLEAM EG | 72–231 MHz (20×) | ~2′ | `GLEAM_EGC_v2.fits` (CDS VIII/100; Dec≤+30°) |
| eRASS:3 | X-ray | `POS_ERR` (~1–12″) | `eRASSc3_Main_LS10_Public_*.fits` |
| NED-LVS | hosts | position+diameter | `NEDLVS_current.fits` |
| MilliQUAS | optical AGN | fixed 1″ | `milliquas.dat` (FITS) |
| DES redMaPPer | optical clusters | angular `R_λ` (~3′) | `redmapper/redmapper_y1a1_public_v6.4_catalog.fits` |
| MCXC | X-ray clusters (names) | fixed 3′ | `mcxc/mcxc.dat` (Piffaretti+2011; `ref_id` = Abell/MKW/…) |

**Match radii.** Radio, X-ray, and optical QA matchers share
`CrossmatchRadiusSpec` (`lwa_radius` / `reference_radius`) and
`associate_catalogs` (`sep ≤ max(r_i, r_j)`). Modes: `beam`, `localization`
(prefers `match_sigma_deg` → `match_source` survey default → `E_RA`/`E_DEC` →
jitter), `fixed`. NED-LVS defaults to Nσ localization × fixed NED catalog σ,
then floors the reference `BMAJ` at `diam_scale * Diam_arcsec`
(`NedlvsMatchConfig.diam_scale`; only NED-LVS keeps this floor). MilliQUAS
library default remains LWA beam × fixed 1″; `optical_crossmatch.ipynb` runs
both catalogs on **radio-adopted rows only** (`match_source != "LWA"`,
`optical_meta`, `OPTICAL_ADOPTED_ONLY`) with `OPTICAL_LWA_RADIUS` = fixed 15″
(`CrossmatchRadiusSpec(mode="fixed")`, no `BMAJ_precise` floor). The old 50″-floor
gate on all rows had random-shift purity ≈0.27 NED-LVS / ≈0.57 MilliQuas; fixed
15″ gives ≈0.87 / ≈0.97 (3σ_adopt was tried and rejected: ≈0.91 / ≈0.99 but
~40% fewer MilliQuas matches; `.agents/experiment-optical-association-purity.md`).
RedMaPPer / UNVEIL still use the shared `LWA_MATCH_RADIUS`. Optical, X-ray, and
TeV matchers prefer `match_RA`/`match_DEC` via `resolve_match_coordinates` when
the spectral product carries them. Do not reintroduce a separate hypot-σ matcher.

**LWA-centric astrometry.** Top-level `RA`/`DEC` stay LWA; surveys do not rewrite
them. Optical / X-ray / TeV / cascade QA prefer cascaded `match_RA`/`match_DEC`
(+ `match_sigma_deg` in localization gates) when present
(`catalog_match_frame(..., prefer_match_coordinates=True)`); notebooks load
`metacatalog_spectral.parquet` via `USE_SPECTRAL_MATCH_POSITIONS` when available.

Photometric attach (`attach_radio_surveys_to_metacatalog` in
`analyze/survey_attach.py`):

- Order **VLSSR → NVSS → RACSmid → RACSlow2 → RACShigh → VLASS → LoDeSS**
  (PSF coarse → fine, then LoDeSS). Cascade bootstrap advances the same order
  **without** LoDeSS (`CASCADE_SURVEY_BANDS`); LoDeSS still attaches after the
  cascade using the final match frame.
- Flags: `append_unmatched=False`, `update_bmaj_match=False`,
  `representative="peak_flux"`, plus `base_bmaj` so later radii do not loosen.
- Output **row count equals input LWA row count**. Unmatched survey sources
  never become rows.
- Default ranking stores the **best positional PUMA** hit when
  `puma_p_{survey} >=` threshold (default 0.8 via `PumaBayesConfig`); always
  writes `puma_p_{survey}`. Opt out with `ranking="peak_flux"` (brightest
  Total/Peak). `n_assoc_{survey}` counts all beam-gate hits and is **not** the
  photometric accept gate — use finite flux or `puma_p_*`.
- `n_confused_{survey}` counts how many LWA meta rows claim that stored survey source
  (0 when PUMA rejects).
- Radio associations (`association_rows_from_survey_attach`) prefer the
  `puma_p_*` gate when the column exists; legacy tables fall back to
  `n_assoc==1`.
- Optical / X-ray notebooks (`optical_crossmatch.ipynb`,
  `xray_crossmatch.ipynb`) pass `ranking="puma"` into
  `association_rows_from_match` (`ASSOCIATION_RANKING` / `PUMA_PROB_THRESH`);
  library default remains `ranking="unique"` (`n_* == 1`).
- **Never** `append_unmatched=True` for VLASS/NVSS (component tables would
  dominate).
- **Never** `astrometry_from_highest_frequency` for this attach (VLASS
  components are not LWA centroids).
- RACS load/match/download lives in `analyze/racs.py` (`load_racs_catalog`,
  `match_catalog_to_racs`; CLI `python -m lwa_catalog.analyze.racs download
  --out /fast/claw/catalogs/racs`). Mid uses the **25″** auxiliary source list
  (Dec ≤ +30°); prefer `Dec_corr`; drop `Flag == 2`. Lazy-exported from
  `analyze` so the CLI is not pre-imported.
- LoDeSS load/match lives in `analyze/lodess.py` (`load_lodess_catalog`,
  `match_catalog_to_lodess`); notebook QA compares to LWA **23 MHz**.
- RFC load/match lives in `analyze/rfc.py` (`load_rfc_catalog`,
  `match_catalog_to_rfc`); mas VLBI positions + NED `type` from the companion
  cross-match table. QA + associations in `radio_crossmatch.ipynb`. Unique
  matches → `metacatalog_associations.parquet` via
  `association_rows_from_match` / `ASSOCIATION_SPEC_RFC` (`class_native` =
  NED `type`; blank → harmonized `unknown`). **Not** a photometric SED attach
  band. Radio-survey associations (VLSSR/NVSS/RACS/VLASS/LoDeSS/GLEAM) are
  domain evidence only — `class_harmonized` is empty, not `radio`.
- GLEAM load/match/attach lives in `analyze/gleam.py` (`load_gleam_catalog`,
  `match_catalog_to_gleam`, `attach_gleam_to_metacatalog`): Dec≤+30°
  footprint; match once then copy all 20 narrowband
  `Peak_flux_GLEAMnn` / `Total_flux_GLEAMnn` (+ errors); associations via
  `association_rows_from_survey_attach(..., "GLEAM")`. Download CDS
  `GLEAM_EGC_v2.fits` once (China-VO mirror if Strasbourg fails).
- eRASS:3 load/match lives in `analyze/erass3.py`; notebook
  `xray_crossmatch.ipynb`. Footprint cut is **Galactic**
  `l ∈ [180°, 360°)` (western Gal sky), not RA-west. Match radius uses
  `POS_ERR` localization. Unique matches go to
  `metacatalog_associations.parquet` (in-memory attach remains for local QA).

Match-direction diagnostics (VLSSR QA, reusable):

- `associate_catalogs(meta, vlssr)` — completeness / many VLSSR per meta
  (**expected**: LWA beam ≫ 80″).
- `associate_catalogs(vlssr, meta)` — many meta per VLSSR (**over-split**).

QA is report-only: do not write-side filter the parent catalog from VLSSR /
Mahalanobis / Fit-quality notebooks. Reliability ``quality_flag`` on
``metacatalog.parquet`` (plus optional subset Parquets) is the first-class product.

---

## Reliability, quality flags, fit QA

Three related but **not interchangeable** layers:

1. **Notebook Fit quality** (`ovro_lwa_metacatalog.ipynb`, helpers local):
   within-band **top 1%** `Resid_Isl_rms` ∪ `|Resid_Isl_mean|`; unphysical
   `sigma = (Total−Peak)/hypot(E) < -3`; 1°×1° `histogram2d` density. Operates
   on **`lst_merged`**, not fusion. Missing errors ⇒ not flagged.
2. **Library reliability** (`analyze/reliability.py`): absolute residual cuts
   (default **1.0 Jy/beam** RMS and |mean|); soft-exclude `cleaned` vs
   hard-include `gold`; contract **`gold ⊆ cleaned`**. Soft: missing evidence
   **keeps** the row. Hard: statistic must be calculable and pass.
   `filter_metacatalog_reliability()` builds flags once and returns both tiers
   (avoids double rematch I/O).
3. **`quality_flag` bitmask** (`SourceQualityFlag`): 0 = check passed, 1 =
   concern. `quality_flag == 0` means every implemented check passed. Bits
   0–19 are defined (through `RESID_LEFTOVER`: fusion/`resid_leftover` from
   stage-3 residual leftover under a primary; `COMPLEX_RESID` bit 18 =
   `SCODE_COMPLEX` and seed `Resid_Isl_rms > complex_resid_rms_thresh_jy`,
   default 0.3 Jy/beam; `BAND_POSITION_INCONSISTENT` is max pairwise
   band–band position sep > 1 × BMAJ_match among bands with `n_confused_*`
   not `> 1`; rematches LST catalogs when `RA_{band}`/`DEC_{band}` are
   absent, as on subband fusion). `CONFUSED_ASSOC` is `n_confused_* > 1`
   (reverse: many meta rows claim one attached-band source), not forward
   `n_assoc_* > 1`. Bits 20–31 reserved. Written onto `metacatalog.parquet`
   (optional `metacatalog_quality_flags.parquet` keeps per-bit booleans).

Do not conflate **percentile QA** (Fit quality, Mahalanobis) with **absolute
library cuts** (reliability E3 / `RESID_ABS_FAIL`).

Residual / unphysical / jitter gates evaluate the **origin-band seed LST row**,
not an aggregate over cluster members. Residuals on the global metacatalog are
that representative detection (schema now includes `Resid_Isl_*` /
`cluster_jitter_rms_deg` / `S_Code` — older research saying “residuals stop at
LST-merged” is stale).

Multi-image (`passes_multi_image`): `n_lst_contributions ≥ 2` **or** ≥2 bands
in `bands_present` with `n_assoc_* == 1`. Confused bands do not count.
On a fused subband row, `n_lst_contributions` is already the sum across
merged subbands, so a source seen once in two subbands has count 2.

Unique-assoc default: **on for gold, off for cleaned**.

HiPS maps: `metacatalog_to_healpix(profile="gaussian")` paints elliptical
Gaussians in **Jy/beam** (`Peak_flux` amplitude, `Maj`/`Min` FWHM deg, `PA`
N→E). Reliability / residual writers set that amplitude from
`Total_flux * (BMAJ * BMIN) / (Maj * Min)` via
`catalog_with_peak_from_total_flux` (not raw catalog `Peak_flux`).
`profile="point"` is single-pixel deposits. **Map sum is not Σ Peak_flux.**
Then `write_healpix_hips` / `metacatalog_to_hips`. There is no
`write_healpix_fits`. For band-matched residual HiPS (observed
`healpix_{band}` − model), do **not** paint fused subband rows with top-level
shape from `astrometry_band`. Use
`lst_merged_catalog_for_healpix(core_clean, band=..., layout=...)` to rematch
unique LST-merged Gaussians for that band (seeded `Peak_flux` pick; confused
duplicates collapsed; Total→Jy/beam peak when `Total_flux` is present), then
paint those rows.

---

## Spectral modeling

`analyze/spectral.py`, notebook `metacatalog_spectral_modeling.ipynb`.

- Model: `ln S(ν) = Σ a_j [ln(ν/ν₀)]^j`, ν₀ = `SUBBAND_REF_FREQ_MHZ = 55.0`.
- Default `flux_kind="total"`; `peak` supported. Weights `σ_lnS = E_S/S`;
  missing errors → equal weights.
- **`flux_scale`** (`"auto"` | `"calibrated"` | `"apparent"`, default
  `"auto"`): chosen once per table via `resolve_flux_scale`. Calibrated mode
  reads LWA `{prefix}_cal_{band}` for every LWA band that has a raw column
  (partial calibration raises); surveys keep their own columns. Apparent mode
  uses raw `{prefix}_{band}`. Do **not** mix scales per band.
- Default `SpectralFitConfig.unconfused_only=True` (`FIT_UNCONFUSED_ONLY` in
  the notebook): per row, gather only bands with `n_confused_{band} == 1`
  (unique reverse claim). Set False to fit all positive finite fluxes.
- Model selection is **reduced-χ² parsimony tie-break, then BIC** — not
  BIC-only (BIC-only over-fit noise-free power laws to 4-term models).
- Columns: `spec_model_n_terms`, `spec_model_bic`, `spec_model_chi2_red`,
  `spec_model_n_flux`, `spec_model_nu0_mhz`, `spec_model_a0`…`a3`.
- 0 valid fluxes → all NaN, `n_flux=0`; 1 valid → 1-term, `a0 = ln(S)`.
- v1 is a Python row loop. Prefers existing `metacatalog_spectral.parquet` from
  optional radio crossmatch (fits LWA + survey fluxes when present); otherwise
  quality-filters fusion and creates the file. Writes by default
  (`WRITE_OUTPUT=True`). Notebook sets `FLUX_SCALE = "auto"`.
- Do not put VLASS/NVSS/VLSSR into default `bands` unless those columns exist.

---

## Feature-space outliers (Mahalanobis)

Chose **Option B** (classical numpy Mahalanobis), not DBSCAN/HDBSCAN/K-Means/GMM
and not sklearn MCD.

- Module: `analyze/anomaly.py` — `mahalanobis_outlier_scores`,
  `DEFAULT_MAHALANOBIS_COLUMNS`, `resolve_mahalanobis_columns`.
- Score `browser._df` after quality mask and `RADIO_QA_FILTER`. Independent
  MultiChoice (not `display_columns`). Explicit **Run**; **no auto-rerun** on
  filter Apply/Clear.
- Complete-case default (`incomplete="drop"`). Optional `impute_median` still
  fits/thresholds on complete cases. Rows with all selected features missing
  stay unscored.
- d² uses `np.linalg.pinv`. Outlier iff `d2 >=` percentile threshold
  (default 99). Do not write scores into Parquet or fold into `quality_flag`.
- Do not cluster unscaled mixed units or treat raw `RA`/`DEC` as Euclidean.
  `origin_band` factorize codes impose an arbitrary metric.

UI lives at the bottom of `metacatalog_query.ipynb` (and
`notebooks/anomaly_detection.ipynb` exists as a later notebook).

---

## Visualization

- Mix-and-match: **Catalog dropdown and HiPS dropdown are independent.** Do not
  sync catalog to HiPS survey.
- Shared HiPS / view helpers live in `lwa_catalog.viz` (`preferred_hips_survey`,
  `fetch_catalog_hips_surveys`, `restore_aladin_view`, `nearest_sources`).
- ipyaladin 0.8: one base `survey` + one `overlay_survey`. **Cannot stack
  NVSS+VLASS rasters.** Radio QA toggles **one** of LWA / VLSSR / NVSS / VLASS.
- Vector overlays (ellipses + markers) can be multi-catalog. LWA uses
  `Maj`/`Min`/`PA`; external surveys use circular `VLSSR_BMAJ_DEG` /
  `NVSS_BMAJ_DEG` / `VLASS_BMAJ_DEG` via `catalog_with_survey_beam`.
  eRASS:3 overlays map `POS_ERR` (arcsec) → circular `Maj`/`Min` in the
  notebook (`catalog_with_erass3_pos_err` in `xray_crossmatch.ipynb`).
- LWA band palette (`BAND_OVERLAY_COLORS`) is for LWA bands only. External
  surveys pass `overlay_catalog_by_band(..., color=)`.
- FOV filter then cap (default ~500). Overlay names `catalog_Red`, etc.;
  rematch prefixes `trace_lst`, `trace_src`. `replace=True` removes before
  re-add. **Hybrid markers** (`overlay_catalog_by_band`): screen-pixel
  crosses always (visible at every FOV); sky ellipses only when
  ``Maj ≥ DEFAULT_MIN_ELLIPSE_FOV_FRAC × FOV`` (default 1%,
  `ellipse_visible_at_fov`). Pure sky-angular ellipses made tiny beams
  (eRASS `POS_ERR` ~1–12″) invisible until deep zoom while LWA beams
  (arcminutes) appeared early — do not revert to ellipse-only. PA is N→E.
- Cross markers come from ipyaladin `add_table`. ipyaladin hardwires
  `onClick: "showTable"`: a **click** opens Aladin Lite’s measurement
  panel with the uploaded VOTable columns (we pass `RA`/`DEC`/
  `Peak_flux`/`meta_id`/`origin_band`/`band` when present). Hover only
  recolors (`hoverColor`); the panel vanishing quickly is usually an
  overlay redraw (`DebouncedAladinViewRefresh` remove+re-add). Region
  ellipses (`add_graphic_overlay_from_region`) do **not** get this panel.
- eRASS catalog circles ≠ eRASS1 RGB Rate HiPS: Main+LS10 sources often
  have no obvious blob on the rate map. Sky QA may filter overlay rows by
  `DET_LIKE` (notebook default ≥100) so only brighter detections clutter
  the view.
- Browser fetches HiPS tiles (kernel does not). URLs must be reachable from
  the user’s browser (SSH tunnels). Local `/fast/claw` HiPS are LWA-only;
  VLSSR/NVSS/VLASS use public CDS/NRAO URLs (`survey_hips_url`); eRASS
  uses `survey_hips_url("eRASS3")` / CDS eROSITA HiPS.
- Sky wiring stays in notebooks (`CatalogBrowser` config + instantiate,
  `RadioCrossmatchSkyQA`); the reusable `CatalogBrowser` class lives in
  `lwa_catalog.viz.browser`. Other helpers live in `lwa_catalog.viz` (HiPS
  preference / fetch, FOV restore, nearest-source match, overlays). Pan/zoom
  uses `DebouncedAladinViewRefresh`. Construct Aladin via `make_aladin`
  (`inertia=False`, `show_status_bar=False`, `hips_list=[]`) — Aladin
  Lite's default mouse-release coast keeps updating `_target`/`_fov` and
  looks like runaway spinning after a drag; the status bar blinks
  `P/DSS2/color loading…` even when LWA is the base survey.
  Explicit **Load sky view** / **Run**.
  The `meta_id` field sits above the sky widget; **Load sky view** selects that
  id and recenters. Sky clicks highlight with gold (`SELECTION_OVERLAY_COLOR`
  cross + thick ellipse) and a selection-status line; overlay selection follows
  the picked `meta_id`, not only the Tabulator row. **Plot spectrum** / **Load
  trace** below operate on the current `meta_id`.

---

## Notebooks

Thin cells over library APIs. Config cell sets `CATALOG_DIR` / `CatalogLayout`.
Pandas filters in config (`RADIO_QA_FILTER`), not expression-eval UIs. List new
notebooks in `notebooks/README.md` (that file currently lags: it omits
`anomaly_detection.ipynb` and `metacatalog_association_qc_summary.ipynb`).

| Notebook | Role |
| -------- | ---- |
| `ovro_lwa_metacatalog.ipynb` | RGB detect → LST merge → fusion; Fit quality section |
| `ovro_lwa_metacatalog_subband.ipynb` | Same on 15 MHz subbands |
| `ovro_lwa_mosaic_detect.ipynb` | Coadd experiment vs LST-merged catalog |
| `ovro_lwa_healpix_tile_detect.ipynb` | HEALPix → nested TAN tiles → residual-chained 3-tier PyBDSF (C3); hourly `coadd_fits` or `USE_PREBUILT_HEALPIX` mosaic `*MHz/I/healpix/` (prefer `ssub-rst8`) rewritten as MAP+WEIGHT under `OUTPUT_DIR` with Primary beam/`RESTFRQ`; `(α,κ)` from `beam_scale.json` / `BEAM_SCALE`; BPA=90°; FEATHER3 `CALIBRATE_FEATHER_PHOTOMETRY` → `*_cal` + `PHOTOMETRY`; `merge_tile_metacatalog` → band fusion (forced fill is in reliability) |
| `beam_alpha_kappa_estimate.ipynb` | FEATHER3 photometry validation (Ω_fit/Ω_eff vs joint `k`, Total_cal/Peak_cal, GLEAM/VLSSR ratios); optional `(α, κ)` re-estimate for non-FEATHER trees (`RUN_ALPHA_KAPPA`) |
| `beam_alpha_kappa_probe.ipynb` | Fast size-only `(α, κ)` prior → `beam_scale.json` (association radius; not FEATHER3 photometry) |
| `beam_alpha_bootstrap.ipynb` | Scalar VLSSR + neighbor Total/Peak α → `beam_alpha_by_band.parquet` |
| `metacatalog_query.ipynb` | Browse, sky overlay, **band-merge source trace**, Mahalanobis |
| `metacatalog_reliability.ipynb` | `cleaned` / `gold` / `quality_flag` / HiPS + **band-merge** source trace; optional cross-band forced fill (`ENABLE_CROSSBAND_FORCED_FILL`) then re-apply `PHOTOMETRY` before flags |
| `metacatalog_vlssr_qa.ipynb` | Blue completeness, over-split, multiplicity |
| `metacatalog_spectral_modeling.ipynb` | Prefer radio spectral product or create it; Taylor SED (LWA ± surveys); `FLUX_SCALE="auto"` |
| `radio_crossmatch.ipynb` | Optional: quality-filter fusion, attach VLSSR/NVSS/RACS(mid/low2/high)/VLASS/LoDeSS/GLEAM → `metacatalog_spectral.parquet` + unique associations; PSF cascade VLSSR→NVSS→RACS→VLASS (LoDeSS attach-only); RFC position QA + NED-type classification associations; LWA flux QA uses `Total_flux_cal_*` when calibrated; RACS via `python -m lwa_catalog.analyze.racs download` |
| `optical_crossmatch.ipynb` | Prefer spectral `match_*`; NED-LVS + MilliQUAS + DES redMaPPer + UNVEIL → associations |
| `pulsar_crossmatch.ipynb` | ATNF Pulsar Catalogue → PUMA associations (`catalog=ATNF`, `class_harmonized=pulsar`); `download_atnf_catalog()` → `/fast/claw/catalogs/psrcat/psrcat.db` |
| `xray_crossmatch.ipynb` | Prefer spectral `match_*`; eRASS:3 / Freund / Xu / 2RXS / TeVCat → associations; in-memory class pie + sky QA |
| `metacatalog_classifications.ipynb` | Harmonize associations, flag conflicts, class pies / stacked bars |
| `galaxy_spectral_analysis.ipynb` | Read-only `class_harmonized == "galaxy"` study: stored-fit distribution, subband drop-outs / per-telescope residuals; all-source interactive α_high (HF LWA → VLASS/NVSS/RACS/GLEAM≥151) vs α_low plane coloured by harmonized class + SED; NED-LVS radio–SFR at **LWA 78 MHz** (host table cut to unique NEDLVS associations with sep ≤ 20″ and z ≤ 0.01 — unrestricted matches are ≈75% chance coincidences; unconfused measured `Total_flux_cal_78MHz`; all associations vs known dwarfs (M*<1e9), each vs Gürkan+18 at 150 MHz plus a Gürkan-slope (1.07) fit to the LWA points; §6a-ii predicted-detectable / nearby subsamples; §6a-iii reliable-selection L_78–SFR + L_78/SFR plots, no AGN filter) + SFG broken PL / mass, thermal-flattening α(78 MHz→GLEAM151), radio excess by α-plane quadrant (helpers local; writes nothing) |
| `cluster_spectral_analysis.ipynb` | `class_harmonized == "cluster"` scaffold: sample + flux cube; optional one-time MCXC common-name associations; interactive α_high vs α_low + SED (`alpha_sed_panel`, class filter defaults to galaxy cluster); no galaxy NED-LVS/SFR sections |
| `cluster-y-stacking.ipynb` | Report-only y-map stacking at **USS** (in-band `α_low` < −1.2) LWA sources: `analyze/ystack.py` (`YStackConfig`, `build_uss_table`, `select_stack_samples`, `fetch_cutouts`, `measure_apertures`, `stack_ystack`); DR6 y HiPS + Planck HFI aperture cILC; controls / random / PSZ2 positives; cutouts cached outside the catalog tree. PSZ2 (z ≤ 0.97) is a proximity flag only — z>2 AGN are flagged from MilliQuas z / RFC / UNVEIL; known clusters (PSZ2, ACT DR5 via `load_act_dr5`, harmonized `cluster` associations) are excluded symmetrically from USS / controls / nulls (`known_cluster`, `exclusion_sweep`) |
| `tevcat_analysis.ipynb` | Report-only relic-PWN search on the unique `TeVCat` associations (`analyze/tevcat_pwn.py`: `RelicPwnConfig`, `attach_tevcat_properties`, `tevcat_vhe_energy_flux`, `lwa_spectral_index`, `sum_xray_flux` / `combine_xray_fluxes`, `compute_flux_ratios`, `select_relic_pwn_candidates`): flat unconfused-LWA α ∈ [−0.3, −0.1], F_TeV (TeVCat `flux_crab` × H.E.S.S. Crab → 1–100 TeV erg flux; threshold >1 TeV ⇒ extrapolated), 78 MHz ν F_ν, soft X-ray flux summed in the LWA beam from eRASS:3 (Gal l≥180°) then 2RXS (Voges ECF), flux limits → lower-limit ratios; tiers F_TeV/F_X ≥10 / ≥100. TeVCat repeats `tevcat_name` (H.E.S.S. + LHAASO entries): resolve by position, not name. Soft point-source X-ray ≠ the 2–10 keV relic-PWN criterion — a ranking, not a calibrated cut. Galactic-plane confusion leaves few rows with a measurable α (subband5: 3 of 20 non-AGN rows; no candidates). **Part 2** (`analyze/equipartition.py`: `fit_powerlaw_cube`, `classify_alpha`, `spectral_break`, `source_distances`, `source_sizes_deg`, `equipartition_table`; `tevcat_type_group`): per-row `alpha_low` (LWA ≤85 MHz), `alpha_hf` (≥2 unconfused NVSS/RACS/VLASS points, lever ≥1.5), `alpha_bb` (all unconfused bands), `alpha_conn` (LWA 78 MHz model → first survey point), all referenced to 78 MHz so `spectral_break` can intersect them; `B_eq` = fixed-frequency-band (10 MHz–10 GHz) minimum-energy field `[6π(1+k)U_e B^{3/2}/φ]^{2/7}`, pitch-averaged emissivity (coefficient checked against the exact synchrotron kernel; Cas A-like input ≈0.3 mG), K-corrected `L_ν`, sphere volume. Size order: LWA deconvolved axes (`resolved`) → TeVCat extent as a **radius** assumption (`tevcat`) → fitted FWHM (`limit`, `B_eq` lower limit). Spectrum order: `alpha_bb` → `alpha_low` → assumed −0.7 on the reference flux (`alpha_src='assumed'`, never classified); α>0 gives no `B_eq`. Survey attach keeps only the brightest hit in the LWA beam, so extended sources get a survey flux that is too low and `alpha_hf`/`alpha_conn`/`alpha_bb` too steep (Tycho-like row: `alpha_hf`≈−7.7). **Part 3** (`analyze/gamma_overlay.py`: `GammaOverlayConfig`, `build_gamma_cutout`, `plot_radio_gamma_overlay`, `plot_gamma_panel`): LWA `healpix_{band}_nside*.fits` TAN stamp (apparent Jy/beam) in grey, CDS Fermi-LAT HiPS (`CDS/P/Fermi/5` 3–300 GeV, `hips2fits`; cached under `GAMMA_CACHE_DIR`) Gaussian-smoothed, contoured at median + kσ (MAD) of the cutout — levels are in σ because HiPS survey units are not physical. Contours go onto the radio axes via `ax.get_transform(gamma.wcs)`; matplotlib then autoscales with the gamma pixel grid, so the axes limits are reset to the radio image. TeVCat has no map: the TeV position/extent are markers only. A GeV peak is not the TeV source (3C 58: the Fermi peak is the pulsar PSR J0205+6449, 0.04° from the TeVCat position, 12σ); **Part 4** (sections 16–17; `analyze/gammastack.py`: `GammaStackConfig`, `build_alpha_table`, `select_gamma_stack_samples`, `fetch_fermi_map`, `stack_gamma`, `summarize_gamma_stack`): Fermi-LAT stack at **flat** (α > −0.3, `alpha_split`) sources of the whole spectral product, not just TeVCat rows. Default definition needs both `α_low` and `α_high` flat (26 sources on subband5), so `indices=("low",)` (2822) / `("high",)` (196) are sensitivity definitions. Controls: `steep` (α < split, strata-matched in \|b\| / Dec / 78 MHz-flux tertile, weights) and `random` blank sky (matched \|b\|/Dec); `shifted` (flat + 3–6°) is not footprint-re-cut and sits *below* random, so prefer steep/random. Gamma map = CDS Fermi HiPS Norder1 tiles → nested nside 1024 (`x = 511 − row, y = col`, interleaved; r≈0.99 vs `hips2fits`), survey units not physical, cached under `GAMMA_CACHE_DIR`. Excess = disc mean − annulus (1.5–2.4°) median; null z for mean **and** median (a few blazars carry the mean). Subband5: flat − steep consistent with 0 (`low`: +0.003 ± 0.002 at 3–300 GeV), flat − random 2–3σ — radio-source population effect, not index dependence. No 4FGL masking yet. **Part 5** (`analyze/hess_overlay.py`: `HgpsOverlayConfig`, `HgpsTargetConfig`, `fetch_hgps_products`, `load_hgps_catalog`, `load_hgps_map`, `build_hgps_cutout`, `hgps_lwa_stats`, `select_hgps_targets`, `hgps_peak_significance`, `annotate_hgps_sources`; reuses `GammaCutout` / `plot_radio_gamma_overlay`): public HGPS products (`mpi-hd.mpg.de/hfm/HESS/hgps/data`, released names `hgps_map_{flux,significance,…}_0.1deg_v1.fits.gz`, `hgps_catalog_v1.fits.gz`; cached under `HGPS_CACHE_DIR`). Galactic CAR 0.02° maps are bilinearly resampled onto an equatorial TAN grid centred on the source (so panels, annotations and separations share the radio frame), NaN-aware smoothed, contoured at **fractions of the smoothed peak** by default (`levels_mode="sigma"` = MAD multiples, a morphology aid, not significance; MAD σ of a mostly-zero cutout is useless for diffuse sources). Smoothing in the notebook is `clip(0.4·size, 0.1, 0.3)°`. LWA 78 MHz attached beam ≈ 7.9′×6.7′ (BPA 90°) vs HGPS PSF ≈ 0.08° + 0.1° correlation. Coverage: catalog to l≈58°, sensitivity 3–5× worse beyond l≈60°; Cygnus X is not covered (LHAASO has no public maps). `Size` is the Gaussian σ (shell radius for SNRs; NaN with `Size_UL` when unresolved); `Sqrt_TS` is NaN for literature SNR shells (W 28, G353.6-0.7, HESS J1912+101). Shortlist (`resolved`, √TS≥10, Dec≥−28°, LWA aperture peak ≥5 robust σ; subband5 78 MHz): J1837-069, J1804-216, J1841-055, J1809-193, J1834-087 (W41), J1908+063, J1843-033, J1800-240, W 28; J1825-137 (√TS 76) is TeV-bright but radio-faint at Dec −14° (apparent-flux PB attenuation). The aperture gate can pass unrelated radio sources (W 28, J1843-033). Do not rename cached files: `fetch_hgps_products` is path-existence cache **Part 5b** (section 20; `HgpsStripConfig`, `galactic_strip_header`, `radio_galactic_strip`, `build_hgps_strip`, `plot_hgps_strip`): LWA HEALPix is reprojected straight onto a Galactic CAR strip (`lwa_healpix.healpix_to_hdu` accepts any target header; 0.02° pixels = HGPS scale, longitude to the left) so the HGPS map needs only bilinear resampling and radio/TeV share one pixel grid; contours at fractions of the **strip's** smoothed peak (one bright source sets the scale; use `levels_mode="absolute"` for fixed levels). The LWA beam is drawn as a mean-FWHM circle (the BPA=90° equatorial orientation is not carried into Galactic). |
| `metacatalog_nedlvs_crossmatch.ipynb` | Legacy NED-LVS notebook name; prefer `optical_crossmatch.ipynb` |
| `target_samples.ipynb` | Class samples for the query browser |

Trace UI lives in **`metacatalog_query.ipynb`** (`CatalogBrowser`) and the
reliability HiPS viewer (`metacatalog_reliability.ipynb`: map click → nearest
`meta_id`, then **Load trace**). Both plot **per-band LST matches**: position
offsets vs fused RA/DEC, flux vs frequency, and TAN cutouts from
`healpix_{band}_nside*.fits` (`analyze.healpix_cutout`,
`plot_band_position_offsets`, `plot_band_flux_vs_frequency`). Per-hour
`source_matches` stay empty when `lst_hours` is blank. Do not put rematch
cells back into `ovro_lwa_metacatalog.ipynb`.

---

## Testing

- Synthetic DataFrames and `tmp_path` Parquet only. **No CI on `/fast/claw` or
  PyBDSF.**
- Reuse `_src()`-style row builders from `tests/test_merge.py`.
- Optional deps: `pytest.importorskip("healpy")`; viz tests mock Aladin.
- Notebooks are **manual integration**. Automated checks: pytest, ruff,
  `compile()` of helpers, JSON parse. Almost every implement summary left the
  real-tree Jupyter run unchecked — pytest is not a substitute.
- After import changes, operators must restart kernels.

Locked constructions worth preserving in tests: unphysical 3σ; gold ⊆ cleaned;
confused band does not buy multi-image; survey attach row-count and frozen
astrometry; rematch prefers seeded flux over a bright beam neighbor; spectral
power-law recovers `a1 ≈ α` with parsimony; Mahalanobis threshold equals
`np.percentile` of finite d².

---

## Never reintroduce

- Deprecated aliases, stub re-exports, or “keep old notebook imports working.”
- CSV or FITS **catalog table** writes; Arrow IPC / Feather / hive partitioning
  as primary storage; dual-read of CSV on the hot path.
- `write_healpix_fits` / HEALPix FITS as the map product.
- `resid_thresh_jy` (use dual `resid_rms_thresh_jy` / `resid_mean_thresh_jy`).
- Brightest-flux or median-flux as the **LST representative**.
- `_pick_median_flux_row` as band-association seeder.
- Elevation pick among **rematch** beam neighbors.
- `append_unmatched=True` or `astrometry_from_highest_frequency` for
  VLASS/NVSS/VLSSR attach.
- BIC-only nested Taylor selection; surveys in default spectral `bands`.
- A second sky matcher beside `associate_catalogs` (including NED-LVS
  `_associate_by_centroid_sigma` / hypot-σ gates — use `CrossmatchRadiusSpec`
  + `diam_scale` floor instead).
- Auto-rerunning Mahalanobis when filters change; writing those flags into
  `quality_flag`.
- Stacking NVSS+VLASS HiPS rasters via `overlay_survey`.
- LWA band colors on external-survey overlays.
- Leaving Aladin Lite `inertia=True` (default) on catalog sky widgets —
  mouse-release coast + `DebouncedAladinViewRefresh` looks like runaway spinning.
  Use `make_aladin` (`inertia=False`, `show_status_bar=False`,
  `hips_list=[]`).
- Ellipse-only catalog overlays (no always-on pixel crosses) — tiny
  `POS_ERR` / survey beams vanish at wide FOV.
- Folding eRASS / X-ray columns into `metacatalog_spectral.parquet`.
- Writing `metacatalog_xray.parquet` (or other per-survey wide class sidecars).
  Classification evidence belongs in `metacatalog_associations.parquet`
  (replace-by-`catalog`, unique-only); keep `metacatalog_spectral.parquet` as
  the sole special wide crossmatch product for SED.
- Silently switching healpix default back to point deposits.
- Treating `display_columns` as the Mahalanobis feature selector.
- Passing raw HEALPix maps or beamless coadds to PyBDSF (package via
  `healpix_to_hdu` + beam attach first). Catalog map products remain HiPS-only
  (`write_healpix_hips`); do not add HEALPix FITS for **catalog** paint maps.
  Imaging coadd HEALPix FITS (`lwa_healpix.write_healpix_fits`) is separate.
- Using `bands_present` as the SED mask, or two-point `alpha_*` as a Taylor SED.
- Persisting member ID lists into Parquet (rematch instead), unless a new plan
  explicitly replaces rematch.
- Residual-optimal `estimate_beam_scale` α as the production photometry /
  Total-flux SED default (59/78 MHz Total inflation).
- Overwriting PyBDSF `Peak_flux` / `Total_flux` (or tile/LST raw columns)
  with FEATHER3-calibrated values — keep additive `*_cal` only; raw stays
  the apparent map measurement for painters, residuals, forced fill, rematch.
- Painting residual / catalog HiPS with `*_cal` amplitudes onto apparent
  FEATHER3 maps (model and map would disagree).
- Fitting SEDs or survey flux QA on raw FEATHER3 `Peak_flux_*` /
  `Total_flux_*` when `*_cal` columns exist (`flux_scale="auto"` /
  `"calibrated"`; all LWA bands or none).
- Per-band / per-bin `k` fallbacks, optional missing `pkcorr`, or calibrating
  only a subset of LST bands in a tree (uniform joint `k(δ, ν)` or error).
- Treating `(α, κ)` / `BEAM_SCALE` as the FEATHER3 Total-flux photometry path
  (they set association radius; photometry is `PHOTOMETRY` + `*_cal`).
- Keeping hourly-header median `BPA` on HEALPix-tile detect (use **90°**).
- Fitting BPA from median source `PA`, or circularizing header beams before
  α/κ (keep header `BMAJ`/`BMIN` sizes; κ adds Maj stretch).
- Equal-weight Dec-probe means as the κ or α objective; fixed sky-wide
  `(α_maj, α_min)` without a Dec law when Maj-vs-Dec is the failure mode.
- Flat α=1.0 at **73 MHz** for Total-flux work when VLSSR is the reference —
  Total_73/Peak_VLSSR ≈1.74 (α=1.0) vs ≈1.21 (α=1.2); Peak is fine either
  way. Other bands may use other α; do not assume one global scale.
- Treating a drop in `UNPHYSICAL_FLUX` under α=1.0 as evidence Totals improved
  — that bit only flags Total ≪ Peak; α=1.0 Total inflation makes σ more
  positive.
- Equal-weight mean of Dec-stratified probe `Maj/BMAJ` as a size-match α
  (low-Dec tile overshoot → α≈1.7 while sky-wide median wants ~1.4).
- Flat α=1.7 (or α≥2) solely to force `Total/Peak≈1` without checking sky-wide
  `Maj/BMAJ` — overshoots the attached beam and under-resolves most sources.
- Treating `bands_present` / residual HiPS quality as proof that Total fluxes
  are SED-safe when `Maj/BMAJ` is far from 1.
- Treating raw header-median `BMAJ`/`BMIN` as the true image-plane restoring
  beam on HEALPix coadds without a smear correction (α or upstream header
  update).
- `rms_box` ≥ `min(tile_shape)/4` (old `(256,64)` on nside 2048 /
  `nside_tile=4`) — PyBDSF silently falls back to **constant** rms+mean and
  inert `rms_box_bright` / adaptive boxes; sky-clustered bad fits near bright
  sources follow. Keep boxes under ~146 px (`(120,30)` / `(40,10)` shipped).
- Residual maps as **obs − model** without subtracting PyBDSF `mean_arr` /
  `healpix_background_*` — coadd zero level is ≈ −0.04 Jy/beam, so the map
  reads as ~2× “oversubtraction” while model/(obs−bkg) ≈ 1.04–1.06.
- Sky-wide `atrous_do=True` to fix residual-map oversubtraction — pilot raised
  Σ model/Σ obs on every tile and inflated `frac_M` / runtime on clean sky
  (→ `experiment-atrous-78mhz-pilot.md`).
- Expanding `fuse_gaul_m_with_tier2_s` so tier-2 `S` also replaces `C`
  (`fuse_MC`) as a residual-HiPS fix — cuts `n_C` but **raises** model/obs
  (→ `experiment-tier2-fuse-replace-c.md`). Keep **M-only** fuse (legacy
  helper only; healpix detect path no longer calls it).
- Restoring `tier2_bdsf_kw` / same-map 2-tier fuse as the HEALPix-tile default
  (replaced by residual-chained `tier_thresholds` + `merge_shallow_then_deep`).
- Re-adding notebook `ENABLE_RESIDUAL_STAGE3` append into `metacatalog_lst_*`
  as a fourth detect pass (inter-tier residuals supersede it).
- Same-map multi-pass `(9,11)→(5,7)→(2,3)` on obs (+ Stage-3 append) as a
  production detect default or dropout/complex remedy (2026-11 pilot: worse
  than residual-chained C3).
- Clipping inter-tier residual negatives to 0 (residual-chained detect uses
  signed `obs − background − model`).

---

## Implementation lessons

- **When reality diverges from a plan, the code is the source of truth.**
  Recurring overrides: HiPS not FITS; Gaussian healpix; Panel trace in the query
  notebook; rematch flux-then-sep; χ²-then-BIC; `color=` for survey overlays.
  Stale “Key Changes” bullets in implement docs sometimes contradict later
  deviations.
- **Convenience wrappers that avoid double I/O are welcome**
  (`filter_metacatalog_reliability`). Dual public APIs for the same job are not.
- **Interactive QA must be explicit:** Mahalanobis `Run`, VLSSR
  `RUN_LST_MERGED_PASS = False`, spectral `WRITE_OUTPUT`, radio filter-then-load.
- **`analyze/cluster_spectral.py` is not re-exported from `analyze/__init__.py`** (it
  imports `viz`, which imports `analyze`). Modules that `analyze/__init__` loads
  (e.g. `tevcat_pwn.py`) must import it lazily inside functions, and tests must
  `import lwa_catalog.analyze` before `cluster_spectral`.
- **`EditNotebook` can leave the wrong cell language.** If a markdown cell
  becomes `code`, patch notebook JSON.
- Units that keep biting: `BMAJ` in **degrees**; VLSSR 80″; jitter in degrees;
  residuals **Jy/beam**; fluxes **Jy**; frequencies **Hz**.
  Catalog `BMAJ` is the **attached** restoring beam (α×header median), not a
  fit. Check `Maj/BMAJ` and `Total/Peak` together before trusting Total SEDs.
- **Panel `IntInput` (Bokeh Spinner) does not commit typed text until blur/Enter.**
  Spinner arrows update `value` immediately; type-then-click a nearby button often
  still sees the old Param and can overwrite the field. For `meta_id` in
  `CatalogBrowser`, use a `TextInput`, flush DOM→model with button `js_on_click`
  (`_COMMIT_META_ID_JS`), read via `_meta_id_from_input()`, and defer the Python
  handler one turn (`_run_after_input_sync`). Do not trust `self.meta_id` alone
  on button click.
- **Sky-angular size ≠ screen size.** Catalog ellipse overlays scale with FOV;
  pixel `add_table` crosses do not. Hybrid (cross always + FOV-gated ellipse)
  keeps multi-catalog markers comparable. Override floor via
  `min_ellipse_fov_frac` on `overlay_catalog_by_band`.
- **eRASS west means Galactic west.** Operators saying “western sky” for
  eRASS:3 Main mean `l ≥ 180°`, not `RA` west of the meridian.
- **Catalog markers vs HiPS rasters are different products.** Matching
  circles to an eRASS1 rate HiPS blob is often unfair (selection, epoch,
  DET_LIKE); filter overlays by detection likelihood when the map looks empty.

---

## Experiment conclusions (PSF / HEALPix detect, 2026-10)

Trail under `.agents/` (`research-*`, `plan-*`, `experiment-*`, `implement-*`
markdown + harness `experiment_*.py` / `run_*.py`). **Do not keep experiment
result Parquets/JSON** — numbers live in the markdown and in this section;
re-run a harness to regenerate tables. Older PSF pilots may lack a top-level
`.md`; conclusions below are authoritative.

### Restoring beam / α

- **LST coadd smear:** Hour-stack Maj widening vanishes under elliptical elev
  cuts (**22.76°/55°**); absolute `Maj/BMAJ≈1.29` even at N=1 (beam prior).
  Elev-strict coadd is necessary but **does not** unlock α≈1 with
  `Total/Peak≈1`. The N=1 gap means **header `BMAJ`/`BMIN` understate the
  effective image-plane PSF** (regrid / HEALPix / residual smear) — α is a
  detect-time correction for that mismatch, not a free photometry knob alone.
  → conclusions above (result tables not retained)
- **Restoring-beam α — three different losses:** Residual-optimal,
  size/photometry (`Maj/BMAJ≈1`, `Total/Peak≈1`), and “min α under phot
  gates” are **not interchangeable**. Residual-opt (shipped
  `estimate_beam_scale`) can land at α=1.0 on 59/78 MHz and **inflate
  Total/Peak** (~1.8) while map−GAUL residual looks best — Peak×Maj paint
  optimizes the wrong loss for Total SEDs. Size/phot on the probe grid
  preferred α≈1.5–1.7; α≤1.3 passed strict phot gates on **0/15** bands.
  → `experiment_healpix_alpha_near_one.py`,
  `experiment-beam-psf-overdecomp/all-subbands/summary.md`
- **Probe equal-weight trap:** Size/phot α≈1.7 matched the **mean of three
  Dec-stratified tile medians** of `Maj/BMAJ` (S, Peak≥1 Jy, |b|≥20°), not
  the sky-wide catalog median. Tile 189 (Dec~−18°) sits at Maj/BMAJ~1.2 and
  pulls α up; tiles 28/102 are ~0.74/0.87. Full-sky LST at fixed α=1.7 had
  med `Maj/BMAJ≈0.83` and `Total/Peak≈0.63` (attached beam too large).
  Implied sky-wide size-match α ≈ **1.4–1.5**. Same low-Dec overshoot that
  killed unconstrained Maj-median estimators — do not reintroduce via
  equal-weight probe averaging.
- **Dec gradient (five-tile shape check):** At fixed band, median
  `Maj/BMAJ` ≈ 0.9–1.1 at high Dec and **1.6–1.8** by Dec≈−20°…−30°
  (α=1.0, `S` Peak≥1); `Min/BMIN` stays ~0.9–1.1; source `|dPA|` vs catalog
  `BPA` ≈ **55°** (useless prior). Absolute fitted Maj is nearly α-tree
  invariant; ratio moves with stored `BMAJ`. Report **per-tile / Dec-binned**,
  not equal-weight 5-tile means.
  → `experiment-tile-beam-vs-source-shape.md`
- **Full-sky α=1.2 vs α=1.0 (subband2 vs subband3, 2026-10-12):** Trees
  `/fast/claw/metacatalog_healpix_IdTR-0.75s_subband2` (`BEAM_SCALE=1.2`) and
  `..._subband3` (`BEAM_SCALE=1.0`), same elev 22.76/55 + 2-tier. Catalog
  `BMAJ` ratio = **1.200** on every band; fitted absolute `Maj` unchanged
  (ratio ≈ 1.000). Peak is identical across trees (matched med ratio ≈ 1.000);
  Total scales as **×1.44 = 1.2²** via `Total/Peak ≈ (Maj×Min)/(BMAJ×BMIN)`.
  Completeness: α=1.0 adds ~2% fused rows; VLSSR **unique** assoc counts are
  similar, but `NO_VLSSR`-clear fraction drops under the smaller
  `BMAJ_match`. Size/phot: α=1.2 → med `Maj/BMAJ≈1.16–1.24`,
  `Total/Peak≈1.23–1.33`; α=1.0 → `Maj/BMAJ≈1.39–1.49`, `Total/Peak≈1.76–1.91`.
  Different α values remain possible per band and per loss (resid vs size/
  phot vs survey). **We trust α=1.2 at 73 MHz** because unique VLSSR Peak
  (74 MHz) vs LWA 73 MHz Total is closer to 1-to-1: Peak_73/VLSSR med ≈
  **1.04** for both α; Total_73/VLSSR med **1.21 (α=1.2)** vs **1.74
  (α=1.0)**. That VLSSR anchor does not by itself fix α on other subbands.
  `UNPHYSICAL_FLUX` is slightly *lower* at α=1.0 (Total ≫ Peak pushes σ
  positive) — do not read that bit alone as photometry-OK.
  → `research-subband2-vs-subband3-metacatalog-comparison.md`
- **Header beam needs image-plane smear correction:** Raw band-median header
  `BMAJ`/`BMIN` (library α=1.0) are **not** the effective restoring beam in
  the HEALPix-tile image plane. Detect-time α corrects that mismatch and
  may vary by band; the one survey-anchored value so far is **α=1.2 at
  73 MHz** (VLSSR Total). Longer-term fix belongs in imaging / header beam,
  with per-band α as the catalog-side correction until headers carry the
  smeared PSF.
- **PyBDSF size vs beam:** Image-plane fit; beam is an external prior from
  `attach_beam_and_freq`. Identity
  `Total/Peak ≈ (Maj×Min)/(BMAJ×BMIN)` holds tightly (|Δ|~0.01–0.04 on LST).
  Majority `Total < Peak` ⇒ fitted size < attached beam (α too large), not a
  fusion bug. `DC_Maj` empty/≤0 when unresolved vs that prior.
- **Over-decomposition / 2-tier:** Residual-opt α cuts source/`M` counts
  (esp. single-tier); muted under tier2fuse. **Keep 2-tier**
  (`fuse_gaul_m_with_tier2_s`, **M→S only**). Fake-source blank recovery ~99%
  — detect + tile merge are faithful when the beam prior matches; real-sky
  incompleteness is confusion-dominated.
  → conclusions above (fake-source recovery harness was not retained)
- **Shipped defaults / tools:**
  - Default: isotropic `DEFAULT_BEAM_SCALE = 1.0` (`κ=0`); HEALPix-tile attach
    **`BPA=90°`**. On non-FEATHER trees (and for association radius on
    FEATHER3), `BeamScaleModel(α, κ)` with shared κ and per-band α; hybrid
    near-zenith VLSSR can rescale all α. Historical scalar **α=1.2 at
    73 MHz** (subband2) remains a VLSSR Total reference for those trees.
  - **FEATHER3 production photometry:** `calibrate_layout_photometry` /
    `analyze/feather_photometry.py` — joint `k(δ, ν)`, additive `*_cal`,
    tree-level `PHOTOMETRY` in `beam_scale.json`. Validate with
    `beam_alpha_kappa_estimate.ipynb` Sections 1–2. Plan:
    `plan-feather3-psfmap-photometry.md`.
  - Estimate (α+κ size + hybrid): `estimate_beam_alpha_kappa` /
    `beam_alpha_kappa_estimate.ipynb` Section 3 (`RUN_ALPHA_KAPPA`) or
    `beam_alpha_kappa_probe.ipynb` — near-zenith `|δ−φ|≤20°` α; shared
    n-weighted κ; optional zenith VLSSR `s`. Writes `BEAM_SCALE` (preserves
    `PHOTOMETRY`).
  - Estimate (resid): `estimate_beam_scale` — probe resid only; not Total α.
  - Estimate (scalar VLSSR): `bootstrap_beam_alpha` /
    `beam_alpha_bootstrap.ipynb` — still valid isotropic path (`κ=0`).
  - **Reject** equal-weight Dec-probe Maj means, BPA-from-source-PA, and
    residual-opt α as Total-SED defaults. Validate Dec-binned Maj/BMAJ and
    Min/BMIN plus zenith vs all-sky VLSSR ratios.
  - Plan (α/κ association prior): `plan-anisotropic-header-beam-alpha.md`

### 78 MHz residual / background (subband4, 2026-10-29)

Research: `research-78mhz-residual-oversubtraction-subband4.md`. Apparent ~2×
residual-HiPS oversubtraction and sky-clustered bad fits around bright /
plane structure.

- **Root cause (shipped):** (1) PyBDSF fits `image − mean`; coadd zero level
  is negative (≈ −0.04 Jy/beam). Obs−model residuals omit that mean →
  model/obs ≈ 1.7–1.9 while model/(obs−bkg) ≈ 1.04–1.06; paint matches
  PyBDSF `model_gaus` (~1.00). (2) Production `rms_box=(256,64)` exceeded
  `min(tile)/4` on every tile → **constant** rms+mean fallback; adaptive /
  bright boxes were inert; sidelobe rings near Peak≥10 Jy got
  over-modeled. **Adopt** `rms_box=(120,30)`, `rms_box_bright=(40,10)`,
  `mean_map="map"`; write `healpix_background_{band}`; residual products =
  **obs − background − model** (`residual_bkgsub` HiPS). Reject box60
  (GalCentre Total −17%). Quiet-sky Totals unchanged (~0.99–1.00).
  → `experiment-pybdsf-background-rms-box.md`
- **À trous pilot — do not ship for oversubtraction:** `atrous_do=True`
  (default jmax and `jmax=3`) raised map model/obs on all four pilot tiles;
  clean control `frac_M` 8%→13%, runtime up to 14×. Island `Resid_Isl_*`
  can look better while painted flux budget worsens — do not conflate.
  Keep **`atrous_do=False`**. → `experiment-atrous-78mhz-pilot.md`
- **Tier-2 fuse `C` — do not ship for oversubtraction:** Expanding
  `fuse_gaul_m_with_tier2_s` to replace `C` as well as `M` cuts `n_C` / CM
  Peak sum but **raises** model/obs (+0.02–0.07). Production **M-only**
  fuse stays. → `experiment-tier2-fuse-replace-c.md`
- Remaining after box+bkg: CygA near-bright residual bowls and Galactic
  diffuse leftovers are beyond rms_box tuning; south-Dec Maj/BMAJ and
  bright multi-`M` still open.

### Subband flux reliability / over-decomp (2026-10-28)

- **Eval mechanisms (meta_id 426 / 861 / 451 on subband3):** three distinct
  failure modes — missing near-position detect + confused attach (426);
  residual multi-`M` island under-count after 2-tier fuse, fusion stores
  brightest component only (451); unconfused HF `M`/`C` with Total≪Peak
  (861). `S_Code` ≠ `n_confused`; island siblings stay separate after tile
  merge.   → `research-subband-detection-flux-reliability.md`,
  `experiment_subband_flux_reliability_eval_set.py`
- **Tier-3 forced bright-`M` collapse (prototype):** after 2-tier fuse,
  beam-shaped forced single Gaussian on residual bright multi-`M` islands
  recovered Peak≈20 Jy for meta 451’s island (stored 14.7; neighbors
  ~20–23). Optional path only — not production default; does not fix
  426/861. → `experiment-tier3-forced-m-collapse.md`

### Multi-tier threshold order / residual-chained default (2026-10-31)

- High-first merging (`merge_shallow_then_deep`) cuts `frac_M` / complex
  fraction vs deep-first M→S fuse with little dropout cost on pilot tiles.
  **Ship residual-chained 3-tier** as healpix detect default:
  `(9,11)→(5,7)→(2,3)` on obs then `obs−bkg−model` (no clip); drop notebook
  Stage-3 append; keep `ENABLE_CROSSBAND_FORCED_FILL` opt-in in
  `metacatalog_reliability.ipynb`; beam from `beam_scale.json`. →
  `experiment-multi-tier-pybdsf-threshold-order.md`,
  `plan-multi-tier-scheme-b-residual.md`,
  `implement-multi-tier-scheme-b-residual.md`

### Residual-chained C / C3 vs same-map Scheme B (2026-11-09)

4 tiles (`118/36/28/102`) × bands `82–69` MHz on subband4. Pilot labels:
**B** = same-map `(9,11)→(5,7)→(2,3)` on obs + Stage-3 append; **C** =
residual `((9,11),(2,3))`; **C3** = residual `((9,11),(5,7),(2,3))` (=
production default; bit-matched production `sources_healpix_tiles_*` on
this pilot).

| Metric | B same-map+S3 | C | C3 |
| ------ | ------------: | -: | --: |
| n | 26266 | 21790 | 22578 |
| frac complex | 0.270 | 0.212 | **0.158** |
| Peak-dropout cells | 1.61% | 0.67% | 0.70% |
| residual RMS (78 MHz) | 0.46 | 0.38 | **0.34** |

**Keep residual-chained 3-tier (C3 / library default).** Same-map B is
worse on complex and dropouts; do not restore Stage-3 append for that.
Optional length-2 residual C only if runtime dominates. Forced fill stays
opt-in in `metacatalog_reliability.ipynb` (LST rewrite + re-fuse before
quality). → `research-scheme-c-residual-multitier.md`,
`experiment-scheme-c-vs-b-residual-2tier.md` (harnesses
`experiment_scheme_c_vs_b_residual_2tier.py`,
`experiment_scheme_c_residual_hips.py`).

### FEATHER3 apparent flux + psfmap photometry (subband5, 2026-11-13)

`experiment-pybdsf-flux-reliability-psfmap.md`; **shipped** as
`analyze/feather_photometry.py` + detect/reliability notebooks
(`plan-feather3-psfmap-photometry.md`). Prebuilt FEATHER3 `jybeam` mosaics
are **apparent flux** (PB as weight, never divided out) and their Jy/beam
unit is the **per-pixel Ω_eff** (`jybeam ≈ jysr·PB_eff·Ω_eff`), not the
header beam. Companions per band: `pbmap` (PB_eff), `psfmap` (Ω_eff sr),
`pkcorr` (injection peak dilution ≈0.81). PB_eff ≈0.21 at Dec −30° vs 0.74
at zenith; Ω_eff/Ω_hdr 2.86 → 1.20 (and ~1.5× **within** one southern
`nside_tile=4` tile).

- GLEAM (73–82 MHz, unique, `S`) Peak/GLEAM 0.20→0.66 across Dec is PB
  attenuation, not beam. `Peak/(PB_eff·PKCORR)` → **1.03–1.14**, 0.03 dex.
- Catalog-side: `Peak_flux_cal = Peak/(PB·PK)`;
  `Total_flux_cal = Peak·Ω_fit/(k(δ,ν)·Ω_eff)/(PB·PK)` with joint
  GLEAM-free `k(δ, ν)` across all LST bands (v1.2). Experiment per-band
  medians k≈1.26 (23–41 MHz) / ≈1.40 (59–82 MHz) → GLEAM ratios
  **1.00–1.14**, Total/Peak 0.98–0.99 per Dec bin. Subband5 dry run:
  bright-`S` Total_cal/Peak_cal ≈0.99–1.02 in every populated Dec bin.
- Ω_fit/Ω_eff is Dec-flat to 1.2× on 23/41/59/78 MHz; Ω_fit/Ω_att(α,κ)
  drifts 1.8–2.3× and fails north of zenith (κ has no term there).
- Attached detect beam does **not** move fitted Peak/Maj/Min (≤0.1%,
  5 tiles); it only rescales native Total. Correct per source, catalog-side
  (`*_cal`); re-detect only for association radius.
- Header-beam Total (α=1, κ=0) is wrong on these maps (south 0.75).
- Residual ~10% Dec trend common to Peak and Total (south ≈1.02, north
  ≈1.14) is not PSF — PB model / flux scale / confusion, open.
- Raw `Peak_flux`/`Total_flux` untouched; fusion refuses mixed/stale
  `*_cal`; spectral `flux_scale="auto"`.

## Open and deferred

Still true after the workflow trail (manual Jupyter on `/fast/claw` was almost
never signed off):

- Mosaic WCS/beam for detection; whether `n_lst_contributions` means anything
  on a single coadd.
- Sky-wide (or area-weighted) size/phot `estimate_beam_scale` objective;
  avoid equal-weight Dec probes for Maj matching. Auto-pick probes from map
  footprint (fixed 28/102/189 shipped); optional estimate-result cache per
  band in the notebook.
- Put the smeared effective PSF into **imaging / FITS header** `BMAJ`/`BMIN`
  (or a documented smear scale per band) so detect-time α→1.0 is photometry-
  safe; until then α remains a per-band catalog-side correction (**1.2
  trusted at 73 MHz via VLSSR**; other bands open). The N=1 `Maj/BMAJ≈1.29`
  gap is this header vs image-plane mismatch.
- Anchor α on more bands (size/phot and/or external catalogs); do not
  extrapolate the 73 MHz VLSSR result as a global α. Library default remains
  1.0. Stronger / non-linear south-Dec κ (Maj/BMAJ still high at Dec<−20
  after κ≈0.009).
- Full-sky re-detect validation of box120 + background subtract (n_gaus,
  `M` fraction, VLSSR Totals, `residual_bkgsub` HiPS) beyond the four 78 MHz
  pilot tiles; leftover bright-neighbor / plane diffuse after that fix.
- VLSSR completeness denominator (all sources vs Dec cut vs LWA footprint /
  sensitivity). Seeding union-find from VLSSR was explicitly **out of scope**.
- Peak+Total spectral fits in one pass; RGB as default spectral input; HiPS of
  spectral/VLSSR flags.
- Robust/MCD covariance or clustering Options A/C; folding n-D outliers into
  `quality_flag`.
- HiPS overlay Phase 4: tier-diff overlays, MOC footprints.
- Persist member-level tables instead of rematching.
- Validate cross-band forced fill on `/fast/claw` trees via
  `metacatalog_reliability.ipynb` (426/861 recovery + false-positive rate on
  steep smooth SEDs) before enabling `ENABLE_CROSSBAND_FORCED_FILL` by
  default; island undercount (451) still needs island-sum / `n_assoc>1` SED
  gates and/or optional tier-3 forced bright-`M` collapse (`plan` not yet
  shipped).
- Full-sky / one-band smoke of residual-chained defaults
  (`DETECT_TIER_THRESHOLDS` / C3) vs legacy same-map+Stage3 trees beyond the
  2026-11 four-tile pilot (`frac_M`, `detect_stage` mix, VLSSR);
  signed-residual deep-tier RMS fallback rate.
- FEATHER3 photometry library + notebooks shipped; **manual** subband5
  calibrate → re-fuse → reliability → radio_crossmatch → validation
  Sections 1–2 still pending operator sign-off. Leftover ~10% Dec trend vs
  GLEAM (PB model / flux scale / confusion) remains open.
- Cosmic-web / diffuse HEALPix cross-correlation science path remains
  research-only (`research-cosmic-web-diffuse-healpix-cross-correlation.md`).
- Root `README.md` still under-documents radio/spectral sidecars (notebook
  table in `notebooks/README.md` updated for FEATHER3 / validation).

Later than this distillation (exists in code; treat the modules as authority):
`analyze/nedlvs.py`, `nvss.py`, `vlass.py`, `erass3.py`, `bootstrap.py`,
`crossmatch_radius.py`, `feather_photometry.py`, expanded
`SourceQualityFlag`, background-aware residual writers, hybrid Aladin
markers (`ellipse_visible_at_fov` / `DEFAULT_MIN_ELLIPSE_FOV_FRAC`).
