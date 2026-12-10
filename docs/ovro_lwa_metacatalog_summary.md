# OVRO-LWA multi-band metacatalog: concept, status, and preliminary crossmatch science

_All numbers and figures are from tree_
`/fast/claw/metacatalog_healpix_IdTR-0.75s_subband5` _as of 2026-11-23
(precise-LWA match radius; radio products include ASKAP RACS low2 / mid /
high). Regenerate figures with_
[`make_summary_figures.py`](make_summary_figures.py)_._

---

## 1. At a glance

- **One catalog row per sky source across 15 subbands, 18–82 MHz.** The fused
metacatalog has **192,866 sources** over Dec ≳ −35° (≈ 6 deg⁻²); 75% are
detected in at least 8 subbands and 15% in all 15.
- **Depth.** The faintest 5% of catalogued sources are below 0.12 Jy/beam at
82 MHz and below 3.4 Jy/beam at 18 MHz.
- **Astrometry.** Fused positions agree with VLSSR to a median 13″ and with
NVSS / VLASS to medians 20″ / 28″ (unique matches under the precise-LWA
gate; see §5.1).
- **Flux scale.** FEATHER3-calibrated LWA 73 MHz peak and total fluxes are
×1.24–1.27 the VLSSR 74 MHz peak in the median (58,156 unique matches;
68% ranges ≈ ×0.99–1.80 for total and ×1.00–1.65 for peak).
- **Multiwavelength identifications.** 140,939 of 182,410 quality-filtered
sources (77%) have at least one unique counterpart among 16 external
catalogs, from VLBI, GLEAM, and ASKAP RACS to eRASS:3, ROSAT, and TeVCat.
- **Low-frequency spectra.** The median spectral index at 55 MHz is −0.90
for 81,414 sources with at least 8 unconfused subbands (saved Taylor fits
on calibrated total fluxes).

---

## 2. Concept

The goal is a reliable, reproducible set of source catalogs from OVRO-LWA
multi-band images, plus the science analysis built on them. The design is
**catalog-then-merge**: detect sources independently in each band, then
associate detections into one row per sky source (the *metacatalog*) that
carries every band's measurement side by side.

Each step is a notebook that is a thin layer over the `lwa_catalog` library.
The notebooks are the record of what was done; each one reads the previous
step's Parquet product and writes its own, so any step can be re-run when an
input changes.

Design choices that matter for interpreting the results:

- **Association is beam-scaled.** Two detections are the same source when
their separation is within the larger of the two beams. There is no fixed
arcsecond radius anywhere in the catalog build.
- **Fusion is seeded at the highest frequency.** The 82 MHz catalog (best
resolution) seeds the metacatalog and lower bands attach to it. Sources
seen only at lower frequency are appended.
- **Confusion is recorded per band, not hidden.** For every band a row
records how many metacatalog rows claim the same detection. SED work uses
only bands where that count is one.
- **Quality is a bitmask, not a cut.** The parent catalog is never filtered
on disk; analyses choose a mask.
- **External catalogs never move LWA positions or create rows.** Crossmatch
evidence is stored in a separate long-form associations table; radio survey
fluxes (including GLEAM narrow bands and RACS) are attached as extra SED
columns.
- **FEATHER3 maps are apparent flux.** Catalog photometry adds calibrated
`*_cal` columns from a joint `k(δ, ν)` model with companion `pbmap` /
`psfmap` / `pkcorr` maps; raw `Peak_flux` / `Total_flux` stay the apparent
map measurements used by painters, residuals, and rematch.

---

## 3. Notebook flow

```mermaid
flowchart TD
  M[All-sky HEALPix mosaics, 15 subbands] --> P[beam_alpha_kappa_probe]
  P -->|beam_scale.json| D[ovro_lwa_healpix_tile_detect]
  D -->|per-band catalogs + fused metacatalog + optional PHOTOMETRY| E[beam_alpha_kappa_estimate]
  E -.->|optional refined beam, re-detect| D
  D --> R[metacatalog_reliability]
  R -->|quality_flag| X1[radio_crossmatch]
  X1 -->|survey fluxes + match positions| X2[optical_crossmatch]
  X1 --> X3[xray_crossmatch]
  X1 --> S[metacatalog_spectral_modeling]
  X1 & X2 & X3 -->|associations| C[metacatalog_classifications]
  S --> C
  C --> A[Science analyses]
  T[target_samples] --> A
  Q[metacatalog_query / anomaly_detection] --- A
```

| Step | Notebook | Product | Status on this tree |
| ---- | -------- | ------- | ------------------- |
| Beam prior | `beam_alpha_kappa_probe` | `beam_scale.json` (α, κ) | Done |
| Detect + fuse + photometry | `ovro_lwa_healpix_tile_detect` | LST catalogs, fused metacatalog, `PHOTOMETRY` | Done (all 15 bands) |
| Beam validation | `beam_alpha_kappa_estimate` | size / Total–Peak checks | Done |
| Reliability | `metacatalog_reliability` | `quality_flag`, HiPS | Done |
| Radio crossmatch | `radio_crossmatch` | `metacatalog_spectral.parquet`, associations | Done (incl. GLEAM, RACS×3, RFC) |
| Optical crossmatch | `optical_crossmatch` | associations | Done (NED-LVS, MilliQuas) |
| X-ray / VHE | `xray_crossmatch` | associations | Done (eRASS:3, 2RXS, Freund+22, Xu+22, TeVCat) |
| Spectral modelling | `metacatalog_spectral_modeling` | `spec_*` columns | Done (15 bands, calibrated) |
| Classification | `metacatalog_classifications` | harmonized classes, class SEDs | Ready to re-run |
| Interactive QA | `metacatalog_query`, `anomaly_detection`, `target_samples` | browsers | Working |

---

## 4. Work completed

### 4.1 Detection on all-sky mosaics

Input is the imaging pipeline's deep all-sky Stokes I HEALPix mosaics (run
`FEATHER3`, 2024-12-18 to 2025-10-29, robust −0.75 taper), one per subband,
at nside 2048 (1.7′ pixels). Each map is cut into overlapping tangent-plane
tiles (192 over the full sphere) and PyBDSF is run on each tile.

Detection is **three passes with decreasing thresholds, each on the residual
of the previous one**: (island, pixel) thresholds of (7, 11)σ on the observed
map, then (3, 7)σ and (2, 3)σ on *observed − background − model*. Later
passes only add sources that are not within a beam of an earlier one. A
four-tile pilot (with first-pass thresholds of (9, 11) and (5, 7)σ) found
that residual chaining cuts the fraction of complex, non-single-Gaussian fits
from 27% to 16% and the residual rms at 78 MHz from 0.46 to 0.34 Jy/beam,
relative to running all three thresholds on the same map.

Two production fixes are built into this run:

- **Local noise maps.** The earlier noise-box setting was larger than PyBDSF
allows for these tiles, so it silently fell back to a single rms per tile.
Boxes are now small enough to be honoured (`rms_box=(120,30)`,
`rms_box_bright=(40,10)`).
- **Background subtraction.** The mosaics have a negative zero level
(≈ −0.04 Jy/beam at 78 MHz). Residual maps subtract the PyBDSF background;
without it the model looked like a factor ~2 over-subtraction.

![Per-band source counts and depth](figures/fig1_detect_by_band.png)

_Figure 1. Left: sources per subband after merging tile overlaps, split by the
detection pass that first found them. Right: catalog depth versus frequency.
Island residual rms is the rms left inside fitted islands, a proxy for local
noise._

| Band | Sources | Pass 1 / 2 / 3 | Multi-Gaussian (`M`) | Peak flux, 5th pct / median (Jy/beam) |
| ---- | ------: | :------------: | -------------------: | :-----------------------------------: |
| 82 MHz | 158,647 | 24% / 19% / 57% | 1.9% | 0.12 / 0.27 |
| 73 MHz | 156,773 | 26% / 19% / 55% | 2.2% | 0.15 / 0.34 |
| 55 MHz | 107,992 | 24% / 21% / 56% | 2.2% | 0.28 / 0.65 |
| 36 MHz | 52,015 | 18% / 22% / 60% | 2.6% | 0.73 / 1.64 |
| 18 MHz | 12,826 | 9% / 18% / 73% | 2.3% | 3.39 / 7.44 |

### 4.2 Restoring-beam model and FEATHER3 photometry

PyBDSF's total flux is the peak flux times the ratio of fitted to restoring
beam area, so a wrong header beam goes straight into total fluxes. The header
beams understate the point-source size in the mosaics, and sources are
stretched along the major axis towards low elevation.

The catalog-side **association** beam is a two-parameter model per band: an
isotropic scale **α** on the header beam, and a shared major-axis stretch
**1 + κ·max(0, φ − δ)** south of zenith (φ = 37.24°). A probe notebook
measured both from compact sources on three tiles before the full-sky run
(α ≈ 1.27–1.41, κ ≈ 0.0077 deg⁻¹).

On FEATHER3 mosaics the Jy/beam unit is the per-pixel effective solid angle,
not the header beam, so photometry is corrected separately: additive
`Peak_flux_cal` / `Total_flux_cal` from a joint `k(δ, ν)` model with companion
maps, stored under `PHOTOMETRY` in `beam_scale.json`. Raw fluxes remain the
apparent map measurements.

![Beam model](figures/fig2_beam_model.png)

_Figure 2. Left: applied isotropic α(ν) from the probe prior, with the probe
zenith Min/BMIN for comparison (α is Maj-matched). Centre: median fitted size
over attached beam versus declination for compact sources (single-Gaussian,
peak ≥ 1 Jy). Right: zenith Maj/BMAJ, Min/BMIN and Total/Peak for the same
selection._

What Figure 2 shows:

- **69–82 MHz close at zenith.** Total/Peak for compact sources is 1.00
within 0.5%.
- **Below ~64 MHz an isotropic α over-corrects the minor axis.** α is set
from the major axis and applied to both axes; at low frequency the minor
axis needs less. Total/Peak falls to 0.88–0.94 at 18–50 MHz for apparent
(raw) fluxes of compact sources — association radii are slightly large
there; SED work should use `*_cal`.
- **The linear declination law is too simple.** The major axis is narrower
than the attached beam near zenith at mid-band and 30–80% wider south of
−25°.

### 4.3 Fusion into the metacatalog

![Sky density and band multiplicity](figures/fig3_sky_and_multiplicity.png)

_Figure 3. Left: source density of the fused metacatalog in equatorial
coordinates (RA increasing to the left, centred on 12h). The Galactic plane
and the southern horizon limit are visible as deficits. Right: number of
subbands in which each source is detected._

- 192,866 rows; 82% are seeded by an 82 MHz detection.
- Median coverage is 11 subbands; 143,651 sources (≥ 8 bands) and 28,696 in
all 15.

### 4.4 Reliability flags

Each source gets a 20-bit `quality_flag`. The working sample for science
("core-clean") excludes rows with bad astrometry, failed or extreme fit
residuals, low elevation, oversized single Gaussians, bright-source sidelobe
proximity, band-to-band position disagreement, or complex fits with high
residuals. It does **not** exclude confused bands; those are handled per band
at SED time.

| | Count | Fraction |
| - | ----: | -------: |
| Fused sources | 192,866 | 100% |
| Core-clean | 182,410 | 94.6% |
| All checks clear (`quality_flag == 0`) | 8,121 | 4.2% |
| Confused in at least one band | 162,630 | 84.3% |
| Complex PyBDSF fit (`C` or `M`) | 41,486 | 21.5% |
| No VLSSR counterpart within the beam | 39,271 | 20.4% |
| Near a bright source's sidelobes | 9,941 | 5.2% |
| Unphysical Total ≪ Peak | 849 | 0.4% |

The high confused fraction is expected: the beam grows from ~5.6′ at 82 MHz
to ~21′ at 18 MHz, so several 82 MHz-seeded rows often share one low-band
detection. It is the main limit on per-source SED coverage (§5.5).

### 4.5 Interactive tools

- **Catalog browser** (`metacatalog_query`): table and sky view with HiPS
backgrounds, per-source trace back to each band's detection, image cutouts,
SED plot.
- **Reliability viewer**: observed, model and background-subtracted residual
maps as HiPS for visual vetting.
- **Outlier search** (`anomaly_detection`): Mahalanobis distance in a chosen
feature space.
- **Known-object lists** (`target_samples`): nearby galaxies, MCXC clusters,
giant radio sources, peaked-spectrum sources, SNRs, pulsars, PWNe, X-ray
binaries and radio stars, loaded into the same sky browser.

---

## 5. Preliminary crossmatch science

All results in this section use the 182,410 core-clean sources. The **LWA**
match radius is `max(3σ localization, 0.1 × BMAJ_precise)`, where
`BMAJ_precise` is the LST-merged restoring beam for each row's
`astrometry_band` (not fused `BMAJ_match`). Radio survey reference radii are
position-error × 3σ (not survey beams). Optical / X-ray / TeV reference
semantics are unchanged (NED diameter floor, eRASS `POS_ERR`, TeVCat fixed
3′, Xu cluster extent). Only **unique** matches (exactly one counterpart) are
kept as associations. This still favours purity over completeness, but the
precise-LWA gate is substantially more complete than pure 3σ localization.

### 5.1 Flux scale and astrometry

![Flux scale](figures/fig4_flux_and_astrometry.png)

_Figure 4. Left: FEATHER3-calibrated LWA 73 MHz total flux against VLSSR 74 MHz
peak for unique matches. Right: distribution of the calibrated flux ratio for
LWA total and peak._

![Astrometry](figures/fig4a_astrometry.png)

_Figure 4a. Separation between the LWA fused position and radio / VLBI
reference positions for unique matches. Curves are coloured by survey
frequency (rainbow; VLASS = blue, lower frequencies toward red)._

![Astrometry multiwavelength](figures/fig4b_astrometry_mwl.png)

_Figure 4b. Same as Fig. 4a for optical / X-ray / VHE catalogs. Curves follow
a rainbow from TeVCat (blue) through eRASS:3 / ROSAT / cluster catalogs to
MilliQuas (red). Match radii are larger than for radio surveys, so the
distributions extend to arcminutes (NED-LVS, Freund+2022)._

- **Calibrated peak and total sit ~×1.24–1.27 above VLSSR peak** in the
median (58,156 unique matches with finite fluxes). The 68% ranges are about
×1.00–1.65 (peak) and ×0.99–1.80 (total). A residual high scale relative to
VLSSR remains after FEATHER3 calibration (consistent with the Dec-dependent
~10% GLEAM residual reported in the photometry validation).
- **Positions:** median offset 13″ to VLSSR, 28″ to VLASS, 23″ to RACShigh,
27″ to GLEAM, 21″ to RFC. NVSS / RACSlow2 / RACSmid store many exact-zero
separations for cascade-advanced rows (adopted survey position); among
nonzero rows the medians are ~28–30″. The match gate truncates these
distributions, so they describe matched sources rather than the full
catalog.

### 5.2 Association census

![Crossmatch summary](figures/fig5_crossmatch_summary.png)

_Figure 5. Left: LWA sources with exactly one counterpart, per external
catalog. Right: harmonized class of those matches for the catalogs that carry
a classification. For eRASS:3, "galaxy" means its extragalactic class and
"star" its Galactic class._

| Domain | Catalog | Unique associations | Median sep |
| ------ | ------- | ------------------: | ---------: |
| Radio | NVSS (1.4 GHz) | 62,436 | 28″† |
| | VLSSR (74 MHz) | 59,520 | 13″ |
| | RACShigh (1.66 GHz) | 35,947 | 23″ |
| | GLEAM EG | 34,038 | 27″ |
| | RACSmid (1.37 GHz, 25″) | 22,845 | 30″† |
| | RACSlow2 (888 MHz) | 21,693 | 30″† |
| | VLASS (3 GHz) | 14,078 | 28″ |
| | LoDeSS (23 MHz) | 6,249 | —‡ |
| | RFC 2026c (VLBI) | 848 | 21″ |
| Optical | MilliQuas | 20,264 | 44″ |
| | NED-LVS | 16,651 | 1.2′ |
| | UNVEIL | 1,371 | 27″ |
| | RedMaPPer | 91 | 1.6′ |
| X-ray | eRASS:3 Main | 7,978 | 30″ |
| | 2RXS | 2,826 | 30″ |
| | Freund+2022 | 247 | 5.2′ |
| | Xu+2022 RXGCC | 132 | 44″ |
| | MCXC | 96 | 51″ |
| VHE | TeVCat | 76 | 55″ |

† Median among nonzero `sep_arcsec` (many cascade-advanced rows store 0).  
‡ All LoDeSS association rows currently store `sep_arcsec = 0`.

Overlap between domains: 124,050 sources have a radio association, 34,839 an
optical one, 7,978 an eRASS:3 one, 76 a TeV one. 18,883 have radio and
optical, 7,050 radio and eRASS:3, and 2,590 all three of
radio/optical/eRASS:3. Harmonized classes are physical-object labels only;
radio-survey matches are domain evidence and do not contribute a
`class_harmonized` value (re-run classifications after that change to refresh
multi-class counts).

### 5.3 Radio

- **NVSS** is the largest unique association set (62,436), with **VLSSR**
close behind (59,520). **ASKAP RACS** adds three bands between LWA/VLSSR and
VLASS: RACShigh 35,947, RACSmid 22,845, RACSlow2 21,693 (fluxes attached on
the spectral table). **GLEAM** contributes 34,038 southern associations;
narrow-band GLEAM fluxes are attached alongside LWA `*_cal`.
- **VLBI-compact sources.** Of 848 RFC matches, 199 harmonize to AGN and 186
to galaxies; 394 have no NED type (harmonized as `unknown`).
- **NVSS two-point index.** For sources with a unique NVSS match, unconfused
calibrated 73 MHz flux, and ≥ 8-band spectral fits, re-run
`make_summary_figures.py` (or spectral modeling) after the RACS attach to
refresh the published median — the in-band vs NVSS panel uses the current
spectral parquet.

### 5.4 Optical

- **Nearby galaxies:** 17,054 unique NED-LVS hosts (diameter-aware match
radius).
- **Quasars and AGN:** 20,726 unique MilliQuas matches, of which 17,243
harmonize to AGN.

### 5.5 X-ray and very-high-energy

- **eRASS:3:** 7,978 unique matches. By the eRASS Galactic/extragalactic
classifier, 7,651 are extragalactic and 327 Galactic. Footprint is the
western Galactic hemisphere (`l ∈ [180°, 360°)`).
- **ROSAT:** 2,826 unique 2RXS matches, 247 Freund+2022 stellar counterparts,
and 132 Xu+2022 / RXGCC clusters.
- **TeVCat:** 76 LWA sources match 73 distinct TeV sources. Largest types:
26 HBL, 9 FSRQ, 8 IBL, 7 unidentified, 5 PWN, 3 SNR, 2 starburst, 2 FRI.

### 5.6 Low-frequency spectra

The catalog fits each source with a low-order polynomial in log S versus
log ν about 55 MHz on **calibrated total fluxes**, choosing the order by
reduced χ² and then BIC. The first coefficient **a₁** is the spectral index
at 55 MHz. Figure 6 uses the saved `spec_*` columns on the spectral table
(LWA bands only for the class SEDs below; unconfused bands only).

![Spectral index and SEDs](figures/fig6_spectra.png)

_Figure 6. Left: spectral index at 55 MHz for sources with at least 8
unconfused subbands, by class. Centre: in-band index against the calibrated
73 MHz → 1.4 GHz index. Right: median SED by class, normalized to the model
flux at 55 MHz; the band is the 16–84% range of the full sample._

| Sample (≥ 8 unconfused subbands) | N | Median a₁ | 16–84% | Fraction flatter than −0.5 |
| -------------------------------- | -: | --------: | :----: | -------------------------: |
| All core-clean | 81,414 | −0.90 | −1.40 to −0.52 | 15% |
| VLBI-compact (RFC) | 3,116 | −0.71 | −1.25 to −0.20 | 31% |
| RFC AGN/QSO | 881 | −0.77 | −1.31 to −0.33 | 25% |
| QSO/AGN (MilliQuas) | 7,344 | −0.87 | −1.34 to −0.48 | 17% |
| Nearby galaxies (NED-LVS) | 5,916 | −0.87 | −1.41 to −0.47 | 17% |
| eRASS extragalactic | 4,865 | −0.92 | −1.54 to −0.58 | 13% |
| TeVCat | 30 | −0.70 | −1.57 to −0.42 | 27% |

- **Sample size is set by confusion.** 165,797 sources have at least 2
unconfused subbands, but only 81,414 have 8 or more.
- **Most spectra are power laws at this depth:** 57% of the ≥ 8-band sample
select the 2-term model, 25% need curvature, 18% a fourth term.
- **In-band and LWA–NVSS indices agree closely** once calibrated fluxes are
used (median difference ≈ 0.00 for the NVSS-unique subsample above).

---

## 6. Science analyses (to be filled in)

Each slot below is a place for a result built on this metacatalog plus
associations.

### 6.1 Spectral shape by source class

- **Question:** Do classes separate in spectral index and curvature at
18–82 MHz?
- **Inputs:** `metacatalog_spectral.parquet` with `spec_`*, associations.
- **Notebook:** `metacatalog_classifications` (class samples and spectra,
coefficient summary).
- **Result:** _to be added._

### 6.2 Low-frequency absorption versus Galactic foreground

- **Question:** Does spectral curvature correlate with Galactic dust
reddening along the line of sight, as expected for free-free absorption?
- **Notebook:** `metacatalog_classifications` (Galactic reddening versus
spectral shape).
- **Result:** _to be added._

### 6.3 Nearby-galaxy recovery versus distance

- **Question:** What fraction of NED-LVS galaxies is detected as a function
of distance and host properties?
- **Notebook:** `optical_crossmatch` (recovery versus distance).
- **Result:** _to be added._

### 6.4 Known-object samples

- **Question:** What do SNRs, pulsars and PWNe, clusters, giant radio
galaxies and peaked-spectrum sources look like below 82 MHz?
- **Inputs:** lists in `target_samples`.
- **Result:** _to be added._

### 6.5 Unassociated and outlier sources

- **Question:** What are the sources with no counterpart in any catalog, and
the outliers in spectral or morphological feature space?
- **Notebook:** `anomaly_detection`.
- **Result:** _to be added._

### 6.6 _New analysis title_

- **Question:**
- **Inputs:**
- **Notebook:**
- **Result:**
- **Figure:** `figures/<name>.png`

---

## 7. Caveats and open items

- **Detect thresholds in the notebook** are (7, 11) → (3, 7) → (2, 3); the
library default and the residual-chaining pilot used
(9, 11) → (5, 7) → (2, 3). Those settings have not been compared on this
full-sky tree.
- **Association beam vs photometry.** Below ~64 MHz, isotropic α over-corrects
the minor axis (apparent Total/Peak 0.88–0.94 at zenith for compact
sources). Use `*_cal` for SEDs and survey flux QA; do not paint residual
HiPS with calibrated amplitudes onto apparent maps.
- **South of Dec −25°** fitted sizes exceed the attached beam by tens of
percent; the linear κ law is too simple there.
- **Calibrated LWA / VLSSR** still sits ~×1.24–1.27 high in the median — a
residual flux-scale / Dec trend, not a matching bug.
- **Unique-match associations remain conservative on purity**, but the
precise-LWA gate (`max(3σ, 0.1×BMAJ_precise)`) is much more complete than
the older pure-3σ run. Match fractions are still not completeness;
chance-coincidence rates have not been estimated.
- Multi-label conflicts should be re-counted after dropping waveband
`radio` from `class_harmonized` (radio surveys no longer inflate conflicts).
- Hub chaining across tile overlaps and over-merging of close pairs within a
beam remain possible in the catalog build.
- Optical / NED-LVS median separations are large (~1′) under the precise-LWA
gate plus diameter floors — inspect sky QA before treating every unique
host as secure.

---

## 8. Provenance and regeneration

Everything in this document is from

`/fast/claw/metacatalog_healpix_IdTR-0.75s_subband5`

(as of 2026-11-23; radio crossmatch includes RACS low2 / mid / high).

```bash
PYTHONPATH=src MPLCONFIGDIR=/tmp/mpl python docs/make_summary_figures.py \
    --detect-dir /fast/claw/metacatalog_healpix_IdTR-0.75s_subband5 \
    --crossmatch-dir /fast/claw/metacatalog_healpix_IdTR-0.75s_subband5
```

The script regenerates the figures and prints many of the numbers quoted in
§4 and §5 (flux ratios, position medians, spectral-index samples). Update
the markdown tables from that stdout (or a fresh associations census) when
the tree is re-run. Both directory arguments default to this tree.
