"""
=============================================================================
  Mitochondria & Mitolysosome Analysis Pipeline  —  v3  |  TURSO HPC
=============================================================================

Adapted from mitochondria_pipeline_FS050_v3.py for HPC (Turso) batch
execution via SLURM array jobs.

CHANGES vs. original v3 pipeline:
  ✓ SLURM array job support  (--task-id / --num-tasks CLI arguments)
  ✓ run_chunked() replaces run() — splits file list across array tasks
  ✓ Per-file CSV output written immediately (safe for parallel jobs)
  ✓ No interactive input() pause — fully non-interactive
  ✓ flush=True on all print/log calls — keeps SLURM .out files live
  ✓ Per-task processing report (processing_report_task{N}.txt)

CHANGES IN v14 (local-annulus contrast — removes the GFP pedestal):
  ✓ ROOT CAUSE. gfp_mean_sub subtracts a GLOBAL offset (1st percentile of the
      image = dark sinusoid lumen), not the tissue the punctum sits in. A
      punctum's footprint therefore contains reticular-network GFP blurred in by
      the PSF. Measured on FS050 (338 images): the per-image GFP floor is
      0.385 × the image GFP median, with a regression intercept of −2.5 — i.e. a
      purely MULTIPLICATIVE pedestal, no autofluorescence. So ~38 % of the GFP
      inside any punctum is not that punctum's, NO punctum in the dataset has
      gfp_mean_sub < 0, and a fully quenched mitolysosome can never reach the
      noise floor. This explains the absent bimodality of the GFP/mCherry ratio
      at every stratum, and why an absolute GFP cut gave ~0 control
      mitolysosomes.
  ✓ FIX. MITO_CLASSIFIER = 'contrast' (default) measures a LOCAL background in
      an annulus around each punctum (neighbouring puncta excluded, gap > PSF
      radius) and classifies on
            c = (obj_mean − annulus_mean) / annulus_mean
      A quenched mitolysosome is DARKER than its own surroundings; a healthy one
      carries its own GFP on top of the local network. Because c subtracts the
      local level and then divides by it, it is immune to an additive pedestal
      AND to multiplicative attenuation (lipid scattering in fatty liver)
      SIMULTANEOUSLY — no earlier criterion (ratio, absolute-GFP, fold-quench)
      was immune to both.
      Benchmark (network + 40 quenched + 160 healthy puncta): precision 1.00 and
      IDENTICAL results under 0.65× attenuation, +120 additive offset, and both
      together; gfp_contrast separation 3.5σ (bimodal) vs a unimodal ratio in the
      real data. Recall 1.00 at the valley (0.86); a naive c<0 cut gives 0.68.
  ✓ New per-object columns: gfp_annulus_mean, mcherry_annulus_mean,
      gfp_contrast, mcherry_contrast. Legacy ratio columns are still written.
  ✓ MCHERRY_CONTRAST_MIN rejects network nodes that are not genuinely brighter
      than their surroundings.
  ⚠ RE-RUN and RE-CALIBRATE. Fit the gfp_contrast valley on your own data and
      lock GFP_CONTRAST_THRESHOLD. Do not compare v14 numbers with v12/v13.

CHANGES IN v13 (mCherry over-segmentation fixed — LoG punctum detector):
  ✓ ROOT CAUSE. In a mito-QC tandem reporter mCherry labels the WHOLE
      mitochondrial network, not puncta. Thresholding it returns the reticular
      network, and the v7–v12 watershed seeded at every local maximum
      (MCHERRY_PEAK_MIN_DIST = 1) shattered it into minimum-size fragments.
      Real FS050 data: ~54,000 mCherry "objects" per 2048² frame, mean 3.7 px²,
      22 % sitting exactly at the 4 px² floor, tiling 12 % of the field. Those
      are watershed artefacts. Consequences: (a) every per-object mCherry metric
      measured the watershed, not biology; (b) true mitolysosomes were ~0.3 % of
      objects, so the GFP/mCherry ratio distribution had no detectable bimodality
      and the classification threshold had no principled basis.
  ✓ FIX. MCHERRY_SEGMENTATION = 'spots' (default) uses a Laplacian-of-Gaussian
      detector: white top-hat removes the network, LoG finds maxima at the
      punctum SCALE (a network is not a blob at that scale, so it cannot be
      fragmented), footprints grow by a watershed seeded ONLY at LoG peaks and
      capped to each blob's own radius so objects cannot leak along ridges.
      Scale limits are given in MICRONS (SPOT_DIAM_UM_MIN/MAX) and converted
      with the microscope calibration.
      Benchmark (synthetic network + 200 puncta): legacy → 3,005 objects,
      median 13 px²; spots → 228 objects, median 29 px², recall 1.00,
      precision 0.88 (≈1.00 at SPOT_LOG_THRESHOLD 0.16). ~13× fewer objects,
      none at the size floor.
  ✓ The legacy method is preserved as segment_mcherry_watershed() and selected
      with MCHERRY_SEGMENTATION = 'watershed' for reproducibility only.
  ⚠ RE-RUN EVERYTHING downstream. Object counts, sizes, the ratio distribution,
      the calibration valley and the mitolysosome threshold all change. Do NOT
      compare v13 numbers with v12 numbers.

CHANGES IN v12 (cross-group comparability + honest thresholds):
  ✓ Object intensity filtering switched from a PER-IMAGE percentile (bottom
      50 %) to an ABSOLUTE floor in raw detector units, anchored to the image
      noise (bg_median + INTENSITY_SNR_K·1.4826·MAD). A rank percentile removes
      the same FRACTION of detected objects per image, so group differences in
      brightness/density biased the ctl-vs-FD comparison; a noise-anchored floor
      keeps the same physical signal across images. Both GFP and mCherry are now
      filtered on their RAW channels (GFP previously used the min/max-normalised
      image — itself a per-image rescale). Set *_INTENSITY_ABS to a single fixed
      number after a calibration pass for the strongest comparability.
      New: USE_ABSOLUTE_INTENSITY, GFP_INTENSITY_ABS, MCHERRY_INTENSITY_ABS,
           INTENSITY_SNR_K, INTENSITY_NOISE_PCTL. Legacy percentiles kept as
           fallback (USE_ABSOLUTE_INTENSITY = False).
  ✓ MCHERRY_MIN_SIZE raised 1 → 4 px² and now enforced in the size filter
      (was hardcoded 1), so single-pixel noise is no longer counted as puncta.
  ✓ Mitolysosome auto ("histogram-valley") threshold ENABLED and GUARDED:
      Otsu on log2(ratio) is accepted only when the split is plausibly bimodal
      (each side ≥ MITO_AUTO_MIN_SIDE) and inside MITO_AUTO_BAND, with
      ≥ MITO_AUTO_MIN_N eligible objects; otherwise it falls back to the fixed
      MITO_RATIO_THRESHOLD. The threshold actually applied is logged per image
      and drawn on the diagnostic histogram (previously the plot always drew the
      static default). NOTE: a per-image valley re-introduces per-image
      adaptivity — for the production run, calibrate ONE global valley and lock
      it as a fixed threshold (see the auto-threshold comment block).

CHANGES IN v11 (tiny-punctum booster — detect small red-only puncta):
  ✓ segment_mcherry() adds a small-radius white-top-hat spot channel, UNIONED
      with the multi-Otsu mask, to recover tiny puncta that are dimmer than the
      large aggregates (and so miss the multi-Otsu top class). Small radius keeps
      only compact spots, so the reticular network stays excluded.
  ✓ MCHERRY_SMALL_SPOT        = True  (new — toggle)
  ✓ MCHERRY_SMALL_SPOT_RADIUS = 2     (new — top-hat radius for tiny spots)
  ✓ MCHERRY_SMALL_SPOT_FACTOR = 1.0   (new — Otsu factor; raise to reject noise)
  ✓ MCHERRY_MIN_SIZE          = 2     (new — was hardcoded 3; lowered for tiny puncta)

CHANGES IN v10 (core-sampled ratio — recover red-only mitolysosomes):
  ✓ classify_mitolysosomes_by_ratio() now samples GFP/mCherry over each
      mCherry object's bright CORE (top pixels by mCherry) instead of the whole
      footprint. In GFP-dense tissue the footprint edges pick up reticular GFP,
      inflating the ratio so genuine red-only puncta fail the threshold. Core
      sampling removes that edge contamination.
  ✓ MITO_CORE_PERCENTILE     = 50    (new — 50=top half, 75=tighter, 0=old behaviour)

CHANGES IN v9 (nuclei watershed seeding — stop over-splitting nuclei):
  ✓ segment_nuclei() now uses _seeded_watershed(NUCLEI_PEAK_MIN_DIST) on the
      distance transform. local_maxima seeding split single nuclei into 2-3
      pieces (straight ridge lines); min-distance seeding gives one seed per
      nucleus while still splitting genuinely touching nuclei.
  ✓ NUCLEI_PEAK_MIN_DIST     = 15    (new — raise to merge, lower to separate)
  ✓ NUCLEI_DIST_SIGMA        = 2     (new)

CHANGES IN v8 (peak_local_max watershed seeding — split touching puncta):
  ✓ _seeded_watershed(): GFP and mCherry watersheds are now seeded with
      peak_local_max(min_distance) instead of morphology.local_maxima.
      local_maxima collapsed connected bright plateaus into one marker, so
      adjacent high-intensity puncta shared a basin and merged into a single
      object. peak_local_max enforces a minimum seed separation, giving each
      punctum its own basin -> finer, stricter outlines.
  ✓ GFP_PEAK_MIN_DIST        = 2     (new — strictness knob; smaller = finer)
  ✓ MCHERRY_PEAK_MIN_DIST    = 2     (new — strictness knob; smaller = finer)
  ✓ nuclei watershed unchanged (distance-transform seeding is appropriate there)

CHANGES IN v7 (multi-Otsu bright-class selection):
  ✓ _normalize_mcherry() — percentile-clip (1st / 99.5th) instead of min/max.
      Root cause of failure: min/max normalisation placed the Otsu threshold
      between true background and the dim reticular mCherry signal, so the
      entire mitochondrial network was captured as foreground and the sparse
      bright puncta (true mitolysosomes) were indistinguishable from it.
      Percentile-clip stretches the dim-reticular population to ~0.05-0.20
      and the bright puncta to ~0.80-1.0, giving Otsu a valid bimodal split.
  ✓ MCHERRY_OTSU_FACTOR      = 1.05  (was 1.50 — lower factor correct after
                                       clip normalisation; 1.50 would overshoot
                                       into the bright-puncta class)
  ✓ INTENSITY_PERCENTILE     = 15    (was 40  — captured objects are now
                                       genuinely bright puncta; 40th-percentile
                                       filter was calibrated for the old
                                       dim/dense population)
  ✓ GFP_OTSU_FACTOR          = 1.00  (unchanged — min/max works for GFP because
                                       the reticular network fills the field
                                       uniformly; no sparse-puncta problem)
  ✓ GFP_INTENSITY_PERCENTILE = 20    (unchanged)
  ✓ GFP adaptive guard       : only clamp high (>50 %, ×1.20)  (unchanged)
  ✓ mCherry adaptive guard   : only clamp high (>40 %, ×1.20)  (unchanged)
  ✓ mCherry_all object class (plain mCherry, no GFP-overlap filtering)
  ✓ Visualization: 8 individual JPG files (raw + segmentation per channel,
                   including mCherry_all)
  ✓ measure() method name preserved

NEW IN v3 (vs. v2):
  ✓ mCherry_all: plain mCherry segmentation with no GFP-overlap subtraction.
    Distinct from:
      mCherry        — all segmented mCherry objects
      Mitolysosomes  — mCherry objects with low GFP/mCherry intensity ratio
      mCherry_all    — identical to mCherry output, no GFP-based filtering

RATIO-BASED MITOLYSOSOME UPDATE (ported from FS051_ratio):
  ✓ Mitolysosome identification changed from spatial overlap (< 10 % GFP) to a
    per-object GFP/mCherry intensity ratio. For each mCherry object the mean GFP
    and mean mCherry intensities are sampled inside the object footprint on the
    RAW channels, a per-channel detector offset is subtracted, and objects with
    ratio < MITO_RATIO_THRESHOLD are called mitolysosomes.
  ✓ Every mCherry object now carries the continuous ratio + components in
    measurements_{stem}.csv (gfp_mean_sub, mcherry_mean_sub, gfp_mcherry_ratio,
    is_mitolysosome), so the threshold can be re-tuned post-hoc without
    re-segmenting.
  ✓ Per-image diagnostic ratio histogram saved to ratio_plots/.
  ✓ The Mitolysosomes object class and all downstream CSV outputs keep the same
    schema, so the aggregator and plotting scripts are unaffected.

Channels:
  C0  Nuclei   (DAPI / Hoechst)
  C1  GFP      (mitochondria)
  C2  mCherry  (mitolysosomes / lysosomes on mitochondria)

Segmentation approach (matched to CellProfiler output):
  Nuclei      : Robust Background  +  peak_local_max-seeded watershed
  GFP         : Otsu × GFP_OTSU_FACTOR  +  seeded watershed  +  absolute
                intensity floor (raw, noise-anchored — v12)
  mCherry     : multi-Otsu (keep top class)  +  small-spot booster (v11)  +
                seeded watershed  +  absolute intensity floor (raw — v12)
  Mitolysomes : mCherry objects whose background-subtracted GFP/mCherry
                intensity ratio (sampled over each object's bright mCherry
                CORE, v10) falls below the applied threshold — either the
                fixed MITO_RATIO_THRESHOLD or a guarded per-image auto-valley
                (v12). (mito-QC: lysosomal acidification quenches GFP but
                spares mCherry, so a mitolysosome reads "red-dominant" — a low
                GFP/mCherry ratio — independent of segmentation overlap.)
  mCherry_all : mCherry segmentation output (no GFP overlap filtering)

EFFECTIVE PARAMETERS — v12 (the actual running values; the per-version
CHANGES blocks below are HISTORY and may quote superseded numbers):
  GFP_OTSU_FACTOR           = 1.00
  USE_ABSOLUTE_INTENSITY    = True   (legacy percentile path off)
  GFP/MCHERRY_INTENSITY_ABS = None   → auto floor = bg_median + 3·1.4826·MAD
  INTENSITY_SNR_K           = 3.0    ⚠ CONFIRM (controls object inclusion)
  MCHERRY_SEGMENTATION      = 'spots'  (v13 LoG detector; 'watershed' = legacy)
  SPOT_DIAM_UM_MIN/MAX      = 0.25 / 1.60 µm   ⚠ CONFIRM against your puncta
  SPOT_LOG_THRESHOLD        = 0.12   ⚠ CONFIRM — the sensitivity knob
  SPOT_FOOTPRINT_SCALE      = 1.2    ⚠ CONFIRM — sets measured object area
  (legacy only) MCHERRY_MULTIOTSU_CLASSES = 3 , MCHERRY_UPPER_FACTOR = 1.0
  MCHERRY_MIN_SIZE          = 4  px² — diffraction-limited (0.10054 µm/px,
                                       mCherry λ_em≈0.61 µm, NA≈1.3–1.4);
                                       ⚠ confirm objective NA, raise if < 1.3
  MCHERRY_MAX_AREA          = 1500 px²
  MITO_CORE_PERCENTILE      = 50     ⚠ CONFIRM (core-sampling biases the ratio)
  MITO_RATIO_THRESHOLD      = 0.75   ⚠ CONFIRM — validate on the ratio
                                       histograms / set via the global-valley
                                       calibration helper, then lock it here
  MITO_MIN_MCHERRY_SUB      = 5.0    ⚠ CONFIRM (ratio-stability floor)
  MITO_AUTO_THRESHOLD       = True   (guarded; see caveat at the constant)
  ⚠ CONFIRM = a scientific choice that should be justified against your data /
  manual counts in the methods, not left at the ported default unexamined.

Key discovery:
  IMS files store images with very low actual pixel values (max ~500-700)
  inside a 16-bit container (max 65535).  Standard normalisation stretches
  this narrow range to 0–1, placing the Otsu threshold in the middle of
  real signal.  Multiplying Otsu by ~1.0 after normalisation by the image's
  own range gives the correct ~20–25 % foreground matching CellProfiler.

Output (per SLURM task, written to OUTPUT_FOLDER/data/chunked/):
  measurements_{stem}.csv          — per-object morphology (mCherry rows also
                                     carry gfp_mcherry_ratio + is_mitolysosome)
  processing_report_task{N}.txt    — full log for this task's chunk
  (ratio_plots/{stem}_GFPmCherry_ratio.jpg — per-image ratio histogram)

Combined files produced by aggregate_turso_outputs_FS050.py:
  all_measurements.csv
  object_counts.csv
  summary_statistics.csv

=============================================================================
  QUICK-START — edit the two paths below, then submit:
      sbatch runFumiTest_FS050_v3.job
=============================================================================
"""

# ── dependencies ─────────────────────────────────────────────────────────────
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path
from scipy import ndimage
from scipy.ndimage import generate_binary_structure
from skimage.feature import peak_local_max, blob_log
from skimage import io, measure, filters, morphology, exposure
from skimage.segmentation import clear_border, watershed, find_boundaries
import h5py
import re
import math
import time
import argparse
from datetime import datetime
import traceback

try:
    import hdf5plugin          # needed for compressed .ims files
except ImportError:
    print("WARNING: hdf5plugin not found — pip3 install hdf5plugin", flush=True)
import warnings
warnings.filterwarnings('ignore')

sns.set_style("whitegrid")
plt.rcParams['figure.dpi'] = 150

# ═══════════════════════════════════════════════════════════════════════════
#  !!  EDIT THESE TWO PATHS  !!
# ═══════════════════════════════════════════════════════════════════════════
INPUT_FOLDER  = "/home/suomifum/data/test/FS050/input"
OUTPUT_FOLDER = "/home/suomifum/data/test/FS050/FS050_v14"
# ═══════════════════════════════════════════════════════════════════════════


def parse_filename_info(filename: str) -> dict:
    """
    Extract metadata from filename for validation.
    Returns dict with timepoint, group, animal_id if found.
    """
    s = filename.strip()
    tp  = re.search(r'(?<![A-Za-z])(2w|6w|12w)(?![A-Za-z])',  s, re.I)
    grp = re.search(r'(?<![A-Za-z])(ctl|FD)(?![A-Za-z])',      s, re.I)
    aid = re.search(r'(SF\d+)',                                  s, re.I)
    
    return {
        'timepoint': tp.group(1).lower() if tp else None,
        'group': ('FD' if grp.group(1).upper() == 'FD' else 'ctl') if grp else None,
        'animal_id': aid.group(1).upper() if aid else None,
    }


class MitochondriaPipeline:
    """
    End-to-end pipeline: .ims → segmentation → measurements → CSV + PNG.
    """

    # ── microscope calibration (FS050) ───────────────────────────────────
    # Measured scale: 9.9466 px/µm  →  pixel size 0.10054 µm, 0.010108 µm²/px².
    # Used to anchor size floors to physical/optical limits rather than pixels.
    PIXELS_PER_UM = 9.9466
    UM_PER_PX     = 1.0 / 9.9466        # 0.10054 µm/px
    UM2_PER_PX2   = (1.0 / 9.9466) ** 2 # 0.010108 µm²/px²  (px²→µm² factor)

    # ── nuclei watershed seeding ────────────────────────────────────
    NUCLEI_PEAK_MIN_DIST     = 15     # v9: min px between nucleus seeds. Prevents one
                                     #   nucleus splitting into 2-3. RAISE to merge more
                                     #   (fewer splits); LOWER to separate touching nuclei.
    NUCLEI_DIST_SIGMA        = 2      # v9: Gaussian smoothing of the distance transform
                                     #   before peak finding (higher = fewer spurious peaks).
    # ── thresholds (Otsu correction factors) ─────────────────────────────
    GFP_OTSU_FACTOR          = 1.00   # Otsu correction factor for GFP foreground
    GFP_PEAK_MIN_DIST        = 1      # v8: min px between GFP watershed seeds (smaller = finer)
    MCHERRY_MULTIOTSU_CLASSES = 3    # v7: 3-class multi-Otsu → background | reticular | bright puncta
    MCHERRY_UPPER_FACTOR      = 1.0  # v7: multiply the upper multi-Otsu threshold.
                                     #   >1 stricter (fewer, brighter puncta); <1 more inclusive.
    MCHERRY_MAX_AREA          = 1500 # v7: raised from 314 — bright puncta are large (up to ~40 px
                                     #   diameter). The old 314 cap deleted them as oversized.
    MCHERRY_PEAK_MIN_DIST     = 1    # v8: min px between mCherry watershed seeds. This is the
                                     #   primary control for splitting touching puncta.
                                     #   Lower (1) = split aggressively; higher (3-4) = merge more.
    MCHERRY_SMALL_SPOT        = True # v11: enable tiny-punctum detection (small top-hat booster)
    MCHERRY_SMALL_SPOT_RADIUS = 2    # v11: top-hat radius (px) for tiny spots — keeps features < ~2*r px
    MCHERRY_SMALL_SPOT_FACTOR = 1.0  # v11: Otsu factor on the top-hat image; RAISE to reject noise,
                                     #   LOWER to catch dimmer/smaller tiny puncta

    # ── mCherry segmentation METHOD (v13) ────────────────────────────────
    # 'spots'     : Laplacian-of-Gaussian punctum detector (v13, DEFAULT)
    # 'watershed' : legacy multi-Otsu + top-hat + watershed (v7–v12)
    #
    # WHY v13 EXISTS. In a mito-QC tandem reporter mCherry labels the ENTIRE
    # mitochondrial network, not puncta. Thresholding it therefore returns the
    # reticular network, and a watershed seeded at every local maximum
    # (MCHERRY_PEAK_MIN_DIST = 1) shatters that continuous structure into
    # minimum-size fragments: real FS050 images gave ~54,000 "objects" per
    # 2048² frame, mean 3.7 px² — essentially every object at the 4 px² floor,
    # tiling 12 % of the field. Those are watershed artefacts, not organelles,
    # and every per-object mCherry metric derived from them (count, size,
    # eccentricity, intensity) measures the watershed rather than biology.
    #
    # A LoG detector instead finds maxima AT A CHOSEN SPATIAL SCALE. It cannot
    # fragment a network, because a network is not a blob at the punctum scale.
    # Seeds come from the LoG; footprints come from a watershed CONSTRAINED to
    # those seeds, so one punctum = one object.
    MCHERRY_SEGMENTATION      = 'spots'

    # ── LoG spot detector (v13) — specified in MICRONS and converted with the
    #    microscope calibration, so the numbers are physical, not pixel-magic ─
    SPOT_DIAM_UM_MIN          = 0.25 # smallest punctum accepted (≈ diffraction limit)
    SPOT_DIAM_UM_MAX          = 1.60 # largest punctum. Real FS050 mitolysosomes had median
                                     #   area 68 px² ≈ 0.94 µm equivalent diameter (max 354
                                     #   px² ≈ 2.1 µm). 1.6 µm keeps the bulk while rejecting
                                     #   large reticular patches. ⚠ CONFIRM against your data.
    SPOT_NUM_SIGMA            = 6    # scale-space samples between min and max
    SPOT_LOG_THRESHOLD        = 0.12 # ⚠ CONFIRM. LoG response floor on the [0,1]-normalised
                                     #   top-hat. This is THE sensitivity knob. On a synthetic
                                     #   network+puncta benchmark: 0.06 → recall 1.00/prec 0.29;
                                     #   0.12 → 1.00/0.88; 0.16 → 1.00/~1.00. Tune on YOUR data
                                     #   with validate_mito_pipeline_FS050.py (F1 vs manual
                                     #   annotation), then lock. RAISE to reject network nodes;
                                     #   LOWER to catch dim puncta.
    SPOT_OVERLAP              = 0.85 # v14.1: blobs overlapping more than this FRACTION are
                                     #   merged by blob_log (the smaller is dropped). The old
                                     #   0.50 merged tight clusters of 2–3 real puncta into one
                                     #   object (visible as a single large circle over a triplet),
                                     #   undercounting mitolysosomes and inflating object size.
                                     #   Benchmark (network + 200 puncta incl. 25 tight triplets):
                                     #   0.50 → recall 0.87, p95 area 69 px²; 0.85 → recall 0.99,
                                     #   p95 area 47 px². Stable above 0.85. ⚠ CONFIRM on your data;
                                     #   too high (→1.0) keeps near-duplicate detections.
    SPOT_FOOTPRINT_SCALE      = 1.2  # ⚠ CONFIRM (sets measured AREA). Each object's footprint is capped to SCALE × its own blob
                                     #   radius (r = σ√2). Prevents a punctum on a reticular ridge
                                     #   from growing along the ridge (inflating area, shifting the
                                     #   centroid). 1.0–1.5 is sensible; larger re-introduces leak.
    SPOT_TOPHAT_SCALE         = 1.5  # top-hat SE radius = SCALE × max punctum radius; suppresses
                                     #   the reticular network so only punctum-scale features remain
    SPOT_FOREGROUND_ABS       = None # absolute floor (raw units) on the top-hat image defining the
                                     #   punctum FOOTPRINT; None → noise-anchored auto floor
                                     #   (bg_median + INTENSITY_SNR_K·1.4826·MAD), same
                                     #   comparability logic as the v12 intensity floors

    # ── v14: LOCAL-ANNULUS BACKGROUND & CONTRAST ─────────────────────────
    # WHY. gfp_mean_sub subtracts a GLOBAL offset (1st percentile of the image),
    # which in liver is dark sinusoid lumen — not the tissue the punctum sits in.
    # A punctum's footprint therefore contains reticular-network GFP blurred in by
    # the PSF. Measured on FS050: pedestal = 0.385 × the image GFP median, with a
    # regression intercept of −2.5 (i.e. NO additive/autofluorescence component).
    # So ~38 % of the GFP inside any punctum is not that punctum's GFP, and a
    # fully quenched mitolysosome can never read below that floor. That single
    # fact explains the absent bimodality, the zero negative gfp_mean_sub values
    # across 338 images, and the zero-control artefact of an absolute cut.
    #
    # FIX. Measure GFP in an ANNULUS around each punctum (neighbouring objects
    # excluded) and use the LOCAL CONTRAST
    #       c = (obj_mean − annulus_mean) / annulus_mean
    # A quenched mitolysosome sits in GFP-rich surroundings with its own GFP
    # extinguished, so it is DARKER than its surround: c < 0. A healthy punctum
    # carries its own GFP on top of the local network: c > 0.
    # Because c SUBTRACTS the local level and then DIVIDES by it, it is immune to
    # an additive pedestal AND to multiplicative attenuation (lipid scattering)
    # simultaneously — no previous criterion was immune to both.
    MITO_CLASSIFIER          = 'contrast'  # 'contrast' (v14) | 'ratio' (v10–v13, legacy)
    ANNULUS_GAP_UM           = 0.30  # gap between object edge and annulus start; must exceed
                                     #   the PSF radius (~0.22 µm) so punctum light does not
                                     #   bleed into its own background estimate
    ANNULUS_WIDTH_UM         = 0.60  # radial width of the annulus
    ANNULUS_MIN_PX           = 20    # need at least this many valid annulus pixels, else the
                                     #   object's contrast is NaN (excluded, not guessed)
    ANNULUS_EXCLUDE_NEIGHBOURS = True  # never sample another punctum as "background"
    GFP_CONTRAST_THRESHOLD   = 0.86  # ⚠ CONFIRM — calibrate the valley on YOUR data.
                                     #   Mitolysosome if gfp_contrast < this. NOTE: a quenched
                                     #   punctum does NOT reach c<0: its footprint still contains
                                     #   network GFP comparable to the annulus, so the quenched
                                     #   mode sits near c≈0 while the healthy mode sits near
                                     #   c≈+2.3. A cut at 0.0 therefore MISSES most mitolysosomes
                                     #   (benchmark recall 0.68); the Otsu valley (0.86) gave
                                     #   recall 1.00, precision 1.00. Because contrast should be
                                     #   genuinely bimodal (benchmark separation 3.5σ), fit the
                                     #   valley per dataset and lock it rather than trusting 0.86.
    MCHERRY_CONTRAST_MIN     = 0.20  # a punctum must be genuinely mCherry-bright relative to
                                     #   its surround; rejects network nodes. ⚠ CONFIRM.

    MCHERRY_MIN_SIZE          = 4    # v12: DIFFRACTION-LIMITED floor. A real punctum cannot appear
                                     #   smaller than the microscope PSF, so anything below one
                                     #   diffraction-limited spot is noise. Lateral PSF FWHM ≈
                                     #   0.51·λ_em/NA; for mCherry (λ_em≈0.610 µm) and this
                                     #   calibration (0.10054 µm/px) the min disk-area floor is:
                                     #        NA 1.4 → 3.8 px²   NA 1.3 → 4.5 px²   NA 1.2 → 5.2 px²
                                     #        NA 1.0 → 7.5 px²   NA 0.8 → 11.8 px²
                                     #   4 px² matches a high-NA oil objective (NA≥1.3); the 0.10 µm
                                     #   pixel Nyquist-samples ~0.24 µm resolution, consistent with
                                     #   NA≈1.3–1.4. ⚠ If your objective NA < 1.3, raise per the table.
                                     #   Enforced in BOTH remove_small_objects and the size filter.

    # ── object intensity filtering  (v12: ABSOLUTE, not percentile) ───────
    # WHY THE CHANGE: the old per-image percentile cut (bottom 50 % by
    # intensity) always removes the same FRACTION of DETECTED objects in every
    # image, regardless of signal quality. If ctl and FD differ in object
    # brightness or density — often the phenotype itself — a fixed percentile
    # removes a different population in each group and can create or mask a
    # group difference. An absolute floor in RAW detector units, anchored to
    # the image NOISE (offset + K·MAD), is comparable across images because it
    # tracks the noise floor, not the object-count distribution.
    #
    # Both GFP and mCherry are now filtered on their RAW channels (the GFP
    # filter previously ran on the min/max-normalised image, itself a per-image
    # rescale that defeats an absolute cut).
    USE_ABSOLUTE_INTENSITY   = True   # v12. False → legacy percentile path below.
    GFP_INTENSITY_ABS        = None   # explicit raw-unit floor; None → auto (offset + K·MAD)
    MCHERRY_INTENSITY_ABS    = None   # explicit raw-unit floor; None → auto (offset + K·MAD)
    INTENSITY_SNR_K          = 3.0    # keep object if mean_raw ≥ bg_median + K·(1.4826·MAD)
    INTENSITY_NOISE_PCTL     = 50     # pixels ≤ this raw percentile define the "background" for noise
    # --- STRONGEST comparability: after one calibration pass, replace the two
    #     *_INTENSITY_ABS None values with a single fixed number derived from
    #     the whole dataset, so the cut is identical for every image/group. ---
    #
    # legacy percentile fallback (used only if USE_ABSOLUTE_INTENSITY = False):
    GFP_INTENSITY_PERCENTILE = 50
    INTENSITY_PERCENTILE     = 50

    # ── mitolysosome identification by GFP/mCherry intensity ratio ────────
    # A mitolysosome (acidified, GFP-quenched mito-QC reporter) reads as
    # mCherry-dominant: a LOW GFP/mCherry ratio. The ratio is computed per
    # mCherry object on background-subtracted mean intensities. Subtract only
    # the detector offset (low percentile of the raw channel) so the pervasive
    # reticular GFP signal is preserved — a tissue-median or top-hat background
    # over-subtracts GFP and biases the ratio.
    # v7 re-tune: the multi-Otsu segmentation now feeds only bright mCherry-
    # dominant puncta to the classifier (not the old dim reticular fragments).
    # That enriched population shifts the GFP/mCherry ratio distribution down
    # (larger mCherry denominator), so the threshold is lowered to stay specific
    # to genuinely GFP-quenched objects, and the mCherry floor is raised so it
    # still acts as a ratio-stability gate rather than a no-op.
    MITO_RATIO_THRESHOLD    = 0.75   # ⚠ CONFIRM. Fixed fallback cut on GFP/mCherry ratio; a
                                     #   mitolysosome (GFP-quenched) has a LOW ratio. Value ported
                                     #   from FS051 — validate on YOUR ratio histograms or set it
                                     #   from the global-valley helper, then lock it here. Used when
                                     #   the auto-valley is disabled or rejected as non-bimodal.
    MITO_MIN_MCHERRY_SUB    = 5.0    # ⚠ CONFIRM. Min background-subtracted mCherry (ratio-stability
                                     #   gate: excludes the dim edge of the puncta set where the
                                     #   ratio denominator is unreliable). Ported default.
    RATIO_OFFSET_PERCENTILE = 1.0    # per-channel offset = this percentile of raw
    MITO_CORE_PERCENTILE    = 50     # v10: sample the GFP/mCherry ratio over each object's
                                     #   bright mCherry core (pixels >= this percentile of the
                                     #   object's mCherry). Removes reticular-GFP edge
                                     #   contamination that hides red-only puncta.
                                     #   50 = top half; 75 = tighter core; 0 = whole footprint.

    # ── auto ("histogram-valley") mitolysosome threshold ──────────────────
    # v12: enabled and GUARDED. Otsu on log2(ratio) of eligible objects finds
    # the valley between the GFP-quenched (mitolysosome) and GFP-retaining
    # populations. It is only ACCEPTED when the split is plausibly bimodal —
    # otherwise Otsu returns a meaningless cut on a unimodal distribution — and
    # falls back to MITO_RATIO_THRESHOLD. The threshold actually used is logged
    # per image and drawn on the diagnostic histogram.
    #
    # CAVEAT (comparability): a PER-IMAGE valley re-introduces per-image
    # adaptivity, the same concern as the old percentile filters. For the
    # production ctl-vs-FD run, prefer a SINGLE dataset-wide valley: use this
    # mode as a calibration pass, pool gfp_mcherry_ratio across all objects in
    # all_measurements.csv, fit one global valley, then set MITO_AUTO_THRESHOLD
    # = False and MITO_RATIO_THRESHOLD = <that value> so every image is cut
    # identically. (Ask me for the global-valley helper.)
    MITO_AUTO_THRESHOLD     = True   # v12: on (guarded). False = fixed MITO_RATIO_THRESHOLD.
    MITO_AUTO_MIN_N         = 30     # need ≥ this many eligible objects to attempt a valley
    MITO_AUTO_BAND          = (0.02, 2.0)  # wide sanity backstop on the valley ratio (reject
                                     #   degenerate/implausible cuts; the real test is the
                                     #   separation statistic below, so this stays permissive —
                                     #   a genuinely deep-quench valley can sit well below 0.2)
    MITO_AUTO_MIN_SIDE      = 0.05   # each side must hold ≥ this fraction (avoid a 1-object "mode")
    MITO_AUTO_MIN_SEP       = 2.0    # BIMODALITY TEST: standardized gap between the two sub-cluster
                                     #   means of log2(ratio), in units of pooled within-cluster SD.
                                     #   Otsu always splits even a unimodal blob ~50/50, so a side-
                                     #   fraction test can't detect bimodality; this can. Accept the
                                     #   valley only when |mean_hi − mean_lo| ≥ SEP·(sd_lo + sd_hi).
                                     #   ~2 = clearly separated modes; raise to be stricter.

    def __init__(self, input_folder: str, output_folder: str):
        self.input_folder  = Path(input_folder)
        self.output_folder = Path(output_folder)

        for sub in ['channels', 'segmentation', 'data', 'data/chunked', 'ratio_plots']:
            (self.output_folder / sub).mkdir(parents=True, exist_ok=True)

        self.channel_names = {0: 'Nuclei', 1: 'GFP', 2: 'mCherry'}
        self.results: pd.DataFrame | None = None

        # Threshold actually applied on the most recent image (for the
        # diagnostic ratio plot / logging). Set inside classify_mitolysosomes.
        self.last_mito_threshold = self.MITO_RATIO_THRESHOLD
        self.last_thr_source     = "fixed"
        
        # Track processing statistics
        self.processed_files = []
        self.failed_files = []
        self.processing_log = []

    # ──────────────────────────────────────────────────────────────────────
    #  FILE I/O
    # ──────────────────────────────────────────────────────────────────────

    def load_ims(self, filepath: Path) -> list | None:
        """Load 3-channel .ims (HDF5) file, return list of 2-D numpy arrays."""
        try:
            with h5py.File(filepath, 'r') as f:
                tp = f['DataSet']['ResolutionLevel 0']['TimePoint 0']
                channels = []
                for i in range(3):
                    data = tp[f'Channel {i}']['Data'][:]
                    channels.append(
                        np.max(data, axis=0) if data.ndim == 3 else data
                    )
                self.log(f"  Loaded: {filepath.name}  "
                        f"shape={channels[0].shape}  dtype={channels[0].dtype}")
                return channels
        except Exception as exc:
            self.log(f"  ERROR loading {filepath.name}: {exc}", is_error=True)
            return None

    def save_channel_tifs(self, channels: list, stem: str) -> None:
        """Export each channel as 16-bit .tif (normalized to 0–65535)."""
        for i, ch in enumerate(channels):
            norm = exposure.rescale_intensity(
                ch, in_range=(ch.min(), ch.max()),
                out_range=(0, 65535)
            ).astype(np.uint16)
            out = self.output_folder / 'channels' / f'{stem}_C{i}_{self.channel_names[i]}.tif'
            io.imsave(out, norm, check_contrast=False)

    def save_visualization(self, channels, labels: dict, stem: str) -> None:
        """
        Save individual JPG files for each channel — one raw image and one
        segmentation overlay per channel.  Produces 8 files per image:

          {stem}_C0_Nuclei_raw.jpg
          {stem}_C0_Nuclei_segmentation.jpg
          {stem}_C1_GFP_raw.jpg
          {stem}_C1_GFP_segmentation.jpg
          {stem}_C2_mCherry_raw.jpg
          {stem}_C2_mCherry_segmentation.jpg
          {stem}_C2_mCherry_all_raw.jpg
          {stem}_C2_mCherry_all_segmentation.jpg

        Segmentation overlay mapping:
          C0 Nuclei      → Nuclei labels
          C1 GFP         → GFP labels
          C2 mCherry     → Mitolysosomes labels  (low GFP/mCherry ratio)
          C2 mCherry_all → mCherry_all labels    (plain mCherry, no GFP filter)
        """
        seg_dir = self.output_folder / 'segmentation'

        channel_map = [
            (0, 'Nuclei',      'Nuclei'),
            (1, 'GFP',         'GFP'),
            (2, 'mCherry',     'Mitolysosomes'),
            (2, 'mCherry_all', 'mCherry_all'),
        ]

        for ch_idx, ch_name, lbl_key in channel_map:
            raw  = channels[ch_idx]
            norm = exposure.rescale_intensity(raw.astype(float), out_range=(0.0, 1.0))

            # raw channel
            fig, ax = plt.subplots(1, 1, figsize=(8, 8))
            ax.imshow(norm, cmap='gray')
            ax.set_title(f'C{ch_idx}  {ch_name}', fontsize=13)
            ax.axis('off')
            plt.tight_layout(pad=0.5)
            out_raw = seg_dir / f'{stem}_C{ch_idx}_{ch_name}_raw.jpg'
            plt.savefig(out_raw, dpi=150, bbox_inches='tight',
                        format='jpeg', pil_kwargs={'quality': 92})
            plt.close()

            # segmentation overlay
            lbl = labels[lbl_key]
            fig, ax = plt.subplots(1, 1, figsize=(8, 8))
            ax.imshow(norm, cmap='gray')
            if lbl.max() > 0:
                bounds  = find_boundaries(lbl, mode='thick')
                overlay = np.zeros((*lbl.shape, 4), dtype=float)
                overlay[bounds] = [1, 1, 0, 0.7]  # yellow RGBA
                ax.imshow(overlay)
            n_objects = int(lbl.max())
            ax.set_title(f'{lbl_key} ({n_objects} objects)', fontsize=13)
            ax.axis('off')
            plt.tight_layout(pad=0.5)
            out_seg = seg_dir / f'{stem}_C{ch_idx}_{ch_name}_segmentation.jpg'
            plt.savefig(out_seg, dpi=150, bbox_inches='tight',
                        format='jpeg', pil_kwargs={'quality': 92})
            plt.close()

            self.log(f"  Saved: {out_raw.name}  +  {out_seg.name}")

    # ──────────────────────────────────────────────────────────────────────
    #  SEGMENTATION
    # ──────────────────────────────────────────────────────────────────────

    def _seeded_watershed(self, iws: np.ndarray, binary: np.ndarray,
                          min_distance: int) -> np.ndarray:
        """
        Watershed seeded with peak_local_max markers.

        Replaces morphology.local_maxima seeding, which collapses connected
        bright plateaus into a single marker and therefore merges touching
        puncta into one object.  peak_local_max enforces a minimum separation
        (min_distance) between seeds, so each punctum gets its own basin.

        min_distance is the strictness knob:
          smaller  -> more seeds  -> finer segmentation, splits touching objects
          larger   -> fewer seeds -> coarser segmentation, allows merging
        """
        lbl    = measure.label(binary)
        coords = peak_local_max(iws, min_distance=min_distance,
                                labels=lbl, exclude_border=False)
        seeds  = np.zeros(iws.shape, dtype=bool)
        if len(coords):
            seeds[tuple(coords.T)] = True
        marks = measure.label(seeds)
        if marks.max() == 0:            # fallback: one seed region per component
            marks = lbl
        return watershed(-iws, marks, mask=binary)

    def segment_nuclei(self, channel: np.ndarray) -> np.ndarray:
        """
        Robust Background thresholding + shape-based watershed.
        v9: watershed seeded with peak_local_max(NUCLEI_PEAK_MIN_DIST) to stop
        single nuclei being over-split into 2-3 objects.
        Size range: 200–20,000 px².
        """
        self.log("  [1/5] Nuclei  (Robust Background)...")

        img = filters.gaussian(self._normalize(channel), sigma=3.0)

        # Robust background: trimmed mean + 2.2 × MAD
        px      = np.sort(img.ravel())
        trimmed = px[int(len(px)*0.01) : int(len(px)*0.95)]
        mad     = np.median(np.abs(trimmed - np.median(trimmed)))
        thresh  = trimmed.mean() + 2.2 * mad * 1.4826

        binary = img > thresh
        binary = morphology.remove_small_objects(binary, min_size=50)
        binary = ndimage.binary_fill_holes(binary)
        binary = clear_border(binary)
        if binary.sum() == 0:
            return np.zeros_like(channel, dtype=np.int32)

        # v9: seed the shape-based watershed with peak_local_max(min_distance)
        # instead of morphology.local_maxima. local_maxima returned every bump in
        # the distance transform as a seed, so an irregular nucleus (or its internal
        # DAPI texture) produced several seeds and the watershed split one nucleus
        # into 2-3 pieces with a straight ridge line between them. Enforcing a
        # minimum seed separation keeps one seed per nucleus while still splitting
        # genuinely touching nuclei (whose centres are farther apart).
        dist    = filters.gaussian(ndimage.distance_transform_edt(binary),
                                   sigma=self.NUCLEI_DIST_SIGMA)
        labeled = self._seeded_watershed(dist, binary, self.NUCLEI_PEAK_MIN_DIST)

        # fill holes inside each nucleus
        for r in measure.regionprops(labeled):
            filled = ndimage.binary_fill_holes(labeled == r.label)
            labeled[filled] = r.label

        filtered = np.zeros_like(labeled, dtype=np.int32)
        k = 1
        for r in measure.regionprops(labeled):
            if 200 <= r.area <= 20000:
                filtered[labeled == r.label] = k
                k += 1

        self.log(f"    ✓ Nuclei: {k-1}")
        return filtered

    def segment_gfp(self, channel: np.ndarray) -> np.ndarray:
        """
        Otsu × GFP_OTSU_FACTOR  →  ~25 % foreground.
        Intensity-based watershed (sigma=0.5).
        Post-filter: remove bottom INTENSITY_PERCENTILE % by mean intensity.
        Size range: 3–314 px²  (diameter 2–20 px, matching CellProfiler).
        """
        self.log("  [2/5] GFP  (Otsu × {:.2f} + intensity filter)...".format(
              self.GFP_OTSU_FACTOR))

        img       = filters.gaussian(self._normalize(channel), sigma=0.5)
        thresh    = max(filters.threshold_otsu(img) * self.GFP_OTSU_FACTOR, 0.003)
        binary    = img > thresh
        pct       = 100 * binary.mean()
        self.log(f"    threshold={thresh:.4f}  fg={pct:.1f}%")

        # NOTE: for dim GFP images pct can be naturally low -- do NOT lower
        # the threshold to compensate; that picks up dim background signal.
        # Only clamp when foreground is implausibly high (>50 %).
        if pct > 50:
            thresh = filters.threshold_otsu(img) * 1.20
            binary = img > thresh
            self.log(f"    High fg → retry ×1.20  fg={100*binary.mean():.1f}%")

        binary = morphology.remove_small_objects(binary, min_size=3)

        if binary.sum() == 0:
            return np.zeros_like(channel, dtype=np.int32)

        iws     = filters.gaussian(img, sigma=0.5)
        labeled = self._seeded_watershed(iws, binary, self.GFP_PEAK_MIN_DIST)
        self.log(f"    watershed objects: {labeled.max():,}")

        # size filter
        filtered = np.zeros_like(labeled, dtype=np.int32)
        k = 1
        for r in measure.regionprops(labeled):
            if 3 <= r.area <= 314:
                filtered[labeled == r.label] = k
                k += 1

        # intensity filter — v12: absolute floor on the RAW channel (comparable
        # across images), replacing the per-image percentile on the normalised img
        if self.USE_ABSOLUTE_INTENSITY:
            cutoff = self._intensity_floor(channel.astype(float), self.GFP_INTENSITY_ABS)
            self.log(f"    intensity floor (raw, {'fixed' if self.GFP_INTENSITY_ABS is not None else 'auto'}): {cutoff:.2f}")
            filtered = self._apply_intensity_floor(filtered, channel.astype(float), cutoff)
        else:
            filtered = self._intensity_filter(filtered, img, self.GFP_INTENSITY_PERCENTILE)

        self.log(f"    ✓ GFP: {int(filtered.max()):,} objects")
        return filtered

    def segment_mcherry(self, channel: np.ndarray) -> np.ndarray:
        """v13 dispatcher: LoG spot detector (default) or the legacy watershed."""
        if getattr(self, 'MCHERRY_SEGMENTATION', 'spots') == 'spots':
            return self.segment_mcherry_spots(channel)
        return self.segment_mcherry_watershed(channel)

    # ── v13: Laplacian-of-Gaussian punctum detector ──────────────────────
    def _um_to_px(self, um: float) -> float:
        return float(um) * self.PIXELS_PER_UM

    def segment_mcherry_spots(self, channel: np.ndarray) -> np.ndarray:
        """
        Detect mCherry PUNCTA (not the reticular network) with a scale-selective
        Laplacian-of-Gaussian detector, then grow one footprint per punctum.

        Pipeline:
          1. White top-hat with a structuring element LARGER than the biggest
             punctum → removes the slowly-varying reticular network, keeps
             punctum-scale features. (This is the step that makes the network
             un-fragmentable: it is simply gone by the time we segment.)
          2. LoG blob detection over a scale range set by SPOT_DIAM_UM_MIN/MAX.
             Each blob is ONE punctum; a network cannot be a blob at this scale.
          3. Footprint mask = top-hat above a noise-anchored absolute floor.
          4. Watershed seeded ONLY at the LoG peaks, masked to the footprint →
             exactly one labelled object per detected punctum. Regions of the
             mask with no seed (network remnants) are discarded.
          5. Diffraction-limited min size and a physical max size.

        Returns a label image (int32), relabelled 1..K.
        """
        img = channel.astype(float)

        r_min = self._um_to_px(self.SPOT_DIAM_UM_MIN) / 2.0
        r_max = self._um_to_px(self.SPOT_DIAM_UM_MAX) / 2.0
        se_r = max(2, int(np.ceil(r_max * self.SPOT_TOPHAT_SCALE)))
        self.log(f"    spot detector: r={r_min:.2f}-{r_max:.2f} px, top-hat SE r={se_r} px")

        # 1. suppress the reticular network
        th = morphology.white_tophat(img, morphology.disk(se_r))

        # 2. LoG blobs (sigma = r / sqrt(2) in 2D)
        rng = float(th.max() - th.min())
        if rng <= 0:
            self.log("    ✓ mCherry: 0 objects (flat top-hat)")
            return np.zeros(img.shape, dtype=np.int32)
        thn = (th - th.min()) / rng
        blobs = blob_log(thn,
                         min_sigma=r_min / np.sqrt(2),
                         max_sigma=r_max / np.sqrt(2),
                         num_sigma=self.SPOT_NUM_SIGMA,
                         threshold=self.SPOT_LOG_THRESHOLD,
                         overlap=self.SPOT_OVERLAP,
                         exclude_border=False)
        self.log(f"    LoG blobs detected: {len(blobs):,}")
        if len(blobs) == 0:
            self.log("    ✓ mCherry: 0 objects")
            return np.zeros(img.shape, dtype=np.int32)

        # 3. footprint mask from a noise-anchored absolute floor on the top-hat
        floor = self._intensity_floor(th, self.SPOT_FOREGROUND_ABS)
        fg = th >= floor
        fg = morphology.remove_small_objects(fg, self.MCHERRY_MIN_SIZE)
        self.log(f"    footprint floor (top-hat units): {floor:.2f}; "
                 f"foreground {100*fg.mean():.2f}% of frame")

        # 4. one seed per blob, only where the footprint agrees.
        #    Each footprint is also CAPPED to its own blob scale: without this,
        #    a punctum sitting on a reticular ridge grows along the ridge, which
        #    both inflates its area and drags the centroid off the punctum.
        seeds = np.zeros(img.shape, dtype=np.int32)
        allowed = np.zeros(img.shape, dtype=bool)
        H, W = img.shape
        yy_g, xx_g = np.ogrid[:H, :W]
        k = 1
        for y, x, s in blobs:
            yy, xx = int(round(y)), int(round(x))
            if not fg[yy, xx] or seeds[yy, xx] != 0:
                continue
            seeds[yy, xx] = k
            k += 1
            r_b = float(s) * np.sqrt(2) * self.SPOT_FOOTPRINT_SCALE
            r_b = min(r_b, r_max * self.SPOT_FOOTPRINT_SCALE)
            y0, y1 = max(0, yy - int(r_b) - 1), min(H, yy + int(r_b) + 2)
            x0, x1 = max(0, xx - int(r_b) - 1), min(W, xx + int(r_b) + 2)
            sub = ((yy_g[y0:y1] - yy) ** 2 + (xx_g[:, x0:x1] - xx) ** 2) <= r_b ** 2
            allowed[y0:y1, x0:x1] |= sub
        if k == 1:
            self.log("    ✓ mCherry: 0 objects (no blob inside foreground)")
            return np.zeros(img.shape, dtype=np.int32)
        fg = fg & allowed
        labeled = watershed(-th, seeds, mask=fg)

        # 5. physical size window
        max_area = int(np.pi * (r_max ** 2) * 1.5)   # allow 50 % over a perfect disk
        filtered = np.zeros_like(labeled, dtype=np.int32)
        n = 1
        for r in measure.regionprops(labeled):
            if self.MCHERRY_MIN_SIZE <= r.area <= max_area:
                filtered[labeled == r.label] = n
                n += 1

        self.log(f"    ✓ mCherry (spots): {int(filtered.max()):,} objects "
                 f"(max_area {max_area} px²)")
        return filtered

    def segment_mcherry_watershed(self, channel: np.ndarray) -> np.ndarray:
        """
        LEGACY (v7–v12). Retained for comparison / reproducibility only.
        Known failure mode: fragments the reticular network into ~10^4
        minimum-size objects per frame. Do not use for quantification.

        v7: multi-Otsu 3-class thresholding — keep only the brightest class.

        Why v3-v6 all failed to capture the bright puncta:
          1. SIZE CAP BUG (present since v3): the size filter kept only objects
             with area <= 314 px2.  The bright mitolysosome puncta are large
             (15-40 px diameter, i.e. 200-1250 px2), so they were DELETED as
             oversized, while the tiny reticular fragments (all < 314) survived.
          2. TOP-HAT (v5-v6) made it worse: white_tophat(disk(8)) removes
             structures LARGER than the structuring element, which subtracted the
             bright blobs away before they could be detected.

        v7 strategy — select the bright class directly, keep large objects:
          1. Normalise (percentile-clip removes hot pixels but keeps the bright
             puncta as the top intensity mode).
          2. Multi-Otsu with 3 classes finds BOTH histogram valleys:
                background | dim reticular | bright puncta
             Keep everything above the UPPER threshold -> bright puncta only.
             This ignores the reticular network without needing a top-hat.
          3. Watershed splits touching puncta.
          4. Size filter with a RAISED cap (MCHERRY_MAX_AREA = 1500) so large
             bright blobs survive.
          5. Intensity filter on the RAW channel (low percentile — multi-Otsu has
             already selected the bright class, so heavy filtering is unnecessary).

        Tuning parameters:
          MCHERRY_UPPER_FACTOR   — primary control. >1 = stricter (only the very
                                   brightest puncta); <1 = more inclusive.
          MCHERRY_MAX_AREA       — raise further if the largest puncta are cut.
          MCHERRY_MULTIOTSU_CLASSES — 3 is correct for background/reticular/puncta;
                                   use 2 only if the reticular signal is absent.
        """
        self.log(
            "  [3/5] mCherry  (multi-Otsu {:d}-class, keep top class)...".format(
                self.MCHERRY_MULTIOTSU_CLASSES))

        # ── Step 1: normalise (hot-pixel-robust) ──────────────────────────
        img = filters.gaussian(self._normalize_mcherry(channel), sigma=0.5)

        # ── Step 2: multi-Otsu → keep only the brightest class ────────────
        # 3 classes yield 2 thresholds: [background|reticular], [reticular|puncta].
        # Keep pixels above the UPPER threshold = bright puncta only.
        try:
            thr   = filters.threshold_multiotsu(img, classes=self.MCHERRY_MULTIOTSU_CLASSES)
            upper = float(thr[-1]) * self.MCHERRY_UPPER_FACTOR
            binary = img > upper
            self.log(f"    multi-Otsu thresholds={np.round(thr, 4)}  "
                     f"upper(x{self.MCHERRY_UPPER_FACTOR})={upper:.4f}")
        except Exception as e:
            # Fallback: single high Otsu (e.g. image with too few grey levels)
            upper  = filters.threshold_otsu(img) * 1.50
            binary = img > upper
            self.log(f"    multi-Otsu failed ({e}) -> single Otsu x1.50={upper:.4f}")

        pct = 100 * binary.mean()
        self.log(f"    fg={pct:.1f}%")

        # ── Step 2b: tiny-punctum booster (small-radius white top-hat) ────
        # multi-Otsu keeps only the brightest class, so tiny red-only puncta that
        # are dimmer than the large aggregates fall into the middle (reticular)
        # class and are missed. A SMALL-radius white top-hat isolates compact
        # bright spots (features smaller than ~2*radius px) regardless of the local
        # baseline; thresholding it recovers the tiny puncta. It is UNIONED with the
        # multi-Otsu mask, so the reticular network is still excluded (unlike the
        # v5/v6 mistake of using a large top-hat as the sole detector).
        if self.MCHERRY_SMALL_SPOT:
            th = morphology.white_tophat(
                img, footprint=morphology.disk(self.MCHERRY_SMALL_SPOT_RADIUS))
            if th.max() > 0:
                th_thr = filters.threshold_otsu(th) * self.MCHERRY_SMALL_SPOT_FACTOR
                small  = th > th_thr
                added  = int((small & ~binary).sum())
                binary = binary | small
                self.log(f"    small-spot booster: +{added:,} px "
                         f"(tophat r={self.MCHERRY_SMALL_SPOT_RADIUS}, thr={th_thr:.4f})")

        binary = morphology.remove_small_objects(binary, min_size=self.MCHERRY_MIN_SIZE)

        if binary.sum() == 0:
            return np.zeros_like(channel, dtype=np.int32)

        # ── Step 3: watershed separation of touching puncta ───────────────
        iws     = filters.gaussian(img, sigma=0.5)
        labeled = self._seeded_watershed(iws, binary, self.MCHERRY_PEAK_MIN_DIST)
        self.log(f"    watershed objects: {labeled.max():,}")

        # ── Step 4: size filter (min from MCHERRY_MIN_SIZE, raised cap) ────
        # v12: lower bound now uses MCHERRY_MIN_SIZE (was hardcoded 1) so tiny
        # noise objects are excluded consistently with remove_small_objects.
        filtered = np.zeros_like(labeled, dtype=np.int32)
        k = 1
        for r in measure.regionprops(labeled):
            if self.MCHERRY_MIN_SIZE <= r.area <= self.MCHERRY_MAX_AREA:
                filtered[labeled == r.label] = k
                k += 1

        # ── Step 5: intensity filter on the RAW channel ───────────────────
        # v12: absolute noise-anchored floor (comparable across images) instead
        # of the per-image bottom-percentile cut.
        if self.USE_ABSOLUTE_INTENSITY:
            cutoff = self._intensity_floor(channel.astype(float), self.MCHERRY_INTENSITY_ABS)
            self.log(f"    intensity floor (raw, {'fixed' if self.MCHERRY_INTENSITY_ABS is not None else 'auto'}): {cutoff:.2f}")
            filtered = self._apply_intensity_floor(filtered, channel.astype(float), cutoff)
        else:
            filtered = self._intensity_filter(filtered, channel.astype(float), self.INTENSITY_PERCENTILE)

        self.log(f"    ✓ mCherry: {int(filtered.max()):,} objects")
        return filtered

    def _core_means(self, labeled, gfp_sub, mch_sub, n, pct):
        """
        Per-object mean GFP and mCherry computed over each object's bright
        mCherry CORE — the pixels at or above the pct-th percentile of that
        object's mCherry intensity (i.e. the top (100-pct)% brightest pixels).

        Rationale: a mitolysosome punctum is embedded in the dense reticular
        GFP network, so averaging GFP over the whole mCherry footprint picks up
        neighbouring GFP at the object's edges and inflates the ratio. Sampling
        only the bright mCherry core (where a true mitolysosome's GFP is most
        quenched) removes that edge contamination and sharpens the GFP/mCherry
        contrast without changing the interpretable ratio threshold.
        """
        fg   = labeled > 0
        df   = pd.DataFrame({
            'lab': labeled[fg].astype(np.int64),
            'gfp': gfp_sub[fg].astype(float),
            'mch': mch_sub[fg].astype(float),
        })
        # per-object mCherry percentile cutoff, broadcast back to pixels
        cut  = df.groupby('lab')['mch'].transform(
            lambda x: np.percentile(x, pct))
        core = df[df['mch'] >= cut]
        gsum = core.groupby('lab')['gfp'].mean()
        msum = core.groupby('lab')['mch'].mean()
        gfp_mean = np.zeros(n, dtype=float)
        mch_mean = np.zeros(n, dtype=float)
        gfp_mean[gsum.index.values] = gsum.values
        mch_mean[msum.index.values] = msum.values
        return gfp_mean, mch_mean

    # ── v14: local-annulus background & contrast ─────────────────────────
    def compute_local_contrast(self, labels: np.ndarray, gfp: np.ndarray,
                               mch: np.ndarray) -> pd.DataFrame:
        """
        For each labelled punctum, measure the LOCAL background in an annulus
        around it and return the contrast in both channels.

            annulus = dilate(obj, r_out) \\ dilate(obj, r_in)
                      minus every other object's pixels (neighbour exclusion)
            c = (obj_mean − annulus_mean) / annulus_mean

        The gap (r_in) exceeds the PSF radius so the punctum's own light does
        not contaminate its background estimate. Objects whose annulus has
        fewer than ANNULUS_MIN_PX valid pixels get NaN rather than a guess.

        Work is done on a padded bbox crop per object, so cost scales with the
        number of puncta (~150/frame), not the frame area.
        """
        out = []
        if labels.max() == 0:
            return pd.DataFrame(columns=['label', 'gfp_annulus_mean',
                                         'mcherry_annulus_mean',
                                         'gfp_contrast', 'mcherry_contrast'])

        r_in = max(1, int(round(self.ANNULUS_GAP_UM * self.PIXELS_PER_UM)))
        r_out = r_in + max(1, int(round(self.ANNULUS_WIDTH_UM * self.PIXELS_PER_UM)))
        self.log(f"    annulus: gap={r_in} px, outer={r_out} px "
                 f"({self.ANNULUS_GAP_UM} / {self.ANNULUS_GAP_UM + self.ANNULUS_WIDTH_UM} µm)")
        se_in, se_out = morphology.disk(r_in), morphology.disk(r_out)
        H, W = labels.shape
        occupied = labels > 0            # all puncta, for neighbour exclusion

        for r in measure.regionprops(labels):
            y0, x0, y1, x1 = r.bbox
            py0, px0 = max(0, y0 - r_out - 1), max(0, x0 - r_out - 1)
            py1, px1 = min(H, y1 + r_out + 1), min(W, x1 + r_out + 1)
            sub_lab = labels[py0:py1, px0:px1]
            obj = sub_lab == r.label
            outer = morphology.binary_dilation(obj, se_out)
            inner = morphology.binary_dilation(obj, se_in)
            ann = outer & ~inner
            if self.ANNULUS_EXCLUDE_NEIGHBOURS:
                ann &= ~occupied[py0:py1, px0:px1]

            if ann.sum() < self.ANNULUS_MIN_PX:
                g_ann = m_ann = np.nan
            else:
                g_ann = float(gfp[py0:py1, px0:px1][ann].mean())
                m_ann = float(mch[py0:py1, px0:px1][ann].mean())

            g_obj = float(gfp[py0:py1, px0:px1][obj].mean())
            m_obj = float(mch[py0:py1, px0:px1][obj].mean())
            g_c = (g_obj - g_ann) / g_ann if (g_ann and np.isfinite(g_ann) and g_ann > 0) else np.nan
            m_c = (m_obj - m_ann) / m_ann if (m_ann and np.isfinite(m_ann) and m_ann > 0) else np.nan
            out.append({'label': r.label,
                        'gfp_annulus_mean': np.round(g_ann, 3),
                        'mcherry_annulus_mean': np.round(m_ann, 3),
                        'gfp_contrast': np.round(g_c, 4),
                        'mcherry_contrast': np.round(m_c, 4)})
        df = pd.DataFrame(out)
        n_bad = int(df['gfp_contrast'].isna().sum())
        if n_bad:
            self.log(f"    {n_bad} object(s) had too small an annulus → contrast NaN")
        return df

    def classify_mitolysosomes_by_contrast(self, mcherry_labeled, gfp, mch):
        """
        v14 classifier. A mitolysosome is an mCherry punctum that is DARKER in
        GFP than its own immediate surroundings (gfp_contrast < threshold) while
        being genuinely mCherry-bright relative to those surroundings.

        Both criteria are local, so an additive pedestal and a multiplicative
        attenuation both cancel. Objects with an unusable annulus are NOT
        classified (NaN → False) rather than guessed.
        """
        self.last_mito_threshold = self.GFP_CONTRAST_THRESHOLD
        self.last_thr_source = 'contrast'
        if mcherry_labeled.max() == 0:
            self.log("    No mCherry objects to classify")
            return np.zeros_like(mcherry_labeled, dtype=np.int32), pd.DataFrame()

        cdf = self.compute_local_contrast(mcherry_labeled,
                                          gfp.astype(float), mch.astype(float))
        is_mito = ((cdf['gfp_contrast'] < self.GFP_CONTRAST_THRESHOLD) &
                   (cdf['mcherry_contrast'] >= self.MCHERRY_CONTRAST_MIN)).fillna(False)
        cdf['is_mitolysosome'] = is_mito

        keep = cdf.loc[is_mito, 'label'].to_numpy()
        remap = np.zeros(int(mcherry_labeled.max()) + 1, dtype=np.int32)
        for new_lbl, old_lbl in enumerate(keep, start=1):
            remap[int(old_lbl)] = new_lbl
        mito_labeled = remap[mcherry_labeled]

        n_tot = len(cdf)
        self.log(f"    mCherry total:   {n_tot:,}")
        self.log(f"    gfp_contrast: median={cdf['gfp_contrast'].median():.3f} "
                 f"p5={cdf['gfp_contrast'].quantile(.05):.3f}")
        self.log(f"    ✓ Mitolysosomes: {len(keep):,} "
                 f"({100*len(keep)/max(n_tot,1):.1f}% of mCherry)")
        return mito_labeled, cdf

    def classify_mitolysosomes_by_ratio(self,
                                        mcherry_labeled: np.ndarray,
                                        gfp_channel:     np.ndarray,
                                        mcherry_channel: np.ndarray) -> tuple:
        """
        Identify mitolysosomes from the per-object GFP/mCherry intensity ratio.

        For every mCherry object, the mean GFP and mean mCherry intensities are
        sampled within that object's footprint on the RAW channels, a per-channel
        detector offset is subtracted, and the ratio

            R = mean(GFP - offset_GFP) / mean(mCherry - offset_mCherry)

        is computed.  Objects with R < MITO_RATIO_THRESHOLD (and a minimum
        background-subtracted mCherry signal) are classified as mitolysosomes —
        i.e. GFP-quenched, mCherry-dominant puncta, the mito-QC signature.

        Sampling GFP *intensity* inside the mCherry footprint (rather than
        intersecting with the GFP segmentation mask) makes the call independent
        of the GFP threshold: a punctum sitting on residual GFP is still counted
        as a mitolysosome if its GFP is genuinely quenched.

        Returns
        -------
        mito_labeled : np.ndarray
            Relabeled (1..K) mask containing only the mitolysosome objects.
        ratio_df : pd.DataFrame
            One row per mCherry object, columns:
              label, gfp_mean_sub, mcherry_mean_sub,
              gfp_mcherry_ratio, is_mitolysosome
            (merged onto the mCherry measurements downstream).
        """
        self.log("  [4/5] Mitolysosomes  (GFP/mCherry ratio < "
                 f"{self.MITO_RATIO_THRESHOLD})...")

        # default for this image (overridden below if an auto-valley is accepted)
        self.last_mito_threshold = self.MITO_RATIO_THRESHOLD
        self.last_thr_source     = "fixed"

        if mcherry_labeled.max() == 0:
            self.log("    No mCherry objects to classify")
            return (np.zeros_like(mcherry_labeled, dtype=np.int32),
                    pd.DataFrame())

        # Per-channel detector offset (camera black level), robustly estimated
        off_gfp = np.percentile(gfp_channel,     self.RATIO_OFFSET_PERCENTILE)
        off_mch = np.percentile(mcherry_channel, self.RATIO_OFFSET_PERCENTILE)

        gfp_sub = np.clip(gfp_channel.astype(float)     - off_gfp, 0.0, None)
        mch_sub = np.clip(mcherry_channel.astype(float) - off_mch, 0.0, None)

        n = int(mcherry_labeled.max()) + 1
        if self.MITO_CORE_PERCENTILE > 0:
            # sample GFP/mCherry over each object's bright mCherry core
            # (reduces reticular-GFP edge contamination — see _core_means)
            gfp_mean, mch_mean = self._core_means(
                mcherry_labeled, gfp_sub, mch_sub, n,
                self.MITO_CORE_PERCENTILE)
        else:
            # whole-footprint means via bincount (label 0 = background)
            flat   = mcherry_labeled.ravel()
            area   = np.bincount(flat, minlength=n).astype(float)
            gfp_s  = np.bincount(flat, weights=gfp_sub.ravel(), minlength=n)
            mch_s  = np.bincount(flat, weights=mch_sub.ravel(), minlength=n)
            with np.errstate(divide='ignore', invalid='ignore'):
                gfp_mean = np.where(area > 0, gfp_s / area, 0.0)
                mch_mean = np.where(area > 0, mch_s / area, 0.0)

        with np.errstate(divide='ignore', invalid='ignore'):
            ratio = gfp_mean / np.clip(mch_mean, 1e-6, None)

        labels_idx = np.arange(n)
        eligible   = (labels_idx > 0) & (mch_mean >= self.MITO_MIN_MCHERRY_SUB)

        # Data-driven "histogram-valley" threshold on log2(ratio), GUARDED.
        # Otsu finds the valley between the GFP-quenched (mitolysosome) and
        # GFP-retaining populations. It is only accepted when the split looks
        # bimodal (each side holds ≥ MITO_AUTO_MIN_SIDE of objects) and lands
        # inside a sane ratio band; otherwise we keep the fixed threshold, so a
        # unimodal image can never be split at an arbitrary Otsu cut.
        thresh     = self.MITO_RATIO_THRESHOLD
        thr_source = "fixed"
        n_elig     = int(eligible.sum())
        # Estimate the valley on FINITE, POSITIVE ratios only. Degenerate ratios
        # (0 → clipped to 1e-6 → log2 ≈ −20) are real deep-quench objects for the
        # classifier, but as statistics they are outliers that inflate the
        # within-cluster spread and mask a genuine bimodal split.
        rr = ratio[eligible]
        rr = rr[np.isfinite(rr) & (rr > 0)]
        if self.MITO_AUTO_THRESHOLD and rr.size >= self.MITO_AUTO_MIN_N:
            logr = np.log2(rr)
            try:
                t_log   = filters.threshold_otsu(logr)
                cand    = float(2 ** t_log)
                lo, hi  = logr[logr < t_log], logr[logr >= t_log]
                lo_frac = lo.size / logr.size
                hi_frac = hi.size / logr.size
                # standardized separation between the two sub-clusters — the
                # actual bimodality test (a unimodal blob splits ~50/50 too, so
                # side fractions alone can't tell them apart).
                spread  = (lo.std() + hi.std()) if lo.size and hi.size else np.inf
                sep     = abs(hi.mean() - lo.mean()) / (spread + 1e-9)
                in_band = self.MITO_AUTO_BAND[0] <= cand <= self.MITO_AUTO_BAND[1]
                enough  = min(lo_frac, hi_frac) >= self.MITO_AUTO_MIN_SIDE
                bimodal = sep >= self.MITO_AUTO_MIN_SEP
                if in_band and enough and bimodal:
                    thresh     = cand
                    thr_source = "auto-valley"
                    self.log(f"    auto-valley (Otsu on log2 ratio): {thresh:.3f}  "
                             f"[sep={sep:.1f}σ, sides {lo_frac:.2f}/{hi_frac:.2f}, n={n_elig}]")
                else:
                    self.log(f"    auto-valley rejected (cand={cand:.3f}, sep={sep:.1f}σ, "
                             f"in_band={in_band}, enough={enough}, bimodal={bimodal}) → "
                             f"fixed {self.MITO_RATIO_THRESHOLD}")
            except Exception:
                self.log("    auto-valley failed — using fixed threshold")
        elif self.MITO_AUTO_THRESHOLD:
            self.log(f"    auto-valley skipped (only {rr.size} usable ratios < "
                     f"{self.MITO_AUTO_MIN_N}) → fixed {self.MITO_RATIO_THRESHOLD}")

        # record the threshold actually applied (for the diagnostic plot + log)
        self.last_mito_threshold = thresh
        self.last_thr_source     = thr_source

        is_mito = eligible & (ratio < thresh)

        # Build relabeled mitolysosome mask (1..K), preserving old return type
        keep  = np.where(is_mito)[0]
        remap = np.zeros(n, dtype=np.int32)
        for new_lbl, old_lbl in enumerate(keep, start=1):
            remap[old_lbl] = new_lbl
        mito_labeled = remap[mcherry_labeled]

        # Per-object ratio table (real objects only, label > 0)
        obj = labels_idx[1:]
        ratio_df = pd.DataFrame({
            'label':             obj,
            'gfp_mean_sub':      np.round(gfp_mean[1:], 3),
            'mcherry_mean_sub':  np.round(mch_mean[1:], 3),
            'gfp_mcherry_ratio': np.round(ratio[1:], 4),
            'is_mitolysosome':   is_mito[1:],
        })

        self.log(f"    offsets: GFP={off_gfp:.1f}  mCherry={off_mch:.1f}")
        self.log(f"    mCherry total:   {int(mcherry_labeled.max()):,}")
        self.log(f"    eligible:        {int(eligible.sum()):,}")
        self.log(f"    ✓ Mitolysosomes: {len(keep):,} "
                 f"({100*len(keep)/max(int(mcherry_labeled.max()),1):.1f}% of mCherry)")
        return mito_labeled, ratio_df

    def plot_ratio_distribution(self, ratio_df: pd.DataFrame, filename: str,
                                threshold: float = None,
                                source: str = None) -> None:
        """
        Diagnostic histogram of log2(GFP/mCherry) over all mCherry objects, with
        the mitolysosome threshold ACTUALLY APPLIED marked (auto-valley or fixed).
        Saved as ratio_plots/{filename}_GFPmCherry_ratio.jpg
        """
        if ratio_df.empty:
            return

        # v12: draw the threshold actually used on this image, not the static
        # default — otherwise the marked line disagrees with the classification
        # whenever the auto-valley is accepted.
        if threshold is None:
            threshold = getattr(self, 'last_mito_threshold', self.MITO_RATIO_THRESHOLD)
        if source is None:
            source = getattr(self, 'last_thr_source', 'fixed')

        r = ratio_df['gfp_mcherry_ratio'].to_numpy()
        r = r[np.isfinite(r) & (r > 0)]
        if r.size == 0:
            return
        logr = np.log2(r)

        fig, ax = plt.subplots(1, 1, figsize=(8, 5))
        ax.hist(logr, bins=60, color='slategray', alpha=0.8,
                edgecolor='white', linewidth=0.3)
        t_log = np.log2(threshold)
        ax.axvline(t_log, color='crimson', linestyle='--', linewidth=1.6,
                   label=f'{source} threshold = {threshold:.3f} '
                         f'(log2 = {t_log:.2f})')
        ax.axvline(0, color='black', linestyle=':', linewidth=1.0,
                   label='ratio = 1 (GFP = mCherry)')
        n_mito = int(ratio_df['is_mitolysosome'].sum())
        ax.set_xlabel('log2( GFP / mCherry )  per mCherry object', fontsize=11)
        ax.set_ylabel('Count', fontsize=11)
        ax.set_title(f'GFP/mCherry ratio — {n_mito} mitolysosomes '
                     f'/ {len(ratio_df)} mCherry\n{filename}', fontsize=11)
        ax.legend(fontsize=9)
        ax.grid(alpha=0.3)
        plt.tight_layout()
        out = (self.output_folder / 'ratio_plots'
               / f'{filename}_GFPmCherry_ratio.jpg')
        plt.savefig(out, dpi=150, bbox_inches='tight',
                    format='jpeg', pil_kwargs={'quality': 92})
        plt.close()
        self.log(f"  Saved ratio plot: {out.name}")

    # ──────────────────────────────────────────────────────────────────────
    #  HELPER METHODS
    # ──────────────────────────────────────────────────────────────────────

    def _normalize_mcherry(self, img: np.ndarray) -> np.ndarray:
        """
        Percentile-clip normalisation for the mCherry channel.

        Clips at the 1st and 99.5th percentile before rescaling to [0, 1].
        This prevents the handful of very bright mitolysosome puncta from
        compressing the dim reticular signal into a narrow low-intensity band,
        which would cause Otsu to threshold at the reticular/background
        boundary rather than the reticular/puncta boundary.

        GFP uses the standard _normalize() (min/max) because its reticular
        signal fills the field uniformly -- there is no sparse bright-puncta
        problem and min/max gives the correct ~25% foreground.
        """
        p_lo = np.percentile(img, 1.0)
        p_hi = np.percentile(img, 99.5)
        if p_hi <= p_lo:
            return np.zeros_like(img, dtype=float)
        return np.clip((img.astype(float) - p_lo) / (p_hi - p_lo), 0.0, 1.0)

    def _normalize(self, img: np.ndarray) -> np.ndarray:
        """Rescale to 0-1 using image's own min/max (used for GFP and Nuclei)."""
        imin, imax = img.min(), img.max()
        if imax == imin:
            return np.zeros_like(img, dtype=float)
        return (img.astype(float) - imin) / (imax - imin)

    def _intensity_floor(self, raw_img: np.ndarray, abs_value) -> float:
        """
        v12: absolute mean-intensity cutoff (RAW units) for object filtering.

        If `abs_value` is given, it is used verbatim (strongest comparability —
        identical for every image). Otherwise the floor is derived from the
        image NOISE, not from the object rank distribution:

            floor = median(background) + INTENSITY_SNR_K · 1.4826 · MAD(background)

        where "background" = pixels at or below INTENSITY_NOISE_PCTL. Because it
        is anchored to the noise level (not to "the bottom 50 % of objects"),
        the same physical signal is kept/removed across images and groups.
        """
        if abs_value is not None:
            return float(abs_value)
        flat = raw_img.ravel()
        bg   = flat[flat <= np.percentile(flat, self.INTENSITY_NOISE_PCTL)]
        if bg.size == 0:
            return -np.inf
        med = float(np.median(bg))
        mad = float(np.median(np.abs(bg - med))) * 1.4826
        return med + self.INTENSITY_SNR_K * mad

    def _apply_intensity_floor(self, labels: np.ndarray, raw_img: np.ndarray,
                               cutoff: float) -> np.ndarray:
        """Keep only objects whose mean RAW intensity ≥ `cutoff`; relabel 1..K."""
        if labels.max() == 0:
            return labels
        filtered = np.zeros_like(labels, dtype=np.int32)
        new_lbl = 1
        for r in measure.regionprops(labels, intensity_image=raw_img):
            if r.intensity_mean >= cutoff:
                filtered[labels == r.label] = new_lbl
                new_lbl += 1
        return filtered

    def _intensity_filter(self, labels: np.ndarray, img: np.ndarray,
                         percentile: int) -> np.ndarray:
        """Legacy: remove objects in bottom N % by mean intensity (per-image rank)."""
        if labels.max() == 0:
            return labels

        means = []
        for r in measure.regionprops(labels, intensity_image=img):
            means.append((r.label, r.intensity_mean))

        if not means:
            return labels

        cutoff = np.percentile([m for _, m in means], percentile)
        kept = [lbl for lbl, m in means if m >= cutoff]

        filtered = np.zeros_like(labels, dtype=np.int32)
        new_lbl = 1
        for old_lbl in kept:
            filtered[labels == old_lbl] = new_lbl
            new_lbl += 1

        return filtered

    # ──────────────────────────────────────────────────────────────────────
    #  MEASUREMENT
    # ──────────────────────────────────────────────────────────────────────

    def measure(self, labels: np.ndarray, intensity_img: np.ndarray,
                object_type: str) -> pd.DataFrame:
        """Extract regionprops for each labeled object."""
        if labels.max() == 0:
            return pd.DataFrame()

        props = measure.regionprops_table(
            labels, intensity_image=intensity_img,
            properties=['label', 'area', 'bbox', 'centroid',
                       'eccentricity', 'solidity',
                       'intensity_mean', 'intensity_max']
        )
        df = pd.DataFrame(props)
        df['object_type'] = object_type
        return df

    # ──────────────────────────────────────────────────────────────────────
    #  LOGGING
    # ──────────────────────────────────────────────────────────────────────

    def log(self, message: str, is_error: bool = False) -> None:
        """Log message with timestamp to stdout (flushed) and internal list."""
        timestamp = datetime.now().strftime("%H:%M:%S")
        print(f"[{timestamp}] {message}", flush=True)
        self.processing_log.append({
            'timestamp': timestamp,
            'message': message,
            'is_error': is_error
        })

    # ──────────────────────────────────────────────────────────────────────
    #  MAIN PROCESSING LOOP
    # ──────────────────────────────────────────────────────────────────────

    def process_file(self, filepath: Path, file_num: int, total_files: int) -> pd.DataFrame | None:
        self.log(f"\n{'='*65}")
        self.log(f"  Processing file {file_num}/{total_files}: {filepath.name}")
        self.log(f"{'='*65}")
        start_time = time.time()

        try:
            channels = self.load_ims(filepath)
            if channels is None:
                self.failed_files.append((filepath.name, "Failed to load"))
                return None

            stem = filepath.stem
            
            # Parse filename to check metadata
            meta = parse_filename_info(stem)
            if meta['timepoint']:
                self.log(f"  Detected: {meta['timepoint']} | {meta['group']} | {meta['animal_id']}")
            else:
                self.log(f"  WARNING: Could not parse timepoint from filename", is_error=True)
            
            self.save_channel_tifs(channels, stem)

            nuclei        = self.segment_nuclei(channels[0])
            gfp           = self.segment_gfp(channels[1])
            mcherry       = self.segment_mcherry(channels[2])
            # v14: contrast classifier by default; ratio kept for reproducibility.
            if getattr(self, 'MITO_CLASSIFIER', 'contrast') == 'contrast':
                mitolysosomes, mito_ratio_df = self.classify_mitolysosomes_by_contrast(
                    mcherry, channels[1], channels[2])
                # also carry the legacy ratio columns so downstream tools keep working
                try:
                    _, _rdf = self.classify_mitolysosomes_by_ratio(
                        mcherry, channels[1], channels[2])
                    if not _rdf.empty and not mito_ratio_df.empty:
                        mito_ratio_df = mito_ratio_df.merge(
                            _rdf.drop(columns=['is_mitolysosome'], errors='ignore'),
                            on='label', how='left')
                except Exception as exc:
                    self.log(f"    (legacy ratio columns unavailable: {exc})")
            else:
                mitolysosomes, mito_ratio_df = self.classify_mitolysosomes_by_ratio(
                    mcherry, channels[1], channels[2])
            # mCherry_all: plain mCherry segmentation — no GFP-overlap filtering.
            # Copy the labeled array so downstream edits to mcherry don't
            # affect this object class.
            mcherry_all   = mcherry.copy()
            self.log(f"  [5/5] mCherry_all  (plain mCherry, no GFP filter) → {int(mcherry_all.max()):,} objects")

            labels = {
                'Nuclei':        nuclei,
                'GFP':           gfp,
                'mCherry':       mcherry,
                'Mitolysosomes': mitolysosomes,
                'mCherry_all':   mcherry_all,
            }

            self.save_visualization(channels, labels, stem)
            self.plot_ratio_distribution(mito_ratio_df, stem,
                                         self.last_mito_threshold,
                                         self.last_thr_source)

            # Intensity channel paired with each object class
            intensity_channels = {
                'Nuclei':        channels[0],
                'GFP':           channels[1],
                'mCherry':       channels[2],
                'Mitolysosomes': channels[2],
                'mCherry_all':   channels[2],
            }

            rows = []
            for obj, lbl in labels.items():
                df = self.measure(lbl, intensity_channels[obj], obj)
                if not df.empty:
                    # Attach GFP/mCherry ratio + mitolysosome flag to mCherry objects
                    if obj == 'mCherry' and not mito_ratio_df.empty:
                        df = df.merge(mito_ratio_df, on='label', how='left')
                    df['filename'] = stem
                    rows.append(df)
                    self.log(f"  {obj}: {len(df)} objects")

            self.processed_files.append(filepath.name)
            self.log(f"  --- {time.time() - start_time:.1f} s elapsed ---")
            return pd.concat(rows, ignore_index=True) if rows else None
            
        except Exception as e:
            error_msg = f"Error processing {filepath.name}: {str(e)}"
            self.log(error_msg, is_error=True)
            self.log(traceback.format_exc(), is_error=True)
            self.failed_files.append((filepath.name, str(e)))
            return None

    def analyze_input_files(self, files: list) -> None:
        """Analyze input files and report on coverage."""
        self.log("\n" + "="*65)
        self.log("  INPUT FILE ANALYSIS")
        self.log("="*65)
        
        timepoint_counts = {'2w': 0, '6w': 0, '12w': 0, 'unknown': 0}
        group_counts = {'ctl': 0, 'FD': 0, 'unknown': 0}
        animals = set()
        
        for f in files:
            meta = parse_filename_info(f.stem)
            
            if meta['timepoint']:
                timepoint_counts[meta['timepoint']] += 1
            else:
                timepoint_counts['unknown'] += 1
                
            if meta['group']:
                group_counts[meta['group']] += 1
            else:
                group_counts['unknown'] += 1
                
            if meta['animal_id']:
                animals.add(meta['animal_id'])
        
        self.log(f"\nTotal files to process: {len(files)}")
        self.log(f"\nTimepoint distribution:")
        for tp in ['2w', '6w', '12w', 'unknown']:
            if timepoint_counts[tp] > 0:
                self.log(f"  {tp:10s}: {timepoint_counts[tp]:3d} files")
        
        self.log(f"\nGroup distribution:")
        for grp in ['ctl', 'FD', 'unknown']:
            if group_counts[grp] > 0:
                self.log(f"  {grp:10s}: {group_counts[grp]:3d} files")
        
        self.log(f"\nUnique animals detected: {len(animals)}")
        if animals:
            self.log(f"  {', '.join(sorted(animals))}")
        
        # Warnings
        if timepoint_counts['2w'] == 0:
            self.log("\n⚠️  WARNING: No 2w files detected!", is_error=True)
        if timepoint_counts['12w'] == 0:
            self.log("⚠️  WARNING: No 12w files detected!", is_error=True)
        if timepoint_counts['unknown'] > 0:
            self.log(f"⚠️  WARNING: {timepoint_counts['unknown']} files with unknown timepoint!", is_error=True)

    def run_chunked(self, pattern: str, task_id: int, num_tasks: int) -> None:
        """
        Run only the subset of files assigned to this SLURM array task.

        task_id   : one-based SLURM_ARRAY_TASK_ID
        num_tasks : total number of array ranks (SLURM --array size)
        """
        # 1) Collect & validate files
        files = sorted(
            f for f in self.input_folder.glob(pattern)
            if not f.name.startswith('._')
        )

        if not files:
            self.log(f"ERROR: No {pattern} files found in {self.input_folder}", is_error=True)
            return

        self.analyze_input_files(files)

        n_files    = len(files)
        chunk_size = math.ceil(n_files / num_tasks)
        start      = (task_id - 1) * chunk_size
        end        = min(start + chunk_size, n_files)
        chunk      = files[start:end]

        self.log(f"\nFound {n_files} total file(s)")
        self.log(f"Task {task_id}/{num_tasks}: processing files "
                 f"{start}–{end-1} ({len(chunk)} file(s))")

        if not chunk:
            self.log("No files assigned to this task (empty chunk)")
            return

        # 2) Output directory for per-file CSVs
        chunk_dir = self.output_folder / 'data' / 'chunked'
        chunk_dir.mkdir(parents=True, exist_ok=True)

        # 3) Process each file and write CSV immediately
        for idx, f in enumerate(chunk, start=1):
            meas = self.process_file(f, idx, len(chunk))

            if meas is not None:
                stem = f.stem.replace(" ", "_")
                meas.to_csv(chunk_dir / f"measurements_{stem}.csv", index=False)
                self.log(f"  Saved measurements_{stem}.csv")

        # 4) Summary
        self.log(f"\n{'='*65}")
        self.log(f"  Task {task_id} COMPLETE")
        self.log(f"{'='*65}")
        self.log(f"  Successfully processed : {len(self.processed_files)}")
        self.log(f"  Failed                 : {len(self.failed_files)}")
        self.log(f"  Per-file CSVs in       : {chunk_dir}")
        self.log(f"{'='*65}\n")

        if self.failed_files:
            self.log("Failed files:", is_error=True)
            for fname, reason in self.failed_files:
                self.log(f"  - {fname}: {reason}", is_error=True)

        # 5) Write processing report
        self.generate_report(self.output_folder / 'data', task_id)

    def generate_report(self, data_dir: Path, task_id: int) -> None:
        """Write processing report for this task's chunk."""
        report_path = data_dir / f'processing_report_task{task_id}.txt'

        with open(report_path, 'w') as f:
            f.write("="*65 + "\n")
            f.write("  MITOCHONDRIA PIPELINE FS050 v3 — PROCESSING REPORT\n")
            f.write("="*65 + "\n\n")

            f.write(f"Processing Date : {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n")
            f.write(f"Task ID         : {task_id}\n")
            f.write(f"Input Folder    : {self.input_folder}\n")
            f.write(f"Output Folder   : {self.output_folder}\n\n")

            total = len(self.processed_files) + len(self.failed_files)
            f.write(f"Files in chunk         : {total}\n")
            f.write(f"Successfully processed : {len(self.processed_files)}\n")
            f.write(f"Failed                 : {len(self.failed_files)}\n\n")

            if self.processed_files:
                f.write("\nSuccessfully Processed Files:\n")
                f.write("-" * 65 + "\n")
                for fname in sorted(self.processed_files):
                    meta = parse_filename_info(fname)
                    f.write(f"  {fname}\n")
                    f.write(f"    → {meta['timepoint']} | {meta['group']} | {meta['animal_id']}\n")

            if self.failed_files:
                f.write("\n\nFailed Files:\n")
                f.write("-" * 65 + "\n")
                for fname, reason in self.failed_files:
                    f.write(f"  {fname}\n")
                    f.write(f"    → {reason}\n")

            f.write("\n\nProcessing Log:\n")
            f.write("-" * 65 + "\n")
            for entry in self.processing_log:
                marker = "ERROR" if entry['is_error'] else "INFO"
                f.write(f"[{entry['timestamp']}] [{marker}] {entry['message']}\n")


# ═══════════════════════════════════════════════════════════════════════════
#  ENTRY POINT
# ═══════════════════════════════════════════════════════════════════════════

if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Mitochondria 3-channel pipeline v3 (FS050) — SLURM array mode"
    )
    parser.add_argument("--task-id",   type=int, default=1,
                        help="One-based task index (SLURM_ARRAY_TASK_ID)")
    parser.add_argument("--num-tasks", type=int, default=1,
                        help="Total number of tasks (SLURM array size)")
    parser.add_argument("--pattern",   type=str, default="*.ims",
                        help="Glob pattern for input files (default: *.ims)")
    args = parser.parse_args()

    print(f"Start of main.  task_id={args.task_id}  num_tasks={args.num_tasks}",
          flush=True)

    pipeline = MitochondriaPipeline(INPUT_FOLDER, OUTPUT_FOLDER)
    pipeline.run_chunked(
        pattern   = args.pattern,
        task_id   = args.task_id,
        num_tasks = args.num_tasks,
    )
