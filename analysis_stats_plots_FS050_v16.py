"""
=============================================================================
  Mitochondria / Mitolysosome  —  Statistics & Publication Plots
  FS050 EDITION  —  with ECadherin (n / p) stratification
=============================================================================

FILENAME FORMAT handled by this script:
  2w_ctl_SF1532_n_2026-04-27_FS050_CF40_Zyla_10.04.34.ims
  2w_ctl_SF1532_p_2026-04-27_FS050_CF40_Zyla_10.04.34.ims
  2w_FD_SF1558_n_2026-04-27_FS050_CF40_Zyla_10.52.03.ims
  2w_FD_SF1558_p_2026-04-27_FS050_CF40_Zyla_10.52.03.ims

  Fields parsed:
    timepoint  : 2w | 6w | 12w
    group      : ctl | FD
    animal_id  : SF<digits>
    ecad       : n  (ECadherin-negative)  |  p  (ECadherin-positive)
    image_num  : _F<digits> near end of string (optional, 0 if absent)

PLOTTING LOGIC:
  X-axis   : one pair of columns per timepoint, sub-divided by ecad (cv | pv)
             ECad-negative (n) → cv,  ECad-positive (p) → pv
             Label order:  ctl_cv  ctl_pv  |  2w_cv  2w_pv  |  6w_cv  6w_pv  |  12w_cv  12w_pv
             • Controls are pooled (all timepoints) and shown as a single ctl column pair
             • FD animals are split by timepoint (2w · 6w · 12w)
  Color    : group-specific  (ctl = gray #7A7A78,  FD = purple #7A1F5D)
  Symbol   : hollow circle (cv / ECad-)  |  filled circle (pv / ECad+)
  Stats    : t-test / Tukey HSD -- pooled ctl vs FD per timepoint x ecad,
             and cv vs pv within each timepoint x group

INPUT  (produced by the pipeline + aggregator)
  data/object_counts.csv
  data/all_measurements.csv   (mCherry rows also carry gfp_mcherry_ratio +
                               is_mitolysosome from the ratio-based pipeline)

PIXEL SCALE
  1 pixel = 0.1 µm   →   1 px² = 0.01 µm²

OUTPUT
  Individual plots as PDF + SVG (Illustrator-ready vectors)
  Combined figure PDF
  statistics_summary.csv
  per_image_metrics.csv  /  per_animal_metrics.csv

INSTALL DEPENDENCIES
  pip3 install pandas numpy matplotlib scipy statsmodels

EDIT THE TWO PATHS AT THE BOTTOM, THEN RUN:
  python3 analysis_stats_plots_FS050.py
=============================================================================
"""

import re, sys, warnings
from pathlib import Path

import numpy  as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot  as plt
import matplotlib.ticker  as mticker
import matplotlib.lines   as mlines
import matplotlib.transforms as mtransforms
from scipy import stats

try:
    from statsmodels.formula.api    import ols
    import statsmodels.api           as sm
    from statsmodels.stats.multicomp import pairwise_tukeyhsd
    HAS_SM = True
except ImportError:
    HAS_SM = False
    print("WARNING: statsmodels not installed → pip3 install statsmodels\n"
          "         Falling back to t-tests per timepoint×ecad cell.\n")

warnings.filterwarnings('ignore')


# ════════════════════════════════════════════════════════════════════════════
#  CONSTANTS
# ════════════════════════════════════════════════════════════════════════════

PIXEL_UM   = 0.1
PX2_UM2    = PIXEL_UM ** 2

TIMEPOINTS = ['2w', '6w', '12w']
ECAD       = ['cv', 'pv']               # ECadherin: cv = ECad- (n),  pv = ECad+ (p)
GROUPS     = ['ctl', 'FD']

# X-axis layout:
#   ctl_cv  ctl_pv  |  2w_cv  2w_pv  |  6w_cv  6w_pv  |  12w_cv  12w_pv
# ctl uses a synthetic timepoint 'ctl' (pooled across real timepoints)
TP_ECAD  = [('ctl', ec) for ec in ECAD] + \
            [(tp,   ec) for tp in TIMEPOINTS for ec in ECAD]   # 8 positions
X_LABELS = [f'{tp}_{ec}' for tp, ec in TP_ECAD]

# ── PLOTTING UNIT ─────────────────────────────────────────────────────────
# 'image'  → one dot per image  (QC / exploratory)
# 'animal' → averaged per animal ID first  (publication)
PLOT_UNIT = 'animal'


# ════════════════════════════════════════════════════════════════════════════
#  STYLE CONFIG
# ════════════════════════════════════════════════════════════════════════════

STYLE = {
    'color_ctl'              : '#7A7A78',
    'color_FD'               : '#7A1F5D',
    'color_mean_bar'         : 'black',
    'bar_alpha'              : 0.4,
    'point_alpha'            : 0.85,
    'marker'                 : 'o',
    'marker_size'            : 20,
    'marker_edgewidth'       : 1.2,
    'jitter_width'           : 0.05,
    'summary_style'          : 'mean+sem',
    'mean_bar_width'         : 0.50,
    'mean_bar_lw'            : 1.0,
    'mean_bar_linestyle'     : ':',
    'errorbar_capsize'       : 1.0,
    'errorbar_lw'            : 1,
    'show_violin'            : True,
    'violin_width'           : 0.28,
    'violin_edgelw'          : 1.0,
    'spine_top'              : False,
    'spine_right'            : False,
    'spine_lw'               : 1.5,
    'tick_direction'         : 'out',
    'tick_length'            : 5,
    'tick_width'             : 1.5,
    'tick_labelsize'         : 9,
    'grid_horizontal'        : True,
    'grid_vertical'          : False,
    'grid_alpha'             : 0.25,
    'grid_lw'                : 0.8,
    'grid_linestyle'         : '-',
    'bracket_lw'             : 1.5,
    'bracket_fontsize'       : 9,
    'bracket_gap'            : 0.05,
    # v3.1: brackets are placed in AXES-FRACTION space inside a reserved upper
    # band, so they always sit within the panel regardless of ylim.
    'bracket_band_top'       : 0.90,   # highest bracket sits here (fraction of panel)
    'bracket_row_step'       : 0.04,   # vertical spacing between stacked brackets
    'bracket_tick_h'         : 0.015,  # bracket tick height (fraction of panel)
    'data_headroom'          : 0.30,   # top 30% of the panel reserved for brackets
                                       #   (only applied to AUTO-scaled panels; a fixed
                                       #    ylim is respected as given)
    'font_family'            : 'Arial',
    'fontsize_ylabel'        : 11,
    'fontsize_xlabel'        : 10,
    'fontsize_title'         : 11,
    'fontsize_legend'        : 9,
    'fontweight_title'       : 'bold',
    'legend_location'        : 'upper left',
    'legend_frameon'         : False,
    'fig_width'              : 6.5,    # wider for 8 x-positions
    'fig_height'             : 5.0,
    'axes_height_in'         : 3.2,
}

PALETTE = {'ctl': STYLE['color_ctl'], 'FD': STYLE['color_FD']}


# ════════════════════════════════════════════════════════════════════════════
#  MATPLOTLIB STYLE
# ════════════════════════════════════════════════════════════════════════════

def setup_illustrator_style():
    plt.rcParams.update({
        'font.family'       : 'sans-serif',
        'font.sans-serif'   : [STYLE['font_family'], 'Arial', 'Helvetica', 'DejaVu Sans'],
        'font.size'         : STYLE['tick_labelsize'],
        'pdf.fonttype'      : 42,
        'ps.fonttype'       : 42,
        'svg.fonttype'      : 'none',
        'figure.facecolor'  : 'white',
        'axes.facecolor'    : 'white',
        'savefig.facecolor' : 'white',
        'savefig.edgecolor' : 'none',
        'savefig.dpi'       : 300,
        'axes.grid'         : False,
        'axes.axisbelow'    : True,
        'axes.linewidth'    : STYLE['spine_lw'],
        'xtick.major.width' : STYLE['tick_width'],
        'ytick.major.width' : STYLE['tick_width'],
        'axes.spines.top'   : STYLE['spine_top'],
        'axes.spines.right' : STYLE['spine_right'],
        'axes.spines.left'  : True,
        'axes.spines.bottom': True,
    })


# ════════════════════════════════════════════════════════════════════════════
#  STEP 1 — FILENAME PARSER
# ════════════════════════════════════════════════════════════════════════════

def parse_filename(fname: str) -> dict:
    """
    Parse metadata from FS050 filename.

    Examples:
      2w_ctl_SF1532_n_2026-04-27_FS050_CF40_Zyla_10.04.34
      2w_FD_SF1558_p_2026-04-27_FS050_CF40_Zyla_10.52.03
      6w-FD-SF1564_F0              (legacy format, no ecad field)

    Fields:
      timepoint  : 2w | 6w | 12w
      group      : ctl | FD
      animal_id  : SF<digits>
      ecad       : n | p  (standalone token, word-bounded)
      image_num  : F<digits> near end (optional, defaults to 0)
    """
    s = fname.strip()

    tp  = re.search(r'(?<![A-Za-z])(2w|6w|12w)(?![A-Za-z])', s, re.I)
    grp = re.search(r'(?<![A-Za-z])(ctl|FD)(?![A-Za-z])',     s, re.I)
    aid = re.search(r'(SF\d+)',                                 s, re.I)
    # ECad: standalone 'n'/'p' token (raw ECad label) OR 'cv'/'pv' token
    # (some later batches, e.g. 12w ctl FS060 Lamp1 files, encode the zone
    # directly as cv/pv rather than n/p — accept both spellings).
    ec  = re.search(r'(?:^|[_\-])(n|p|cv|pv)(?:[_\-]|$)',      s, re.I)
    img = re.search(r'[_\-]F(\d+)(?:[_\-]|$)',                 s, re.I)

    timepoint = tp.group(1).lower()                                    if tp  else None
    group     = ('FD' if grp.group(1).upper() == 'FD' else 'ctl')     if grp else None
    animal_id = aid.group(1).upper()                                   if aid else None
    ecad_raw  = ec.group(1).lower()                                    if ec  else None
    # remap to cv/pv so downstream code matches the x-axis layout
    ecad      = {'n': 'cv', 'p': 'pv', 'cv': 'cv', 'pv': 'pv'}.get(ecad_raw, ecad_raw)
    image_num = int(img.group(1))                                      if img else 0

    return dict(timepoint=timepoint, group=group,
                animal_id=animal_id, ecad=ecad, image_num=image_num)


# ════════════════════════════════════════════════════════════════════════════
#  STEP 2 — LOAD CSVs AND BUILD PER-IMAGE TABLE
# ════════════════════════════════════════════════════════════════════════════

def load_and_build(data_dir: Path) -> tuple:
    counts_path = data_dir / 'object_counts.csv'
    meas_path   = data_dir / 'all_measurements.csv'

    for p in [counts_path, meas_path]:
        if not p.exists():
            sys.exit(f"ERROR: file not found:\n  {p}\n"
                     "Run the pipeline + aggregator first.")

    counts_raw = pd.read_csv(counts_path)
    meas_raw   = pd.read_csv(meas_path)

    # pivot counts → one row per image
    counts = (counts_raw
              .pivot_table(index='filename', columns='object_type',
                           values='count', aggfunc='first')
              .reset_index())
    counts.columns.name = None
    for col in ['Nuclei', 'GFP', 'mCherry', 'Mitolysosomes']:
        if col not in counts.columns:
            counts[col] = 0
    counts = counts.rename(columns={'Nuclei':        'n_nuclei',
                                    'GFP':           'n_gfp',
                                    'mCherry':       'n_mcherry',
                                    'Mitolysosomes': 'n_mito'})

    # total area per object type per image
    area_sum = (meas_raw
                .groupby(['filename', 'object_type'])['area']
                .sum().reset_index().rename(columns={'area': 'total_px2'}))
    area_w = (area_sum
              .pivot_table(index='filename', columns='object_type',
                           values='total_px2', aggfunc='first')
              .reset_index())
    area_w.columns.name = None
    for col, newcol in [('GFP', 'gfp_px2'), ('Mitolysosomes', 'mito_px2')]:
        area_w = area_w.rename(columns={col: newcol}) if col in area_w.columns \
                 else area_w.assign(**{newcol: np.nan})

    # mean mitolysosome size and eccentricity
    mito_rows = meas_raw[meas_raw['object_type'] == 'Mitolysosomes']
    size_mean = (mito_rows.groupby('filename')['area']
                 .mean().reset_index().rename(columns={'area': 'mito_mean_px2'}))

    if 'eccentricity' in mito_rows.columns:
        eccen_mean = (mito_rows.groupby('filename')['eccentricity']
                     .mean().reset_index()
                     .rename(columns={'eccentricity': 'mito_mean_eccentricity'}))
    else:
        eccen_mean = pd.DataFrame({'filename': counts['filename'].unique(),
                                   'mito_mean_eccentricity': np.nan})

    # GFP (mitochondrial network) eccentricity
    gfp_rows = meas_raw[meas_raw['object_type'] == 'GFP']
    if 'eccentricity' in gfp_rows.columns and len(gfp_rows) > 0:
        gfp_eccen_mean = (gfp_rows.groupby('filename')['eccentricity']
                          .mean().reset_index()
                          .rename(columns={'eccentricity': 'gfp_mean_eccentricity'}))
    else:
        gfp_eccen_mean = pd.DataFrame({'filename': counts['filename'].unique(),
                                       'gfp_mean_eccentricity': np.nan})

    # mean intensities
    def _mean_intensity(rows, col_name):
        if 'intensity_mean' in rows.columns and len(rows) > 0:
            return (rows.groupby('filename')['intensity_mean']
                    .mean().reset_index()
                    .rename(columns={'intensity_mean': col_name}))
        return pd.DataFrame({'filename': counts['filename'].unique(),
                              col_name: np.nan})

    gfp_intensity     = _mean_intensity(meas_raw[meas_raw['object_type'] == 'GFP'],
                                        'gfp_mean_intensity')
    mcherry_intensity = _mean_intensity(meas_raw[meas_raw['object_type'] == 'mCherry'],
                                        'mcherry_mean_intensity')
    mito_intensity    = _mean_intensity(mito_rows, 'mito_mean_intensity')

    # ── GFP/mCherry ratio metrics (ratio-based mitolysosome pipeline) ─────
    # all_measurements.csv now carries per-object columns on mCherry rows:
    #   gfp_mcherry_ratio  — background-subtracted GFP/mCherry intensity ratio
    #   is_mitolysosome    — True if the object was classified as a mitolysosome
    # (NaN on non-mCherry rows). Older aggregate outputs lack these columns;
    # in that case the ratio metrics fall back to NaN and only R1 (derived from
    # object counts) is populated.
    _all_files = counts['filename'].unique()

    def _coerce_bool(s: pd.Series) -> pd.Series:
        return s.map(lambda v: str(v).strip().lower() in ('true', '1', '1.0', 'yes'))

    mch_rows = meas_raw[meas_raw['object_type'] == 'mCherry']

    if 'gfp_mcherry_ratio' in mch_rows.columns and len(mch_rows) > 0:
        ratio_med = (mch_rows.dropna(subset=['gfp_mcherry_ratio'])
                     .groupby('filename')['gfp_mcherry_ratio']
                     .median().reset_index()
                     .rename(columns={'gfp_mcherry_ratio': 'mcherry_gfp_ratio_median'}))
        if 'is_mitolysosome' in mch_rows.columns:
            _tmp = mch_rows.copy()
            _tmp['_ismito'] = _coerce_bool(_tmp['is_mitolysosome'])
            mito_ratio_med = (_tmp[_tmp['_ismito']]
                              .dropna(subset=['gfp_mcherry_ratio'])
                              .groupby('filename')['gfp_mcherry_ratio']
                              .median().reset_index()
                              .rename(columns={'gfp_mcherry_ratio':
                                               'mito_gfp_ratio_median'}))
        else:
            mito_ratio_med = pd.DataFrame({'filename': _all_files,
                                           'mito_gfp_ratio_median': np.nan})
    else:
        print("  INFO: gfp_mcherry_ratio column absent from all_measurements.csv "
              "— ratio metrics R2/R3 will be NaN (run the ratio pipeline to populate).")
        ratio_med      = pd.DataFrame({'filename': _all_files,
                                       'mcherry_gfp_ratio_median': np.nan})
        mito_ratio_med = pd.DataFrame({'filename': _all_files,
                                       'mito_gfp_ratio_median': np.nan})

    # merge
    df = (counts
          .merge(area_w[['filename', 'gfp_px2', 'mito_px2']], on='filename', how='left')
          .merge(size_mean,         on='filename', how='left')
          .merge(eccen_mean,        on='filename', how='left')
          .merge(gfp_eccen_mean,    on='filename', how='left')
          .merge(gfp_intensity,     on='filename', how='left')
          .merge(mcherry_intensity, on='filename', how='left')
          .merge(mito_intensity,    on='filename', how='left')
          .merge(ratio_med,         on='filename', how='left')
          .merge(mito_ratio_med,    on='filename', how='left'))

    # px² → µm²
    df['gfp_area_um2']       = df['gfp_px2']      * PX2_UM2
    df['mito_area_um2']      = df['mito_px2']      * PX2_UM2
    df['mito_mean_size_um2'] = df['mito_mean_px2'] * PX2_UM2

    # parse filenames — includes ecad field
    parsed = df['filename'].apply(parse_filename).apply(pd.Series)
    df = pd.concat([df.reset_index(drop=True),
                    parsed.reset_index(drop=True)], axis=1)

    # drop rows without the four key metadata fields
    _meta_cols = ['timepoint', 'group', 'animal_id', 'ecad']
    _bad = df[_meta_cols].isna().any(axis=1)
    if _bad.any():
        print(f"  WARNING: dropping {int(_bad.sum())} image(s) — "
              f"filename parser could not extract all of {_meta_cols}:")
        for _, _row in df.loc[_bad, ['filename'] + _meta_cols].iterrows():
            _missing = [c for c in _meta_cols if pd.isna(_row[c])]
            print(f"    {_row['filename']}  →  missing: {_missing}")
    df = df.dropna(subset=_meta_cols)

    df['timepoint'] = pd.Categorical(df['timepoint'],
                                     categories=TIMEPOINTS, ordered=True)
    df['ecad']      = pd.Categorical(df['ecad'],
                                     categories=ECAD, ordered=True)

    # pool controls: all ctl rows get timepoint_plot='ctl'; FD rows keep their timepoint
    df['timepoint_plot'] = df['timepoint'].astype(str)
    df.loc[df['group'] == 'ctl', 'timepoint_plot'] = 'ctl'

    # metrics
    eps = 1e-9
    df['A_mito_count_per_gfp_area']   = df['n_mito']             / (df['gfp_area_um2']     + eps)
    df['B_mito_area_per_gfp_area']    = df['mito_area_um2']      / (df['gfp_area_um2']     + eps)
    df['C_mito_size_per_gfp_area']    = df['mito_mean_size_um2'] / (df['gfp_area_um2']     + eps)
    df['D_mito_count_per_nuclei']     = df['n_mito']             / (df['n_nuclei'].clip(1)  + eps)
    df['E_mito_area_per_nuclei']      = df['mito_area_um2']      / (df['n_nuclei'].clip(1)  + eps)
    df['F_gfp_area_per_nuclei']       = df['gfp_area_um2']       / (df['n_nuclei'].clip(1)  + eps)
    df['estimated_image_area_um2']    = df['gfp_area_um2']       / 0.25
    df['G_mito_count_per_image_area'] = df['n_mito']             / (df['estimated_image_area_um2'] + eps)
    df['H_mito_eccentricity']         = df['mito_mean_eccentricity']
    df['I_gfp_intensity']             = df['gfp_mean_intensity']
    df['J_mcherry_intensity']         = df['mcherry_mean_intensity']
    df['K_mito_intensity']            = df['mito_mean_intensity']
    df['L_mito_mean_size']            = df['mito_mean_size_um2']
    df['M_gfp_eccentricity']          = df['gfp_mean_eccentricity']
    df['N_gfp_area_per_nuclei']       = df['gfp_area_um2'] / (df['n_nuclei'].clip(1) + eps)

    # Ratio / mitophagy-index metrics (ratio-based mitolysosome pipeline)
    #   R1  mitophagy index — fraction of mCherry puncta classified as
    #       mitolysosomes (GFP-quenched). Derived from object counts, so it is
    #       populated even for older aggregate outputs.
    #   R2  median GFP/mCherry ratio over all mCherry puncta per image — the
    #       overall reporter balance (lower ⇒ more red-shifted / more mitophagy).
    #   R3  median GFP/mCherry ratio within the mitolysosome subset — how
    #       deeply GFP is quenched in the called mitolysosomes.
    df['R1_mito_fraction']            = df['n_mito'] / (df['n_mcherry'] + eps)
    df['R2_mcherry_gfp_ratio_median'] = df['mcherry_gfp_ratio_median']
    df['R3_mito_gfp_ratio_median']    = df['mito_gfp_ratio_median']

    per_image_df = df.copy()

    # average per animal × timepoint × group × ecad
    num_cols = ['n_nuclei','n_gfp','n_mcherry','n_mito',
                'gfp_area_um2','mito_area_um2','mito_mean_size_um2',
                'A_mito_count_per_gfp_area','B_mito_area_per_gfp_area',
                'C_mito_size_per_gfp_area', 'D_mito_count_per_nuclei',
                'E_mito_area_per_nuclei',   'F_gfp_area_per_nuclei',
                'G_mito_count_per_image_area', 'H_mito_eccentricity',
                'I_gfp_intensity','J_mcherry_intensity','K_mito_intensity',
                'L_mito_mean_size','M_gfp_eccentricity','N_gfp_area_per_nuclei',
                'R1_mito_fraction','R2_mcherry_gfp_ratio_median',
                'R3_mito_gfp_ratio_median']
    per_id_df = (df.groupby(['animal_id','timepoint','timepoint_plot','group','ecad'])[num_cols]
                 .mean().reset_index())

    per_image_df['image_id'] = (per_image_df['animal_id'].astype(str)
                                + '-F' + per_image_df['image_num'].astype(str))

    return per_image_df, per_id_df


# ════════════════════════════════════════════════════════════════════════════
#  STEP 3 — STATISTICS
# ════════════════════════════════════════════════════════════════════════════

def run_stats(plot_df: pd.DataFrame, metric: str, title: str) -> pd.DataFrame | None:
    """
    Pairwise comparisons:
      1. ctl (pooled) vs FD within each timepoint_plot x ecad
         group1/2 format: 'ctl_{ec}_ctl' vs '{tp}_{ec}_FD'
         comparison_type: 'ctl_vs_FD'

      2. cv vs pv within each timepoint_plot x group  (ecad effect)
         group1/2 format: '{tp}_cv_{grp}' vs '{tp}_pv_{grp}'
         comparison_type: 'ecad_cv_vs_pv'

    Uses Tukey HSD when possible; t-tests as fallback.
    """
    data = plot_df[['timepoint_plot', 'group', 'ecad', metric]].dropna().copy()

    print(f"\n{'─'*60}\n  {title}\n{'─'*60}")
    sample_counts = (data.groupby(['timepoint_plot', 'ecad', 'group'])
                     .size().rename('n').reset_index())
    print(sample_counts.to_string(index=False))

    min_n = sample_counts['n'].min() if len(sample_counts) > 0 else 0
    if min_n < 2:
        print("\n  WARNING: Insufficient data (n<2 per cell) — skipping stats")
        return None

    def _classify_row(g1: str, g2: str) -> str:
        # labels are like 'ctl_cv_ctl', '2w_cv_FD', '2w_pv_FD'
        # format: f'{timepoint_plot}_{ecad}_{group}'
        parts1, parts2 = g1.rsplit('_', 1), g2.rsplit('_', 1)
        grp1, grp2 = parts1[-1], parts2[-1]
        return 'ecad_cv_vs_pv' if grp1 == grp2 else 'ctl_vs_FD'

    # ── Tukey HSD ─────────────────────────────────────────────────────────
    if HAS_SM and len(data) >= 10 and min_n >= 3:
        try:
            data['cell'] = (data['timepoint_plot'].astype(str) + '_'
                            + data['ecad'].astype(str) + '_'
                            + data['group'].astype(str))
            tukey = pairwise_tukeyhsd(data[metric], data['cell'], alpha=0.05)
            tdf   = pd.DataFrame(tukey._results_table.data[1:],
                                 columns=tukey._results_table.data[0])
            tdf['p_adj'] = tdf['p-adj'].astype(float)
            tdf['comparison_type'] = tdf.apply(
                lambda r: _classify_row(str(r['group1']), str(r['group2'])), axis=1)
            tdf['timepoint_plot'] = tdf['group1'].apply(
                lambda g: str(g).rsplit('_', 2)[0])

            sig_ctlFD = tdf[(tdf['comparison_type'] == 'ctl_vs_FD') &
                            (tdf['reject'].astype(str).str.lower() == 'true')]
            print(f"\n  Tukey HSD — ctl vs FD (significant only):")
            print(sig_ctlFD[['group1','group2','meandiff','p_adj']].to_string(index=False)
                  if len(sig_ctlFD) else "  (none)")

            sig_ec = tdf[(tdf['comparison_type'] == 'ecad_cv_vs_pv') &
                         (tdf['reject'].astype(str).str.lower() == 'true')]
            print(f"\n  Tukey HSD — cv vs pv (significant only):")
            print(sig_ec[['group1','group2','meandiff','p_adj']].to_string(index=False)
                  if len(sig_ec) else "  (none)")

            return tdf
        except Exception as e:
            print(f"\n  Tukey failed: {e}\n  Falling back to t-tests...")

    # ── t-test fallback ───────────────────────────────────────────────────
    rows = []
    all_tp_plots = ['ctl'] + TIMEPOINTS

    print("\n  t-tests: ctl vs FD within each timepoint x ecad:")
    for tp_plot in all_tp_plots:
        for ec in ECAD:
            g_ctl = data[(data['timepoint_plot'] == 'ctl') &
                         (data['ecad'] == ec) &
                         (data['group'] == 'ctl')][metric].dropna()
            g_fd  = data[(data['timepoint_plot'] == tp_plot) &
                         (data['ecad'] == ec) &
                         (data['group'] == 'FD')][metric].dropna()
            if tp_plot == 'ctl':
                continue   # skip ctl vs ctl
            if len(g_ctl) >= 2 and len(g_fd) >= 2:
                _, p = stats.ttest_ind(g_ctl, g_fd)
                rows.append({'timepoint_plot': tp_plot, 'ecad': ec,
                             'group1': f'ctl_{ec}_ctl',
                             'group2': f'{tp_plot}_{ec}_FD',
                             'p_adj': round(p, 4), 'reject': p < 0.05,
                             'comparison_type': 'ctl_vs_FD'})
                print(f"  {tp_plot} {ec}: ctl(n={len(g_ctl)}) vs FD(n={len(g_fd)}), p={p:.4f}")
            else:
                print(f"  {tp_plot} {ec}: insufficient data")

    print("\n  t-tests: cv vs pv within each timepoint_plot x group:")
    for tp_plot in all_tp_plots:
        for grp in GROUPS:
            gcv = data[(data['timepoint_plot'] == tp_plot) &
                       (data['ecad'] == 'cv') &
                       (data['group'] == grp)][metric].dropna()
            gpv = data[(data['timepoint_plot'] == tp_plot) &
                       (data['ecad'] == 'pv') &
                       (data['group'] == grp)][metric].dropna()
            if len(gcv) >= 2 and len(gpv) >= 2:
                _, p = stats.ttest_ind(gcv, gpv)
                rows.append({'timepoint_plot': tp_plot, 'ecad': 'cv_vs_pv',
                             'group1': f'{tp_plot}_cv_{grp}',
                             'group2': f'{tp_plot}_pv_{grp}',
                             'p_adj': round(p, 4), 'reject': p < 0.05,
                             'comparison_type': 'ecad_cv_vs_pv'})
                print(f"  {tp_plot} {grp}: cv(n={len(gcv)}) vs pv(n={len(gpv)}), p={p:.4f}")

    return pd.DataFrame(rows) if rows else None


# ════════════════════════════════════════════════════════════════════════════
#  STEP 4 — DRAWING
# ════════════════════════════════════════════════════════════════════════════

def _sig_label(p: float) -> str:
    if p < 0.001: return '****'
    if p < 0.01:  return '***'
    if p < 0.05:  return '**'
    return 'ns'


def _bracket(ax, x1, x2, yf, label, lw=1.5, fs=9, hf=0.018):
    """
    Draw a significance bracket at a FIXED axes-fraction height `yf` (0..1),
    independent of the data scale or the panel's ylim, and clipped INSIDE the
    axes so it can never spill outside the graph area.

    x1, x2  : data x-coordinates of the two columns spanned
    yf      : vertical position as a fraction of the panel height (0=bottom,1=top)
    hf      : bracket "tick" height, also in axes-fraction units
    """
    # x stays in data coords; y in axes-fraction coords via a blended transform
    trans = mtransforms.blended_transform_factory(ax.transData, ax.transAxes)
    ax.plot([x1, x1, x2, x2], [yf, yf + hf, yf + hf, yf],
            lw=lw, color='black', solid_capstyle='butt',
            transform=trans, clip_on=True, zorder=6)
    ax.text((x1 + x2) / 2, yf + hf * 1.25, label,
            ha='center', va='bottom', fontsize=fs, fontweight='bold',
            transform=trans, clip_on=True, zorder=6)


def draw_panel(plot_df: pd.DataFrame, metric: str, ylabel: str,
               title: str, tukey_df, ax, ylim=None) -> None:
    """
    Draw one panel.

    X-axis layout (8 positions):
      ctl_cv  ctl_pv  |  2w_cv  2w_pv  |  6w_cv  6w_pv  |  12w_cv  12w_pv

    Color = group (ctl gray, FD purple).
    Fill  = ecad:  cv (ECad-) → hollow (facecolor='none')
                   pv (ECad+) → filled (facecolor=group color)

    ctl positions hold pooled-control data; FD positions hold FD data at
    their respective timepoint.  One group per x-position — no side-by-side
    offset needed.
    """
    data = plot_df[['timepoint_plot', 'group', 'ecad', metric]].dropna()

    n_pos = len(TP_ECAD)                # 8
    xi    = np.arange(n_pos)
    w     = STYLE['violin_width']
    tops  = []

    def _xi(tp_plot, ec):
        return TP_ECAD.index((tp_plot, ec))

    def _marker_style(grp, ec):
        col = PALETTE[grp]
        if ec == 'cv':   # hollow = ECad-
            return dict(facecolors='none', edgecolors=col,
                        linewidths=STYLE['marker_edgewidth'])
        else:            # filled = ECad+
            return dict(facecolors=col, edgecolors=col,
                        linewidths=STYLE['marker_edgewidth'])

    # ── violin ────────────────────────────────────────────────────────────
    if STYLE['show_violin']:
        vdata, vpos, vcol = [], [], []
        for tp_plot, ec in TP_ECAD:
            ix  = _xi(tp_plot, ec)
            grp = 'ctl' if tp_plot == 'ctl' else 'FD'
            vals = data[(data['timepoint_plot'] == tp_plot) &
                        (data['ecad'] == ec) &
                        (data['group'] == grp)][metric].values
            if len(vals) >= 2:
                vdata.append(vals)
                vpos.append(xi[ix])
                vcol.append(PALETTE[grp])
        if vdata:
            parts = ax.violinplot(vdata, positions=vpos, widths=w,
                                  showmeans=False, showextrema=False,
                                  showmedians=False)
            for i, pc in enumerate(parts['bodies']):
                pc.set_facecolor(vcol[i])
                pc.set_edgecolor(vcol[i])
                pc.set_linewidth(STYLE['violin_edgelw'])
                pc.set_alpha(STYLE['bar_alpha'])

    # ── scatter + summary ─────────────────────────────────────────────────
    rng = np.random.default_rng(42)
    for tp_plot, ec in TP_ECAD:
        ix  = _xi(tp_plot, ec)
        grp = 'ctl' if tp_plot == 'ctl' else 'FD'
        vals = data[(data['timepoint_plot'] == tp_plot) &
                    (data['ecad'] == ec) &
                    (data['group'] == grp)][metric].values
        if len(vals) == 0:
            continue
        pos = float(xi[ix])
        tops.append(float(vals.max()))

        jitter = rng.uniform(-STYLE['jitter_width'],
                              STYLE['jitter_width'], len(vals))
        mk_kw = _marker_style(grp, ec)
        ax.scatter(pos + jitter, vals,
                   marker=STYLE['marker'],
                   s=STYLE['marker_size'],
                   alpha=STYLE['point_alpha'],
                   zorder=4, **mk_kw)

        ss    = STYLE['summary_style']
        m_val = np.mean(vals)
        bw    = w * STYLE['mean_bar_width']
        if ss in ('mean_bar', 'mean+sem', 'mean+sd', 'median'):
            center = np.median(vals) if ss == 'median' else m_val
            ax.plot([pos - bw/2, pos + bw/2], [center, center],
                    color=STYLE['color_mean_bar'],
                    lw=STYLE['mean_bar_lw'],
                    linestyle=STYLE['mean_bar_linestyle'],
                    zorder=5, solid_capstyle='butt')
        if ss in ('mean+sem', 'mean+sd'):
            err = (np.std(vals, ddof=1) / np.sqrt(len(vals))
                   if ss == 'mean+sem' else np.std(vals, ddof=1))
            ax.errorbar(pos, m_val, yerr=err,
                        fmt='none',
                        ecolor=STYLE['color_mean_bar'],
                        elinewidth=STYLE['errorbar_lw'],
                        capsize=STYLE['errorbar_capsize'],
                        capthick=STYLE['errorbar_lw'], zorder=5)

    # ── separator lines between timepoint groups ──────────────────────────
    for sep in [1.5, 3.5, 5.5]:   # ctl|2w,  2w|6w,  6w|12w
        ax.axvline(sep, color='lightgray', lw=0.8, linestyle='--', zorder=1)

    # ── significance brackets — two tiers ────────────────────────────────
    #
    #  Tier 1 (low):  cv vs pv  — within each timepoint_plot × group
    #                 Short bracket spanning the two adjacent columns.
    #                 Only drawn when significant (ns suppressed).
    #
    #  Tier 2 (high): ctl (pooled) vs FD — per timepoint × ecad
    #                 Drawn in black above the cv/pv tier.
    #                 Only drawn when significant (ns suppressed) — v14 change.
    #
    # Comparisons are collected FIRST (before y-limits are finalised) so that
    # headroom is reserved ONLY when a bracket will actually be drawn — and
    # reserved for BOTH auto and fixed ylim panels, so brackets never overlap
    # plotted data/violins regardless of where the ylim came from.
    tier1, tier2 = [], []      # (x_left, x_right, label, lw, fs)
    if tukey_df is not None and 'group1' in tukey_df.columns and tops:
        def _find(c1, c2):
            hit = tukey_df[
                ((tukey_df['group1'] == c1) & (tukey_df['group2'] == c2)) |
                ((tukey_df['group1'] == c2) & (tukey_df['group2'] == c1))]
            return float(hit['p_adj'].iloc[0]) if len(hit) else None

        # Tier 1: cv vs pv within each timepoint_plot × group (significant only)
        for tp_plot in ['ctl'] + list(TIMEPOINTS):
            grp = 'ctl' if tp_plot == 'ctl' else 'FD'
            p = _find(f'{tp_plot}_cv_{grp}', f'{tp_plot}_pv_{grp}')
            if p is not None and _sig_label(p) != 'ns':
                tier1.append((float(xi[_xi(tp_plot, 'cv')]),
                              float(xi[_xi(tp_plot, 'pv')]), _sig_label(p),
                              STYLE['bracket_lw'] * 0.8,
                              STYLE['bracket_fontsize'] - 1))
        # Tier 2: ctl (pooled) vs FD per timepoint × ecad (significant only)
        for tp_plot in TIMEPOINTS:
            for ec in ECAD:
                p = _find(f'ctl_{ec}_ctl', f'{tp_plot}_{ec}_FD')
                if p is not None and _sig_label(p) != 'ns':
                    tier2.append((float(xi[_xi('ctl', ec)]),
                                  float(xi[_xi(tp_plot, ec)]), _sig_label(p),
                                  STYLE['bracket_lw'], STYLE['bracket_fontsize']))

    n_brackets = len(tier1) + len(tier2)

    # ── set y-limits BEFORE drawing brackets, so bracket layout knows the
    #    ceiling. Headroom is reserved whenever brackets will be drawn, even
    #    for a fixed ylim, so the bracket band never overlaps the data.
    if ylim is not None:
        y0, y1 = ylim[0], ylim[1]
        if n_brackets:
            span = y1 - y0
            y1 = y0 + span * (1.0 + STYLE['data_headroom'])
        ax.set_ylim(y0, y1)
    else:
        if tops:
            dmax = max(tops)
            headroom = STYLE['data_headroom'] if n_brackets else 0.05
            ax.set_ylim(0, dmax * (1.0 + headroom) if dmax > 0 else 1)
        else:
            ax.set_ylim(bottom=0)

    # ── significance brackets, placed in AXES-FRACTION space (0..1) ────────
    # Laid out from the top of a reserved band downward, so every bracket
    # sits inside the just-reserved headroom, never touching plotted data.
    if n_brackets:
        yf = STYLE['bracket_band_top']
        step = STYLE['bracket_row_step']
        for (x1, x2, lbl, lw, fs) in tier2:
            _bracket(ax, x1, x2, yf, lbl, lw=lw, fs=fs,
                     hf=STYLE['bracket_tick_h'])
            yf -= step
        for (x1, x2, lbl, lw, fs) in tier1:
            _bracket(ax, x1, x2, yf, lbl, lw=lw, fs=fs,
                     hf=STYLE['bracket_tick_h'])
            yf -= step
        if yf < 0.55:
            warnings.warn(f"{metric}: many significance brackets "
                          f"({n_brackets}); they reach mid-panel. "
                          f"Consider raising bracket_band_top spacing or the ylim.")

    # ── axes cosmetics ────────────────────────────────────────────────────
    ax.set_xticks(xi)
    ax.set_xticklabels(X_LABELS,
                       fontsize=STYLE['tick_labelsize'],
                       fontweight='bold', rotation=30, ha='right')
    ax.set_ylabel(ylabel, fontsize=STYLE['fontsize_ylabel'])
    ax.set_title(title, fontsize=STYLE['fontsize_title'], pad=10,
                 fontweight=STYLE['fontweight_title'], loc='left')
    ax.set_xlim(-0.6, n_pos - 0.4)
    # (y-limits were set above, before bracket placement)

    ax.yaxis.set_major_formatter(
        mticker.FuncFormatter(lambda x, _: f'{x:.4g}')
    )
    ax.tick_params(axis='both', which='major',
                   labelsize=STYLE['tick_labelsize'],
                   width=STYLE['tick_width'],
                   length=STYLE['tick_length'],
                   direction=STYLE['tick_direction'],
                   color='black')

    for spine in ['top', 'right', 'bottom', 'left']:
        visible = spine not in ('top', 'right') or \
                  STYLE.get(f'spine_{spine}', False)
        ax.spines[spine].set_visible(visible)
        if visible:
            ax.spines[spine].set_linewidth(STYLE['spine_lw'])
            ax.spines[spine].set_color('black')

    if STYLE['grid_horizontal']:
        ax.yaxis.grid(True, linestyle=STYLE['grid_linestyle'],
                      alpha=STYLE['grid_alpha'], linewidth=STYLE['grid_lw'],
                      color='gray')
    ax.set_axisbelow(True)

    # ── legend ────────────────────────────────────────────────────────────
    handles = [
        mlines.Line2D([], [], marker='o', linestyle='None',
                      markerfacecolor='none',
                      markeredgecolor=PALETTE['ctl'],
                      markeredgewidth=STYLE['marker_edgewidth'],
                      markersize=6, label='Control  cv (ECad-)'),
        mlines.Line2D([], [], marker='o', linestyle='None',
                      markerfacecolor=PALETTE['ctl'],
                      markeredgecolor=PALETTE['ctl'],
                      markeredgewidth=STYLE['marker_edgewidth'],
                      markersize=6, label='Control  pv (ECad+)'),
        mlines.Line2D([], [], marker='o', linestyle='None',
                      markerfacecolor='none',
                      markeredgecolor=PALETTE['FD'],
                      markeredgewidth=STYLE['marker_edgewidth'],
                      markersize=6, label='FD  cv (ECad-)'),
        mlines.Line2D([], [], marker='o', linestyle='None',
                      markerfacecolor=PALETTE['FD'],
                      markeredgecolor=PALETTE['FD'],
                      markeredgewidth=STYLE['marker_edgewidth'],
                      markersize=6, label='FD  pv (ECad+)'),
    ]
    ax.legend(handles=handles,
              fontsize=STYLE['fontsize_legend'],
              frameon=STYLE['legend_frameon'],
              loc=STYLE['legend_location'],
              bbox_to_anchor=(1.01, 1.0))


# ════════════════════════════════════════════════════════════════════════════
#  PLOTS REGISTRY
# ════════════════════════════════════════════════════════════════════════════

PLOTS = [
    dict(metric='A_mito_count_per_gfp_area',
         ylabel='Mitolysosome count / GFP area (µm²)',
         title ='A  Mitolysosome number per mitochondrial area',
         fname ='A_mito_count_per_GFP_area',
         ylim  =(0, 0.025)),
    dict(metric='B_mito_area_per_gfp_area',
         ylabel='Mitolysosome area (µm²) / GFP area (µm²)',
         title ='B  Mitolysosome area fraction of mitochondrial area',
         fname ='B_mito_area_per_GFP_area',
         ylim  =(0, 0.02)),
    dict(metric='C_mito_size_per_gfp_area',
         ylabel='Mean mitolysosome size (µm²) / GFP area (µm²)',
         title ='C  Mitolysosome mean size per mitochondrial area',
         fname ='C_mito_size_per_GFP_area',
         ylim  =(0, 0.00015)),
    dict(metric='D_mito_count_per_nuclei',
         ylabel='Mitolysosome count / Nuclei',
         title ='D  Mitolysosome number per cell',
         fname ='D_mito_count_per_nuclei',
         ylim  =(0, 3)),
    dict(metric='E_mito_area_per_nuclei',
         ylabel='Mitolysosome area (µm²) / Nuclei',
         title ='E  Mitolysosome area per cell',
         fname ='E_mito_area_per_nuclei',
         ylim  =(0, 3)),
    dict(metric='F_gfp_area_per_nuclei',
         ylabel='GFP area (µm²) / Nuclei',
         title ='F  Mitochondrial area per cell',
         fname ='F_GFP_area_per_nuclei',
         ylim  =(0, 200)),
    dict(metric='G_mito_count_per_image_area',
         ylabel='Mitolysosome count / Image area (µm²)',
         title ='G  Mitolysosome density',
         fname ='G_mito_count_per_image_area',
         ylim  =(0, 0.015)),
    dict(metric='H_mito_eccentricity',
         ylabel='Mitolysosome eccentricity',
         title ='H  Mitolysosome shape (eccentricity)',
         fname ='H_mito_eccentricity',
         ylim  =(0, 0.2)),
    dict(metric='I_gfp_intensity',
         ylabel='GFP intensity (a.u.)',
         title ='I  Mitochondrial network intensity',
         fname ='I_GFP_intensity',
         ylim  =(0, 1000)),
    dict(metric='J_mcherry_intensity',
         ylabel='mCherry intensity (a.u.)',
         title ='J  mCherry intensity',
         fname ='J_mCherry_intensity',
         ylim  =(0, 1000)),
    dict(metric='K_mito_intensity',
         ylabel='Mitolysosome intensity (a.u.)',
         title ='K  Mitolysosome intensity',
         fname ='K_mitolysosome_intensity',
         ylim  =(0, 1000)),
    dict(metric='L_mito_mean_size',
         ylabel='Mean mitolysosome size (µm²)',
         title ='L  Mitolysosome absolute mean size',
         fname ='L_mito_mean_size',
         ylim  =(0, 1.5)),
    dict(metric='M_gfp_eccentricity',
         ylabel='GFP eccentricity (a.u.)',
         title ='M  Mitochondrial shape (GFP eccentricity)',
         fname ='M_GFP_eccentricity',
         ylim  =(0.7, 0.9)),
    dict(metric='N_gfp_area_per_nuclei',
         ylabel='GFP area (µm²) / Nuclei',
         title ='N  Mitochondrial area per cell (GFP area / Nuclei)',
         fname ='N_GFP_area_per_nuclei',
         ylim  =(0, 200)),

    # ── Ratio / mitophagy-index metrics (ratio-based pipeline) ────────────
    # These surface the per-object GFP/mCherry ratio data introduced when
    # mitolysosomes were redefined by intensity ratio rather than GFP overlap.
    dict(metric='R1_mito_fraction',
         ylabel='Mitolysosomes / mCherry puncta (fraction)',
         title ='R1  Mitophagy index (mitolysosome fraction of mCherry)',
         fname ='R1_mito_fraction',
         ylim  =(0.8, 1.2)),
    dict(metric='R2_mcherry_gfp_ratio_median',
         ylabel='Median GFP / mCherry ratio (all mCherry)',
         title ='R2  Reporter balance — median GFP/mCherry per image',
         fname ='R2_mCherry_GFP_ratio_median'),
    dict(metric='R3_mito_gfp_ratio_median',
         ylabel='Median GFP / mCherry ratio (mitolysosomes)',
         title ='R3  GFP quench depth in mitolysosomes',
         fname ='R3_mito_GFP_ratio_median'),
]


# ════════════════════════════════════════════════════════════════════════════
#  ENTRY POINT
# ════════════════════════════════════════════════════════════════════════════

def _apply_fixed_axes_size(fig, ax) -> None:
    fw = fig.get_figwidth()
    fh = fig.get_figheight()

    ax_w_in = STYLE['fig_width'] * 0.62
    ax_h_in = STYLE['axes_height_in']

    left_in   = 0.85
    right_in  = 1.40
    bottom_in = 0.90
    top_in    = 0.55

    left   = left_in   / fw
    bottom = bottom_in / fh
    right  = left   + ax_w_in / fw
    top    = bottom + ax_h_in / fh

    fig.subplots_adjust(left=left, right=right, bottom=bottom, top=top)

def main(data_dir: Path, output_dir: Path):
    output_dir.mkdir(parents=True, exist_ok=True)
    setup_illustrator_style()

    print("\n" + "="*60)
    print("  Mitochondria  —  Statistics & Plots  (FS050 ECad edition)")
    print("  Controls pooled across timepoints  |  ECad- = cv,  ECad+ = pv")
    print("="*60)
    print(f"\n  PLOT_UNIT = '{PLOT_UNIT}'  "
          f"({'one dot per animal' if PLOT_UNIT == 'animal' else 'one dot per image'})")

    per_image_df, per_id_df = load_and_build(data_dir)

    plot_df    = per_image_df if PLOT_UNIT == 'image' else per_id_df
    unit_label = 'images'    if PLOT_UNIT == 'image' else 'animals'
    n_units    = len(plot_df) if PLOT_UNIT == 'image' else per_id_df['animal_id'].nunique()

    print(f"\n  {len(per_image_df)} images | "
          f"{per_id_df['animal_id'].nunique()} animals | "
          f"plotting {n_units} {unit_label}\n")
    print(plot_df.groupby(['timepoint_plot', 'ecad', 'group'])
          .size().rename(f'n_{unit_label}').reset_index().to_string(index=False))

    # save tables
    per_image_df.to_csv(output_dir / 'per_image_metrics.csv',  index=False)
    per_id_df.to_csv(   output_dir / 'per_animal_metrics.csv', index=False)
    print("\n  Tables saved.")

    # individual plots
    tukey_cache = {}
    stat_rows   = []

    for p in PLOTS:
        tdf = run_stats(plot_df, p['metric'], p['title'])
        tukey_cache[p['metric']] = tdf

        fig, ax = plt.subplots(figsize=(STYLE['fig_width'], STYLE['fig_height']))
        fig.patch.set_facecolor('white')
        draw_panel(plot_df, p['metric'], p['ylabel'], p['title'], tdf, ax,
                   ylim=p.get('ylim'))
        _apply_fixed_axes_size(fig, ax)

        pdf_path = output_dir / f"{p['fname']}.pdf"
        plt.savefig(pdf_path, dpi=300, bbox_inches='tight', format='pdf')
        print(f"  Saved PDF: {pdf_path.name}")

        svg_path = output_dir / f"{p['fname']}.svg"
        plt.savefig(svg_path, bbox_inches='tight', format='svg')
        print(f"  Saved SVG: {svg_path.name}")

        plt.close()

        if tdf is not None and 'p_adj' in tdf.columns:
            tmp = tdf.copy()
            tmp.insert(0, 'metric', p['metric'])
            tmp['sig'] = tmp['p_adj'].apply(_sig_label)
            if 'comparison_type' not in tmp.columns:
                tmp['comparison_type'] = 'ctl_vs_FD'
            stat_rows.append(tmp)

    # ── combined figure (dynamic grid) ───────────────────────────────────
    n_plots = len(PLOTS)
    n_cols  = 3
    n_rows  = -(-n_plots // n_cols)    # ceiling division
    print(f"\n  Creating combined figure ({n_rows}×{n_cols})...")

    fig, axes = plt.subplots(n_rows, n_cols,
                             figsize=(STYLE['fig_width'] * n_cols,
                                      STYLE['fig_height'] * n_rows))
    fig.patch.set_facecolor('white')
    axes_flat = axes.ravel()
    for idx, p in enumerate(PLOTS):
        draw_panel(plot_df, p['metric'], p['ylabel'], p['title'],
                   tukey_cache[p['metric']], axes_flat[idx],
                   ylim=p.get('ylim'))
    for idx in range(n_plots, len(axes_flat)):
        axes_flat[idx].set_visible(False)

    plt.tight_layout(pad=2.0)

    combined_pdf = output_dir / 'combined_all_metrics.pdf'
    plt.savefig(combined_pdf, dpi=300, bbox_inches='tight', format='pdf')
    print(f"  Saved combined PDF: {combined_pdf.name}")
    plt.close()

    # statistics table
    if stat_rows:
        stat_df = pd.concat(stat_rows, ignore_index=True)
        stat_df.to_csv(output_dir / 'statistics_summary.csv', index=False)
        print("  Statistics CSV → statistics_summary.csv")
    else:
        print("  No statistics table (insufficient data)")

    print(f"\n  {'='*60}")
    print(f"  All outputs → {output_dir}")
    print(f"  {'='*60}\n")


# ─────────────────────────────────────────────────────────────────────────────
#  !! EDIT THESE TWO PATHS !!
# ─────────────────────────────────────────────────────────────────────────────
DATA_DIR   = Path("/Volumes/Fumi3_AW/ClaudePythonfiles/FS050_Liver_ECad_Male/FS050_v14_1/data/FS050")
OUTPUT_DIR = Path("/Volumes/Fumi3_AW/ClaudePythonfiles/FS050_Liver_ECad_Male/FS050_v14_1/data/stats_plots_v15_animal")
# ─────────────────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    main(DATA_DIR, OUTPUT_DIR)
