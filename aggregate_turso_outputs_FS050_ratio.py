"""
=============================================================================
  aggregate_turso_outputs_FS050_ratio.py
  Turso chunked CSV  →  FS050 combined CSV format
=============================================================================

The Turso HPC pipeline writes one CSV per image into:
    OUTPUT_FOLDER/data/chunked/
        measurements_{stem}.csv

This script reads every chunked CSV and writes the three combined files
that mitochondria_pipeline_FS050.py produces in OUTPUT_FOLDER/data/:
    all_measurements.csv        — all per-object measurements (concat)
    object_counts.csv           — object counts per file × type
    summary_statistics.csv      — mean/std area & intensity per file × type

Notes (ratio pipeline):
  - mCherry rows now carry extra per-object columns from the ratio-based
    mitolysosome pipeline (gfp_mean_sub, mcherry_mean_sub, gfp_mcherry_ratio,
    is_mitolysosome). These pass through all_measurements.csv unchanged via the
    concat — no special handling is needed here, and the FS050 plotting script
    is where they get turned into ratio/mitophagy-index metrics.
  - Filenames are sanitised before any sort/group (a single NaN filename mixed
    with strings otherwise crashes with a float-vs-str TypeError).

USAGE
-----
  # Explicit paths (recommended):
  python3 aggregate_turso_outputs_FS050_ratio.py \
      --chunked-dir /home/suomifum/ondemand/data/FS050/results/data/chunked \
      --output-dir  /home/suomifum/ondemand/data/FS050/results/data

  # Dry-run: report what would be done without writing anything
  python3 aggregate_turso_outputs_FS050_ratio.py --dry-run

=============================================================================
"""

import argparse
import sys
from datetime import datetime
from pathlib import Path

import pandas as pd


# ── helpers ───────────────────────────────────────────────────────────────

def log(message: str) -> None:
    print(f"[{datetime.now().strftime('%H:%M:%S')}] {message}", flush=True)


def collect_csvs(chunked_dir: Path, prefix: str) -> list:
    return sorted(chunked_dir.glob(f"{prefix}_*.csv"))


def safe_read(path: Path) -> pd.DataFrame | None:
    try:
        df = pd.read_csv(path)
        if df.empty:
            log(f"  WARNING: empty file skipped — {path.name}")
            return None
        return df
    except Exception as exc:
        log(f"  WARNING: could not read {path.name} — {exc}")
        return None


def load_and_concat(files: list, label: str) -> pd.DataFrame | None:
    """Read a list of CSV files, concat, and report. Returns None if none load."""
    frames = []
    for p in files:
        df = safe_read(p)
        if df is not None:
            if 'filename' in df.columns:
                n_null = int(df['filename'].isna().sum())
                if n_null:
                    log(f"  NOTE: {p.name} has {n_null} row(s) with a blank "
                        f"filename — inspect this chunk CSV.")
            frames.append(df)
            log(f"  {p.name:60s}  {len(df):>6,} rows")
    if not frames:
        log(f"  WARNING: no readable {label} files — skipping.")
        return None
    combined = pd.concat(frames, ignore_index=True)
    log(f"  → {label}: {len(combined):,} rows total from {len(frames)} file(s)")
    return combined


def sanitize_filenames(df: pd.DataFrame | None, label: str) -> pd.DataFrame | None:
    """
    Drop rows whose 'filename' is missing/blank and coerce the column to str.

    A single NaN (float) mixed in with string filenames breaks every downstream
    sorted()/set operation with:
        TypeError: '<' not supported between instances of 'float' and 'str'
    Such rows cannot be attributed to an image, so they are removed (with a
    warning) rather than relabelled. Returns None if nothing remains.
    """
    if df is None or 'filename' not in df.columns:
        return df

    bad = df['filename'].isna() | (
        df['filename'].astype(str).str.strip().isin(['', 'nan', 'None', 'NaN'])
    )
    n_bad = int(bad.sum())
    if n_bad:
        log(f"  WARNING: dropping {n_bad} {label} row(s) with missing/blank "
            f"filename.")
        df = df[~bad].copy()

    if df.empty:
        return None

    df['filename'] = df['filename'].astype(str)
    return df


# ── main ──────────────────────────────────────────────────────────────────

def aggregate(chunked_dir: Path, output_dir: Path, dry_run: bool) -> None:

    log("="*65)
    log("  Turso → FS050  CSV Aggregator")
    log("="*65)
    log(f"  Chunked input  : {chunked_dir}")
    log(f"  Combined output: {output_dir}")
    if dry_run:
        log("  *** DRY-RUN mode — no files will be written ***")
    log("")

    # ── 1. Collect measurement files ──────────────────────────────────────
    meas_files = collect_csvs(chunked_dir, "measurements")
    log(f"Found {len(meas_files)} measurement file(s)")

    if not meas_files:
        log("ERROR: No measurement CSVs found — nothing to aggregate.")
        sys.exit(1)

    # ── 2. Load & concatenate ─────────────────────────────────────────────
    log("\nReading measurement files...")
    all_measurements = load_and_concat(meas_files, "measurements")

    if all_measurements is None:
        log("ERROR: All measurement files were empty or unreadable.")
        sys.exit(1)

    # Guard against rows with missing/blank filename (e.g. a trailing blank
    # line or an unparsed stem in a chunk CSV), which otherwise break the
    # sorted()/groupby calls below with a float-vs-str TypeError.
    all_measurements = sanitize_filenames(all_measurements, "measurement")
    if all_measurements is None:
        log("ERROR: No measurement rows remain after dropping blank filenames.")
        sys.exit(1)

    log(f"\nall_measurements : {len(all_measurements):,} rows total")

    # ── 3. object_counts ──────────────────────────────────────────────────
    # Matches: results.groupby(['filename','object_type']).size()
    object_counts = (
        all_measurements
        .groupby(['filename', 'object_type'], sort=True)
        .size()
        .reset_index(name='count')
    )
    log(f"object_counts    : {len(object_counts):,} rows  "
        f"({object_counts['filename'].nunique()} files × "
        f"{object_counts['object_type'].nunique()} types)")

    # ── 4. summary_statistics ─────────────────────────────────────────────
    # Matches: results.groupby(['filename','object_type']).agg(...)
    summary_statistics = (
        all_measurements
        .groupby(['filename', 'object_type'], sort=True)
        .agg(
            n               = ('label',          'count'),
            area_mean       = ('area',            'mean'),
            area_std        = ('area',            'std'),
            intensity_mean  = ('intensity_mean',  'mean'),
            intensity_std   = ('intensity_mean',  'std'),
        )
        .round(3)
    )
    log(f"summary_statistics: {len(summary_statistics):,} rows")

    # ── 5. Validation report ──────────────────────────────────────────────
    log("\n" + "-"*65)
    log("  Validation summary")
    log("-"*65)

    files_in_meas  = sorted(all_measurements['filename'].unique())
    expected_types = {'Nuclei', 'GFP', 'mCherry', 'Mitolysosomes', 'mCherry_all'}
    found_types    = set(all_measurements['object_type'].unique())
    missing_types  = expected_types - found_types

    log(f"  Unique files   : {len(files_in_meas)}")

    if missing_types:
        log(f"  WARNING: object_type(s) missing from data: {missing_types}")
    else:
        log(f"  Object types   : {sorted(found_types)}")

    # Flag files missing any object type
    type_counts_per_file = (
        object_counts.groupby('filename')['object_type'].nunique()
    )
    incomplete = type_counts_per_file[
        type_counts_per_file < len(expected_types)
    ]
    if not incomplete.empty:
        log(f"  WARNING: {len(incomplete)} file(s) have fewer than "
            f"{len(expected_types)} object types:")
        for fname in incomplete.index:
            present = set(
                object_counts.loc[
                    object_counts['filename'] == fname, 'object_type'
                ]
            )
            log(f"    {fname}  →  {present}")
    else:
        log(f"  All files have all {len(expected_types)} object types  ✓")

    # ── 6. Write outputs ──────────────────────────────────────────────────
    log("\n" + "-"*65)
    log("  Writing combined files")
    log("-"*65)

    out_meas    = output_dir / 'all_measurements.csv'
    out_cnt     = output_dir / 'object_counts.csv'
    out_summary = output_dir / 'summary_statistics.csv'

    if dry_run:
        log(f"  [DRY-RUN] would write → {out_meas}")
        log(f"  [DRY-RUN] would write → {out_cnt}")
        log(f"  [DRY-RUN] would write → {out_summary}")
    else:
        output_dir.mkdir(parents=True, exist_ok=True)

        all_measurements.to_csv(out_meas, index=False)
        log(f"  Wrote → {out_meas}")

        object_counts.to_csv(out_cnt, index=False)
        log(f"  Wrote → {out_cnt}")

        summary_statistics.to_csv(out_summary)   # keep MultiIndex as row labels
        log(f"  Wrote → {out_summary}")

    log("\n" + "="*65)
    log("  AGGREGATION COMPLETE")
    log("="*65 + "\n")


# ── entry point ───────────────────────────────────────────────────────────

if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Aggregate FS050 Turso chunked CSVs into combined format"
    )
    parser.add_argument(
        "--chunked-dir",
        type=Path,
        default=None,
        help="Path to the chunked/ directory. "
             "Default: <script directory>/data/chunked"
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=None,
        help="Directory to write the three combined CSVs. "
             "Default: <script directory>/data"
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Report what would be done without writing any files"
    )
    args = parser.parse_args()

    script_dir  = Path(__file__).resolve().parent
    chunked_dir = args.chunked_dir or (script_dir / "data" / "chunked")
    output_dir  = args.output_dir  or (script_dir / "data")

    if not chunked_dir.exists():
        log(f"ERROR: chunked directory not found: {chunked_dir}")
        sys.exit(1)

    aggregate(chunked_dir, output_dir, dry_run=args.dry_run)
