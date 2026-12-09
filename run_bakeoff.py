#!/usr/bin/env python3
"""
CLI entrypoint for the multi-model zero-shot antibody bake-off evaluation pipeline.
Runs sequence developability triage, applies orthogonal structural gates,
performs CDR-H3/L3 diversity clustering, and exports a balanced 96-well plate manifest.
"""

from __future__ import annotations

import argparse
import json
import logging
from pathlib import Path
from typing import List

import pandas as pd

from eval.developability import run_developability_batch
from eval.plate_selector import export_plate_map, select_96_well_plate

DEFAULT_MODELS = [
    "opendde_v2",
    "rfd4_proteina",
    "boltzgen",
    "mosaic",
    "opengerminal",
]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run developability triage and 96-well plate selection for zero-shot antibody bake-offs."
    )
    parser.add_argument(
        "--input",
        type=Path,
        default=Path("data/example_run/mock_candidates.csv"),
        help="Input CSV with candidate sequences and orthogonal refolding metrics.",
    )
    parser.add_argument(
        "--outdir",
        type=Path,
        default=Path("outputs/example_run"),
        help="Directory to write developability report, synthesis manifest, and 96-well plate map.",
    )
    parser.add_argument(
        "--models",
        nargs="+",
        default=DEFAULT_MODELS,
        help="Ordered list of models included in the bake-off.",
    )
    parser.add_argument("--min-iptm", type=float, default=0.60, help="Minimum orthogonal ipTM.")
    parser.add_argument("--min-scdockq", type=float, default=0.23, help="Minimum orthogonal scDockQ.")
    parser.add_argument("--max-paratope-rmsd", type=float, default=2.0, help="Maximum paratope RMSD (A).")
    parser.add_argument("--min-epitope-recall", type=float, default=0.50, help="Minimum native epitope recall.")
    parser.add_argument("--h3-identity", type=float, default=0.80, help="CDR-H3/L3 clustering identity threshold.")
    parser.add_argument("--seed", type=int, default=42, help="Random seed for well-position layout.")
    parser.add_argument(
        "--no-dedupe",
        action="store_true",
        help="Disable exact sequence deduplication across models.",
    )
    return parser.parse_args()


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(levelname)s | %(message)s")
    args = parse_args()

    if not args.input.exists():
        raise FileNotFoundError(f"Input file not found: {args.input}")

    raw_df = pd.read_csv(args.input)
    logging.info("Loaded %d candidate designs from %s", len(raw_df), args.input)

    dev_df = run_developability_batch(raw_df)
    merge_keys: List[str] = ["design_id", "model_name"]
    overlap_cols = [c for c in dev_df.columns if c in raw_df.columns and c not in merge_keys]
    merged_df = raw_df.drop(columns=overlap_cols).merge(dev_df, on=merge_keys, how="inner")

    selected_df = select_96_well_plate(
        merged_df=merged_df,
        models=args.models,
        min_iptm=args.min_iptm,
        min_scdockq=args.min_scdockq,
        max_paratope_rmsd=args.max_paratope_rmsd,
        min_epitope_recall=args.min_epitope_recall,
        h3_identity_cutoff=args.h3_identity,
        dedupe_exact=not args.no_dedupe,
        seed=args.seed,
    )
    plate_map_df = export_plate_map(selected_df)

    args.outdir.mkdir(parents=True, exist_ok=True)
    dev_path = args.outdir / "developability_scored.csv"
    synth_path = args.outdir / "round1_96well_synthesis.csv"
    map_path = args.outdir / "round1_96well_platemap.csv"
    summary_path = args.outdir / "bakeoff_summary.json"

    merged_df.to_csv(dev_path, index=False)
    selected_df.to_csv(synth_path, index=False)
    plate_map_df.to_csv(map_path, index=False)

    summary = {
        "input_rows": len(raw_df),
        "selected_design_wells": len(selected_df),
        "attrition": selected_df.attrs.get("attrition", {}),
        "per_model_counts": selected_df.attrs.get("per_model_counts", {}),
        "control_wells": selected_df.attrs.get("control_wells", {}),
        "seed": args.seed,
    }
    summary_path.write_text(json.dumps(summary, indent=2))

    logging.info("Saved synthesis list (%d designs) -> %s", len(selected_df), synth_path)
    logging.info("Saved full 96-well plate map -> %s", map_path)
    logging.info("Per-model allocation: %s", summary["per_model_counts"])


if __name__ == "__main__":
    main()
