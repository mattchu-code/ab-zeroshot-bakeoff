"""
Orthogonal structural gating, CDR-H3/L3 diversity clustering, and balanced 96-well
plate export for multi-model zero-shot antibody bake-offs.

Changes vs. v1:
  * (model_name, design_id) uid; hard error on collisions; cluster ids prefixed by model
  * bounded, rank-stable composite score (penalty capped)
  * per-gate attrition + NaN logging; typed empty returns; dev_pass NaN-safe
  * clustering on trimmed H3 core AND L3, sorted by score inside the function
  * optional exact-duplicate removal across models (convergence recorded)
  * seeded shuffle of plate positions so model is not confounded with well position
  * two interior control wells (configurable) and a full 96-row plate map export
"""

from __future__ import annotations

import logging
from typing import Dict, List, Optional, Tuple

import pandas as pd

log = logging.getLogger(__name__)

try:
    from rapidfuzz.distance import Levenshtein as _RFL
except ImportError:  # pragma: no cover
    _RFL = None

ALL_WELLS = [f"{r}{c:02d}" for r in "ABCDEFGH" for c in range(1, 13)]
# Interior, well separated. Edge wells are the evaporation-prone ones.
DEFAULT_CONTROL_WELLS = {"C10": "positive_control", "F03": "isotype_or_blank"}

REQUIRED_COLS = {"design_id", "model_name", "dev_pass", "cdr_h3", "liability_penalty",
                 "ortho_iptm", "ortho_scdockq", "paratope_rmsd", "epitope_recall"}
EXTRA_COLS = ["uid", "composite_score", "h3_cluster_id", "is_cluster_rep"]


def normalized_levenshtein(s1: str, s2: str) -> float:
    """Normalized edit distance in [0, 1]."""
    if s1 == s2:
        return 0.0
    if not s1 or not s2:
        return 1.0
    if _RFL is not None:
        return _RFL.normalized_distance(s1, s2)
    len1, len2 = len(s1), len(s2)
    dp = list(range(len2 + 1))
    for i, c1 in enumerate(s1, start=1):
        prev, dp[0] = dp[0], i
        for j, c2 in enumerate(s2, start=1):
            temp = dp[j]
            dp[j] = min(dp[j] + 1, dp[j - 1] + 1, prev + (c1 != c2))
            prev = temp
    return dp[len2] / max(len1, len2)


def h3_core(cdr: str, n_trim: int = 2, c_trim: int = 3) -> str:
    """Trim germline-encoded flanks (e.g. AR... / ...FDY) so they don't inflate identity.
    Short loops are left whole."""
    return cdr[n_trim:len(cdr) - c_trim] if len(cdr) >= 10 else cdr


def greedy_cdr_h3_cluster(df: pd.DataFrame, identity_threshold: float = 0.80,
                          prefix: str = "") -> pd.DataFrame:
    """Greedy centroid clustering on (trimmed H3 core, L3). Input is sorted by composite_score
    here (if present), so the best design of each family is always the representative.
    If 'cdr_l3' is absent or empty (VHH), clustering uses H3 alone."""
    max_dist = 1.0 - identity_threshold
    if "composite_score" in df.columns:
        df = df.sort_values("composite_score", ascending=False, kind="stable")
    h3s = df["cdr_h3"].fillna("").astype(str).map(h3_core)
    l3s = df["cdr_l3"].fillna("").astype(str) if "cdr_l3" in df.columns else pd.Series("", index=df.index)

    cents: List[Tuple[str, str]] = []
    ids, reps = [], []
    for h3, l3 in zip(h3s, l3s):
        hit = next((i for i, (ch, cl) in enumerate(cents)
                    if normalized_levenshtein(h3, ch) <= max_dist
                    and normalized_levenshtein(l3, cl) <= max_dist), None)
        if hit is None:
            cents.append((h3, l3))
            ids.append(f"{prefix}{len(cents) - 1}")
            reps.append(True)
        else:
            ids.append(f"{prefix}{hit}")
            reps.append(False)
    out = df.copy()
    out["h3_cluster_id"] = ids
    out["is_cluster_rep"] = reps
    return out


def compute_composite_score(df: pd.DataFrame, w_penalty: float = 0.15,
                            penalty_cap: float = 30.0) -> pd.DataFrame:
    """0.45*ipTM + 0.30*scDockQ + 0.25*epitope_recall - w_penalty * min(penalty, cap)/cap.
    Capping keeps liabilities a tiebreaker-sized term, not the dominant one."""
    out = df.copy()
    pen = out["liability_penalty"].clip(lower=0, upper=penalty_cap) / penalty_cap
    out["composite_score"] = (0.45 * out["ortho_iptm"] + 0.30 * out["ortho_scdockq"]
                              + 0.25 * out["epitope_recall"] - w_penalty * pen).round(4)
    return out


def _empty_plate(df: pd.DataFrame) -> pd.DataFrame:
    out = df.iloc[0:0].copy()
    for c in EXTRA_COLS:
        if c not in out.columns:
            out[c] = pd.Series(dtype="object")
    out.insert(0, "plate_well", pd.Series(dtype="object"))
    return out


def select_96_well_plate(
    merged_df: pd.DataFrame,
    models: List[str],
    min_iptm: float = 0.60,
    min_scdockq: float = 0.23,  # DockQ 'acceptable' cut; confirm for predicted scDockQ
    max_paratope_rmsd: float = 2.0,
    min_epitope_recall: float = 0.50,
    h3_identity_cutoff: float = 0.80,
    total_design_wells: Optional[int] = None,
    control_wells: Optional[Dict[str, str]] = None,
    dedupe_exact: bool = True,
    seed: int = 0,
) -> pd.DataFrame:
    """Gate, dedupe, cluster, fill per-model quotas, top up, then randomise well positions.
    Returns design rows only (with 'plate_well'); use export_plate_map() for all 96 wells.
    Diagnostics are logged and attached as .attrs['attrition'] / ['per_model_counts']."""
    if not models:
        raise ValueError("models must be non-empty")
    missing = REQUIRED_COLS - set(merged_df.columns)
    if missing:
        raise ValueError(f"merged_df missing columns: {sorted(missing)}")

    control_wells = DEFAULT_CONTROL_WELLS if control_wells is None else control_wells
    bad = [w for w in control_wells if w not in ALL_WELLS]
    if bad:
        raise ValueError(f"invalid control wells: {bad}")
    n_design = total_design_wells if total_design_wells is not None else 96 - len(control_wells)
    if n_design + len(control_wells) > 96:
        raise ValueError("design wells + control wells exceed 96")

    df = merged_df.copy()
    df["uid"] = df["model_name"].astype(str) + "::" + df["design_id"].astype(str)
    if not df["uid"].is_unique:
        dups = df.loc[df["uid"].duplicated(), "uid"].unique()[:5]
        raise ValueError(f"duplicate (model_name, design_id) rows, e.g. {list(dups)}")
    unknown = set(df["model_name"]) - set(models)
    if unknown:
        log.warning("rows from models not in `models` are ignored: %s", sorted(unknown))
        df = df[df["model_name"].isin(models)]

    # A left/outer merge leaves dev_pass as object dtype with NaN; treat NaN as fail.
    df["dev_pass"] = df["dev_pass"].fillna(False).astype(bool)
    metric_cols = ["ortho_iptm", "ortho_scdockq", "paratope_rmsd", "epitope_recall"]
    nan_counts = df[metric_cols].isna().sum()
    if nan_counts.any():
        log.warning("NaN structural metrics (these fail closed, check for failed refolds): %s",
                    nan_counts[nan_counts > 0].to_dict())

    gates = [
        ("dev_pass", df["dev_pass"]),
        ("cdr_h3_present", df["cdr_h3"].notna() & (df["cdr_h3"].astype(str) != "")),
        ("ortho_iptm", df["ortho_iptm"] >= min_iptm),
        ("ortho_scdockq", df["ortho_scdockq"] >= min_scdockq),
        ("paratope_rmsd", df["paratope_rmsd"] <= max_paratope_rmsd),
        ("epitope_recall", df["epitope_recall"] >= min_epitope_recall),
    ]
    mask = pd.Series(True, index=df.index)
    attrition = {"input": len(df)}
    for name, g in gates:  # sequential: shows where candidates are lost
        mask &= g
        attrition[f"after_{name}"] = int(mask.sum())
    log.info("gate attrition: %s", attrition)

    passed = df[mask].copy()
    if passed.empty:
        out = _empty_plate(merged_df)
        out.attrs["attrition"] = attrition
        return out

    passed = compute_composite_score(passed).sort_values("composite_score", ascending=False)

    if dedupe_exact and "vh_seq" in passed.columns:
        key = ["vh_seq", "vl_seq"] if "vl_seq" in passed.columns else ["vh_seq"]
        passed[key] = passed[key].fillna("")
        passed["n_identical_designs"] = passed.groupby(key)["uid"].transform("size")
        passed = passed.drop_duplicates(subset=key, keep="first")
    attrition["after_exact_dedupe"] = len(passed)

    parts = []
    for m in models:
        sub = passed[passed["model_name"] == m]
        if not sub.empty:
            parts.append(greedy_cdr_h3_cluster(sub, h3_identity_cutoff, prefix=f"{m}:"))
    clustered = pd.concat(parts, ignore_index=True)
    reps = clustered[clustered["is_cluster_rep"]].sort_values("composite_score", ascending=False)
    backups = clustered[~clustered["is_cluster_rep"]].sort_values("composite_score", ascending=False)

    quota = n_design // len(models)
    chosen = [reps[reps["model_name"] == m].head(quota) for m in models]  # pass 1: equal quotas
    selected = pd.concat(chosen, ignore_index=True)

    for pool in (reps, backups):  # pass 2: diverse reps; pass 3: secondary cluster members
        remaining = n_design - len(selected)
        if remaining <= 0:
            break
        extra = pool[~pool["uid"].isin(selected["uid"])].head(remaining)
        selected = pd.concat([selected, extra], ignore_index=True)

    selected = selected.head(n_design)
    counts = selected["model_name"].value_counts().reindex(models, fill_value=0).to_dict()
    log.info("selected %d/%d wells; per-model: %s", len(selected), n_design, counts)
    if len(selected) < n_design:
        log.warning("only %d designs passed for %d design wells", len(selected), n_design)
    if len(set(counts.values())) > 1:
        log.warning("plate is not balanced across models: %s", counts)

    # Randomise positions (recorded seed) so model is not confounded with plate location.
    selected = selected.sample(frac=1, random_state=seed).reset_index(drop=True)
    design_wells = [w for w in ALL_WELLS if w not in control_wells]
    selected.insert(0, "plate_well", design_wells[:len(selected)])
    selected = selected.sort_values("plate_well").reset_index(drop=True)
    selected.attrs.update(attrition=attrition, per_model_counts=counts, seed=seed,
                          control_wells=dict(control_wells))
    return selected


def export_plate_map(selected: pd.DataFrame,
                     control_wells: Optional[Dict[str, str]] = None) -> pd.DataFrame:
    """Full 96-row layout: designs, controls, and 'empty' for unused wells."""
    control_wells = control_wells or selected.attrs.get("control_wells", DEFAULT_CONTROL_WELLS)
    by_well = selected.set_index("plate_well") if len(selected) else pd.DataFrame()
    rows = []
    for w in ALL_WELLS:
        if w in control_wells:
            rows.append(dict(plate_well=w, role=control_wells[w], uid=None, model_name=None))
        elif w in by_well.index:
            rows.append(dict(plate_well=w, role="design", uid=by_well.at[w, "uid"],
                             model_name=by_well.at[w, "model_name"]))
        else:
            rows.append(dict(plate_well=w, role="empty", uid=None, model_name=None))
    return pd.DataFrame(rows)
