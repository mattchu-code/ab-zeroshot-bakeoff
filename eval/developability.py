"""
In silico sequence developability triage for zero-shot antibody bake-offs.
Evaluates CDR chemical liabilities, Fv/CDR net charge, and CDR hydrophobic patches.

Changes vs. v1 (see inline comments):
  * explicit VHH / VH_VL format (no silent inference from an empty VL)
  * input normalisation + constant-region / tag stripping
  * abnumber-first CDR parsing; anchored regex fallback that FAILS CLOSED
  * per-loop hydrophobicity windows (no windows spanning loop junctions)
  * tiered, overlap-safe liability scan; VHH-aware Cys handling
  * format-specific charge / H3-length defaults (placeholders: calibrate!)
  * typed empty DataFrames and per-row invalid-input handling
"""

from __future__ import annotations

import logging
import math
import re
from dataclasses import asdict, dataclass, fields
from typing import Dict, List, Optional, Tuple

import pandas as pd

log = logging.getLogger(__name__)

try:  # optional: proper numbering
    from abnumber import Chain as _AbChain
except ImportError:  # pragma: no cover
    _AbChain = None

AA20 = set("ACDEFGHIKLMNPQRSTVWY")

KYTE_DOOLITTLE = {
    "I": 4.5, "V": 4.2, "L": 3.8, "F": 2.8, "C": 2.5, "M": 1.9, "A": 1.8,
    "G": -0.4, "T": -0.7, "S": -0.8, "W": -0.9, "Y": -1.3, "P": -1.6,
    "H": -3.2, "E": -3.5, "Q": -3.5, "D": -3.5, "N": -3.5, "K": -3.9, "R": -4.5,
}

# Lookahead on N-glyc so overlapping sequons (e.g. NNST) are all counted.
LIABILITY_PATTERNS = {
    "cys": re.compile(r"C"),
    "n_glyc": re.compile(r"(?=(N[^P][ST]))"),
    "deamid_high": re.compile(r"NG"),
    "deamid_mod": re.compile(r"N[SH]"),
    "isom_high": re.compile(r"DG"),
    "isom_mod": re.compile(r"DS"),
    "frag_dp": re.compile(r"DP"),
    "met": re.compile(r"M"),
}

# Penalty weights for ranking among passing clones (tunable).
W = dict(cys=10.0, n_glyc=8.0, deamid_high=3.0, deamid_mod=1.0, isom_high=3.0,
         isom_mod=1.0, frag_dp=2.0, met=0.75, trp_h3=0.25, hydro=2.5)

# PLACEHOLDERS: calibrate against a reference set (e.g. Thera-SAbDab) before trusting.
FORMAT_DEFAULTS = {
    "VH_VL": dict(charge=(-4.0, 6.0), h3_len=(5, 24)),
    "VHH": dict(charge=(-2.0, 3.0), h3_len=(5, 28)),
}

# Constant-region remnants and C-terminal tags to cut before parsing.
_TAIL = re.compile(r"(ASTKGPS|RTVAAPS|GQPKAAPS|HHHHHH).*$")


@dataclass
class DevelopabilityResult:
    design_id: str
    model_name: str
    format_type: str  # "VHH" or "VH_VL"
    vh_seq: str
    vl_seq: str
    cdr_source: str  # supplied | abnumber | heuristic | failed
    cdr_h3: str
    cdr_h3_len: int
    cdr_l3: str
    fv_net_charge_pH74: float
    fv_net_charge_pH55: float
    cdr_net_charge_pH74: float
    cdr_hydrophobicity_max7: float
    unpaired_cys_cdr: int
    n_glyc_cdr: int
    deamidation_cdr: int  # NG + NS/NH
    isomerization_cdr: int  # DG + DS
    high_risk_motifs: int  # NG + DG only
    oxidation_cdr: int  # Met (all CDRs) + Trp (H3)
    liability_penalty: float
    dev_pass: bool
    fail_reasons: str


RESULT_COLUMNS = [f.name for f in fields(DevelopabilityResult)]


# ----------------------------------------------------------------------------
# Input handling
# ----------------------------------------------------------------------------
def clean_seq(s) -> str:
    """Upper-case, strip non-letters, cut CH1/CL remnants and His tags. NaN -> ''."""
    if s is None or (isinstance(s, float) and math.isnan(s)):
        return ""
    return _TAIL.sub("", re.sub(r"[^A-Za-z]", "", str(s)).upper())


# ----------------------------------------------------------------------------
# CDR parsing
# ----------------------------------------------------------------------------
def _abnumber_cdrs(seq: str, prefix: str) -> Dict[str, str]:
    ch = _AbChain(seq, scheme="imgt", cdr_definition="imgt")
    ok = ("H",) if prefix == "H" else ("K", "L")
    if ch.chain_type not in ok:
        raise ValueError(f"chain type {ch.chain_type} != {prefix}")
    return {f"{prefix}1": ch.cdr1_seq, f"{prefix}2": ch.cdr2_seq, f"{prefix}3": ch.cdr3_seq}


def _heuristic_heavy(vh: str) -> Optional[Dict[str, str]]:
    """Anchor on FR2 Trp and the FR3 'YYC' / FJ 'WGxG' motifs, not absolute offsets.
    H1/H2 are an inclusive union of Kabat/IMGT; fine for liability scanning."""
    m = re.search(r"W[VIYF]R[QHK]", vh)
    if not m or m.start() < 10:
        return None
    w = m.start()
    c = next((x for x in re.finditer(r"[YF][YFHW]C", vh) if x.start() >= w + 40), None)
    if not c:
        return None
    j = re.compile(r"WG.G").search(vh, c.end())
    if not j or j.start() <= c.end():
        return None
    return {"H1": vh[w - 10:w], "H2": vh[w + 14:w + 30], "H3": vh[c.end():j.start()]}


def _heuristic_light(vl: str) -> Optional[Dict[str, str]]:
    """Kabat-style loops anchored on Cys23, FR2 Trp, Cys88 and the FGxG motif
    (works for kappa and lambda)."""
    c1 = re.compile(r"C").search(vl, 18, 28)
    if not c1:
        return None
    w = re.compile(r"W[YFL]Q").search(vl, c1.start() + 8)
    if not w:
        return None
    c3 = next((x for x in re.finditer(r"[YF][YFHWC]C", vl) if x.start() >= w.start() + 40), None)
    if not c3:
        return None
    f = re.compile(r"FG.G").search(vl, c3.end())
    if not f:
        return None
    return {"L1": vl[c1.start() + 1:w.start()], "L2": vl[w.start() + 15:w.start() + 22],
            "L3": vl[c3.end():f.start()]}


def get_cdrs(vh: str, vl: str = "") -> Tuple[Optional[Dict[str, str]], str]:
    """Return (cdrs, source). (None, 'failed') if any required chain cannot be parsed."""
    cdrs: Dict[str, str] = {}
    sources = set()
    for seq, prefix, heur in ((vh, "H", _heuristic_heavy), (vl, "L", _heuristic_light)):
        if not seq:
            continue
        loops = None
        if _AbChain is not None:
            try:
                loops = _abnumber_cdrs(seq, prefix)
                sources.add("abnumber")
            except Exception as e:  # abnumber raises several error types
                log.debug("abnumber failed for %s chain: %s", prefix, e)
        if loops is None:
            loops = heur(seq)
            sources.add("heuristic")
        if not loops or not all(loops.values()):
            return None, "failed"
        cdrs.update(loops)
    return cdrs, "+".join(sorted(sources)) if len(sources) > 1 else sources.pop()


# ----------------------------------------------------------------------------
# Biophysics
# ----------------------------------------------------------------------------
def net_charge(seq: str, ph: float = 7.4) -> float:
    """Counting estimate. His treated via Henderson-Hasselbalch (pKa ~6.0):
    ~0.04 at pH 7.4, ~0.76 at pH 5.5. Termini and Cys/Tyr ignored."""
    seq = seq.upper()
    his = 1.0 / (1.0 + 10 ** (ph - 6.0))
    return round(seq.count("K") + seq.count("R") + his * seq.count("H")
                 - seq.count("D") - seq.count("E"), 2)


def estimate_fv_net_charge(vh_seq: str, vl_seq: str = "", ph: float = 7.4) -> float:
    return net_charge(vh_seq + vl_seq, ph)


def max_window_hydrophobicity(cdrs: Dict[str, str], window: int = 7) -> float:
    """Max sliding-window Kyte-Doolittle mean, computed per loop (never across loop junctions).
    Loops shorter than `window` use the whole loop as one window."""
    best = float("-inf")
    for seq in cdrs.values():
        s = seq.upper()
        if not s:
            continue
        w = min(window, len(s))
        for i in range(len(s) - w + 1):
            best = max(best, sum(KYTE_DOOLITTLE.get(a, 0.0) for a in s[i:i + w]) / w)
    return round(best, 3) if best != float("-inf") else 0.0


def scan_cdr_liabilities(cdr_seqs: Dict[str, str]) -> Dict[str, int]:
    counts = {k: 0 for k in LIABILITY_PATTERNS}
    for seq in cdr_seqs.values():
        for name, pat in LIABILITY_PATTERNS.items():
            counts[name] += len(pat.findall(seq.upper()))
    return counts


# ----------------------------------------------------------------------------
# Scoring
# ----------------------------------------------------------------------------
def _invalid(design_id, model_name, fmt, vh, vl, source, reasons) -> DevelopabilityResult:
    nan = float("nan")
    return DevelopabilityResult(
        design_id=design_id, model_name=model_name, format_type=str(fmt), vh_seq=vh, vl_seq=vl,
        cdr_source=source, cdr_h3="", cdr_h3_len=0, cdr_l3="", fv_net_charge_pH74=nan,
        fv_net_charge_pH55=nan, cdr_net_charge_pH74=nan, cdr_hydrophobicity_max7=nan,
        unpaired_cys_cdr=0, n_glyc_cdr=0, deamidation_cdr=0, isomerization_cdr=0,
        high_risk_motifs=0, oxidation_cdr=0, liability_penalty=nan, dev_pass=False,
        fail_reasons=";".join(reasons))


def evaluate_candidate_developability(
    design_id: str,
    model_name: str,
    vh_seq: str,
    vl_seq: str = "",
    cdrs: Optional[Dict[str, str]] = None,
    format_type: Optional[str] = None,
    charge_bounds: Optional[Tuple[float, float]] = None,
    max_hydro_patch: float = 2.2,  # calibrate: windowed KD means this high are rare in CDRs
    max_cdr_h3_len: Optional[int] = None,
) -> DevelopabilityResult:
    """Score one candidate and apply hard gates prior to synthesis.
    Pass `format_type` explicitly ("VHH" / "VH_VL") whenever you can."""
    vh, vl = clean_seq(vh_seq), clean_seq(vl_seq)
    if format_type is None or (isinstance(format_type, float) and math.isnan(format_type)):
        fmt = "VH_VL" if vl else "VHH"
    else:
        fmt = format_type

    errs: List[str] = []
    if fmt not in FORMAT_DEFAULTS:
        errs.append(f"unknown_format({fmt})")
    if not vh:
        errs.append("missing_vh")
    elif set(vh) - AA20:
        errs.append("nonstandard_residues_vh")
    if fmt == "VH_VL":
        if not vl:
            errs.append("missing_vl")
        elif set(vl) - AA20:
            errs.append("nonstandard_residues_vl")
    elif fmt == "VHH" and vl:
        errs.append("vl_given_for_vhh")
    if errs:
        return _invalid(design_id, model_name, fmt, vh, vl, "failed", errs)

    defaults = FORMAT_DEFAULTS[fmt]
    charge_bounds = charge_bounds or defaults["charge"]
    h3_min, h3_max = defaults["h3_len"]
    if max_cdr_h3_len is not None:
        h3_max = max_cdr_h3_len

    if cdrs is not None:
        cdrs = {k: clean_seq(v) for k, v in cdrs.items()}
        source = "supplied"
    else:
        cdrs, source = get_cdrs(vh, vl)
    if not cdrs or not cdrs.get("H3"):
        return _invalid(design_id, model_name, fmt, vh, vl, "failed", ["cdr_parse_failed"])

    cdr_h3 = cdrs["H3"]
    counts = scan_cdr_liabilities(cdrs)
    trp_h3 = cdr_h3.count("W")

    # Cys: a conventional VH/VL has no business with CDR Cys; VHH may carry a
    # CDR1/CDR2-CDR3 disulfide, so only an odd count per chain is "unpaired".
    cys_h = sum(s.count("C") for k, s in cdrs.items() if k.startswith("H"))
    cys_l = sum(s.count("C") for k, s in cdrs.items() if k.startswith("L"))
    unpaired = (cys_h % 2) if fmt == "VHH" else (cys_h + cys_l)

    cdr_concat = "".join(cdrs.values())
    q74 = estimate_fv_net_charge(vh, vl, 7.4)
    q55 = estimate_fv_net_charge(vh, vl, 5.5)
    cdr_q = net_charge(cdr_concat, 7.4)
    hydro = max_window_hydrophobicity(cdrs)
    high_risk = counts["deamid_high"] + counts["isom_high"]

    penalty = (
        W["cys"] * unpaired + W["n_glyc"] * counts["n_glyc"]
        + W["deamid_high"] * counts["deamid_high"] + W["deamid_mod"] * counts["deamid_mod"]
        + W["isom_high"] * counts["isom_high"] + W["isom_mod"] * counts["isom_mod"]
        + W["frag_dp"] * counts["frag_dp"] + W["met"] * counts["met"] + W["trp_h3"] * trp_h3
        + W["hydro"] * max(0.0, hydro - 1.5)
    )

    fails: List[str] = []
    if unpaired > 0:
        fails.append("unpaired_cys_in_cdr")
    if counts["n_glyc"] > 0:
        fails.append("n_glycosylation_motif_in_cdr")
    if not (charge_bounds[0] <= q74 <= charge_bounds[1]):
        fails.append(f"fv_charge_out_of_bounds({q74})")
    if hydro > max_hydro_patch:
        fails.append(f"hydrophobic_cdr_patch({hydro})")
    if not (h3_min <= len(cdr_h3) <= h3_max):
        fails.append(f"cdr_h3_length({len(cdr_h3)})")
    if high_risk > 2:
        fails.append("excessive_NG_DG")

    return DevelopabilityResult(
        design_id=design_id, model_name=model_name, format_type=fmt, vh_seq=vh, vl_seq=vl,
        cdr_source=source, cdr_h3=cdr_h3, cdr_h3_len=len(cdr_h3), cdr_l3=cdrs.get("L3", ""),
        fv_net_charge_pH74=q74, fv_net_charge_pH55=q55, cdr_net_charge_pH74=cdr_q,
        cdr_hydrophobicity_max7=hydro, unpaired_cys_cdr=unpaired, n_glyc_cdr=counts["n_glyc"],
        deamidation_cdr=counts["deamid_high"] + counts["deamid_mod"],
        isomerization_cdr=counts["isom_high"] + counts["isom_mod"],
        high_risk_motifs=high_risk, oxidation_cdr=counts["met"] + trp_h3,
        liability_penalty=round(penalty, 3), dev_pass=not fails,
        fail_reasons=";".join(fails) if fails else "PASS",
    )


def run_developability_batch(df: pd.DataFrame) -> pd.DataFrame:
    """Evaluate candidates. Required columns: design_id, model_name, vh_seq.
    Optional: vl_seq, format_type (strongly recommended for mixed VHH / VH_VL sets)."""
    missing = {"design_id", "model_name", "vh_seq"} - set(df.columns)
    if missing:
        raise ValueError(f"missing columns: {sorted(missing)}")
    if df.empty:
        return pd.DataFrame(columns=RESULT_COLUMNS)
    if "format_type" not in df.columns and "vl_seq" in df.columns:
        log.warning("no format_type column: inferring VHH vs VH_VL from vl_seq; rows whose VL "
                    "failed upstream will be scored as VHH. Add format_type to avoid this.")

    results = []
    for row in df.to_dict("records"):
        results.append(asdict(evaluate_candidate_developability(
            design_id=row["design_id"], model_name=row["model_name"], vh_seq=row["vh_seq"],
            vl_seq=row.get("vl_seq", ""), format_type=row.get("format_type"),
        )))
    out = pd.DataFrame(results, columns=RESULT_COLUMNS)
    n_fail = int((out["cdr_source"] == "failed").sum())
    if n_fail:
        log.warning("%d/%d designs failed input validation or CDR parsing", n_fail, len(out))
    if (out["cdr_source"] == "heuristic").any():
        log.warning("regex-heuristic CDRs used for some designs; install abnumber for proper numbering")
    return out
