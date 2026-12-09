"""Unit tests for developability triage and 96-well plate selection."""

from __future__ import annotations

import pandas as pd
import pytest

from eval.developability import (
    clean_seq,
    evaluate_candidate_developability,
    run_developability_batch,
)
from eval.plate_selector import (
    DEFAULT_CONTROL_WELLS,
    export_plate_map,
    select_96_well_plate,
)

SAMPLE_VHH = (
    "EVQLVESGGGLVQAGGSLRLSCAASGFTFSSYAMGWFRQAPGKEREFVAAISGSGGSTYY"
    "ADSVKGRFTISRDNAKNTVYLQMNSLKPEDTAVYYCARDRGAYFDYWGQGTQVTVSS"
)
SAMPLE_VL = (
    "DIQMTQSPSSLSASVGDRVTITCRASQSISSYLNWYQQKPGKAPKLLIYAASSLQSGVPS"
    "RFSGSGSGTDFTLTISSLQPEDFATYYCQQSYSTPLTFGQGTKVEIK"
)


def test_clean_seq_strips_tags_and_constant_remnants() -> None:
    tagged = f"  {SAMPLE_VHH.lower()}astkgpsvfplap-HHHHHH  "
    assert clean_seq(tagged) == SAMPLE_VHH
    assert clean_seq(None) == ""
    assert clean_seq(float("nan")) == ""


def test_vhh_vs_vh_vl_format_validation() -> None:
    vhh_res = evaluate_candidate_developability(
        design_id="d1", model_name="opendde_v2", vh_seq=SAMPLE_VHH, format_type="VHH"
    )
    assert vhh_res.dev_pass is True
    assert vhh_res.cdr_h3 == "ARDRGAYFDY"

    # Missing VL when VH_VL is explicitly requested must fail closed
    missing_vl = evaluate_candidate_developability(
        design_id="d2", model_name="opendde_v2", vh_seq=SAMPLE_VHH, vl_seq="", format_type="VH_VL"
    )
    assert missing_vl.dev_pass is False
    assert "missing_vl" in missing_vl.fail_reasons

    # Valid paired VH_VL passes
    paired = evaluate_candidate_developability(
        design_id="d3",
        model_name="opendde_v2",
        vh_seq=SAMPLE_VHH,
        vl_seq=SAMPLE_VL,
        format_type="VH_VL",
    )
    assert paired.dev_pass is True
    assert paired.cdr_l3 == "QQSYSTPLT"


def test_liability_gates_reject_unpaired_cys_and_nglyc() -> None:
    bad_cys = SAMPLE_VHH.replace("ARDRGAYFDY", "ARCRGAYFDY")
    res_cys = evaluate_candidate_developability(
        design_id="bad1", model_name="mosaic", vh_seq=bad_cys, format_type="VHH"
    )
    assert res_cys.dev_pass is False
    assert "unpaired_cys_in_cdr" in res_cys.fail_reasons

    bad_glyc = SAMPLE_VHH.replace("ARDRGAYFDY", "ARNSTGYFDY")
    res_glyc = evaluate_candidate_developability(
        design_id="bad2", model_name="mosaic", vh_seq=bad_glyc, format_type="VHH"
    )
    assert res_glyc.dev_pass is False
    assert "n_glycosylation_motif_in_cdr" in res_glyc.fail_reasons


def test_plate_selector_balance_dedupe_and_controls() -> None:
    models = ["opendde_v2", "rfd4_proteina", "boltzgen", "mosaic", "opengerminal"]
    motifs = ["ARDR", "AKGY", "ATVR", "ASPY", "AGLW", "ARDL", "AKSV", "ATNY"]
    rows = []
    for m_idx, m in enumerate(models):
        for i in range(25):
            AA_SAFE = "ADEFGHIKLMNPQRSTVY"
            h3 = f"{motifs[i % len(motifs)]}{AA_SAFE[i % len(AA_SAFE)]}{AA_SAFE[(m_idx * 3 + i) % len(AA_SAFE)]}YFDY"
            vh = SAMPLE_VHH.replace("ARDRGAYFDY", h3)
            rows.append(
                {
                    "design_id": f"d{i:03d}",  # Intentionally same design_id across models to test uid
                    "model_name": m,
                    "format_type": "VHH",
                    "vh_seq": vh,
                    "vl_seq": "",
                    "ortho_iptm": round(0.65 + (i % 25) * 0.01, 3),
                    "ortho_scdockq": round(0.30 + (i % 20) * 0.015, 3),
                    "paratope_rmsd": 1.15,
                    "epitope_recall": 0.72,
                }
            )

    # Add an exact sequence duplicate from a second model
    dup_row = dict(rows[0])
    dup_row["design_id"] = "dup_from_other_model"
    dup_row["model_name"] = "boltzgen"
    dup_row["ortho_iptm"] = 0.61
    rows.append(dup_row)

    raw_df = pd.DataFrame(rows)
    dev_df = run_developability_batch(raw_df)
    merged = raw_df.drop(columns=["format_type", "vh_seq", "vl_seq"]).merge(
        dev_df, on=["design_id", "model_name"]
    )

    selected = select_96_well_plate(merged, models=models, seed=7)
    assert len(selected) == 96 - len(DEFAULT_CONTROL_WELLS)
    assert selected["plate_well"].is_unique
    assert not set(selected["plate_well"]).intersection(DEFAULT_CONTROL_WELLS.keys())
    assert selected.attrs["attrition"]["after_exact_dedupe"] == selected.attrs["attrition"]["after_epitope_recall"] - 1    

    plate_map = export_plate_map(selected)
    assert len(plate_map) == 96
    for well, role in DEFAULT_CONTROL_WELLS.items():
        row = plate_map.loc[plate_map["plate_well"] == well].iloc[0]
        assert row["role"] == role


def test_duplicate_uid_raises_value_error() -> None:
    df = pd.DataFrame(
        [
            {
                "design_id": "d1",
                "model_name": "opendde_v2",
                "dev_pass": True,
                "cdr_h3": "ARDRGAYFDY",
                "liability_penalty": 0.0,
                "ortho_iptm": 0.75,
                "ortho_scdockq": 0.45,
                "paratope_rmsd": 1.1,
                "epitope_recall": 0.8,
            },
            {
                "design_id": "d1",
                "model_name": "opendde_v2",
                "dev_pass": True,
                "cdr_h3": "ARDRGAYFDY",
                "liability_penalty": 0.0,
                "ortho_iptm": 0.75,
                "ortho_scdockq": 0.45,
                "paratope_rmsd": 1.1,
                "epitope_recall": 0.8,
            },
        ]
    )
    with pytest.raises(ValueError, match="duplicate"):
        select_96_well_plate(df, models=["opendde_v2"])
