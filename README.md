# ab-zeroshot-bakeoff

**Standardized Multi-Model Zero-Shot Antibody Design & Orthogonal Evaluation Pipeline**

`ab-zeroshot-bakeoff` benchmarks open-source zero-shot antibody/nanobody generators on identical target epitopes, removes self-scoring bias via independent all-atom refolding, applies sequence-level developability triage, and exports a diversity-clustered **96-well wet-lab plate** (`KD < 1 µM` primary binding + expression/monomer QC) to select **one** winning open-source model for head-to-head pilot evaluation against external platforms (e.g., Chai-3, Nabla, Latent).

## Benchmarked Open-Source Models
1. **OpenDDE-v2** — All-atom co-folding + CDR diffusion with epitope distance hints and native affinity ranking (VHH & paired VH–VL).
2. **RFD4-Proteina** — Latent-space all-atom diffusion/flow + recurrent refinement for backbone diversity across flexible or flat epitopes.
3. **BoltzGen** — Unified all-atom generative co-folding (`antibody-anything` / `nanobody-anything`).
4. **Mosaic** — Multi-objective continuous-relaxation hallucination jointly optimizing interface structure and antibody language model likelihood.
5. **OpenGerminal** — Gradient-guided CDR design balancing epitope contact confidence with humanness and developability.

## Repository Structure
```text
ab-zeroshot-bakeoff/
├── eval/
│   ├── developability.py      # CDR parsing, chemical liability scan, Fv/CDR charge & hydropathy triage
│   └── plate_selector.py      # Orthogonal gating, H3/L3 clustering, balanced randomized 96-well export
├── tests/
│   └── test_bakeoff.py        # Unit tests for sequence cleaning, format validation, and plate selection
├── data/example_run/
│   └── mock_candidates.csv    # Synthetic VHH candidate benchmark table (no proprietary sequences)
├── run_bakeoff.py             # CLI entrypoint generating synthesis manifests and 96-well plate maps
├── requirements.txt
└── .gitignore
```

## Quickstart
```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt

# Run unit tests
pytest -v

# Execute the example 5-model bake-off and generate a 96-well plate manifest
python run_bakeoff.py --input data/example_run/mock_candidates.csv --outdir outputs/example_run
```

> **Note on Calibration:** Default biophysical cutoffs (Fv net charge bounds, CDR-H3 length bounds, and composite penalty weights) are conservative starting defaults and should be calibrated against an internal or clinical reference set (e.g., Thera-SAbDab) for specific scaffolds.
