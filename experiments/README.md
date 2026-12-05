# Paper Experiments (`experiments/`)

Every experiment script in this directory builds directly on the standalone `diff_renewal` package (`src/diff_renewal/`) and reads/writes SHA-256-tracked JSON summaries under `results/archived/`.

## Quick Commands (run from repository root)

```bash
# List every group and script
python -m experiments.run_suite --list

# Fast (<3 s): verify all 46 SHA-256 archived JSONs + deterministic replays -> results/claim_ledger.json
python -m experiments.run_suite --group reproduce

# Full independent symbolic (SymPy) + float64 proof suite (Theorems 1–7, Propositions 1–5, Corollary 1)
python -m experiments.run_suite --group verify

# Rebuild all 6 publication figures (figures/*.pdf|png|svg) and 17 LaTeX tables (output/tables/*.tex)
python -m experiments.run_suite --group figures

# Run a single topic group or single script
python -m experiments.run_suite --group theory
python -m experiments.run_suite --script biology/run_influenza_mean_field.py
```

> **Note on LaTeX safety:** `experiments/build_paper_assets.py` writes figures to `figures/` and LaTeX tables to `output/tables/` inside this repository by default. It only copies assets into an external LaTeX directory if `DRN_LATEX_DIR=/path/to/latex` is explicitly exported.

## Directory Layout

| Folder / Script | Paper Scope |
| :--- | :--- |
| `reproduce_all.py` | SHA-256 audit of all 46 archived JSONs + Erlang-16 & stem-cell deterministic replays |
| `fetch_data.py` | License-aware, checksum-verified downloader for all public empirical datasets (see [`../DATA_LICENSES.md`](../DATA_LICENSES.md)) |
| `verify_theory.py` | Symbolic & numerical verification of Theorems 1–7, Propositions 1–5, and Corollary 1 |
| `build_paper_assets.py` | Deterministic generator for Figures 1–6 (`PDF`/`PNG`/`SVG`) and Tables 1–4, A1–A13 (`.tex`) |
| `run_suite.py` | Unified CLI dispatcher across all experiment groups |
| `theory/` | Theorem 6 balanced-truncation near-cancellation, real-network BT failure, Prop. 5 Talbot scaling & Cor. 1 S4D pruning |
| `compression/` | 400-dataset cyclic `Pos-Sens 33` calibration & parameter-recovery suite |
| `scaling/` | Marked-race state compression, matrix-free `SparseDRN` up to `V = 1,024`, peak RSS & E2E `V = 64/256` |
| `neural_clocks/` | Conditional Neural Clocks vs. 3-start `Latent ODE`, `LTC`, `S4D`, `Neural-CME`, `Mamba`, and `THP` |
| `biology/` | Human hematopoiesis FACS (Bast et al., 2021), Sleep-EDF (75 subjects), *E. coli* mother-machine cycles, 1978 Influenza |
| `systems/` | IT Helpdesk (4,576 tickets), MOOC (`V = 98`), StackOverflow (`V = 22`), panel coarsening, warm-start controls & user bootstraps |
| `defi/` | 183,881-window multi-pool DeFi Conditional Neural Clock, multi-horizon transfer (`dt = 10..120m`) & `2L-Mamba + M4` hybrid |
| `audits/` | Cross-domain uniformity closure & integrity-fix ablations (`Plain-ME 33`, Sleep CTMC fresh-only, Influenza `Neural-CME`) |

For the full table mapping every main/supplementary figure panel and LaTeX table to its script and SHA-256 archive, see [`../REPRODUCIBILITY.md`](../REPRODUCIBILITY.md).
