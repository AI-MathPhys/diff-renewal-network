# Dataset Provenance, Licensing & Terms of Use

The **source code** in this repository (`src/diff_renewal/`, `experiments/`, `examples/`, `tests/`) is released under the [MIT License](LICENSE). **Raw third-party empirical datasets are NOT bundled or redistributed in this repository** because they remain governed by their respective upstream licenses and repository terms of use.

Use [`experiments/fetch_data.py`](experiments/fetch_data.py) to inspect license details and fetch verified copies directly from official upstream sources (all license claims below were verified directly against the upstream APIs / landing pages on 2026-12-05):

```bash
python -m experiments.fetch_data --list
python -m experiments.fetch_data --licenses
python -m experiments.fetch_data --all-auto --only-permissive --accept-licenses
```

---

## Summary License Matrix

| Key | Dataset | Upstream Host & DOI / URL | Access Policy | Dataset License | Article License | Commercial Use | Auto-Fetch |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| `sleep_edf` | **Sleep-EDF Expanded v1.0.0** (75 subjects, hypnograms) | PhysioNet · [`10.13026/C2X676`](https://doi.org/10.13026/C2X676) | **Open Access** (no DUA) | **ODC-By 1.0** | IEEE copyright | Permitted w/ attribution | Yes (`~0.7 MB`) |
| `bidsleep` | **BIDSleep v1.0.1** (253 nights, stage labels) | PhysioNet · [`10.13026/rees-1092`](https://doi.org/10.13026/rees-1092) | **Open Access** (no DUA) | **ODC-By 1.0** | IEEE copyright | Permitted w/ attribution | Yes (`~5 MB`) |
| `tanouchi` | ***E. coli* Growth (25/27/37 °C)** (18,972 cycles) | Figshare · [`10.6084/m9.figshare.c.3493548`](https://doi.org/10.6084/m9.figshare.c.3493548) | **Open Access** | **CC0 1.0** | CC BY 4.0 | Permitted | Yes (`~23 MB`) |
| `stackoverflow` | **StackOverflow Badges** (*V* = 22, EasyTPP) | Hugging Face · [`easytpp/stackoverflow`](https://huggingface.co/datasets/easytpp/stackoverflow) | **Open Access** | **Apache-2.0** (packaging) / **CC BY-SA** (underlying dump) | NeurIPS proceedings | Permitted w/ attribution + ShareAlike | Yes (`5.3 MB`) |
| `ying_sleep` | **Multi-Night Multi-Scorer Sleep** (58 recordings) | OSF · [`10.17605/OSF.IO/GX36M`](https://doi.org/10.17605/OSF.IO/GX36M) | **Open Access** | **CC0 1.0** (OSF data) | CC BY-NC-ND 4.0 | Permitted for OSF data (CC0) | Manual (`~4+ GB`) |
| `stem_cells` | **Mouse ESC R1** (7×3 proportions) | *Cell Systems* · [`10.1016/j.cels.2017.08.009`](https://doi.org/10.1016/j.cels.2017.08.009) | **Open Access** | **CC BY 4.0** | CC BY 4.0 | Permitted w/ attribution | Built-in |
| `influenza` | **1978 Influenza Outbreak** (*N* = 763, 14 days) | *BMJ* 1978 · [`PMC1603269`](https://www.ncbi.nlm.nih.gov/pmc/articles/PMC1603269/) | Public record | Factual aggregate counts | BMJ archive | Factual record; cite BMJ | Built-in |
| `mooc` | **MOOC Student Actions** (*V* = 98, JODIE/SNAP) | Stanford SNAP · [`snap.stanford.edu/jodie/`](http://snap.stanford.edu/jodie/) | Open HTTP | **Unspecified** (KDD Cup 2015 research release) | ACM copyright | **Unverified** — verify first | Yes (`41.4 MB`)* |
| `helpdesk` | **IT Helpdesk Event Log** (*V* = 5, 4,576 tickets) | 4TU.ResearchData · [`10.4121/uuid:0c60edf1-...`](https://doi.org/10.4121/uuid:0c60edf1-6f83-4e75-9367-4c63b3e9d5bb) | Open HTTPS | **4TU General Terms of Use** (`10.4121/resource:terms_of_use`) | N/A | **Verify 4TU terms first** | Yes (`3.1 MB`)* |
| `hematopoiesis` | **Human Hematopoiesis FACS** (*V* = 7, 78 samples) | GitHub · [`marrlab/HematopoiesisModelComparison`](https://github.com/marrlab/HematopoiesisModelComparison) | Open GitHub | **No repo LICENSE**; article is **CC BY-NC-ND 4.0** | **CC BY-NC-ND 4.0** | **RESTRICTED (NonCommercial)** | Yes (`115 KB`)* |
| `si_ecoli` | ***E. coli* Cell-Size Control** (9,449 cycles) | *Current Biology* · [`10.1016/j.cub.2019.04.062`](https://doi.org/10.1016/j.cub.2019.04.062) | Manual | **Elsevier Open-Access User License v1.0** | Elsevier OA v1.0 | **RESTRICTED (NonCommercial)** | Manual |
| `defi` | **Multi-Chain DeFi Panels** (183,881 windows) | Public EVM logs + `data.binance.vision` | Reconstruct | Public chain data + **Binance Terms** | MIT (scripts) | Check Binance Terms for price data | Manual / stage |

\* Datasets marked with `*` are **excluded** when running `python -m experiments.fetch_data --all-auto --only-permissive --accept-licenses`, and `fetch_data.py` always refuses to download any external file unless `--accept-licenses` is explicitly passed.

---

## Specific Licensing & Compliance Notes

### 1. PhysioNet Datasets (`sleep_edf`, `bidsleep`)
- **Access Tier:** Unlike credentialed PhysioNet databases (e.g., MIMIC), both **`sleep-edfx` v1.0.0** and **`bidsleep-dataset` v1.0.1** are **PhysioNet Open Access** resources:
  > *"Anyone can access the files, as long as they conform to the terms of the specified license."*
- **License:** Both are distributed under the **Open Data Commons Attribution License v1.0 (`ODC-By 1.0`)**.
- **Your obligations under ODC-By 1.0 & PhysioNet policy:**
  1. **Attribution:** Any public use or derived work must cite the primary publication, the exact PhysioNet dataset version & DOI, and PhysioNet (Goldberger et al., *Circulation* 2000; Pollard et al., *Nature Health* 2026).
  2. **De-identification ethics:** Do not attempt to identify individual participants.
  3. **Minimal download scope:** `experiments/fetch_data.py` downloads **only** small sleep-stage annotation files (`sleep-cassette/*-Hypnogram.edf` and `Bidslab*/*/labels.mat`) and verifies every file against PhysioNet's pinned `SHA256SUMS.txt`. Multi-gigabyte raw PSG waveforms are never fetched.
  4. **No redistribution here:** Raw PhysioNet files are excluded from git (`data_cache/` is gitignored).

### 2. Non-Commercial & Publisher-Restricted Datasets (`hematopoiesis`, `si_ecoli`)
- **Human Hematopoiesis FACS (`bast2021`):** Verified via GitHub API that `marrlab/HematopoiesisModelComparison` has **no `LICENSE` file** (`license: null`), while the accompanying *iScience* article (`10.1016/j.isci.2021.102120`) is published under **CC BY-NC-ND 4.0** (NonCommercial–NoDerivatives). Use strictly for non-commercial academic research and do not redistribute modified versions without permission from the authors (Marr Lab, Helmholtz Munich).
- ***E. coli* Cell-Size Control (`si2019`):** The *Current Biology* paper (`10.1016/j.cub.2019.04.062`) is governed by the **Elsevier Open-Access User License v1.0** (non-commercial research/educational use only; text/data mining, AI training, or commercial redistribution require publisher permission). Therefore `fetch_data.py` does **not** auto-scrape this file — obtain it manually from ScienceDirect / PMC (`PMC6548602`) and use `--verify-only` to check its SHA-256 (`27f57f2f...`).

### 3. Fallback Terms & Unspecified Licenses (`helpdesk`, `mooc`)
- **IT Helpdesk (`polato2017`):** Verified via the 4TU.ResearchData API (`v2/articles/12675977`) that this deposit does **not** carry a Creative Commons license; it carries the fallback **4TU General Terms of Use** ([`10.4121/resource:terms_of_use`](https://doi.org/10.4121/resource:terms_of_use)). Standard academic research reuse with DOI citation applies; check with `researchdata@4tu.nl` before commercial use or redistribution.
- **MOOC (`kumar2019jodie`):** The Stanford SNAP JODIE page (`http://snap.stanford.edu/jodie/`) does not attach an explicit open-source or CC license to `mooc.csv` (which originates from anonymized KDD Cup 2015 educational platform logs) and requests citing Kumar et al. (*KDD*, 2019). Treat as academic/research-only unless independently cleared.

### 4. ShareAlike Upstream & Market Data Terms (`stackoverflow`, `defi`)
- **StackOverflow (`easytpp/stackoverflow`):** Although the Hugging Face EasyTPP repository tags its packaging as **Apache-2.0**, the underlying anonymized StackOverflow badge event history comes from the Stack Exchange Data Dump, whose user contributions carry **CC BY-SA** (attribution + ShareAlike for redistributed derivatives).
- **Multi-Chain DeFi Panels (`defi`):** The 16 `panel_*.csv.gz` files (`183,881` windows) combine **permissionless public EVM logs** (BNB Chain & Base) with `1-minute` reference prices from `data.binance.vision` via [`AI-MathPhys/decentralized-market-waves`](https://github.com/AI-MathPhys/decentralized-market-waves). Reference price feeds remain subject to [Binance Terms of Use](https://www.binance.com/en/terms).

---

## Disclaimer

This document summarizes upstream repository metadata verified on **2026-12-05** for scientific transparency and convenience; it is **not legal advice**. Users—especially those considering commercial deployment or third-party redistribution—must consult the authoritative upstream license URLs linked above.
