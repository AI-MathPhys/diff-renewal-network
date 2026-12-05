"""Checksum-verified, license-aware dataset downloader for Differentiable Renewal Networks.

Raw third-party datasets are NOT bundled or redistributed in this MIT-licensed
repository because several carry distinct upstream licenses or terms (including
PhysioNet Open Data Commons Attribution v1.0, CC BY-NC-ND 4.0, Elsevier Open-Access
User License v1.0, 4TU General Terms of Use, and unspecified research-only terms).

Every downloadable file is fetched directly from its official upstream host using
atomic `.partial` staging, exponential backoff retries, and strict SHA-256 / MD5
verification matching the checksums pinned in `results/archived/`.

Examples
--------
Inspect all 12 paper datasets and their exact licenses / access policies::

    python -m experiments.fetch_data --list
    python -m experiments.fetch_data --licenses

Download selected datasets after reviewing & accepting their upstream terms::

    python -m experiments.fetch_data --dataset helpdesk hematopoiesis --accept-licenses

Download ONLY permissively licensed datasets (CC0 / CC BY / Apache-2.0 / ODC-By 1.0)::

    python -m experiments.fetch_data --all-auto --only-permissive --accept-licenses

Download all 7 automatically fetchable public datasets::

    python -m experiments.fetch_data --all-auto --accept-licenses

Verify already-downloaded files (including manually placed DeFi or Si et al. files)::

    python -m experiments.fetch_data --verify-only

Export environment variables pointing all `experiments/` scripts to `data_cache/`::

    eval "$(python -m experiments.fetch_data --env)"
"""

from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
import hashlib
import json
from pathlib import Path
import re
import shutil
import sys
import time
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen

REPO_ROOT = Path(__file__).resolve().parents[1]
ARCH_DIR = REPO_ROOT / "results" / "archived"
DEFAULT_DATA_DIR = REPO_ROOT / "data_cache"
USER_AGENT = "diff-renewal-network-data-fetch/1.0 (+https://github.com/AI-MathPhys/diff-renewal-network)"


@dataclass(frozen=True)
class DatasetSpec:
    """Authoritative metadata, licensing, and acquisition details for one dataset."""

    key: str
    title: str
    paper_usage: str
    source_host: str
    doi_or_url: str
    access_policy: str
    dataset_license: str
    article_license: str
    license_url: str
    permissive: bool
    commercial_use: str
    redistribution: str
    fetch_mode: str  # "auto", "manual", "builtin"
    approx_size: str
    checksum_type: str
    citation: str
    notes: str


DATASETS: dict[str, DatasetSpec] = {
    "sleep_edf": DatasetSpec(
        key="sleep_edf",
        title="Sleep-EDF Database Expanded (v1.0.0 — Sleep Cassette hypnograms)",
        paper_usage="Fig. 5, Table 1, S5/S6 — 75 paired-night subjects, 5-node sleep staging & N2 persistence",
        source_host="PhysioNet",
        doi_or_url="https://doi.org/10.13026/C2X676",
        access_policy="Open Access (no PhysioNet credentialing / DUA required)",
        dataset_license="ODC-By 1.0 (Open Data Commons Attribution License v1.0)",
        article_license="IEEE copyright (Kemp et al., 2000)",
        license_url="https://physionet.org/content/sleep-edfx/view-license/1.0.0/",
        permissive=True,
        commercial_use="Permitted under ODC-By 1.0 with attribution",
        redistribution="Permitted under ODC-By 1.0 with attribution; not bundled here",
        fetch_mode="auto",
        approx_size="~0.7 MB (153 hypnogram EDFs; raw PSG waveforms skipped)",
        checksum_type="SHA-256 (pinned SHA256SUMS.txt + per-file SHA-256)",
        citation=(
            "Kemp et al. (2000) IEEE TBME 47(9):1185-1194 (DOI 10.1109/10.867928); "
            "Kemp (2013) PhysioNet sleep-edfx v1.0.0 (DOI 10.13026/C2X676); "
            "Goldberger et al. (2000) Circulation 101(23):e215-e220"
        ),
        notes=(
            "PhysioNet Open Access resource: anyone may download subject to ODC-By 1.0. "
            "Must attribute Kemp et al. (2000), the PhysioNet resource DOI, and PhysioNet. "
            "Do not attempt subject re-identification. This script downloads ONLY the tiny "
            "manual hypnogram annotation files (`sleep-cassette/*-Hypnogram.edf`), skipping multi-GB EEG files."
        ),
    ),
    "bidsleep": DatasetSpec(
        key="bidsleep",
        title="BIDSleep Apple Watch Dataset (v1.0.1 — sleep stage labels)",
        paper_usage="Supplementary sleep calibration (253 home nights)",
        source_host="PhysioNet",
        doi_or_url="https://doi.org/10.13026/rees-1092",
        access_policy="Open Access (no PhysioNet credentialing / DUA required)",
        dataset_license="ODC-By 1.0 (Open Data Commons Attribution License v1.0)",
        article_license="IEEE copyright (Song et al., 2026)",
        license_url="https://physionet.org/content/bidsleep-dataset/view-license/1.0.1/",
        permissive=True,
        commercial_use="Permitted under ODC-By 1.0 with attribution",
        redistribution="Permitted under ODC-By 1.0 with attribution; not bundled here",
        fetch_mode="auto",
        approx_size="~5 MB (`Bidslab*/*/labels.mat` only; raw sensor streams skipped)",
        checksum_type="SHA-256 (pinned SHA256SUMS.txt + per-file SHA-256)",
        citation=(
            "Song et al. (2026) IEEE TBME; PhysioNet bidsleep-dataset v1.0.1 "
            "(DOI 10.13026/rees-1092); Goldberger et al. (2000) PhysioNet"
        ),
        notes=(
            "PhysioNet Open Access resource under ODC-By 1.0. Requires attribution and citation "
            "of the dataset and PhysioNet. Only `labels.mat` sleep-stage files are downloaded."
        ),
    ),
    "tanouchi": DatasetSpec(
        key="tanouchi",
        title="E. coli Long-Term Single-Cell Mother-Machine Growth (25/27/37 C)",
        paper_usage="Fig. 5, Table 1 — 18,972 cycles across 49 lineage clusters",
        source_host="Figshare / Scientific Data",
        doi_or_url="https://doi.org/10.6084/m9.figshare.c.3493548",
        access_policy="Open Access",
        dataset_license="CC0 1.0 Universal (Public Domain Dedication)",
        article_license="CC BY 4.0",
        license_url="https://creativecommons.org/publicdomain/zero/1.0/",
        permissive=True,
        commercial_use="Permitted (CC0 1.0)",
        redistribution="Permitted (CC0 1.0)",
        fetch_mode="auto",
        approx_size="~23 MB (3 ZIP archives: 25 C, 27 C, 37 C)",
        checksum_type="MD5 (3 pinned archive checksums)",
        citation=(
            "Tanouchi et al. (2017) Scientific Data 4:170036 "
            "(DOI 10.1038/sdata.2017.36); Figshare 10.6084/m9.figshare.c.3493548"
        ),
        notes="Dataset files verified via Figshare API as CC0 1.0; scholarly citation still requested.",
    ),
    "stackoverflow": DatasetSpec(
        key="stackoverflow",
        title="StackOverflow Badge Award Event Streams (V = 22, EasyTPP splits)",
        paper_usage="Fig. 5, Table 1 — 2,203 users, 142,777 events (negative-control domain)",
        source_host="Hugging Face (`easytpp/stackoverflow`)",
        doi_or_url="https://huggingface.co/datasets/easytpp/stackoverflow",
        access_policy="Open Access",
        dataset_license="Apache-2.0 (packaging); underlying Stack Exchange dump is CC BY-SA 3.0/4.0",
        article_license="NeurIPS proceedings (Mei & Eisner, 2017)",
        license_url="https://creativecommons.org/licenses/by-sa/4.0/",
        permissive=True,
        commercial_use="Permitted with attribution + ShareAlike for underlying Stack Exchange content",
        redistribution="Permitted with attribution; ShareAlike (CC BY-SA) applies to adaptations",
        fetch_mode="auto",
        approx_size="5.3 MB (`train.json`, `dev.json`, `test.json`)",
        checksum_type="SHA-256 (3 pinned split hashes)",
        citation=(
            "Mei & Eisner (2017) NeurIPS (Neural Hawkes Process); "
            "Xue et al. (2024) EasyTPP (easytpp/stackoverflow)"
        ),
        notes=(
            "While the EasyTPP dataset repository declares Apache-2.0, the underlying anonymized "
            "StackOverflow badge award history originates from the Stack Exchange Data Dump "
            "(CC BY-SA). Provide attribution and respect ShareAlike if redistributing."
        ),
    ),
    "mooc": DatasetSpec(
        key="mooc",
        title="MOOC Student Interaction Temporal Network (V = 98, JODIE / SNAP)",
        paper_usage="Fig. 5, Table 1 — 7,047 students, 411,749 interactions, 1,355 sparse edges",
        source_host="Stanford SNAP (JODIE)",
        doi_or_url="http://snap.stanford.edu/jodie/",
        access_policy="Open Access (direct HTTP download; no login required)",
        dataset_license="No explicit license specified (academic/research release via KDD Cup 2015)",
        article_license="ACM KDD copyright (Kumar et al., 2019)",
        license_url="http://snap.stanford.edu/jodie/",
        permissive=False,
        commercial_use="Unclear / unverified — check before commercial use",
        redistribution="Do not redistribute without upstream permission",
        fetch_mode="auto",
        approx_size="41.4 MB (`mooc.csv`)",
        checksum_type="SHA-256",
        citation=(
            "Kumar, Zhang & Leskovec (2019) Proc. 25th ACM SIGKDD, pp. 1269-1278 "
            "(DOI 10.1145/3292500.3330895)"
        ),
        notes=(
            "Derived from anonymized KDD Cup 2015 MOOC logs. SNAP's JODIE page specifies no "
            "explicit CC/open-source license for the CSV and requests citing Kumar et al. (2019). "
            "Excluded when `--only-permissive` is passed."
        ),
    ),
    "helpdesk": DatasetSpec(
        key="helpdesk",
        title="Italian IT Helpdesk Ticketing Management Event Log (V = 5)",
        paper_usage="Fig. 5, Table 1 — 4,576 tickets, 21,348 events, panel coarsening & chrono drift",
        source_host="4TU.ResearchData",
        doi_or_url="https://doi.org/10.4121/uuid:0c60edf1-6f83-4e75-9367-4c63b3e9d5bb",
        access_policy="Open Access (direct HTTPS download)",
        dataset_license="4TU General Terms of Use (fallback terms; no CC license chosen)",
        article_license="N/A (repository deposit)",
        license_url="https://doi.org/10.4121/resource:terms_of_use",
        permissive=False,
        commercial_use="Academic/research use standard; check 4TU terms before commercial use",
        redistribution="Not bundled here; download directly from 4TU.ResearchData",
        fetch_mode="auto",
        approx_size="3.1 MB (`finale.csv`)",
        checksum_type="MD5",
        citation=(
            "Polato (2017) Dataset belonging to the help desk log of an Italian Company. "
            "4TU.ResearchData (DOI 10.4121/uuid:0c60edf1-6f83-4e75-9367-4c63b3e9d5bb)"
        ),
        notes=(
            "Verified via 4TU API (`v2/articles/12675977`): carries `4TU General Terms of Use` "
            "rather than CC BY/CC0. Cite DOI; excluded when `--only-permissive` is passed."
        ),
    ),
    "hematopoiesis": DatasetSpec(
        key="hematopoiesis",
        title="Primary Human Bone-Marrow Hematopoiesis FACS Time Course (V = 7)",
        paper_usage="Fig. 3, Table 1 — 78 FACS samples across 10 donors, Days 1-7",
        source_host="GitHub (`marrlab/HematopoiesisModelComparison`)",
        doi_or_url="https://doi.org/10.1016/j.isci.2021.102120",
        access_policy="Open Access (public GitHub file)",
        dataset_license="No LICENSE file in GitHub repo; parent iScience article is CC BY-NC-ND 4.0",
        article_license="CC BY-NC-ND 4.0 (NonCommercial-NoDerivatives)",
        license_url="https://creativecommons.org/licenses/by-nc-nd/4.0/",
        permissive=False,
        commercial_use="RESTRICTED — NonCommercial (CC BY-NC-ND 4.0) / no repo license",
        redistribution="Do NOT redistribute derivatives; fetch directly from upstream repo",
        fetch_mode="auto",
        approx_size="115 KB (`hematopoiesis_FACS_2019_07_data.txt`)",
        checksum_type="SHA-256",
        citation=(
            "Bast et al. (2021) iScience 24(2):102120 "
            "(DOI 10.1016/j.isci.2021.102120); github.com/marrlab/HematopoiesisModelComparison"
        ),
        notes=(
            "Parent article is CC BY-NC-ND 4.0 (NonCommercial, NoDerivatives) and the GitHub "
            "repository omits a LICENSE file (`license: null`). Use strictly for non-commercial "
            "research reproduction unless granted permission by the authors (Marr Lab). "
            "Excluded when `--only-permissive` is passed."
        ),
    ),
    "ying_sleep": DatasetSpec(
        key="ying_sleep",
        title="Continuous Multi-Night Multi-Scorer Sleep Database (58 recordings)",
        paper_usage="Supplementary triple-scorer pooling (`n2_scorer_pooling.json`)",
        source_host="Open Science Framework (OSF `gx36m`)",
        doi_or_url="https://doi.org/10.17605/OSF.IO/GX36M",
        access_policy="Open Access (large multi-GB per-subject ZIP archives on OSF)",
        dataset_license="CC0 1.0 Universal (verified on OSF node `gx36m`)",
        article_license="CC BY-NC-ND 4.0 (Scientific Data article)",
        license_url="https://creativecommons.org/publicdomain/zero/1.0/",
        permissive=True,
        commercial_use="Dataset files are CC0 1.0 on OSF (article text is CC BY-NC-ND 4.0)",
        redistribution="Dataset files CC0 1.0; not bundled due to ~4+ GB archive size",
        fetch_mode="manual",
        approx_size="~4+ GB (full ZIPs on OSF; annotations only in archived summary)",
        checksum_type="SHA-256 (per-subject ZIP hashes)",
        citation=(
            "Ying et al. (2025) Scientific Data 12:946 "
            "(DOI 10.1038/s41597-025-05202-6); OSF 10.17605/OSF.IO/GX36M"
        ),
        notes=(
            "Not auto-downloaded by default due to multi-GB size; download directly from "
            "https://osf.io/gx36m/ if regenerating `n2_scorer_pooling.json` from raw EDFs. "
            "The OSF project carries CC0 1.0 Universal for the data files."
        ),
    ),
    "si_ecoli": DatasetSpec(
        key="si_ecoli",
        title="E. coli Cell-Size Control Mother-Machine Lineages (9,449 cycles)",
        paper_usage="Fig. 5 persistence diagnostic (`real_visit_memory.json`)",
        source_host="Cell Press / Elsevier Supplemental Data (Current Biology)",
        doi_or_url="https://doi.org/10.1016/j.cub.2019.04.062",
        access_policy="Manual download from publisher / PMC (Elsevier Open Archive)",
        dataset_license="Elsevier Open-Access User License v1.0 (non-commercial research only)",
        article_license="Elsevier Open-Access User License v1.0",
        license_url="https://www.elsevier.com/open-access/userlicense/1.0/",
        permissive=False,
        commercial_use="RESTRICTED — Non-commercial scholarly use only (Elsevier user license)",
        redistribution="RESTRICTED — Do not redistribute; obtain from Current Biology / PMC6548602",
        fetch_mode="manual",
        approx_size="~1.5 MB (`E-coli.xlsx`)",
        checksum_type="SHA-256 (`27f57f2f...`)",
        citation=(
            "Si et al. (2019) Current Biology 29(11):1760-1770.e7 "
            "(DOI 10.1016/j.cub.2019.04.062)"
        ),
        notes=(
            "Elsevier's user license restricts redistribution and automated scraping/commercial use. "
            "Place `E-coli.xlsx` at `<data_dir>/si_ecoli/E-coli.xlsx` and run `--verify-only` "
            "to confirm SHA-256 parity."
        ),
    ),
    "defi": DatasetSpec(
        key="defi",
        title="Multi-Chain DeFi Quiet-Pool Liquidity Panels (BSC & Base, Jan-Jul 2025)",
        paper_usage="Fig. 5, Table 1 — 183,881 windows across 35 pools, 16 `panel_*.csv.gz` files",
        source_host="Public EVM chains (BNB Chain & Base) + `data.binance.vision`",
        doi_or_url="https://github.com/AI-MathPhys/decentralized-market-waves",
        access_policy="Reconstruct from permissionless on-chain logs or supply local panel directory",
        dataset_license="Derived from public EVM logs; Binance reference prices subject to Binance Terms",
        article_license="MIT (acquisition scripts in companion repo)",
        license_url="https://www.binance.com/en/terms",
        permissive=False,
        commercial_use="Raw on-chain logs are public; Binance Data Collection is subject to Binance Terms",
        redistribution="Not bundled here; reconstruct via companion acquisition pipeline",
        fetch_mode="manual",
        approx_size="~35 MB (16 gzipped CSV panels)",
        checksum_type="SHA-256 (all 16 panel hashes in `results/archived/r7_defi_neural_clock.json`)",
        citation="Companion pipeline: github.com/AI-MathPhys/decentralized-market-waves (2026)",
        notes=(
            "If you already built the 16 `panel_*.csv.gz` files locally, pass "
            "`--defi-source-dir /path/to/panels` to stage & verify all 16 SHA-256 checksums "
            "against `results/archived/r7_defi_neural_clock.json`."
        ),
    ),
    "stem_cells": DatasetSpec(
        key="stem_cells",
        title="Mouse Embryonic Stem-Cell Differentiation (R1 line: ESC -> EPI -> NPC)",
        paper_usage="Fig. 3 pilot & Table A5 (`stem_cells_pilot.json`)",
        source_host="Cell Systems Open Access (also embedded in `results/archived/stem_cells_pilot.json`)",
        doi_or_url="https://doi.org/10.1016/j.cels.2017.08.009",
        access_policy="Open Access (aggregate 7x3 mean proportions already embedded in archive)",
        dataset_license="CC BY 4.0",
        article_license="CC BY 4.0",
        license_url="https://creativecommons.org/licenses/by/4.0/",
        permissive=True,
        commercial_use="Permitted under CC BY 4.0 with attribution",
        redistribution="Permitted under CC BY 4.0 with attribution",
        fetch_mode="builtin",
        approx_size="<2 KB (already in `results/archived/stem_cells_pilot.json`)",
        checksum_type="SHA-256 (`a72a58b2...`)",
        citation=(
            "Stumpf et al. (2017) Cell Systems 5(3):268-282.e7 (DOI 10.1016/j.cels.2017.08.009); "
            "curated in Pelissier et al. (2026) Briefings in Bioinformatics 27(5):bbag486"
        ),
        notes="No external download required for the pilot replay; verified automatically by `reproduce_all.py`.",
    ),
    "influenza": DatasetSpec(
        key="influenza",
        title="1978 English Boarding School H1N1 Influenza Outbreak (N = 763)",
        paper_usage="Fig. 5, Table 1 — 14 daily `in_bed` & `convalescent` counts",
        source_host="British Medical Journal (1978) — inline factual count table",
        doi_or_url="https://www.ncbi.nlm.nih.gov/pmc/articles/PMC1603269/",
        access_policy="Public historical factual counts (embedded inline)",
        dataset_license="Factual aggregate table (public historical outbreak record)",
        article_license="BMJ archive (1978)",
        license_url="https://www.ncbi.nlm.nih.gov/pmc/articles/PMC1603269/",
        permissive=True,
        commercial_use="Factual historical counts; cite BMJ (1978)",
        redistribution="Inline in `experiments/biology/run_influenza_mean_field.py`",
        fetch_mode="builtin",
        approx_size="<1 KB (inline in script)",
        checksum_type="N/A (28 integer counts verified against BMJ 1978)",
        citation="Anonymous (1978) Influenza in a boarding school. BMJ 1(6112):587",
        notes="No download required; embedded directly in `experiments/biology/run_influenza_mean_field.py`.",
    ),
}

# Pinned URLs & checksums for automated downloads
SLEEP_EDF_BASE = "https://physionet.org/files/sleep-edfx/1.0.0/"
SLEEP_EDF_SUMS_SHA256 = "1bc88e19e2e921f7851d7cf61e31ceb8f6d670211ca546a323e9db5a77525edf"

BIDSLEEP_BASE = "https://physionet.org/files/bidsleep-dataset/1.0.1/"
BIDSLEEP_SUMS_SHA256 = "13333dff4d4640167435188bc6019c1782684b96d09838cb7e7b3ad005a51460"

TANOUCHI_FILES = {
    "tanouchi_25.zip": ("https://ndownloader.figshare.com/files/6397359", "56db1c7c9e91e53f859c211e442413a9"),
    "tanouchi_27.zip": ("https://ndownloader.figshare.com/files/7235000", "0f45d32d6df0e833c56a363db9b33131"),
    "tanouchi_37.zip": ("https://ndownloader.figshare.com/files/6397368", "8db408b9826cd881f3771744ff503c51"),
}

STACKOVERFLOW_FILES = {
    "train.json": (
        "https://huggingface.co/datasets/easytpp/stackoverflow/resolve/main/train.json",
        "809e68fbaba02f657b3dc2cb02ecb4df1f58c4fc8f9fbccdfa83defe71ef5413",
    ),
    "dev.json": (
        "https://huggingface.co/datasets/easytpp/stackoverflow/resolve/main/dev.json",
        "4c4e595342c4c2624a77502695654ce3bec157242be30b6f3654575791741c6a",
    ),
    "test.json": (
        "https://huggingface.co/datasets/easytpp/stackoverflow/resolve/main/test.json",
        "e531fafc1cc2c109fcfe0a312e43beddda16725ec7c2a98b651609550f9ffb51",
    ),
}

MOOC_URL = "http://snap.stanford.edu/jodie/mooc.csv"
MOOC_SHA256 = "5e29679063c6e416c2ae741d94a8f2b8e996f21e7cbf278488687fb6cb1df15a"

HELPDESK_URL = (
    "https://data.4tu.nl/file/94ee26c8-78f6-4387-b32b-f028f2103a2c/"
    "697ff9af-fca0-4363-bd84-e81735d27e9f"
)
HELPDESK_MD5 = "a91d74377c55be5cbdfda05dae69db30"

HEMA_URL = (
    "https://raw.githubusercontent.com/marrlab/HematopoiesisModelComparison/master/"
    "MATLAB/model_comparison_analysis/data/hematopoiesis_FACS_2019_07_data.txt"
)
HEMA_SHA256 = "6cc247fa32e41a021d07c20ea75e5ecc59fde2de5a4a0fc506713162e02dd17e"

SI_ECOLI_SHA256 = "27f57f2f7f49bd858fdb9a1a2141aed063281bfa0c06d70501bb329b62e75aec"


def _digest(path: Path, algo: str) -> str:
    h = hashlib.new(algo)
    with path.open("rb") as fh:
        while chunk := fh.read(1 << 20):
            h.update(chunk)
    return h.hexdigest()


def _download_verified(
    url: str,
    dst: Path,
    expected: str,
    *,
    algo: str = "sha256",
    retries: int = 3,
    timeout: int = 60,
) -> Path:
    if dst.is_file() and _digest(dst, algo) == expected:
        return dst
    dst.parent.mkdir(parents=True, exist_ok=True)
    tmp = dst.with_name(dst.name + ".partial")
    last_err: Exception | None = None
    for attempt in range(1, retries + 1):
        try:
            req = Request(url, headers={"User-Agent": USER_AGENT})
            with urlopen(req, timeout=timeout) as resp, tmp.open("wb") as out:
                while chunk := resp.read(1 << 20):
                    out.write(chunk)
            got = _digest(tmp, algo)
            if got != expected:
                tmp.unlink(missing_ok=True)
                raise ValueError(
                    f"Checksum mismatch for {dst.name} ({algo}): got {got}, expected {expected}"
                )
            tmp.replace(dst)
            return dst
        except (HTTPError, URLError, TimeoutError, OSError) as exc:
            tmp.unlink(missing_ok=True)
            last_err = exc
            if attempt < retries:
                time.sleep(1.5 * attempt)
    raise RuntimeError(f"Failed to download {url} after {retries} attempts: {last_err}") from last_err


def load_defi_manifest() -> dict[str, str]:
    """Load the 16 pinned DeFi panel SHA-256 hashes from archived provenance JSON."""
    ref = ARCH_DIR / "r7_defi_neural_clock.json"
    data = json.loads(ref.read_text(encoding="utf-8"))
    return dict(data["dataset"]["panel_sha256"])


def _fetch_physionet_subset(
    base_url: str,
    sums_sha256: str,
    dst_dir: Path,
    pattern: re.Pattern[str],
    *,
    workers: int = 6,
    verify_only: bool = False,
) -> tuple[int, int]:
    sums_path = dst_dir / "SHA256SUMS.txt"
    if verify_only:
        if not sums_path.is_file() or _digest(sums_path, "sha256") != sums_sha256:
            raise FileNotFoundError(f"Missing or unverified {sums_path}")
    else:
        _download_verified(base_url + "SHA256SUMS.txt", sums_path, sums_sha256, algo="sha256")

    jobs: list[tuple[str, str]] = []
    for line in sums_path.read_text(encoding="utf-8").splitlines():
        parts = line.split()
        if len(parts) == 2 and pattern.fullmatch(parts[1]):
            jobs.append((parts[1], parts[0]))

    def _one(item: tuple[str, str]) -> int:
        rel, expected = item
        target = dst_dir / rel
        if verify_only:
            if not target.is_file():
                raise FileNotFoundError(f"Missing {target}")
            got = _digest(target, "sha256")
            if got != expected:
                raise ValueError(f"SHA-256 mismatch for {target}: {got} != {expected}")
            return target.stat().st_size
        _download_verified(base_url + rel, target, expected, algo="sha256")
        return target.stat().st_size

    with ThreadPoolExecutor(max_workers=workers) as pool:
        sizes = list(pool.map(_one, jobs))
    return len(sizes), sum(sizes)


def fetch_or_verify_dataset(
    key: str,
    data_dir: Path,
    *,
    verify_only: bool = False,
    workers: int = 6,
    defi_source_dir: Path | None = None,
) -> str:
    """Download (unless `verify_only=True`) and verify a single dataset by key."""
    if key == "sleep_edf":
        dst = data_dir / "sleep_edf"
        pat = re.compile(r"sleep-cassette/SC4\d{3}[A-Z]{2}-Hypnogram\.edf")
        n, nbytes = _fetch_physionet_subset(
            SLEEP_EDF_BASE, SLEEP_EDF_SUMS_SHA256, dst, pat, workers=workers, verify_only=verify_only
        )
        return f"{n} hypnogram EDFs verified ({nbytes / 1024:.1f} KB) in {dst}"

    if key == "bidsleep":
        dst = data_dir / "bidsleep"
        pat = re.compile(r"Bidslab\d+/\d+/labels\.mat")
        n, nbytes = _fetch_physionet_subset(
            BIDSLEEP_BASE, BIDSLEEP_SUMS_SHA256, dst, pat, workers=workers, verify_only=verify_only
        )
        return f"{n} label MAT files verified ({nbytes / (1024 * 1024):.2f} MB) in {dst}"

    if key == "tanouchi":
        dst = data_dir / "tanouchi"
        total = 0
        for fname, (url, exp_md5) in TANOUCHI_FILES.items():
            p = dst / fname
            if verify_only:
                if not p.is_file() or _digest(p, "md5") != exp_md5:
                    raise FileNotFoundError(f"Missing or MD5-mismatched {p}")
            else:
                _download_verified(url, p, exp_md5, algo="md5")
            total += p.stat().st_size
        return f"3 ZIPs verified ({total / (1024 * 1024):.2f} MB) in {dst}"

    if key == "stackoverflow":
        dst = data_dir / "stackoverflow"
        total = 0
        for fname, (url, exp_sha) in STACKOVERFLOW_FILES.items():
            p = dst / fname
            if verify_only:
                if not p.is_file() or _digest(p, "sha256") != exp_sha:
                    raise FileNotFoundError(f"Missing or SHA-256-mismatched {p}")
            else:
                _download_verified(url, p, exp_sha, algo="sha256")
            total += p.stat().st_size
        return f"3 JSON splits verified ({total / (1024 * 1024):.2f} MB) in {dst}"

    if key == "mooc":
        p = data_dir / "mooc" / "mooc.csv"
        if verify_only:
            if not p.is_file() or _digest(p, "sha256") != MOOC_SHA256:
                raise FileNotFoundError(f"Missing or SHA-256-mismatched {p}")
        else:
            _download_verified(MOOC_URL, p, MOOC_SHA256, algo="sha256", timeout=120)
        return f"mooc.csv verified ({p.stat().st_size / (1024 * 1024):.2f} MB) at {p}"

    if key == "helpdesk":
        p = data_dir / "helpdesk" / "finale.csv"
        if verify_only:
            if not p.is_file() or _digest(p, "md5") != HELPDESK_MD5:
                raise FileNotFoundError(f"Missing or MD5-mismatched {p}")
        else:
            _download_verified(HELPDESK_URL, p, HELPDESK_MD5, algo="md5")
        return f"finale.csv verified ({p.stat().st_size / (1024 * 1024):.2f} MB) at {p}"

    if key == "hematopoiesis":
        p = data_dir / "hematopoiesis" / "hematopoiesis_FACS_2019_07_data.txt"
        if verify_only:
            if not p.is_file() or _digest(p, "sha256") != HEMA_SHA256:
                raise FileNotFoundError(f"Missing or SHA-256-mismatched {p}")
        else:
            _download_verified(HEMA_URL, p, HEMA_SHA256, algo="sha256")
        return f"hematopoiesis_FACS_2019_07_data.txt verified ({p.stat().st_size / 1024:.1f} KB) at {p}"

    if key == "defi":
        manifest = load_defi_manifest()
        dst = data_dir / "defi"
        if defi_source_dir is not None and not verify_only:
            dst.mkdir(parents=True, exist_ok=True)
            for fname in manifest:
                src_f = defi_source_dir / fname
                if not src_f.is_file():
                    raise FileNotFoundError(f"Expected {src_f} in --defi-source-dir")
                shutil.copy2(src_f, dst / fname)
        total = 0
        for fname, exp_sha in sorted(manifest.items()):
            p = dst / fname
            if not p.is_file():
                raise FileNotFoundError(
                    f"Missing {p}. Obtain the 16 panel_*.csv.gz files via "
                    "github.com/AI-MathPhys/decentralized-market-waves or pass --defi-source-dir."
                )
            got = _digest(p, "sha256")
            if got != exp_sha:
                raise ValueError(f"SHA-256 mismatch for {fname}: {got} != {exp_sha}")
            total += p.stat().st_size
        return f"16 DeFi panels verified ({total / (1024 * 1024):.2f} MB) in {dst}"

    if key == "si_ecoli":
        p = data_dir / "si_ecoli" / "E-coli.xlsx"
        if not p.is_file():
            raise FileNotFoundError(
                f"Manual download required due to Elsevier Open-Access User License v1.0. "
                f"Download from DOI 10.1016/j.cub.2019.04.062 and place at {p}."
            )
        got = _digest(p, "sha256")
        if got != SI_ECOLI_SHA256:
            raise ValueError(f"SHA-256 mismatch for E-coli.xlsx: {got} != {SI_ECOLI_SHA256}")
        return f"E-coli.xlsx verified ({p.stat().st_size / 1024:.1f} KB) at {p}"

    if key == "ying_sleep":
        return "manual OSF download (~4+ GB, CC0 1.0): https://osf.io/gx36m/"

    if key in ("stem_cells", "influenza"):
        return "built-in (already embedded in repository archive/script; no download required)"

    raise KeyError(f"Unknown dataset key: {key}")


def print_dataset_table() -> None:
    header = f"{'KEY':14s} {'MODE':7s} {'PERM':5s} {'SIZE':12s} {'DATASET LICENSE'}"
    print(header)
    print("-" * 104)
    for spec in DATASETS.values():
        perm = "yes" if spec.permissive else "NO*"
        short_size = spec.approx_size.split("(")[0].strip()
        print(f"{spec.key:14s} {spec.fetch_mode:7s} {perm:5s} {short_size:12s} {spec.dataset_license}")
    print("\n* NO = non-commercial restriction, publisher user license, fallback terms, or no explicit license.")
    print("  Run `python -m experiments.fetch_data --licenses` or read `DATA_LICENSES.md` for full terms.")


def print_license_report(keys: list[str] | None = None) -> None:
    chosen = list(DATASETS.keys()) if keys is None else keys
    for k in chosen:
        s = DATASETS[k]
        print(f"=== [{s.key}] {s.title} ===")
        print(f"  Host / DOI       : {s.source_host} — {s.doi_or_url}")
        print(f"  Access policy    : {s.access_policy}")
        print(f"  Dataset license  : {s.dataset_license}")
        print(f"  Article license  : {s.article_license}")
        print(f"  License URL      : {s.license_url}")
        print(f"  Commercial use   : {s.commercial_use}")
        print(f"  Redistribution   : {s.redistribution}")
        print(f"  Fetch mode / size: {s.fetch_mode} ({s.approx_size})")
        print(f"  Citation         : {s.citation}")
        print(f"  Notes            : {s.notes}\n")


def print_env_exports(data_dir: Path) -> None:
    d = data_dir.resolve()
    print(f'export DRN_MOOC_CSV="{d / "mooc" / "mooc.csv"}"')
    print(f'export DRN_SO_DIR="{d / "stackoverflow"}"')
    print(f'export DRN_DEFI_DIR="{d / "defi"}"')
    print(f'export DRN_HELPDESK_DIR="{d / "helpdesk"}"')
    print(f'export DRN_HEMA_FILE="{d / "hematopoiesis" / "hematopoiesis_FACS_2019_07_data.txt"}"')
    print(f'export DRN_SLEEP_DIR="{d / "sleep_edf"}"')
    print(f'export DRN_ECOLI_DIR="{d / "tanouchi"}"')


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="python -m experiments.fetch_data",
        description="License-aware, checksum-verified dataset downloader for Differentiable Renewal Networks.",
    )
    parser.add_argument("--list", action="store_true", help="List all 12 paper datasets and licenses.")
    parser.add_argument("--licenses", action="store_true", help="Print full license, access & citation details.")
    parser.add_argument("--env", action="store_true", help="Print shell `export DRN_*=...` environment variables.")
    parser.add_argument(
        "--dataset",
        nargs="+",
        choices=sorted(DATASETS.keys()),
        help="One or more dataset keys to fetch or verify.",
    )
    parser.add_argument(
        "--all-auto",
        action="store_true",
        help="Select all 7 automatically downloadable public datasets.",
    )
    parser.add_argument(
        "--only-permissive",
        action="store_true",
        help="Restrict selection to datasets with explicit permissive open licenses (CC0, CC BY, Apache-2.0, ODC-By 1.0).",
    )
    parser.add_argument(
        "--accept-licenses",
        action="store_true",
        help="Required before downloading: confirm you reviewed and accept the upstream license terms.",
    )
    parser.add_argument(
        "--verify-only",
        action="store_true",
        help="Verify checksums of already-downloaded files without making network requests.",
    )
    parser.add_argument(
        "--data-dir",
        type=Path,
        default=DEFAULT_DATA_DIR,
        help=f"Target cache directory (default: {DEFAULT_DATA_DIR}).",
    )
    parser.add_argument(
        "--defi-source-dir",
        type=Path,
        default=None,
        help="Optional local directory containing the 16 `panel_*.csv.gz` files to stage & verify.",
    )
    parser.add_argument("--workers", type=int, default=6, help="Parallel worker threads for PhysioNet subsets.")
    args = parser.parse_args(argv)

    if args.list:
        print_dataset_table()
        return 0
    if args.licenses:
        print_license_report(args.dataset)
        return 0
    if args.env:
        print_env_exports(args.data_dir)
        return 0

    selected: list[str] = []
    if args.all_auto:
        selected = [k for k, s in DATASETS.items() if s.fetch_mode == "auto"]
    elif args.dataset:
        selected = list(dict.fromkeys(args.dataset))
    elif args.verify_only:
        selected = [k for k, s in DATASETS.items() if s.fetch_mode == "auto"]
    else:
        print_dataset_table()
        return 0

    if args.only_permissive:
        skipped = [k for k in selected if not DATASETS[k].permissive]
        selected = [k for k in selected if DATASETS[k].permissive]
        if skipped:
            print(f"[info] --only-permissive skipped: {', '.join(skipped)}")

    if not selected:
        print("No datasets selected.")
        return 0

    needs_download = [
        k for k in selected if DATASETS[k].fetch_mode == "auto" and not args.verify_only
    ]
    if needs_download and not args.accept_licenses:
        print("ERROR: Refusing to download external datasets without `--accept-licenses`.\n", file=sys.stderr)
        print("Please review the upstream licenses for the requested datasets:\n", file=sys.stderr)
        for k in needs_download:
            s = DATASETS[k]
            print(
                f"  - {k:14s}: {s.dataset_license} | Commercial: {s.commercial_use}\n"
                f"                  {s.license_url}",
                file=sys.stderr,
            )
        print(
            "\nSee DATA_LICENSES.md or run `python -m experiments.fetch_data --licenses` for full terms.\n"
            "Re-run with `--accept-licenses` to confirm compliance and proceed.",
            file=sys.stderr,
        )
        return 2

    failures = 0
    for k in selected:
        s = DATASETS[k]
        print(f"[{k}] License: {s.dataset_license}")
        try:
            msg = fetch_or_verify_dataset(
                k,
                args.data_dir,
                verify_only=args.verify_only,
                workers=args.workers,
                defi_source_dir=args.defi_source_dir,
            )
            print(f"  OK  : {msg}", flush=True)
        except Exception as exc:
            failures += 1
            print(f"  FAIL: {exc}", file=sys.stderr, flush=True)

    if not args.verify_only and failures == 0:
        print("\nTo wire all experiment scripts to this cache, run:")
        print(f'  eval "$(python -m experiments.fetch_data --data-dir "{args.data_dir}" --env)"')
    return 1 if failures else 0


if __name__ == "__main__":
    raise SystemExit(main())
