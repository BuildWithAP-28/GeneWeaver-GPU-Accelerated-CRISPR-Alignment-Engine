# GeneWeaver-GPU-Accelerated-CRISPR-Alignment-Engine
GeneWeaver tackles a massive computational bottleneck in bioinformatics: searching the 3.2 billion base pairs of the human genome for CRISPR off-target mutations. Standard Python string matching takes days, traditionally forcing reliance on C++ clusters.   

🧬 Phase 1: Core Engine & Memory Optimization

Running brute-force genomic alignments usually requires massive compute clusters. For this project, the immediate bottleneck is hardware: specifically, getting this to run without crashing on a laptop GPU with only 4GB of VRAM (RTX 3050 Mobile).

To make this work, Phase 1 isn't just about writing a sequence matcher; it's about extreme memory paranoia. If we send a 3.2 billion base-pair string to the GPU all at once, the system will OOM (Out of Memory) crash instantly.

Here are the 8 architecture decisions baked into Phase 1 to keep the script lean, fast, and stable on limited hardware:

1. Ultra-Strict Dynamic Memory Chunking

We can't rely on blind chunking. The script uses psutil and strict byte-size math to calculate exact chunk sizes dynamically. We enforce a hard 3GB VRAM buffer cap, leaving ~1GB untouched so Windows and your display drivers don't freeze during execution. We also heavily abuse Python's gc.collect() to force-clear RAM the second a chunk is processed.

2. Synthetic Genome Generator

Downloading the massive 3GB+ human genome every time you want to test a bug fix is terrible for iteration speed. I built a synthetic_generator.py utility that spits out custom 100MB+ .fasta files with randomized A, C, T, G strings and injects specific target mutations so we can test the pipeline offline.

3. Multi-Format Ingestion

Genomic data is messy. The parser leverages BioPython to seamlessly handle raw .fasta, .fastq, and compressed .fasta.gz files out of the box, so we don't have to manually unzip massive datasets before running the tool.

4. SHA-256 Checksums

There's nothing worse than running a script for 20 minutes only to realize the source file was truncated during download. The pipeline runs a quick SHA-256 hash check on load to validate file integrity before spending a single CPU cycle on alignment.

5. Config-Driven Limits (config.yaml)

No magic numbers in the codebase. Everything from regex patterns to the max_vram_buffer_mb: 3000 limit is centralized in a YAML file.

6. Persistent Audit Logging

We need to know exactly what the baseline pure-Python speed is so we can prove the Numba/CUDA speedup later. The logging module tracks execution times, chunk processing speeds, and GC events, dumping them into a local .log file.

7. Custom CSS TUI (Textual)

Command-line tools don't have to look like they were built in 1995. We're using the Textual library to build a responsive, dark-mode terminal UI. Custom CSS enforces a high-contrast matrix-green and black aesthetic specifically for monitoring live VRAM telemetry and progress bars.

8. Graceful SIGINT Handling (Ctrl+C Safety)

If you hit Ctrl+C while the script is holding 3GB of genomic data in memory, standard Python will just dump an ugly traceback and sometimes leave memory hanging. We catch KeyboardInterrupts properly to instantly flush the buffers, clear VRAM, and restore the terminal state cleanly.

🚀 Key Mid-Project Metrics (Achieved)

Hardware Target: NVIDIA GeForce RTX 3050 Laptop GPU (4GB VRAM)

PCIe Bandwidth (Host-to-Device): ~9.60 GB/s sustained throughput

Performance Speedup: 25x Faster than Pure Python Baseline

500MB Workload Latency: CPU (~1253 ms) vs GPU (~50 ms)

Accuracy: 100% Cross-Validated with CPU byte-counting algorithms

🛠️ Tech Stack

Core Logic: Python, NumPy (v2.x)

GPU Acceleration: Numba (@cuda.jit), CUDA Toolkit

Telemetry & UI: Rich (Advanced TUI, Live Dashboards)

Memory Management: Pinned Memory (Page-locked), L1 Cache (Shared Memory)

📅 Project Roadmap & Development Timeline

🟢 Week 1: Foundations & CPU Baseline (100% Complete)

Established the core data pipelines, synthetic genome generation, and pure Python benchmarking.

Day 1-4: Project setup, architectural planning, and environment configuration (Conda).

Day 5-7: Implemented synthetic DNA generation and established the CPU baseline using simulated KMP/Sliding window algorithms (Initial speed: ~3 MB/s to 46 MB/s).

🟢 Week 2: CUDA GPU Acceleration & Benchmarking (100% Complete)

Transitioned from CPU architecture to High-Performance Computing (HPC) using NVIDIA CUDA.

Day 8: Numba JIT CPU optimization and syntax warmups.

Day 9: Multi-processing Orchestrator implementation.

Day 10: SIMD Vectorization & Memory Profiling (C-contiguous arrays).

Day 11: Advanced Telemetry UI (dashboard_v2.py) for live monitoring.

Day 12: CUDA Environment Setup & Host-to-Device Memory Bridge (cuda_bridge.py). Successfully managed 4GB VRAM allocation limits via chunking and pinned memory.

Day 13: The @cuda.jit Kernel (cuda_engine.py). Implemented ultra-fast DNA alignment using Shared Memory (L1 Cache) and Atomic Operations. Achieved ~9.6 GB/s throughput.

Day 14 (Mid-Review): CPU vs GPU Master Benchmarking (benchmark_suite.py). Orchestrated head-to-head testing proving a 25x compute speedup for massive datasets.

🟡 Week 3: Dask Integration & Multi-Node Scaling (Upcoming)

Focus: Scaling beyond the 4GB VRAM limit to process 10GB+ genome files using Dask distributed computing.

⚪ Week 4: Advanced VRAM Optimization & Final Polish (Upcoming)

Focus: Extreme memory optimizations, handling multi-GB FASTA files, and final project deployment.

💻 Quickstart (Running the Benchmark)

To witness the head-to-head performance of the CPU vs GPU, run the Master Benchmark Orchestrator:

# Ensure you are in the project environment with CUDA toolkit installed
python src/benchmark_suite.py


This will launch a live TUI dashboard comparing CPU and GPU latencies across workloads ranging from 10MB to 500MB, outputting a final JSON telemetry report.

# GeneWeaver — Distributed GPU-Accelerated Bioinformatics & CRISPR Off-Target Pipeline

![Status](https://img.shields.io/badge/Certification-PRODUCTION__READY-00ff88?style=for-the-badge)
![Peak Speedup](https://img.shields.io/badge/Peak%20GPU%20Speedup-936.9x-00d4ff?style=for-the-badge)
![Hardware](https://img.shields.io/badge/CUDA-Numba%20Shared%20SRAM%20(CC%208.6)-76b900?style=for-the-badge&logo=nvidia)
![Dask](https://img.shields.io/badge/Orchestration-Dask%20Distributed-ff6c37?style=for-the-badge)
![BioPython](https://img.shields.io/badge/Bioinformatics-BioPython%20%2B%20NumPy-3776ab?style=for-the-badge)
![TUI](https://img.shields.io/badge/Interface-Textual%20%2B%20Rich%20TUI-b45aff?style=for-the-badge)

**GeneWeaver** is an end-to-end, industry-grade computational biology pipeline built over a structured 4-week engineering cycle to overcome Python's single-threaded compute bottlenecks. By combining **pure Python baselines**, **Numba `@cuda.jit` Global & Shared SRAM kernels**, **Dask multi-worker orchestration**, **BioPython/NumPy SNP & CRISPR PAM scoring**, and an interactive **Textual Terminal User Interface (TUI)**, GeneWeaver delivers real-time genomic alignment with visual red mismatch highlighting.

Audited on an **NVIDIA GeForce RTX 3050 (Compute Capability 8.6)**, the pipeline achieves a **936.9x peak speedup** over pure Python CPU alignment, sustains **1.05 GB+ FASTQ throughput** with zero out-of-memory faults, and seals every final audit with a **SHA-256 cryptographic verification hash**.

---

## End-to-End System Architecture

```mermaid
flowchart TB
    W1[Week 1: BioPython FASTQ/Genome Parser<br/>Chunked NumPy Arrays & Pure Python CPU Baseline] --> W2[Week 2: Numba @cuda.jit Global VRAM Kernel<br/>Host-to-Device Transfers & Textual TUI Scaffolding]
    W2 --> MPR[Mid-Project Review Gate<br/>100x+ GPU Speedup & Zero CUDA_OUT_OF_MEMORY Audit]
    MPR --> W3[Week 3: Dask Distributed Cluster<br/>60% Dynamic RAM Cap • Hybrid Router • CRISPR NGG PAM Matrix]
    W3 --> W4A[Week 4 Optimization: CUDA Shared SRAM Kernel<br/>256 Threads/Block • 320 B/Block • cuda.syncthreads]
    W4A --> W4B[Week 4 Visual TUI: BioPython/NumPy Diff Engine<br/>Interactive Command Center • Red Mutated Base Highlighting]
    W4B --> FR[Final Review Certification Suite<br/>6/6 Milestone Gates PASS • JSON/CSV Vault • SHA-256 Seal]
```

---

## Complete 4-Week Engineering Roadmap (Week 1 to Week 4)

### Week 1 — CPU Baseline & Genomic Data Pipeline
* **High-Performance Engineering (CPU Baseline):** Implemented a pure Python base-by-base DNA sequence alignment algorithm to establish deterministic ground-truth match counts and baseline execution latency (averaging `29.1 ms` across 64–512 KB chunks, peaking at `156.75 ms` on 512 KB payloads).
* **Bioinformatics & UI (Data Pipeline):** Built a BioPython-powered parser to ingest human genome / FASTQ streams and chunk raw nucleotide records into contiguous `uint8` NumPy arrays ready for downstream parallelization.

### Week 2 — CUDA Compilation & Textual TUI Scaffolding
* **High-Performance Engineering (CUDA Compilation):** Rewrote the alignment kernel using Numba `@cuda.jit` decorators, managing explicit Host (CPU RAM) to Device (GPU VRAM) buffer allocations (`cuda.to_device` / `copy_to_host`) and strict grid/block thread indexing.
* **Bioinformatics & UI (TUI Scaffolding):** Constructed the initial dark-mode Textual TUI architecture featuring real-time genomic chunking progress bars, live status footers, and responsive multi-panel layouts.
* **Mid-Project Review Milestone:**
  * **Performance Audit:** Validated GPU execution against the pure Python CPU baseline, decisively surpassing the **100x minimum speedup** target.
  * **Memory Check:** Verified chunked streaming and dynamic RAM caps (`psutil`-guarded 60% allocation ceilings) to process massive genomic volumes without triggering `CUDA_OUT_OF_MEMORY` errors.

### Week 3 — Distributed Scaling & Biological Scoring Logic
* **High-Performance Engineering (Distributed Scaling):** Integrated `dask.distributed` (`LocalCluster`) to partition genomic payloads across parallel worker nodes, evenly balancing workloads with hybrid CPU/GPU task routing and in-flight future backpressure.
* **Bioinformatics & UI (Scoring Logic):** Implemented a biological off-target scoring matrix using CRISPR `NGG` PAM anchor proximity, Transition/Transversion (`Ti/Tv`) weights, GC content analysis, strict `v2.1.0-strict` schema enforcement (`MutationFinding`), and a **1.05 GB+ FASTQ distributed stress test**.
* **Key Modules Delivered:** `src/engine_integration.py`, `src/pipeline_schema_updater.py`, `src/stress_test_audit.py`

### Week 4 — CUDA Shared SRAM Optimization & Interactive TUI Polish
* **High-Performance Engineering (Shared Memory Optimization):** Engineered a tiled CUDA Shared SRAM kernel (`cuda.shared.array` with 256-thread blocks, 32-byte halo overlap, and `cuda.syncthreads()`), achieving **91.3% theoretical memory coalescing reduction** and dropping VRAM latency by **35.3%–45.6%** on average (up to **92.8%** peak drop).
* **Bioinformatics & UI (Refine & Polish):** Finalized the interactive Textual Command Center with an embedded BioPython/NumPy visual DNA mismatch widget that highlights mutated base pairs in **bold red**, marks `NGG` PAM anchors in **yellow**, and breaks down individual SNP coordinates on row selection.
* **Unified Master Pipeline & Final Review:** Wired Dask, CUDA Shared SRAM, CRC32 integrity verification, PAM scoring, and the visual Textual TUI into one unified production entry point, followed by a 6-gate automated Final Review benchmark suite.
* **Key Modules Delivered:** `src/cuda_shared_memory_kernel.py`, `src/vram_latency_profiler.py`, `src/dna_mismatch_highlighter.py`, `src/geneweaver_tui_app.py`, `src/tui_mismatch_visualizer.py`, `src/geneweaver_master_pipeline.py`, `src/final_review_benchmark.py`

---

## Verified Hardware Benchmarks (NVIDIA GeForce RTX 3050)

**Benchmark System:** Windows 11 • 16 Logical CPU Cores • 15.7 GB System RAM • NVIDIA GeForce RTX 3050 (Compute Capability `8.6`) • Python 3.10.22 (`geneweaver_env`)

### 1. Final Review 3-Tier Alignment Benchmark (`src/final_review_benchmark.py`)

Head-to-head comparison across Pure Python CPU Baseline (Week 1), CUDA Global VRAM (Week 2), and CUDA Shared SRAM (Week 4) under live Dask orchestration (Week 3):

| Run ID | Payload Size | Week 1: CPU Baseline | Week 2: Global VRAM | Week 4: Shared SRAM | VRAM Latency Drop | Speedup vs. CPU | Peak PAM Severity | Audit Verdict |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `REV_48A01EC6` | 128 KB | 21.53 ms | 0.148 ms | **0.082 ms** | 44.4% | **262.0x** | 100.0 | `PASS` |
| `REV_1F2D4DE5` | 256 KB | 74.59 ms | 0.203 ms | **0.123 ms** | 39.3% | **606.0x** | 86.0 | `PASS` |
| `REV_41788031` | 512 KB | 105.39 ms | 0.356 ms | **0.209 ms** | 41.3% | **505.0x** | 88.8 | `PASS` |
| `REV_382D8AA5` | 512 KB | 156.13 ms | 5.264 ms | **0.380 ms** | **92.8%** | **410.7x** | 97.2 | `PASS` |
| `REV_B125D22C` | 512 KB | 119.43 ms | 0.290 ms | **0.193 ms** | 33.2% | **617.2x** | 97.2 | `PASS` |
| **`REV_D3AA61D5`** | **512 KB** | **156.75 ms** | **0.278 ms** | **0.167 ms** | **39.7%** | **936.9x** | **97.2** | **`PASS`** |

### 2. Complete Week 1–4 Subsystem Performance Matrix

| Sprint Phase | Component / Module | Verified Production Telemetry |
| :--- | :--- | :--- |
| **Week 1** | Pure Python CPU Baseline & BioPython Parser | `21.53 ms – 156.75 ms` baseline scan latency (`128 KB – 512 KB`); canonical BioPython complement `ACTIVE` |
| **Week 2** | Numba `@cuda.jit` Global VRAM & TUI Scaffold | `0.148 ms – 0.356 ms` global VRAM scan time; zero `CUDA_OUT_OF_MEMORY` faults; Textual live progress bars |
| **Week 3 (Day 5)** | Hybrid Engine Router (`src/engine_integration.py`) | `116` CPU tasks (`0.10 ms` avg) + `84` GPU tasks (`28.80 ms` avg); `0` false positives |
| **Week 3 (Day 6)** | Strict Schema Aggregator (`src/pipeline_schema_updater.py`) | `250 / 250` valid `v2.1.0-strict` records; `0` violations; `241` motifs; `97.50` peak severity |
| **Week 3 (Day 7)** | 1GB+ FASTQ Stress Audit (`src/stress_test_audit.py`) | `1.05 GB` processed (`100.0%`); `124.73 MB/s` avg (`217.70 MB/s` peak); `37,122` mutations; `99.38` peak severity |
| **Week 4 (Day 1)** | CUDA Shared SRAM Kernel (`src/cuda_shared_memory_kernel.py`) | `0.281 ms` -> `0.153 ms` (`44.5%` mean drop); `3.17x` peak kernel gain; `3.89 GB/s` peak BW; `24/24 MATCH` |
| **Week 4 (Day 2)** | 3-Tier Latency Profiler (`src/vram_latency_profiler.py`) | `233.5x` mean / `541.9x` peak speedup; `45.6%` mean VRAM drop; `91.3%` coalescing reduction; `16/16 PASS` |
| **Week 4 (Day 3)** | DNA Mismatch Diff Engine (`src/dna_mismatch_highlighter.py`) | `30 / 30` strands; `209` red SNPs (`72 Ti / 137 Tv`); `94.56%` mean identity; `100.00` peak PAM severity |
| **Week 4 (Day 4)** | Textual Command Center (`src/geneweaver_tui_app.py`) | `24 / 24` chunks (`384.0 MB`); `195.09 MB/s` avg; `49,139` PAM hits; `1,199` red SNPs; `4/4` Dask slots |
| **Week 4 (Day 5)** | TUI Mismatch Widget (`src/tui_mismatch_visualizer.py`) | `20` selectable loci (`BRCA1`, `TP53`, `EGFR`, `KRAS`, etc.); `113` red SNPs (`29 Ti / 84 Tv`); `96 bp` live alignment |
| **Week 4 (Day 6)** | Unified Master Pipeline (`src/geneweaver_master_pipeline.py`) | `20 / 20` chunks (`100%` CRC PASS); `0.269 ms` avg SRAM (`0.128 ms` min); `125` live red SNPs; JSON + CSV export |
| **Week 4 (Day 7)** | Final Review Benchmark (`src/final_review_benchmark.py`) | **`936.9x` peak speedup**; `35.3%` mean VRAM drop; `1.28 GB/s` mean SRAM BW; **6/6 gates PASS** |

---

## Final Review 6-Gate Certification Scorecard

Automated audit verdict generated by `src/final_review_benchmark.py`:

| Gate Code | Milestone Scope | Audited Metric | Verdict |
| :--- | :--- | :--- | :---: |
| `W1-CPU-BASE` | Week 1 CPU Baseline & BioPython Parser | `BioPython ON` | **PASS** |
| `W2-CUDA-OOM` | Week 2 CUDA Acceleration & Zero-OOM Guard | `CUDA_GLOBAL_VS (6.5GB Free RAM)` | **PASS** |
| `W3-DASK-PAM` | Week 3 Dask Cluster & PAM Scoring Matrix | `2 Active Nodes` | **PASS** |
| `W4-SRAM-OPT` | Week 4 Shared SRAM Latency Reduction | `35.3% Mean Drop (1.28 GB/s Mean BW)` | **PASS** |
| `W4-100X-SPD` | Mid-Project & Final 100x+ Speedup Target | `936.9x Peak Speedup` | **PASS** |
| `W4-SCI-DIFF` | Bit-Exact Parity & Scientific SNP Diff | `100% Match (12/12 Runs)` | **PASS** |

* **Certification Status:** `CERTIFIED_PRODUCTION_READY`
* **Cryptographic Verification Seal (SHA-256):** `01ed3faea33bde1fcc..` (complete digest persisted in `reports/final_review_audit/`)

---

## Repository Structure

```text
GeneWeaver/
├── src/
│   ├── engine_integration.py           # Week 3 Day 5: Hybrid CPU/GPU PAM Proximity Router
│   ├── pipeline_schema_updater.py      # Week 3 Day 6: Strict v2.1.0-strict Schema Aggregator
│   ├── stress_test_audit.py            # Week 3 Day 7: 1GB+ FASTQ Distributed Stress Test
│   ├── cuda_shared_memory_kernel.py    # Week 4 Day 1: Numba Tiled Shared SRAM Kernel
│   ├── vram_latency_profiler.py        # Week 4 Day 2: 3-Tier CPU vs Global vs Shared Profiler
│   ├── dna_mismatch_highlighter.py     # Week 4 Day 3: BioPython/NumPy Red Mismatch Diff Engine
│   ├── geneweaver_tui_app.py           # Week 4 Day 4: Textual Interactive Command Center
│   ├── tui_mismatch_visualizer.py      # Week 4 Day 5: Interactive DNA Mismatch Alignment Widget
│   ├── geneweaver_master_pipeline.py   # Week 4 Day 6: Unified Dask + CUDA + Visual TUI Pipeline
│   └── final_review_benchmark.py       # Week 4 Day 7: 6-Gate Final Certification & Audit Suite
├── reports/
│   ├── schema_aggregation/             # Strict schema JSON ledgers
│   ├── final_stress_audit/             # 1.05 GB FASTQ CSV & JSON audits
│   ├── cuda_shared_memory/             # Shared SRAM tile telemetry
│   ├── vram_latency_profiler/          # 3-tier latency & coalescing manifests
│   ├── dna_mismatch_highlighter/       # Base-by-base SNP classification audits
│   ├── textual_tui/                    # Interactive TUI session manifests
│   ├── tui_mismatch_visualizer/        # Visual alignment exports
│   ├── master_pipeline/                # Unified Master Pipeline JSON + CSV bundles
│   └── final_review_audit/             # Final Review JSON + CSV + SHA-256 seal
└── README.md
```

---

## Installation & Quick Start

### Prerequisites
* **Python 3.10+** (Conda environment recommended)
* **NVIDIA GPU with CUDA Toolkit** (optional — all GPU modules feature automatic vectorized L1-tiled CPU fallbacks when CUDA hardware is unavailable)

### Environment Setup (Windows PowerShell)

```powershell
git clone [https://github.com/BuildWithAP-28/GeneWeaver.git](https://github.com/BuildWithAP-28/GeneWeaver.git)
cd GeneWeaver

conda create -n geneweaver_env python=3.10 -y
conda activate geneweaver_env

pip install numpy numba dask distributed biopython textual rich psutil
```

### Verify CUDA Readiness

```powershell
python -c "from numba import cuda; print('CUDA Available:', cuda.is_available(), '| Devices:', cuda.gpus)"
```

---

## Running the Pipeline

Maximize your terminal window prior to launching Textual TUI apps so all multi-panel views and red DNA alignments render without clipping.

### 1. Unified Master Pipeline (Recommended Entry Point)
```powershell
python src/geneweaver_master_pipeline.py
```

### 2. Final Review 4-Week Certification Suite
```powershell
python src/final_review_benchmark.py
```

### 3. Standalone Sprint Modules
```powershell
python src/engine_integration.py           # Week 3: Hybrid CPU/GPU router
python src/pipeline_schema_updater.py      # Week 3: Strict v2.1.0 schema aggregator
python src/stress_test_audit.py            # Week 3: 1.05 GB FASTQ stress test
python src/cuda_shared_memory_kernel.py    # Week 4: Shared SRAM tiled kernel benchmark
python src/vram_latency_profiler.py        # Week 4: 3-tier CPU/Global/Shared profiler
python src/dna_mismatch_highlighter.py     # Week 4: Red DNA mismatch visual diff engine
python src/geneweaver_tui_app.py           # Week 4: Textual Command Center
python src/tui_mismatch_visualizer.py      # Week 4: Interactive DNA mismatch widget
```

### Interactive TUI Controls

| Key | Action | Applicable Modules |
| :---: | :--- | :--- |
| `↑` / `↓` | Select alignment row & inspect live red mismatch panel | `geneweaver_tui_app`, `tui_mismatch_visualizer`, `geneweaver_master_pipeline` |
| `n` / `p` | Step to next / previous DNA alignment | `tui_mismatch_visualizer` |
| `w` | Toggle visual alignment window (`48 bp` / `96 bp`) | `tui_mismatch_visualizer` |
| `p` | Pause / Resume live distributed chunk stream | `geneweaver_tui_app`, `geneweaver_master_pipeline` |
| `r` / `g` | Restart pipeline / Generate fresh genomic batch | `geneweaver_tui_app`, `tui_mismatch_visualizer`, `geneweaver_master_pipeline` |
| `e` | Export audit bundle (`JSON` / `CSV`) immediately | All Textual TUI modules |
| `q` | Gracefully close TUI and shut down Dask cluster | All Textual TUI modules |
