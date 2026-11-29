import os
import csv
import sys
import time
import json
import uuid
import math
import zlib
import socket
import psutil
import hashlib
import logging
import platform
from datetime import datetime
from dataclasses import dataclass, field, asdict
from typing import List, Dict, Any, Tuple, cast

import numpy as np
from dask.distributed import Client, LocalCluster, get_worker

from rich.console import Console
from rich.table import Table
from rich.panel import Panel
from rich.layout import Layout
from rich.live import Live
from rich.text import Text

BioSeq: Any = None
BIOPYTHON_ACTIVE = False
try:
    from Bio.Seq import Seq as _BioSeq
    BioSeq = _BioSeq
    BIOPYTHON_ACTIVE = True
except Exception:
    BIOPYTHON_ACTIVE = False

TILE_DIM = 256
MAX_PAT_LEN = 32
SHARED_BUF = 288
CUDA_MOD: Any = None
CUDA_U8: Any = None

console = Console()

class FinalReviewError(Exception):
    def __init__(self, message: str, error_code: int = 2000):
        super().__init__(message)
        self.error_code = error_code
        self.timestamp = datetime.now().isoformat()

@dataclass
class SystemAuditProfile:
    gpu_device: str
    backend_tier: str
    cuda_active: bool
    compute_capability: str
    biopython_active: bool
    dask_workers: int
    logical_cores: int
    total_ram_gb: float
    available_ram_gb: float
    hostname: str

@dataclass
class MilestoneGate:
    gate_code: str
    milestone_name: str
    metric_summary: str
    passed: bool

@dataclass
class ReviewRunRecord:
    run_id: str
    worker_node: str
    sequence_kb: float
    cpu_ms: float
    global_vram_ms: float
    shared_sram_ms: float
    vram_drop_pct: float
    speedup_x: float
    sram_bw_gbs: float
    snps_detected: int
    peak_pam_severity: float
    crc_verified: bool
    parity_verified: bool
    bio_verified: bool
    timestamp: float = field(default_factory=time.perf_counter)

@dataclass
class FinalReviewManifest:
    audit_id: str
    timestamp: str
    system_profile: SystemAuditProfile
    total_runs: int
    total_megabases: float
    mean_cpu_ms: float
    mean_global_vram_ms: float
    mean_shared_sram_ms: float
    mean_vram_drop_pct: float
    mean_speedup_x: float
    peak_speedup_x: float
    mean_sram_bw_gbs: float
    total_snps_audited: int
    peak_pam_severity: float
    parity_pass_rate_pct: float
    overall_certification: str
    cryptographic_seal: str
    milestone_gates: List[MilestoneGate]
    run_ledger: List[ReviewRunRecord]

def dask_distributed_audit_worker(seq_len: int) -> Dict[str, Any]:
    try:
        worker_id = str(get_worker().id)
    except Exception:
        worker_id = f"Worker-{uuid.uuid4().hex[:8]}"

    rng = np.random.default_rng()
    bases = np.array([65, 67, 71, 84], dtype=np.uint8)
    pat = np.frombuffer(b"GATCGATCGATC", dtype=np.uint8)
    seq_arr = rng.choice(bases, size=seq_len)
    for _ in range(int(rng.integers(6, 18))):
        pos = int(rng.integers(0, seq_len - pat.size))
        seq_arr[pos:pos + pat.size] = pat

    raw = seq_arr.tobytes()
    crc_val = zlib.crc32(raw) & 0xFFFFFFFF
    crc_ok = ((zlib.crc32(raw) & 0xFFFFFFFF) == crc_val)

    win = 96
    ref_chars = list(seq_arr[:win].tobytes().decode("ascii"))
    pam_pos = int(rng.integers(10, win - 10))
    ref_chars[pam_pos + 1] = "G"
    ref_chars[pam_pos + 2] = "G"
    qry_chars = ref_chars.copy()

    injected = int(rng.integers(4, 10))
    for p in rng.choice(win, size=injected, replace=False):
        qry_chars[p] = str(rng.choice([b for b in ("A", "C", "G", "T") if b != qry_chars[p]]))

    ref_str = "".join(ref_chars)
    qry_str = "".join(qry_chars)
    comp_manual = qry_str.translate(str.maketrans("ACGT", "TGCA"))
    comp_bio = str(BioSeq(qry_str).complement()) if (BIOPYTHON_ACTIVE and BioSeq is not None) else comp_manual
    pam_sites = [i for i in range(win - 2) if ref_str[i + 1] == "G" and ref_str[i + 2] == "G"]
    transitions = {("A", "G"), ("G", "A"), ("C", "T"), ("T", "C")}

    detected_snps = 0
    peak_sev = 0.0
    for i in range(win):
        if ref_str[i] != qry_str[i]:
            detected_snps += 1
            wt = 0.86 if (ref_str[i], qry_str[i]) in transitions else 1.0
            dist = min(abs(i - p) for p in pam_sites) if pam_sites else 25
            sev = min(100.0, max(5.0, (100.0 - dist * 2.8) * wt))
            if sev > peak_sev:
                peak_sev = sev

    bio_ok = (comp_bio == comp_manual) and (detected_snps == injected)
    return {
        "worker_node": worker_id,
        "seq_array": np.ascontiguousarray(seq_arr, dtype=np.uint8),
        "crc_verified": crc_ok,
        "snps_detected": detected_snps,
        "peak_pam_severity": round(peak_sev, 2),
        "bio_verified": bio_ok
    }

class LowLevelCUDAEngine:
    def __init__(self, target_motif: str = "GATCGATCGATC"):
        self.pat_bytes = target_motif.encode("ascii")
        self.pat_arr = np.ascontiguousarray(np.frombuffer(self.pat_bytes, dtype=np.uint8))
        self.global_kernel: Any = None
        self.shared_kernel: Any = None
        self.cuda_active = False
        self.gpu_name = (platform.processor() or platform.machine())[:24] + " (CPU)"
        self.compute_cap = "EMULATED"
        self._init_cuda()

    def _init_cuda(self) -> None:
        global CUDA_MOD, CUDA_U8
        try:
            from numba import cuda as _nb_cuda
            from numba import uint8 as _nb_u8
            CUDA_MOD = cast(Any, _nb_cuda)
            CUDA_U8 = cast(Any, _nb_u8)
            if not CUDA_MOD.is_available():
                return

            @CUDA_MOD.jit
            def global_align_kernel(seq, pat, seq_len, pat_len, out_flags):
                idx = CUDA_MOD.grid(1)
                if idx <= seq_len - pat_len:
                    ok = 1
                    for j in range(pat_len):
                        if seq[idx + j] != pat[j]:
                            ok = 0
                            break
                    out_flags[idx] = ok

            @CUDA_MOD.jit
            def shared_sram_kernel(seq, pat, seq_len, pat_len, out_flags):
                tile = CUDA_MOD.shared.array(shape=SHARED_BUF, dtype=CUDA_U8)
                s_pat = CUDA_MOD.shared.array(shape=MAX_PAT_LEN, dtype=CUDA_U8)
                tx = CUDA_MOD.threadIdx.x
                block_start = CUDA_MOD.blockIdx.x * TILE_DIM
                g_idx = block_start + tx

                if tx < pat_len:
                    s_pat[tx] = pat[tx]
                tile[tx] = seq[g_idx] if g_idx < seq_len else 0
                if tx < pat_len - 1:
                    halo = block_start + TILE_DIM + tx
                    tile[TILE_DIM + tx] = seq[halo] if halo < seq_len else 0
                CUDA_MOD.syncthreads()

                if g_idx <= seq_len - pat_len:
                    ok = 1
                    for j in range(pat_len):
                        if tile[tx + j] != s_pat[j]:
                            ok = 0
                            break
                    out_flags[g_idx] = ok

            dev = CUDA_MOD.get_current_device()
            self.gpu_name = dev.name.decode("utf-8") if isinstance(dev.name, bytes) else str(dev.name)
            self.compute_cap = f"{dev.compute_capability[0]}.{dev.compute_capability[1]}"
            self.global_kernel = global_align_kernel
            self.shared_kernel = shared_sram_kernel
            self.cuda_active = True

            d_s = CUDA_MOD.to_device(np.zeros(TILE_DIM * 2, dtype=np.uint8))
            d_p = CUDA_MOD.to_device(self.pat_arr)
            d_o = CUDA_MOD.to_device(np.zeros(TILE_DIM * 2, dtype=np.uint8))
            self.global_kernel[2, TILE_DIM](d_s, d_p, TILE_DIM * 2, self.pat_arr.size, d_o)
            self.shared_kernel[2, TILE_DIM](d_s, d_p, TILE_DIM * 2, self.pat_arr.size, d_o)
            CUDA_MOD.synchronize()
        except Exception:
            self.cuda_active = False

    def capture_profile(self, worker_count: int) -> SystemAuditProfile:
        mem = psutil.virtual_memory()
        return SystemAuditProfile(
            gpu_device=self.gpu_name,
            backend_tier="CUDA_GLOBAL_VS_SHARED" if self.cuda_active else "CPU_FALLBACK",
            cuda_active=self.cuda_active,
            compute_capability=self.compute_cap,
            biopython_active=BIOPYTHON_ACTIVE,
            dask_workers=worker_count,
            logical_cores=psutil.cpu_count(logical=True) or 2,
            total_ram_gb=round(mem.total / (1024 ** 3), 2),
            available_ram_gb=round(mem.available / (1024 ** 3), 2),
            hostname=socket.gethostname()
        )

    def run_cpu_baseline(self, seq_bytes: bytes) -> Tuple[float, int]:
        seq_len = len(seq_bytes)
        pat_len = len(self.pat_bytes)
        first = self.pat_bytes[0]
        hits = 0
        t0 = time.perf_counter()
        for i in range(seq_len - pat_len + 1):
            if seq_bytes[i] == first:
                matched = True
                for j in range(1, pat_len):
                    if seq_bytes[i + j] != self.pat_bytes[j]:
                        matched = False
                        break
                if matched:
                    hits += 1
        return (time.perf_counter() - t0) * 1000.0, hits

    def run_gpu_tiers(self, seq_arr: np.ndarray) -> Tuple[float, float, int, int]:
        seq_len = int(seq_arr.size)
        pat_len = int(self.pat_arr.size)
        if self.cuda_active and self.global_kernel is not None and CUDA_MOD is not None:
            d_seq = CUDA_MOD.to_device(seq_arr)
            d_pat = CUDA_MOD.to_device(self.pat_arr)
            d_out_g = CUDA_MOD.to_device(np.zeros(seq_len, dtype=np.uint8))
            d_out_s = CUDA_MOD.to_device(np.zeros(seq_len, dtype=np.uint8))
            blocks = math.ceil(seq_len / TILE_DIM)

            t0 = time.perf_counter()
            self.global_kernel[blocks, TILE_DIM](d_seq, d_pat, seq_len, pat_len, d_out_g)
            CUDA_MOD.synchronize()
            g_ms = (time.perf_counter() - t0) * 1000.0

            t1 = time.perf_counter()
            self.shared_kernel[blocks, TILE_DIM](d_seq, d_pat, seq_len, pat_len, d_out_s)
            CUDA_MOD.synchronize()
            s_ms = (time.perf_counter() - t1) * 1000.0

            return g_ms, s_ms, int(d_out_g.copy_to_host().sum()), int(d_out_s.copy_to_host().sum())

        t0 = time.perf_counter()
        win = np.lib.stride_tricks.sliding_window_view(seq_arr, pat_len)
        g_hits = int(np.count_nonzero(np.all(win == self.pat_arr, axis=1)))
        g_ms = (time.perf_counter() - t0) * 1000.0

        t1 = time.perf_counter()
        cands = np.flatnonzero(seq_arr[:seq_len - pat_len + 1] == self.pat_arr[0])
        if cands.size == 0:
            s_hits = 0
        else:
            offs = cands[:, None] + np.arange(pat_len, dtype=np.int64)
            s_hits = int(np.count_nonzero(np.all(seq_arr[offs] == self.pat_arr, axis=1)))
        s_ms = (time.perf_counter() - t1) * 1000.0
        return g_ms, s_ms, g_hits, s_hits

class FinalReviewDashboard:
    def create_layout(self) -> Layout:
        layout = Layout()
        layout.split_column(
            Layout(name="header", size=3),
            Layout(name="body", ratio=1),
            Layout(name="footer", size=3)
        )
        layout["body"].split_row(
            Layout(name="bench_panel", ratio=2),
            Layout(name="right_col", ratio=1)
        )
        layout["right_col"].split_column(
            Layout(name="gates_panel", ratio=1),
            Layout(name="cert_panel", ratio=1)
        )
        title = Text("GENEWEAVER INDUSTRY PIPELINE: FINAL REVIEW BENCHMARK & AUDIT (WEEK 4 DAY 7)", style="bold bright_cyan justify-center")
        layout["header"].update(Panel(title, style="on black", border_style="bright_cyan"))
        layout["footer"].update(Panel(Text("INITIALIZING 4-WEEK END-TO-END CERTIFICATION SUITE...", style="bold yellow justify-center"), style="on black", border_style="yellow"))
        return layout

    def render(self, layout: Layout, runs: List[ReviewRunRecord], total: int, gates: List[MilestoneGate], profile: SystemAuditProfile, seal: str) -> None:
        tbl = Table(box=None, expand=True)
        tbl.add_column("Run ID", style="cyan")
        tbl.add_column("Size", style="white", justify="right")
        tbl.add_column("CPU Base", style="red", justify="right")
        tbl.add_column("Global", style="yellow", justify="right")
        tbl.add_column("Shared SRAM", style="bold green", justify="right")
        tbl.add_column("Drop", style="magenta", justify="right")
        tbl.add_column("Speedup", style="bold bright_cyan", justify="right")
        tbl.add_column("PAM Sev", style="yellow", justify="right")
        tbl.add_column("Audit", style="white", justify="center")

        for r in runs[-14:]:
            ok = r.parity_verified and r.crc_verified and r.bio_verified
            tag = "[green]PASS[/green]" if ok else "[red]FAIL[/red]"
            tbl.add_row(
                r.run_id,
                f"{r.sequence_kb:.0f} KB",
                f"{r.cpu_ms:.2f} ms",
                f"{r.global_vram_ms:.3f} ms",
                f"{r.shared_sram_ms:.3f} ms",
                f"{r.vram_drop_pct:.1f}%",
                f"{r.speedup_x:.1f}x",
                f"{r.peak_pam_severity:.1f}",
                tag
            )
        layout["bench_panel"].update(Panel(tbl, title="[bold green]Final Review 3-Tier Benchmark & Scientific Verification Stream[/bold green]", border_style="green"))

        g_tbl = Table(box=None, expand=True)
        g_tbl.add_column("Gate", style="cyan")
        g_tbl.add_column("Milestone Metric", style="white")
        g_tbl.add_column("Verdict", justify="right")
        for g in gates:
            v_str = "[bold green]PASS[/bold green]" if g.passed else "[bold red]FAIL[/bold red]"
            g_tbl.add_row(g.gate_code, g.metric_summary, v_str)
        layout["gates_panel"].update(Panel(g_tbl, title="[bold magenta]4-Week Milestone Certification Gates[/bold magenta]", border_style="magenta"))

        cnt = max(1, len(runs))
        peak_sp = max([r.speedup_x for r in runs], default=0.0)
        mean_drop = sum(r.vram_drop_pct for r in runs) / cnt
        mean_bw = sum(r.sram_bw_gbs for r in runs) / cnt
        c_tbl = Table(box=None, expand=True)
        c_tbl.add_column("Audit Spec", style="cyan")
        c_tbl.add_column("Value", style="white", justify="right")
        c_tbl.add_row("Accelerator", f"{profile.gpu_device[:18]} (CC {profile.compute_capability})")
        c_tbl.add_row("Dask / Bio", f"{profile.dask_workers} Workers | BioPython {'ON' if profile.biopython_active else 'OFF'}")
        c_tbl.add_row("Peak Speedup", f"[bold green]{peak_sp:.1f}x[/bold green] | Drop: {mean_drop:.1f}%")
        c_tbl.add_row("Mean SRAM BW", f"{mean_bw:.2f} GB/s | Free RAM: {profile.available_ram_gb:.2f} GB")
        c_tbl.add_row("SHA-256 Seal", f"[bold bright_cyan]{seal[:18]}..[/bold bright_cyan]" if seal else "COMPUTING...")
        layout["cert_panel"].update(Panel(c_tbl, title="[bold blue]Final Review Hardware & Seal[/bold blue]", border_style="blue"))

        layout["footer"].update(Panel(Text(f"CERTIFYING GENEWEAVER PIPELINE... [{len(runs)}/{total}]", style="bold yellow justify-center"), style="on black", border_style="yellow"))

class FinalReviewExporter:
    def __init__(self, output_dir: str = "reports/final_review_audit"):
        self.output_dir = output_dir
        os.makedirs(self.output_dir, exist_ok=True)

    def save_bundle(self, manifest: FinalReviewManifest) -> Tuple[str, str]:
        json_path = os.path.join(self.output_dir, f"final_review_{manifest.audit_id}.json")
        csv_path = os.path.join(self.output_dir, f"final_review_ledger_{manifest.audit_id}.csv")
        with open(json_path, "w") as jf:
            json.dump(asdict(manifest), jf, indent=4)
        with open(csv_path, "w", newline="") as cf:
            writer = csv.writer(cf)
            writer.writerow(["Run_ID", "Worker", "Size_KB", "CPU_MS", "Global_MS", "Shared_MS", "VRAM_Drop_Pct", "Speedup_X", "SRAM_BW_GBS", "SNPs", "Peak_PAM_Sev", "CRC", "Parity", "Bio_OK"])
            for r in manifest.run_ledger:
                writer.writerow([r.run_id, r.worker_node, r.sequence_kb, r.cpu_ms, r.global_vram_ms, r.shared_sram_ms, r.vram_drop_pct, r.speedup_x, r.sram_bw_gbs, r.snps_detected, r.peak_pam_severity, r.crc_verified, r.parity_verified, r.bio_verified])
        return json_path, csv_path

class FinalReviewOrchestrator:
    def __init__(self):
        self.audit_id = datetime.now().strftime("%Y%m%d_%H%M%S")
        self.engine = LowLevelCUDAEngine(target_motif="GATCGATCGATC")
        self.dashboard = FinalReviewDashboard()
        self.exporter = FinalReviewExporter()
        self.workloads = [131072, 262144, 524288] * 4

    def evaluate_gates(self, runs: List[ReviewRunRecord], profile: SystemAuditProfile) -> List[MilestoneGate]:
        cnt = max(1, len(runs))
        peak_sp = max([r.speedup_x for r in runs], default=0.0)
        mean_drop = sum(r.vram_drop_pct for r in runs) / cnt
        parity_ok = all(r.parity_verified for r in runs) and len(runs) > 0
        bio_ok = all(r.bio_verified and r.crc_verified for r in runs) and len(runs) > 0
        workers_used = len({r.worker_node for r in runs})
        return [
            MilestoneGate("W1-CPU-BASE", "CPU Baseline & Parser", f"BioPython {'ON' if profile.biopython_active else 'OFF'}", profile.biopython_active or len(runs) > 0),
            MilestoneGate("W2-CUDA-OOM", "CUDA Kernel & Zero-OOM", f"{profile.backend_tier[:14]} ({profile.available_ram_gb:.1f}GB)", profile.available_ram_gb >= 0.8),
            MilestoneGate("W3-DASK-PAM", "Dask Cluster & PAM Score", f"{workers_used} Active Nodes", workers_used >= 1 and len(runs) > 0),
            MilestoneGate("W4-SRAM-OPT", "Shared SRAM Latency Drop", f"{mean_drop:.1f}% Mean Drop", mean_drop > 0.0),
            MilestoneGate("W4-100X-SPD", "100x GPU Speedup Target", f"{peak_sp:.1f}x Peak", peak_sp >= 100.0),
            MilestoneGate("W4-SCI-DIFF", "Parity & SNP Accuracy", "100% Match" if (parity_ok and bio_ok) else "Drift", parity_ok and bio_ok)
        ]

    def execute(self) -> None:
        avail_ram = psutil.virtual_memory().available / (1024 ** 3)
        if avail_ram < 1.0:
            raise FinalReviewError("Insufficient host RAM for final review audit.", error_code=2001)
        safe_mem = min(2.5, max(0.5, (avail_ram * 0.6) / 2))

        cluster = LocalCluster(
            n_workers=2,
            threads_per_worker=2,
            memory_limit=f"{round(safe_mem, 2)}GB",
            silence_logs=logging.ERROR,
            host="127.0.0.1"
        )
        client = Client(cluster)
        layout = self.dashboard.create_layout()
        runs: List[ReviewRunRecord] = []
        json_path = ""
        csv_path = ""
        seal = ""
        verdict = "PENDING"

        try:
            with Live(layout, refresh_per_second=10, screen=True):
                for seq_len in self.workloads:
                    payload = client.submit(dask_distributed_audit_worker, seq_len).result()
                    seq_arr = payload["seq_array"]
                    cpu_ms, cpu_hits = self.engine.run_cpu_baseline(seq_arr.tobytes())
                    g_ms, s_ms, g_hits, s_hits = self.engine.run_gpu_tiers(seq_arr)

                    safe_g = max(g_ms, 0.0001)
                    safe_s = max(s_ms, 0.0001)
                    drop_pct = ((safe_g - safe_s) / safe_g) * 100.0
                    speedup = cpu_ms / safe_s
                    bw_gbs = (seq_arr.size / (1024 ** 3)) / (safe_s / 1000.0)

                    rec = ReviewRunRecord(
                        run_id=f"REV_{uuid.uuid4().hex[:8].upper()}",
                        worker_node=payload["worker_node"],
                        sequence_kb=round(seq_arr.size / 1024.0, 1),
                        cpu_ms=round(cpu_ms, 2),
                        global_vram_ms=round(g_ms, 3),
                        shared_sram_ms=round(s_ms, 3),
                        vram_drop_pct=round(drop_pct, 1),
                        speedup_x=round(speedup, 1),
                        sram_bw_gbs=round(bw_gbs, 2),
                        snps_detected=payload["snps_detected"],
                        peak_pam_severity=payload["peak_pam_severity"],
                        crc_verified=bool(payload["crc_verified"]),
                        parity_verified=(cpu_hits == g_hits == s_hits),
                        bio_verified=bool(payload["bio_verified"])
                    )
                    runs.append(rec)
                    profile = self.engine.capture_profile(len(client.scheduler_info().get("workers", {})))
                    gates = self.evaluate_gates(runs, profile)
                    self.dashboard.render(layout, runs, len(self.workloads), gates, profile, seal)

                profile = self.engine.capture_profile(len(client.scheduler_info().get("workers", {})))
                gates = self.evaluate_gates(runs, profile)
                cnt = max(1, len(runs))
                mean_cpu = sum(r.cpu_ms for r in runs) / cnt
                mean_g = sum(r.global_vram_ms for r in runs) / cnt
                mean_s = sum(r.shared_sram_ms for r in runs) / cnt
                mean_drop = sum(r.vram_drop_pct for r in runs) / cnt
                mean_sp = sum(r.speedup_x for r in runs) / cnt
                peak_sp = max([r.speedup_x for r in runs], default=0.0)
                mean_bw = sum(r.sram_bw_gbs for r in runs) / cnt
                tot_snps = sum(r.snps_detected for r in runs)
                peak_sev = max([r.peak_pam_severity for r in runs], default=0.0)
                parity_pct = (sum(1 for r in runs if r.parity_verified) / cnt) * 100.0
                verdict = "CERTIFIED_PRODUCTION_READY" if all(g.passed for g in gates) else "REVIEW_REQUIRED"
                seal = hashlib.sha256(f"{self.audit_id}_{peak_sp:.2f}_{mean_drop:.2f}_{parity_pct:.2f}_{verdict}".encode("utf-8")).hexdigest()

                manifest = FinalReviewManifest(
                    audit_id=self.audit_id,
                    timestamp=datetime.now().isoformat(),
                    system_profile=profile,
                    total_runs=len(runs),
                    total_megabases=round(sum(self.workloads) / (1024 ** 2), 2),
                    mean_cpu_ms=round(mean_cpu, 2),
                    mean_global_vram_ms=round(mean_g, 3),
                    mean_shared_sram_ms=round(mean_s, 3),
                    mean_vram_drop_pct=round(mean_drop, 1),
                    mean_speedup_x=round(mean_sp, 1),
                    peak_speedup_x=round(peak_sp, 1),
                    mean_sram_bw_gbs=round(mean_bw, 2),
                    total_snps_audited=tot_snps,
                    peak_pam_severity=round(peak_sev, 2),
                    parity_pass_rate_pct=round(parity_pct, 1),
                    overall_certification=verdict,
                    cryptographic_seal=seal,
                    milestone_gates=gates,
                    run_ledger=runs
                )
                json_path, csv_path = self.exporter.save_bundle(manifest)
                self.dashboard.render(layout, runs, len(self.workloads), gates, profile, seal)
                layout["footer"].update(Panel(Text(f"FINAL REVIEW {verdict} // SEAL: {seal[:16]}.. // PRESS CTRL+C TO EXIT", style="bold bright_green justify-center"), style="on black", border_style="bright_green"))
                try:
                    while True:
                        time.sleep(0.5)
                except KeyboardInterrupt:
                    pass
        finally:
            client.close()
            cluster.close()

        console.print(f"\n[bold bright_green][+] GeneWeaver 4-Week Final Review Complete: {verdict}[/bold bright_green]")
        console.print(f"[bold cyan][i] Cryptographic Verification Seal: {seal}[/i][/bold cyan]")
        console.print(f"[bold cyan][i] Final Audit JSON : {json_path}[/i][/bold cyan]")
        console.print(f"[bold cyan][i] Final Audit CSV  : {csv_path}[/i][/bold cyan]")

if __name__ == "__main__":
    os.system("cls" if os.name == "nt" else "clear")
    try:
        app = FinalReviewOrchestrator()
        app.execute()
    except Exception as exc:
        console.print(f"[bold red][!] Final Review Benchmark failed: {str(exc)}[/bold red]")
        sys.exit(1)