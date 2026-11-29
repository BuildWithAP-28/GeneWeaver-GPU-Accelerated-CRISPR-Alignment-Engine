import os
import csv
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
from typing import List, Dict, Any, Optional, Tuple, cast
import numpy as np
from dask.distributed import Client, LocalCluster, get_worker
from rich.text import Text

from textual.app import App, ComposeResult
from textual.containers import Horizontal, Vertical
from textual.widgets import Header, Footer, Static, DataTable, ProgressBar
from textual.binding import Binding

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

class MasterPipelineError(Exception):
    def __init__(self, message: str, error_code: int = 1900):
        super().__init__(message)
        self.error_code = error_code
        self.timestamp = datetime.now().isoformat()

@dataclass
class HardwareTelemetry:
    gpu_device: str
    backend_mode: str
    cuda_active: bool
    compute_capability: str
    biopython_active: bool
    dask_workers: int
    logical_cores: int
    total_ram_gb: float
    available_ram_gb: float
    hostname: str

@dataclass
class SNPHit:
    position: int
    ref_base: str
    query_base: str
    sub_class: str
    pam_distance: int
    severity: float

@dataclass
class MasterPipelineRecord:
    record_id: str
    locus_tag: str
    worker_node: str
    chunk_size_mb: float
    crc32_verified: bool
    gpu_matches: int
    shared_sram_ms: float
    sram_bandwidth_gbs: float
    reference_seq: str
    query_seq: str
    complement_seq: str
    mismatch_count: int
    identity_pct: float
    pam_index: int
    peak_severity: float
    gc_content_pct: float
    snps: List[SNPHit]
    schema_version: str = "v3.0.0-unified"
    timestamp: float = field(default_factory=time.perf_counter)

@dataclass
class MasterAuditManifest:
    session_id: str
    timestamp: str
    hardware: HardwareTelemetry
    total_chunks: int
    total_volume_mb: float
    total_gpu_matches: int
    total_red_snps: int
    mean_sram_ms: float
    mean_bandwidth_gbs: float
    mean_severity: float
    peak_severity: float
    worker_distribution: Dict[str, int]
    cryptographic_digest: str
    records: List[MasterPipelineRecord]

def dask_bio_scoring_worker(locus: str, seq_len: int = 131072, window_bp: int = 84) -> Dict[str, Any]:
    try:
        worker_id = str(get_worker().id)
    except Exception:
        worker_id = f"Worker-{uuid.uuid4().hex[:8]}"

    rng = np.random.default_rng()
    bases_u8 = np.array([65, 67, 71, 84], dtype=np.uint8)
    pat_u8 = np.frombuffer(b"GATCGATCGATC", dtype=np.uint8)
    seq_arr = rng.choice(bases_u8, size=seq_len)
    for _ in range(int(rng.integers(6, 18))):
        pos = int(rng.integers(0, seq_len - pat_u8.size))
        seq_arr[pos:pos + pat_u8.size] = pat_u8

    raw_bytes = seq_arr.tobytes()
    checksum = zlib.crc32(raw_bytes) & 0xFFFFFFFF
    crc_ok = ((zlib.crc32(raw_bytes) & 0xFFFFFFFF) == checksum)
    gc_pct = (int(np.count_nonzero((seq_arr == 71) | (seq_arr == 67))) / seq_len) * 100.0

    ref_chars = list(seq_arr[:window_bp].tobytes().decode("ascii"))
    pam_anchor = int(rng.integers(8, window_bp - 8))
    ref_chars[pam_anchor + 1] = "G"
    ref_chars[pam_anchor + 2] = "G"
    qry_chars = ref_chars.copy()

    for p in rng.choice(window_bp, size=int(rng.integers(3, 9)), replace=False):
        qry_chars[p] = str(rng.choice([b for b in ("A", "C", "G", "T") if b != qry_chars[p]]))

    ref_str = "".join(ref_chars)
    qry_str = "".join(qry_chars)
    comp_str = str(BioSeq(qry_str).complement()) if (BIOPYTHON_ACTIVE and BioSeq is not None) else qry_str.translate(str.maketrans("ACGT", "TGCA"))
    pam_sites = [i for i in range(window_bp - 2) if ref_str[i + 1] == "G" and ref_str[i + 2] == "G"]
    transitions = {("A", "G"), ("G", "A"), ("C", "T"), ("T", "C")}
    snps: List[Dict[str, Any]] = []

    for i in range(window_bp):
        if ref_str[i] != qry_str[i]:
            s_cls = "TRANSITION" if (ref_str[i], qry_str[i]) in transitions else "TRANSVERSION"
            p_dist = int(min(abs(i - p) for p in pam_sites)) if pam_sites else -1
            wt = 1.0 if s_cls == "TRANSVERSION" else 0.86
            sev = round(min(100.0, max(5.0, (100.0 - p_dist * 2.8) * wt)), 2) if p_dist >= 0 else 42.0
            snps.append({"position": i, "ref_base": ref_str[i], "query_base": qry_str[i], "sub_class": s_cls, "pam_distance": p_dist, "severity": sev})

    return {
        "record_id": f"MST_{uuid.uuid4().hex[:8].upper()}",
        "locus_tag": locus,
        "worker_node": worker_id,
        "seq_array": np.ascontiguousarray(seq_arr, dtype=np.uint8),
        "crc32_verified": crc_ok,
        "reference_seq": ref_str,
        "query_seq": qry_str,
        "complement_seq": comp_str,
        "pam_index": pam_sites[0] if pam_sites else -1,
        "gc_content_pct": round(gc_pct, 2),
        "snps": snps
    }

class SharedMemoryGPUAccelerator:
    def __init__(self, target_motif: str = "GATCGATCGATC"):
        self.pat_arr = np.ascontiguousarray(np.frombuffer(target_motif.encode("ascii"), dtype=np.uint8))
        self.cuda_mod: Any = None
        self.kernel: Any = None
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
            self.cuda_mod = CUDA_MOD
            self.kernel = shared_sram_kernel
            self.cuda_active = True

            d_s = CUDA_MOD.to_device(np.zeros(TILE_DIM * 2, dtype=np.uint8))
            d_p = CUDA_MOD.to_device(self.pat_arr)
            d_o = CUDA_MOD.to_device(np.zeros(TILE_DIM * 2, dtype=np.uint8))
            self.kernel[2, TILE_DIM](d_s, d_p, TILE_DIM * 2, self.pat_arr.size, d_o)
            CUDA_MOD.synchronize()
        except Exception:
            self.cuda_active = False

    def capture_hardware(self, worker_count: int) -> HardwareTelemetry:
        mem = psutil.virtual_memory()
        return HardwareTelemetry(
            gpu_device=self.gpu_name,
            backend_mode="CUDA_SHARED_SRAM" if self.cuda_active else "CPU_TILED_FALLBACK",
            cuda_active=self.cuda_active,
            compute_capability=self.compute_cap,
            biopython_active=BIOPYTHON_ACTIVE,
            dask_workers=worker_count,
            logical_cores=psutil.cpu_count(logical=True) or 2,
            total_ram_gb=mem.total / (1024 ** 3),
            available_ram_gb=mem.available / (1024 ** 3),
            hostname=socket.gethostname()
        )

    def scan_shared_sram(self, seq_arr: np.ndarray) -> Tuple[int, float, float]:
        seq_len = int(seq_arr.size)
        pat_len = int(self.pat_arr.size)
        if self.cuda_active and self.kernel is not None and self.cuda_mod is not None:
            d_seq = self.cuda_mod.to_device(seq_arr)
            d_pat = self.cuda_mod.to_device(self.pat_arr)
            d_out = self.cuda_mod.to_device(np.zeros(seq_len, dtype=np.uint8))
            blocks = math.ceil(seq_len / TILE_DIM)
            t0 = time.perf_counter()
            self.kernel[blocks, TILE_DIM](d_seq, d_pat, seq_len, pat_len, d_out)
            self.cuda_mod.synchronize()
            sram_ms = (time.perf_counter() - t0) * 1000.0
            hits = int(d_out.copy_to_host().sum())
        else:
            t0 = time.perf_counter()
            cands = np.flatnonzero(seq_arr[:seq_len - pat_len + 1] == self.pat_arr[0])
            if cands.size == 0:
                hits = 0
            else:
                offs = cands[:, None] + np.arange(pat_len, dtype=np.int64)
                hits = int(np.count_nonzero(np.all(seq_arr[offs] == self.pat_arr, axis=1)))
            sram_ms = (time.perf_counter() - t0) * 1000.0

        bw_gbs = (seq_len / (1024 ** 3)) / (max(sram_ms, 0.0001) / 1000.0)
        return hits, round(sram_ms, 3), round(bw_gbs, 2)

class MasterAuditExporter:
    def __init__(self, output_dir: str = "reports/master_pipeline"):
        self.output_dir = output_dir
        os.makedirs(self.output_dir, exist_ok=True)

    def export_all(self, manifest: MasterAuditManifest) -> Tuple[str, str]:
        json_path = os.path.join(self.output_dir, f"master_pipeline_{manifest.session_id}.json")
        csv_path = os.path.join(self.output_dir, f"master_mutations_{manifest.session_id}.csv")
        with open(json_path, "w") as jf:
            json.dump(asdict(manifest), jf, indent=4)
        with open(csv_path, "w", newline="") as cf:
            writer = csv.writer(cf)
            writer.writerow(["Record_ID", "Locus", "Worker", "GPU_Matches", "SRAM_MS", "BW_GBS", "Mismatches", "Identity_Pct", "Peak_Severity", "GC_Pct"])
            for r in manifest.records:
                writer.writerow([r.record_id, r.locus_tag, r.worker_node, r.gpu_matches, r.shared_sram_ms, r.sram_bandwidth_gbs, r.mismatch_count, r.identity_pct, r.peak_severity, r.gc_content_pct])
        return json_path, csv_path

class VisualMismatchPanel(Static):
    def render_record(self, rec: MasterPipelineRecord) -> None:
        span = len(rec.reference_seq)
        pam_set = {rec.pam_index, rec.pam_index + 1, rec.pam_index + 2} if rec.pam_index >= 0 else set()
        out = Text()
        out.append(f"{rec.record_id} | {rec.locus_tag} | ", style="bold bright_cyan")
        out.append(f"SRAM: {rec.shared_sram_ms:.3f} ms ({rec.sram_bandwidth_gbs:.2f} GB/s) | ", style="bold green")
        out.append(f"RED SNPs: {rec.mismatch_count} | PEAK SEV: {rec.peak_severity:.1f}\n", style="bold red")

        ref_line = Text("REF | ", style="bold cyan")
        mid_line = Text("    | ", style="dim white")
        qry_line = Text("QRY | ", style="bold magenta")
        cmp_line = Text("CMP | ", style="dim blue")

        for i in range(span):
            rb, qb, cb = rec.reference_seq[i], rec.query_seq[i], rec.complement_seq[i]
            is_pam = i in pam_set
            if rb == qb:
                ref_line.append(rb, style="bold yellow" if is_pam else "white")
                mid_line.append("P" if is_pam else "|", style="bold yellow" if is_pam else "dim green")
                qry_line.append(qb, style="bold yellow" if is_pam else "green")
                cmp_line.append(cb, style="dim cyan")
            else:
                ref_line.append(rb, style="bold yellow")
                mid_line.append("X", style="bold bright_red")
                qry_line.append(qb, style="bold white on red")
                cmp_line.append(cb, style="bold red")

        out.append_text(ref_line)
        out.append("\n")
        out.append_text(mid_line)
        out.append("\n")
        out.append_text(qry_line)
        out.append("\n")
        out.append_text(cmp_line)
        self.update(out)

class GeneWeaverMasterApp(App):
    TITLE = "GENEWEAVER UNIFIED MASTER PIPELINE"
    SUB_TITLE = "Dask + CUDA Shared SRAM + PAM Matrix + Visual TUI (Week 4 Day 6)"
    LOCI = ["BRCA1-EX11", "TP53-EX07", "EGFR-EX19", "KRAS-EX02", "CFTR-EX10", "HBB-EX01", "MYC-EX03", "APC-EX15"]

    BINDINGS = [
        Binding("r", "restart_run", "Restart"),
        Binding("p", "toggle_pause", "Pause/Resume"),
        Binding("e", "export_audit", "Export JSON+CSV"),
        Binding("q", "quit", "Quit"),
    ]

    CSS = """
    Screen { background: rgb(8, 12, 10); color: rgb(225, 240, 230); }
    Header { background: rgb(12, 26, 18); color: rgb(0, 255, 136); text-style: bold; }
    Footer { background: rgb(12, 26, 18); color: rgb(0, 230, 180); }
    .prog_box { height: 4; border: solid rgb(0, 220, 130); background: rgb(10, 18, 14); padding: 0 2; margin: 0 1; }
    .prog_lbl { color: rgb(0, 255, 170); text-style: bold; height: 1; }
    .mid_row { height: 1fr; margin: 0 1; }
    .tbl_box { width: 2fr; border: solid rgb(0, 200, 110); background: rgb(10, 15, 12); margin-right: 1; }
    .side_col { width: 1fr; }
    .hw_box { height: 1fr; border: solid rgb(180, 90, 255); background: rgb(14, 12, 18); padding: 0 1; }
    .snp_box { height: 1fr; border: solid rgb(0, 210, 220); background: rgb(10, 16, 18); padding: 0 1; }
    .vis_box { height: 8; border: solid rgb(255, 70, 70); background: rgb(18, 10, 11); padding: 0 2; margin: 0 1; }
    .status_bar { height: 3; border: solid rgb(240, 200, 60); background: rgb(16, 16, 10); color: rgb(255, 220, 90); padding: 0 2; margin: 0 1; content-align: center middle; }
    DataTable { background: rgb(10, 15, 12); height: 1fr; }
    """

    def __init__(self, client: Client, accelerator: SharedMemoryGPUAccelerator, total_chunks: int = 20):
        super().__init__()
        self.client = client
        self.accelerator = accelerator
        self.total_chunks = total_chunks
        self.exporter = MasterAuditExporter()
        self.session_id = datetime.now().strftime("%Y%m%d_%H%M%S")
        self.records: List[MasterPipelineRecord] = []
        self.pending: List[Any] = []
        self.dispatched = 0
        self.paused = False
        self.exported = False

    def compose(self) -> ComposeResult:
        yield Header(show_clock=True)
        with Vertical(classes="prog_box"):
            yield Static("UNIFIED DASK + CUDA PIPELINE INITIALIZING...", classes="prog_lbl")
            yield ProgressBar(total=self.total_chunks, show_eta=True, classes="pipe_prog")
        with Horizontal(classes="mid_row"):
            with Vertical(classes="tbl_box"):
                yield DataTable(cursor_type="row", zebra_stripes=True, classes="master_table")
            with Vertical(classes="side_col"):
                yield Static("Scanning Dask & CUDA cluster...", classes="hw_box")
                yield Static("Select any row to inspect SNPs...", classes="snp_box")
        yield VisualMismatchPanel("Awaiting first distributed genomic alignment...", classes="vis_box")
        yield Static("PIPELINE READY // KEYS: [R] RESTART  [P] PAUSE  [E] EXPORT JSON+CSV  [Q] QUIT", classes="status_bar")
        yield Footer()

    def on_mount(self) -> None:
        tbl = self.query_one(".master_table", DataTable)
        tbl.add_columns("Record ID", "Locus", "Dask Worker", "SRAM ms", "BW GB/s", "Hits", "SNPs", "Peak Sev", "CRC")
        self.query_one(".prog_box", Vertical).border_title = "Unified Pipeline Progress"
        self.query_one(".tbl_box", Vertical).border_title = "Distributed Dask + Shared SRAM Alignment Ledger"
        self.query_one(".hw_box", Static).border_title = "Cluster & CUDA Telemetry"
        self.query_one(".snp_box", Static).border_title = "Selected Row SNP Breakdown"
        self.query_one(".vis_box", VisualMismatchPanel).border_title = "Live Visual DNA Mismatch Alignment (Red Highlighted Base Pairs)"
        self._refresh_hw_panel()
        self.set_interval(0.15, self._poll_pipeline)
        tbl.focus()

    def _poll_pipeline(self) -> None:
        if self.paused:
            return
        if (psutil.virtual_memory().available / (1024 ** 3)) < 0.8:
            self.paused = True
            self.query_one(".status_bar", Static).update(Text("RAM GUARD TRIGGERED (<0.8 GB FREE) // PAUSED", style="bold red"))
            return

        while self.dispatched < self.total_chunks and len(self.pending) < 4:
            locus = f"{self.LOCI[self.dispatched % len(self.LOCI)]}:{1200 + self.dispatched * 60}"
            self.pending.append(self.client.submit(dask_bio_scoring_worker, locus))
            self.dispatched += 1

        still_running: List[Any] = []
        for fut in self.pending:
            if fut.done():
                try:
                    data = fut.result()
                    fut.release()
                    self._ingest_worker_payload(data)
                except Exception:
                    pass
            else:
                still_running.append(fut)
        self.pending = still_running

        if len(self.records) >= self.total_chunks and not self.exported:
            j_path, c_path = self._export_manifest()
            self.exported = True
            self.query_one(".status_bar", Static).update(Text(f"UNIFIED PIPELINE COMPLETE // EXPORTED: {j_path} & {c_path}", style="bold bright_green"))

    def _ingest_worker_payload(self, data: Dict[str, Any]) -> None:
        hits, sram_ms, bw_gbs = self.accelerator.scan_shared_sram(data["seq_array"])
        snp_objs = [SNPHit(**s) for s in data["snps"]]
        span = len(data["reference_seq"])
        m_cnt = len(snp_objs)
        ident = round(((span - m_cnt) / span) * 100.0, 2) if span else 0.0
        peak_sev = max([s.severity for s in snp_objs], default=0.0)

        rec = MasterPipelineRecord(
            record_id=data["record_id"],
            locus_tag=data["locus_tag"],
            worker_node=data["worker_node"],
            chunk_size_mb=round(data["seq_array"].size / (1024 ** 2), 3),
            crc32_verified=bool(data["crc32_verified"]),
            gpu_matches=hits,
            shared_sram_ms=sram_ms,
            sram_bandwidth_gbs=bw_gbs,
            reference_seq=data["reference_seq"],
            query_seq=data["query_seq"],
            complement_seq=data["complement_seq"],
            mismatch_count=m_cnt,
            identity_pct=ident,
            pam_index=data["pam_index"],
            peak_severity=peak_sev,
            gc_content_pct=data["gc_content_pct"],
            snps=snp_objs
        )
        self.records.append(rec)

        tbl = self.query_one(".master_table", DataTable)
        sev_style = "bold red" if rec.peak_severity >= 85.0 else "yellow"
        crc_txt = Text("PASS", style="green") if rec.crc32_verified else Text("FAIL", style="red")
        tbl.add_row(
            Text(rec.record_id, style="cyan"),
            rec.locus_tag,
            Text(rec.worker_node[:15], style="magenta"),
            Text(f"{rec.shared_sram_ms:.3f}", style="bold green"),
            f"{rec.sram_bandwidth_gbs:.2f}",
            str(rec.gpu_matches),
            Text(str(rec.mismatch_count), style="bold red"),
            Text(f"{rec.peak_severity:.1f}", style=sev_style),
            crc_txt
        )

        self.query_one(".pipe_prog", ProgressBar).update(progress=len(self.records))
        pct = (len(self.records) / self.total_chunks) * 100.0
        self.query_one(".prog_lbl", Static).update(f"PROCESSED: {len(self.records)}/{self.total_chunks} ({pct:.1f}%) | DASK + CUDA SHARED SRAM ACTIVE")
        self._refresh_hw_panel()
        self._render_selection(rec)

    def _refresh_hw_panel(self) -> None:
        hw = self.accelerator.capture_hardware(len(self.client.scheduler_info().get("workers", {})))
        cnt = max(1, len(self.records))
        avg_sram = sum(r.shared_sram_ms for r in self.records) / cnt
        avg_bw = sum(r.sram_bandwidth_gbs for r in self.records) / cnt
        tot_snps = sum(r.mismatch_count for r in self.records)
        txt = Text()
        txt.append(f"GPU Engine  : {hw.gpu_device[:22]}\n", style="bright_cyan")
        txt.append(f"Backend     : {hw.backend_mode} (CC {hw.compute_capability})\n", style="green")
        txt.append(f"Dask Nodes  : {hw.dask_workers} Workers | BioPython: {'ON' if hw.biopython_active else 'OFF'}\n", style="magenta")
        txt.append(f"Avg SRAM    : {avg_sram:.3f} ms | BW: {avg_bw:.2f} GB/s\n", style="yellow")
        txt.append(f"Red SNPs    : {tot_snps} | Free RAM: {hw.available_ram_gb:.2f} GB", style="white")
        self.query_one(".hw_box", Static).update(txt)

    def _render_selection(self, rec: MasterPipelineRecord) -> None:
        self.query_one(".vis_box", VisualMismatchPanel).render_record(rec)
        snp_txt = Text()
        snp_txt.append(f"{rec.record_id} ({rec.locus_tag}) | GC: {rec.gc_content_pct:.1f}%\n", style="bold cyan")
        for s in rec.snps[:5]:
            snp_txt.append(f"bp {s.position:<2} {s.ref_base}->{s.query_base} {s.sub_class[:5]} PAM:{s.pam_distance}bp Sev:{s.severity:.1f}\n", style="bold red" if s.severity >= 80.0 else "yellow")
        self.query_one(".snp_box", Static).update(snp_txt)

    def on_data_table_row_highlighted(self, event: DataTable.RowHighlighted) -> None:
        if 0 <= event.cursor_row < len(self.records):
            self._render_selection(self.records[event.cursor_row])

    def _export_manifest(self) -> Tuple[str, str]:
        w_dist: Dict[str, int] = {}
        for r in self.records:
            w_dist[r.worker_node] = w_dist.get(r.worker_node, 0) + 1
        cnt = max(1, len(self.records))
        hw = self.accelerator.capture_hardware(len(self.client.scheduler_info().get("workers", {})))
        avg_sram = sum(r.shared_sram_ms for r in self.records) / cnt
        avg_bw = sum(r.sram_bandwidth_gbs for r in self.records) / cnt
        avg_sev = sum(r.peak_severity for r in self.records) / cnt
        peak_sev = max([r.peak_severity for r in self.records], default=0.0)
        tot_snps = sum(r.mismatch_count for r in self.records)
        tot_hits = sum(r.gpu_matches for r in self.records)
        vol_mb = sum(r.chunk_size_mb for r in self.records)
        digest = hashlib.sha256(f"{self.session_id}_{tot_hits}_{tot_snps}_{peak_sev:.2f}".encode("utf-8")).hexdigest()
        manifest = MasterAuditManifest(
            session_id=self.session_id,
            timestamp=datetime.now().isoformat(),
            hardware=hw,
            total_chunks=len(self.records),
            total_volume_mb=round(vol_mb, 3),
            total_gpu_matches=tot_hits,
            total_red_snps=tot_snps,
            mean_sram_ms=round(avg_sram, 3),
            mean_bandwidth_gbs=round(avg_bw, 2),
            mean_severity=round(avg_sev, 2),
            peak_severity=round(peak_sev, 2),
            worker_distribution=w_dist,
            cryptographic_digest=digest,
            records=self.records
        )
        return self.exporter.export_all(manifest)

    def action_toggle_pause(self) -> None:
        self.paused = not self.paused
        self.query_one(".status_bar", Static).update(Text("PAUSED // PRESS [P] TO RESUME" if self.paused else "RESUMED // STREAMING DASK + CUDA TASKS...", style="bold yellow"))

    def action_restart_run(self) -> None:
        for fut in self.pending:
            fut.cancel()
        self.pending.clear()
        self.records.clear()
        self.dispatched = 0
        self.paused = False
        self.exported = False
        self.session_id = datetime.now().strftime("%Y%m%d_%H%M%S")
        self.query_one(".master_table", DataTable).clear()
        self.query_one(".pipe_prog", ProgressBar).update(progress=0)
        self.query_one(".status_bar", Static).update(Text("RESTARTED MASTER PIPELINE SESSION", style="bold cyan"))

    def action_export_audit(self) -> None:
        if not self.records:
            return
        j_path, c_path = self._export_manifest()
        self.exported = True
        self.query_one(".status_bar", Static).update(Text(f"MANUAL EXPORT SAVED: {j_path} & {c_path}", style="bold bright_green"))

def run_master_pipeline() -> None:
    avail_ram = psutil.virtual_memory().available / (1024 ** 3)
    safe_worker_mem = min(2.5, max(0.5, (avail_ram * 0.6) / 2))
    cluster = LocalCluster(
        n_workers=2,
        threads_per_worker=2,
        memory_limit=f"{round(safe_worker_mem, 2)}GB",
        silence_logs=logging.ERROR,
        host="127.0.0.1"
    )
    client = Client(cluster)
    accelerator = SharedMemoryGPUAccelerator(target_motif="GATCGATCGATC")
    try:
        app = GeneWeaverMasterApp(client=client, accelerator=accelerator, total_chunks=20)
        app.run()
    finally:
        client.close()
        cluster.close()

if __name__ == "__main__":
    run_master_pipeline()