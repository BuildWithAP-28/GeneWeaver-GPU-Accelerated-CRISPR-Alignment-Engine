import os
import time
import json
import uuid
import socket
import psutil
import hashlib
import platform
from datetime import datetime
from dataclasses import dataclass, field, asdict
from typing import List, Dict, Any, Tuple

import numpy as np
from rich.text import Text

from textual.app import App, ComposeResult
from textual.containers import Horizontal, Vertical
from textual.widgets import Header, Footer, Static, DataTable
from textual.binding import Binding

BioSeq: Any = None
BIOPYTHON_ACTIVE = False

try:
    from Bio.Seq import Seq as _BioSeq
    BioSeq = _BioSeq
    BIOPYTHON_ACTIVE = True
except Exception:
    BIOPYTHON_ACTIVE = False

class VisualizerError(Exception):
    def __init__(self, message: str, error_code: int = 1800):
        super().__init__(message)
        self.error_code = error_code
        self.timestamp = datetime.now().isoformat()

class AlignmentRenderError(VisualizerError):
    def __init__(self, message: str):
        super().__init__(message, error_code=1801)

class ExportFailureError(VisualizerError):
    def __init__(self, message: str):
        super().__init__(message, error_code=1802)

@dataclass
class SNPCoordinate:
    position: int
    ref_base: str
    query_base: str
    substitution_class: str
    pam_distance: int
    severity_score: float

@dataclass
class MutationAlignmentRecord:
    record_id: str
    locus_tag: str
    worker_node: str
    reference_seq: str
    query_seq: str
    complement_seq: str
    total_bases: int
    mismatch_count: int
    identity_pct: float
    pam_index: int
    peak_severity: float
    gc_delta_pct: float
    latency_ms: float
    snps: List[SNPCoordinate]
    timestamp: float = field(default_factory=time.perf_counter)

@dataclass
class VisualizerAuditManifest:
    session_id: str
    timestamp: str
    hostname: str
    biopython_active: bool
    total_alignments: int
    total_snps_highlighted: int
    mean_identity_pct: float
    peak_severity_score: float
    cryptographic_digest: str
    alignment_records: List[MutationAlignmentRecord]

class BioAlignmentEngine:
    TRANSITION_PAIRS = {("A", "G"), ("G", "A"), ("C", "T"), ("T", "C")}
    COMPLEMENT_TABLE = str.maketrans("ACGT", "TGCA")

    def compute_complement(self, seq: str) -> str:
        if BIOPYTHON_ACTIVE and BioSeq is not None:
            return str(BioSeq(seq).complement())
        return seq.translate(self.COMPLEMENT_TABLE)

    def calculate_gc_pct(self, seq: str) -> float:
        return ((seq.count("G") + seq.count("C")) / len(seq)) * 100.0 if seq else 0.0

    def find_pam_sites(self, seq: str) -> List[int]:
        return [i for i in range(len(seq) - 2) if seq[i + 1] == "G" and seq[i + 2] == "G"]

    def analyze_pair(self, ref_seq: str, qry_seq: str, locus_tag: str, worker_node: str) -> MutationAlignmentRecord:
        t0 = time.perf_counter()
        if len(ref_seq) != len(qry_seq):
            raise AlignmentRenderError("Reference and query sequence lengths do not match.")

        ref_arr = np.frombuffer(ref_seq.encode("ascii"), dtype=np.uint8)
        qry_arr = np.frombuffer(qry_seq.encode("ascii"), dtype=np.uint8)
        diff_indices = np.flatnonzero(ref_arr != qry_arr)
        pam_sites = self.find_pam_sites(ref_seq)
        snps: List[SNPCoordinate] = []

        for raw_idx in diff_indices:
            pos = int(raw_idx)
            rb = ref_seq[pos]
            qb = qry_seq[pos]
            sub_cls = "TRANSITION" if (rb, qb) in self.TRANSITION_PAIRS else "TRANSVERSION"
            if pam_sites:
                pam_dist = int(min(abs(pos - p) for p in pam_sites))
                weight = 1.0 if sub_cls == "TRANSVERSION" else 0.86
                sev = round(min(100.0, max(5.0, (100.0 - pam_dist * 2.8) * weight)), 2)
            else:
                pam_dist = -1
                sev = 45.0 if sub_cls == "TRANSVERSION" else 32.0
            snps.append(SNPCoordinate(pos, rb, qb, sub_cls, pam_dist, sev))

        total_len = len(ref_seq)
        m_count = len(snps)
        identity = ((total_len - m_count) / total_len) * 100.0 if total_len else 0.0
        gc_delta = self.calculate_gc_pct(qry_seq) - self.calculate_gc_pct(ref_seq)
        peak_sev = max([s.severity_score for s in snps], default=0.0)
        primary_pam = pam_sites[0] if pam_sites else -1
        comp_seq = self.compute_complement(qry_seq)
        latency_ms = (time.perf_counter() - t0) * 1000.0

        return MutationAlignmentRecord(
            record_id=f"ALN_{uuid.uuid4().hex[:8].upper()}",
            locus_tag=locus_tag,
            worker_node=worker_node,
            reference_seq=ref_seq,
            query_seq=qry_seq,
            complement_seq=comp_seq,
            total_bases=total_len,
            mismatch_count=m_count,
            identity_pct=round(identity, 2),
            pam_index=primary_pam,
            peak_severity=round(peak_sev, 2),
            gc_delta_pct=round(gc_delta, 2),
            latency_ms=round(latency_ms, 3),
            snps=snps
        )

class AlignmentRecordFactory:
    LOCI = ["BRCA1-EX11", "TP53-EX07", "EGFR-EX19", "KRAS-EX02", "CFTR-EX10", "HBB-EX01", "MYC-EX03", "APC-EX15"]

    def __init__(self, engine: BioAlignmentEngine, seq_length: int = 96):
        self.engine = engine
        self.seq_length = seq_length
        self.rng = np.random.default_rng()
        self.bases = np.array(["A", "C", "G", "T"])
        self.workers = [f"Worker-{uuid.uuid4().hex[:8]}" for _ in range(4)]

    def build_batch(self, count: int = 20) -> List[MutationAlignmentRecord]:
        records: List[MutationAlignmentRecord] = []
        for idx in range(count):
            ref = self.rng.choice(self.bases, size=self.seq_length)
            pam_anchor = int(self.rng.integers(10, self.seq_length - 10))
            ref[pam_anchor + 1] = "G"
            ref[pam_anchor + 2] = "G"
            qry = ref.copy()

            snp_count = int(self.rng.integers(3, 11))
            positions = self.rng.choice(self.seq_length, size=snp_count, replace=False)
            for p in positions:
                orig = qry[p]
                qry[p] = self.rng.choice([b for b in ("A", "C", "G", "T") if b != orig])

            locus = f"{self.LOCI[idx % len(self.LOCI)]}:{1000 + idx * 45}"
            worker = self.workers[idx % len(self.workers)]
            records.append(self.engine.analyze_pair("".join(ref.tolist()), "".join(qry.tolist()), locus, worker))
        return records

class AuditVault:
    def __init__(self, output_dir: str = "reports/tui_mismatch_visualizer"):
        self.output_dir = output_dir
        os.makedirs(self.output_dir, exist_ok=True)

    def save(self, manifest: VisualizerAuditManifest) -> str:
        path = os.path.join(self.output_dir, f"mismatch_tui_{manifest.session_id}.json")
        try:
            with open(path, "w") as f:
                json.dump(asdict(manifest), f, indent=4)
            return path
        except Exception as e:
            raise ExportFailureError(f"Failed to export visualizer audit: {str(e)}")

class DNAMismatchAlignmentWidget(Static):
    def render_alignment(self, record: MutationAlignmentRecord, window_bp: int = 96) -> None:
        span = min(window_bp, record.total_bases)
        ref = record.reference_seq[:span]
        qry = record.query_seq[:span]
        cmp_seq = record.complement_seq[:span]
        pam_positions = set()
        if 0 <= record.pam_index < span:
            pam_positions.update({record.pam_index, record.pam_index + 1, record.pam_index + 2})

        ruler_chars = [" "] * span
        for pos in range(0, span, 10):
            tag = str(pos)
            for k, ch in enumerate(tag):
                if pos + k < span:
                    ruler_chars[pos + k] = ch

        out = Text()
        out.append(f"RECORD: {record.record_id}  |  LOCUS: {record.locus_tag}  |  ", style="bold bright_cyan")
        out.append(f"IDENTITY: {record.identity_pct:.2f}%  |  ", style="bold green")
        out.append(f"MUTATED BASES: {record.mismatch_count}  |  ", style="bold red")
        out.append(f"PAM INDEX: {record.pam_index}  |  WINDOW: {span} bp\n", style="bold yellow")
        out.append("POS | ", style="dim cyan")
        out.append("".join(ruler_chars) + "\n", style="dim white")

        ref_line = Text("REF | ", style="bold cyan")
        mid_line = Text("    | ", style="dim white")
        qry_line = Text("QRY | ", style="bold magenta")
        cmp_line = Text("CMP | ", style="dim blue")

        for idx in range(span):
            rb = ref[idx]
            qb = qry[idx]
            cb = cmp_seq[idx]
            is_pam = idx in pam_positions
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
        out.append("\n")
        out.append("LEGEND: ", style="bold white")
        out.append(" MUTATED BASE ", style="bold white on red")
        out.append("  ")
        out.append(" X MISMATCH ", style="bold bright_red")
        out.append("  ")
        out.append(" P PAM ANCHOR (NGG) ", style="bold yellow")
        out.append("  ")
        out.append(" | CONSERVED ", style="green")
        self.update(out)

class GeneWeaverMismatchTUI(App):
    TITLE = "GENEWEAVER INDUSTRY PIPELINE"
    SUB_TITLE = "Interactive DNA Mismatch Visualizer Widget "

    BINDINGS = [
        Binding("n", "next_alignment", "Next"),
        Binding("p", "prev_alignment", "Prev"),
        Binding("w", "toggle_window", "48/96 bp"),
        Binding("g", "regenerate_batch", "New Batch"),
        Binding("e", "export_audit", "Export JSON"),
        Binding("q", "quit", "Quit"),
    ]

    CSS = """
    Screen { background: rgb(8, 12, 10); color: rgb(225, 240, 230); }
    Header { background: rgb(12, 26, 18); color: rgb(0, 255, 136); text-style: bold; }
    Footer { background: rgb(12, 26, 18); color: rgb(0, 230, 180); }
    .top_table_box { height: 12; border: solid rgb(0, 200, 110); background: rgb(10, 15, 12); margin: 0 1; }
    .visual_box { height: 10; border: solid rgb(255, 70, 70); background: rgb(18, 10, 11); padding: 0 2; margin: 0 1; }
    .bottom_split { height: 1fr; margin: 0 1; }
    .snp_box { width: 2fr; border: solid rgb(0, 210, 220); background: rgb(10, 16, 18); margin-right: 1; }
    .runtime_box { width: 1fr; border: solid rgb(180, 90, 255); background: rgb(14, 12, 18); padding: 0 2; }
    .status_bar { height: 3; border: solid rgb(240, 200, 60); background: rgb(16, 16, 10); color: rgb(255, 220, 90); padding: 0 2; margin: 0 1; content-align: center middle; }
    DataTable { background: rgb(10, 15, 12); height: 1fr; }
    """

    def __init__(self, batch_size: int = 20):
        super().__init__()
        self.batch_size = batch_size
        self.session_id = datetime.now().strftime("%Y%m%d_%H%M%S")
        self.window_bp = 96
        self.current_index = 0
        self.engine = BioAlignmentEngine()
        self.factory = AlignmentRecordFactory(self.engine, seq_length=96)
        self.vault = AuditVault()
        self.records: List[MutationAlignmentRecord] = []

    def compose(self) -> ComposeResult:
        yield Header(show_clock=True)
        with Vertical(classes="top_table_box"):
            yield DataTable(cursor_type="row", zebra_stripes=True, classes="alignment_table")
        yield DNAMismatchAlignmentWidget("Loading DNA alignment visualizer...", classes="visual_box")
        with Horizontal(classes="bottom_split"):
            with Vertical(classes="snp_box"):
                yield DataTable(cursor_type="row", zebra_stripes=True, classes="snp_table")
            yield Static("Loading runtime telemetry...", classes="runtime_box")
        yield Static("SELECT ANY ALIGNMENT ROW TO INSPECT RED-HIGHLIGHTED DNA MISMATCHES", classes="status_bar")
        yield Footer()

    def on_mount(self) -> None:
        aln_table = self.query_one(".alignment_table", DataTable)
        aln_table.add_columns("Record ID", "Genomic Locus", "Worker Node", "Mismatches", "Identity", "PAM Pos", "Peak Sev", "GC Delta", "Latency")
        snp_table = self.query_one(".snp_table", DataTable)
        snp_table.add_columns("Position", "Ref -> Qry", "Substitution Class", "PAM Distance", "Severity Score")

        self.query_one(".top_table_box", Vertical).border_title = "Selectable Mutation Alignment Queue"
        self.query_one(".visual_box", DNAMismatchAlignmentWidget).border_title = "Visual DNA Mismatch Alignment (Mutated Base Pairs Highlighted in Red)"
        self.query_one(".snp_box", Vertical).border_title = "Selected Alignment SNP Coordinate Breakdown"
        self.query_one(".runtime_box", Static).border_title = "Visualizer Telemetry & BioPython Runtime"

        self._load_new_batch()
        aln_table.focus()

    def _load_new_batch(self) -> None:
        self.session_id = datetime.now().strftime("%Y%m%d_%H%M%S")
        self.records = self.factory.build_batch(self.batch_size)
        aln_table = self.query_one(".alignment_table", DataTable)
        aln_table.clear()

        for rec in self.records:
            sev_style = "bold red" if rec.peak_severity >= 85.0 else "yellow"
            aln_table.add_row(
                Text(rec.record_id, style="cyan"),
                Text(rec.locus_tag, style="white"),
                Text(rec.worker_node, style="magenta"),
                Text(str(rec.mismatch_count), style="bold red"),
                Text(f"{rec.identity_pct:.2f}%", style="green"),
                str(rec.pam_index),
                Text(f"{rec.peak_severity:.2f}", style=sev_style),
                f"{rec.gc_delta_pct:+.2f}%",
                f"{rec.latency_ms:.3f} ms"
            )

        self.current_index = 0
        if self.records:
            self._display_record(0)
        self._update_runtime_panel()

    def _display_record(self, index: int) -> None:
        if not (0 <= index < len(self.records)):
            return
        self.current_index = index
        rec = self.records[index]
        self.query_one(".visual_box", DNAMismatchAlignmentWidget).render_alignment(rec, self.window_bp)

        snp_table = self.query_one(".snp_table", DataTable)
        snp_table.clear()
        for snp in rec.snps:
            sev_style = "bold red" if snp.severity_score >= 80.0 else "yellow"
            cls_style = "magenta" if snp.substitution_class == "TRANSVERSION" else "cyan"
            snp_table.add_row(
                Text(f"bp {snp.position}", style="bright_cyan"),
                Text(f"{snp.ref_base} -> {snp.query_base}", style="bold white on red"),
                Text(snp.substitution_class, style=cls_style),
                f"{snp.pam_distance} bp" if snp.pam_distance >= 0 else "N/A",
                Text(f"{snp.severity_score:.2f} / 100", style=sev_style)
            )

        self.query_one(".status_bar", Static).update(
            Text(f"INSPECTING {rec.record_id} ({rec.locus_tag}) // {rec.mismatch_count} RED MUTATIONS HIGHLIGHTED // KEYS: [N/P] NAVIGATE  [W] WINDOW  [E] EXPORT", style="bold bright_green")
        )

    def _update_runtime_panel(self) -> None:
        mem = psutil.virtual_memory()
        tot_snps = sum(r.mismatch_count for r in self.records)
        mean_id = sum(r.identity_pct for r in self.records) / max(1, len(self.records))
        peak_sev = max([r.peak_severity for r in self.records], default=0.0)
        ti_cnt = sum(1 for r in self.records for s in r.snps if s.substitution_class == "TRANSITION")
        tv_cnt = tot_snps - ti_cnt

        panel_txt = Text()
        panel_txt.append(f"BioPython Core : {'ACTIVE' if BIOPYTHON_ACTIVE else 'FALLBACK'}\n", style="bold green")
        panel_txt.append(f"Alignments     : {len(self.records)} Loaded\n", style="cyan")
        panel_txt.append(f"Total Red SNPs : {tot_snps} ({ti_cnt} Ti / {tv_cnt} Tv)\n", style="bold red")
        panel_txt.append(f"Mean Identity  : {mean_id:.2f}%\n", style="green")
        panel_txt.append(f"Peak Severity  : {peak_sev:.2f} / 100\n", style="bold yellow")
        panel_txt.append(f"View Window    : {self.window_bp} bp\n", style="magenta")
        panel_txt.append(f"RAM Free       : {mem.available / (1024 ** 3):.2f} GB ({platform.system().upper()})", style="white")
        self.query_one(".runtime_box", Static).update(panel_txt)

    def on_data_table_row_highlighted(self, event: DataTable.RowHighlighted) -> None:
        if event.data_table.has_class("alignment_table"):
            self._display_record(event.cursor_row)

    def on_data_table_row_selected(self, event: DataTable.RowSelected) -> None:
        if event.data_table.has_class("alignment_table"):
            self._display_record(event.cursor_row)

    def action_next_alignment(self) -> None:
        if not self.records:
            return
        nxt = min(len(self.records) - 1, self.current_index + 1)
        self.query_one(".alignment_table", DataTable).move_cursor(row=nxt)
        self._display_record(nxt)

    def action_prev_alignment(self) -> None:
        if not self.records:
            return
        prv = max(0, self.current_index - 1)
        self.query_one(".alignment_table", DataTable).move_cursor(row=prv)
        self._display_record(prv)

    def action_toggle_window(self) -> None:
        self.window_bp = 48 if self.window_bp == 96 else 96
        self._display_record(self.current_index)
        self._update_runtime_panel()

    def action_regenerate_batch(self) -> None:
        self._load_new_batch()
        self.query_one(".status_bar", Static).update(Text("GENERATED FRESH GENOMIC ALIGNMENT BATCH", style="bold cyan"))

    def action_export_audit(self) -> None:
        if not self.records:
            return
        tot_snps = sum(r.mismatch_count for r in self.records)
        mean_id = sum(r.identity_pct for r in self.records) / len(self.records)
        peak_sev = max(r.peak_severity for r in self.records)
        digest = hashlib.sha256(f"{self.session_id}_{tot_snps}_{mean_id:.2f}_{peak_sev:.2f}".encode("utf-8")).hexdigest()
        manifest = VisualizerAuditManifest(
            session_id=self.session_id,
            timestamp=datetime.now().isoformat(),
            hostname=socket.gethostname(),
            biopython_active=BIOPYTHON_ACTIVE,
            total_alignments=len(self.records),
            total_snps_highlighted=tot_snps,
            mean_identity_pct=round(mean_id, 2),
            peak_severity_score=round(peak_sev, 2),
            cryptographic_digest=digest,
            alignment_records=self.records
        )
        saved_path = self.vault.save(manifest)
        self.query_one(".status_bar", Static).update(Text(f"AUDIT EXPORTED: {saved_path}", style="bold bright_green"))

if __name__ == "__main__":
    app = GeneWeaverMismatchTUI(batch_size=20)
    app.run()