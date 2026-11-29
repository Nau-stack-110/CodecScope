"""Structures de données et progression."""
from __future__ import annotations
import time
from dataclasses import dataclass, field
from typing import Any, Callable, Dict, List, Optional

# ---------------------------------------------------------------------------
# Structures de données
# ---------------------------------------------------------------------------
@dataclass
class MediaInfo:
    kind: str
    mime: str = "application/octet-stream"
    extension: str = ""
    width: int = 0
    height: int = 0
    duration: float = 0.0
    sample_rate: int = 0
    channels: int = 0
    video_codec: str = ""
    audio_codec: str = ""
    format_name: str = ""
    bit_rate: int = 0
    has_audio: bool = False
    has_video: bool = False
    pages: int = 1
    chars: int = 0
    lines: int = 0
    note: str = ""


@dataclass
class PipelineResult:
    pipeline_id: str
    label: str
    techniques: List[str]
    family: str
    kind: str  # "lossless" | "lossy"
    original_size: int
    compressed_size: int
    reduction_pct: float
    mse: float = 0.0
    mae: float = 0.0
    psnr: float = float("inf")
    snr: float = float("inf")
    ssim: float = 1.0
    duration_ms: float = 0.0
    output: bytes = b""
    output_ext: str = ".bin"
    output_mime: str = "application/octet-stream"
    preview_bytes: bytes = b""
    preview_mime: str = ""
    notes: str = ""
    success: bool = True
    lossless_verified: bool = False
    target_hit: bool = False
    ssim_ok: bool = True
    metrics_kind: str = "bytes"
    extra: Dict[str, Any] = field(default_factory=dict)


@dataclass
class AnalysisReport:
    filename: str
    media: MediaInfo
    original_size: int
    analyzed_size: int
    results: List[PipelineResult]
    best: Optional[PipelineResult]
    target: float
    min_ssim: float
    mode: str
    elapsed_s: float
    notes: List[str]
    track_results: Dict[str, List[PipelineResult]]
    techniques: List[Dict[str, Any]]
    original_preview: bytes = b""
    original_preview_mime: str = ""
    extra: Dict[str, Any] = field(default_factory=dict)


# ---------------------------------------------------------------------------
# Suivi d'avancement (utilisé par l'analyse et affiché par l'interface)
# ---------------------------------------------------------------------------
class ProgressTracker:
    """Avancement monotone avec étape et détail.

    L'analyse reçoit un tracker via un paramètre préfixé par « _ » (exclu du
    cache Streamlit) et appelle ``update()`` au fil des traitements. L'interface
    fournit un callback qui redessine la barre sans bloquer le calcul.
    """

    def __init__(self, callback: Optional[Callable[["ProgressTracker"], None]] = None):
        self.callback = callback
        self.value = 0.0
        self.stage = "Préparation"
        self.detail = ""
        self.kind = ""
        self.started = time.perf_counter()

    @property
    def elapsed(self) -> float:
        return max(0.0, time.perf_counter() - self.started)

    def update(self, fraction: float, stage: Optional[str] = None, detail: Optional[str] = None) -> None:
        try:
            self.value = max(self.value, min(1.0, float(fraction)))
        except Exception:
            pass
        if stage:
            self.stage = str(stage)
        if detail is not None:
            self.detail = str(detail)
        if self.callback is not None:
            try:
                self.callback(self)
            except Exception:
                # Une erreur d'affichage ne doit jamais interrompre la compression.
                pass

    def sub(self, start: float, end: float, stage: str) -> Callable[[float, str], None]:
        """Crée un reporter local 0..1 projeté sur l'intervalle [start, end]."""
        span = max(0.0, float(end) - float(start))

        def report(local: float, detail: str = "") -> None:
            try:
                local = max(0.0, min(1.0, float(local)))
            except Exception:
                local = 0.0
            self.update(float(start) + span * local, stage, detail)

        return report
