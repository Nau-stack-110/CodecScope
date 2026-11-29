"""Orchestration de l’analyse d’un fichier."""
from __future__ import annotations
import streamlit as st
import bz2
import hashlib
import io
import json
import lzma
import math
import os
import re
import shutil
import subprocess
import tempfile
import time
import zipfile
from dataclasses import dataclass, field
from functools import lru_cache
from typing import Any, Callable, Dict, Iterable, List, Optional, Sequence, Tuple
import numpy as np
from .config import *
from .models import *
from .utils import *
from .metrics import *
from .lossless import *
from .image import *
from .audio import *
from .video import *

# ===== SECTION: ANALYSIS =====
def pick_best_overall(results: Sequence[PipelineResult], target: float, min_ssim: float) -> Optional[PipelineResult]:
    valid = [r for r in results if r.success]
    if not valid:
        return None

    def audio_ok(r: PipelineResult) -> bool:
        a = r.extra.get("audio_ssim")
        return a is None or a >= min_ssim

    strict = [r for r in valid if (r.kind == "lossless" or r.ssim >= min_ssim) and audio_ok(r)]
    if strict:
        hit = [r for r in strict if r.reduction_pct >= target * 100]
        pool = hit or strict
        pool.sort(
            key=lambda r: (
                r.reduction_pct, r.ssim,
                0 if "fallback" in r.label.lower() else 1,
                -r.duration_ms,
            ),
            reverse=True,
        )
        return pool[0]

    # Aucun pipeline ne respecte la contrainte : on privilégie la meilleure qualité.
    valid.sort(key=lambda r: (min(r.ssim, r.extra.get("audio_ssim", r.ssim)), r.reduction_pct), reverse=True)
    return valid[0]


def build_technique_status(
    results: Sequence[PipelineResult],
    track_results: Dict[str, List[PipelineResult]],
    media: MediaInfo,
    target: float,
    min_ssim: float,
) -> List[Dict[str, Any]]:
    all_results: List[PipelineResult] = list(results)
    for lst in track_results.values():
        all_results.extend(lst)

    statuses: List[Dict[str, Any]] = []
    for tech in TECHNIQUES:
        tid = tech["id"]
        applicable = media.kind in tech["targets"]
        reason = ""
        if media.kind == "video" and tid in AUDIO_IDS and not media.has_audio:
            applicable = False
            reason = "Pas de piste audio dans la vidéo"
        available, engine = technique_available(tid)
        best: Optional[PipelineResult] = None
        if applicable:
            candidates = [r for r in all_results if r.success and tid in r.techniques]
            singles = [r for r in candidates if r.techniques == [tid]]
            pool = singles or candidates
            if pool:
                best = pick_best_variant(pool, target, min_ssim)
        if not applicable:
            status = "—"
            detail = reason or f"Réservé aux fichiers de type {', '.join(tech['targets'])}"
        elif not available:
            status = "INDISPO"
            detail = engine
        elif best:
            status = "OK"
            detail = f"{engine} · Meilleur : {best.reduction_pct:.1f}% · SSIM {best.ssim:.4f}"
        else:
            status = "PARTIEL"
            detail = "Non testé (coût/taille) ou échec"
        statuses.append({
            "id": tid, "name": tech["name"], "family": tech["family"],
            "kind": best.kind if best else tech["kind"],
            "icon": tech["icon"], "applicable": applicable, "available": available,
            "engine": engine, "tested": best is not None, "best": best,
            "status": status, "detail": detail,
        })
    return statuses


@st.cache_data(show_spinner=False, max_entries=2, ttl=3600)
def analyze_file(
    data: bytes,
    filename: str,
    target: float,
    min_ssim: float,
    mode: str,
    _progress: Optional[ProgressTracker] = None,
) -> AnalysisReport:
    t_start = time.perf_counter()
    reset_image_metric_cache()
    progress = _progress or ProgressTracker()
    progress.update(0.005, "Détection", f"Signature du fichier {filename}…")
    kind = detect_type(filename, data)
    progress.kind = kind
    progress.update(0.025, "Métadonnées", "Lecture des caractéristiques du média…")
    info = get_media_info(filename, data, kind)
    kind = info.kind
    progress.kind = kind
    progress.update(0.04, "Métadonnées", f"Type détecté : {kind}")
    notes: List[str] = []
    track_results: Dict[str, List[PipelineResult]] = {}
    results: List[PipelineResult] = []
    original_preview = b""
    original_preview_mime = ""
    extra: Dict[str, Any] = {}
    analyzed_size = len(data)

    try:
        if kind == "image":
            results, image_notes, original_preview = build_image_results(
                data, info, target, min_ssim, mode,
                progress=progress,
            )
            track_results["image"] = results
            original_preview_mime = "image/png"
            notes.extend(image_notes)
        elif kind == "audio":
            results = build_audio_results(
                data, info, target, min_ssim, mode,
                progress=progress,
            )
            track_results["audio"] = results
            if len(data) > AUDIO_LOSSLESS_MAX_MB * 1024 * 1024 or info.duration > AUDIO_LOSSLESS_MAX_SECONDS:
                notes.append(
                    f"Codecs sans perte ignorés sur cet audio de {format_size(len(data))} "
                    f"({info.duration:.0f} s) pour garder l'analyse rapide ; "
                    "les codecs avec perte couvrent toute la durée."
                )
            if info.duration > AUDIO_VERY_LONG_THRESHOLD_SECONDS or len(data) > AUDIO_VERY_LONG_THRESHOLD_MB * 1024 * 1024:
                notes.append(
                    f"Audio très long ({info.duration:.0f} s) : compression sur la durée complète ; "
                    f"métriques sur {AUDIO_METRIC_SEGMENTS} extraits de {AUDIO_METRIC_SEGMENT_SECONDS:g} s ; "
                    "un seul débit représentatif par codec pour rester fluide."
                )
            elif info.duration > AUDIO_LONG_THRESHOLD_SECONDS:
                notes.append(
                    f"Audio long ({info.duration:.0f} s) : compression sur la durée complète ; "
                    f"métriques calculées sur {AUDIO_METRIC_SEGMENTS} extraits de "
                    f"{AUDIO_METRIC_SEGMENT_SECONDS:g} s répartis sur toute la durée, "
                    "et moins de débits testés par codec."
                )
            else:
                notes.append("Compression et métriques calculées sur la durée complète du fichier audio.")
        elif kind == "video":
            results, tracks, video_notes, combo_matrix, analyzed_data, original_frame = build_video_results(
                data, info, target, min_ssim, mode,
                progress=progress,
            )
            track_results = tracks
            notes.extend(video_notes)
            extra["combo_matrix"] = combo_matrix
            analyzed_size = len(analyzed_data)
            extra["analyzed_size"] = analyzed_size
            original_preview = original_frame
            original_preview_mime = "image/png"
        elif kind == "text":
            progress.update(0.05, "Compression", "Codecs sans perte et combinaisons…")
            results = build_lossless_results(
                data, target, min_ssim, mode, include_combos=True, prefix="txt_",
                progress=(lambda local, detail="": progress.update(0.05 + 0.90 * local, "Compression", detail)),
            )
            track_results["text"] = results
            if len(data) > 6 * 1024 * 1024:
                notes.append("Fichier texte volumineux : combinaisons multi-étages ignorées, codecs simples testés.")
        else:
            progress.update(0.05, "Compression", "Codecs sans perte et combinaisons…")
            results = build_lossless_results(
                data, target, min_ssim, mode, include_combos=True, prefix="bin_",
                progress=(lambda local, detail="": progress.update(0.05 + 0.90 * local, "Compression", detail)),
            )
            track_results["binary"] = results
    except Exception as exc:
        notes.append(f"Erreur pendant l'analyse : {exc}")
        results = [make_failure_result("error", "Analyse impossible", [], "Erreur", "lossy", len(data), str(exc))]

    progress.update(0.96, "Vérification", "Sélection du meilleur pipeline…")
    best = pick_best_overall(results, target, min_ssim)
    if best is None and results:
        best = results[0]

    # Aperçu vidéo : petit MP4 H.264/AAC pour la lecture navigateur.
    if kind == "video" and best and best.success:
        progress.update(0.97, "Finalisation", "Aperçu vidéo pour le navigateur…")
        attach_video_preview(best)

    if kind == "image" and best and best.success and not best.preview_bytes:
        attach_image_preview(best)

    if best is not None:
        if not best.target_hit:
            notes.append(f"Objectif de réduction {target * 100:.0f}% non atteint par le meilleur pipeline ({best.reduction_pct:.1f}%).")
        if best.kind != "lossless" and not best.ssim_ok:
            notes.append(f"SSIM du meilleur pipeline ({best.ssim:.4f}) sous le seuil {min_ssim:.3f}.")
        if best.extra.get("audio_ssim") is not None and best.extra["audio_ssim"] < min_ssim:
            notes.append(f"SSIM audio ({best.extra['audio_ssim']:.4f}) sous le seuil {min_ssim:.3f}.")

    progress.update(0.99, "Finalisation", "Classement des techniques…")
    statuses = build_technique_status(results, track_results, info, target, min_ssim)
    elapsed = time.perf_counter() - t_start
    progress.update(1.0, "Finalisation", f"Terminé en {elapsed:.1f} s")
    return AnalysisReport(
        filename=filename,
        media=info,
        original_size=len(data),
        analyzed_size=analyzed_size,
        results=results,
        best=best,
        target=target,
        min_ssim=min_ssim,
        mode=mode,
        elapsed_s=elapsed,
        notes=notes,
        track_results=track_results,
        techniques=statuses,
        original_preview=original_preview,
        original_preview_mime=original_preview_mime,
        extra=extra,
    )

