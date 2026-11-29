"""Sondes, encodeurs et pipelines vidéo."""
from __future__ import annotations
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

# ===== SECTION: VIDEO =====
VIDEO_CODEC_SPECS: Dict[str, Dict[str, Any]] = {
    "vp9": {"name": "VP9", "codec": "libvpx-vp9", "ext": ".webm", "mime": "video/webm"},
    "h265": {"name": "H.265 / HEVC", "codec": "libx265", "ext": ".mkv", "mime": "video/x-matroska"},
    "vp8": {"name": "VP8", "codec": "libvpx", "ext": ".webm", "mime": "video/webm"},
}


VIDEO_CRF_RANGE: Dict[str, Tuple[int, int]] = {
    "vp9": (24, 50),
    "h265": (22, 44),
    "vp8": (26, 44),   # VP8 : « CRF » virtuel converti en débit (voir vp8_bitrate_kbps)
}


def video_scale_options(mode: str, info: MediaInfo) -> List[Optional[int]]:
    """Résolutions testées. Les métriques sont mesurées à <= 640 px de large,
    un passage en 720p/480p coûte donc peu de SSIM mais réduit beaucoup le débit."""
    h = info.height or 0
    opts: List[Optional[int]] = [None]
    if mode == "Rapide":
        return opts
    if h > 720:
        opts.append(720)
    if mode == "Maximum" and h > 480:
        opts.append(480)
    elif mode != "Maximum" and h <= 720 and h > 480:
        opts.append(480)
    return opts


def video_search_steps(mode: str) -> int:
    # La sonde porte sur un court échantillon : 3 pas suffisent en Équilibré.
    return {"Rapide": 2, "Maximum": 5}.get(mode, 3)


def video_finalist_limit(mode: str, duration: float) -> int:
    """Nombre de codecs vidéo encodés en entier.

    La sonde estime déjà chaque codec. Encoder en entier les 3 codecs (puis
    leurs corrections) est le poste le plus coûteux sur une vidéo longue ;
    on limite donc aux meilleurs, tout en gardant les 3 en mode Maximum.
    """
    if mode == "Maximum":
        return 3
    if mode == "Rapide":
        return 1
    # Les sondeurs donnent déjà un classement fiable : deux encodages complets
    # suffisent en Équilibré, le troisième reste une estimation de sonde.
    return 2


def build_video_probe_sample(
    input_path: str,
    segments: Sequence[Tuple[float, float]],
    temp_dir: str,
    timeout: int = 240,
) -> Tuple[Optional[str], float]:
    """Assemble les extraits de sonde en UN seul fichier (copie de flux).

    Au lieu d'encoder N extraits séparément pour chaque essai de CRF, on encode
    une seule fois ce petit échantillon : beaucoup moins de processus FFmpeg,
    donc une recherche beaucoup plus rapide. Les métriques comparent ensuite
    l'échantillon à sa version compressée.

    ``-frames:v`` (et non ``-t``) limite précisément le nombre d'images : avec
    ``-ss`` + copie de flux, ``-t`` inclut le pré-roll jusqu'au keyframe et
    produirait des extraits bien plus longs que demandé (donc une sonde lente).
    """
    if not FFMPEG or len(segments) <= 1 or not all(length > 0 for _, length in segments):
        return None, 0.0
    fps = max(1, video_frame_step(input_path))
    parts: List[str] = []
    try:
        for i, (start, length) in enumerate(segments):
            part = os.path.join(temp_dir, f"probe_part_{i}.mkv")
            frames = max(1, int(round(length * fps)))
            cmd = [
                FFMPEG, "-y", "-v", "error", "-nostdin",
                "-ss", f"{start:.3f}", "-i", input_path,
                "-map", "0:v:0", "-an", "-c", "copy", "-frames:v", str(frames),
                "-avoid_negative_ts", "make_zero", "-f", "matroska", part,
            ]
            p = run_cmd(cmd, timeout=timeout)
            if p.returncode != 0 or not os.path.exists(part) or os.path.getsize(part) == 0:
                return None, 0.0
            parts.append(part)
        list_path = os.path.join(temp_dir, "probe_list.txt")
        with open(list_path, "w", encoding="utf-8") as fh:
            for part in parts:
                escaped = part.replace("'", "'\\''")
                fh.write(f"file '{escaped}'\n")
        sample_path = os.path.join(temp_dir, "probe_sample.mkv")
        cmd = [
            FFMPEG, "-y", "-v", "error", "-nostdin",
            "-f", "concat", "-safe", "0", "-i", list_path,
            "-map", "0:v:0", "-an", "-c", "copy", "-f", "matroska", sample_path,
        ]
        p = run_cmd(cmd, timeout=timeout)
        if p.returncode != 0 or not os.path.exists(sample_path) or os.path.getsize(sample_path) == 0:
            return None, 0.0
        meta = ffprobe_json(sample_path)
        sample_duration = float((meta.get("format") or {}).get("duration") or 0.0)
        if sample_duration <= 0:
            return None, 0.0
        return sample_path, sample_duration
    except Exception:
        return None, 0.0


def video_search_effort(tid: str) -> Dict[str, Any]:
    """Réglages RAPIDES pour la recherche du CRF : seule la tendance qualité/taille compte.
    L'encodage final, lui, utilise video_effort() (plus lent = meilleure compression)."""
    if tid == "h265":
        return {"preset": "ultrafast"}
    return {"deadline": "realtime", "cpu_used": 8}


def video_effort(tid: str, duration: float, width: int, height: int) -> Dict[str, Any]:
    """Vitesse d'encodage adaptée à la charge (durée × nombre de pixels).
    Court = réglages lents (meilleure compression) ; très long = réglages rapides."""
    workload = max(1.0, duration) * (max(1, width * height) / (1280.0 * 720.0))  # ≈ secondes équivalent 720p
    if tid == "h265":
        if workload <= 60:
            preset = "fast"
        elif workload <= 300:
            preset = "veryfast"
        elif workload <= 1500:
            preset = "superfast"
        else:
            preset = "ultrafast"
        return {"preset": preset, "workload": workload}
    if workload <= 150:
        cpu, deadline = 4, "good"
    elif workload <= 600:
        cpu, deadline = 5, "good"
    elif workload <= 2400:
        cpu, deadline = 6, "realtime"
    else:
        cpu, deadline = 8, "realtime"
    return {"cpu_used": cpu, "deadline": deadline, "workload": workload}


def video_encode_timeout(effort: Dict[str, Any]) -> int:
    return int(max(900, min(6 * 3600, effort.get("workload", 60.0) * 4)))


def vp8_bitrate_kbps(crf: int, width: int, height: int, scale_height: Optional[int] = None, fps: float = 25.0) -> int:
    """VP8 est piloté par débit dans cette build FFmpeg : on mappe un « CRF » continu vers un débit cible."""
    h = scale_height or height or 360
    w = int(round((width or 640) * h / max(1, height))) if scale_height and height else (width or 640)
    bpp = 0.20 * math.exp(-0.0805 * (crf - 22))  # 22 → 0.20 bit/px … 42 → 0.04 bit/px
    return max(120, int(w * h * max(1.0, min(60.0, fps)) * bpp / 1000))


def encode_video_only(
    input_path: str,
    output_path: str,
    tid: str,
    crf: int,
    scale_height: Optional[int] = None,
    bitrate_kbps: Optional[int] = None,
    start: Optional[float] = None,
    length: Optional[float] = None,
    effort: Optional[Dict[str, Any]] = None,
    fps: float = 25.0,
    timeout: int = 900,
    threads: Optional[int] = None,
) -> bytes:
    if not FFMPEG:
        raise RuntimeError("ffmpeg absent")
    spec = VIDEO_CODEC_SPECS[tid]
    effort = effort or {}
    pre: List[str] = []
    if start is not None and start > 0:
        pre += ["-ss", f"{start:.3f}"]
    if length is not None and length > 0:
        pre += ["-t", f"{length:.3f}"]
    gop = max(24, int(round(fps * 10)))
    cmd = [FFMPEG, "-y", "-v", "error", "-nostdin", *pre, "-i", input_path, "-map", "0:v:0", "-an",
           "-c:v", spec["codec"], "-threads", str(threads if threads is not None else 0)]
    if tid == "vp9":
        cmd += ["-crf", str(crf), "-b:v", "0", "-row-mt", "1", "-tile-columns", "2",
                "-deadline", str(effort.get("deadline", "good")), "-cpu-used", str(effort.get("cpu_used", 5)),
                "-pix_fmt", "yuv420p", "-g", str(gop)]
    elif tid == "vp8":
        br = bitrate_kbps or 500
        cmd += ["-b:v", f"{br}k", "-deadline", str(effort.get("deadline", "good")),
                "-cpu-used", str(effort.get("cpu_used", 5)), "-pix_fmt", "yuv420p", "-g", str(gop)]
    else:
        cmd += ["-crf", str(crf), "-preset", str(effort.get("preset", "veryfast")), "-pix_fmt", "yuv420p",
                "-tag:v", "hvc1", "-x265-params", f"log-level=error:keyint={gop}"]
    if scale_height:
        cmd += ["-vf", f"scale=-2:{scale_height}:flags=lanczos"]
    cmd += ["-f", "matroska" if tid == "h265" else "webm", output_path]
    p = run_cmd(cmd, timeout=timeout)
    if p.returncode != 0:
        raise RuntimeError((p.stderr or p.stdout).decode("utf-8", "ignore")[:260] or f"échec {spec['name']}")
    with open(output_path, "rb") as fh:
        return fh.read()


def encode_video_tracked(
    input_path: str,
    output_path: str,
    tid: str,
    crf: int,
    scale_height: Optional[int],
    bitrate_kbps: Optional[int],
    start: Optional[float],
    length: Optional[float],
    effort: Dict[str, Any],
    fps: float,
    timeout: int,
    progress: Optional[ProgressTracker] = None,
    interval: Tuple[float, float] = (0.0, 1.0),
    expected_size: int = 0,
    threads: Optional[int] = None,
) -> bytes:
    """Encode avec barre de progression vivante (taille du fichier qui grossit).

    Un encodage long bloquait sinon la barre pendant toute la durée du FFmpeg.
    On lance l'encodage dans un thread et on suit la croissance du fichier pour
    faire avancer l'intervalle de progression qui lui est réservé.
    """
    args = (input_path, output_path, tid, crf, scale_height, bitrate_kbps, start, length, effort, fps, timeout, threads)
    if progress is None:
        return encode_video_only(*args)
    lo_f, hi_f = interval
    span = max(0.0, hi_f - lo_f)
    box: Dict[str, Any] = {}

    def worker() -> None:
        try:
            box["data"] = encode_video_only(*args)
        except Exception as exc:
            box["error"] = exc

    thread = threading.Thread(target=worker, daemon=True)
    thread.start()
    ref = max(1, expected_size)
    # Plancher temporel : même si l'estimation de taille est fausse, la barre
    # continue d'avancer pendant l'encodage au lieu de rester figée.
    expected_seconds = max(30.0, ref / 30000.0)
    t0 = time.perf_counter()
    while thread.is_alive():
        thread.join(timeout=0.6)
        try:
            written = os.path.getsize(output_path) if os.path.exists(output_path) else 0
        except OSError:
            written = 0
        frac = min(0.94, max(written / ref, (time.perf_counter() - t0) / expected_seconds))
        progress.update(lo_f + span * frac, "Encodage complet", "Écriture du flux vidéo…")
    if "error" in box:
        raise box["error"]
    progress.update(hi_f, "Encodage complet", "Flux vidéo écrit")
    return box["data"]


def extract_audio_track(input_path: str, temp_dir: str, timeout: int = 900) -> Optional[Tuple[str, bytes]]:
    if not FFMPEG:
        return None
    out_path = os.path.join(temp_dir, "audio_track.mka")
    cmd = [
        FFMPEG, "-y", "-v", "error", "-nostdin", "-i", input_path,
        "-vn", "-map", "0:a:0", "-c:a", "copy", "-f", "matroska", out_path,
    ]
    try:
        p = run_cmd(cmd, timeout=timeout)
        if p.returncode == 0 and os.path.exists(out_path) and os.path.getsize(out_path) > 0:
            with open(out_path, "rb") as fh:
                return out_path, fh.read()
    except Exception:
        pass
    return None


def trim_video_bytes(input_path: str, max_seconds: float, temp_dir: str) -> bytes:
    if not FFMPEG:
        return b""
    out_path = os.path.join(temp_dir, "sample.mkv")
    cmd = [
        FFMPEG, "-y", "-v", "error", "-nostdin", "-i", input_path,
        "-t", str(max_seconds), "-map", "0", "-c", "copy", "-avoid_negative_ts", "make_zero",
        "-f", "matroska", out_path,
    ]
    try:
        p = run_cmd(cmd, timeout=300)
        if p.returncode == 0 and os.path.exists(out_path) and os.path.getsize(out_path) > 0:
            with open(out_path, "rb") as fh:
                return fh.read()
    except Exception:
        pass
    return b""


def mux_video_audio(video_bytes: bytes, audio_bytes: bytes, temp_dir: str, video_tid: str, audio_tid: str) -> Tuple[bytes, str, str]:
    if not FFMPEG:
        raise RuntimeError("ffmpeg absent")
    video_path = os.path.join(temp_dir, "component_video.bin")
    audio_path = os.path.join(temp_dir, "component_audio.bin")
    with open(video_path, "wb") as fh:
        fh.write(video_bytes)
    with open(audio_path, "wb") as fh:
        fh.write(audio_bytes)

    webm_ok = video_tid in {"vp8", "vp9"} and audio_tid == "opus"
    containers = [("webm", ".webm", "video/webm")] if webm_ok else []
    containers += [("matroska", ".mkv", "video/x-matroska")]
    last_error = "muxage impossible"
    for fmt, ext, mime in containers:
        out_path = os.path.join(temp_dir, f"muxed{ext}")
        cmd = [
            FFMPEG, "-y", "-v", "error", "-nostdin", "-i", video_path, "-i", audio_path,
            "-map", "0:v:0", "-map", "1:a:0", "-c", "copy", "-shortest", "-f", fmt, out_path,
        ]
        try:
            p = run_cmd(cmd, timeout=1800)
            if p.returncode == 0 and os.path.exists(out_path) and os.path.getsize(out_path) > 0:
                with open(out_path, "rb") as fh:
                    return fh.read(), ext, mime
            last_error = (p.stderr or p.stdout).decode("utf-8", "ignore")[:220] or last_error
        except Exception as exc:
            last_error = str(exc)
    raise RuntimeError(last_error)


# ===== SECTION: VIDEO PIPELINES =====
def build_video_pipeline_results(
    input_path: str,
    info: MediaInfo,
    original_size: int,
    target: float,
    min_ssim: float,
    mode: str = "Équilibré",
    progress: Optional[ProgressTracker] = None,
) -> Tuple[List[PipelineResult], List[PipelineResult], List[PipelineResult], List[str], List[Dict[str, Any]]]:
    notes: List[str] = []
    video_tracks: List[PipelineResult] = []
    full_results: List[PipelineResult] = []
    combo_matrix: List[Dict[str, Any]] = []

    with tempfile.TemporaryDirectory() as td:
        if progress is not None:
            progress.update(0.02, "Audio", "Extraction de la piste audio…")
        audio_extracted = extract_audio_track(input_path, td, timeout=int(max(900, (info.duration or 0) * 2)))
        audio_tracks: List[PipelineResult] = []
        best_audio: Optional[PipelineResult] = None
        if audio_extracted:
            audio_path, audio_bytes = audio_extracted
            if progress is not None:
                progress.update(0.05, "Audio", f"Piste extraite ({format_size(len(audio_bytes))}) · codecs audio…")
            audio_tracks = build_audio_codec_results(
                audio_path, len(audio_bytes), target, min_ssim, mode, prefix="vid_aud_",
                progress=(lambda local, detail="": progress.update(0.05 + 0.18 * local, "Audio", detail)) if progress else None,
                video_audio=True,
            )
            best_audio = pick_best_variant([a for a in audio_tracks if a.success], target, min_ssim)
            if best_audio:
                notes.append(f"Piste audio extraite ({format_size(len(audio_bytes))}) • meilleur codec audio: {best_audio.label}.")
        else:
            notes.append("Aucune piste audio détectée : pipelines vidéo sans audio.")
        # La taille audio sera réajoutée lors du muxage : le CRF vidéo doit viser
        # l'objectif sur le FICHIER FINAL (vidéo + audio), pas sur la vidéo seule.
        audio_budget = int(best_audio.compressed_size * 1.02) + 12 * 1024 if best_audio else 0
        if progress is not None:
            progress.update(0.24, "Sonde vidéo", "Préparation de la sonde…")

        # ------------------------------------------------------------------
        # Vidéo : durée COMPLÈTE, réglages adaptés à la durée.
        #  1) sonde : bisection du CRF (et résolution) sur un court échantillon ;
        #  2) encodage complet avec les meilleurs réglages ;
        #  3) vérification SSIM sur des images réparties sur toute la durée,
        #     puis correction du CRF si la perte réelle dépasse la sonde.
        # ------------------------------------------------------------------
        duration = float(info.duration or 0.0)
        fps = float(video_frame_step(input_path))
        probe_bank = VideoFrameBank(input_path, info.width, info.height, duration, phase=0.25)
        verify_bank = probe_bank if probe_bank.whole else VideoFrameBank(input_path, info.width, info.height, duration, phase=0.6)

        # Sonde mutualisée : les extraits sont assemblés UNE fois puis encodés
        # d'un seul bloc à chaque essai. Même une vidéo courte passe par un
        # échantillon : sinon la recherche re-encode 20+ fois la vidéo entière.
        probe_source = input_path
        probe_duration = duration
        probe_compare_bank = probe_bank
        probe_is_whole = probe_bank.whole
        probe_segments = probe_bank.segments
        if probe_is_whole and duration > VIDEO_SHORT_PROBE_MIN_SECONDS:
            seg = min(VIDEO_SHORT_PROBE_SEG_SECONDS, duration / (VIDEO_SHORT_PROBE_SEGMENTS + 1))
            starts = [0.08, 0.55, 0.80][:VIDEO_SHORT_PROBE_SEGMENTS]
            probe_segments = [(round(duration * s, 3), round(seg, 3)) for s in starts]
        if probe_segments != [(0.0, 0.0)]:
            sample_path, sample_duration = build_video_probe_sample(input_path, probe_segments, td)
            if sample_path and sample_duration > 0:
                probe_source = sample_path
                probe_duration = sample_duration
                probe_compare_bank = VideoFrameBank(sample_path, info.width, info.height, sample_duration, phase=0.0)
                probe_is_whole = False
                notes.append(
                    f"Sonde mutualisée : {len(probe_segments)} extraits assemblés en un échantillon de "
                    f"{sample_duration:.0f} s (un seul encodage par essai, recherche plus rapide)."
                )

        margin = 0.0 if probe_is_whole else VIDEO_SSIM_SAFETY_MARGIN
        thr = min(0.9999, min_ssim + margin)
        # En mode Maximum, l'encodage final est plus lent et donc plus efficace
        # que la sonde : on garde une marge sur la taille estimée.
        size_factor = 1.0 if mode != "Maximum" else 1.25
        scales = video_scale_options(mode, info)
        steps = video_search_steps(mode)
        # Assez d'essais pour (a) pousser le CRF si la cible n'est pas atteinte
        # et (b) revenir en arrière si le SSIM chute sous le seuil.
        max_retries = 2 if duration <= 600 else 1
        finalist_limit = video_finalist_limit(mode, duration)
        if progress is not None:
            progress.update(0.27, "Sonde vidéo", f"{len(VIDEO_IDS)} codecs en parallèle · échantillon {probe_duration:.0f} s")

        if probe_is_whole:
            notes.append(
                f"Vidéo de {duration:.0f} s : encodée et mesurée en entier à chaque essai "
                f"({verify_bank.frames_per_seg} images comparées)."
            )
        else:
            seg_len = probe_segments[0][1]
            notes.append(
                f"Vidéo de {duration:.0f} s : compression sur la durée COMPLÈTE. Réglages (CRF / résolution) "
                f"choisis sur {len(probe_segments)} extraits de {seg_len:.0f} s répartis sur toute la vidéo, "
                f"puis vérifiés sur la vidéo entière ({verify_bank.frames_per_seg * len(verify_bank.segments)} images "
                f"réparties) et corrigés si besoin."
            )

        def probe_codec(
            tid: str, threads: int, report: Optional[ProgressTracker] = None,
        ) -> Tuple[Optional[PipelineResult], str]:
            spec = VIDEO_CODEC_SPECS[tid]
            _, engine = technique_available(tid)
            effort = video_search_effort(tid)
            timeout = video_encode_timeout(video_effort(tid, duration, info.width, info.height))
            lo, hi = VIDEO_CRF_RANGE[tid]
            cache: Dict[Tuple[int, Optional[int]], Optional[PipelineResult]] = {}
            codec_idx = VIDEO_IDS.index(tid)
            probe_base = 0.28 + 0.24 * codec_idx / max(1, len(VIDEO_IDS))
            probe_span = 0.24 / max(1, len(VIDEO_IDS))

            def evaluate(crf: int, scale: Optional[int]) -> Optional[PipelineResult]:
                key = (crf, scale)
                if key in cache:
                    return cache[key]
                if report is not None:
                    scale_label = "original" if not scale else f"{scale}p"
                    report.update(
                        min(0.52, probe_base + probe_span * (len(cache) + 0.2) / max(1, steps)),
                        "Sonde vidéo", f"{spec['name']} · {scale_label} · CRF {crf}",
                    )
                t0 = time.perf_counter()
                total_bytes = 0
                coll: List[Dict[str, float]] = []
                kept = b""
                br = vp8_bitrate_kbps(crf, info.width, info.height, scale, fps) if tid == "vp8" else None
                try:
                    if probe_compare_bank is not probe_bank:
                        # Échantillon mutualisé : UN encodage pour tous les extraits.
                        out_path = os.path.join(td, f"probe_{tid}_{crf}_{scale or 'orig'}_sample{spec['ext']}")
                        enc = encode_video_only(
                            probe_source, out_path, tid, crf, scale, br,
                            None, None, effort, fps, timeout, threads=threads,
                        )
                        total_bytes = len(enc)
                        for seg in probe_compare_bank.segments:
                            m = probe_compare_bank.compare(out_path, seg, comp_is_segment=False)
                            if m:
                                coll.extend(m)
                        try:
                            os.remove(out_path)
                        except OSError:
                            pass
                    else:
                        for k, seg in enumerate(probe_bank.segments):
                            out_path = os.path.join(td, f"probe_{tid}_{crf}_{scale or 'orig'}_{k}{spec['ext']}")
                            s, l = (seg[0], seg[1]) if seg[1] else (None, None)
                            enc = encode_video_only(input_path, out_path, tid, crf, scale, br, s, l, effort, fps, timeout, threads=threads)
                            total_bytes += len(enc)
                            if probe_is_whole:
                                kept = enc
                            m = probe_bank.compare(out_path, seg, comp_is_segment=True)
                            if m:
                                coll.extend(m)
                            try:
                                os.remove(out_path)
                            except OSError:
                                pass
                except Exception:
                    cache[key] = None
                    return None
                agg = aggregate_video_metrics(coll)
                if agg is None:
                    cache[key] = None
                    return None
                if probe_is_whole:
                    est_size = total_bytes
                elif probe_compare_bank is not probe_bank:
                    est_size = int(total_bytes * duration / max(1.0, probe_duration) * size_factor)
                else:
                    covered = sum(sg[1] for sg in probe_bank.segments)
                    est_size = int(total_bytes * duration / max(1.0, covered) * size_factor)
                reduction = (1 - est_size / max(1, original_size)) * 100
                final_reduction = (1 - (est_size + audio_budget) / max(1, original_size)) * 100
                scale_label = "original" if not scale else f"{scale}p"
                label = f"VP8 {scale_label} {br} kb/s" if tid == "vp8" else f"{spec['name']} {scale_label} CRF {crf}"
                full_duration = probe_is_whole
                r = PipelineResult(
                    pipeline_id=f"vid_{tid}_{scale or 'orig'}_{crf}", label=label, techniques=[tid],
                    family="Vidéo", kind="lossy", original_size=original_size, compressed_size=est_size,
                    reduction_pct=reduction, mse=agg["mse"], mae=agg["mae"], psnr=agg["psnr"], snr=agg["snr"],
                    ssim=agg["ssim"], duration_ms=(time.perf_counter() - t0) * 1000, output=kept,
                    output_ext=spec["ext"], output_mime=spec["mime"],
                    notes=(f"{label} • {engine} • {agg['frames']} image(s) comparée(s) • sans audio"
                           + (" • durée complète" if full_duration else " • estimation sur échantillon")),
                    success=True, target_hit=final_reduction >= target * 100, ssim_ok=agg["ssim"] >= min_ssim,
                    metrics_kind="video",
                    extra={
                        "codec": tid, "crf": crf, "scale": scale, "bitrate": br, "video_ssim": agg["ssim"],
                        "ssim_min": agg.get("ssim_min"), "frames": agg["frames"], "estimated": not full_duration,
                        "decompress_cmd": lossy_decompress_cmd("video", spec["ext"], [tid]),
                    },
                )
                cache[key] = r
                return r

            per_scale: List[PipelineResult] = []
            for scale in scales:
                low, high = lo, hi
                best_ok: Optional[PipelineResult] = None
                for _ in range(steps):
                    if low > high:
                        break
                    mid = (low + high) // 2
                    res = evaluate(mid, scale)
                    if res is None:
                        break
                    # Arrêt anticipé : l'objectif est déjà atteint avec une marge
                    # pour l'audio. Évite 2 à 3 encodages de sonde inutiles.
                    # L'objectif porte sur le fichier final (vidéo + audio).
                    final_pct = (1 - (res.compressed_size + audio_budget) / max(1, original_size)) * 100
                    if (mode != "Maximum" and final_pct >= target * 100 + VIDEO_SEARCH_EARLY_MARGIN_PCT
                            and res.ssim >= min_ssim):
                        best_ok = res
                        break
                    if res.ssim >= thr:
                        best_ok = res
                        low = mid + 1
                    else:
                        high = mid - 1
                if best_ok is None:
                    best_ok = evaluate(lo, scale)  # qualité maximale : meilleur effort
                if best_ok is not None:
                    per_scale.append(best_ok)
            chosen = pick_video_variant(per_scale, target, thr, audio_budget)
            if chosen is not None:
                chosen.extra["probe_thr"] = thr
            if report is not None:
                report.update(min(0.52, probe_base + probe_span), "Sonde vidéo", f"{spec['name']} · sonde terminée")
            return chosen, engine

        def finalize(
            tid: str, cand: PipelineResult, engine: str,
            threads: int = VIDEO_JOB_THREADS, track: bool = True,
        ) -> PipelineResult:
            """Encodage complet + vérification sur toute la durée + correction du CRF."""
            p = progress if track else None
            spec = VIDEO_CODEC_SPECS[tid]
            codec_idx = VIDEO_IDS.index(tid)
            final_base = 0.54 + 0.28 * codec_idx / max(1, len(VIDEO_IDS))
            final_span = 0.28 / max(1, len(VIDEO_IDS))
            # Vidéo courte : la sonde a déjà encodé la durée complète ; inutile
            # de refaire exactement le même encodage.
            if cand.extra.get("estimated") is False and cand.output:
                cand.extra["refine_attempts"] = 1
                cand.notes = f"{cand.notes} • encodage complet réutilisé"
                if p is not None:
                    p.update(min(0.82, final_base + final_span), "Vérification", f"{spec['name']} · durée complète déjà vérifiée")
                return cand
            # Même effort que la sonde en Rapide/Équilibré : l'estimation de
            # taille reste fiable et l'encodage final reste rapide.
            effort = (video_search_effort(tid) if mode != "Maximum"
                      else video_effort(tid, duration, info.width, info.height))
            timeout = video_encode_timeout(effort)
            lo, hi = VIDEO_CRF_RANGE[tid]
            scale = cand.extra.get("scale")
            crf = int(cand.extra.get("crf"))
            tried = set()
            attempts: List[PipelineResult] = []
            for attempt in range(max_retries + 1):
                tried.add(crf)
                if p is not None:
                    p.update(
                        min(0.82, final_base + final_span * attempt / max(1, max_retries + 1)),
                        "Encodage complet",
                        f"{spec['name']} · {'original' if not scale else f'{scale}p'} · CRF {crf} · essai {attempt + 1}/{max_retries + 1}",
                    )
                t0 = time.perf_counter()
                br = vp8_bitrate_kbps(crf, info.width, info.height, scale, fps) if tid == "vp8" else None
                out_path = os.path.join(td, f"full_{tid}_{crf}_{scale or 'orig'}{spec['ext']}")
                try:
                    enc_lo = min(0.82, final_base + final_span * attempt / max(1, max_retries + 1))
                    enc_hi = min(0.82, final_base + final_span * (attempt + 0.55) / max(1, max_retries + 1))
                    enc = encode_video_tracked(
                        input_path, out_path, tid, crf, scale, br, None, None, effort, fps, timeout,
                        progress=p, interval=(enc_lo, enc_hi),
                        expected_size=int(cand.compressed_size) or 0, threads=threads,
                    )
                except Exception as exc:
                    cand.notes = f"{cand.notes} • encodage complet impossible: {str(exc)[:100]}"
                    break
                if p is not None:
                    p.update(
                        min(0.82, final_base + final_span * (attempt + 0.55) / max(1, max_retries + 1)),
                        "Vérification", f"{spec['name']} · contrôle SSIM sur toute la vidéo",
                    )
                coll: List[Dict[str, float]] = []
                for seg in verify_bank.segments:
                    m = verify_bank.compare(out_path, seg, comp_is_segment=False)
                    if m:
                        coll.extend(m)
                try:
                    os.remove(out_path)
                except OSError:
                    pass
                agg = aggregate_video_metrics(coll)
                if agg is None:
                    break
                reduction = (1 - len(enc) / max(1, original_size)) * 100
                # Objectif porté sur le fichier final (vidéo + audio muxés).
                final_reduction = (1 - (len(enc) + audio_budget) / max(1, original_size)) * 100
                scale_label = "original" if not scale else f"{scale}p"
                label = f"VP8 {scale_label} {br} kb/s" if tid == "vp8" else f"{spec['name']} {scale_label} CRF {crf}"
                r = PipelineResult(
                    pipeline_id=f"vid_{tid}_{scale or 'orig'}_{crf}", label=label, techniques=[tid],
                    family="Vidéo", kind="lossy", original_size=original_size, compressed_size=len(enc),
                    reduction_pct=reduction, mse=agg["mse"], mae=agg["mae"], psnr=agg["psnr"], snr=agg["snr"],
                    ssim=agg["ssim"], duration_ms=(time.perf_counter() - t0) * 1000 + cand.duration_ms,
                    output=enc, output_ext=spec["ext"], output_mime=spec["mime"],
                    notes=(f"{label} • {engine} • durée complète encodée • {agg['frames']} image(s) vérifiée(s) "
                           f"sur toute la vidéo • sans audio" + (f" • corrigé ({attempt} essai(s))" if attempt else "")),
                    success=True, target_hit=final_reduction >= target * 100, ssim_ok=agg["ssim"] >= min_ssim,
                    metrics_kind="video",
                    extra={
                        "codec": tid, "crf": crf, "scale": scale, "bitrate": br, "video_ssim": agg["ssim"],
                        "ssim_min": agg.get("ssim_min"), "frames": agg["frames"], "estimated": False,
                        "refine_attempts": attempt + 1,
                        "decompress_cmd": lossy_decompress_cmd("video", spec["ext"], [tid]),
                    },
                )
                attempts.append(r)
                if agg["ssim"] >= min_ssim:
                    slack = agg["ssim"] - min_ssim
                    if final_reduction >= target * 100 or slack < 0.004:
                        break
                    # Encore de la marge SSIM et cible non atteinte : compresser plus.
                    nxt = min(hi, crf + (2 if slack > 0.012 else 1))
                else:
                    gap = min_ssim - agg["ssim"]
                    nxt = max(lo, crf - max(1, int(math.ceil(gap / 0.004))))  # pas assez bon : on baisse le CRF
                if nxt == crf or nxt in tried or attempt == max_retries:
                    break
                crf = nxt
            best_final = pick_video_variant(attempts, target, min_ssim, audio_budget)
            if best_final is not None:
                return best_final
            cand.success = False
            cand.notes = f"{cand.notes} • vérification complète impossible"
            return cand

        # Sonde des codecs indépendants en parallèle borné (2-3 workers).
        # Les mises à jour de progression sont faites ici, dans le fil principal.
        available_ids = [t for t in VIDEO_IDS if technique_available(t)[0]]

        def probe_task(tid: str) -> Tuple[str, Tuple[Optional[PipelineResult], str]]:
            return tid, probe_codec(tid, VIDEO_PROBE_THREADS)

        def probe_done(i: int, value: Tuple[str, Tuple[Optional[PipelineResult], str]]) -> None:
            if progress is not None:
                tid = value[0]
                progress.update(
                    0.28 + 0.24 * (i + 1) / max(1, len(available_ids)),
                    "Sonde vidéo", f"{VIDEO_CODEC_SPECS[tid]['name']} · sonde terminée",
                )

        probe_pairs = parallel_results(
            [lambda t=t: probe_task(t) for t in available_ids],
            VIDEO_PROBE_WORKERS, on_done=probe_done,
        )
        probes: Dict[str, Tuple[Optional[PipelineResult], str]] = {tid: pair for tid, pair in probe_pairs}
        if progress is not None:
            progress.update(0.54, "Encodage complet", "Sélection des meilleurs codecs d'après la sonde")

        # Limite le nombre d'encodages complets : c'est le poste le plus coûteux.
        def final_pct(cand: PipelineResult) -> float:
            return (1 - (cand.compressed_size + audio_budget) / max(1, original_size)) * 100

        finalists = [t for t, (c, _) in probes.items() if c is not None]
        if len(finalists) > finalist_limit:
            finalists.sort(key=lambda t: (probes[t][0].ssim >= thr, final_pct(probes[t][0])), reverse=True)
            skipped = finalists[finalist_limit:]
            finalists = finalists[:finalist_limit]
            if skipped:
                notes.append(
                    f"Encodage complet limité aux {finalist_limit} meilleur(s) codec(s) d'après la sonde ("
                    + ", ".join(VIDEO_CODEC_SPECS[t]["name"] for t in finalists)
                    + ") pour rester rapide ; les autres restent estimés."
                )
        else:
            skipped = []

        # Finalisation en parallèle borné : chaque codec encode la vidéo entière.
        final_inputs = [(t, probes[t][0], probes[t][1]) for t in finalists]

        def final_task(item: Tuple[str, PipelineResult, str]) -> Tuple[str, PipelineResult]:
            tid, cand, eng = item
            return tid, finalize(tid, cand, eng, VIDEO_JOB_THREADS, track=False)

        def final_done(i: int, value: Tuple[str, PipelineResult]) -> None:
            if progress is not None:
                tid, result = value
                progress.update(
                    0.54 + 0.28 * (i + 1) / max(1, len(final_inputs)),
                    "Encodage complet",
                    f"{VIDEO_CODEC_SPECS[tid]['name']} · {result.reduction_pct:.1f}% · SSIM {result.ssim:.4f}",
                )

        final_pairs = parallel_results(
            [lambda item=item: final_task(item) for item in final_inputs],
            VIDEO_FINAL_WORKERS, on_done=final_done,
        )
        finals: Dict[str, PipelineResult] = {tid: result for tid, result in final_pairs}
        if progress is not None:
            progress.update(0.83, "Finalisation", "Assemblage vidéo + audio…")

        goal_reached = False
        for tid in VIDEO_IDS:
            spec = VIDEO_CODEC_SPECS[tid]
            available, engine = technique_available(tid)
            if not available:
                video_tracks.append(make_failure_result(f"vid_{tid}", spec["name"], [tid], "Vidéo", "lossy", original_size, engine, metrics_kind="video", ext=spec["ext"], mime=spec["mime"]))
                continue
            cand, eng = probes.get(tid, (None, engine))
            if cand is None:
                video_tracks.append(make_failure_result(f"vid_{tid}", spec["name"], [tid], "Vidéo", "lossy", original_size, "Aucune variante vidéo valide", metrics_kind="video", ext=spec["ext"], mime=spec["mime"]))
            elif tid in skipped or (goal_reached and mode != "Maximum" and cand.extra.get("estimated")):
                if tid not in skipped:
                    notes.append(
                        f"Objectif déjà atteint : {spec['name']} conservé à l'état de sonde "
                        "(pas d'encodage complet) pour rester rapide."
                    )
                cand.notes = (f"{cand.notes} • non encodé en entier (objectif déjà atteint) "
                              f"• estimation sonde : {cand.reduction_pct:.1f}% • SSIM {cand.ssim:.4f}")
                cand.output = b""
                cand.extra["estimated"] = True
                video_tracks.append(cand)
            else:
                final = finals.get(tid) or finalize(tid, cand, eng, VIDEO_JOB_THREADS, track=False)
                if final.success:
                    if (1 - (final.compressed_size + audio_budget) / max(1, original_size)) * 100 >= target * 100 and final.ssim >= min_ssim:
                        goal_reached = True
                    video_tracks.append(final)
                else:
                    video_tracks.append(make_failure_result(f"vid_{tid}", spec["name"], [tid], "Vidéo", "lossy", original_size, final.notes, metrics_kind="video", ext=spec["ext"], mime=spec["mime"]))

        # Pipelines complets : meilleure variante de chaque codec vidéo + meilleur codec audio.
        for vt_index, vt in enumerate(video_tracks):
            if not vt.success or vt.extra.get("estimated"):
                continue
            if progress is not None:
                progress.update(0.83 + 0.09 * vt_index / max(1, len(video_tracks)), "Finalisation", f"Assemblage {vt.label}")
            if best_audio and best_audio.output and vt.output:
                try:
                    muxed, ext, mime = mux_video_audio(vt.output, best_audio.output, td, vt.extra.get("codec", ""), best_audio.techniques[0])
                    reduction = (1 - len(muxed) / max(1, original_size)) * 100
                    r = PipelineResult(
                        pipeline_id=f"vid_{vt.extra.get('codec')}_plus_{best_audio.techniques[0]}",
                        label=f"{vt.label} + {best_audio.label}",
                        techniques=[vt.extra.get("codec", ""), best_audio.techniques[0]],
                        family="Vidéo",
                        kind="lossy",
                        original_size=original_size,
                        compressed_size=len(muxed),
                        reduction_pct=reduction,
                        mse=vt.mse,
                        mae=vt.mae,
                        psnr=vt.psnr,
                        snr=vt.snr,
                        ssim=vt.ssim,
                        duration_ms=vt.duration_ms + best_audio.duration_ms,
                        output=muxed,
                        output_ext=ext,
                        output_mime=mime,
                        notes=f"{vt.notes} • audio: {best_audio.notes} • conteneur {ext}",
                        success=True,
                        target_hit=reduction >= target * 100,
                        ssim_ok=vt.ssim >= min_ssim and best_audio.ssim >= min_ssim,
                        metrics_kind="video",
                        extra={
                            "codec": vt.extra.get("codec"), "crf": vt.extra.get("crf"), "scale": vt.extra.get("scale"),
                            "bitrate": vt.extra.get("bitrate"),
                            "video_ssim": vt.ssim, "audio_ssim": best_audio.ssim,
                            "audio_codec": best_audio.techniques[0], "audio_bitrate": best_audio.extra.get("bitrate"),
                            "container": ext, "frames": vt.extra.get("frames", 0),
                            "decompress_cmd": lossy_decompress_cmd("video", ext, [vt.extra.get("codec", ""), best_audio.techniques[0]]),
                        },
                    )
                    full_results.append(r)
                except Exception as exc:
                    notes.append(f"Muxage {vt.label} + {best_audio.label} impossible: {str(exc)[:120]}")
            else:
                r = PipelineResult(
                    pipeline_id=f"vid_{vt.extra.get('codec')}_noaudio",
                    label=f"{vt.label} (sans audio)",
                    techniques=[vt.extra.get("codec", "")],
                    family="Vidéo",
                    kind="lossy",
                    original_size=original_size,
                    compressed_size=vt.compressed_size,
                    reduction_pct=vt.reduction_pct,
                    mse=vt.mse, mae=vt.mae, psnr=vt.psnr, snr=vt.snr, ssim=vt.ssim,
                    duration_ms=vt.duration_ms,
                    output=vt.output,
                    output_ext=vt.output_ext,
                    output_mime=vt.output_mime,
                    notes=vt.notes,
                    success=True,
                    target_hit=vt.target_hit,
                    ssim_ok=vt.ssim >= min_ssim,
                    metrics_kind="video",
                    extra=dict(vt.extra),
                )
                full_results.append(r)

        # Matrice informative : toutes les combinaisons vidéo × audio (sans stocker les 15 fichiers).
        for vt in video_tracks:
            for at in audio_tracks:
                if vt.success and at.success:
                    estimated = vt.compressed_size + at.compressed_size + 4096
                    gain = (1 - estimated / max(1, original_size)) * 100
                    combo_matrix.append({
                        "Vidéo": vt.label,
                        "Audio": at.label,
                        "Gain estimé %": round(gain, 1),
                        "SSIM vidéo": round(vt.ssim, 4),
                        "SSIM audio": round(at.ssim, 4),
                        "Vidéo OK": vt.ssim >= min_ssim,
                        "Audio OK": at.ssim >= min_ssim,
                        "Statut": "OK" if (vt.ssim >= min_ssim and at.ssim >= min_ssim) else "PARTIEL",
                    })
                elif vt.success:
                    combo_matrix.append({
                        "Vidéo": vt.label, "Audio": at.label, "Gain estimé %": None,
                        "SSIM vidéo": round(vt.ssim, 4), "SSIM audio": None,
                        "Vidéo OK": vt.ssim >= min_ssim, "Audio OK": False, "Statut": "INDISPO audio",
                    })

        if progress is not None:
            progress.update(0.94, "Finalisation", "Matrice vidéo × audio prête")

    if not full_results:
        full_results.append(make_failure_result("vid_aucun", "Aucun pipeline vidéo", [], "Vidéo", "lossy", original_size, "Aucun pipeline vidéo valide", metrics_kind="video"))
    return full_results, video_tracks, audio_tracks, notes, combo_matrix


def build_video_results(
    data: bytes,
    info: MediaInfo,
    target: float,
    min_ssim: float,
    mode: str = "Équilibré",
    progress: Optional[ProgressTracker] = None,
) -> Tuple[List[PipelineResult], Dict[str, List[PipelineResult]], List[str], List[Dict[str, Any]], bytes, bytes]:
    """Compresse la vidéo sur toute sa durée (aucun échantillon tronqué)."""
    notes: List[str] = []
    with tempfile.TemporaryDirectory() as td:
        ext = info.extension or ".mp4"
        if progress is not None:
            progress.update(0.01, "Métadonnées", "Écriture du fichier de travail…")
        original_path = write_temp(data, ext, td)
        full, video_tracks, audio_tracks, video_notes, combo_matrix = build_video_pipeline_results(
            original_path, info, len(data), target, min_ssim, mode, progress=progress,
        )
        notes.extend(video_notes)

        lossless: List[PipelineResult] = []
        if len(data) <= 20 * 1024 * 1024:
            if progress is not None:
                progress.update(0.94, "Sans perte", "Codecs génériques sur la vidéo…")
            lossless = build_lossless_results(
                data, target, min_ssim, mode, include_combos=False, prefix="vid_",
                progress=(lambda local, detail="": progress.update(0.94 + 0.04 * local, "Sans perte", detail)) if progress else None,
            )
        else:
            notes.append("Sans perte générique ignoré pour cette vidéo (> 20 Mo) afin de limiter le temps et la mémoire.")

        if progress is not None:
            progress.update(0.985, "Finalisation", "Extraction de l'image de prévisualisation…")
        # Le fichier de travail existe déjà sur disque : laisser ffmpeg lire par
        # chemin (certains MP4 ont leur index en fin de fichier et ne sont pas
        # lisibles depuis un pipe). Aucun fichier supplémentaire n'est créé.
        original_frame = first_frame_png_bytes(original_path)
        if progress is not None:
            progress.update(1.0, "Finalisation", "Vidéo prête")
        return lossless + full, {"video": video_tracks, "audio": audio_tracks}, notes, combo_matrix, data, original_frame
