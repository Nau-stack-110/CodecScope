"""Pipelines audio."""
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
from .image import make_failure_result, pick_best_variant

# ===== SECTION: AUDIO =====
AUDIO_CODEC_SPECS: Dict[str, Dict[str, Any]] = {
    "opus": {
        "name": "Opus", "codec": "libopus", "ext": ".opus", "mime": "audio/ogg",
        "bitrates": [24, 32, 48, 64, 96, 128], "channels": 2, "sample_rate": 48000,
        "extra": ["-vbr", "on", "-application", "audio"],
    },
    "wma": {
        "name": "WMA", "codec": "wmav2", "ext": ".wma", "mime": "audio/x-ms-wma",
        "bitrates": [48, 64, 96, 128, 192], "channels": 2, "sample_rate": 48000,
        "extra": [],
    },
    "ac3": {
        "name": "AC-3", "codec": "ac3", "ext": ".ac3", "mime": "audio/ac3",
        "bitrates": [96, 128, 192, 256], "channels": 2, "sample_rate": 48000,
        "extra": [],
    },
    "dts": {
        "name": "DTS", "codec": "dca", "ext": ".dts", "mime": "audio/vnd.dts",
        "bitrates": [192, 384, 768], "channels": 2, "sample_rate": 48000,
        "extra": ["-strict", "-2"],
    },
    "amr": {
        "name": "AMR-NB", "codec": "amr_nb", "ext": ".amr", "mime": "audio/amr",
        "bitrates": [4.75, 7.4, 12.2], "channels": 1, "sample_rate": 8000,
        "extra": [],
    },
}
AMR_FALLBACK_SPEC: Dict[str, Any] = {
    "name": "AMR (fallback Opus NB)", "codec": "libopus", "ext": ".opus", "mime": "audio/ogg",
    "bitrates": [8, 12, 16], "channels": 1, "sample_rate": 8000,
    "extra": ["-vbr", "on", "-application", "voip"],
}


def audio_bitrates(mode: str, spec: Dict[str, Any]) -> List[float]:
    base = list(spec["bitrates"])
    if mode == "Rapide":
        if len(base) <= 2:
            return base
        return sorted(set([base[0], base[len(base) // 2], base[-1]]))
    return base


def encode_audio_ffmpeg(
    input_path: str,
    output_path: str,
    spec: Dict[str, Any],
    bitrate: float,
    channels: Optional[int] = None,
    sample_rate: Optional[int] = None,
) -> bytes:
    if not FFMPEG:
        raise RuntimeError("ffmpeg absent")
    ch = channels if channels is not None else spec.get("channels")
    sr = sample_rate if sample_rate is not None else spec.get("sample_rate")
    cmd = [
        FFMPEG, "-y", "-v", "error", "-nostdin", "-i", input_path, "-vn",
        "-map", "0:a:0", "-c:a", spec["codec"], "-b:a", f"{bitrate:g}k",
    ]
    if ch:
        cmd += ["-ac", str(ch)]
    if sr:
        cmd += ["-ar", str(sr)]
    cmd += list(spec.get("extra", []))
    cmd.append(output_path)
    p = run_cmd(cmd, timeout=420)
    if p.returncode != 0:
        raise RuntimeError((p.stderr or p.stdout).decode("utf-8", "ignore")[:240] or f"échec {spec['name']}")
    with open(output_path, "rb") as fh:
        return fh.read()


def build_audio_codec_results(
    input_path: str,
    original_size: int,
    target: float,
    min_ssim: float,
    mode: str = "Équilibré",
    prefix: str = "aud_",
    progress: Optional[Callable[[float, str], None]] = None,
    video_audio: bool = False,
) -> List[PipelineResult]:
    if not FFMPEG:
        return [
            make_failure_result(f"{prefix}{tid}", TECHNIQUE_BY_ID[tid]["name"], [tid], "Audio", "lossy", original_size, "ffmpeg absent", metrics_kind="audio")
            for tid in AUDIO_IDS
        ]

    original_channels = 0
    duration = 0.0
    try:
        meta = ffprobe_json(input_path)
        fmt = meta.get("format", {}) or {}
        duration = float(fmt.get("duration") or 0.0)
        for stream in meta.get("streams", []):
            if stream.get("codec_type") == "audio":
                original_channels = int(stream.get("channels") or 0)
                if not duration:
                    duration = float(stream.get("duration") or 0.0)
                break
    except Exception:
        pass

    # Référence décodée une seule fois puis partagée par tous les codecs.
    plan = audio_metrics_plan(duration)
    reference = decode_audio_reference(input_path, plan)
    long_audio = duration > AUDIO_LONG_THRESHOLD_SECONDS or original_size > AUDIO_LONG_THRESHOLD_MB * 1024 * 1024
    very_long_audio = (
        duration > AUDIO_VERY_LONG_THRESHOLD_SECONDS
        or original_size > AUDIO_VERY_LONG_THRESHOLD_MB * 1024 * 1024
    )

    total_codecs = max(1, len(AUDIO_IDS))

    def run_codec(tid: str) -> PipelineResult:
        available, engine = technique_available(tid)
        if not available:
            return make_failure_result(f"{prefix}{tid}", TECHNIQUE_BY_ID[tid]["name"], [tid], "Audio", "lossy", original_size, engine, metrics_kind="audio")

        spec = dict(AUDIO_CODEC_SPECS[tid])
        if tid == "amr" and "amr_nb" not in ffmpeg_encoders():
            spec = dict(AMR_FALLBACK_SPEC)
            engine = "fallback Opus NB (8 kHz mono)"
        if tid in {"opus", "wma", "ac3", "dts"}:
            spec["channels"] = 1 if original_channels == 1 else min(2, max(1, spec.get("channels", 2)))
        else:
            spec["channels"] = 1
            spec["sample_rate"] = 8000
        # DTS stéréo coûte cher et rate souvent la cible sur les audios longs :
        # un flux mono 192 kb/s reste très compressé et rapide à encoder.
        if long_audio and tid == "dts":
            spec["channels"] = 1

        variants: List[PipelineResult] = []
        with tempfile.TemporaryDirectory() as td:
            # Audio long ou piste audio de vidéo : moins de débits testés, mais
            # toujours sur la durée complète. On s'arrête au premier débit qui
            # respecte le SSIM : les débits suivants, plus gros, n'apportent rien
            # à l'objectif de réduction.
            if very_long_audio:
                bitrates = [(VIDEO_AUDIO_BITRATES.get(tid) or [spec["bitrates"][0]])[0]]
            elif video_audio:
                bitrates = VIDEO_AUDIO_BITRATES.get(tid) or audio_bitrates("Rapide", spec)
            elif long_audio:
                bitrates = AUDIO_LONG_BITRATES.get(tid) or audio_bitrates("Rapide", spec)
            else:
                bitrates = audio_bitrates(mode, spec)
            bitrates = sorted(set(float(b) for b in bitrates))
            default_ch = spec.get("channels") or 1

            def measure(path: str) -> Optional[Dict[str, Any]]:
                if reference is not None:
                    return audio_metrics_against_reference(path, plan, reference)
                return audio_metrics_paths(input_path, path)

            def make_variant(
                encoded: bytes, metrics: Dict[str, Any], channels: int,
                bitrate: float, t0: float, mono_trial: bool = False,
            ) -> PipelineResult:
                reduction = (1 - len(encoded) / max(1, original_size)) * 100
                tag = "mono" if channels == 1 else "stéréo"
                label = f"{spec['name']} {bitrate:g} kb/s {tag}"
                suffix = "_mono" if mono_trial else ""
                note_ch = "mono (downmix)" if mono_trial else f"{channels} canal(aux)"
                return PipelineResult(
                    pipeline_id=f"{prefix}{tid}{suffix}_{str(bitrate).replace('.', '_')}",
                    label=label,
                    techniques=[tid],
                    family="Audio",
                    kind="lossy",
                    original_size=original_size,
                    compressed_size=len(encoded),
                    reduction_pct=reduction,
                    mse=metrics["mse"], mae=metrics["mae"],
                    psnr=metrics["psnr"], snr=metrics["snr"], ssim=metrics["ssim"],
                    duration_ms=(time.perf_counter() - t0) * 1000,
                    output=encoded,
                    output_ext=spec["ext"],
                    output_mime=spec["mime"],
                    preview_bytes=b"",
                    preview_mime="",
                    notes=f"{spec['name']} • {bitrate:g} kb/s • {note_ch} • {spec.get('sample_rate', '?')} Hz • {engine} • métriques : {metrics.get('scope_label', 'durée complète')}",
                    success=True,
                    target_hit=reduction >= target * 100,
                    ssim_ok=metrics["ssim"] >= min_ssim,
                    metrics_kind="audio",
                    extra={
                        "bitrate": bitrate, "channels": channels, "sample_rate": spec.get("sample_rate"),
                        "audio_ssim": metrics["ssim"], "engine": engine,
                        "metrics_scope": metrics.get("scope", "complete"),
                        "metrics_scope_label": metrics.get("scope_label", "durée complète"),
                        "decompress_cmd": lossy_decompress_cmd("audio", spec["ext"], [tid]),
                    },
                )

            for bitrate in bitrates:
                out_path = os.path.join(td, f"{tid}_{str(bitrate).replace('.', '_')}{spec['ext']}")
                t0 = time.perf_counter()
                passed = False
                try:
                    encoded = encode_audio_ffmpeg(input_path, out_path, spec, bitrate)
                    metrics = measure(out_path)
                    if metrics is not None:
                        variants.append(make_variant(encoded, metrics, default_ch, bitrate, t0))
                        passed = metrics["ssim"] >= min_ssim
                    # Sur la piste audio d'une vidéo, le mono peut passer au
                    # débit intermédiaire : l'essayer ici évite de payer 2× le
                    # débit supérieur pour quelques centièmes de SSIM.
                    if video_audio and original_channels > 1 and default_ch != 1:
                        mono_path = os.path.join(td, f"{tid}_mono_{str(bitrate).replace('.', '_')}{spec['ext']}")
                        t1 = time.perf_counter()
                        mono_enc = encode_audio_ffmpeg(input_path, mono_path, spec, bitrate, channels=1)
                        mm = measure(mono_path)
                        if mm is not None:
                            variants.append(make_variant(mono_enc, mm, 1, bitrate, t1, mono_trial=True))
                            if mm["ssim"] >= min_ssim:
                                passed = True
                except Exception:
                    pass
                if passed:
                    break

            # Audio autonome : un essai mono au meilleur débit si la cible est manquée.
            if not video_audio:
                best = pick_best_variant(variants, target, min_ssim)
                if best and original_channels > 1 and best.reduction_pct < target * 100 and best.ssim >= min_ssim and spec.get("channels") != 1:
                    bitrate = best.extra.get("bitrate", spec["bitrates"][0])
                    out_path = os.path.join(td, f"{tid}_mono_{str(bitrate).replace('.', '_')}{spec['ext']}")
                    t0 = time.perf_counter()
                    try:
                        encoded = encode_audio_ffmpeg(input_path, out_path, spec, bitrate, channels=1)
                        metrics = measure(out_path)
                        if metrics is not None:
                            variants.append(make_variant(encoded, metrics, 1, bitrate, t0, mono_trial=True))
                    except Exception:
                        pass

        best = pick_best_variant(variants, target, min_ssim)
        if best:
            attach_audio_preview(best)
            return best
        return make_failure_result(f"{prefix}{tid}", TECHNIQUE_BY_ID[tid]["name"], [tid], "Audio", "lossy", original_size, "Aucune variante audio valide", metrics_kind="audio")

    def codec_done(i: int, result: PipelineResult) -> None:
        if progress is not None:
            progress((i + 1) / total_codecs, f"{result.label} · terminé ({i + 1}/{total_codecs})")

    # Codecs audio indépendants : parallélisme borné, ordre des résultats stable.
    # Les callbacks de progression sont appelés ici, dans le fil principal.
    return parallel_results(
        [lambda t=t: run_codec(t) for t in AUDIO_IDS],
        AUDIO_CODEC_WORKERS, on_done=codec_done,
    )


def build_audio_results(
    data: bytes,
    info: MediaInfo,
    target: float,
    min_ssim: float,
    mode: str = "Équilibré",
    progress: Optional[ProgressTracker] = None,
) -> List[PipelineResult]:
    large_audio = (
        len(data) > AUDIO_LOSSLESS_MAX_MB * 1024 * 1024
        or (info.duration and info.duration > AUDIO_LOSSLESS_MAX_SECONDS)
    )
    if progress is not None:
        progress.update(0.02, "Sans perte", "Codecs génériques sur l'audio…")
    lossless = [] if large_audio else build_lossless_results(
        data, target, min_ssim, mode, include_combos=False, prefix="aud_",
        progress=(lambda local, detail="": progress.update(0.02 + 0.18 * local, "Sans perte", detail)) if progress else None,
    )
    if not FFMPEG:
        return lossless + [
            make_failure_result(f"aud_{tid}", TECHNIQUE_BY_ID[tid]["name"], [tid], "Audio", "lossy", len(data), "ffmpeg absent", metrics_kind="audio")
            for tid in AUDIO_IDS
        ]
    with tempfile.TemporaryDirectory() as td:
        ext = info.extension or ".wav"
        if progress is not None:
            progress.update(0.22, "Codecs audio", "Préparation de la piste audio…")
        input_path = write_temp(data, ext, td)
        codecs = build_audio_codec_results(
            input_path, len(data), target, min_ssim, mode, prefix="aud_",
            progress=(lambda local, detail="": progress.update(0.22 + 0.75 * local, "Codecs audio", detail)) if progress else None,
        )
    if progress is not None:
        progress.update(1.0, "Codecs audio", "Audio prêt")
    return lossless + codecs


