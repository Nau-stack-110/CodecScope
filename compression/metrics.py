"""Métriques image/audio/vidéo et aperçus."""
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

# ===== SECTION: METRICS =====
def _global_ssim(a: np.ndarray, b: np.ndarray, data_range: float) -> float:
    a = a.astype(np.float64)
    b = b.astype(np.float64)
    mu_a = float(a.mean())
    mu_b = float(b.mean())
    var_a = float(a.var())
    var_b = float(b.var())
    cov = float(((a - mu_a) * (b - mu_b)).mean())
    c1 = (0.01 * data_range) ** 2
    c2 = (0.03 * data_range) ** 2
    num = (2 * mu_a * mu_b + c1) * (2 * cov + c2)
    den = (mu_a * mu_a + mu_b * mu_b + c1) * (var_a + var_b + c2)
    return float(np.clip(num / den if den else 1.0, 0.0, 1.0))


def ssim_2d(a: np.ndarray, b: np.ndarray, data_range: float = 255.0, win_size: int = 7) -> float:
    """SSIM local (moyenne des fenêtres) sur une image 2D ou un spectrogramme."""
    # float32 suffit pour un score affiché à 4 décimales et divise la bande
    # passante mémoire par deux par rapport à float64.
    a = np.asarray(a, dtype=np.float32)
    b = np.asarray(b, dtype=np.float32)
    if a.shape != b.shape:
        h = min(a.shape[0], b.shape[0])
        w = min(a.shape[1], b.shape[1])
        a = a[:h, :w]
        b = b[:h, :w]
    if a.size == 0:
        return 1.0
    if np.array_equal(a, b):
        return 1.0
    if min(a.shape) < win_size or not HAS_SCIPY:
        return _global_ssim(a, b, data_range)

    c1 = (0.01 * data_range) ** 2
    c2 = (0.03 * data_range) ** 2
    mu_a = uniform_filter(a, size=win_size, mode="reflect")
    mu_b = uniform_filter(b, size=win_size, mode="reflect")
    sigma_a2 = uniform_filter(a * a, size=win_size, mode="reflect") - mu_a * mu_a
    sigma_b2 = uniform_filter(b * b, size=win_size, mode="reflect") - mu_b * mu_b
    sigma_ab = uniform_filter(a * b, size=win_size, mode="reflect") - mu_a * mu_b
    num = (2 * mu_a * mu_b + c1) * (2 * sigma_ab + c2)
    den = (mu_a * mu_a + mu_b * mu_b + c1) * (sigma_a2 + sigma_b2 + c2)
    ssim_map = np.where(np.abs(den) > 1e-12, num / den, 1.0)
    return float(np.clip(np.mean(ssim_map), 0.0, 1.0))


def to_rgb_image(img: "Image.Image") -> "Image.Image":
    if img.mode in ("RGBA", "LA") or (img.mode == "P" and "transparency" in img.info):
        rgba = img.convert("RGBA")
        bg = Image.new("RGB", rgba.size, (255, 255, 255))
        bg.paste(rgba, mask=rgba.split()[-1])
        return bg
    return img.convert("RGB")


def image_metrics_arrays(a: np.ndarray, b: np.ndarray) -> Dict[str, float]:
    a = np.asarray(a, dtype=np.float32)
    b = np.asarray(b, dtype=np.float32)
    if a.ndim == 2:
        a = np.stack([a, a, a], axis=-1)
    if b.ndim == 2:
        b = np.stack([b, b, b], axis=-1)
    if a.ndim == 3 and a.shape[2] > 4:
        a = a[:, :, :4]
    if b.ndim == 3 and b.shape[2] > 4:
        b = b[:, :, :4]
    if a.ndim == 3 and b.ndim == 3 and a.shape[2] != b.shape[2]:
        ch = min(a.shape[2], b.shape[2])
        a = a[:, :, :ch]
        b = b[:, :, :ch]
    if a.shape != b.shape:
        h = min(a.shape[0], b.shape[0])
        w = min(a.shape[1], b.shape[1])
        a = a[:h, :w]
        b = b[:h, :w]

    diff = a - b
    mse = float(np.mean(diff * diff))
    mae = float(np.mean(np.abs(diff)))
    psnr = float(10 * math.log10((255.0 ** 2) / (mse + 1e-12))) if mse > 0 else float("inf")
    signal = float(np.mean(a * a))
    snr = float(10 * math.log10(signal / (mse + 1e-12))) if mse > 0 and signal > 0 else float("inf")

    luma_a = 0.299 * a[:, :, 0] + 0.587 * a[:, :, 1] + 0.114 * a[:, :, 2]
    luma_b = 0.299 * b[:, :, 0] + 0.587 * b[:, :, 1] + 0.114 * b[:, :, 2]
    ssim = ssim_2d(luma_a, luma_b, data_range=255.0)
    if a.ndim == 3 and a.shape[2] == 4:
        ssim_alpha = ssim_2d(a[:, :, 3], b[:, :, 3], data_range=255.0)
        ssim = min(ssim, ssim_alpha)
    return {"mse": mse, "mae": mae, "psnr": psnr, "snr": snr, "ssim": ssim}


def _has_alpha(img: "Image.Image") -> bool:
    return img.mode in ("RGBA", "LA") or (img.mode == "P" and "transparency" in img.info)


# L'original ne change pas pendant une analyse : ses conversions, ses 9 crops
# pleine résolution et sa version réduite sont calculés UNE fois, puis réutilisés
# pour tous les candidats. C'est le principal coût évitable sur les grandes images.
_IMAGE_METRIC_CACHE: Dict[Tuple[int, int, int, str], Dict[str, Any]] = {}


def reset_image_metric_cache() -> None:
    _IMAGE_METRIC_CACHE.clear()


def _prepare_original_metrics(orig: "Image.Image", use_alpha: bool) -> Dict[str, Any]:
    key = (id(orig), orig.width, orig.height, orig.mode, use_alpha)
    cached = _IMAGE_METRIC_CACHE.get(key)
    if cached is not None:
        return cached
    a_img = orig.convert("RGBA" if use_alpha else "RGB")
    h, w = a_img.height, a_img.width
    boxes: List[Tuple[int, int, int, int]] = []
    crops: List[np.ndarray] = []
    down: Optional[np.ndarray] = None
    if h * w > 2_000_000:
        cw, ch = min(IMAGE_NATIVE_CROP_SIZE, w), min(IMAGE_NATIVE_CROP_SIZE, h)
        g = IMAGE_NATIVE_CROPS_GRID
        for gy in range(g):
            for gx in range(g):
                x0 = int((w - cw) * (gx + 0.5) / g)
                y0 = int((h - ch) * (gy + 0.5) / g)
                boxes.append((x0, y0, x0 + cw, y0 + ch))
                ca = np.array(a_img.crop(boxes[-1]), dtype=np.float32)
                if use_alpha:
                    ca[:, :, :3] *= ca[:, :, 3:4] / 255.0
                crops.append(ca)
        scale = (2_000_000 / (h * w)) ** 0.5
        nw, nh = max(2, int(w * scale)), max(2, int(h * scale))
        down = np.array(a_img.resize((nw, nh), Image.Resampling.LANCZOS), dtype=np.float32)
        if use_alpha:
            down[:, :, :3] *= down[:, :, 3:4] / 255.0
    cached = {
        "use_alpha": use_alpha, "size": (w, h), "boxes": boxes,
        "crops": crops, "down": down,
    }
    _IMAGE_METRIC_CACHE[key] = cached
    if len(_IMAGE_METRIC_CACHE) > 2:
        _IMAGE_METRIC_CACHE.clear()
        _IMAGE_METRIC_CACHE[key] = cached
    return cached


def image_metrics_pil(orig: "Image.Image", comp: "Image.Image") -> Dict[str, float]:
    use_alpha = _has_alpha(orig) or _has_alpha(comp)
    prep = _prepare_original_metrics(orig, use_alpha)
    b_img = comp.convert("RGBA" if use_alpha else "RGB")
    if b_img.size != prep["size"]:
        b_img = b_img.resize(prep["size"], Image.Resampling.BICUBIC)
    native_ssim: Optional[float] = None
    if prep["crops"]:
        vals: List[float] = []
        for box, ca in zip(prep["boxes"], prep["crops"]):
            cb = np.array(b_img.crop(box), dtype=np.float32)
            if use_alpha:
                cb[:, :, :3] *= cb[:, :, 3:4] / 255.0
            vals.append(image_metrics_arrays(ca, cb)["ssim"])
        native_ssim = float(np.mean(vals)) if vals else None
    if prep["down"] is not None:
        scale_w, scale_h = prep["down"].shape[1], prep["down"].shape[0]
        b_small = np.array(b_img.resize((scale_w, scale_h), Image.Resampling.LANCZOS), dtype=np.float32)
        if use_alpha:
            b_small[:, :, :3] *= b_small[:, :, 3:4] / 255.0
        out = image_metrics_arrays(prep["down"], b_small)
    else:
        b = np.array(b_img, dtype=np.float32)
        a = np.array(orig.convert("RGBA" if use_alpha else "RGB"), dtype=np.float32)
        if use_alpha:
            a[:, :, :3] *= a[:, :, 3:4] / 255.0
            b[:, :, :3] *= b[:, :, 3:4] / 255.0
        out = image_metrics_arrays(a, b)
    if native_ssim is not None:
        out["ssim"] = min(out["ssim"], native_ssim)  # résultat prudent : le pire des deux
    return out


def decode_image_bytes(data: bytes) -> Optional["Image.Image"]:
    if not data:
        return None
    if HAS_PIL:
        try:
            img = Image.open(io.BytesIO(data))
            img.load()
            return img
        except Exception:
            pass
    if FFMPEG:
        try:
            p = run_cmd(
                [FFMPEG, "-v", "error", "-nostdin", "-i", "pipe:0", "-frames:v", "1", "-f", "image2pipe", "-vcodec", "png", "pipe:1"],
                timeout=90,
                input_bytes=data,
            )
            if p.returncode == 0 and p.stdout:
                img = Image.open(io.BytesIO(p.stdout))
                img.load()
                return img
        except Exception:
            pass
    convert = shutil.which("convert")
    if convert:
        try:
            with tempfile.TemporaryDirectory() as td:
                inp = write_temp(data, ".bin", td)
                out = os.path.join(td, "decoded.png")
                p = run_cmd([convert, inp, out], timeout=90)
                if p.returncode == 0 and os.path.exists(out):
                    img = Image.open(out)
                    img.load()
                    return img
        except Exception:
            pass
    return None


def decode_image_to_png_bytes(data: bytes) -> bytes:
    img = decode_image_bytes(data)
    if img is None:
        return b""
    try:
        buf = io.BytesIO()
        to_rgb_image(img).save(buf, format="PNG", optimize=True)
        return buf.getvalue()
    except Exception:
        return b""


def lossless_metrics() -> Dict[str, float]:
    return {"mse": 0.0, "mae": 0.0, "psnr": float("inf"), "snr": float("inf"), "ssim": 1.0}


def _resample_1d(a: np.ndarray, b: np.ndarray, max_samples: int = 2_000_000) -> Tuple[np.ndarray, np.ndarray]:
    n = min(len(a), len(b))
    if n == 0:
        return a[:0], b[:0]
    a = a[:n]
    b = b[:n]
    if n > max_samples:
        step = max(1, n // max_samples)
        a = a[::step]
        b = b[::step]
    return a, b


def align_audio(a: np.ndarray, b: np.ndarray, sr: int = 48000, max_lag_seconds: float = 0.5) -> Tuple[np.ndarray, np.ndarray]:
    if not HAS_SCIPY_SIGNAL or len(a) < 2048 or len(b) < 2048:
        return a, b
    try:
        n = min(len(a), len(b), sr * 4)
        corr = scipy_correlate(a[:n], b[:n], mode="full", method="fft")
        lag = int(np.argmax(np.abs(corr)) - (n - 1))
        if abs(lag) > int(sr * max_lag_seconds):
            return a, b
        if lag > 0:
            a = a[lag:]
        elif lag < 0:
            b = b[-lag:]
        return a, b
    except Exception:
        return a, b


def audio_ssim(a: np.ndarray, b: np.ndarray, sr: int = 48000) -> float:
    a = np.asarray(a, dtype=np.float64)
    b = np.asarray(b, dtype=np.float64)
    n = min(len(a), len(b))
    a = a[:n]
    b = b[:n]
    if n == 0:
        return 1.0
    if np.allclose(a, b, atol=1e-7, rtol=0):
        return 1.0
    if HAS_SCIPY_SIGNAL and n >= 2048:
        try:
            nperseg = 1024
            _, _, za = scipy_stft(a, fs=sr, nperseg=nperseg, noverlap=768, window="hann", boundary=None)
            _, _, zb = scipy_stft(b, fs=sr, nperseg=nperseg, noverlap=768, window="hann", boundary=None)
            A = np.log1p(np.abs(za) * 1000.0)
            B = np.log1p(np.abs(zb) * 1000.0)
            scale = max(float(A.max()), float(B.max()), 1e-9)
            A = A / scale
            B = B / scale
            if A.shape[1] > 1500:
                step = int(math.ceil(A.shape[1] / 1500))
                A = A[:, ::step]
                B = B[:, ::step]
            return ssim_2d(A, B, data_range=1.0)
        except Exception:
            pass
    # Fallback 1D : SSIM global sur le signal
    mu_a, mu_b = float(a.mean()), float(b.mean())
    var_a, var_b = float(a.var()), float(b.var())
    cov = float(((a - mu_a) * (b - mu_b)).mean())
    c1, c2 = 0.01 ** 2, 0.03 ** 2
    num = (2 * mu_a * mu_b + c1) * (2 * cov + c2)
    den = (mu_a ** 2 + mu_b ** 2 + c1) * (var_a + var_b + c2)
    return float(np.clip(num / den if den else 1.0, 0.0, 1.0))


def decode_audio_to_array(
    path: str,
    sr: int = 16000,
    max_seconds: Optional[float] = None,
    start_seconds: float = 0.0,
) -> Optional[np.ndarray]:
    if not FFMPEG or not os.path.exists(path):
        return None
    cmd = [FFMPEG, "-v", "error", "-nostdin"]
    if start_seconds > 0:
        cmd += ["-ss", f"{start_seconds:.3f}"]
    cmd += ["-i", path, "-vn", "-ac", "1", "-ar", str(sr)]
    if max_seconds is not None:
        cmd += ["-t", str(max_seconds)]
    cmd += ["-f", "f32le", "pipe:1"]
    try:
        p = run_cmd(cmd, timeout=600)
        if p.returncode != 0:
            return None
        return np.frombuffer(p.stdout, dtype=np.float32).copy()
    except Exception:
        return None


def audio_metrics_paths(
    orig_path: str,
    comp_path: str,
    sr: int = 16000,
    max_seconds: Optional[float] = None,
    start_seconds: float = 0.0,
) -> Optional[Dict[str, float]]:
    a = decode_audio_to_array(orig_path, sr=sr, max_seconds=max_seconds, start_seconds=start_seconds)
    b = decode_audio_to_array(comp_path, sr=sr, max_seconds=max_seconds, start_seconds=start_seconds)
    if a is None or b is None or len(a) == 0 or len(b) == 0:
        return None
    a, b = align_audio(a, b, sr=sr)
    a, b = _resample_1d(a, b)
    n = min(len(a), len(b))
    if n == 0:
        return None
    a = a[:n].astype(np.float64)
    b = b[:n].astype(np.float64)
    diff = a - b
    mse = float(np.mean(diff * diff))
    mae = float(np.mean(np.abs(diff)))
    psnr = float(10 * math.log10(1.0 / (mse + 1e-12))) if mse > 0 else float("inf")
    signal = float(np.mean(a * a))
    snr = float(10 * math.log10(signal / (mse + 1e-12))) if mse > 0 and signal > 0 else float("inf")
    ssim = audio_ssim(a, b, sr=sr)
    return {"mse": mse, "mae": mae, "psnr": psnr, "snr": snr, "ssim": ssim, "scope": "complete"}


def audio_metrics_plan(
    duration: float,
    sr: int = 16000,
    segments: int = AUDIO_METRIC_SEGMENTS,
    segment_seconds: float = AUDIO_METRIC_SEGMENT_SECONDS,
) -> Dict[str, Any]:
    """Plan de métriques couvrant toute la durée : complète ou extraits répartis."""
    if duration and duration > AUDIO_LONG_THRESHOLD_SECONDS:
        seg = min(float(segment_seconds), max(1.0, duration))
        last_start = max(0.0, duration - seg)
        starts = np.linspace(0.0, last_start, num=max(1, segments))
        return {
            "sr": sr,
            "segments": [(float(s), seg) for s in starts],
            "scope": "segments",
            "label": f"{len(starts)} extraits de {seg:g} s répartis sur {duration:.0f} s",
        }
    return {
        "sr": sr,
        "segments": [(0.0, None)],
        "scope": "complete",
        "label": "durée complète",
    }


def decode_audio_reference(path: str, plan: Dict[str, Any]) -> Optional[List[np.ndarray]]:
    """Décode une seule fois les extraits de référence (partagés entre codecs)."""
    arrays: List[np.ndarray] = []
    for start, seg in plan["segments"]:
        a = decode_audio_to_array(path, sr=plan["sr"], max_seconds=seg, start_seconds=start)
        if a is None or len(a) == 0:
            return None
        arrays.append(a)
    return arrays


def audio_metrics_against_reference(
    comp_path: str,
    plan: Dict[str, Any],
    reference: List[np.ndarray],
) -> Optional[Dict[str, float]]:
    """Métriques du fichier compressé comparé aux extraits de référence déjà décodés."""
    sr = plan["sr"]
    total = 0
    sum_sq = 0.0
    sum_abs = 0.0
    sum_signal = 0.0
    ssim_sum = 0.0
    ssim_weight = 0
    for a, (start, seg) in zip(reference, plan["segments"]):
        b = decode_audio_to_array(comp_path, sr=sr, max_seconds=seg, start_seconds=start)
        if b is None or len(b) == 0:
            continue
        a2, b2 = align_audio(np.asarray(a), b, sr=sr)
        a2, b2 = _resample_1d(a2, b2)
        n = min(len(a2), len(b2))
        if n == 0:
            continue
        ca = a2[:n].astype(np.float64)
        cb = b2[:n].astype(np.float64)
        diff = ca - cb
        sum_sq += float(np.dot(diff, diff))
        sum_abs += float(np.abs(diff).sum())
        sum_signal += float(np.dot(ca, ca))
        total += n
        if n >= 2048:
            s = audio_ssim(ca, cb, sr=sr)
            ssim_sum += s * n
            ssim_weight += n
    if total == 0:
        return None
    mse = sum_sq / total
    mae = sum_abs / total
    psnr = float(10 * math.log10(1.0 / (mse + 1e-12))) if mse > 0 else float("inf")
    signal = sum_signal / total
    snr = float(10 * math.log10(signal / (mse + 1e-12))) if mse > 0 and signal > 0 else float("inf")
    ssim = ssim_sum / ssim_weight if ssim_weight else 1.0
    return {
        "mse": mse, "mae": mae, "psnr": psnr, "snr": snr, "ssim": ssim,
        "scope": plan["scope"], "scope_label": plan["label"],
    }


def audio_metrics_sampled_paths(
    orig_path: str,
    comp_path: str,
    duration: float,
    sr: int = 16000,
    segments: int = AUDIO_METRIC_SEGMENTS,
    segment_seconds: float = AUDIO_METRIC_SEGMENT_SECONDS,
) -> Optional[Dict[str, float]]:
    """Métriques sur toute la durée (extraits répartis si l'audio est très long)."""
    plan = audio_metrics_plan(duration, sr=sr, segments=segments, segment_seconds=segment_seconds)
    reference = decode_audio_reference(orig_path, plan)
    if reference is None:
        return None
    return audio_metrics_against_reference(comp_path, plan, reference)


def attach_audio_preview(r: PipelineResult) -> PipelineResult:
    """Génère l'aperçu WAV seulement pour le résultat retenu (coût évité sur les variantes)."""
    if r.preview_bytes or not r.success or not r.output:
        return r
    with tempfile.TemporaryDirectory() as td:
        p = os.path.join(td, "preview" + (r.output_ext or ".bin"))
        try:
            with open(p, "wb") as fh:
                fh.write(r.output)
            r.preview_bytes = wav_preview_bytes(p)
            if r.preview_bytes:
                r.preview_mime = "audio/wav"
        except Exception:
            pass
    return r


def wav_preview_bytes(path: str, max_seconds: float = 20.0) -> bytes:
    if not FFMPEG or not os.path.exists(path):
        return b""
    cmd = [
        FFMPEG, "-v", "error", "-nostdin", "-i", path, "-t", str(max_seconds), "-vn",
        "-ac", "2", "-ar", "44100", "-c:a", "pcm_s16le", "-f", "wav", "pipe:1",
    ]
    try:
        p = run_cmd(cmd, timeout=120)
        return p.stdout if p.returncode == 0 else b""
    except Exception:
        return b""


def video_frame_step(path: str) -> int:
    """Pas de sélection d'images ~1 s, basé sur la cadence réelle de la source."""
    meta = ffprobe_json(path)
    for stream in meta.get("streams", []):
        if stream.get("codec_type") == "video" and not stream.get("disposition", {}).get("attached_pic"):
            rate = stream.get("avg_frame_rate") or stream.get("r_frame_rate") or "0/1"
            try:
                if "/" in str(rate):
                    num, den = str(rate).split("/", 1)
                    fps = float(num) / float(den) if float(den) else 0.0
                else:
                    fps = float(rate)
            except Exception:
                fps = 0.0
            if fps > 0:
                return max(1, int(round(fps)))
            break
    return 25


def extract_video_frames(
    path: str,
    width: int,
    height: int,
    max_frames: int = 8,
    frame_step: int = 25,
    start: Optional[float] = None,
    length: Optional[float] = None,
    offset: int = 0,
) -> Optional[np.ndarray]:
    """Extrait des images RGB à intervalle régulier (index d'image), éventuellement
    dans une fenêtre [start, start+length] pour échantillonner toute une vidéo longue."""
    if not FFMPEG or not os.path.exists(path):
        return None
    width = max(2, int(width) // 2 * 2)
    height = max(2, int(height) // 2 * 2)
    step = max(1, int(frame_step))
    off = max(0, min(step - 1, int(offset)))
    pre: List[str] = []
    if start is not None and start > 0:
        pre += ["-ss", f"{start:.3f}"]
    if length is not None and length > 0:
        pre += ["-t", f"{length:.3f}"]
    sel = f"select='eq(mod(n,{step}),{off})'" if step > 1 else "select='1'"
    cmd = [
        FFMPEG, "-v", "error", "-nostdin", *pre, "-i", path, "-map", "0:v:0",
        "-vf", f"{sel},scale={width}:{height}:flags=bicubic,setsar=1",
        "-frames:v", str(max_frames), "-vsync", "0", "-f", "rawvideo", "-pix_fmt", "rgb24", "pipe:1",
    ]
    try:
        p = run_cmd(cmd, timeout=240)
        if p.returncode != 0:
            return None
        frame_size = width * height * 3
        count = len(p.stdout) // frame_size
        if count == 0:
            # Fenêtre/vidéo très courte : première image sans filtre select
            cmd2 = [
                FFMPEG, "-v", "error", "-nostdin", *pre, "-i", path, "-map", "0:v:0",
                "-vf", f"scale={width}:{height}:flags=bicubic,setsar=1",
                "-frames:v", "1", "-f", "rawvideo", "-pix_fmt", "rgb24", "pipe:1",
            ]
            p2 = run_cmd(cmd2, timeout=120)
            if p2.returncode != 0 or len(p2.stdout) < frame_size:
                return None
            count = 1
            p = p2
        return np.frombuffer(p.stdout[: count * frame_size], dtype=np.uint8).reshape(count, height, width, 3)
    except Exception:
        return None


def video_probe_segments(duration: float, phase: float = 0.25) -> List[Tuple[float, float]]:
    """Fenêtres (début, longueur) réparties sur TOUTE la durée de la vidéo.

    - vidéo courte (<= ~32 s) : une seule fenêtre = la vidéo entière (None, None) ;
    - vidéo longue : 3 à 8 extraits de 4 à 12 s, jamais plus de ~32 s au total.
    `phase` décale les extraits : la sonde et la vérification finale n'utilisent
    donc pas exactement les mêmes images (évite de valider sur ce qu'on a réglé).
    """
    if duration <= 0 or duration <= VIDEO_PROBE_TOTAL_SECONDS * 1.15:
        return [(0.0, 0.0)]
    n = int(min(VIDEO_PROBE_MAX_SEGMENTS, max(VIDEO_PROBE_MIN_SEGMENTS, math.ceil(duration / 40.0))))
    seg = min(VIDEO_PROBE_MAX_SEG_SECONDS, max(VIDEO_PROBE_MIN_SEG_SECONDS, VIDEO_PROBE_TOTAL_SECONDS / n))
    if n * seg >= duration * 0.9:
        return [(0.0, 0.0)]
    slot = duration / n
    segs: List[Tuple[float, float]] = []
    for i in range(n):
        s = i * slot + slot * phase
        s = max(0.0, min(s, duration - seg - 0.1))
        segs.append((round(s, 3), round(seg, 3)))
    return segs


class VideoFrameBank:
    """Cache des images de l'original : on ne les décode qu'une fois pour tous les essais."""

    def __init__(self, orig_path: str, width: int, height: int, duration: float, phase: float = 0.25):
        self.orig_path = orig_path
        self.target_w = min(640, max(2, width))
        self.target_h = max(2, int(round(height * self.target_w / max(1, width) / 2) * 2))
        self.fps_step = video_frame_step(orig_path)  # ≈ images par seconde
        self.duration = duration
        self.segments = video_probe_segments(duration, phase)
        self.whole = self.segments == [(0.0, 0.0)]
        total_frames = int(min(24, max(8, round(duration / 10.0)))) if duration else 8
        self.frames_per_seg = max(2, math.ceil(total_frames / len(self.segments)))
        self._cache: Dict[Tuple[float, float], Optional[np.ndarray]] = {}

    def _step_for(self, length: float) -> Tuple[int, int]:
        span = length if length > 0 else (self.duration or 8.0)
        frames_in_span = max(1, int(span * self.fps_step))
        step = max(1, frames_in_span // self.frames_per_seg)
        return step, step // 2

    def original(self, seg: Tuple[float, float]) -> Optional[np.ndarray]:
        if seg not in self._cache:
            step, off = self._step_for(seg[1])
            self._cache[seg] = extract_video_frames(
                self.orig_path, self.target_w, self.target_h,
                max_frames=self.frames_per_seg, frame_step=step,
                start=seg[0] if seg[1] else None, length=seg[1] or None, offset=off,
            )
        return self._cache[seg]

    def compare(self, comp_path: str, seg: Tuple[float, float], comp_is_segment: bool) -> Optional[List[Dict[str, float]]]:
        """Compare l'original (fenêtre seg) à un fichier compressé.
        comp_is_segment=True : le fichier ne contient que la fenêtre (sonde) ;
        False : c'est la vidéo complète, on se place sur la même fenêtre."""
        a = self.original(seg)
        step, off = self._step_for(seg[1])
        if comp_is_segment:
            b = extract_video_frames(comp_path, self.target_w, self.target_h, self.frames_per_seg, step, offset=off)
        else:
            b = extract_video_frames(
                comp_path, self.target_w, self.target_h, self.frames_per_seg, step,
                start=seg[0] if seg[1] else None, length=seg[1] or None, offset=off,
            )
        if a is None or b is None or len(a) == 0 or len(b) == 0:
            return None
        return [image_metrics_arrays(a[i], b[i]) for i in range(min(len(a), len(b)))]


def aggregate_video_metrics(metrics: Sequence[Dict[str, float]]) -> Optional[Dict[str, float]]:
    if not metrics:
        return None
    return {
        "mse": float(np.mean([m["mse"] for m in metrics])),
        "mae": float(np.mean([m["mae"] for m in metrics])),
        "psnr": float(np.mean([m["psnr"] for m in metrics])),
        "snr": float(np.mean([m["snr"] for m in metrics])),
        "ssim": float(np.mean([m["ssim"] for m in metrics])),
        "ssim_min": float(np.min([m["ssim"] for m in metrics])),
        "frames": len(metrics),
    }


def video_metrics_paths(orig_path: str, comp_path: str, orig_width: int, orig_height: int, max_frames: int = 8) -> Optional[Dict[str, float]]:
    """Métriques sur des images réparties sur TOUTE la vidéo (et non plus les 8 premières secondes)."""
    if not orig_width or not orig_height:
        return None
    meta = ffprobe_json(orig_path)
    try:
        duration = float(meta.get("format", {}).get("duration") or 0.0)
    except Exception:
        duration = 0.0
    bank = VideoFrameBank(orig_path, orig_width, orig_height, duration, phase=0.6)
    collected: List[Dict[str, float]] = []
    for seg in bank.segments:
        m = bank.compare(comp_path, seg, comp_is_segment=False)
        if m:
            collected.extend(m)
    return aggregate_video_metrics(collected)


def first_frame_png_bytes(path: str, data: Optional[bytes] = None) -> bytes:
    """Première image en flux. ``data`` évite d'écrire le fichier sur le disque."""
    if not FFMPEG or (data is None and not os.path.exists(path)):
        return b""
    source = "pipe:0" if data is not None else path
    flags = [] if data is not None else ["-nostdin"]
    try:
        p = run_cmd(
            [FFMPEG, "-v", "error", *flags, "-i", source, "-frames:v", "1",
             "-f", "image2pipe", "-vcodec", "png", "pipe:1"],
            timeout=120, input_bytes=data,
        )
        return p.stdout if p.returncode == 0 else b""
    except Exception:
        return b""


def preview_mp4_bytes(path: str, max_seconds: float = 5.0, data: Optional[bytes] = None) -> bytes:
    """Aperçu MP4 transcodé en flux : ni fichier temporaire, ni cache disque.

    Le MP4 fragmenté est nécessaire sur une sortie non seekable (`pipe:1`).
    """
    if not FFMPEG or (data is None and not os.path.exists(path)):
        return b""
    source = "pipe:0" if data is not None else path
    flags = [] if data is not None else ["-nostdin"]
    cmd = [
        FFMPEG, "-v", "error", *flags, "-i", source, "-t", str(max_seconds),
        "-vf", "scale=640:-2", "-map", "0:v:0", "-map", "0:a?",
        "-c:v", "libx264", "-preset", "ultrafast", "-crf", "28",
        "-c:a", "aac", "-b:a", "64k",
        "-movflags", "frag_keyframe+empty_moov+default_base_moof", "-f", "mp4", "pipe:1",
    ]
    try:
        p = run_cmd(cmd, timeout=180, input_bytes=data)
        return p.stdout if p.returncode == 0 and p.stdout else b""
    except Exception:
        return b""


def attach_video_preview(r: PipelineResult) -> PipelineResult:
    """Génère à la demande un MP4 de lecture et la première image d'un résultat vidéo."""
    if not r.success or not r.output:
        return r
    if r.preview_bytes and r.extra.get("first_frame"):
        return r
    try:
        # Import local pour éviter un cycle lossless -> metrics -> lossless.
        from .lossless import decompress_chain
        raw = decompress_chain(r.output, r.techniques) if r.kind == "lossless" else r.output
        if not r.preview_bytes:
            preview = preview_mp4_bytes("", data=raw)
            if preview:
                r.preview_bytes = preview
                r.preview_mime = "video/mp4"
        if not r.extra.get("first_frame"):
            frame = first_frame_png_bytes("", data=raw)
            if frame:
                r.extra["first_frame"] = frame
    except Exception:
        pass
    return r
