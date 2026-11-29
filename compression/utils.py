"""Utilitaires système, détection et métadonnées."""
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
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass, field
from functools import lru_cache
from typing import Any, Callable, Dict, Iterable, List, Optional, Sequence, Tuple
import numpy as np
from .config import *
from .models import *

# ---------------------------------------------------------------------------
# Utilitaires généraux
# ---------------------------------------------------------------------------
def format_size(n: int) -> str:
    if n < 1024:
        return f"{n} B"
    if n < 1024 ** 2:
        return f"{n / 1024:.1f} Ko"
    if n < 1024 ** 3:
        return f"{n / 1024 ** 2:.2f} Mo"
    return f"{n / 1024 ** 3:.2f} Go"


def gain_text(pct: float) -> str:
    return f"−{pct:.1f}%" if pct >= 0 else f"+{abs(pct):.1f}%"


def format_float(x: float, digits: int = 4) -> str:
    if x is None:
        return "—"
    if isinstance(x, float) and math.isinf(x):
        return "∞"
    if isinstance(x, float) and math.isnan(x):
        return "—"
    if x == 0:
        return "0"
    ax = abs(x)
    if ax >= 10000 or ax < 1e-3:
        return f"{x:.3e}"
    return f"{x:.{digits}f}"


def safe_stem(name: str) -> str:
    stem = Path(name).stem or "fichier"
    stem = re.sub(r"[^A-Za-z0-9._-]+", "_", stem).strip("._-")
    return stem[:80] or "fichier"


def sha256_bytes(data: bytes) -> str:
    """Hash par blocs : aucune copie du buffer complet (vue mémoire uniquement)."""
    digest = hashlib.sha256()
    view = memoryview(data)
    step = 1 << 20
    for offset in range(0, len(view), step):
        digest.update(view[offset:offset + step])
    return digest.hexdigest()


def run_cmd(cmd: Sequence[str], timeout: int = 300, input_bytes: Optional[bytes] = None) -> subprocess.CompletedProcess:
    try:
        return subprocess.run(
            list(cmd),
            input=input_bytes,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            timeout=timeout,
        )
    except subprocess.TimeoutExpired as exc:
        raise RuntimeError(f"Timeout ({timeout}s) sur {Path(str(cmd[0])).name}") from exc


def parallel_results(
    tasks: Sequence[Callable[[], Any]],
    workers: int,
    on_done: Optional[Callable[[int, Any], None]] = None,
) -> List[Any]:
    """Exécute des tâches indépendantes avec un nombre borné de workers.

    L'ordre des résultats suit l'ordre des tâches, même si elles finissent dans
    un autre ordre. ``on_done`` est appelé dans le thread principal au fur et à
    mesure des achèvements : c'est le seul endroit sûr pour mettre à jour l'UI.
    """
    if not tasks:
        return []
    count = max(1, min(int(workers or 1), len(tasks)))
    if count == 1:
        out = []
        for i, task in enumerate(tasks):
            value = task()
            out.append(value)
            if on_done is not None:
                on_done(i, value)
        return out
    with ThreadPoolExecutor(max_workers=count) as pool:
        futures = {pool.submit(task): i for i, task in enumerate(tasks)}
        out: List[Any] = [None] * len(tasks)
        for future in as_completed(futures):
            i = futures[future]
            value = future.result()
            out[i] = value
            if on_done is not None:
                on_done(i, value)
    return out


def write_temp(data: bytes, suffix: str, directory: str) -> str:
    path = os.path.join(directory, f"input_{hashlib.md5(data[:4096]).hexdigest()[:10]}{suffix}")
    with open(path, "wb") as fh:
        fh.write(data)
    return path


@lru_cache(maxsize=1)
def ffmpeg_encoders() -> set:
    if not FFMPEG:
        return set()
    try:
        p = subprocess.run([FFMPEG, "-hide_banner", "-encoders"], capture_output=True, text=True, timeout=30)
    except Exception:
        return set()
    names = set()
    for line in p.stdout.splitlines():
        parts = line.split()
        if len(parts) >= 2 and len(parts[0]) >= 6 and parts[0][0] in "VAS":
            names.add(parts[1])
    return names


@lru_cache(maxsize=1)
def ffmpeg_muxers() -> set:
    if not FFMPEG:
        return set()
    try:
        p = subprocess.run([FFMPEG, "-hide_banner", "-muxers"], capture_output=True, text=True, timeout=30)
    except Exception:
        return set()
    names = set()
    for line in p.stdout.splitlines():
        parts = line.split()
        if len(parts) >= 2 and len(parts[0]) <= 2 and "E" in parts[0]:
            names.add(parts[1])
    return names


def ffprobe_json(path: str) -> Dict[str, Any]:
    if not FFPROBE or not os.path.exists(path):
        return {}
    try:
        p = subprocess.run(
            [FFPROBE, "-v", "error", "-print_format", "json", "-show_format", "-show_streams", path],
            capture_output=True, text=True, timeout=60,
        )
        if p.returncode != 0:
            return {}
        return json.loads(p.stdout or "{}")
    except Exception:
        return {}


def technique_available(tid: str) -> Tuple[bool, str]:
    """Retourne (disponible, moteur/raison)."""
    if tid == "7zip":
        if SEVENZIP:
            return True, "7z"
        if HAS_PY7ZR:
            return True, "py7zr"
        return False, "p7zip ou py7zr absent"
    if tid == "xz":
        return True, "lzma"
    if tid == "bzip2":
        return True, "bz2"
    if tid == "brotli":
        return (True, "brotli") if HAS_BROTLI else (False, "module brotli absent")
    if tid == "lz4":
        return (True, "lz4") if HAS_LZ4 else (False, "module lz4 absent")
    if tid in {"opus", "wma", "ac3", "dts"}:
        codec = {"opus": "libopus", "wma": "wmav2", "ac3": "ac3", "dts": "dca"}[tid]
        if not FFMPEG:
            return False, "ffmpeg absent"
        if codec in ffmpeg_encoders():
            extra = " (expérimental)" if tid == "dts" else ""
            return True, codec + extra
        return False, f"encodeur {codec} absent"
    if tid == "amr":
        if not FFMPEG:
            return False, "ffmpeg absent"
        if "amr_nb" in ffmpeg_encoders():
            return True, "amr_nb"
        if "libopus" in ffmpeg_encoders():
            return True, "fallback Opus NB (8 kHz mono)"
        return False, "encodeur AMR absent"
    if tid == "avif":
        if not FFMPEG:
            return False, "ffmpeg absent"
        if "libaom-av1" in ffmpeg_encoders() and "avif" in ffmpeg_muxers():
            return True, "libaom-av1"
        return False, "encodeur AVIF/libaom absent"
    if tid == "djvu":
        if HAS_CJB2 and HAS_DDJVU:
            return True, "cjb2/ddjvu"
        if HAS_PIL and HAS_BROTLI:
            return True, "fallback document (PNG-8 + Brotli)"
        return False, "DjVu absent (fallback impossible)"
    if tid == "jpegxl":
        if not FFMPEG:
            return False, "ffmpeg absent"
        return (True, "libjxl") if "libjxl" in ffmpeg_encoders() else (False, "encodeur libjxl absent")
    if tid == "png8":
        return (True, "Pillow") if HAS_PIL else (False, "Pillow absent")
    if tid == "vp9":
        if not FFMPEG:
            return False, "ffmpeg absent"
        return (True, "libvpx-vp9") if "libvpx-vp9" in ffmpeg_encoders() else (False, "encodeur VP9 absent")
    if tid == "h265":
        if not FFMPEG:
            return False, "ffmpeg absent"
        return (True, "libx265") if "libx265" in ffmpeg_encoders() else (False, "encodeur x265 absent")
    if tid == "vp8":
        if not FFMPEG:
            return False, "ffmpeg absent"
        return (True, "libvpx") if "libvpx" in ffmpeg_encoders() else (False, "encodeur VP8 absent")
    return False, "inconnu"


# ---------------------------------------------------------------------------
# Détection et métadonnées
# ---------------------------------------------------------------------------
def detect_type(filename: str, data: bytes) -> str:
    ext = Path(filename).suffix.lower()
    head = data[:64]

    # Les signatures binaires priment sur l'extension : un PNG renommé .txt
    # reste une image, et un MP4 renommé .bin reste une vidéo.
    if head.startswith(b"\x89PNG\r\n\x1a\n") or head.startswith(b"\xff\xd8\xff") or head.startswith(b"GIF8") or head.startswith(b"BM"):
        return "image"
    if head.startswith(b"II*\x00") or head.startswith(b"MM\x00*"):
        return "image"
    if head.startswith(b"\xff\x0a") or head.startswith(b"\x00\x00\x00\x0cJXL \r\n\x87\n"):
        return "image"  # JPEG XL codestream / conteneur
    if head.startswith(b"\x00\x00\x01\x00"):
        return "image"  # ICO
    if head.startswith(b"RIFF") and len(data) >= 12:
        riff = data[8:12]
        if riff == b"WEBP":
            return "image"
        if riff == b"WAVE":
            return "audio"
        if riff == b"AVI ":
            return "video"
    if head.startswith(b"fLaC") or head.startswith(b"OggS") or head.startswith(b"ID3"):
        return "audio"
    if head.startswith(b"\x1aE\xdf\xa3"):  # Matroska / WebM
        return "video"
    if len(head) >= 12 and head[4:8] == b"ftyp":
        brand = head[8:12]
        if brand in {b"avif", b"avis", b"heic", b"heix", b"hevc", b"hevx", b"mif1", b"msf1"}:
            return "image"
        return "video"

    if ext in IMAGE_EXTS:
        return "image"
    if ext in AUDIO_EXTS:
        return "audio"
    if ext in VIDEO_EXTS:
        return "video"
    if ext in TEXT_EXTS:
        return "text"

    # ffprobe : plus fiable pour les conteneurs audio/vidéo
    if FFMPEG and len(data) > 0:
        try:
            with tempfile.TemporaryDirectory() as td:
                path = write_temp(data, ext or ".bin", td)
                meta = ffprobe_json(path)
            fmt_name = str((meta.get("format") or {}).get("format_name") or "")
            streams = meta.get("streams", [])
            # Le démultiplexeur "bin"/bintext de FFmpeg accepte n'importe quel
            # octet aléatoire : ne pas le confondre avec une vraie vidéo.
            if "bin" in fmt_name.split(",") or all(s.get("codec_name") == "bintext" for s in streams):
                streams = []
            if any(s.get("codec_type") == "video" and not s.get("disposition", {}).get("attached_pic") for s in streams):
                return "video"
            if any(s.get("codec_type") == "audio" for s in streams):
                return "audio"
        except Exception:
            pass

    # texte ?
    try:
        sample = data[:8192]
        text = sample.decode("utf-8")
        if text:
            printable = sum(1 for ch in text if ch.isprintable() or ch in "\n\r\t")
            if printable / max(1, len(text)) > 0.9:
                return "text"
    except Exception:
        pass
    return "binary"


def get_media_info(filename: str, data: bytes, kind: str) -> MediaInfo:
    ext = Path(filename).suffix.lower()
    mime = mimetypes.guess_type(filename)[0] or "application/octet-stream"
    info = MediaInfo(kind=kind, mime=mime, extension=ext)

    if kind == "image" and HAS_PIL:
        try:
            img = Image.open(io.BytesIO(data))
            info.width, info.height = img.size
            info.pages = int(getattr(img, "n_frames", 1) or 1)
            info.format_name = img.format or ext.lstrip(".").upper()
            info.note = f"{img.mode} • {info.width}×{info.height}"
        except Exception:
            pass

    if kind in {"audio", "video"}:
        try:
            with tempfile.TemporaryDirectory() as td:
                path = write_temp(data, ext or (".mp4" if kind == "video" else ".wav"), td)
                meta = ffprobe_json(path)
            fmt = meta.get("format", {}) or {}
            info.duration = float(fmt.get("duration") or 0.0)
            info.bit_rate = int(float(fmt.get("bit_rate") or 0))
            info.format_name = fmt.get("format_name", "")
            streams = meta.get("streams", [])
            if "bin" in str(info.format_name).split(",") or all(s.get("codec_name") == "bintext" for s in streams):
                streams = []
            for stream in streams:
                ctype = stream.get("codec_type")
                if ctype == "video" and not stream.get("disposition", {}).get("attached_pic"):
                    info.has_video = True
                    info.width = int(stream.get("width") or info.width)
                    info.height = int(stream.get("height") or info.height)
                    info.video_codec = stream.get("codec_name", "")
                elif ctype == "audio":
                    info.has_audio = True
                    info.sample_rate = int(stream.get("sample_rate") or info.sample_rate)
                    info.channels = int(stream.get("channels") or info.channels)
                    info.audio_codec = stream.get("codec_name", "")
            if info.has_video:
                info.kind = "video"
            elif info.has_audio:
                info.kind = "audio"
            elif kind in {"audio", "video"}:
                info.kind = "binary"
        except Exception:
            pass

    if kind == "text":
        try:
            text = data.decode("utf-8")
            info.chars = len(text)
            info.lines = text.count("\n") + 1
            info.note = f"{info.chars:,} caractères • {info.lines:,} lignes".replace(",", " ")
        except Exception:
            try:
                text = data.decode("latin-1")
                info.chars = len(text)
                info.lines = text.count("\n") + 1
            except Exception:
                pass

    return info
