"""Constantes, techniques et dépendances optionnelles."""
from __future__ import annotations

import base64
import bz2
import csv
import hashlib
import html
import io
import json
import lzma
import math
import mimetypes
import os
import re
import shutil
import subprocess
import tempfile
import threading
import time
import zipfile
from dataclasses import dataclass, field
from functools import lru_cache
from pathlib import Path
from typing import Any, Callable, Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np
import streamlit as st

# ---------------------------------------------------------------------------
# Dépendances optionnelles
# ---------------------------------------------------------------------------
HAS_BROTLI = False
HAS_LZ4 = False
HAS_PIL = False
HAS_PY7ZR = False
HAS_SKIMAGE = False
HAS_SCIPY = False
HAS_SCIPY_SIGNAL = False
HAS_CJB2 = False
HAS_DDJVU = False

try:
    import brotli  # type: ignore
    HAS_BROTLI = True
except Exception:
    pass

try:
    import lz4.frame as lz4f  # type: ignore
    HAS_LZ4 = True
except Exception:
    pass

try:
    from PIL import Image, ImageOps  # type: ignore
    HAS_PIL = True
    # Les images très lourdes sont acceptées à pleine résolution.
    # La limite reste élevée pour couvrir les gros BMP, tout en bloquant les bombs.
    Image.MAX_IMAGE_PIXELS = 200_000_000
except Exception:
    pass

try:
    import py7zr  # type: ignore
    HAS_PY7ZR = True
except Exception:
    pass

try:
    from skimage.metrics import structural_similarity as skimage_ssim  # type: ignore
    HAS_SKIMAGE = True
except Exception:
    pass

try:
    from scipy.ndimage import uniform_filter  # type: ignore
    HAS_SCIPY = True
except Exception:
    pass

try:
    from scipy.signal import correlate as scipy_correlate, stft as scipy_stft  # type: ignore
    HAS_SCIPY_SIGNAL = True
except Exception:
    pass

FFMPEG = shutil.which("ffmpeg")
FFPROBE = shutil.which("ffprobe")
SEVENZIP = shutil.which("7z") or shutil.which("7za") or shutil.which("7zr")
HAS_CJB2 = shutil.which("cjb2") is not None
HAS_DDJVU = shutil.which("ddjvu") is not None

APP_NAME = "CodecScope"
# Limite d'upload : 1 Go (1024 Mo). Doit rester alignée avec
# `server.maxUploadSize` dans `.streamlit/config.toml`, sinon Streamlit bloque
# le fichier avant même que cette vérification Python ne soit atteinte.
MAX_UPLOAD_MB = 1024
# Vidéo : la durée COMPLÈTE est toujours compressée (plus d'échantillon tronqué).
# Pour rester rapide quelle que soit la durée, la recherche des meilleurs réglages
# (CRF / résolution) se fait sur des « sondes » : quelques extraits répartis sur
# toute la vidéo (~32 s au total). Le résultat est ensuite encodé en entier puis
# vérifié sur des images réparties sur toute la durée, et corrigé si besoin.
VIDEO_PROBE_TOTAL_SECONDS = 32.0
VIDEO_PROBE_MIN_SEG_SECONDS = 4.0
VIDEO_PROBE_MAX_SEG_SECONDS = 12.0
VIDEO_PROBE_MIN_SEGMENTS = 3
VIDEO_PROBE_MAX_SEGMENTS = 8
VIDEO_SSIM_SAFETY_MARGIN = 0.004  # marge appliquée sur la sonde (vidéo longue)
# Marge de réduction laissée à la piste audio avant d'arrêter la recherche CRF.
VIDEO_SEARCH_EARLY_MARGIN_PCT = 3.0
# Sonde courte : même les vidéos de ~20 s sont réglées sur un extrait de ~12 s
# réparti en 2 zones, puis encodées en entier une seule fois. Cela évite des
# dizaines d'encodages complets pendant la recherche.
VIDEO_SHORT_PROBE_SEGMENTS = 2
VIDEO_SHORT_PROBE_SEG_SECONDS = 6.0
VIDEO_SHORT_PROBE_MIN_SECONDS = 8.0
# Codecs indépendants : la sonde et la finalisation tournent en parallèle borné.
# Un processus FFmpeg utilise lui-même plusieurs threads ; on limite donc le
# nombre de processus pour ne pas saturer le CPU.
VIDEO_PROBE_WORKERS = 3
VIDEO_FINAL_WORKERS = 2
AUDIO_CODEC_WORKERS = 2
VIDEO_JOB_THREADS = max(1, min(2, (os.cpu_count() or 2) // 2))
# Trois processus de sonde en parallèle : un thread chacun suffit et évite de
# saturation le CPU (le total reste proche du nombre de cœurs).
VIDEO_PROBE_THREADS = 1

# Optimisations grandes images : au-delà de ces seuils, une copie de travail
# réduite est utilisée pour garder l'analyse rapide et peu gourmande en mémoire.
# Images : la résolution ORIGINALE est toujours conservée dans la sortie compressée.
# Au-delà de ces seuils, on ne réduit plus l'image : on cherche les réglages (CRF /
# distance) sur une mosaïque de zones à pleine résolution, puis on encode l'image
# entière, on vérifie le SSIM et on corrige une fois si besoin.
IMAGE_FAST_THRESHOLD_MB = 24
IMAGE_FAST_THRESHOLD_PIXELS = 5_000_000
IMAGE_PROBE_CROP = 640               # côté de chaque zone de la mosaïque de sonde
IMAGE_SSIM_SAFETY_MARGIN = 0.003     # marge sur la sonde (le contenu des zones diffère de l'ensemble)
IMAGE_NATIVE_CROPS_GRID = 3          # grille 3×3 de zones comparées à pleine résolution
IMAGE_NATIVE_CROP_SIZE = 384
IMAGE_SKIP_IDENTICAL_PIXELS = 12_000_000  # au-delà, pas de test d'égalité pixel à pixel (mémoire)
# Au-delà, les codecs sans perte coûteraient plusieurs minutes : on privilégie
# les codecs image (avec perte) et on l'indique clairement à l'utilisateur.
IMAGE_LOSSLESS_MAX_MB = 24

# Audio : métriques sur toute la durée, avec un échantillonnage raisonnable
# pour les fichiers très longs (la compression, elle, reste toujours complète).
AUDIO_LONG_THRESHOLD_SECONDS = 300
AUDIO_LONG_THRESHOLD_MB = 24
AUDIO_LOSSLESS_MAX_MB = 24
AUDIO_LOSSLESS_MAX_SECONDS = 300
AUDIO_METRIC_SEGMENTS = 12
AUDIO_METRIC_SEGMENT_SECONDS = 8.0
AUDIO_VERY_LONG_THRESHOLD_SECONDS = 1800
AUDIO_VERY_LONG_THRESHOLD_MB = 100
# Audio long : deux débits représentatifs par codec (le plus compressé et un
# débit moyen). DTS est testé en mono 192 kb/s (le stéréo exige 384 kb/s).
# La durée encodée reste complète dans tous les cas.
AUDIO_LONG_BITRATES: Dict[str, List[float]] = {
    "opus": [24, 64],
    "wma": [48, 96],
    "ac3": [96, 192],
    "dts": [192],
    "amr": [8, 16],
}
# Piste audio d'une vidéo : la taille du fichier final est critique, donc on
# teste un débit intermédiaire (souvent 32 kb/s mono pour Opus) avant de passer
# à un débit plus élevé. Le premier débit respectant le SSIM est conservé.
VIDEO_AUDIO_BITRATES: Dict[str, List[float]] = {
    "opus": [24, 32, 48, 64],
    "wma": [48, 64, 96],
    "ac3": [96, 128, 192],
    "dts": [192],
    "amr": [8, 12, 16],
}

# ---------------------------------------------------------------------------
# Les 17 techniques du défi
# ---------------------------------------------------------------------------
TECHNIQUES: List[Dict[str, Any]] = [
    {
        "id": "7zip", "name": "7-Zip", "short": "7z", "family": "Sans perte",
        "kind": "lossless", "icon": "🗜️", "targets": ["text", "binary", "image", "audio", "video"],
        "desc": "Archive 7z, LZMA2, dictionnaire important. Excellent sur les textes.",
    },
    {
        "id": "xz", "name": "XZ", "short": "xz", "family": "Sans perte",
        "kind": "lossless", "icon": "📦", "targets": ["text", "binary", "image", "audio", "video"],
        "desc": "LZMA2 en conteneur XZ, très bon ratio sur les données structurées.",
    },
    {
        "id": "bzip2", "name": "Bzip2", "short": "bz2", "family": "Sans perte",
        "kind": "lossless", "icon": "🧱", "targets": ["text", "binary", "image", "audio", "video"],
        "desc": "BWT + Huffman, robuste sur les textes et les logs.",
    },
    {
        "id": "brotli", "name": "Brotli", "short": "br", "family": "Sans perte",
        "kind": "lossless", "icon": "🌐", "targets": ["text", "binary", "image", "audio", "video"],
        "desc": "Dictionnaire web intégré, excellent sur HTML/CSS/JS/JSON.",
    },
    {
        "id": "lz4", "name": "LZ4", "short": "lz4", "family": "Sans perte",
        "kind": "lossless", "icon": "⚡", "targets": ["text", "binary", "image", "audio", "video"],
        "desc": "Compression/décompression très rapide, ratio plus faible.",
    },
    {
        "id": "opus", "name": "Opus", "short": "opus", "family": "Audio",
        "kind": "lossy", "icon": "🎧", "targets": ["audio", "video"],
        "desc": "Codec audio moderne, très efficace à bas et moyen débit.",
    },
    {
        "id": "wma", "name": "WMA", "short": "wma", "family": "Audio",
        "kind": "lossy", "icon": "🎵", "targets": ["audio", "video"],
        "desc": "Windows Media Audio, compatible, bon ratio sur la parole.",
    },
    {
        "id": "ac3", "name": "AC-3", "short": "ac3", "family": "Audio",
        "kind": "lossy", "icon": "🔊", "targets": ["audio", "video"],
        "desc": "Dolby Digital, multicanal, standard vidéo.",
    },
    {
        "id": "dts", "name": "DTS", "short": "dts", "family": "Audio",
        "kind": "lossy", "icon": "🎼", "targets": ["audio", "video"],
        "desc": "DTS Coherent Acoustics (encodeur expérimental FFmpeg).",
    },
    {
        "id": "amr", "name": "AMR-NB", "short": "amr", "family": "Audio",
        "kind": "lossy", "icon": "📞", "targets": ["audio", "video"],
        "desc": "AMR narrowband, débit très faible, pour la voix.",
    },
    {
        "id": "avif", "name": "AVIF", "short": "avif", "family": "Image",
        "kind": "lossy", "icon": "🖼️", "targets": ["image"],
        "desc": "AV1 intra, très bon ratio et bonne qualité perçue.",
    },
    {
        "id": "djvu", "name": "DjVu", "short": "djvu", "family": "Image",
        "kind": "lossy", "icon": "📄", "targets": ["image"],
        "desc": "Format document (scans, texte). Fallback document si encodeur absent.",
    },
    {
        "id": "vp9", "name": "VP9", "short": "vp9", "family": "Vidéo",
        "kind": "lossy", "icon": "🎬", "targets": ["video"],
        "desc": "Codec vidéo ouvert, très bon compromis qualité/taille.",
    },
    {
        "id": "jpegxl", "name": "JPEG XL / JPEG XC", "short": "jxl", "family": "Image",
        "kind": "lossy", "icon": "✨", "targets": ["image"],
        "desc": "JPEG XL (nommé JPEG XC dans le brief), successeur du JPEG.",
    },
    {
        "id": "png8", "name": "PNG-8", "short": "png8", "family": "Image",
        "kind": "lossy", "icon": "🎨", "targets": ["image"],
        "desc": "Palette 256/128/64/32/16 couleurs, sans perte si <= 256 couleurs.",
    },
    {
        "id": "h265", "name": "H.265 / HEVC", "short": "h265", "family": "Vidéo",
        "kind": "lossy", "icon": "📹", "targets": ["video"],
        "desc": "HEVC, très bon ratio, encodeur x265.",
    },
    {
        "id": "vp8", "name": "VP8", "short": "vp8", "family": "Vidéo",
        "kind": "lossy", "icon": "🎥", "targets": ["video"],
        "desc": "Codec vidéo ouvert, compatible WebM.",
    },
]
TECHNIQUE_BY_ID = {t["id"]: t for t in TECHNIQUES}
LOSSLESS_IDS = ["7zip", "xz", "bzip2", "brotli", "lz4"]
# Pré-sélection des chaînes sans perte sur un échantillon avant le pleine taille.
LOSSLESS_SAMPLE_BYTES = 262144
LOSSLESS_TOP_K = 3
LOSSLESS_PRESELECT_MIN_BYTES = 1024 * 1024
AUDIO_IDS = ["opus", "wma", "ac3", "dts", "amr"]
IMAGE_IDS = ["avif", "djvu", "jpegxl", "png8"]
VIDEO_IDS = ["vp9", "h265", "vp8"]

IMAGE_EXTS = {".png", ".jpg", ".jpeg", ".webp", ".bmp", ".tif", ".tiff", ".gif", ".avif", ".jxl", ".ico", ".ppm", ".pgm", ".pbm"}
AUDIO_EXTS = {".wav", ".mp3", ".flac", ".ogg", ".oga", ".opus", ".m4a", ".aac", ".wma", ".ac3", ".dts", ".amr", ".aiff", ".aif", ".ape", ".wv"}
VIDEO_EXTS = {".mp4", ".mkv", ".avi", ".mov", ".webm", ".m4v", ".wmv", ".flv", ".mpg", ".mpeg", ".ts", ".m2ts", ".3gp", ".ogv"}
TEXT_EXTS = {".txt", ".md", ".csv", ".tsv", ".json", ".xml", ".html", ".htm", ".css", ".js", ".ts", ".py", ".c", ".h", ".cpp", ".hpp", ".java", ".rs", ".go", ".rb", ".php", ".sh", ".sql", ".yaml", ".yml", ".toml", ".ini", ".cfg", ".log", ".srt", ".vtt", ".tex", ".r", ".m", ".swift", ".kt", ".scala", ".pl", ".lua"}
