"""Codecs et chaînes sans perte."""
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

# ===== SECTION: LOSSLESS =====
def _lossless_level(mode: str) -> int:
    return {"Rapide": 6, "Équilibré": 9, "Maximum": 9}.get(mode, 9)


def compress_xz(data: bytes, mode: str = "Équilibré") -> bytes:
    n = len(data)
    if mode == "Rapide":
        preset = 6
    elif mode == "Maximum" and n <= 16 * 1024 * 1024:
        preset = 9 | lzma.PRESET_EXTREME
    else:
        preset = 9 if n <= 32 * 1024 * 1024 else 6
    return lzma.compress(data, preset=preset, format=lzma.FORMAT_XZ)


def decompress_xz(data: bytes) -> bytes:
    return lzma.decompress(data, format=lzma.FORMAT_XZ)


def compress_bz2(data: bytes, mode: str = "Équilibré") -> bytes:
    level = 9 if mode != "Rapide" else 6
    return bz2.compress(data, compresslevel=level)


def decompress_bz2(data: bytes) -> bytes:
    return bz2.decompress(data)


def compress_brotli(data: bytes, mode: str = "Équilibré") -> bytes:
    if not HAS_BROTLI:
        raise RuntimeError("module brotli absent")
    quality = {"Rapide": 6, "Équilibré": 9, "Maximum": 11}.get(mode, 9)
    if len(data) > 16 * 1024 * 1024 and quality > 9:
        quality = 9
    try:
        return brotli.compress(data, quality=quality, lgwin=24)
    except TypeError:
        return brotli.compress(data, quality=quality)


def decompress_brotli(data: bytes) -> bytes:
    if not HAS_BROTLI:
        raise RuntimeError("module brotli absent")
    return brotli.decompress(data)


def compress_lz4(data: bytes, mode: str = "Équilibré") -> bytes:
    if not HAS_LZ4:
        raise RuntimeError("module lz4 absent")
    level = 16 if mode != "Rapide" else 9
    try:
        return lz4f.compress(data, compression_level=level, block_linked=True)
    except TypeError:
        return lz4f.compress(data, compression_level=level)


def decompress_lz4(data: bytes) -> bytes:
    if not HAS_LZ4:
        raise RuntimeError("module lz4 absent")
    return lz4f.decompress(data)


def compress_7z(data: bytes, mode: str = "Équilibré") -> bytes:
    level = {"Rapide": 5, "Équilibré": 7, "Maximum": 9}.get(mode, 7)
    with tempfile.TemporaryDirectory() as td:
        inp = os.path.join(td, "data.bin")
        out = os.path.join(td, "archive.7z")
        with open(inp, "wb") as fh:
            fh.write(data)
        if SEVENZIP:
            p = run_cmd(
                [SEVENZIP, "a", "-t7z", f"-mx={level}", "-m0=lzma2", "-mmt=on", out, inp],
                timeout=900,
            )
            if p.returncode != 0:
                raise RuntimeError((p.stderr or p.stdout).decode("utf-8", "ignore")[:180] or "échec 7z")
        elif HAS_PY7ZR:
            try:
                with py7zr.SevenZipFile(out, "w") as archive:
                    archive.write(inp, arcname="data.bin")
            except Exception as exc:
                raise RuntimeError(f"échec py7zr: {exc}") from exc
        else:
            raise RuntimeError("7z/py7zr absent")
        with open(out, "rb") as fh:
            return fh.read()


def decompress_7z(data: bytes) -> bytes:
    with tempfile.TemporaryDirectory() as td:
        archive = os.path.join(td, "archive.7z")
        with open(archive, "wb") as fh:
            fh.write(data)
        if SEVENZIP:
            p = run_cmd([SEVENZIP, "x", "-so", archive], timeout=900)
            if p.returncode != 0:
                raise RuntimeError((p.stderr or p.stdout).decode("utf-8", "ignore")[:180] or "échec 7z")
            return p.stdout
        if HAS_PY7ZR:
            try:
                with py7zr.SevenZipFile(archive, "r") as z:
                    z.extractall(td)
            except Exception as exc:
                raise RuntimeError(f"échec py7zr: {exc}") from exc
            for root, _, files in os.walk(td):
                for name in files:
                    if name != "archive.7z":
                        with open(os.path.join(root, name), "rb") as fh:
                            return fh.read()
        raise RuntimeError("7z/py7zr absent")


LOSSLESS_CODECS: Dict[str, Dict[str, Any]] = {
    "7zip": {"name": "7-Zip", "compress": compress_7z, "decompress": decompress_7z, "ext": ".7z", "mime": "application/x-7z-compressed", "cmd": "7z x -so {file} > fichier_original"},
    "xz": {"name": "XZ", "compress": compress_xz, "decompress": decompress_xz, "ext": ".xz", "mime": "application/x-xz", "cmd": "xz -dc {file} > fichier_original"},
    "bzip2": {"name": "Bzip2", "compress": compress_bz2, "decompress": decompress_bz2, "ext": ".bz2", "mime": "application/x-bzip2", "cmd": "bzip2 -dc {file} > fichier_original"},
    "brotli": {"name": "Brotli", "compress": compress_brotli, "decompress": decompress_brotli, "ext": ".br", "mime": "application/x-brotli", "cmd": "python -c \"import brotli;open('fichier_original','wb').write(brotli.decompress(open('{file}','rb').read()))\""},
    "lz4": {"name": "LZ4", "compress": compress_lz4, "decompress": decompress_lz4, "ext": ".lz4", "mime": "application/x-lz4", "cmd": "python -c \"import lz4.frame as lz4f;open('fichier_original','wb').write(lz4f.decompress(open('{file}','rb').read()))\""},
}


def compress_chain(data: bytes, ids: Sequence[str], mode: str = "Équilibré") -> bytes:
    out = data
    for cid in ids:
        out = LOSSLESS_CODECS[cid]["compress"](out, mode)
    return out


def decompress_chain(data: bytes, ids: Sequence[str]) -> bytes:
    out = data
    for cid in reversed(ids):
        out = LOSSLESS_CODECS[cid]["decompress"](out)
    return out


def lossless_chain_label(ids: Sequence[str]) -> str:
    return " → ".join(LOSSLESS_CODECS[cid]["name"] for cid in ids)


DECOMPRESS_STREAM_CMDS = {
    "7zip": "7z x -so {file}",
    "xz": "xz -dc {file}",
    "bzip2": "bzip2 -dc {file}",
    "brotli": "python -c \"import brotli,sys;sys.stdout.buffer.write(brotli.decompress(sys.stdin.buffer.read()))\"",
    "lz4": "python -c \"import lz4.frame as lz4f,sys;sys.stdout.buffer.write(lz4f.decompress(sys.stdin.buffer.read()))\"",
}


def lossless_chain_cmd(ids: Sequence[str], filename: str) -> str:
    if len(ids) == 1:
        return LOSSLESS_CODECS[ids[0]]["cmd"].format(file=filename)
    lines = []
    current = filename
    steps = list(reversed(ids))
    for i, cid in enumerate(steps):
        target = "fichier_original" if i == len(steps) - 1 else f"etape_{i + 1}.bin"
        template = DECOMPRESS_STREAM_CMDS.get(cid, LOSSLESS_CODECS[cid]["cmd"])
        lines.append(f"{template.format(file=current)} > {target}")
        current = target
    return "\n".join(lines)


def lossy_decompress_cmd(kind: str, ext: str, techniques: Sequence[str], wrapped_brotli: bool = False) -> str:
    """Commande de décodage pour une sortie .bin avec perte (wrapper Brotli éventuel)."""
    lines: List[str] = []
    current = "fichier.bin"
    if wrapped_brotli:
        inner_ext = {"avif": ".avif", "jpegxl": ".jxl", "djvu": ".png", "png8": ".png"}.get(techniques[0], ".bin")
        target = f"contenu{inner_ext}"
        lines.append(
            f"python -c \"import brotli;open('{target}','wb').write(brotli.decompress(open('{current}','rb').read()))\""
        )
        current = target
    if kind == "image":
        if "djvu" in techniques and current.endswith(".djvu"):
            lines.append(f"ddjvu -format=png {current} sortie.png")
        else:
            lines.append(f"ffmpeg -i {current} -frames:v 1 -update 1 sortie.png")
    elif kind == "audio":
        lines.append(f"ffmpeg -i {current} sortie.wav")
    elif kind == "video":
        lines.append(f"ffmpeg -i {current} -c copy sortie.mkv")
    return "\n".join(lines)


def build_lossless_results(
    data: bytes,
    target: float,
    min_ssim: float,
    mode: str = "Équilibré",
    include_combos: bool = True,
    prefix: str = "",
    progress: Optional[Callable[[float, str], None]] = None,
) -> List[PipelineResult]:
    results: List[PipelineResult] = []
    chains: List[List[str]] = [[cid] for cid in LOSSLESS_IDS]
    if include_combos and len(data) <= 6 * 1024 * 1024:
        chains += [
            ["brotli", "xz"],
            ["xz", "brotli"],
            ["7zip", "brotli"],
            ["brotli", "7zip"],
            ["bzip2", "xz"],
            ["lz4", "xz"],
        ]

    # Pré-sélection : on ne paye le coût pleine taille que pour les meilleures
    # chaînes sur un échantillon représentatif (tête + queue).
    skipped_keys: set = set()
    if include_combos and len(data) >= LOSSLESS_PRESELECT_MIN_BYTES:
        head = data[:LOSSLESS_SAMPLE_BYTES]
        tail = data[-LOSSLESS_SAMPLE_BYTES:] if len(data) > LOSSLESS_SAMPLE_BYTES * 2 else b""
        sample = head + tail
        scored: List[Tuple[int, Tuple[str, ...]]] = []
        for ids in chains:
            try:
                scored.append((len(compress_chain(sample, ids, mode)), tuple(ids)))
            except Exception:
                scored.append((len(sample), tuple(ids)))
        scored.sort(key=lambda item: item[0])
        selected = set(key for _, key in scored[:LOSSLESS_TOP_K])
        skipped_keys = set(tuple(ids) for ids in chains) - selected

    # Une seule passe de hash sur la source : la reconstruction vérifiée est
    # bit-à-bit identique, donc tous les résultats partagent ce hash.
    source_hash = sha256_bytes(data) if data else hashlib.sha256(b"").hexdigest()
    total = max(1, len(chains))
    for idx, ids in enumerate(chains):
        label = lossless_chain_label(ids)
        if progress is not None:
            progress((idx + 0.05) / total, f"{label} · {idx + 1}/{total}")
        pipeline_id = prefix + "ll_" + "_".join(ids)
        if tuple(ids) in skipped_keys:
            results.append(PipelineResult(
                pipeline_id=pipeline_id, label=label, techniques=list(ids),
                family="Sans perte", kind="lossless", original_size=len(data),
                compressed_size=len(data), reduction_pct=0.0, duration_ms=0.0,
                output=b"", notes="Pré-sélection sur échantillon : chaîne non retenue pour le test pleine taille",
                success=True, lossless_verified=False, target_hit=False, ssim_ok=True,
                metrics_kind="bytes", extra={"chain": list(ids), "preselected_out": True},
            ))
            continue
        t0 = time.perf_counter()
        try:
            compressed = compress_chain(data, ids, mode)
            t_comp = (time.perf_counter() - t0) * 1000
            reduction = (1 - len(compressed) / max(1, len(data))) * 100
            # Un résultat plus gros que la source ne peut pas être retenu :
            # éviter la décompression et la comparaison complètes dans ce cas.
            if len(compressed) >= len(data):
                results.append(PipelineResult(
                    pipeline_id=pipeline_id, label=label, techniques=list(ids),
                    family="Sans perte", kind="lossless", original_size=len(data),
                    compressed_size=len(compressed), reduction_pct=reduction,
                    duration_ms=(time.perf_counter() - t0) * 1000, output=b"",
                    output_ext=".bin", output_mime="application/octet-stream",
                    notes=f"Mode {mode} • sans gain (taille >= original) • non vérifié",
                    success=True, lossless_verified=False, target_hit=False, ssim_ok=True,
                    metrics_kind="bytes",
                    extra={"chain": list(ids), "sha256": source_hash, "no_gain": True},
                ))
                continue
            reconstructed = decompress_chain(compressed, ids)
            if reconstructed != data:
                raise RuntimeError("reconstruction non identique")
            metrics = lossless_metrics()
            ext = LOSSLESS_CODECS[ids[0]]["ext"] if len(ids) == 1 else ".bin"
            mime = LOSSLESS_CODECS[ids[0]]["mime"] if len(ids) == 1 else "application/octet-stream"
            result = PipelineResult(
                pipeline_id=pipeline_id,
                label=label,
                techniques=list(ids),
                family="Sans perte",
                kind="lossless",
                original_size=len(data),
                compressed_size=len(compressed),
                reduction_pct=reduction,
                duration_ms=(time.perf_counter() - t0) * 1000,
                output=compressed,
                output_ext=ext,
                output_mime=mime,
                notes=f"Mode {mode} • vérifié bit-à-bit • {t_comp:.0f} ms compression",
                success=True,
                lossless_verified=True,
                target_hit=reduction >= target * 100,
                ssim_ok=True,
                metrics_kind="bytes",
                extra={
                    "chain": list(ids),
                    "sha256": source_hash,
                    "decompress_cmd": lossless_chain_cmd(ids, "fichier.bin"),
                },
            )
            result.mse = metrics["mse"]
            result.mae = metrics["mae"]
            result.psnr = metrics["psnr"]
            result.snr = metrics["snr"]
            result.ssim = metrics["ssim"]
            results.append(result)
        except Exception as exc:
            available, engine = technique_available(ids[0]) if len(ids) == 1 else (True, "")
            results.append(PipelineResult(
                pipeline_id=pipeline_id,
                label=label,
                techniques=list(ids),
                family="Sans perte",
                kind="lossless",
                original_size=len(data),
                compressed_size=len(data),
                reduction_pct=0.0,
                duration_ms=(time.perf_counter() - t0) * 1000,
                notes=(f"{engine} • " if engine else "") + str(exc)[:220],
                success=False,
                lossless_verified=False,
                target_hit=False,
                ssim_ok=False,
                metrics_kind="bytes",
                extra={"chain": list(ids), "error": str(exc)},
            ))
    return results
