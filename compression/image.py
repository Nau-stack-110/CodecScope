"""Pipelines image avec perte et sans perte."""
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
from dataclasses import dataclass, field, replace
from functools import lru_cache
from typing import Any, Callable, Dict, Iterable, List, Optional, Sequence, Tuple
import numpy as np
from .config import *
from .models import *
from .utils import *
from .metrics import *
from .lossless import *
from .metrics import _has_alpha

# ===== SECTION: IMAGE =====
def pick_best_variant(variants: Sequence[PipelineResult], target: float, min_ssim: float) -> Optional[PipelineResult]:
    valid = [v for v in variants if v.success]
    if not valid:
        return None
    ok = [v for v in valid if v.kind == "lossless" or v.ssim >= min_ssim]
    pool = ok or valid
    hit = [v for v in pool if v.reduction_pct >= target * 100]
    if hit:
        pool = hit
    if ok:
        pool.sort(key=lambda r: (r.reduction_pct, r.ssim, -r.duration_ms), reverse=True)
    else:
        pool.sort(key=lambda r: (r.ssim, r.reduction_pct), reverse=True)
    return pool[0]


def pick_video_variant(
    variants: Sequence[PipelineResult],
    target: float,
    min_ssim: float,
    audio_budget: int = 0,
) -> Optional[PipelineResult]:
    """Comme pick_best_variant, mais la cible porte sur le fichier final muxé.

    La taille audio réajoutée au muxage peut représenter 10 à 20 % du fichier :
    l'ignorer ferait choisir un CRF trop conservateur (objectif manqué).
    """
    valid = [v for v in variants if v.success]
    if not valid:
        return None
    ok = [v for v in valid if v.kind == "lossless" or v.ssim >= min_ssim]
    pool = ok or valid

    def final_reduction(v: PipelineResult) -> float:
        return (1 - (v.compressed_size + audio_budget) / max(1, v.original_size)) * 100

    hit = [v for v in pool if final_reduction(v) >= target * 100]
    if hit:
        pool = hit
    if ok:
        pool.sort(key=lambda r: (final_reduction(r), r.ssim, -r.duration_ms), reverse=True)
    else:
        pool.sort(key=lambda r: (r.ssim, final_reduction(r)), reverse=True)
    return pool[0]


def make_failure_result(
    pipeline_id: str,
    label: str,
    techniques: Sequence[str],
    family: str,
    kind: str,
    original_size: int,
    note: str,
    metrics_kind: str = "bytes",
    ext: str = ".bin",
    mime: str = "application/octet-stream",
) -> PipelineResult:
    return PipelineResult(
        pipeline_id=pipeline_id,
        label=label,
        techniques=list(techniques),
        family=family,
        kind=kind,
        original_size=original_size,
        compressed_size=original_size,
        reduction_pct=0.0,
        notes=note[:260],
        success=False,
        lossless_verified=False,
        target_hit=False,
        ssim_ok=False,
        metrics_kind=metrics_kind,
        output_ext=ext,
        output_mime=mime,
        extra={"error": note},
    )


def image_to_png_bytes(img: "Image.Image", max_dim: int = 0) -> bytes:
    """PNG d'aperçu ; max_dim limite la taille pour les images volumineuses."""
    work = img
    if max_dim and max(img.size) > max_dim:
        work = img.copy()
        work.thumbnail((max_dim, max_dim), Image.Resampling.LANCZOS)
    buf = io.BytesIO()
    to_rgb_image(work).save(buf, format="PNG")
    return buf.getvalue()


def _ffmpeg_downscale_image(data: bytes, ext: str, max_dim: int, temp_dir: str) -> Optional["Image.Image"]:
    """Décode une image via FFmpeg. max_dim <= 0 : pleine résolution (aucune réduction)."""
    if not FFMPEG:
        return None
    inp = write_temp(data, ext or ".png", temp_dir)
    out = os.path.join(temp_dir, "working.png")
    cmd = [FFMPEG, "-y", "-v", "error", "-nostdin", "-i", inp, "-frames:v", "1"]
    if max_dim and max_dim > 0:
        cmd += ["-vf", f"scale=w={max_dim}:h={max_dim}:force_original_aspect_ratio=decrease"]
    cmd.append(out)
    try:
        p = run_cmd(cmd, timeout=600)
        if p.returncode != 0 or not os.path.exists(out):
            return None
        img = Image.open(out)
        img.load()
        return img
    except Exception:
        return None


def prepare_image_working(
    data: bytes, info: MediaInfo, temp_dir: str
) -> Tuple[Optional["Image.Image"], bool, str]:
    """Charge l'image À SA RÉSOLUTION D'ORIGINE (jamais de réduction).
    Le 2e élément retourné (resized) est conservé pour compatibilité : toujours False."""
    if not HAS_PIL:
        return None, False, ""
    try:
        img = ImageOps.exif_transpose(Image.open(io.BytesIO(data)))
        img.load()
    except Exception:
        img = _ffmpeg_downscale_image(data, info.extension, 0, temp_dir)
        if img is None:
            return None, False, "Image illisible."
        return img, False, f"Image décodée via FFmpeg à sa résolution d'origine ({img.width}×{img.height} px)."
    return img, False, ""


def attach_image_preview(r: PipelineResult) -> PipelineResult:
    """Génère l'aperçu PNG d'un résultat image à la demande (coût évité sur les variantes)."""
    if r.preview_bytes or not r.success or not r.output:
        return r
    try:
        if r.kind == "lossless" and all(t in LOSSLESS_CODECS for t in r.techniques):
            raw = decompress_chain(r.output, r.techniques)
        elif r.extra.get("wrapped_brotli"):
            raw = decompress_brotli(r.output)
        else:
            raw = r.output
        img = decode_image_bytes(raw)
        if img is not None:
            r.preview_bytes = image_to_png_bytes(img, max_dim=1600)
            r.preview_mime = "image/png"
    except Exception:
        pass
    return r


def quantize_png8(img: "Image.Image", colors: int, grayscale: bool = False, binarize: bool = False, dither: bool = False, method: str = "MEDIANCUT") -> bytes:
    if binarize:
        gray = img.convert("L")
        bilevel = gray.point(lambda p: 255 if p >= 128 else 0, mode="1")
        buf = io.BytesIO()
        bilevel.save(buf, format="PNG", optimize=True)
        return buf.getvalue()
    dither_mode = Image.Dither.FLOYDSTEINBERG if dither else Image.Dither.NONE
    method_map = {
        "MEDIANCUT": Image.Quantize.MEDIANCUT,
        "MAXCOVERAGE": Image.Quantize.MAXCOVERAGE,
        "FASTOCTREE": Image.Quantize.FASTOCTREE,
    }
    qmethod = method_map.get(method.upper(), Image.Quantize.MEDIANCUT)
    if grayscale:
        work = img.convert("L")
        q = work.quantize(colors=max(2, min(256, colors)), method=qmethod, dither=dither_mode)
    elif _has_alpha(img):
        # Seul FASTOCTREE accepte le RGBA ; il conserve une alpha approximative.
        work = img.convert("RGBA")
        q = work.quantize(colors=max(2, min(256, colors)), method=Image.Quantize.FASTOCTREE, dither=dither_mode)
    else:
        work = img.convert("RGB")
        q = work.quantize(colors=max(2, min(256, colors)), method=qmethod, dither=dither_mode)
    buf = io.BytesIO()
    q.save(buf, format="PNG", optimize=True)
    return buf.getvalue()


def is_document_like(img: "Image.Image") -> bool:
    try:
        small = img.convert("RGB")
        small.thumbnail((320, 320))
        arr = np.asarray(small, dtype=np.float32)
        colorfulness = float(np.mean(np.abs(arr[:, :, 0] - arr[:, :, 1]) + np.abs(arr[:, :, 1] - arr[:, :, 2]) + np.abs(arr[:, :, 0] - arr[:, :, 2])))
        luma = 0.299 * arr[:, :, 0] + 0.587 * arr[:, :, 1] + 0.114 * arr[:, :, 2]
        return colorfulness < 28.0 and float(luma.std()) > 28.0
    except Exception:
        return False


def image_encode_timeout(pixels: int) -> int:
    return int(max(240, min(3600, pixels / 1e6 * 30)))


def ffmpeg_encode_avif(input_path: str, output_path: str, crf: int, timeout: int = 240) -> bytes:
    cmd = [
        FFMPEG, "-y", "-v", "error", "-nostdin", "-i", input_path, "-frames:v", "1",
        "-c:v", "libaom-av1", "-still-picture", "1", "-crf", str(crf),
        "-cpu-used", "8", "-row-mt", "1", "-pix_fmt", "yuv420p", "-f", "avif", output_path,
    ]
    p = run_cmd(cmd, timeout=timeout)
    if p.returncode != 0:
        raise RuntimeError((p.stderr or p.stdout).decode("utf-8", "ignore")[:220] or "échec AVIF")
    with open(output_path, "rb") as fh:
        return fh.read()


def ffmpeg_encode_jxl(input_path: str, output_path: str, distance: float, effort: Optional[int] = None, timeout: int = 240) -> bytes:
    cmd = [
        FFMPEG, "-y", "-v", "error", "-nostdin", "-i", input_path, "-frames:v", "1",
        "-c:v", "libjxl", "-distance", str(distance),
    ]
    if effort is not None:
        cmd += ["-effort", str(int(effort))]
    cmd.append(output_path)
    p = run_cmd(cmd, timeout=timeout)
    if p.returncode != 0:
        raise RuntimeError((p.stderr or p.stdout).decode("utf-8", "ignore")[:220] or "échec JPEG XL")
    with open(output_path, "rb") as fh:
        return fh.read()


def _decode_any_image_bytes(compressed: bytes, wrapped_brotli: bool) -> Optional["Image.Image"]:
    raw = compressed
    if wrapped_brotli:
        try:
            raw = decompress_brotli(compressed)
        except Exception:
            return None
    return decode_image_bytes(raw)


def _make_image_result(
    tid: str,
    label: str,
    techniques: Sequence[str],
    compressed: bytes,
    img: "Image.Image",
    setting: str,
    mode: str,
    wrapped_brotli: bool = False,
    output_ext: str = ".bin",
    output_mime: str = "application/octet-stream",
    notes: str = "",
    original_size: int = 0,
    skip_identical: bool = False,
) -> Optional[PipelineResult]:
    t0 = time.perf_counter()
    comp_img = _decode_any_image_bytes(compressed, wrapped_brotli)
    if comp_img is None:
        return None
    try:
        metrics = image_metrics_pil(img, comp_img)
    except Exception:
        return None
    has_alpha = _has_alpha(img)
    skip_identical = skip_identical or (img.width * img.height > IMAGE_SKIP_IDENTICAL_PIXELS)
    if skip_identical:
        orig_arr = comp_arr = None
        pixel_identical = False
    else:
        orig_arr = np.asarray(img.convert("RGBA"), dtype=np.uint8)
        comp_arr = np.asarray(comp_img.convert("RGBA").resize(img.size, Image.Resampling.BICUBIC), dtype=np.uint8)
        pixel_identical = orig_arr.shape == comp_arr.shape and np.array_equal(orig_arr, comp_arr)
    kind = "lossless" if pixel_identical else "lossy"
    reduction = (1 - len(compressed) / max(1, original_size)) * 100 if original_size else 0.0
    pid = re.sub(r"[^A-Za-z0-9._-]+", "_", f"img_{tid}_{setting}")
    alpha_lost = False
    if has_alpha:
        if not _has_alpha(comp_img):
            alpha_lost = True
        elif orig_arr is None or comp_arr is None:
            alpha_lost = False
        else:
            alpha_diff = np.abs(
                orig_arr[:, :, 3].astype(np.int16) - comp_arr[:, :, 3].astype(np.int16)
            )
            alpha_lost = float(alpha_diff.mean()) > 2.0
    note_text = notes or f"{setting} • mode {mode}"
    if alpha_lost:
        note_text += " • alpha non préservé"
    result = PipelineResult(
        pipeline_id=pid,
        label=label,
        techniques=list(techniques),
        family="Image",
        kind=kind,
        original_size=original_size,
        compressed_size=len(compressed),
        reduction_pct=reduction,
        mse=metrics["mse"],
        mae=metrics["mae"],
        psnr=metrics["psnr"],
        snr=metrics["snr"],
        ssim=metrics["ssim"],
        duration_ms=(time.perf_counter() - t0) * 1000,
        output=compressed,
        output_ext=output_ext,
        output_mime=output_mime,
        preview_bytes=b"",
        preview_mime="",
        notes=note_text,
        success=True,
        lossless_verified=pixel_identical,
        target_hit=False,
        ssim_ok=(kind == "lossless" or metrics["ssim"] >= 0.0),
        metrics_kind="image",
        extra={
            "setting": setting, "wrapped_brotli": wrapped_brotli,
            "pixel_identical": pixel_identical, "alpha_lost": alpha_lost,
            "decompress_cmd": lossy_decompress_cmd("image", output_ext, techniques, wrapped_brotli),
        },
    )
    return result


def _image_probe_mosaic(img: "Image.Image", crop: int = IMAGE_PROBE_CROP) -> "Image.Image":
    """Mosaïque 2×2 de zones prises À PLEINE RÉSOLUTION à 4 endroits de l'image."""
    src = img.convert("RGBA") if _has_alpha(img) else img.convert("RGB")
    w, h = src.size
    cw, ch = min(crop, w), min(crop, h)
    mosaic = Image.new(src.mode, (cw * 2, ch * 2))
    for k, (fx, fy) in enumerate([(0.22, 0.25), (0.72, 0.20), (0.28, 0.74), (0.75, 0.72)]):
        x0, y0 = int((w - cw) * fx), int((h - ch) * fy)
        mosaic.paste(src.crop((x0, y0, x0 + cw, y0 + ch)), ((k % 2) * cw, (k // 2) * ch))
    return mosaic


def _search_and_encode_large_image(
    tid: str,
    name: str,
    setting_fmt: str,
    values: Sequence[float],
    encode_fn: Any,
    img: "Image.Image",
    input_path: str,
    td: str,
    original_size: int,
    target: float,
    min_ssim: float,
    mode: str,
    engine: str,
    ext: str,
    mime: str,
    progress: Optional[Callable[[float, str], None]] = None,
) -> Optional[PipelineResult]:
    """Grandes images SANS réduction de résolution.
    1) bisection du réglage (values : du moins au plus compressé) sur une mosaïque pleine résolution ;
    2) encodage de l'image ENTIÈRE avec le réglage retenu ;
    3) vérification SSIM (global + zones pleine résolution) et correction (max 2 fois)."""
    thr = min(0.9999, min_ssim + IMAGE_SSIM_SAFETY_MARGIN)
    steps = {"Rapide": 4, "Maximum": 6}.get(mode, 5)
    probe = _image_probe_mosaic(img)
    probe_path = os.path.join(td, f"probe_{tid}.png")
    probe.save(probe_path, format="PNG")
    cache: Dict[int, Optional[float]] = {}

    def probe_ssim(idx: int) -> Optional[float]:
        if idx in cache:
            return cache[idx]
        if progress is not None:
            progress(0.05 + 0.35 * (len(cache) / max(1, steps)), f"Sonde {name} · réglage {idx + 1}/{len(values)}")
        try:
            out = os.path.join(td, f"probe_{tid}_{idx}{ext}")
            raw = encode_fn(probe_path, out, values[idx])
            comp = decode_image_bytes(raw)
            val = image_metrics_pil(probe, comp)["ssim"] if comp is not None else None
        except Exception:
            val = None
        cache[idx] = val
        return val

    def search(thr_probe: float) -> Optional[int]:
        """Plus grand indice (= plus compressé) dont le SSIM de sonde atteint thr_probe."""
        lo, hi, best = 0, len(values) - 1, None
        for _ in range(steps):
            if lo > hi:
                break
            mid = (lo + hi) // 2
            v = probe_ssim(mid)
            if v is None:
                break
            if v >= thr_probe:
                best, lo = mid, mid + 1
            else:
                hi = mid - 1
        return best

    first = search(thr)
    idx = first if first is not None else 0

    attempts: List[PipelineResult] = []
    tried = set()
    max_attempts = 4 if img.width * img.height <= 25_000_000 else 3
    for attempt in range(max_attempts):
        tried.add(idx)
        value = values[idx]
        label = f"{name} {setting_fmt.format(value)}"
        if progress is not None:
            progress(min(0.95, 0.45 + 0.5 * attempt / max(1, max_attempts - 1)), f"Encodage complet {name} · essai {attempt + 1}/{max_attempts}")
        try:
            out = os.path.join(td, f"full_{tid}_{idx}{ext}")
            raw = encode_fn(input_path, out, value)
        except Exception:
            break
        r = _make_image_result(tid, label, [tid], raw, img, setting_fmt.format(value), mode, False, ext, mime,
                               original_size=original_size, skip_identical=True)
        if r is None:
            break
        r.original_size = original_size
        r.reduction_pct = (1 - r.compressed_size / max(1, original_size)) * 100
        r.target_hit = r.reduction_pct >= target * 100
        r.ssim_ok = r.kind == "lossless" or r.ssim >= min_ssim
        r.notes = (f"{label} • {engine} • résolution d'origine {img.width}×{img.height} conservée • "
                   f"réglage choisi sur mosaïque pleine résolution, image entière vérifiée"
                   + (f" • corrigé ({attempt} essai(s))" if attempt else ""))
        r.extra["original_size"] = original_size
        r.extra["full_resolution"] = f"{img.width}x{img.height}"
        attempts.append(r)

        # Écart mesuré entre la sonde et l'image entière : on recale la recherche dessus
        # (l'écart n'est pas constant : on peut recaler à chaque essai).
        good_enough = r.ssim >= min_ssim and (r.target_hit or r.ssim - min_ssim < 0.008)
        if attempt < max_attempts - 1 and not good_enough:
            p0 = probe_ssim(idx)
            if p0 is not None and abs(r.ssim - p0) > 0.004:
                offset = r.ssim - p0
                new_idx = search(min(0.9999, min_ssim + IMAGE_SSIM_SAFETY_MARGIN - offset))
                if new_idx is not None and new_idx != idx and new_idx not in tried:
                    idx = new_idx
                    continue
        if r.ssim >= min_ssim:
            slack = r.ssim - min_ssim
            if r.target_hit or slack < 0.008:
                break
            nxt = min(len(values) - 1, idx + (2 if slack > 0.02 else 1))
        else:
            gap = min_ssim - r.ssim
            nxt = max(0, idx - max(1, int(math.ceil(gap / 0.004))))
        if nxt == idx or nxt in tried:
            break
        idx = nxt
    return pick_best_variant(attempts, target, min_ssim)


def _derive_brotli_result(
    base: Optional[PipelineResult], payload: bytes, label: str,
    techniques: Sequence[str], ext: str, mime: str,
) -> Optional[PipelineResult]:
    """Dérive la variante Brotli sans re-décoder ni re-calculer les métriques."""
    if base is None:
        return None
    wrapped = replace(base)
    wrapped.pipeline_id = base.pipeline_id + "_brotli"
    wrapped.label = label
    wrapped.techniques = list(techniques)
    wrapped.output = payload
    wrapped.compressed_size = len(payload)
    wrapped.reduction_pct = (1 - len(payload) / max(1, base.original_size)) * 100
    wrapped.output_ext = ext
    wrapped.output_mime = mime
    wrapped.notes = base.notes.replace(base.label, label, 1) + " • wrapper Brotli (métriques partagées)"
    wrapped.extra = dict(base.extra)
    wrapped.extra["wrapped_brotli"] = True
    wrapped.extra["original_size"] = base.original_size
    return wrapped


def build_image_codec_results(
    input_path: str,
    img: "Image.Image",
    original_size: int,
    target: float,
    min_ssim: float,
    mode: str = "Équilibré",
    fast: bool = False,
    progress: Optional[Callable[[float, str], None]] = None,
) -> List[PipelineResult]:
    if not HAS_PIL:
        return [
            make_failure_result(f"img_{tid}", TECHNIQUE_BY_ID[tid]["name"], [tid], "Image", "lossy", original_size, "Pillow absent", metrics_kind="image")
            for tid in IMAGE_IDS
        ]

    document_like = is_document_like(img)
    results: List[PipelineResult] = []
    img_timeout = image_encode_timeout(img.width * img.height)

    if fast:
        # Peu de variantes sur les grandes images : une qualité representative par codec.
        if mode == "Maximum":
            avif_crfs = [34, 42]
            jxl_distances = [1.2, 2.0]
            png8_colors = [64, 128]
        else:
            avif_crfs = [40]
            jxl_distances = [2.0]
            png8_colors = [128]
        png8_methods = ["FASTOCTREE"]
        djvu_variants: List[Tuple[str, bool, int, bool]] = [("couleur 64", False, 64, False)]
    else:
        avif_crfs = {"Rapide": [32, 40], "Équilibré": [26, 34, 42], "Maximum": [22, 28, 34, 40, 46]}.get(mode, [26, 34, 42])
        jxl_distances = {"Rapide": [1.0, 2.0], "Équilibré": [0.6, 1.2, 2.0], "Maximum": [0.4, 0.8, 1.4, 2.0, 3.0]}.get(mode, [0.6, 1.2, 2.0])
        png8_colors = {"Rapide": [256, 128], "Équilibré": [256, 128, 64], "Maximum": [256, 128, 64, 32, 16]}.get(mode, [256, 128, 64])
        png8_methods = ["FASTOCTREE"] if _has_alpha(img) else ["MEDIANCUT", "MAXCOVERAGE", "FASTOCTREE"]
        djvu_variants = []

    with tempfile.TemporaryDirectory() as td:
        # AVIF
        if progress is not None:
            progress(0.02, "AVIF · recherche du meilleur réglage")
        variants: List[PipelineResult] = []
        available, engine = technique_available("avif")
        if not available:
            results.append(make_failure_result("img_avif", "AVIF", ["avif"], "Image", "lossy", original_size, engine, metrics_kind="image"))
        else:
            if fast:
                lr = _search_and_encode_large_image(
                    "avif", "AVIF", "CRF {}", list(range(4, 59)),
                    lambda pi, po, v: ffmpeg_encode_avif(pi, po, int(v), timeout=img_timeout),
                    img, input_path, td, original_size, target, min_ssim, mode, engine, ".avif", "image/avif",
                    progress=(lambda local, detail="": progress(0.02 + 0.23 * local, detail)) if progress else None)
                if lr:
                    variants.append(lr)
            for crf in ([] if fast else avif_crfs):
                if progress is not None:
                    progress(0.05 + 0.20 * (avif_crfs.index(crf) / max(1, len(avif_crfs))), f"AVIF · CRF {crf}")
                out_path = os.path.join(td, f"test_{crf}.avif")
                try:
                    raw = ffmpeg_encode_avif(input_path, out_path, crf)
                    label = f"AVIF CRF {crf}"
                    r = _make_image_result("avif", label, ["avif"], raw, img, f"CRF {crf}", mode, False, ".avif", "image/avif", original_size=original_size)
                    if r:
                        r.original_size = original_size
                        r.reduction_pct = (1 - r.compressed_size / max(1, original_size)) * 100
                        r.target_hit = r.reduction_pct >= target * 100
                        r.ssim_ok = r.kind == "lossless" or r.ssim >= min_ssim
                        r.notes = f"{label} • {engine} • mode {mode}" + (" • vérifié bit-à-bit" if r.lossless_verified else "")
                        r.extra["original_size"] = original_size
                        variants.append(r)
                        if HAS_BROTLI and not fast:
                            wrapped = _derive_brotli_result(
                                r, compress_brotli(raw, mode), label + " → Brotli",
                                ["avif", "brotli"], ".bin", "application/octet-stream",
                            )
                            if wrapped:
                                variants.append(wrapped)
                except Exception:
                    continue
            best = pick_best_variant(variants, target, min_ssim)
            if best:
                attach_image_preview(best)
            results.append(best or make_failure_result("img_avif", "AVIF", ["avif"], "Image", "lossy", original_size, "Aucune variante AVIF valide", metrics_kind="image"))

        # JPEG XL
        if progress is not None:
            progress(0.30, "JPEG XL · recherche du meilleur réglage")
        variants = []
        available, engine = technique_available("jpegxl")
        if not available:
            results.append(make_failure_result("img_jpegxl", "JPEG XL / JPEG XC", ["jpegxl"], "Image", "lossy", original_size, engine, metrics_kind="image"))
        else:
            if fast:
                lr = _search_and_encode_large_image(
                    "jpegxl", "JPEG XL", "distance {}", [round(0.25 * 1.14 ** k, 2) for k in range(29)],
                    lambda pi, po, v: ffmpeg_encode_jxl(pi, po, float(v), effort=4, timeout=img_timeout),
                    img, input_path, td, original_size, target, min_ssim, mode, engine, ".jxl", "image/jxl",
                    progress=(lambda local, detail="": progress(0.30 + 0.23 * local, detail)) if progress else None)
                if lr:
                    variants.append(lr)
            for distance in ([] if fast else jxl_distances):
                if progress is not None:
                    progress(0.32 + 0.20 * (jxl_distances.index(distance) / max(1, len(jxl_distances))), f"JPEG XL · distance {distance}")
                out_path = os.path.join(td, f"test_{distance}.jxl")
                try:
                    raw = ffmpeg_encode_jxl(input_path, out_path, distance, effort=4 if fast else None)
                    label = f"JPEG XL distance {distance}"
                    r = _make_image_result("jpegxl", label, ["jpegxl"], raw, img, f"distance {distance}", mode, False, ".jxl", "image/jxl", original_size=original_size)
                    if r:
                        r.original_size = original_size
                        r.reduction_pct = (1 - r.compressed_size / max(1, original_size)) * 100
                        r.target_hit = r.reduction_pct >= target * 100
                        r.ssim_ok = r.kind == "lossless" or r.ssim >= min_ssim
                        r.notes = f"{label} • {engine} • mode {mode}" + (" • vérifié bit-à-bit" if r.lossless_verified else "")
                        r.extra["original_size"] = original_size
                        variants.append(r)
                        if HAS_BROTLI and not fast:
                            wrapped = _derive_brotli_result(
                                r, compress_brotli(raw, mode), label + " → Brotli",
                                ["jpegxl", "brotli"], ".bin", "application/octet-stream",
                            )
                            if wrapped:
                                variants.append(wrapped)
                except Exception:
                    continue
            best = pick_best_variant(variants, target, min_ssim)
            if best:
                attach_image_preview(best)
            results.append(best or make_failure_result("img_jpegxl", "JPEG XL / JPEG XC", ["jpegxl"], "Image", "lossy", original_size, "Aucune variante JPEG XL valide", metrics_kind="image"))

        # PNG-8
        if progress is not None:
            progress(0.56, "PNG-8 · quantification des couleurs")
        variants = []
        available, engine = technique_available("png8")
        if not available:
            results.append(make_failure_result("img_png8", "PNG-8", ["png8"], "Image", "lossy", original_size, engine, metrics_kind="image"))
        else:
            for colors in png8_colors:
                if progress is not None:
                    progress(0.58 + 0.18 * (png8_colors.index(colors) / max(1, len(png8_colors))), f"PNG-8 · {colors} couleurs")
                for qmethod in png8_methods:
                    try:
                        raw = quantize_png8(img, colors, method=qmethod)
                        method_label = f" · {qmethod.lower()}"
                        label = f"PNG-8 {colors} couleurs{method_label}"
                        r = _make_image_result("png8", label, ["png8"], raw, img, f"{colors} couleurs{method_label}", mode, False, ".png", "image/png", original_size=original_size)
                        if r:
                            r.original_size = original_size
                            r.reduction_pct = (1 - r.compressed_size / max(1, original_size)) * 100
                            r.target_hit = r.reduction_pct >= target * 100
                            r.ssim_ok = r.kind == "lossless" or r.ssim >= min_ssim
                            r.notes = f"{label} • {engine} • mode {mode}" + (" • vérifié bit-à-bit" if r.lossless_verified else "")
                            r.extra["original_size"] = original_size
                            variants.append(r)
                            if HAS_BROTLI and not fast:
                                wrapped = _derive_brotli_result(
                                    r, compress_brotli(raw, mode), label + " → Brotli",
                                    ["png8", "brotli"], ".bin", "application/octet-stream",
                                )
                                if wrapped:
                                    variants.append(wrapped)
                    except Exception:
                        continue
            best = pick_best_variant(variants, target, min_ssim)
            if best:
                attach_image_preview(best)
            results.append(best or make_failure_result("img_png8", "PNG-8", ["png8"], "Image", "lossy", original_size, "Aucune variante PNG-8 valide", metrics_kind="image"))

        # DjVu : vrai encodeur si disponible, sinon pipeline document (PNG-8 + Brotli)
        if progress is not None:
            progress(0.80, "DjVu · pipeline document")
        variants = []
        available, engine = technique_available("djvu")
        if not available:
            results.append(make_failure_result("img_djvu", "DjVu", ["djvu"], "Image", "lossy", original_size, engine, metrics_kind="image"))
        elif HAS_CJB2 and HAS_DDJVU:
            try:
                gray = img.convert("L")
                pbm_path = os.path.join(td, "doc.pbm")
                djvu_path = os.path.join(td, "doc.djvu")
                gray.point(lambda p: 255 if p >= 128 else 0, mode="1").save(pbm_path, format="PPM")
                p = run_cmd(["cjb2", pbm_path, djvu_path], timeout=180)
                if p.returncode == 0 and os.path.exists(djvu_path):
                    with open(djvu_path, "rb") as fh:
                        raw = fh.read()
                    png_path = os.path.join(td, "doc_decoded.png")
                    p2 = run_cmd(["ddjvu", "-format=png", djvu_path, png_path], timeout=180)
                    if p2.returncode == 0 and os.path.exists(png_path):
                        with open(png_path, "rb") as fh:
                            png_bytes = fh.read()
                        comp_img = decode_image_bytes(png_bytes)
                        if comp_img is not None:
                            metrics = image_metrics_pil(img, comp_img)
                            reduction = (1 - len(raw) / max(1, original_size)) * 100
                            variants.append(PipelineResult(
                                pipeline_id="img_djvu_cjb2", label="DjVu (cjb2)", techniques=["djvu"], family="Image", kind="lossy",
                                original_size=original_size, compressed_size=len(raw), reduction_pct=reduction,
                                mse=metrics["mse"], mae=metrics["mae"], psnr=metrics["psnr"], snr=metrics["snr"], ssim=metrics["ssim"],
                                output=raw, output_ext=".djvu", output_mime="image/vnd.djvu", preview_bytes=image_to_png_bytes(comp_img),
                                preview_mime="image/png", notes="cjb2/ddjvu • document N&B", success=True,
                                target_hit=reduction >= target * 100, ssim_ok=metrics["ssim"] >= min_ssim, metrics_kind="image",
                                extra={"decompress_cmd": lossy_decompress_cmd("image", ".djvu", ["djvu"])},
                            ))
            except Exception:
                pass
        if not variants:
            if not fast:
                djvu_variants = []
                if document_like:
                    djvu_variants += [("N&B", True, 2, True), ("gris 16", True, 16, False), ("gris 32", True, 32, False)]
                djvu_variants += [("couleur 64", False, 64, False), ("couleur 128", False, 128, False)]
            for name, gray, colors, binarize in djvu_variants:
                try:
                    raw_png = quantize_png8(img, colors, grayscale=gray, binarize=binarize)
                    payload = compress_brotli(raw_png, mode) if HAS_BROTLI else raw_png
                    label = f"DjVu fallback {name}" + (" → Brotli" if HAS_BROTLI else "")
                    r = _make_image_result("djvu", label, ["djvu"] + (["brotli"] if HAS_BROTLI else []), payload, img, name, mode, HAS_BROTLI, ".bin", "application/octet-stream", notes=f"{engine} • pipeline document {name}", original_size=original_size)
                    if r:
                        r.original_size = original_size
                        r.reduction_pct = (1 - r.compressed_size / max(1, original_size)) * 100
                        r.target_hit = r.reduction_pct >= target * 100
                        r.ssim_ok = r.kind == "lossless" or r.ssim >= min_ssim
                        r.extra["original_size"] = original_size
                        variants.append(r)
                except Exception:
                    continue
            best = pick_best_variant(variants, target, min_ssim)
            if best:
                attach_image_preview(best)
            results.append(best or make_failure_result("img_djvu", "DjVu", ["djvu"], "Image", "lossy", original_size, "Aucune variante DjVu valide", metrics_kind="image"))

    if progress is not None:
        progress(1.0, "Codecs image terminés")
    return results


def build_image_results(
    data: bytes,
    info: MediaInfo,
    target: float,
    min_ssim: float,
    mode: str = "Équilibré",
    progress: Optional[ProgressTracker] = None,
) -> Tuple[List[PipelineResult], List[str], bytes]:
    notes: List[str] = []
    preview = b""
    original_size = len(data)
    if progress is not None:
        progress.update(0.02, "Sans perte", "Codecs génériques sur l'image…")
    if original_size <= IMAGE_LOSSLESS_MAX_MB * 1024 * 1024:
        lossless = build_lossless_results(
            data, target, min_ssim, mode, include_combos=False, prefix="img_",
            progress=(lambda local, detail="": progress.update(0.02 + 0.18 * local, "Sans perte", detail)) if progress else None,
        )
    else:
        lossless = []
        notes.append(
            f"Codecs sans perte ignorés sur cette image de {format_size(original_size)} "
            f"(limite {IMAGE_LOSSLESS_MAX_MB} Mo) pour garder l'analyse rapide ; "
            "les codecs image avec perte restent testés."
        )

    with tempfile.TemporaryDirectory() as td:
        ext = info.extension or ".png"
        if progress is not None:
            progress.update(0.22, "Codecs image", "Préparation de l'image…")
        input_path = write_temp(data, ext, td)
        img, resized, note = prepare_image_working(data, info, td)
        if img is None:
            failures = [
                make_failure_result(f"img_{tid}", TECHNIQUE_BY_ID[tid]["name"], [tid], "Image", "lossy", original_size, note or "Image illisible", metrics_kind="image")
                for tid in IMAGE_IDS
            ]
            return lossless + failures, [note] if note else [], b""

        if note:
            notes.append(note)

        codec_input = input_path
        try:
            with Image.open(io.BytesIO(data)) as _probe:
                needs_png = _probe.getexif().get(274, 1) not in (1, None)
        except Exception:
            needs_png = False
        if needs_png:
            # Orientation EXIF : les codecs reçoivent l'image déjà orientée (même résolution).
            codec_input = os.path.join(td, "oriented_input.png")
            img.save(codec_input, format="PNG")

        pixels = img.width * img.height
        fast = bool(
            original_size > IMAGE_FAST_THRESHOLD_MB * 1024 * 1024
            or pixels > IMAGE_FAST_THRESHOLD_PIXELS
        )
        if fast:
            notes.append(
                f"Grande image {img.width}×{img.height} px : résolution d'origine CONSERVÉE (aucune réduction). "
                "Réglages choisis sur une mosaïque de 4 zones à pleine résolution, puis image entière encodée, "
                "vérifiée (SSIM global + zones pleine résolution) et corrigée si besoin."
            )

        codecs = build_image_codec_results(
            codec_input, img, original_size, target, min_ssim, mode, fast=fast,
            progress=(lambda local, detail="": progress.update(0.24 + 0.70 * local, "Codecs image", detail)) if progress else None,
        )
        if progress is not None:
            progress.update(0.97, "Aperçu", "Génération de l'aperçu…")
        preview = image_to_png_bytes(img, max_dim=1600)
    if progress is not None:
        progress.update(1.0, "Aperçu", "Image prête")
    return lossless + codecs, notes, preview


