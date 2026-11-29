"""Composants d’interface et onglets."""
from __future__ import annotations
import streamlit as st
import base64
import bz2
import hashlib
import html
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
from compression.config import *
from compression.models import *
from compression.utils import *
from compression.metrics import *
from compression.lossless import *
from compression.image import *
from compression.audio import *
from compression.video import *
from compression.analysis import *
from .theme import *
from .theme import _fragment
from .progress import *


# ---------------------------------------------------------------------------
# En-tête, accueil, barre fichier
# ---------------------------------------------------------------------------
def render_hero() -> None:
    H(f"""
    <div class="hero">
        <div class="hp"><span class="ps">root@codecscope</span>:~$ <span class="cmd">run --adaptive --techniques 17</span><span class="cursor"></span></div>
        <div class="ht">CODEC<i>//</i>SCOPE</div>
        <div class="hx">17 techniques de compression sans perte et avec perte, combinées automatiquement selon le fichier.
        Objectif par défaut : <b>−70 %</b> de taille, <b>SSIM ≥ 0,95</b> pour l'avec perte, <b>SSIM = 1</b> et reconstruction exacte pour les textes.</div>
        <div class="tags">
            {hbadge("17 techniques", "dark")}{hbadge("Pipelines adaptatifs", "dark")}{hbadge("Texte sans perte", "dark")}{hbadge("MSE · MAE · PSNR · SNR · SSIM", "dark")}
        </div>
    </div>
    """)


def render_topbar() -> None:
    H("""
    <div class="topbar">
        <div class="brand"><div class="logo">C//</div><div><div class="bt">CODEC<i>//</i>SCOPE</div><div class="bs">17 techniques · pipelines adaptatifs</div></div></div>
    </div>
    """)


def render_welcome() -> None:
    H("""
    <div class="feats">
        <span><b>01</b>Déposez un fichier : l'analyse démarre seule</span>
        <span><b>02</b>Comparez original et compressé, lecture complète</span>
        <span><b>03</b>Téléchargez le .bin ou tout le pack</span>
    </div>
    <div class="section-title">Les 17 techniques du défi</div>
    """)
    statuses = []
    for tech in TECHNIQUES:
        available, engine = technique_available(tech["id"])
        statuses.append({
            "id": tech["id"], "name": tech["name"], "family": tech["family"], "kind": tech["kind"],
            "icon": tech["icon"], "applicable": True, "available": available, "engine": engine,
            "tested": False, "best": None,
            "status": "OK" if available else "INDISPO",
            "detail": engine,
        })
    render_technique_grid(statuses)


def render_file_bar(report: AnalysisReport) -> None:
    info = report.media
    kind_label = {"image": "Image", "audio": "Audio", "video": "Vidéo", "text": "Texte", "binary": "Binaire"}.get(info.kind, info.kind)
    bits = [kind_label, format_size(report.original_size)]
    if report.analyzed_size != report.original_size:
        bits.append(f"échantillon {format_size(report.analyzed_size)}")
    if info.width and info.height:
        bits.append(f"{info.width}×{info.height}")
    if info.duration:
        bits.append(f"{info.duration:.1f} s")
    if info.sample_rate:
        bits.append(f"{info.sample_rate} Hz · {info.channels} can.")
    if info.video_codec:
        bits.append(f"vidéo {info.video_codec}")
    if info.audio_codec:
        bits.append(f"audio {info.audio_codec}")
    if info.chars:
        bits.append(f"{info.chars:,} car.".replace(",", " "))
    meta = "".join(f"<span>{html.escape(b)}</span>" for b in bits)
    H(f"""
    <div class="topbar">
        <div class="brand"><div class="logo">C//</div>
            <div><div class="bt">{html.escape(report.filename)}</div><div class="fileinfo">{meta}</div></div>
        </div>
        <div class="tags">{hbadge(f"Mode {report.mode}", "violet")}{hbadge(f"{report.elapsed_s:.1f} s", "info")}{hbadge(f"Cible −{report.target*100:.0f}%", "dark")}{hbadge(f"SSIM ≥ {report.min_ssim:.3f}", "dark")}</div>
    </div>
    """)


def kpi_strip(items: Sequence[Tuple[str, str, str]]) -> None:
    cells = "".join(f'<div class="kpi"><div class="kl">{html.escape(l)}</div><div class="kv {t}">{html.escape(v)}</div></div>' for l, v, t in items)
    H(f'<div class="kpis">{cells}</div>')


def render_quality_metrics(r: PipelineResult, report: AnalysisReport) -> None:
    """Affiche les métriques de fidélité au premier plan, pas dans un expander."""
    items: List[Tuple[str, str, str]] = [
        ("MSE", format_float(r.mse, 4), ""),
        ("MAE", format_float(r.mae, 4), ""),
        ("PSNR", "∞" if math.isinf(r.psnr) else f"{r.psnr:.2f} dB", ""),
        ("SNR", "∞" if math.isinf(r.snr) else f"{r.snr:.2f} dB", ""),
        ("SSIM", f"{r.ssim:.4f}", "ok" if (r.kind == "lossless" or r.ssim >= report.min_ssim) else "bad"),
    ]
    if r.extra.get("audio_ssim") is not None:
        audio = float(r.extra["audio_ssim"])
        items.append(("SSIM audio", f"{audio:.4f}", "ok" if audio >= report.min_ssim else "warn"))
    if r.extra.get("frames"):
        items.append(("Images", str(r.extra["frames"]), ""))
    H('<div class="panel-head"><span><span class="dot"></span>Métriques de qualité</span>'
      '<span class="tag">MSE · MAE · PSNR · SNR · SSIM</span></div>')
    kpi_strip(items)


def panel_head_html(title: str, tag: str = "", magenta: bool = False) -> str:
    return f"""
    <div class="panel-head">
        <span><span class="dot{' mag' if magenta else ''}"></span>{html.escape(title)}</span>
        <span class="tag">{html.escape(tag)}</span>
    </div>
    """


def panel_head(title: str, tag: str = "", magenta: bool = False) -> None:
    H(panel_head_html(title, tag, magenta))


def _note_kind(text: str) -> str:
    lowered = text.lower()
    if any(marker in lowered for marker in ("erreur", "échec", "absent", "indisponible", "non préservé")):
        return "warn"
    if any(marker in lowered for marker in ("bit-à-bit vérifié", "sans perte", "objectif atteint", "réduction atteinte")):
        return "ok"
    return "info"


def render_notes(notes: Sequence[str], compact: bool = False) -> None:
    """Affiche des notes avec une puce CSS alignée et du texte échappé.

    Remplace les `st.caption("• ...")` dont la puce était minuscule, grise et
    souvent confondue avec le texte (ou remplacée par un carré selon la police).
    """
    items = []
    for raw in notes:
        text = str(raw).strip()
        if not text:
            continue
        # Les notes sources commencent parfois par « • » : on le retire car la
        # puce est désormais dessinée par le CSS.
        text = text.lstrip("•·-").strip().replace("•", "·")
        kind = _note_kind(text)
        icon = {"warn": "!", "ok": "OK", "info": "i"}[kind]
        cls = f"note-item {kind}" + (" compact" if compact else "")
        items.append(
            f'<div class="{cls}"><span class="note-ico">{icon}</span>'
            f'<span class="note-body">{html.escape(text)}</span></div>'
        )
    if items:
        H(f'<div class="notes">{"".join(items)}</div>')


def size_bar_html(r: PipelineResult) -> str:
    ratio = min(100.0, max(0.0, r.compressed_size / max(1, r.original_size) * 100))
    cls = "gain" if r.reduction_pct >= 0 else "gain-bad"
    return f"""
    <div class="sbar">
        <span>Original <b>{format_size(r.original_size)}</b></span>
        <div class="track"><div class="fill" style="width:{ratio:.2f}%"></div></div>
        <span>.bin <b>{format_size(r.compressed_size)}</b> <span class="{cls}">{html.escape(gain_text(r.reduction_pct))}</span></span>
    </div>
    """


def size_bar(r: PipelineResult) -> None:
    H(size_bar_html(r))


def original_bar_html(size: int) -> str:
    """Barre de la colonne originale : une piste pleine, alignée sur l'image."""
    return f"""
    <div class="sbar cmp-original">
        <span>Original <b>{format_size(size)}</b></span>
        <div class="track"><div class="fill" style="width:100%"></div></div>
    </div>
    """


def image_html(preview: bytes, alt: str) -> str:
    """Image de comparaison en pleine largeur, sans contrainte de hauteur Streamlit."""
    if not preview:
        return '<div class="note warn">Aperçu indisponible.</div>'
    uri = "data:image/png;base64," + base64.b64encode(preview).decode("ascii")
    return f'<div class="cmp-img-wrap"><img class="cmp-img" src="{uri}" alt="{html.escape(alt)}"></div>'


# ---------------------------------------------------------------------------
# Tableaux HTML
# ---------------------------------------------------------------------------
def html_table(headers: Sequence[str], rows: Sequence[Sequence[str]], max_h: str = "44vh", best_first: bool = False) -> None:
    head = "".join(f"<th>{h}</th>" for h in headers)
    body = "".join(
        ("<tr class=\"best\">" if (best_first and i == 0) else "<tr>") + "".join(f"<td>{c}</td>" for c in row) + "</tr>"
        for i, row in enumerate(rows)
    )
    H(f'<div class="tbl-wrap" style="max-height:{max_h}"><table class="tbl"><thead><tr>{head}</tr></thead><tbody>{body}</tbody></table></div>')


def dict_table(rows: Sequence[Dict[str, Any]], max_h: str = "40vh") -> None:
    if not rows:
        return
    cols = list(rows[0].keys())

    def cell(value: Any) -> str:
        if value is None:
            return "—"
        if isinstance(value, bool):
            return "oui" if value else "non"
        return html.escape(str(value))

    html_table(
        [html.escape(str(c)) for c in cols],
        [[cell(row.get(c)) for c in cols] for row in rows],
        max_h=max_h,
    )


def _sorted_valid(results: Sequence[PipelineResult]) -> List[PipelineResult]:
    return sorted([x for x in results if x.success], key=lambda x: (x.reduction_pct, x.ssim), reverse=True)


def _tech_names(r: PipelineResult) -> str:
    return " + ".join(TECHNIQUE_BY_ID.get(t, {}).get("name", t) for t in r.techniques)


def _gain_bar(pct: float) -> str:
    w = min(100.0, max(0.0, pct))
    return f'<div class="gbar"><i style="width:{w:.1f}%"></i><b>{pct:.1f}%</b></div>'


def _ssim_cell(r: PipelineResult, min_ssim: float) -> str:
    cls = "ok" if (r.kind == "lossless" or r.ssim >= min_ssim) else "ko"
    return f'<span class="num {cls}">{r.ssim:.4f}</span>'


def render_results_table(results: Sequence[PipelineResult], min_ssim: float, max_h: str = "44vh") -> None:
    valid = _sorted_valid(results)
    if not valid:
        H('<div class="note">Aucun résultat valide.</div>')
        return
    rows = []
    for i, r in enumerate(valid, 1):
        kind = hbadge("Sans perte", "ok") if r.kind == "lossless" else hbadge("Avec perte", "violet")
        rows.append([
            f'<span class="rk">{i:02d}</span>',
            f'{html.escape(r.label)}<span class="sub">{html.escape(_tech_names(r))}</span>',
            kind,
            f'<span class="num">{format_size(r.original_size)} → {format_size(r.compressed_size)}</span>',
            _gain_bar(r.reduction_pct),
            _ssim_cell(r, min_ssim),
            hmark("ok", "out") if r.target_hit else '<span class="na">—</span>',
            f'<span class="num">{r.duration_ms / 1000:.1f} s</span>',
        ])
    html_table(["#", "Pipeline", "Type", "Taille", "Gain", "SSIM", "Cible", "Temps"], rows, max_h=max_h, best_first=True)


def render_full_metrics_table(results: Sequence[PipelineResult], min_ssim: float) -> None:
    valid = _sorted_valid(results)
    if not valid:
        return
    has_audio = any(r.extra.get("audio_ssim") is not None for r in valid)
    headers = ["#", "Pipeline", "Type", "Original", ".bin", "Gain %", "MSE", "MAE", "PSNR", "SNR", "SSIM"] + (["SSIM audio"] if has_audio else []) + ["Cible", "SSIM OK", "Temps (s)"]
    rows = []
    for i, r in enumerate(valid, 1):
        row = [
            f'<span class="rk">{i:02d}</span>', html.escape(r.label), "Sans perte" if r.kind == "lossless" else "Avec perte",
            format_size(r.original_size), format_size(r.compressed_size), f"{r.reduction_pct:.1f}",
            f"{r.mse:.4g}", f"{r.mae:.4g}",
            "∞" if math.isinf(r.psnr) else f"{r.psnr:.2f}", "∞" if math.isinf(r.snr) else f"{r.snr:.2f}", f"{r.ssim:.4f}",
        ]
        if has_audio:
            row.append(f"{r.extra['audio_ssim']:.4f}" if r.extra.get("audio_ssim") is not None else "—")
        row += [
            hmark("ok", "out") if r.target_hit else "—",
            hmark("ok", "out") if r.ssim_ok else hmark("no", "bad"),
            f"{r.duration_ms / 1000:.2f}",
        ]
        rows.append(row)
    html_table(headers, rows, max_h="40vh")


def pipeline_steps(r: PipelineResult) -> str:
    chips = [f'<span class="chip">{hmark("in", "in")} Source</span>', '<span class="arrow">→</span>']
    if r.kind == "lossless":
        for tid in r.techniques:
            name = TECHNIQUE_BY_ID.get(tid, {}).get("name", tid)
            chips.append(f'<span class="chip chip-primary">{html.escape(name)}</span><span class="arrow">→</span>')
    elif r.family == "Vidéo":
        codec = r.extra.get("codec")
        if codec:
            name = VIDEO_CODEC_SPECS.get(codec, {}).get("name", codec)
            scale = r.extra.get("scale")
            scale_label = "original" if not scale else f"{scale}p"
            crf = r.extra.get("crf", "?")
            quality_label = f"{r.extra['bitrate']} kb/s" if r.extra.get("bitrate") else f"CRF {crf}"
            chips.append(f'<span class="chip chip-primary">{html.escape(name)} · {scale_label} · {quality_label}</span><span class="arrow">→</span>')
        audio_codec = r.extra.get("audio_codec")
        if audio_codec:
            name = TECHNIQUE_BY_ID.get(audio_codec, {}).get("name", audio_codec)
            br = r.extra.get("audio_bitrate")
            chips.append(f'<span class="chip">{html.escape(name)}{f" {br:g} kb/s" if br else ""}</span><span class="arrow">→</span>')
        container = r.extra.get("container", r.output_ext)
        chips.append(f'<span class="chip">{html.escape(str(container))}</span><span class="arrow">→</span>')
    elif r.family == "Audio":
        for tid in r.techniques:
            name = TECHNIQUE_BY_ID.get(tid, {}).get("name", tid)
            chips.append(f'<span class="chip chip-primary">{html.escape(name)}</span><span class="arrow">→</span>')
    elif r.family == "Image":
        for tid in r.techniques:
            name = TECHNIQUE_BY_ID.get(tid, {}).get("name", tid)
            chips.append(f'<span class="chip chip-primary">{html.escape(name)}</span><span class="arrow">→</span>')
    else:
        for tid in r.techniques:
            name = TECHNIQUE_BY_ID.get(tid, {}).get("name", tid)
            chips.append(f'<span class="chip chip-primary">{html.escape(name)}</span><span class="arrow">→</span>')
    chips.append(f'<span class="chip chip-ok">{hmark("bin", "out")} .bin</span>')
    return '<div class="pipeline-flow">' + "".join(chips) + "</div>"


def render_status_badges(r: PipelineResult, min_ssim: float) -> str:
    bits = []
    if r.kind == "lossless":
        bits.append(hbadge("Sans perte · SSIM 1,0 · vérifié", "ok"))
    else:
        bits.append(hbadge("Avec perte", "violet"))
    gain_label = f"Gain {r.reduction_pct:.1f}%" if r.reduction_pct >= 0 else f"Perte {abs(r.reduction_pct):.1f}%"
    bits.append(hbadge(gain_label, "ok" if r.target_hit else "warn"))
    bits.append(hbadge(f"SSIM {r.ssim:.4f}", "ok" if r.ssim >= min_ssim else "bad"))
    if r.extra.get("audio_ssim") is not None:
        bits.append(hbadge(f"SSIM audio {r.extra['audio_ssim']:.4f}", "ok" if r.extra["audio_ssim"] >= min_ssim else "warn"))
    if r.extra.get("frames"):
        bits.append(hbadge(f"{r.extra['frames']} image(s) comparée(s)", "info"))
    if r.extra.get("alpha_lost"):
        bits.append(hbadge("Alpha non préservé", "bad"))
    return " ".join(bits)


# ---------------------------------------------------------------------------
# Téléchargements (sans relancer l'analyse : on_click="ignore")
# ---------------------------------------------------------------------------
def dl_button(label: str, **kwargs: Any) -> None:
    try:
        st.download_button(label, on_click="ignore", **kwargs)
    except TypeError:
        st.download_button(label, **kwargs)


def render_download_buttons(r: PipelineResult, filename: str, key: str, compact: bool = True) -> None:
    if not r.output:
        st.caption("Sortie non conservée (piste d'analyse).")
        return
    stem = safe_stem(filename)
    if r.output_ext == ".bin":
        dl_button("Télécharger .bin", data=r.output, file_name=f"{stem}_{r.pipeline_id}.bin",
                  mime="application/octet-stream", key=f"dlbin_{key}", width="stretch")
    else:
        c1, c2 = st.columns(2)
        with c1:
            dl_button("Fichier .bin", data=r.output, file_name=f"{stem}_{r.pipeline_id}.bin",
                      mime="application/octet-stream", key=f"dlbin_{key}", width="stretch")
        with c2:
            dl_button(f"Fichier {r.output_ext}", data=r.output, file_name=f"{stem}_{r.pipeline_id}{r.output_ext}",
                      mime=r.output_mime, key=f"dlext_{key}", width="stretch")


def render_zip_download(results: Sequence[PipelineResult], filename: str) -> None:
    valid = [r for r in results if r.success and r.output]
    if not valid:
        return
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w", zipfile.ZIP_DEFLATED) as zf:
        for r in valid:
            zf.writestr(f"{safe_stem(filename)}_{r.pipeline_id}.bin", r.output)
        out = io.StringIO()
        writer = csv.writer(out)
        writer.writerow(["pipeline", "techniques", "type", "original_bytes", "compressed_bytes", "gain_pct", "mse", "mae", "psnr", "snr", "ssim", "ssim_audio", "target_hit", "ssim_ok", "duration_ms", "notes"])
        for r in valid:
            writer.writerow([
                r.label, " + ".join(r.techniques), r.kind, r.original_size, r.compressed_size,
                round(r.reduction_pct, 4), r.mse, r.mae, r.psnr, r.snr, r.ssim,
                r.extra.get("audio_ssim", ""), r.target_hit, r.ssim_ok, round(r.duration_ms, 2), r.notes,
            ])
        zf.writestr("rapport.csv", out.getvalue())
    dl_button(
        "Télécharger tous les .bin + rapport CSV (ZIP)",
        data=buf.getvalue(),
        file_name=f"{safe_stem(filename)}_compression_pack.zip",
        mime="application/zip",
        width="stretch",
        key=f"zip_{safe_stem(filename)}",
    )


def rank_results(results: Sequence[PipelineResult], min_ssim: float) -> List[PipelineResult]:
    valid = [r for r in results if r.success]
    strict = [r for r in valid if (r.kind == "lossless" or r.ssim >= min_ssim) and (r.extra.get("audio_ssim") is None or r.extra["audio_ssim"] >= min_ssim)]
    pool = strict or valid
    pool.sort(
        key=lambda r: (
            r.reduction_pct, r.ssim,
            0 if "fallback" in r.label.lower() else 1,
            -r.duration_ms,
        ),
        reverse=True,
    )
    return pool


# ---------------------------------------------------------------------------
# Lecture complète (originaux et compressés)
# ---------------------------------------------------------------------------
_NATIVE_VIDEO = {".mp4": "video/mp4", ".m4v": "video/mp4", ".webm": "video/webm", ".ogv": "video/ogg"}
_NATIVE_AUDIO = {
    ".mp3": "audio/mpeg", ".wav": "audio/wav", ".ogg": "audio/ogg", ".oga": "audio/ogg", ".opus": "audio/ogg",
    ".m4a": "audio/mp4", ".aac": "audio/aac", ".flac": "audio/flac",
}


@st.cache_data(show_spinner=False, max_entries=6, ttl=3600)
def _transcode_for_web(raw: bytes, suffix: str, kind: str) -> bytes:
    """Conversion de la DURÉE COMPLÈTE vers un format lisible partout (MP4 H.264/AAC ou M4A),
    uniquement pour les formats non lisibles nativement (MKV/HEVC, WMA, AC-3, DTS, AMR…)."""
    if not FFMPEG or not raw:
        return b""
    try:
        with tempfile.TemporaryDirectory() as td:
            src = os.path.join(td, "in" + (suffix if suffix.startswith(".") else ".bin"))
            with open(src, "wb") as fh:
                fh.write(raw)
            if kind == "video":
                dst = os.path.join(td, "out.mp4")
                cmd = [
                    FFMPEG, "-y", "-v", "error", "-nostdin", "-i", src, "-map", "0:v:0", "-map", "0:a:0?",
                    "-vf", "scale=trunc(min(1280\\,iw)/2)*2:-2,format=yuv420p",
                    "-c:v", "libx264", "-preset", "veryfast", "-crf", "24",
                    "-c:a", "aac", "-b:a", "128k", "-movflags", "+faststart", dst,
                ]
            else:
                dst = os.path.join(td, "out.m4a")
                cmd = [FFMPEG, "-y", "-v", "error", "-nostdin", "-i", src, "-vn", "-c:a", "aac", "-b:a", "160k", "-movflags", "+faststart", dst]
            p = run_cmd(cmd, timeout=3600)
            if p.returncode == 0 and os.path.exists(dst) and os.path.getsize(dst) > 0:
                with open(dst, "rb") as fh:
                    return fh.read()
    except Exception:
        pass
    return b""


def play_media(kind: str, raw: bytes, ext: str) -> None:
    """Lecteur complet : natif si le navigateur sait lire le format, sinon conversion complète."""
    if not raw:
        st.caption("Lecture indisponible pour ce résultat.")
        return
    ext = (ext or "").lower()
    native = _NATIVE_VIDEO if kind == "video" else _NATIVE_AUDIO
    if ext in native:
        (st.video if kind == "video" else st.audio)(raw, format=native[ext])
        H('<div class="player-note"><b>●</b> lecture complète</div>')
        return
    with st.spinner("Préparation de la lecture complète…"):
        out = _transcode_for_web(raw, ext, kind)
    if out:
        if kind == "video":
            st.video(out, format="video/mp4")
        else:
            st.audio(out, format="audio/mp4")
        H(f'<div class="player-note"><b>●</b> lecture complète — converti pour le navigateur ({html.escape(ext or "brut")})</div>')
    else:
        st.caption("Format non lisible par le navigateur et conversion impossible (FFmpeg requis). Utilisez le téléchargement.")


def result_play_kind(r: PipelineResult, report: AnalysisReport) -> Optional[str]:
    if r.family == "Vidéo":
        return "video"
    if r.family == "Audio":
        return "audio"
    if r.kind == "lossless" and report.media.kind in {"video", "audio"}:
        return report.media.kind
    return None


def play_result(r: PipelineResult, report: AnalysisReport) -> bool:
    pk = result_play_kind(r, report)
    if pk is None or not r.output:
        return False
    try:
        raw = decompress_chain(r.output, r.techniques) if r.kind == "lossless" else r.output
    except Exception:
        st.caption("Décompression impossible pour la lecture.")
        return True
    ext = Path(report.filename).suffix.lower() if r.kind == "lossless" else (r.output_ext or "")
    play_media(pk, raw, ext)
    return True


def image_preview_of(r: PipelineResult, report: AnalysisReport) -> bytes:
    """Aperçu image mis en cache en session (évite de ré-encoder à chaque interaction)."""
    cache = st.session_state.setdefault("_prev_cache", {})
    k = (report.filename, report.original_size, r.pipeline_id, r.compressed_size)
    if k in cache:
        return cache[k]
    if not r.preview_bytes:
        attach_image_preview(r)
    cache[k] = r.preview_bytes
    while len(cache) > 12:
        cache.pop(next(iter(cache)))
    return r.preview_bytes


def render_original_preview(data: bytes, report: AnalysisReport) -> None:
    info = report.media
    if info.kind == "image":
        img_bytes = report.original_preview or decode_image_to_png_bytes(data)
        if img_bytes:
            st.image(img_bytes, width="stretch")
        else:
            st.caption("Aperçu indisponible.")
    elif info.kind in {"audio", "video"}:
        play_media(info.kind, data, Path(report.filename).suffix.lower())
    elif info.kind == "text":
        text = data[:3000].decode("utf-8", "replace")
        st.code(text + ("\n…" if len(data) > 3000 else ""), language=None)
    else:
        st.code(data[:256].hex(" "), language=None)


def render_compressed_preview(r: PipelineResult, report: AnalysisReport) -> None:
    info = report.media
    if info.kind == "image":
        prev = image_preview_of(r, report)
        if prev:
            st.image(prev, width="stretch")
        else:
            st.caption("Aperçu compressé indisponible.")
    elif info.kind in {"audio", "video"}:
        if not play_result(r, report):
            if info.kind == "audio" and r.preview_bytes:
                st.audio(r.preview_bytes, format="audio/wav")
            elif info.kind == "video" and r.preview_bytes:
                st.video(r.preview_bytes, format="video/mp4")
            else:
                st.caption("Lecture indisponible.")
    else:
        sha = html.escape(str(r.extra.get("sha256", "—")))
        H(f'<div class="note">{hmark("OK", "out")} <b>Sans perte</b> — reconstruction bit-à-bit vérifiée.<br>SHA-256 : <span class="mono">{sha}</span></div>')


# ---------------------------------------------------------------------------
# Comparateur : un seul sélecteur, un seul panneau (rapide, peu de widgets)
# ---------------------------------------------------------------------------
def _analysis_sig(report: AnalysisReport) -> str:
    raw = f"{report.filename}|{report.original_size}|{report.target}|{report.min_ssim}|{report.mode}"
    return hashlib.md5(raw.encode("utf-8", "replace")).hexdigest()[:8]


def render_pipeline_details(r: PipelineResult, report: AnalysisReport) -> None:
    H(f'<div style="display:flex;flex-wrap:wrap;gap:.4rem;">{render_status_badges(r, report.min_ssim)}</div>{pipeline_steps(r)}')
    detail_notes: List[str] = []
    if r.notes:
        detail_notes.append(r.notes)
    if r.extra.get("audio_ssim") is not None:
        detail_notes.append(f"SSIM vidéo {r.ssim:.4f} · SSIM audio {r.extra['audio_ssim']:.4f}")
    if r.extra.get("frames"):
        detail_notes.append(f"Images comparées : {r.extra['frames']}")
    if detail_notes:
        render_notes(detail_notes, compact=True)
    if r.extra.get("decompress_cmd"):
        st.code(r.extra["decompress_cmd"], language=None)


@_fragment
def render_compare(results: Sequence[PipelineResult], report: AnalysisReport, data: bytes, key: str, show_original: bool = True) -> None:
    ranked = rank_results(results, report.min_ssim)
    if not ranked:
        H('<div class="note warn">Aucun pipeline valide à comparer.</div>')
        return
    labels = [f"#{i}{' · meilleur' if i == 1 else ''} · {r.label} · {'−' if r.reduction_pct >= 0 else '+'}{abs(r.reduction_pct):.0f}%" for i, r in enumerate(ranked, 1)]
    sig = _analysis_sig(report)
    choice = st.selectbox("Pipeline comparé", labels, index=0, key=f"sel_{key}_{sig}", label_visibility="collapsed")
    idx = labels.index(choice) if choice in labels else 0
    r = ranked[idx]
    kpi_strip([
        ("Gain", f"{r.reduction_pct:.1f}%", "ok" if r.reduction_pct >= 0 else "bad"),
        ("Original", format_size(r.original_size), ""),
        (".bin", format_size(r.compressed_size), "cy"),
        ("Temps", f"{r.duration_ms / 1000:.1f} s", ""),
    ])
    render_quality_metrics(r, report)
    # Grille 2 colonnes égales : chaque colonne garde son en-tête, son aperçu
    # et sa barre. Les libellés ne peuvent donc pas "glisser" sur l'autre image.
    info = report.media
    dl_key = f"{key}_{sig}_{idx}"
    if show_original:
        col1, col2 = st.columns(2, gap="medium")
        with col1:
            panel_head("Original", format_size(report.original_size))
            if info.kind == "image":
                H(image_html(report.original_preview or decode_image_to_png_bytes(data), "Image originale"))
            else:
                render_original_preview(data, report)
            H(original_bar_html(report.original_size))
        with col2:
            panel_head(r.label, f".bin {format_size(r.compressed_size)}", magenta=True)
            if info.kind == "image":
                H(image_html(image_preview_of(r, report), f"Image compressée : {r.label}"))
            else:
                render_compressed_preview(r, report)
            H(size_bar_html(r))
            render_download_buttons(r, report.filename, dl_key)
    else:
        panel_head(r.label, f".bin {format_size(r.compressed_size)}", magenta=True)
        if info.kind == "image":
            H(image_html(image_preview_of(r, report), f"Image compressée : {r.label}"))
        else:
            render_compressed_preview(r, report)
        H(size_bar_html(r))
        render_download_buttons(r, report.filename, dl_key)
    with st.expander("Détails du pipeline"):
        render_pipeline_details(r, report)


# ---------------------------------------------------------------------------
# Techniques
# ---------------------------------------------------------------------------
def _tech_mark(s: Dict[str, Any]) -> str:
    """Monogramme de technique, lisible même sans police emoji."""
    label = str(s.get("short") or s.get("id") or "?")
    family = str(s.get("family", "")).lower()
    if s.get("kind") == "lossless":
        kind = "lossless"
    elif "audio" in family:
        kind = "audio"
    elif "image" in family:
        kind = "image"
    elif "vidéo" in family or "video" in family:
        kind = "video"
    else:
        kind = ""
    return hmark(label, kind)


def render_technique_grid(statuses: Sequence[Dict[str, Any]]) -> None:
    items = []
    for s in statuses:
        status = s.get("status", "—")
        if status == "OK":
            led_cls, led_txt = "led-ok", ("TESTÉ" if s.get("tested") else "DISPO")
        elif status == "PARTIEL":
            led_cls, led_txt = "led-warn", "PARTIEL"
        elif status == "INDISPO":
            led_cls, led_txt = "led-bad", "INDISPO"
        else:
            led_cls, led_txt = "led-na", "N/A"
        best = s.get("best")
        detail = s.get("detail", "")
        if best is not None:
            detail = f"−{best.reduction_pct:.1f}% · SSIM {best.ssim:.4f}"
        items.append(
            '<div class="tech"><div>'
            f'<div class="tn">{_tech_mark(s)} {html.escape(str(s.get("name", "")))}</div>'
            f'<div class="tf">{html.escape(str(s.get("family", "")))}</div>'
            f'<div class="td">{html.escape(str(detail))}</div></div>'
            f'<span class="led {led_cls}">{led_txt}</span></div>'
        )
    H('<div class="tech-grid">' + "".join(items) + "</div>")


def render_technique_table(statuses: Sequence[Dict[str, Any]]) -> None:
    headers = ["Technique", "Famille", "Type", "Applicable", "Moteur", "Implémentation",
               "Testé", "Gain %", "SSIM", "Statut", "Détail"]
    status_labels = {"OK": "TESTÉ", "PARTIEL": "PARTIEL", "INDISPO": "INDISPO"}
    rows: List[List[str]] = []
    for s in statuses:
        best = s.get("best")
        rows.append([
            f'{_tech_mark(s)} {html.escape(str(s.get("name", "")))}',
            html.escape(str(s.get("family", ""))),
            "Sans perte" if s.get("kind") == "lossless" else "Avec perte",
            "oui" if s.get("applicable") else "non",
            "oui" if s.get("available") else "non",
            html.escape(str(s.get("engine", ""))),
            "oui" if s.get("tested") else "non",
            f"{best.reduction_pct:.1f}" if best else "—",
            f"{best.ssim:.4f}" if best else "—",
            status_labels.get(str(s.get("status", "")), "N/A"),
            html.escape(str(s.get("detail", ""))),
        ])
    html_table(headers, rows, max_h="40vh")


# ---------------------------------------------------------------------------
# Onglets
# ---------------------------------------------------------------------------
def tab_ranking(report: AnalysisReport) -> None:
    H('<div class="panel-head"><span><span class="dot"></span>Classement des pipelines</span><span class="tag">gain décroissant</span></div>')
    render_results_table(report.results, report.min_ssim, max_h="42vh")
    H('<div class="panel-head" style="margin-top:.7rem"><span><span class="dot mag"></span>Métriques complètes</span><span class="tag">MSE · MAE · PSNR · SNR · SSIM</span></div>')
    render_full_metrics_table(report.results, report.min_ssim)
    failures = [r for r in report.results if not r.success]
    if failures:
        with st.expander(f"Échecs / indisponibilités ({len(failures)})"):
            render_notes([f"{r.label} — {r.notes}" for r in failures], compact=True)


def tab_gallery(report: AnalysisReport) -> None:
    results = report.track_results.get("image", report.results)
    top = rank_results(results, report.min_ssim)[:4]
    if not top:
        H('<div class="note warn">Aucun aperçu disponible.</div>')
        return
    cols = st.columns(len(top))
    for col, r in zip(cols, top):
        with col:
            panel_head(r.label, f"−{r.reduction_pct:.0f}%", magenta=True)
            prev = image_preview_of(r, report)
            if prev:
                st.image(prev, width="stretch")
            H(f'<div class="muted mono">SSIM {r.ssim:.4f} · {format_size(r.compressed_size)}</div>')


def tab_video(report: AnalysisReport) -> None:
    matrix = report.extra.get("combo_matrix", [])
    H('<div class="panel-head"><span><span class="dot"></span>Matrice vidéo × audio</span><span class="tag">tailles estimées (flux encodés séparément)</span></div>')
    if matrix:
        dict_table(matrix, max_h="34vh")
    else:
        H('<div class="note">Aucune combinaison vidéo × audio disponible.</div>')
    tracks = report.track_results.get("video", [])
    if tracks:
        H('<div class="panel-head" style="margin-top:.8rem"><span><span class="dot mag"></span>Pistes vidéo seules (sans audio)</span></div>')
        render_results_table(tracks, report.min_ssim, max_h="34vh")


def tab_audio(report: AnalysisReport, data: bytes) -> None:
    results = report.track_results.get("audio", [])
    if not results:
        H('<div class="note">Aucune piste audio exploitable.</div>')
        return
    render_compare(results, report, data, "aud", show_original=False)


def tab_content(report: AnalysisReport, data: bytes) -> None:
    best = report.best
    if best and best.success and best.lossless_verified:
        H(f"""
        <div class="note">{hmark("OK", "out")} <b>Reconstruction bit-à-bit vérifiée</b> — SSIM = 1,0 · MSE = 0 · MAE = 0.<br>
        SHA-256 : <span class="mono">{html.escape(sha256_bytes(data))}</span><br>
        Pipeline : <b>{html.escape(best.label)}</b> · {format_size(best.original_size)} → {format_size(best.compressed_size)} ({html.escape(gain_text(best.reduction_pct))})</div>
        """)
        if best.extra.get("decompress_cmd"):
            st.code(best.extra["decompress_cmd"], language=None)
    else:
        H('<div class="note warn">La vérification sans perte n\'a pas pu être confirmée.</div>')
    panel_head("Aperçu du contenu original")
    if report.media.kind == "text":
        text = data[:5000].decode("utf-8", "replace")
        st.code(text + ("\n…" if len(data) > 5000 else ""), language=None)
    else:
        st.code(data[:512].hex(" "), language=None)


def tab_techniques(report: AnalysisReport) -> None:
    H('<div class="panel-head"><span><span class="dot"></span>Les 17 techniques sur ce fichier</span><span class="tag">TESTÉ · PARTIEL · INDISPO · N/A</span></div>')
    render_technique_grid(report.techniques)
    notes = []
    if not (FFMPEG and "amr_nb" in ffmpeg_encoders()):
        notes.append("<b>AMR-NB absent</b> → la technique AMR utilise un fallback <b>Opus narrowband (8 kHz mono)</b> : très forte réduction, qualité téléphonique.")
    if not (HAS_CJB2 and HAS_DDJVU):
        notes.append("<b>DjVu absent</b> (cjb2/ddjvu non installés) → fallback <b>document PNG-8 + Brotli</b> : noir et blanc, gris ou couleur selon le contenu.")
    for n in notes:
        H(f'<div class="note warn">{n}</div>')
    with st.expander("Tableau détaillé"):
        render_technique_table(report.techniques)


@_fragment
def tab_export(report: AnalysisReport) -> None:
    best = report.best
    c1, c2 = st.columns(2)
    with c1:
        panel_head("Meilleur pipeline")
        if best is not None and best.success:
            H(f'<div class="muted mono">{html.escape(best.label)} · {format_size(best.compressed_size)} ({html.escape(gain_text(best.reduction_pct))})</div>')
            render_download_buttons(best, report.filename, "export_best")
    with c2:
        panel_head("Pack complet", "tous les .bin + rapport.csv", magenta=True)
        if st.toggle("Préparer le ZIP", value=False, key="zip_toggle",
                     help="Le ZIP n'est construit que si activé, pour éviter un coût inutile sur les gros fichiers."):
            render_zip_download(report.results, report.filename)
