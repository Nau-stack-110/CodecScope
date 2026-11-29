"""Application Streamlit."""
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
from pathlib import Path
from typing import Any, Callable, Dict, Iterable, List, Optional, Sequence, Tuple
import numpy as np
from compression.config import *
from compression.models import *
from compression.analysis import *
from .theme import *
from .progress import *
from .components import *

# ===== SECTION: MAIN =====
FAVICON = str(Path(__file__).resolve().parent.parent / "favicon.svg")


def main() -> None:
    st.set_page_config(page_title=APP_NAME, page_icon=FAVICON, layout="wide", initial_sidebar_state="expanded")
    inject_css()

    with st.sidebar:
        H("""
        <div class="brand"><div class="logo">C//</div><div><div class="bt">CODEC<i>//</i>SCOPE</div><div class="bs">réglages</div></div></div>
        <div class="side-title">Compression</div>
        """)
        target_pct = st.slider(
            "Réduction cible (%)", 50, 95, 70, 1,
            help="Le pipeline choisi maximise la réduction tout en respectant le SSIM minimum.",
        )
        min_ssim = st.slider(
            "SSIM minimum (avec perte)", 0.95, 0.999, 0.95, 0.001, format="%.3f",
            help="Seuil imposé : 0,95 minimum. Les textes restent obligatoirement sans perte (SSIM = 1).",
        )
        mode = st.select_slider(
            "Mode de compression", options=["Rapide", "Équilibré", "Maximum"], value="Équilibré",
            help="Rapide = moins de variantes ; Maximum = plus de qualités testées.",
        )
        H('<div class="side-title">Apparence</div>')
        st.radio("Thème", ["Auto", "Sombre", "Clair"], horizontal=True, key="theme_mode", label_visibility="collapsed")

    top = st.container()
    uploaded = st.file_uploader(
        "Déposez un fichier (image, audio, vidéo, texte, binaire)",
        type=None,
        label_visibility="collapsed",
    )
    if uploaded is None:
        with top:
            render_hero()
        render_welcome()
        return

    data = uploaded.getvalue()
    filename = uploaded.name
    if len(data) == 0:
        with top:
            render_topbar()
        st.error("Le fichier est vide.")
        return
    if len(data) > MAX_UPLOAD_MB * 1024 * 1024:
        with top:
            render_topbar()
        st.error(f"Fichier trop volumineux ({format_size(len(data))}). Limite : {MAX_UPLOAD_MB} Mo.")
        return

    target = target_pct / 100.0
    # Signature légère : évite d'afficher une barre à 0 % quand Streamlit
    # resservait déjà le résultat mis en cache.
    file_id = str(getattr(uploaded, "file_id", "") or "")
    head_sig = hashlib.md5(data[:262144]).hexdigest()[:8]
    tail_sig = hashlib.md5(data[-262144:]).hexdigest()[:8] if len(data) > 262144 else ""
    analysis_sig = f"{file_id}|{filename}|{len(data)}|{head_sig}{tail_sig}|{target:.4f}|{min_ssim:.4f}|{mode}"
    cached = st.session_state.get("_analysis_sig") == analysis_sig

    tracker: Optional[ProgressTracker] = None
    progress_box = None
    if not cached:
        progress_box = st.empty()
        tracker = ProgressTracker()
        tracker.callback = lambda p: render_progress_card(progress_box, p)
        tracker.update(0.001, "Préparation", "Démarrage de l'analyse…")
    report = analyze_file(data, filename, target, min_ssim, mode, _progress=tracker)
    if progress_box is not None:
        progress_box.empty()
    st.session_state["_analysis_sig"] = analysis_sig

    with top:
        render_file_bar(report)
    if report.notes:
        with st.expander(f"Notes d'analyse ({len(report.notes)})"):
            render_notes(report.notes)

    best = report.best
    if best is None or not best.success:
        st.error("Aucun pipeline n'a pu être exécuté. Consultez l'état des techniques ci-dessous.")
        tab_techniques(report)
        return

    kind = report.media.kind
    labels = ["Comparer", "Classement"]
    if kind == "image":
        labels.append("Galerie")
    elif kind == "video":
        labels += ["Vidéo", "Audio"]
    elif kind in {"text", "binary"}:
        labels.append("Contenu")
    labels += ["Techniques", "Export"]
    tabs = dict(zip(labels, st.tabs(labels)))

    with tabs["Comparer"]:
        render_compare(report.results, report, data, "main")
    with tabs["Classement"]:
        tab_ranking(report)
    if "Galerie" in tabs:
        with tabs["Galerie"]:
            tab_gallery(report)
    if "Vidéo" in tabs:
        with tabs["Vidéo"]:
            tab_video(report)
    if "Audio" in tabs:
        with tabs["Audio"]:
            tab_audio(report, data)
    if "Contenu" in tabs:
        with tabs["Contenu"]:
            tab_content(report, data)
    with tabs["Techniques"]:
        tab_techniques(report)
    with tabs["Export"]:
        tab_export(report)
