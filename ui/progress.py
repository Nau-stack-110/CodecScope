"""Carte de progression live."""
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
from compression.config import *
from compression.models import *

# ---------------------------------------------------------------------------
# Progression de l'analyse
# ---------------------------------------------------------------------------
PROGRESS_STEPS: Dict[str, List[str]] = {
    "image": ["Détection", "Métadonnées", "Sans perte", "Codecs image", "Aperçu"],
    "audio": ["Détection", "Métadonnées", "Sans perte", "Codecs audio", "Finalisation"],
    "video": ["Détection", "Métadonnées", "Audio", "Sonde vidéo", "Encodage complet", "Vérification", "Finalisation"],
    "text": ["Détection", "Métadonnées", "Compression", "Vérification", "Finalisation"],
    "binary": ["Détection", "Métadonnées", "Compression", "Vérification", "Finalisation"],
}


def render_progress_card(target: Any, tracker: ProgressTracker) -> None:
    """Dessine la barre de progression et les étapes dans un placeholder Streamlit."""
    steps = PROGRESS_STEPS.get(tracker.kind or "binary", PROGRESS_STEPS["binary"])
    try:
        active = steps.index(tracker.stage)
    except ValueError:
        active = -1
    chips = []
    for i, step in enumerate(steps):
        cls = "done" if i < active else ("active" if i == active else "")
        chips.append(f'<span class="pstep {cls}">{html.escape(step)}</span>')
    pct = int(round(max(0.0, min(1.0, tracker.value)) * 100))
    detail = html.escape(tracker.detail or "…")
    markup = f"""
    <div class="ui">
        <div class="prog-card">
            <div class="prog-head">
                <span class="prog-title"><span class="prog-dot"></span>Compression en cours</span>
                <span class="prog-pct">{pct} %</span>
            </div>
            <div class="prog-track"><div class="prog-fill" style="width:{pct}%"></div></div>
            <div class="prog-meta"><span class="prog-stage">{html.escape(tracker.stage)}</span><span class="prog-time">{tracker.elapsed:.1f} s</span></div>
            <div class="prog-detail">{detail}</div>
            <div class="prog-steps">{''.join(chips)}</div>
        </div>
    </div>
    """
    target.markdown(markup, unsafe_allow_html=True)
