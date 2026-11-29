"""Thème, CSS et helpers HTML."""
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
from compression.utils import *

#    (champs, listes, uploader, boutons, code, alertes) reçoivent fond ET texte explicites.
_fragment = getattr(st, "fragment", None) or (lambda f: f)


def _h(markup: str) -> str:
    cleaned = "\n".join(line.strip() for line in str(markup).splitlines() if line.strip())
    return cleaned.replace("$", "&#36;")


def H(markup: str) -> None:
    """Affiche du HTML sans qu'il soit interprété comme un bloc de code Markdown."""
    st.markdown(f'<div class="ui">{_h(markup)}</div>', unsafe_allow_html=True)


def current_theme() -> str:
    """Choix de l'utilisateur (Auto / Sombre / Clair) ; en Auto, thème actif de Streamlit si connu."""
    choice = st.session_state.get("theme_mode", "Auto")
    if choice == "Sombre":
        return "dark"
    if choice == "Clair":
        return "light"
    try:
        t = st.context.theme.type  # type: ignore[attr-defined]
        if t in ("light", "dark"):
            return str(t)
    except Exception:
        pass
    return "auto"


_PALETTE_DARK = """
    --bg:#04060d; --bg2:#070b16; --surface:rgba(11,17,34,.78); --surface2:rgba(18,28,56,.70);
    --ctl:#0b1224; --pop:#0b1226;
    --fg:#e9f2ff; --fg-soft:#b7c5e3; --muted:#8393ba;
    --line:rgba(0,240,255,.34); --line-soft:rgba(128,150,205,.22);
    --cyan:#00eaff; --magenta:#ff2fd8; --violet:#a06bff; --green:#3dff8b; --amber:#ffc61a; --red:#ff4476;
    --glow:0 0 18px rgba(0,234,255,.25); --shadow:0 8px 26px rgba(0,0,0,.5);
    --grid:rgba(0,234,255,.045); --aura1:rgba(255,47,216,.12); --aura2:rgba(0,234,255,.12);
    --on-accent:#021018; --scheme:dark;
"""
_PALETTE_LIGHT = """
    --bg:#eef2fa; --bg2:#e7edf8; --surface:rgba(255,255,255,.92); --surface2:rgba(238,244,255,.95);
    --ctl:#ffffff; --pop:#ffffff;
    --fg:#0a1226; --fg-soft:#27375a; --muted:#53648a;
    --line:rgba(0,117,143,.42); --line-soft:rgba(20,45,95,.17);
    --cyan:#00758f; --magenta:#b8129a; --violet:#6a3bd0; --green:#067a44; --amber:#9a6200; --red:#c81d49;
    --glow:0 0 0 rgba(0,0,0,0); --shadow:0 8px 22px rgba(15,35,80,.10);
    --grid:rgba(0,100,150,.07); --aura1:rgba(184,18,154,.07); --aura2:rgba(0,117,143,.09);
    --on-accent:#ffffff; --scheme:light;
"""


def build_theme_css(mode: str) -> str:
    if mode == "dark":
        return ":root{" + _PALETTE_DARK + "}"
    if mode == "light":
        return ":root{" + _PALETTE_LIGHT + "}"
    return ":root{" + _PALETTE_LIGHT + "} @media (prefers-color-scheme: dark){:root{" + _PALETTE_DARK + "}}"


_BASE_CSS = """
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700&family=JetBrains+Mono:wght@400;500;700;800&display=swap');
:root { color-scheme: var(--scheme); --mono: 'JetBrains Mono', ui-monospace, SFMono-Regular, Menlo, Consolas, monospace; --emoji: 'Apple Color Emoji', 'Segoe UI Emoji', 'Noto Color Emoji', 'Twemoji Mozilla', sans-serif; }
html, body { background: var(--bg); }
html, body, .stApp { font-family: 'Inter', 'Segoe UI', system-ui, sans-serif; }
[data-testid="stAppViewContainer"], [data-testid="stMain"] { background: transparent !important; }
.stApp {
    color: var(--fg);
    background:
        linear-gradient(var(--grid) 1px, transparent 1px) 0 0 / 38px 38px,
        linear-gradient(90deg, var(--grid) 1px, transparent 1px) 0 0 / 38px 38px,
        radial-gradient(900px 480px at 4% -10%, var(--aura1), transparent 62%),
        radial-gradient(900px 480px at 100% -6%, var(--aura2), transparent 58%),
        linear-gradient(180deg, var(--bg) 0%, var(--bg2) 100%);
    background-attachment: fixed;
}
[data-testid="stHeader"] { background: transparent !important; height: 2.4rem; }
[data-testid="stToolbar"] * , [data-testid="stSidebarCollapseButton"] *, [data-testid="stExpandSidebarButton"] * { color: var(--fg) !important; }
.block-container { padding: 2.4rem 1.5rem 1.2rem !important; max-width: 1500px; }
footer { visibility: hidden; }
::selection { background: var(--magenta); color: #fff; }
::-webkit-scrollbar { width: 9px; height: 9px; }
::-webkit-scrollbar-thumb { background: var(--line); border-radius: 6px; }
::-webkit-scrollbar-track { background: transparent; }

/* ===== Texte des widgets natifs (fond + couleur toujours cohérents) ===== */
.stApp [data-testid="stMarkdownContainer"] :is(p, li, strong, em, h1, h2, h3, h4, h5, h6, span):not(.ui *) { color: var(--fg); }
.stApp [data-testid="stCaptionContainer"], .stApp [data-testid="stCaptionContainer"] * { color: var(--muted) !important; }
.stApp [data-testid="stWidgetLabel"], .stApp [data-testid="stWidgetLabel"] * {
    color: var(--fg-soft) !important; font-family: var(--mono); font-size: .7rem !important;
    letter-spacing: .08em; text-transform: uppercase; font-weight: 700;
}
.stApp [data-testid="stCheckbox"] *, .stApp [data-testid="stToggle"] *, .stApp [data-testid="stRadio"] label * { color: var(--fg) !important; }
.stApp [data-testid="stRadio"] label * { font-family: var(--mono); font-size: .78rem !important; text-transform: none; letter-spacing: 0; }
.stApp [data-testid="stSliderThumbValue"], .stApp [data-testid="stSliderThumbValue"] * { color: var(--cyan) !important; font-family: var(--mono); font-weight: 700; }
.stApp [data-testid="stTickBarMin"], .stApp [data-testid="stTickBarMax"] { color: var(--muted) !important; font-family: var(--mono); }
.stApp [role="slider"] { background: var(--cyan) !important; box-shadow: var(--glow); }
.stApp [data-testid="stSpinner"] * { color: var(--cyan) !important; }
.stApp h4 {
    font-family: var(--mono); font-size: .9rem; text-transform: uppercase; letter-spacing: .07em; font-weight: 800;
    padding-left: .6rem; border-left: 3px solid var(--magenta); margin: .6rem 0 .5rem;
}

/* ===== Champs, listes, expanders, alertes, code ===== */
.stApp [data-baseweb="select"] > div { background: var(--ctl) !important; border: 1px solid var(--line-soft) !important; border-radius: 5px !important; min-height: 2.4rem; }
.stApp [data-baseweb="select"] * { color: var(--fg) !important; font-family: var(--mono); font-size: .8rem; }
.stApp [data-baseweb="select"] svg { fill: var(--cyan) !important; }
[data-baseweb="popover"], [data-baseweb="popover"] > div, [data-baseweb="popover"] ul, [data-baseweb="menu"] {
    background: var(--pop) !important; color: var(--fg) !important; border-radius: 6px;
}
[data-baseweb="popover"] ul { border: 1px solid var(--line); }
[data-baseweb="popover"] li, [data-baseweb="popover"] li * { background: transparent !important; color: var(--fg) !important; font-family: var(--mono); font-size: .78rem; }
[data-baseweb="popover"] li:hover, [data-baseweb="popover"] li[aria-selected="true"] { background: color-mix(in srgb, var(--cyan) 16%, transparent) !important; }
[data-testid="stExpander"] details { background: var(--surface) !important; border: 1px solid var(--line-soft) !important; border-radius: 6px !important; }
[data-testid="stExpander"] summary {
    display: flex; align-items: center; gap: .5rem; padding: .55rem .8rem;
    list-style: none; cursor: pointer;
}
[data-testid="stExpander"] summary::-webkit-details-marker { display: none; }
[data-testid="stExpander"] summary svg {
    flex: 0 0 auto; width: 14px; height: 14px; fill: var(--cyan); opacity: .85;
    transition: transform .18s ease;
}
[data-testid="stExpander"][open] summary svg { transform: rotate(90deg); }
[data-testid="stExpander"] summary p {
    font-family: 'Inter', 'Segoe UI', system-ui, sans-serif; font-size: .82rem;
    font-weight: 600; line-height: 1.4; color: var(--fg); margin: 0;
}
[data-testid="stAlert"], [data-testid="stAlert"] > div { background: color-mix(in srgb, var(--cyan) 9%, var(--ctl)) !important; border: 1px solid var(--line) !important; border-radius: 6px; }
[data-testid="stAlert"] * { color: var(--fg) !important; }
[data-testid="stCode"], [data-testid="stCode"] pre, [data-testid="stCode"] code {
    background: var(--ctl) !important; color: var(--fg) !important; font-family: var(--mono) !important; font-size: .75rem !important;
}
[data-testid="stCode"] { border: 1px solid var(--line-soft); border-radius: 6px; }
[data-testid="stCode"] pre { max-height: 34vh; overflow: auto; }
[data-testid="stCode"] span { color: inherit !important; }
[data-testid="stCode"] button { color: var(--cyan) !important; }

/* ===== Boutons / uploader ===== */
[data-testid="stDownloadButton"] button, [data-testid="stBaseButton-secondary"], [data-testid="stBaseButton-primary"], [data-testid="stFileUploader"] button {
    background: var(--ctl) !important; color: var(--cyan) !important; border: 1px solid var(--line) !important;
    border-radius: 4px !important; font-family: var(--mono); font-weight: 700; font-size: .75rem; letter-spacing: .03em;
    min-height: 2.25rem; transition: all .14s ease;
}
[data-testid="stDownloadButton"] button *, [data-testid="stBaseButton-secondary"] *, [data-testid="stBaseButton-primary"] *, [data-testid="stFileUploader"] button * { color: inherit !important; }
[data-testid="stDownloadButton"] button:hover, [data-testid="stBaseButton-secondary"]:hover, [data-testid="stFileUploader"] button:hover {
    background: var(--cyan) !important; color: var(--on-accent) !important; border-color: var(--cyan) !important; box-shadow: var(--glow);
}
[data-testid="stFileUploader"] section, [data-testid="stFileUploaderDropzone"] {
    background: var(--surface) !important; border: 1.5px dashed var(--line) !important; border-radius: 8px !important; padding: .55rem .9rem !important;
}
[data-testid="stFileUploaderDropzone"]:hover { border-color: var(--cyan) !important; box-shadow: var(--glow); }
[data-testid="stFileUploader"] *:not(button):not(button *) { color: var(--fg-soft) !important; }
[data-testid="stFileUploader"] svg { fill: var(--cyan) !important; }

/* ===== Onglets ===== */
.stTabs [data-baseweb="tab-list"] { gap: .2rem; background: var(--surface); padding: .25rem; border-radius: 6px; border: 1px solid var(--line-soft); overflow-x: auto; }
.stTabs [data-baseweb="tab"] { border-radius: 4px; padding: .4rem .9rem; height: auto; font-family: var(--mono); font-weight: 700; font-size: .76rem; letter-spacing: .03em; color: var(--muted) !important; }
.stTabs [data-baseweb="tab"] p, .stTabs [data-baseweb="tab"] * { color: inherit !important; font-family: var(--mono); font-size: .76rem; font-weight: 700; }
.stTabs [data-baseweb="tab"]:hover { color: var(--fg) !important; }
.stTabs [aria-selected="true"] { color: var(--cyan) !important; background: color-mix(in srgb, var(--cyan) 13%, transparent) !important; }
.stTabs [data-baseweb="tab-highlight"] { background: var(--cyan) !important; height: 2px; box-shadow: 0 0 10px var(--cyan); }
.stTabs [data-baseweb="tab-border"] { background: transparent !important; }
.stTabs [data-baseweb="tab-panel"] { padding-top: .7rem; }

/* ===== Médias : hauteur plafonnée pour limiter le défilement ===== */
[data-testid="stImage"] { display: flex; justify-content: center; }
[data-testid="stImage"] img { max-height: 42vh; width: auto !important; max-width: 100%; object-fit: contain; border: 1px solid var(--line-soft); border-radius: 4px; }
[data-testid="stVideo"] video, video { width: 100%; max-height: 42vh; object-fit: contain; background: #000; border: 1px solid var(--line); border-radius: 6px; }
[data-testid="stAudio"] audio, audio { width: 100%; color-scheme: var(--scheme); }

/* ===== Zone HTML maison (.ui) ===== */
.ui { color: var(--fg); font-family: 'Inter', 'Segoe UI', system-ui, var(--emoji), sans-serif; }
.ui .mono { font-family: var(--mono), var(--emoji); }
.ui .muted { color: var(--muted); font-size: .8rem; }

.ui .topbar {
    display: flex; align-items: center; justify-content: space-between; gap: .7rem 1rem; flex-wrap: wrap;
    padding: .5rem .9rem; margin-bottom: .6rem; border: 1px solid var(--line-soft); border-bottom: 1px solid var(--line);
    border-radius: 6px; background: linear-gradient(90deg, var(--surface), transparent 85%);
}
.ui .brand { display: flex; align-items: center; gap: .65rem; min-width: 0; flex: 1 1 auto; }
.ui .brand > div:last-child { min-width: 0; }
.ui .logo {
    width: 30px; height: 30px; flex: 0 0 30px; display: grid; place-items: center; border-radius: 5px; font-family: var(--mono); font-weight: 800; font-size: .72rem;
    color: var(--on-accent); background: linear-gradient(135deg, var(--cyan), var(--magenta)); box-shadow: var(--glow);
}
.ui .bt { font-family: var(--mono); font-weight: 800; font-size: .95rem; letter-spacing: -.01em; color: var(--fg); line-height: 1.1; overflow-wrap: anywhere; }
.ui .bt i { font-style: normal; color: var(--magenta); }
.ui .bs { font-family: var(--mono); font-size: .62rem; letter-spacing: .14em; color: var(--muted); text-transform: uppercase; }
.ui .fileinfo { font-family: var(--mono); font-size: .76rem; color: var(--fg-soft); display: flex; flex-wrap: wrap; gap: .2rem .85rem; align-items: center; }
.ui .fileinfo span { white-space: nowrap; }
.ui .fileinfo b { color: var(--fg); font-size: .85rem; }
.ui .tags { display: flex; flex-wrap: wrap; gap: .35rem; align-items: center; }

/* Hero (écran d'accueil) : toujours sombre, texte forcé clair */
.ui .hero {
    position: relative; overflow: hidden; padding: 1.5rem 1.8rem 1.4rem; margin-bottom: .9rem;
    border: 1px solid rgba(0,234,255,.45); border-radius: 8px; color: #e9f2ff;
    background: linear-gradient(120deg, #05070f 0%, #0d0a22 52%, #07202b 100%);
    box-shadow: 0 0 0 1px rgba(255,47,216,.16), 0 16px 44px rgba(0,0,0,.4), 0 0 36px rgba(0,234,255,.12);
}
.ui .hero::before { content: ""; position: absolute; inset: 0; pointer-events: none; opacity: .5; background: repeating-linear-gradient(180deg, rgba(255,255,255,.035) 0 1px, transparent 1px 3px); }
.ui .hero > * { position: relative; }
.ui .hero .hp { font-family: var(--mono); font-size: .76rem; color: #8d9dc4; }
.ui .hero .hp .ps { color: #3dff8b; } .ui .hero .hp .cmd { color: #00eaff; }
.ui .hero .cursor { display: inline-block; width: 8px; height: 1em; background: #00eaff; margin-left: 4px; vertical-align: -2px; animation: blink 1.1s steps(1) infinite; }
@keyframes blink { 50% { opacity: 0; } }
.ui .hero .ht { font-family: var(--mono); font-weight: 800; font-size: 2.1rem; letter-spacing: -.03em; color: #ffffff; margin: .5rem 0 .2rem; line-height: 1.1; }
.ui .hero .ht i { font-style: normal; color: #ff2fd8; text-shadow: 0 0 14px rgba(255,47,216,.7); }
.ui .hero .ht small { font-size: .78rem; letter-spacing: .35em; color: #00eaff; margin-left: .8rem; text-shadow: 0 0 12px rgba(0,234,255,.6); }
.ui .hero .hx { color: #b9c7e6; font-size: .94rem; max-width: 900px; margin: .35rem 0 0; }
.ui .hero .hx b { color: #3dff8b; }
.ui .hero .tags { margin-top: .85rem; }
.ui .hero .badge { --c: #9fb4d9; }

.ui .badge {
    --c: var(--cyan); display: inline-flex; align-items: center; gap: .3rem; padding: .17rem .5rem; border-radius: 3px;
    font-family: var(--mono); font-size: .68rem; font-weight: 700; white-space: nowrap; color: var(--c);
    background: color-mix(in srgb, var(--c) 13%, transparent); border: 1px solid color-mix(in srgb, var(--c) 55%, transparent);
}
.ui .badge-ok { --c: var(--green); } .ui .badge-warn { --c: var(--amber); } .ui .badge-bad { --c: var(--red); }
.ui .badge-info { --c: var(--cyan); } .ui .badge-violet { --c: var(--violet); } .ui .badge-dark { --c: var(--fg-soft); }

/* Pastilles de technique : monogrammes en police mono, sans dépendance aux emoji */
.ui .mark {
    display: inline-flex; align-items: center; justify-content: center; flex: 0 0 auto;
    min-width: 1.5em; padding: .05rem .28rem; border-radius: 3px; vertical-align: middle;
    font-family: var(--mono); font-size: .58rem; font-weight: 800; letter-spacing: .04em;
    line-height: 1.5; text-transform: uppercase;
    color: var(--c, var(--cyan)); background: color-mix(in srgb, var(--c, var(--cyan)) 13%, transparent);
    border: 1px solid color-mix(in srgb, var(--c, var(--cyan)) 45%, transparent);
}
.ui .mark-in { --c: var(--muted); } .ui .mark-out { --c: var(--green); }
.ui .mark-lossless { --c: var(--green); } .ui .mark-audio { --c: var(--magenta); }
.ui .mark-image { --c: var(--cyan); } .ui .mark-video { --c: var(--violet); }
.ui .mark-bad { --c: var(--red); }

.ui .chip {
    display: inline-flex; align-items: center; padding: .24rem .55rem; border-radius: 3px; font-family: var(--mono); font-size: .7rem; font-weight: 600;
    color: var(--fg-soft); background: var(--surface2); border: 1px solid var(--line-soft);
}
.ui .chip-primary { color: var(--cyan); border-color: var(--line); background: color-mix(in srgb, var(--cyan) 10%, transparent); }
.ui .chip-ok { color: var(--green); border-color: color-mix(in srgb, var(--green) 55%, transparent); background: color-mix(in srgb, var(--green) 10%, transparent); }
.ui .arrow { color: var(--magenta); font-weight: 800; font-family: var(--mono); }
.ui .pipeline-flow { display: flex; flex-wrap: wrap; align-items: center; gap: .35rem; margin: .4rem 0; }

/* Bandeau de métriques (remplace les cartes) */
.ui .kpis { display: grid; grid-template-columns: repeat(auto-fit, minmax(96px, 1fr)); border: 1px solid var(--line-soft); border-radius: 6px; background: var(--surface); overflow: hidden; }
.ui .kpi { padding: .42rem .75rem; border-right: 1px solid var(--line-soft); border-bottom: 1px solid var(--line-soft); min-width: 0; display: flex; flex-direction: column; justify-content: center; }
.ui .kpi:last-child { border-right: none; }
.ui .kl { font-family: var(--mono); font-size: .6rem; letter-spacing: .1em; text-transform: uppercase; color: var(--muted); font-weight: 700; white-space: nowrap; overflow: hidden; text-overflow: ellipsis; }
.ui .kv { font-family: var(--mono); font-size: clamp(.86rem, 1.35vw, 1.02rem); font-weight: 800; color: var(--fg); line-height: 1.25; font-variant-numeric: tabular-nums; overflow-wrap: anywhere; }
.ui .kv.ok { color: var(--green); } .ui .kv.bad { color: var(--red); } .ui .kv.warn { color: var(--amber); } .ui .kv.cy { color: var(--cyan); }

.ui .panel-head { display: flex; align-items: center; justify-content: space-between; gap: .35rem .8rem; flex-wrap: wrap; margin: 0 0 .4rem; font-family: var(--mono); font-size: .72rem; font-weight: 800; letter-spacing: .12em; text-transform: uppercase; color: var(--fg); }
.ui .panel-head > span { min-width: 0; }
.ui .panel-head .tag { color: var(--muted); font-weight: 600; letter-spacing: .03em; text-transform: none; overflow-wrap: anywhere; }
.ui .panel-head .dot { display: inline-block; width: 8px; height: 8px; margin-right: .5rem; border-radius: 50%; background: var(--cyan); box-shadow: 0 0 9px var(--cyan); }
.ui .panel-head .dot.mag { background: var(--magenta); box-shadow: 0 0 9px var(--magenta); }

.ui .sbar { display: grid; grid-template-columns: minmax(125px, auto) minmax(70px, 1fr) minmax(175px, auto); align-items: center; gap: .65rem; padding: .35rem .2rem; font-family: var(--mono); font-size: .75rem; color: var(--fg-soft); }
.ui .sbar > span { min-width: 0; }
.ui .sbar > span:first-child { white-space: nowrap; }
.ui .sbar > span:last-child { text-align: right; white-space: nowrap; }
.ui .sbar b { color: var(--fg); font-variant-numeric: tabular-nums; }
.ui .sbar .track { height: 8px; background: var(--line-soft); border-radius: 2px; overflow: hidden; min-width: 40px; }
.ui .sbar .fill { height: 100%; background: linear-gradient(90deg, var(--cyan), var(--magenta)); box-shadow: var(--glow); }
.ui .gain { color: var(--green); font-weight: 800; } .ui .gain-bad { color: var(--red); font-weight: 800; }

/* Comparateur : image à pleine largeur dans sa colonne (1fr 1fr), barre alignée. */
.ui .cmp-img-wrap { width: 100%; margin: 0 0 .35rem; }
.ui .cmp-img { display: block; width: 100% !important; max-width: 100%; height: auto; max-height: none; border: 1px solid var(--line-soft); border-radius: 4px; background: var(--surface); }
.ui .sbar.cmp-original { grid-template-columns: minmax(125px, auto) minmax(70px, 1fr); }
.ui .sbar.cmp-original .fill { background: var(--cyan); }

.ui .note { padding: .5rem .8rem; font-size: .82rem; margin: .3rem 0 .6rem; border: 1px solid var(--line-soft); border-left: 3px solid var(--cyan); border-radius: 4px; background: var(--surface); color: var(--fg-soft); }
.ui .note.warn { border-left-color: var(--amber); }
.ui .note b { color: var(--fg); }

/* Notes d'analyse et détails de pipeline : puces alignées, texte lisible */
.ui .notes { display: flex; flex-direction: column; gap: .35rem; margin: .35rem 0 .65rem; }
.ui .note-item {
    display: flex; align-items: flex-start; gap: .6rem; padding: .45rem .7rem;
    border: 1px solid var(--line-soft); border-left: 3px solid var(--cyan); border-radius: 4px;
    background: var(--surface); font-size: .8rem; line-height: 1.5; color: var(--fg-soft);
}
.ui .note-item.warn { border-left-color: var(--amber); }
.ui .note-item.ok { border-left-color: var(--green); }
.ui .note-item.compact { padding: .3rem .55rem; font-size: .75rem; }
.ui .note-ico { flex: 0 0 1.6em; margin-top: .08rem; font-family: var(--mono); font-size: .62rem; font-weight: 800; letter-spacing: .06em; color: var(--cyan); }
.ui .note-item.warn .note-ico { color: var(--amber); }
.ui .note-item.ok .note-ico { color: var(--green); }
.ui .note-body { min-width: 0; overflow-wrap: anywhere; color: var(--fg-soft); }
.ui .note-body b, .ui .note-body strong { color: var(--fg); }
.ui .section-title { font-family: var(--mono); font-size: .9rem; font-weight: 800; color: var(--fg); margin: .5rem 0 .4rem; text-transform: uppercase; letter-spacing: .07em; }
.ui .section-title::before { content: "// "; color: var(--magenta); }
.ui .feats { display: flex; flex-wrap: wrap; gap: .5rem 1.6rem; margin: .2rem 0 .6rem; font-size: .82rem; color: var(--fg-soft); }
.ui .feats b { font-family: var(--mono); color: var(--cyan); margin-right: .4rem; }
.ui .player-note { font-family: var(--mono); font-size: .66rem; color: var(--muted); margin: .2rem 0 0; }
.ui .player-note b { color: var(--green); }

/* Tableaux HTML */
.ui .tbl-wrap { overflow: auto; border: 1px solid var(--line-soft); border-radius: 6px; background: var(--surface); }
.ui table.tbl { border-collapse: collapse; width: 100%; font-size: .76rem; }
.ui table.tbl th { position: sticky; top: 0; z-index: 1; background: var(--pop); color: var(--cyan); font-family: var(--mono); font-size: .64rem; letter-spacing: .1em; text-transform: uppercase; text-align: left; padding: .45rem .6rem; border-bottom: 1px solid var(--line); white-space: nowrap; }
.ui table.tbl td { padding: .38rem .6rem; border-bottom: 1px solid var(--line-soft); color: var(--fg); white-space: nowrap; vertical-align: middle; }
.ui table.tbl tr:hover td { background: color-mix(in srgb, var(--cyan) 7%, transparent); }
.ui table.tbl tr.best td { background: color-mix(in srgb, var(--green) 9%, transparent); }
.ui table.tbl td.wrap { white-space: normal; min-width: 180px; }
.ui table.tbl .sub { display: block; color: var(--muted); font-size: .66rem; }
.ui table.tbl .rk { font-family: var(--mono); color: var(--magenta); font-weight: 800; }
.ui table.tbl .num { font-family: var(--mono); font-variant-numeric: tabular-nums; white-space: nowrap; }
.ui .gbar { position: relative; width: 120px; height: 18px; background: var(--line-soft); border-radius: 3px; overflow: hidden; }
.ui .gbar i { position: absolute; left: 0; top: 0; bottom: 0; background: linear-gradient(90deg, color-mix(in srgb, var(--cyan) 70%, transparent), color-mix(in srgb, var(--magenta) 75%, transparent)); }
.ui .gbar b { position: relative; font-family: var(--mono); font-size: .7rem; padding-left: .45rem; line-height: 18px; color: var(--fg); }
.ui .ok { color: var(--green); font-weight: 800; } .ui .ko { color: var(--red); font-weight: 800; } .ui .na { color: var(--muted); }

/* Techniques : puces compactes */
.ui .tech-grid { display: grid; grid-template-columns: repeat(auto-fill, minmax(200px, 1fr)); gap: .4rem; }
.ui .tech { display: flex; align-items: center; justify-content: space-between; gap: .5rem; padding: .4rem .6rem; border: 1px solid var(--line-soft); border-radius: 4px; background: var(--surface); min-width: 0; }
.ui .tech > div { min-width: 0; }
.ui .tech .tn { font-family: var(--mono); font-weight: 700; font-size: .76rem; color: var(--fg); overflow-wrap: anywhere; }
.ui .tech .tf { font-size: .62rem; color: var(--muted); text-transform: uppercase; letter-spacing: .08em; }
.ui .tech .td { font-size: .66rem; color: var(--fg-soft); overflow-wrap: anywhere; }
.ui .led { display: inline-flex; align-items: center; gap: .3rem; font-family: var(--mono); font-size: .58rem; font-weight: 800; letter-spacing: .08em; white-space: nowrap; color: var(--c, var(--muted)); }
.ui .led::before { content: ""; width: 7px; height: 7px; border-radius: 50%; background: var(--c, var(--muted)); box-shadow: 0 0 8px var(--c, transparent); }
.ui .led-ok { --c: var(--green); } .ui .led-warn { --c: var(--amber); } .ui .led-bad { --c: var(--red); } .ui .led-na { --c: var(--muted); }

/* Sidebar */
[data-testid="stSidebar"] { background: var(--bg2) !important; border-right: 1px solid var(--line); }
[data-testid="stSidebar"] [data-testid="stSidebarUserContent"] { padding-top: 1rem; }
.ui .side-title { font-family: var(--mono); font-size: .68rem; font-weight: 800; letter-spacing: .18em; text-transform: uppercase; color: var(--cyan); margin: .9rem 0 .2rem; }
.ui .side-title::before { content: "> "; color: var(--magenta); }

/* Barre de progression d'analyse */
.ui .prog-card {
    padding: .8rem .95rem .75rem; margin: .35rem 0 .8rem; border: 1px solid var(--line);
    border-radius: 8px; background: linear-gradient(120deg, var(--surface), color-mix(in srgb, var(--cyan) 7%, var(--surface)));
    box-shadow: var(--shadow), 0 0 22px color-mix(in srgb, var(--cyan) 12%, transparent);
}
.ui .prog-head { display: flex; align-items: center; justify-content: space-between; gap: .6rem; font-family: var(--mono); font-weight: 800; font-size: .72rem; letter-spacing: .12em; text-transform: uppercase; color: var(--fg); }
.ui .prog-title { display: inline-flex; align-items: center; gap: .45rem; min-width: 0; }
.ui .prog-dot { width: 8px; height: 8px; flex: 0 0 8px; border-radius: 50%; background: var(--cyan); box-shadow: 0 0 10px var(--cyan); animation: prog-pulse 1.2s ease-in-out infinite; }
.ui .prog-pct { color: var(--cyan); font-size: .9rem; font-variant-numeric: tabular-nums; }
.ui .prog-track { position: relative; height: 10px; margin: .55rem 0 .45rem; background: var(--line-soft); border-radius: 4px; overflow: hidden; }
.ui .prog-fill { position: relative; height: 100%; min-width: 2px; border-radius: 4px; background: linear-gradient(90deg, var(--cyan), var(--violet), var(--magenta)); box-shadow: 0 0 14px color-mix(in srgb, var(--cyan) 55%, transparent); transition: width .25s ease; overflow: hidden; }
.ui .prog-fill::after { content: ""; position: absolute; inset: 0; background: linear-gradient(90deg, transparent, rgba(255,255,255,.35), transparent); animation: prog-shine 1.35s linear infinite; }
.ui .prog-meta { display: flex; align-items: baseline; justify-content: space-between; gap: .6rem; font-family: var(--mono); font-size: .68rem; color: var(--fg-soft); }
.ui .prog-stage { color: var(--cyan); font-weight: 700; text-transform: uppercase; letter-spacing: .06em; }
.ui .prog-time { color: var(--muted); font-variant-numeric: tabular-nums; white-space: nowrap; }
.ui .prog-detail { font-family: var(--mono); font-size: .72rem; color: var(--muted); margin: .15rem 0 .45rem; min-height: 1.1em; overflow-wrap: anywhere; }
.ui .prog-steps { display: flex; flex-wrap: wrap; gap: .28rem; }
.ui .pstep { display: inline-flex; align-items: center; gap: .28rem; padding: .13rem .42rem; border-radius: 3px; border: 1px solid var(--line-soft); font-family: var(--mono); font-size: .58rem; font-weight: 700; letter-spacing: .06em; text-transform: uppercase; color: var(--muted); background: transparent; }
.ui .pstep.done { color: var(--green); border-color: color-mix(in srgb, var(--green) 45%, transparent); background: color-mix(in srgb, var(--green) 8%, transparent); }
.ui .pstep.active { color: var(--cyan); border-color: var(--cyan); background: color-mix(in srgb, var(--cyan) 12%, transparent); box-shadow: 0 0 10px color-mix(in srgb, var(--cyan) 30%, transparent); }
@keyframes prog-shine { from { transform: translateX(-100%); } to { transform: translateX(100%); } }
@keyframes prog-pulse { 50% { opacity: .45; } }

@media (max-width: 720px) {
    .block-container { padding: 2.4rem .8rem 1rem !important; }
    .ui .hero .ht { font-size: 1.4rem; }
    .ui .tech-grid { grid-template-columns: 1fr 1fr; }
    .ui .kpis { grid-template-columns: repeat(auto-fit, minmax(120px, 1fr)); }
    .ui .sbar { grid-template-columns: 1fr; gap: .3rem; }
    .ui .sbar.cmp-original { grid-template-columns: 1fr; }
    .ui .sbar > span:last-child { text-align: left; }
    .ui .prog-card { padding: .65rem .7rem; }
    .ui .prog-steps { display: none; }
}
@media (prefers-reduced-motion: reduce) { .ui .hero .cursor, .ui .prog-dot, .ui .prog-fill::after { animation: none !important; } }
"""


def inject_css() -> None:
    css = build_theme_css(current_theme()) + _BASE_CSS
    st.markdown(f"<style>{css}</style>", unsafe_allow_html=True)


def hbadge(text: str, kind: str = "info") -> str:
    cls = {"ok": "badge-ok", "warn": "badge-warn", "bad": "badge-bad", "info": "badge-info", "violet": "badge-violet", "dark": "badge-dark"}.get(kind, "badge-info")
    return f'<span class="badge {cls}">{html.escape(str(text))}</span>'


def hmark(text: str, kind: str = "") -> str:
    """Pastille mono (ex. « br », « vp9 ») : remplace les emoji non rendus selon la police."""
    cls = f"mark mark-{kind}" if kind else "mark"
    return f'<span class="{cls}">{html.escape(str(text))}</span>'
