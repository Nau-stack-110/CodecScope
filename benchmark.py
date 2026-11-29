#!/usr/bin/env python3
"""Benchmark reproductible de CodecScope.

Usage :
    python benchmark.py --fixtures ./fixtures --modes Rapide Équilibré
    python benchmark.py --fixtures ./fixtures --baseline ./baseline/defi2.py

Le CSV produit contient : temps wall, pic RSS, nombre de résultats, meilleur
pipeline, taille, réduction et SSIM. Le pic RSS est cumulatif au process (Linux) :
utiliser un process par mesure pour une comparaison propre.
"""
from __future__ import annotations

import argparse
import csv
import importlib.util
import os
import resource
import sys
import time
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional

from compression.analysis import analyze_file

EXTS = {".txt", ".md", ".png", ".jpg", ".jpeg", ".wav", ".mp3", ".mp4", ".mkv", ".webm"}


def load_baseline(path: str) -> Optional[Callable[..., Any]]:
    spec = importlib.util.spec_from_file_location("compression_baseline", path)
    if spec is None or spec.loader is None:
        return None
    module = importlib.util.module_from_spec(spec)
    sys.modules["compression_baseline"] = module
    spec.loader.exec_module(module)
    return getattr(module, "analyze_file", None)


def measure(fn: Callable[..., Any], data: bytes, name: str, target: float, ssim: float, mode: str) -> Dict[str, Any]:
    t0 = time.perf_counter()
    report = fn(data, name, target, ssim, mode)
    elapsed = time.perf_counter() - t0
    best = report.best
    return {
        "elapsed_s": round(elapsed, 3),
        "peak_rss_mb": round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024, 1),
        "results": len(report.results),
        "best": best.label if best else "",
        "best_bytes": best.compressed_size if best else 0,
        "reduction_pct": round(best.reduction_pct, 3) if best else 0.0,
        "ssim": round(best.ssim, 6) if best else 0.0,
        "errors": sum(1 for note in report.notes if "Erreur" in note),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--fixtures", default="./fixtures", help="Dossier de fichiers de test")
    parser.add_argument("--modes", nargs="+", default=["Équilibré"], choices=["Rapide", "Équilibré", "Maximum"])
    parser.add_argument("--target", type=float, default=0.70)
    parser.add_argument("--min-ssim", type=float, default=0.95)
    parser.add_argument("--baseline", help="Chemin vers une version de référence de defi2.py")
    parser.add_argument("--out", default="benchmark_results.csv")
    args = parser.parse_args()

    fixtures = sorted(
        p for p in Path(args.fixtures).iterdir()
        if p.is_file() and p.suffix.lower() in EXTS and p.stat().st_size > 0
    )
    baseline = load_baseline(args.baseline) if args.baseline else None
    rows: List[Dict[str, Any]] = []
    for fixture in fixtures:
        data = fixture.read_bytes()
        for mode in args.modes:
            row: Dict[str, Any] = {"file": fixture.name, "bytes": len(data), "mode": mode}
            measured = measure(analyze_file, data, fixture.name, args.target, args.min_ssim, mode)
            prefix = "new_" if baseline else ""
            row.update({prefix + k: v for k, v in measured.items()})
            if baseline is not None:
                old = measure(baseline, data, fixture.name, args.target, args.min_ssim, mode)
                row.update({"base_" + k: v for k, v in old.items()})
                if measured["elapsed_s"]:
                    row["speedup"] = round(old["elapsed_s"] / measured["elapsed_s"], 2)
            rows.append(row)
            print(f"{fixture.name:20} {mode:10} {measured['elapsed_s']:8.2f}s  "
                  f"{measured['reduction_pct']:6.2f}%  SSIM {measured['ssim']:.4f}", flush=True)

    with open(args.out, "w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=list(rows[0].keys()) if rows else ["file"])
        writer.writeheader()
        writer.writerows(rows)
    print(f"CSV: {args.out}")


if __name__ == "__main__":
    main()
