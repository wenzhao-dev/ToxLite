#!/usr/bin/env python3
"""Module 3: Deterministic Biology & AOP Pathway Provider (Zero-Generation)."""

from __future__ import annotations

import json
import re
from collections import defaultdict
from pathlib import Path
from typing import Any


def build_frozen_aop_index(train_raw_jsonl: Path, train_ids_or_smiles: set[str]) -> dict[str, list[dict[str, str]]]:
    """Build MIE -> AOP title/chain index strictly from training rows (leak-free)."""
    mie_to_aops: dict[str, dict[str, str]] = defaultdict(dict)
    with train_raw_jsonl.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            r = json.loads(line)
            if r.get("SMILES") not in train_ids_or_smiles:
                continue
            mies = r.get("MIE_Results") or {}
            aop_ids = r.get("AOP_ID") or []
            aop_ctxs = r.get("AOP_Context") or []
            for aid, ctx in zip(aop_ids, aop_ctxs):
                title_m = re.search(r"Title:\s*(.+)", ctx)
                chain_m = re.search(r"AOP:\s*(.+)", ctx)
                summary = (title_m.group(1).strip() if title_m else aid)
                if chain_m:
                    summary += " | " + chain_m.group(1).strip()[:240]
                for target, direction in mies.items():
                    # Only associate AOP with target if target token appears in the AOP text
                    if target.lower() not in ctx.lower():
                        continue
                    key = f"{target}:{direction}"
                    if aid not in mie_to_aops[key]:
                        mie_to_aops[key][aid] = summary
    return {
        k: [{"aop_id": aid, "summary": summ} for aid, summ in sorted(v.items())[:4]]
        for k, v in mie_to_aops.items()
    }


def load_uniprot_cache(uniprot_dir: Path | None) -> dict[str, str]:
    """Load frozen reviewed human UniProt FUNCTION snippets if available."""
    cache: dict[str, str] = {}
    if uniprot_dir is None or not uniprot_dir.exists():
        return cache
    for p in uniprot_dir.glob("*.json"):
        try:
            obj = json.loads(p.read_text(encoding="utf-8"))
            target = obj.get("target") or p.stem
            func = obj.get("function_text") or obj.get("function") or ""
            if isinstance(func, list):
                func = " ".join(str(x) for x in func)
            func = re.sub(r"\(PubMed:[^)]+\)", "", str(func)).strip()
            if func:
                cache[target] = func[:320]
        except Exception:
            continue
    return cache


def load_unified_aop_db(db_json_path: Path) -> dict[str, list[dict[str, Any]]]:
    """Load precomputed Unified Causal AOP-Bio DB (`mie_to_paths`) for zero-latency lookup."""
    obj = json.loads(db_json_path.read_text(encoding="utf-8"))
    raw_map: dict[str, list[dict[str, Any]]] = obj.get("mie_to_paths") or {}
    out: dict[str, list[dict[str, Any]]] = {}
    for key, paths in raw_map.items():
        out[key] = [
            {
                "aop_id": ",".join(p.get("aop_ids") or []) or p.get("ao_id", "AOP"),
                "organ_system": p.get("organ_system", "systemic_other"),
                "confidence": p.get("confidence", 0.55),
                "summary": f"[{p.get('organ_system', 'other')}|conf={p.get('confidence', 0.55)}] {p.get('chain', '')}",
            }
            for p in paths
        ]
    return out


TOX_TARGET_TO_HGNC: dict[str, str] = {
    "ache": "ACHE",
    "pxr": "NR1I2",
    "car": "NR1I3",
    "fxr": "NR1H4",
    "lxr": "NR1H3",
    "cox1": "PTGS1",
    "cox-1": "PTGS1",
    "cox2": "PTGS2",
    "cox-2": "PTGS2",
    "gr": "NR3C1",
    "ppara": "PPARA",
    "ppar-a": "PPARA",
    "pparg": "PPARG",
    "ppar-g": "PPARG",
    "pparb": "PPARD",
    "ppar-b": "PPARD",
    "pde3": "PDE3A",
    "oat1": "SLC22A6",
    "oat3": "SLC22A8",
    "oct2": "SLC22A2",
    "bsep": "ABCB11",
    "mrp2": "ABCC2",
    "ntcp": "SLC10A1",
    "herg": "KCNH2",
    "nav1.5": "SCN5A",
    "cav1.2": "CACNA1C",
    "5-ht2b": "HTR2B",
    "5ht2b": "HTR2B",
    "5-ht2c": "HTR2C",
    "5ht2c": "HTR2C",
    "at1r": "AGTR1",
    "gaba-a": "GABRA1",
    "gabaa": "GABRA1",
    "nmda": "GRIN1",
    "sert": "SLC6A4",
    "d2": "DRD2",
    "m1": "CHRM1",
    "h1": "HRH1",
    "er": "ESR1",
    "era": "ESR1",
    "erb": "ESR2",
    "ar": "AR",
    "ahr": "AHR",
    "nrf2": "NFE2L2",
    "vegfr2": "KDR",
    "her2": "ERBB2",
    "nis": "SLC5A5",
    "tpo": "TPO",
}


def normalize_mie_target(target: str) -> str:
    t = (target or "").strip()
    if not t:
        return t
    return TOX_TARGET_TO_HGNC.get(t.lower(), t.upper())


def build_bio_aop_profile(
    mie_results: dict[str, str],
    aop_index: dict[str, list[dict[str, str]]],
    uniprot_cache: dict[str, str],
) -> dict[str, Any]:
    entries = []
    for target, direction in sorted(mie_results.items()):
        norm_t = normalize_mie_target(target)
        key = f"{norm_t}:{direction}"
        aops = aop_index.get(key) or aop_index.get(f"{target}:{direction}") or []
        uniprot_fn = uniprot_cache.get(norm_t) or uniprot_cache.get(target, "")
        entries.append(
            {
                "target": norm_t,
                "direction": direction,
                "aop_paths": aops,
                "uniprot_function": uniprot_fn,
            }
        )
    return {"mie_count": len(entries), "entries": entries}


def format_bio_aop_text(profile: dict[str, Any]) -> str:
    if not profile.get("entries"):
        return "MIE/Biology: None provided"
    lines = []
    for e in profile["entries"]:
        lines.append(f"- MIE: {e['target']} ({e['direction']})")
        for aop in e["aop_paths"][:3]:
            lines.append(f"  * {aop['aop_id']}: {aop['summary']}")
        if e["uniprot_function"]:
            lines.append(f"  * UniProt: {e['uniprot_function']}")
    return "\n".join(lines)
