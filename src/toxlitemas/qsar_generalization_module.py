#!/usr/bin/env python3
"""QSAR Generalization Module for Tox-LiteMAS:
  1. Physicochemical & Exposure Priors (Pfizer 3/75, GSK 4/400, cLogP, TPSA, Fsp3, BasicN)
  2. Applicability Domain (AD) Gating (IN_AD / BORDERLINE_AD / OUT_OF_AD)
  3. Matched Molecular Pair (MMP) Quantitative Delta-SAR vs. Toxic & Confirmed-Safe Anchors
  4. High-Precision Sparse & Organ-Filtered AOP Mechanism Guard (prevents State Contamination)
"""
from __future__ import annotations

from typing import Any

from rdkit import Chem
from rdkit.Chem import Descriptors, Lipinski, rdMolDescriptors

BASIC_AMINE_SMARTS = Chem.MolFromSmarts("[NX3;H2,H1,H0;!$(NC=O);!$(NS=O);!$(N[a])]")


def compute_qsar_physchem_priors(smiles: str) -> dict[str, Any]:
    """Compute cross-scaffold invariant physicochemical & clinical safety QSAR priors."""
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        return {"valid": False}

    mw = round(float(Descriptors.MolWt(mol)), 1)
    clogp = round(float(Descriptors.MolLogP(mol)), 2)
    tpsa = round(float(rdMolDescriptors.CalcTPSA(mol)), 1)
    fsp3 = round(float(rdMolDescriptors.CalcFractionCSP3(mol)), 2)
    hbd = int(Lipinski.NumHDonors(mol))
    hba = int(Lipinski.NumHAcceptors(mol))
    basic_n = len(mol.GetSubstructMatches(BASIC_AMINE_SMARTS)) if BASIC_AMINE_SMARTS else 0

    pfizer_3_75_high_risk = (clogp > 3.0 and tpsa < 75.0)
    gsk_4_400_risk = (clogp > 4.0 and mw > 400.0)
    herg_physchem_risk = (clogp > 3.0 and basic_n >= 1)

    flags = []
    if pfizer_3_75_high_risk:
        flags.append("Pfizer_3/75_HighRisk(cLogP>3 & TPSA<75)")
    else:
        flags.append("Pfizer_3/75_SafeZone")
    if gsk_4_400_risk:
        flags.append("GSK_4/400_ElevatedRisk(cLogP>4 & MW>400)")
    if herg_physchem_risk:
        flags.append("hERG_LipophilicBase_Motif(cLogP>3 & BasicN>=1)")

    return {
        "valid": True,
        "mw": mw,
        "clogp": clogp,
        "tpsa": tpsa,
        "fsp3": fsp3,
        "hbd": hbd,
        "hba": hba,
        "basic_n": basic_n,
        "pfizer_3_75_high_risk": pfizer_3_75_high_risk,
        "gsk_4_400_risk": gsk_4_400_risk,
        "herg_physchem_risk": herg_physchem_risk,
        "flags": flags,
    }


def assess_applicability_domain(max_tox_sim: float, max_safe_sim: float) -> dict[str, Any]:
    """Classify Applicability Domain (AD) tier based on nearest-neighbor Tanimoto."""
    max_sim = max(max_tox_sim, max_safe_sim)
    if max_sim >= 0.50:
        tier = "IN_AD"
        guidance = "In-Domain analog available: weigh Dual-Polarity Read-Across + MMP Delta-SAR heavily."
    elif max_sim >= 0.35:
        tier = "BORDERLINE_AD"
        guidance = "Borderline AD: balance Read-Across with QSAR physicochemical priors & high-precision AOP."
    else:
        tier = "OUT_OF_AD"
        guidance = "Out-of-AD novel scaffold: ignore weak analogs; rely on QSAR physicochemical priors & structural alerts."
    return {"ad_tier": tier, "max_sim": round(max_sim, 4), "guidance": guidance}


def compute_mmp_delta_sar(
    query_physchem: dict[str, Any],
    anchor_smiles: str,
    anchor_polarity: str,
    chem_delta: dict[str, list[str]],
    target_organ: str,
) -> str:
    """Compute quantitative Matched Molecular Pair (MMP) Delta-SAR relative to an anchor drug."""
    a_pc = compute_qsar_physchem_priors(anchor_smiles)
    if not query_physchem.get("valid") or not a_pc.get("valid"):
        return ""
    d_logp = round(query_physchem["clogp"] - a_pc["clogp"], 2)
    d_tpsa = round(query_physchem["tpsa"] - a_pc["tpsa"], 1)
    d_basic = int(query_physchem["basic_n"] - a_pc["basic_n"])
    gained = chem_delta.get("query_only_alerts") or []
    lost = chem_delta.get("anchor_only_alerts") or []

    notes = []
    org_l = target_organ.lower()
    if "cardio" in org_l or "herg" in org_l:
        if d_logp >= 0.7 or d_basic > 0:
            notes.append("Delta-SAR: higher lipophilicity/basicity -> UP-regulates hERG risk")
        elif d_logp <= -0.7 or (d_basic < 0 and d_tpsa >= 15):
            notes.append("Delta-SAR: reduced lipophilicity/basicity -> DOWN-regulates hERG risk")
    elif "hepato" in org_l or "liver" in org_l or "dili" in org_l:
        if gained or (d_logp >= 1.0 and d_tpsa <= -15):
            notes.append("Delta-SAR: gained reactive alerts / higher lipophilicity -> UP-regulates DILI risk")
        elif lost and d_tpsa >= 15:
            notes.append("Delta-SAR: removed reactive alerts & higher polarity -> DOWN-regulates DILI risk")

    summary = f"MMP_Delta(vs {anchor_polarity}): dLogP={d_logp:+.2f}, dTPSA={d_tpsa:+.1f}, dBasicN={d_basic:+d}"
    if notes:
        summary += " | " + "; ".join(notes)
    return summary


def filter_organ_specific_aop(bio_profile: dict[str, Any], target_organ_system: str) -> dict[str, Any]:
    """Keep ONLY AOP paths directly linked to the target organ system to prevent cross-organ state contamination."""
    target_sys = target_organ_system.lower()
    filtered_entries = []
    for e in bio_profile.get("entries") or []:
        kept_paths = [
            p for p in (e.get("aop_paths") or [])
            if target_sys in str(p.get("organ_system", "")).lower()
        ]
        if kept_paths:
            filtered_entries.append({**e, "aop_paths": kept_paths[:2]})
    return {"mie_count": len(filtered_entries), "entries": filtered_entries}


def format_qsar_context(
    physchem: dict[str, Any],
    ad_info: dict[str, Any],
    mmp_lines: list[str],
) -> str:
    """Render concise QSAR Generalization block for Symmetric JEV context."""
    lines = [
        f"QSAR Physicochemical Priors: MW={physchem.get('mw')}, cLogP={physchem.get('clogp')}, "
        f"TPSA={physchem.get('tpsa')}, Fsp3={physchem.get('fsp3')}, BasicN={physchem.get('basic_n')}; "
        f"Rules=[{', '.join(physchem.get('flags') or [])}]",
        f"Applicability Domain: {ad_info['ad_tier']} (max_Tanimoto={ad_info['max_sim']}) — {ad_info['guidance']}",
    ]
    if mmp_lines:
        lines.append("MMP Quantitative Delta-SAR:")
        lines.extend(f"  - {ln}" for ln in mmp_lines)
    return "\n".join(lines)
