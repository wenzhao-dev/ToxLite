#!/usr/bin/env python3
"""Module 1: Deterministic Chemistry & ADME Profile Provider."""

from __future__ import annotations

from typing import Any

from rdkit import Chem
from rdkit.Chem import Descriptors, FilterCatalog, QED, rdMolDescriptors


# Curated organ-relevant ADME / reactive metabolite SMARTS alerts
ADME_TOX_SMARTS: dict[str, tuple[str, str]] = {
    "cyp_furan_reactive": ("c1ccoc1", "Hepatotoxicity: furan ring (CYP metabolic activation risk)"),
    "cyp_thiophene_reactive": ("c1ccsc1", "Hepatotoxicity: thiophene ring (CYP epoxidation risk)"),
    "cyp_aniline_reactive": ("c1ccccc1[NH2,NH1]", "Hepatotoxicity: aromatic amine/aniline (reactive metabolite risk)"),
    "cyp_nitroaromatic": ("[c][N+](=O)[O-]", "Hepatotoxicity: nitroaromatic group (nitroreduction toxicity risk)"),
    "cyp_epoxide_aziridine": ("C1OC1", "General/Hepatic: epoxide (electrophilic covalent binding risk)"),
    "cyp_quinone_like": ("O=C1C=CC(=O)C=C1", "Hepatotoxicity: quinone (oxidative stress / GSH depletion)"),
    "renal_carboxylate_oat": ("C(=O)[OH,O-]", "Nephrotoxicity: organic anion motif (renal OAT transporter substrate/accumulation)"),
    "renal_sulfonamide": ("S(=O)(=O)N", "Nephrotoxicity: sulfonamide motif (crystalluria / tubular risk)"),
    "cardiac_basic_amine": ("[NX3;H2,H1,H0;!$(NC=O);!$(NS=O)]", "Cardiotoxicity: basic amine (hERG channel affinity contributor when lipophilic)"),
}

_COMPILED_ADME = {k: (Chem.MolFromSmarts(sm), desc) for k, (sm, desc) in ADME_TOX_SMARTS.items()}

_FILTER_PARAMS = FilterCatalog.FilterCatalogParams()
_FILTER_PARAMS.AddCatalog(FilterCatalog.FilterCatalogParams.FilterCatalogs.PAINS)
_FILTER_PARAMS.AddCatalog(FilterCatalog.FilterCatalogParams.FilterCatalogs.BRENK)
_FILTER_CATALOG = FilterCatalog.FilterCatalog(_FILTER_PARAMS)


def build_chem_adme_profile(smiles: str, iupac: str | None = None) -> dict[str, Any]:
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        return {"valid": False, "smiles": smiles, "iupac": iupac}

    mw = round(Descriptors.MolWt(mol), 2)
    logp = round(Descriptors.MolLogP(mol), 2)
    tpsa = round(rdMolDescriptors.CalcTPSA(mol), 2)
    hbd = int(rdMolDescriptors.CalcNumHBD(mol))
    hba = int(rdMolDescriptors.CalcNumHBA(mol))
    rot = int(rdMolDescriptors.CalcNumRotatableBonds(mol))
    qed = round(QED.qed(mol), 3)

    # Structural alerts (PAINS + Brenk)
    matches = _FILTER_CATALOG.GetMatches(mol)
    structural_alerts = sorted({m.GetDescription() for m in matches})[:8]

    # Organ-specific ADME / reactive alerts
    adme_alerts = []
    for name, (patt, desc) in _COMPILED_ADME.items():
        if patt is not None and mol.HasSubstructMatch(patt):
            if name == "cardiac_basic_amine" and logp < 2.5:
                continue  # hERG risk mainly elevated for lipophilic basic amines
            adme_alerts.append({"id": name, "note": desc})

    return {
        "valid": True,
        "canon_smiles": Chem.MolToSmiles(mol, canonical=True),
        "iupac": iupac,
        "descriptors": {
            "MW": mw,
            "LogP": logp,
            "TPSA": tpsa,
            "HBD": hbd,
            "HBA": hba,
            "RotBonds": rot,
            "QED": qed,
        },
        "structural_alerts": structural_alerts,
        "adme_alerts": adme_alerts,
    }


def format_chem_adme_text(profile: dict[str, Any]) -> str:
    if not profile.get("valid"):
        return f"SMILES: {profile.get('smiles')} (invalid)"
    d = profile["descriptors"]
    lines = [f"SMILES: {profile['canon_smiles']}"]
    if profile.get("iupac"):
        lines.append(f"IUPAC: {profile['iupac']}")
    lines.append(
        f"PhysChem: MW={d['MW']}, LogP={d['LogP']}, TPSA={d['TPSA']}, HBD={d['HBD']}, HBA={d['HBA']}, QED={d['QED']}"
    )
    if profile["structural_alerts"]:
        lines.append("StructuralAlerts(PAINS/Brenk): " + "; ".join(profile["structural_alerts"]))
    if profile["adme_alerts"]:
        lines.append("ADME/OrganAlerts: " + "; ".join(a["note"] for a in profile["adme_alerts"]))
    return "\n".join(lines)
