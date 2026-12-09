#!/usr/bin/env python3
"""Step 1 Training-Free Generalization Module for Tox-LiteMAS v4:
  1. Neutral Safe-Drug Physicochemical Percentiles (ADMET-AI style, zero biased HighRisk prose)
  2. Hybrid Scaffold-Hopping Dual-Polarity Read-Across (ECFP4 + RDKit ErG + Uni-Mol 3D + BRICS fallback)
  3. OECD/OASIS Non-Gene Covalent Reactivity -> Unified Causal AOP-Bio DB (organ-filtered, sparse)
"""
from __future__ import annotations

import json
from collections import defaultdict, deque
from pathlib import Path
from typing import Any

import numpy as np
from rdkit import Chem, DataStructs
from rdkit.Chem import AllChem, BRICS, Descriptors, Lipinski, rdMolDescriptors, rdReducedGraphs

from chem_adme_module import build_chem_adme_profile

BASIC_AMINE_SMARTS = Chem.MolFromSmarts("[NX3;H2,H1,H0;!$(NC=O);!$(NS=O);!$(N[a])]")

# High-specificity OECD/OASIS covalent reactivity alerts -> verified non-gene MIE node IDs in Library B
OECD_NONGENE_MIE_RULES: list[dict[str, Any]] = [
    {
        "id": "oecd_quinone_michael",
        "label": "Quinone / Michael-type electrophile",
        "smarts": "O=C1C=CC(=O)C=C1",
        "mie_nodes": ["Event:396", "Event:926"],
    },
    {
        "id": "oecd_epoxide_aziridine",
        "label": "Direct alkylating epoxide/aziridine (SN2)",
        "smarts": "[C,c]1[O,N][C,c]1",
        "mie_nodes": ["Event:244", "Event:373"],
    },
    {
        "id": "oecd_mustard_alkylator",
        "label": "Nitrogen mustard bifunctional alkylator",
        "smarts": "N(CC[Cl,Br,I])CC[Cl,Br,I]",
        "mie_nodes": ["Event:244", "Event:373"],
    },
    {
        "id": "oecd_acylator",
        "label": "Acylating isocyanate/anhydride/acyl halide",
        "smarts": "[$(N=C=O),$(C(=O)OC(=O)),$(C(=O)[Cl,Br])]",
        "mie_nodes": ["Event:396", "Event:1509"],
    },
    {
        "id": "oecd_nitroaromatic",
        "label": "Nitroaromatic (metabolic nitroreduction / ROS)",
        "smarts": "[c][N+](=O)[O-]",
        "mie_nodes": ["Event:396", "Event:1392"],
    },
    {
        "id": "oecd_furan_bioactivation",
        "label": "Furan ring (CYP epoxidation / covalent binding)",
        "smarts": "c1ccoc1",
        "mie_nodes": ["Event:396"],
    },
    {
        "id": "oecd_mitochondrial_uncoupler",
        "label": "Polynitro/polyhalo phenolic uncoupler",
        "smarts": "[OH]c1c([N+](=O)[O-])cc([N+](=O)[O-])cc1",
        "mie_nodes": ["Event:1446"],
    },
]
_COMPILED_OECD_RULES = [
    {**r, "patt": Chem.MolFromSmarts(r["smarts"])} for r in OECD_NONGENE_MIE_RULES
]


def compute_neutral_physchem(smiles: str) -> dict[str, Any]:
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        return {"valid": False}
    return {
        "valid": True,
        "mw": round(float(Descriptors.MolWt(mol)), 1),
        "clogp": round(float(Descriptors.MolLogP(mol)), 2),
        "tpsa": round(float(rdMolDescriptors.CalcTPSA(mol)), 1),
        "fsp3": round(float(rdMolDescriptors.CalcFractionCSP3(mol)), 2),
        "hbd": int(Lipinski.NumHDonors(mol)),
        "hba": int(Lipinski.NumHAcceptors(mol)),
        "basic_n": len(mol.GetSubstructMatches(BASIC_AMINE_SMARTS)) if BASIC_AMINE_SMARTS else 0,
    }


class SafeDrugPhysChemReference:
    """Computes strictly neutral percentile ranks relative to Library A's CONFIRMED_SAFE_CLINICAL drugs."""

    KEYS = ("mw", "clogp", "tpsa", "fsp3", "basic_n")

    def __init__(self, anchor_entries: list[dict[str, Any]]):
        vals: dict[str, list[float]] = {k: [] for k in self.KEYS}
        for e in anchor_entries:
            if e.get("polarity") != "CONFIRMED_SAFE_CLINICAL":
                continue
            pc = e.get("_physchem") or compute_neutral_physchem(e["canon_smiles"])
            if not pc.get("valid"):
                continue
            for k in self.KEYS:
                vals[k].append(float(pc[k]))
        self.ref_arrays = {k: np.sort(np.asarray(v, dtype=np.float32)) for k, v in vals.items()}
        self.n_safe = len(next(iter(self.ref_arrays.values()))) if self.ref_arrays else 0

    def percentile(self, key: str, val: float) -> int:
        arr = self.ref_arrays.get(key)
        if arr is None or len(arr) == 0:
            return 50
        rank = int(np.searchsorted(arr, val, side="right"))
        return max(1, min(99, int(round(100.0 * rank / len(arr)))))

    def format_neutral_physchem(self, pc: dict[str, Any]) -> str:
        if not pc.get("valid"):
            return "Neutral PhysChem: invalid structure"
        return (
            f"Neutral PhysChem (percentile vs {self.n_safe} clinical safe drugs): "
            f"MW={pc['mw']} [{self.percentile('mw', pc['mw'])}th pct], "
            f"cLogP={pc['clogp']} [{self.percentile('clogp', pc['clogp'])}th pct], "
            f"TPSA={pc['tpsa']} [{self.percentile('tpsa', pc['tpsa'])}th pct], "
            f"Fsp3={pc['fsp3']} [{self.percentile('fsp3', pc['fsp3'])}th pct], "
            f"BasicN={pc['basic_n']} [{self.percentile('basic_n', pc['basic_n'])}th pct]"
        )


def _ecfp4_bv(smiles: str, n_bits: int = 1024):
    mol = Chem.MolFromSmiles(smiles)
    return AllChem.GetMorganFingerprintAsBitVect(mol, 2, nBits=n_bits) if mol is not None else None


def _erg_vec(smiles: str) -> np.ndarray | None:
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        return None
    v = np.asarray(rdReducedGraphs.GetErGFingerprint(mol), dtype=np.float32)
    n = float(np.linalg.norm(v))
    return v / n if n > 1e-8 else np.zeros_like(v)


def _brics_frags(smiles: str) -> set[str]:
    mol = Chem.MolFromSmiles(smiles)
    if mol is None or mol.GetNumHeavyAtoms() > 60:
        return set()
    try:
        bonds = list(BRICS.FindBRICSBonds(mol))
        if not bonds:
            return set()
        bond_idxs = [mol.GetBondBetweenAtoms(a, b).GetIdx() for (a, b), _ in bonds[:12]]
        if not bond_idxs:
            return set()
        frag_mol = Chem.FragmentOnBonds(mol, bond_idxs, addDummies=False)
        frags = Chem.GetMolFrags(frag_mol, asMols=False)
        out = set()
        for atom_ids in frags:
            if len(atom_ids) >= 5:
                sub = Chem.MolFragmentToSmiles(mol, atomsToUse=list(atom_ids), canonical=True)
                if len(sub) >= 6:
                    out.add(sub)
        return out
    except Exception:
        return set()


class HybridDualPolarityIndex:
    """Zero-training scaffold-hopping Dual-Polarity Read-Across:
    ECFP4 + RDKit ErG Pharmacophore + Pretrained Uni-Mol 3D Embeddings + BRICS Fragment Fallback.
    """

    def __init__(self, anchor_db_json: Path, unimol_npz: Path | None = None):
        obj = json.loads(anchor_db_json.read_text(encoding="utf-8"))
        unimol_map: dict[str, np.ndarray] = {}
        if unimol_npz is not None and unimol_npz.exists():
            z = np.load(unimol_npz, allow_pickle=True)
            for aid, emb in zip(z["anchor_ids"], z["embeds"]):
                unimol_map[str(aid)] = np.asarray(emb, dtype=np.float32)

        self.entries: list[dict[str, Any]] = []
        self.fps = []
        erg_list = []
        uni_list = []
        uni_valid = []

        for a in obj.get("anchors") or []:
            smi = a["canon_smiles"]
            fp = _ecfp4_bv(smi)
            erg = _erg_vec(smi)
            if fp is None or erg is None:
                continue
            chem = build_chem_adme_profile(smi)
            alert_ids = {x["id"] for x in chem.get("adme_alerts", [])}
            pc = compute_neutral_physchem(smi)
            frags = _brics_frags(smi)
            self.fps.append(fp)
            erg_list.append(erg)
            u = unimol_map.get(a["anchor_id"])
            if u is not None and np.isfinite(u).all() and np.linalg.norm(u) > 1e-6:
                uni_list.append(u / np.linalg.norm(u))
                uni_valid.append(True)
            else:
                uni_list.append(np.zeros(512, dtype=np.float32))
                uni_valid.append(False)
            self.entries.append(
                {**a, "adme_alert_ids": alert_ids, "_physchem": pc, "_brics": frags}
            )

        self.erg_mat = np.vstack(erg_list).astype(np.float32)
        self.uni_mat = np.vstack(uni_list).astype(np.float32)
        self.uni_valid = np.asarray(uni_valid, dtype=bool)
        self.safe_ref = SafeDrugPhysChemReference(self.entries)

    def retrieve_hybrid(
        self,
        query_smiles: str,
        query_adme_alert_ids: set[str],
        query_unimol_emb: np.ndarray | None = None,
        top_k_per_polarity: int = 2,
        min_hybrid_sim: float = 0.35,
        exclude_sources: set[str] | None = None,
        exclude_inchikey14: set[str] | None = None,
    ) -> dict[str, Any]:
        q_fp = _ecfp4_bv(query_smiles)
        q_erg = _erg_vec(query_smiles)
        if q_fp is None or q_erg is None or not self.fps:
            return {
                "toxic_anchors": [],
                "safe_anchors": [],
                "brics_fallback": [],
                "ad_tier": "OUT_OF_AD",
                "max_hybrid_sim": 0.0,
                "max_ecfp4_sim": 0.0,
                "sim_delta": 0.0,
                "cliff_conflict": False,
            }

        ex_src = exclude_sources or set()
        ex_ik = exclude_inchikey14 or set()

        sim_ecfp4 = np.asarray(DataStructs.BulkTanimotoSimilarity(q_fp, self.fps), dtype=np.float32)
        sim_erg = np.clip(self.erg_mat @ q_erg, 0.0, 1.0)

        has_uni = (
            query_unimol_emb is not None
            and np.isfinite(query_unimol_emb).all()
            and float(np.linalg.norm(query_unimol_emb)) > 1e-6
        )
        if has_uni:
            q_u = (query_unimol_emb / np.linalg.norm(query_unimol_emb)).astype(np.float32)
            raw_uni = np.clip(self.uni_mat @ q_u, 0.0, 1.0)
            # Stretch Uni-Mol 512-d cosine [0.65, 1.0] -> [0.0, 1.0] to align scale with ECFP4/ErG
            sim_uni_cal = np.clip((raw_uni - 0.65) / 0.35, 0.0, 1.0)
            sim_uni_cal = np.where(self.uni_valid, sim_uni_cal, sim_erg)
            hybrid = 0.50 * sim_ecfp4 + 0.25 * sim_erg + 0.25 * sim_uni_cal
        else:
            raw_uni = np.zeros_like(sim_ecfp4)
            hybrid = 0.65 * sim_ecfp4 + 0.35 * sim_erg

        ranked = np.argsort(-hybrid)
        q_pc = compute_neutral_physchem(query_smiles)

        toxic_hits, safe_hits = [], []
        max_ecfp4_clean = 0.0
        for idx in ranked:
            e = self.entries[int(idx)]
            if e["canon_smiles"] == query_smiles:
                continue
            if e.get("inchikey14") and e["inchikey14"] in ex_ik:
                continue
            if ex_src and any(s in ex_src for s in e.get("source_datasets", [])):
                continue

            h_sim = round(float(hybrid[idx]), 4)
            e_sim = round(float(sim_ecfp4[idx]), 4)
            if e_sim > max_ecfp4_clean:
                max_ecfp4_clean = e_sim
            if h_sim < min_hybrid_sim:
                break

            pol = e["polarity"]
            a_pc = e["_physchem"]
            mmp_neutral = ""
            if q_pc.get("valid") and a_pc.get("valid"):
                mmp_neutral = (
                    f"dLogP={q_pc['clogp'] - a_pc['clogp']:+.2f}, "
                    f"dTPSA={q_pc['tpsa'] - a_pc['tpsa']:+.1f}, "
                    f"dBasicN={q_pc['basic_n'] - a_pc['basic_n']:+d}"
                )

            rec = {
                "anchor_id": e["anchor_id"],
                "name": e.get("name", e["anchor_id"]),
                "polarity": pol,
                "safe_scope": e.get("safe_scope", ""),
                "hybrid_sim": h_sim,
                "ecfp4": e_sim,
                "erg": round(float(sim_erg[idx]), 3),
                "unimol3d": round(float(raw_uni[idx]), 3) if has_uni else None,
                "known_toxic_organs": e.get("known_toxic_organs", []),
                "mmp_neutral": mmp_neutral,
                "chem_delta": {
                    "anchor_only_alerts": sorted(e["adme_alert_ids"] - query_adme_alert_ids),
                    "query_only_alerts": sorted(query_adme_alert_ids - e["adme_alert_ids"]),
                },
            }
            if pol == "CONFIRMED_TOXIC" and len(toxic_hits) < top_k_per_polarity:
                toxic_hits.append(rec)
            elif pol == "CONFIRMED_SAFE_CLINICAL" and len(safe_hits) < top_k_per_polarity:
                safe_hits.append(rec)
            if len(toxic_hits) >= top_k_per_polarity and len(safe_hits) >= top_k_per_polarity:
                break

        max_tox = toxic_hits[0]["hybrid_sim"] if toxic_hits else 0.0
        max_safe = safe_hits[0]["hybrid_sim"] if safe_hits else 0.0
        max_h = max(max_tox, max_safe)
        if max_h >= 0.52:
            ad_tier = "IN_AD"
        elif max_h >= 0.35:
            ad_tier = "BORDERLINE_AD"
        else:
            ad_tier = "OUT_OF_AD"

        # BRICS fragment fallback when OUT_OF_AD
        brics_hits = []
        if ad_tier == "OUT_OF_AD":
            q_frags = _brics_frags(query_smiles)
            if q_frags:
                best_tox_f, best_safe_f = None, None
                for e in self.entries:
                    if e["canon_smiles"] == query_smiles:
                        continue
                    if e.get("inchikey14") and e["inchikey14"] in ex_ik:
                        continue
                    if ex_src and any(s in ex_src for s in e.get("source_datasets", [])):
                        continue
                    shared = q_frags & e["_brics"]
                    if not shared:
                        continue
                    max_len = max(len(x) for x in shared)
                    if e["polarity"] == "CONFIRMED_TOXIC":
                        if best_tox_f is None or max_len > best_tox_f[0]:
                            best_tox_f = (max_len, e["name"], e.get("known_toxic_organs", []), max(shared, key=len))
                    elif e["polarity"] == "CONFIRMED_SAFE_CLINICAL":
                        if best_safe_f is None or max_len > best_safe_f[0]:
                            best_safe_f = (max_len, e["name"], e.get("safe_scope", ""), max(shared, key=len))
                if best_tox_f:
                    brics_hits.append(f"[TOXIC_FRAG] {best_tox_f[1]} (Organs={best_tox_f[2]}, shared_BRICS={best_tox_f[3][:30]})")
                if best_safe_f:
                    brics_hits.append(f"[SAFE_FRAG] {best_safe_f[1]} (scope={best_safe_f[2]}, shared_BRICS={best_safe_f[3][:30]})")

        return {
            "ad_tier": ad_tier,
            "max_hybrid_sim": round(max_h, 4),
            "max_ecfp4_sim": round(max_ecfp4_clean, 4),
            "max_toxic_sim": max_tox,
            "max_safe_sim": max_safe,
            "sim_delta": round(max_tox - max_safe, 4),
            "cliff_conflict": (max_tox >= 0.48 and max_safe >= 0.48),
            "toxic_anchors": toxic_hits,
            "safe_anchors": safe_hits,
            "brics_fallback": brics_hits,
        }


class NonGeneReactivityAOPMapper:
    """Maps high-specificity OECD/OASIS covalent reactivity alerts directly to Library B non-gene MIE -> AO paths."""

    def __init__(self, aop_db_json: Path):
        db = json.loads(aop_db_json.read_text(encoding="utf-8"))
        self.nodes = db["nodes"]
        self.adj: dict[str, list[tuple[str, float]]] = defaultdict(list)
        for e in db["edges"]:
            self.adj[e["source"]].append((e["target"], float(e.get("weight", 0.6))))
        self._cache: dict[tuple[str, str], list[str]] = {}

    def _get_organ_paths(self, start_id: str, organ_sys: str, max_hops: int = 4) -> list[str]:
        ck = (start_id, organ_sys)
        if ck in self._cache:
            return self._cache[ck]
        if start_id not in self.nodes:
            self._cache[ck] = []
            return []
        q = deque([(start_id, [self.nodes[start_id]["name"]])])
        visited = {start_id}
        found = []
        target_tokens = [t.strip().lower() for t in organ_sys.split("|")]
        while q and len(found) < 2:
            curr, path = q.popleft()
            if len(path) - 1 > max_hops:
                continue
            nd = self.nodes.get(curr, {})
            if nd.get("node_type") == "AO":
                osys = str(nd.get("organ_system", "")).lower()
                if any(tok in osys for tok in target_tokens):
                    found.append(" -> ".join(path))
                continue
            for nxt, _ in self.adj.get(curr, []):
                if nxt not in visited:
                    visited.add(nxt)
                    q.append((nxt, path + [self.nodes.get(nxt, {}).get("name", nxt)]))
        self._cache[ck] = found
        return found

    def map_molecule(self, smiles: str, target_organ_sys: str) -> list[str]:
        mol = Chem.MolFromSmiles(smiles)
        if mol is None:
            return []
        lines = []
        seen_paths = set()
        for rule in _COMPILED_OECD_RULES:
            patt = rule["patt"]
            if patt is None or not mol.HasSubstructMatch(patt):
                continue
            for mie_id in rule["mie_nodes"]:
                for p in self._get_organ_paths(mie_id, target_organ_sys):
                    if p not in seen_paths:
                        seen_paths.add(p)
                        lines.append(f"- [{rule['label']}] {p}")
                        if len(lines) >= 2:
                            return lines
        return lines


def format_step1_context(
    chem_txt: str,
    neutral_physchem_txt: str,
    ra: dict[str, Any],
    nongene_aop_lines: list[str],
) -> str:
    parts = [chem_txt, neutral_physchem_txt]
    ad_tier = ra["ad_tier"]
    parts.append(
        f"Applicability Domain: {ad_tier} "
        f"(hybrid_sim={ra['max_hybrid_sim']:.3f}, ecfp4={ra['max_ecfp4_sim']:.3f}, "
        f"sim_delta={ra['sim_delta']:+.3f}, cliff_conflict={ra['cliff_conflict']})"
    )
    if ra["toxic_anchors"] or ra["safe_anchors"]:
        ra_lines = ["Hybrid Dual-Polarity Read-Across (ECFP4 + ErG + Uni-Mol 3D):"]
        for a in ra["toxic_anchors"]:
            u_str = f", UniMol3D={a['unimol3d']}" if a["unimol3d"] is not None else ""
            ra_lines.append(
                f"- [TOXIC] {a['name']} (hybrid={a['hybrid_sim']}, ECFP4={a['ecfp4']}, ErG={a['erg']}{u_str}): "
                f"Organs={a['known_toxic_organs']}; MMP({a['mmp_neutral']}); "
                f"ChemDelta(query_only={a['chem_delta']['query_only_alerts'] or 'none'}, "
                f"anchor_only={a['chem_delta']['anchor_only_alerts'] or 'none'})"
            )
        for a in ra["safe_anchors"]:
            u_str = f", UniMol3D={a['unimol3d']}" if a["unimol3d"] is not None else ""
            ra_lines.append(
                f"- [CONFIRMED_SAFE:{a['safe_scope']}] {a['name']} (hybrid={a['hybrid_sim']}, ECFP4={a['ecfp4']}, ErG={a['erg']}{u_str}): "
                f"MMP({a['mmp_neutral']}); "
                f"ChemDelta(query_only={a['chem_delta']['query_only_alerts'] or 'none'}, "
                f"anchor_only={a['chem_delta']['anchor_only_alerts'] or 'none'})"
            )
        parts.append("\n".join(ra_lines))
    elif ra.get("brics_fallback"):
        parts.append("BRICS Fragment Read-Across (OUT_OF_AD fallback):\n" + "\n".join(f"- {x}" for x in ra["brics_fallback"]))
    else:
        parts.append("Hybrid Dual-Polarity Read-Across: No analog above threshold (novel scaffold).")

    if nongene_aop_lines:
        parts.append("OECD Non-Gene Reactivity AOP Paths (organ-filtered):\n" + "\n".join(nongene_aop_lines))
    return "\n\n".join(parts)
