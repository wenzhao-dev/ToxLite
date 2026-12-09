#!/usr/bin/env python3
"""Step 2 Training-Free v4 Module for Tox-LiteMAS:
  1. ADMET-AI Upstream Exposure & Metabolism Provider (strictly blocks all toxicity endpoints!)
  2. EMBL-EBI ChEMBL 37 Multitask ONNX Target Provider (Active>=0.80 + Inactive<=0.10 exclusion,
     organ-filtered Library B AOP unlocking, anti-leakage target masking, and GenRA bioactivity vector)
  3. Fallback-Only GenRA Hybrid Dual-Polarity Read-Across:
     - IN_AD / BORDERLINE_AD (ECFP4 >= 0.35): pure ECFP4 Dual-Polarity + neutral MMP Delta-SAR
     - OUT_OF_AD (ECFP4 < 0.35): GenRA Hybrid (ECFP4 + ErG + Uni-Mol 3D + ChEMBL37 Bio) at thr>=0.45 + BRICS fallback
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import onnxruntime as ort
from rdkit import Chem, DataStructs
from rdkit.Chem import AllChem, rdMolDescriptors

from bio_aop_module import load_unified_aop_db
from chem_adme_module import build_chem_adme_profile
from step1_training_free_module import (
    NonGeneReactivityAOPMapper,
    SafeDrugPhysChemReference,
    _brics_frags,
    _ecfp4_bv,
    _erg_vec,
    compute_neutral_physchem,
)

# Strictly NON-TOXICITY upstream ADME exposure/metabolism keys from ADMET-AI
ALLOWED_ADME_KEYS: list[tuple[str, str]] = [
    ("Bioavailability_Ma", "OralBioavail"),
    ("Caco2_Wang", "Caco2"),
    ("BBB_Martins", "BBB"),
    ("PPBR_AZ", "PPBR"),
    ("Clearance_Hepatocyte_AZ", "HepClearance"),
    ("CYP3A4_Veith", "CYP3A4_Inh"),
    ("CYP2D6_Veith", "CYP2D6_Inh"),
    ("CYP2C9_Veith", "CYP2C9_Inh"),
]

# Organ core safety targets for high-confidence Inactive exclusion reporting
ORGAN_CORE_TARGETS: dict[str, list[str]] = {
    "cardio": ["ADRA1A", "ADRB1", "ADRB2", "HTR2B", "AGTR1", "PDE3A", "CACNA1C", "SCN5A", "PTGS2"],
    "liver": ["NR1I2", "NR1H4", "PPARA", "PPARG", "AHR", "CYP3A4", "CYP2C9", "PTGS1", "PTGS2"],
    "clintox": ["ADRA1A", "ADRB1", "HTR2B", "DRD2", "CHRM1", "NR1I2", "PPARG", "CYP3A4", "PTGS1"],
}


class ADMETExposureProvider:
    """Zero-training ADMET-AI wrapper strictly restricted to upstream ADME exposure & metabolism."""

    def __init__(self):
        from admet_ai import ADMETModel

        self.model = ADMETModel()

    def predict_batch(self, smiles_list: list[str]) -> dict[str, dict[str, Any]]:
        df = self.model.predict(smiles=smiles_list)
        out: dict[str, dict[str, Any]] = {}
        for idx, smi in enumerate(smiles_list):
            row = df.iloc[idx]
            rec: dict[str, Any] = {}
            for raw_k, short_k in ALLOWED_ADME_KEYS:
                if raw_k in df.columns:
                    val = float(row[raw_k])
                    pct_k = f"{raw_k}_drugbank_approved_percentile"
                    pct = int(round(float(row[pct_k]))) if pct_k in df.columns else None
                    rec[short_k] = (round(val, 2), pct)
            out[smi] = rec
        return out

    @staticmethod
    def format_exposure_text(exp: dict[str, Any]) -> str:
        if not exp:
            return ""
        items = []
        for k, (val, pct) in exp.items():
            if pct is not None:
                items.append(f"{k}={val} [{pct}th pct]")
            else:
                items.append(f"{k}={val}")
        return "ADME Exposure & Metabolism (ADMET-AI vs DrugBank approved): " + ", ".join(items)


class ChEMBL37TargetAOPProvider:
    """Zero-training EMBL-EBI ChEMBL 37 Multitask ONNX target predictor -> Library B AOP unlocker."""

    def __init__(self, model_dir: Path, aop_db_json: Path):
        opts = ort.SessionOptions()
        opts.intra_op_num_threads = 4
        opts.inter_op_num_threads = 1
        self.sess = ort.InferenceSession(
            str(model_dir / "chembl_37_multitask.onnx"),
            sess_options=opts,
            providers=["CPUExecutionProvider"],
        )
        self.inp_name = self.sess.get_inputs()[0].name
        self.target_ids: list[str] = [o.name for o in self.sess.get_outputs()]
        self.chembl_to_gene: dict[str, dict[str, Any]] = json.loads(
            (model_dir / "chembl37_to_hgnc.json").read_text(encoding="utf-8")
        )
        self.human_idxs: list[int] = [i for i, tid in enumerate(self.target_ids) if tid in self.chembl_to_gene]
        self.gene_to_idxs: dict[str, list[int]] = {}
        for i in self.human_idxs:
            g = self.chembl_to_gene[self.target_ids[i]]["gene"]
            self.gene_to_idxs.setdefault(g, []).append(i)

        self.aop_index = load_unified_aop_db(aop_db_json)
        # Map gene -> list of available (direction, paths) in Library B
        self.gene_to_aop_keys: dict[str, list[str]] = {}
        for key in self.aop_index.keys():
            g = key.split(":", 1)[0].upper()
            self.gene_to_aop_keys.setdefault(g, []).append(key)

    def predict_raw(self, smiles: str) -> np.ndarray | None:
        mol = Chem.MolFromSmiles(smiles)
        if mol is None:
            return None
        fp = rdMolDescriptors.GetMorganFingerprintAsBitVect(mol, 2, nBits=1024)
        arr = np.zeros((1024,), dtype=np.float32)
        DataStructs.ConvertToNumpyArray(fp, arr)
        preds = np.concatenate(self.sess.run(None, {self.inp_name: arr})).ravel().astype(np.float32)
        return preds

    def predict_bioactivity_vec(self, smiles: str) -> np.ndarray | None:
        preds = self.predict_raw(smiles)
        if preds is None:
            return None
        vec = preds[self.human_idxs]
        n = float(np.linalg.norm(vec))
        return vec / n if n > 1e-8 else np.zeros_like(vec)

    def unlock_library_b(
        self,
        smiles: str,
        target_organ_sys: str,
        organ_key: str,
        active_thr: float = 0.80,
        inactive_thr: float = 0.10,
        mask_genes: set[str] | None = None,
    ) -> dict[str, Any]:
        preds = self.predict_raw(smiles)
        if preds is None:
            return {"active_paths": [], "inactive_exclusions": [], "active_genes": []}

        masked = {g.upper() for g in (mask_genes or set())}
        org_tokens = [t.strip().lower() for t in target_organ_sys.split("|")]

        active_hits: list[tuple[float, str, str]] = []
        for gene, idxs in self.gene_to_idxs.items():
            if gene in masked or gene not in self.gene_to_aop_keys:
                continue
            p_max = float(max(preds[i] for i in idxs))
            if p_max < active_thr:
                continue
            for aop_key in self.gene_to_aop_keys[gene]:
                for path_obj in self.aop_index.get(aop_key, []):
                    osys = str(path_obj.get("organ_system", "")).lower()
                    if any(tok in osys for tok in org_tokens):
                        active_hits.append((p_max, f"{aop_key} (p={p_max:.2f})", path_obj["summary"]))
                        break
        active_hits.sort(key=lambda x: -x[0])

        # High-confidence Inactive exclusions on core safety panel for this organ
        inactive_genes = []
        for g in ORGAN_CORE_TARGETS.get(organ_key, []):
            if g in masked or g not in self.gene_to_idxs:
                continue
            p_max = float(max(preds[i] for i in self.gene_to_idxs[g]))
            if p_max <= inactive_thr:
                inactive_genes.append(f"{g}(p={p_max:.2f})")

        return {
            "active_genes": [x[1] for x in active_hits[:3]],
            "active_paths": [f"- [ChEMBL37 Active {x[1]}] {x[2]}" for x in active_hits[:2]],
            "inactive_exclusions": inactive_genes[:6],
        }


class FallbackGenRAIndex:
    """Fallback-Only GenRA Dual-Polarity Read-Across:
    - Uses pure ECFP4 when IN_AD / BORDERLINE_AD (ECFP4 >= 0.35) to preserve low Safe FPR.
    - Activates GenRA Hybrid (ECFP4 + ErG + Uni-Mol 3D + ChEMBL 37 Bioactivity) ONLY when OUT_OF_AD (ECFP4 < 0.35),
      with strict threshold >= 0.45 and BRICS fragment fallback.
    """

    def __init__(
        self,
        anchor_db_json: Path,
        unimol_npz: Path,
        chembl_provider: ChEMBL37TargetAOPProvider,
    ):
        obj = json.loads(anchor_db_json.read_text(encoding="utf-8"))
        z = np.load(unimol_npz, allow_pickle=True)
        unimol_map = {str(aid): np.asarray(emb, dtype=np.float32) for aid, emb in zip(z["anchor_ids"], z["embeds"])}

        self.entries: list[dict[str, Any]] = []
        self.fps = []
        erg_list, uni_list, uni_valid, bio_list = [], [], [], []

        for a in obj.get("anchors") or []:
            smi = a["canon_smiles"]
            fp = _ecfp4_bv(smi)
            erg = _erg_vec(smi)
            bio = chembl_provider.predict_bioactivity_vec(smi)
            if fp is None or erg is None or bio is None:
                continue
            chem = build_chem_adme_profile(smi)
            alert_ids = {x["id"] for x in chem.get("adme_alerts", [])}
            pc = compute_neutral_physchem(smi)
            frags = _brics_frags(smi)
            self.fps.append(fp)
            erg_list.append(erg)
            bio_list.append(bio)
            u = unimol_map.get(a["anchor_id"])
            if u is not None and np.isfinite(u).all() and np.linalg.norm(u) > 1e-6:
                uni_list.append(u / np.linalg.norm(u))
                uni_valid.append(True)
            else:
                uni_list.append(np.zeros(512, dtype=np.float32))
                uni_valid.append(False)
            self.entries.append({**a, "adme_alert_ids": alert_ids, "_physchem": pc, "_brics": frags})

        self.erg_mat = np.vstack(erg_list).astype(np.float32)
        self.uni_mat = np.vstack(uni_list).astype(np.float32)
        self.uni_valid = np.asarray(uni_valid, dtype=bool)
        self.bio_mat = np.vstack(bio_list).astype(np.float32)
        self.safe_ref = SafeDrugPhysChemReference(self.entries)

    def retrieve(
        self,
        query_smiles: str,
        query_adme_alert_ids: set[str],
        query_unimol_emb: np.ndarray | None,
        query_bio_vec: np.ndarray | None,
        top_k_per_polarity: int = 2,
        ecfp4_thr: float = 0.35,
        ood_hybrid_thr: float = 0.45,
        exclude_sources: set[str] | None = None,
        exclude_inchikey14: set[str] | None = None,
    ) -> dict[str, Any]:
        q_fp = _ecfp4_bv(query_smiles)
        q_erg = _erg_vec(query_smiles)
        if q_fp is None or q_erg is None or not self.fps:
            return {"mode": "EMPTY", "ad_tier": "OUT_OF_AD", "toxic_anchors": [], "safe_anchors": [], "brics_fallback": []}

        ex_src = exclude_sources or set()
        ex_ik = exclude_inchikey14 or set()
        q_pc = compute_neutral_physchem(query_smiles)

        sim_ecfp4 = np.asarray(DataStructs.BulkTanimotoSimilarity(q_fp, self.fps), dtype=np.float32)

        # Build clean mask (triple leak guard)
        valid_mask = np.ones(len(self.entries), dtype=bool)
        for i, e in enumerate(self.entries):
            if e["canon_smiles"] == query_smiles:
                valid_mask[i] = False
            elif e.get("inchikey14") and e["inchikey14"] in ex_ik:
                valid_mask[i] = False
            elif ex_src and any(s in ex_src for s in e.get("source_datasets", [])):
                valid_mask[i] = False

        clean_ecfp4 = np.where(valid_mask, sim_ecfp4, -1.0)
        max_ecfp4 = float(clean_ecfp4.max()) if len(clean_ecfp4) else 0.0

        def _collect(scores: np.ndarray, thr: float, mode_name: str, sim_erg=None, raw_uni=None, sim_bio=None):
            ranked = np.argsort(-scores)
            tox_hits, safe_hits = [], []
            for idx in ranked:
                if not valid_mask[int(idx)]:
                    continue
                s = round(float(scores[int(idx)]), 4)
                if s < thr:
                    break
                e = self.entries[int(idx)]
                pol = e["polarity"]
                a_pc = e["_physchem"]
                mmp = ""
                if q_pc.get("valid") and a_pc.get("valid"):
                    mmp = (
                        f"dLogP={q_pc['clogp'] - a_pc['clogp']:+.2f}, "
                        f"dTPSA={q_pc['tpsa'] - a_pc['tpsa']:+.1f}, "
                        f"dBasicN={q_pc['basic_n'] - a_pc['basic_n']:+d}"
                    )
                rec = {
                    "anchor_id": e["anchor_id"],
                    "name": e.get("name", e["anchor_id"]),
                    "polarity": pol,
                    "safe_scope": e.get("safe_scope", ""),
                    "score": s,
                    "ecfp4": round(float(sim_ecfp4[int(idx)]), 3),
                    "erg": round(float(sim_erg[int(idx)]), 3) if sim_erg is not None else None,
                    "unimol3d": round(float(raw_uni[int(idx)]), 3) if raw_uni is not None else None,
                    "bio_sim": round(float(sim_bio[int(idx)]), 3) if sim_bio is not None else None,
                    "known_toxic_organs": e.get("known_toxic_organs", []),
                    "mmp_neutral": mmp,
                    "chem_delta": {
                        "anchor_only_alerts": sorted(e["adme_alert_ids"] - query_adme_alert_ids),
                        "query_only_alerts": sorted(query_adme_alert_ids - e["adme_alert_ids"]),
                    },
                }
                if pol == "CONFIRMED_TOXIC" and len(tox_hits) < top_k_per_polarity:
                    tox_hits.append(rec)
                elif pol == "CONFIRMED_SAFE_CLINICAL" and len(safe_hits) < top_k_per_polarity:
                    safe_hits.append(rec)
                if len(tox_hits) >= top_k_per_polarity and len(safe_hits) >= top_k_per_polarity:
                    break
            max_t = tox_hits[0]["score"] if tox_hits else 0.0
            max_s = safe_hits[0]["score"] if safe_hits else 0.0
            return {
                "mode": mode_name,
                "max_ecfp4": round(max_ecfp4, 4),
                "max_toxic_sim": max_t,
                "max_safe_sim": max_s,
                "sim_delta": round(max_t - max_s, 4),
                "cliff_conflict": (max_t >= 0.45 and max_s >= 0.45),
                "toxic_anchors": tox_hits,
                "safe_anchors": safe_hits,
                "brics_fallback": [],
            }

        # Path 1: IN_AD or BORDERLINE_AD -> pure ECFP4 Dual-Polarity (preserves low Safe FPR!)
        if max_ecfp4 >= ecfp4_thr:
            res = _collect(clean_ecfp4, ecfp4_thr, "ECFP4_IN_DOMAIN")
            res["ad_tier"] = "IN_AD" if max_ecfp4 >= 0.50 else "BORDERLINE_AD"
            return res

        # Path 2: OUT_OF_AD (ECFP4 < 0.35) -> GenRA Hybrid Scaffold-Hopping Fallback
        sim_erg = np.clip(self.erg_mat @ q_erg, 0.0, 1.0)
        has_uni = query_unimol_emb is not None and np.isfinite(query_unimol_emb).all() and float(np.linalg.norm(query_unimol_emb)) > 1e-6
        if has_uni:
            q_u = (query_unimol_emb / np.linalg.norm(query_unimol_emb)).astype(np.float32)
            raw_uni = np.clip(self.uni_mat @ q_u, 0.0, 1.0)
            sim_uni_cal = np.where(self.uni_valid, np.clip((raw_uni - 0.65) / 0.35, 0.0, 1.0), sim_erg)
        else:
            raw_uni = None
            sim_uni_cal = sim_erg

        if query_bio_vec is not None and float(np.linalg.norm(query_bio_vec)) > 1e-6:
            sim_bio = np.clip(self.bio_mat @ query_bio_vec, 0.0, 1.0)
            sim_bio_cal = np.clip((sim_bio - 0.50) / 0.50, 0.0, 1.0)
        else:
            sim_bio = None
            sim_bio_cal = sim_erg

        hybrid = 0.30 * sim_ecfp4 + 0.25 * sim_erg + 0.25 * sim_uni_cal + 0.20 * sim_bio_cal
        hybrid = np.where(valid_mask, hybrid, -1.0)
        res = _collect(hybrid, ood_hybrid_thr, "GENRA_OOD_FALLBACK", sim_erg=sim_erg, raw_uni=raw_uni, sim_bio=sim_bio)
        res["ad_tier"] = "OUT_OF_AD"

        # BRICS fallback if still no whole-molecule analog
        if not res["toxic_anchors"] and not res["safe_anchors"]:
            q_frags = _brics_frags(query_smiles)
            if q_frags:
                best_t, best_s = None, None
                for i, e in enumerate(self.entries):
                    if not valid_mask[i]:
                        continue
                    shared = q_frags & e["_brics"]
                    if not shared:
                        continue
                    ml = max(len(x) for x in shared)
                    if e["polarity"] == "CONFIRMED_TOXIC" and (best_t is None or ml > best_t[0]):
                        best_t = (ml, e["name"], e.get("known_toxic_organs", []), max(shared, key=len))
                    elif e["polarity"] == "CONFIRMED_SAFE_CLINICAL" and (best_s is None or ml > best_s[0]):
                        best_s = (ml, e["name"], e.get("safe_scope", ""), max(shared, key=len))
                if best_t:
                    res["brics_fallback"].append(f"[TOXIC_FRAG] {best_t[1]} (Organs={best_t[2]}, BRICS={best_t[3][:28]})")
                if best_s:
                    res["brics_fallback"].append(f"[SAFE_FRAG] {best_s[1]} (scope={best_s[2]}, BRICS={best_s[3][:28]})")
        return res


def format_v4_context(
    chem_txt: str,
    neutral_pc_txt: str,
    exposure_txt: str,
    ra: dict[str, Any],
    chembl_aop: dict[str, Any],
    nongene_aop_lines: list[str],
) -> str:
    parts = [chem_txt, neutral_pc_txt]
    if exposure_txt:
        parts.append(exposure_txt)

    if ra["toxic_anchors"] or ra["safe_anchors"]:
        hdr = (
            f"Dual-Polarity Read-Across (mode={ra['mode']}, AD={ra['ad_tier']}, "
            f"sim_delta={ra['sim_delta']:+.3f}, cliff_conflict={ra['cliff_conflict']}):"
        )
        ra_lines = [hdr]
        for a in ra["toxic_anchors"]:
            extra = f", ErG={a['erg']}, UniMol3D={a['unimol3d']}, Bio={a['bio_sim']}" if ra["mode"] == "GENRA_OOD_FALLBACK" else ""
            ra_lines.append(
                f"- [TOXIC] {a['name']} (sim={a['score']}, ECFP4={a['ecfp4']}{extra}): "
                f"Organs={a['known_toxic_organs']}; MMP({a['mmp_neutral']}); "
                f"ChemDelta(query_only={a['chem_delta']['query_only_alerts'] or 'none'}, anchor_only={a['chem_delta']['anchor_only_alerts'] or 'none'})"
            )
        for a in ra["safe_anchors"]:
            extra = f", ErG={a['erg']}, UniMol3D={a['unimol3d']}, Bio={a['bio_sim']}" if ra["mode"] == "GENRA_OOD_FALLBACK" else ""
            ra_lines.append(
                f"- [CONFIRMED_SAFE:{a['safe_scope']}] {a['name']} (sim={a['score']}, ECFP4={a['ecfp4']}{extra}): "
                f"MMP({a['mmp_neutral']}); "
                f"ChemDelta(query_only={a['chem_delta']['query_only_alerts'] or 'none'}, anchor_only={a['chem_delta']['anchor_only_alerts'] or 'none'})"
            )
        parts.append("\n".join(ra_lines))
    elif ra.get("brics_fallback"):
        parts.append("BRICS Fragment Read-Across (OUT_OF_AD):\n" + "\n".join(f"- {x}" for x in ra["brics_fallback"]))
    else:
        parts.append("Dual-Polarity Read-Across: No analog above threshold (novel scaffold).")

    bio_lines = []
    if chembl_aop.get("active_paths"):
        bio_lines.extend(chembl_aop["active_paths"])
    if chembl_aop.get("inactive_exclusions"):
        bio_lines.append("- [High-Confidence Inactive Safety Panel Exclusion] " + ", ".join(chembl_aop["inactive_exclusions"]))
    if nongene_aop_lines:
        bio_lines.extend(nongene_aop_lines)
    if bio_lines:
        parts.append("Mechanistic Target & Organ-Filtered AOP Evidence (ChEMBL37 + OECD):\n" + "\n".join(bio_lines))

    return "\n\n".join(parts)
