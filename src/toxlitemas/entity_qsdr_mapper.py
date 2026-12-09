#!/usr/bin/env python3
"""M1: Entity-Level QSDR Probe Suite for Tox-LiteMAS.

Trains leak-free, frozen-representation ([ECFP4 (2048) | ErG (315) | ChEMBL37 ONNX (643)])
multi-entity L2-Logistic QSDR probes across:
  1. EDKG 36 biological entities (MIE / KE / AO across E/A/T/S & liver histopathology)
  2. Tox21 12 biological entities (7 Nuclear Receptor MIEs + 5 Stress Response KEs)
  3. EPA Tox24 TTR thyroid-axis binding entity

Enforces:
  - Strict InChIKey-14 exclusion of any evaluation/test molecules before probe fitting
  - Internal scaffold/stratified validation quality gate (AUROC >= 0.70)
  - Sparse high-precision state mapping (p >= active_thr -> Active; p <= inactive_thr -> Inactive; middle -> EVIDENCE_GAP)
"""
from __future__ import annotations

import csv
import json
import pickle
import time
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

import numpy as np
from rdkit import Chem, DataStructs, RDLogger
from rdkit.Chem import AllChem, rdReducedGraphs
from rdkit.Chem.Scaffolds import MurckoScaffold
from scipy import sparse
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.model_selection import train_test_split

from step2_training_free_v4 import ChEMBL37TargetAOPProvider

RDLogger.DisableLog("rdApp.*")

# Mapping Tox21 entities -> (bio_level, hgnc_or_ke_symbol, organ_systems, description)
TOX21_ENTITY_META: dict[str, dict[str, Any]] = {
    "NR-AR": {"level": "MIE", "symbol": "AR", "direction": "Activation", "organs": ["endocrine_repro", "clintox"]},
    "NR-AR-LBD": {"level": "MIE", "symbol": "AR", "direction": "Binding", "organs": ["endocrine_repro", "clintox"]},
    "NR-AhR": {"level": "MIE", "symbol": "AHR", "direction": "Activation", "organs": ["liver", "cardio", "endocrine_repro", "immune", "clintox"]},
    "NR-Aromatase": {"level": "MIE", "symbol": "CYP19A1", "direction": "Inhibition", "organs": ["endocrine_repro", "clintox"]},
    "NR-ER": {"level": "MIE", "symbol": "ESR1", "direction": "Activation", "organs": ["endocrine_repro", "clintox"]},
    "NR-ER-LBD": {"level": "MIE", "symbol": "ESR1", "direction": "Binding", "organs": ["endocrine_repro", "clintox"]},
    "NR-PPAR-gamma": {"level": "MIE", "symbol": "PPARG", "direction": "Activation", "organs": ["liver", "cardio", "respiratory_metabolic", "clintox"]},
    "SR-ARE": {"level": "KE", "symbol": "Oxidative_Stress_Nrf2_ARE", "direction": "Activation", "organs": ["liver", "cardio", "kidney", "immune", "clintox"]},
    "SR-ATAD5": {"level": "KE", "symbol": "Genotoxicity_DNA_Replication_Stress", "direction": "Activation", "organs": ["geno_carcino", "liver", "clintox"]},
    "SR-HSE": {"level": "KE", "symbol": "Heat_Shock_Protein_Response", "direction": "Activation", "organs": ["liver", "cardio", "immune", "clintox"]},
    "SR-MMP": {"level": "KE", "symbol": "Mitochondrial_Membrane_Potential_Loss", "direction": "Disruption", "organs": ["liver", "cardio", "kidney", "neuro", "clintox"]},
    "SR-p53": {"level": "KE", "symbol": "p53_DNA_Damage_Response", "direction": "Activation", "organs": ["geno_carcino", "liver", "clintox"]},
}


def get_ik14(smiles: str) -> str:
    m = Chem.MolFromSmiles(smiles)
    if m is None:
        return ""
    ik = Chem.MolToInchiKey(m)
    return ik.split("-")[0] if ik else ""


def classify_edkg_event(ep: str) -> tuple[str, str]:
    s = ep.lower()
    if any(k in s for k in ["agonism", "antagonism", "binding", "aromatase"]):
        lvl = "MIE"
    elif any(k in s for k in ["level", "synthesis", "tsh", "t3", "t4", "lh ", "fsh ", "estradiol", "testosterone", "estrous", "sperm"]):
        lvl = "KE"
    else:
        lvl = "AO"

    if any(k in s for k in ["estrogen", "estradiol", "uterin", "estrous", "breast", "ovarian", "corpora lutea", "vaginal", "vo"]):
        axis = "Estrogen(E)"
    elif any(k in s for k in ["androgen", "testosterone", "seminal", "cowper", "labc", "nipple", "epididym", "prostate", "testes", "sperm", "anogenital", "agd"]):
        axis = "Androgen(A)"
    elif any(k in s for k in ["thyroid", "tsh", "t3", "t4"]):
        axis = "Thyroid(T)"
    elif "liver" in s:
        axis = "Liver/Metabolic"
    else:
        axis = "HPG/Systemic(S)"
    return lvl, axis


def extract_frozen_features(
    smiles_list: list[str],
    chembl_prov: ChEMBL37TargetAOPProvider,
    unimol_map: dict[str, np.ndarray] | None = None,
) -> tuple[sparse.csr_matrix, np.ndarray]:
    """Compute frozen [ECFP4 (2048) | ErG (315) | ChEMBL37 (643) | optional UniMol (512)] matrix."""
    n = len(smiles_list)
    ecfp_rows, ecfp_cols = [], []
    erg_mat = np.zeros((n, 315), dtype=np.float32)
    ch_mat = np.zeros((n, len(chembl_prov.human_idxs)), dtype=np.float32)
    fp1024_mat = np.zeros((n, 1024), dtype=np.float32)
    valid_mask = np.zeros(n, dtype=bool)

    for i, smi in enumerate(smiles_list):
        m = Chem.MolFromSmiles(smi)
        if m is None:
            continue
        valid_mask[i] = True
        fp2048 = AllChem.GetMorganFingerprintAsBitVect(m, 2, nBits=2048)
        on_bits = list(fp2048.GetOnBits())
        ecfp_rows.extend([i] * len(on_bits))
        ecfp_cols.extend(on_bits)

        fp1024 = AllChem.GetMorganFingerprintAsBitVect(m, 2, nBits=1024)
        DataStructs.ConvertToNumpyArray(fp1024, fp1024_mat[i])

        if m.GetNumHeavyAtoms() <= 45 and m.GetRingInfo().NumRings() <= 6:
            try:
                v = np.asarray(rdReducedGraphs.GetErGFingerprint(m), dtype=np.float32)
                nm = float(np.linalg.norm(v))
                if nm > 1e-6 and np.isfinite(v).all():
                    erg_mat[i] = v / nm
            except Exception:
                pass
        if (i + 1) % 2500 == 0:
            print(f"  [extract_frozen_features] fp/erg {i+1}/{n}", flush=True)

    h_idx = np.array(chembl_prov.human_idxs, dtype=int)
    try:
        test_out = chembl_prov.sess.run(None, {chembl_prov.inp_name: fp1024_mat[: min(2, n)]})
        batched_ok = len(test_out) == len(chembl_prov.target_ids) and test_out[0].shape[0] == min(2, n)
    except Exception:
        batched_ok = False

    if batched_ok and n > 0:
        bs = 512
        for st in range(0, n, bs):
            ed = min(n, st + bs)
            outs = chembl_prov.sess.run(None, {chembl_prov.inp_name: fp1024_mat[st:ed]})
            ch_mat[st:ed] = np.hstack([np.asarray(outs[j], dtype=np.float32).reshape(-1, 1) for j in h_idx])
    else:
        for i in range(n):
            if valid_mask[i]:
                outs = chembl_prov.sess.run(None, {chembl_prov.inp_name: fp1024_mat[i]})
                ch_mat[i] = np.array([float(np.asarray(outs[j]).ravel()[0]) for j in h_idx], dtype=np.float32)

    ecfp_csr = sparse.csr_matrix(
        (np.ones(len(ecfp_rows), dtype=np.float32), (ecfp_rows, ecfp_cols)),
        shape=(n, 2048),
        dtype=np.float32,
    )
    blocks = [ecfp_csr, sparse.csr_matrix(erg_mat), sparse.csr_matrix(ch_mat)]

    if unimol_map is not None:
        uni_mat = np.zeros((n, 512), dtype=np.float32)
        for i, smi in enumerate(smiles_list):
            u = unimol_map.get(smi)
            if u is not None and np.isfinite(u).all():
                nm = float(np.linalg.norm(u))
                if nm > 1e-6:
                    uni_mat[i] = u / nm
        blocks.append(sparse.csr_matrix(uni_mat))

    X = sparse.hstack(blocks, format="csr", dtype=np.float32)
    return X, valid_mask


def fit_entity_probe(
    X: sparse.csr_matrix,
    y: np.ndarray,
    c_val: float = 0.5,
    min_pos: int = 30,
    min_neg: int = 30,
    min_val_auroc: float = 0.70,
    seed: int = 42,
) -> tuple[LogisticRegression | None, dict[str, Any]]:
    """Fit a single L2-regularized LogisticRegression entity probe with internal validation gate."""
    n_pos = int((y == 1).sum())
    n_neg = int((y == 0).sum())
    if n_pos < min_pos or n_neg < min_neg:
        return None, {"status": "skipped_small_n", "n_pos": n_pos, "n_neg": n_neg}

    idx = np.arange(len(y))
    tr_idx, va_idx = train_test_split(idx, test_size=0.2, stratify=y, random_state=seed)
    clf_val = LogisticRegression(C=c_val, max_iter=500, class_weight="balanced", solver="lbfgs")
    clf_val.fit(X[tr_idx], y[tr_idx])
    va_prob = clf_val.predict_proba(X[va_idx])[:, 1]
    val_auroc = float(roc_auc_score(y[va_idx], va_prob))
    val_prauc = float(average_precision_score(y[va_idx], va_prob))

    meta = {
        "n_pos": n_pos,
        "n_neg": n_neg,
        "val_auroc": round(val_auroc, 4),
        "val_prauc": round(val_prauc, 4),
        "accepted": val_auroc >= min_val_auroc,
    }
    if val_auroc < min_val_auroc:
        return None, meta

    clf_full = LogisticRegression(C=c_val, max_iter=500, class_weight="balanced", solver="lbfgs")
    clf_full.fit(X, y)
    return clf_full, meta


class EntityQSDRSuite:
    """Multi-source entity-level QSDR mapper -> sparse high-precision Tox-LiteMAS state."""

    def __init__(self, chembl_prov: ChEMBL37TargetAOPProvider):
        self.chembl_prov = chembl_prov
        self.edkg_probes: dict[str, LogisticRegression] = {}
        self.edkg_meta: dict[str, dict[str, Any]] = {}
        self.tox21_probes: dict[str, LogisticRegression] = {}
        self.tox21_meta: dict[str, dict[str, Any]] = {}

    def fit_edkg_entities(
        self,
        anchor_rows: list[dict[str, Any]],
        X_anc: sparse.csr_matrix,
        min_pos: int = 50,
        min_neg: int = 50,
        min_val_auroc: float = 0.70,
    ) -> dict[str, Any]:
        ep_to_indices: dict[str, list[int]] = defaultdict(list)
        for idx, r in enumerate(anchor_rows):
            for ep in set(r.get("endpoints") or []):
                ep_to_indices[ep].append(idx)

        y_anc = np.array([int(r["y"]) for r in anchor_rows], dtype=int)
        stats: dict[str, Any] = {}
        for ep, idxs in sorted(ep_to_indices.items()):
            idx_arr = np.array(idxs, dtype=int)
            clf, meta = fit_entity_probe(
                X_anc[idx_arr],
                y_anc[idx_arr],
                c_val=0.25,
                min_pos=min_pos,
                min_neg=min_neg,
                min_val_auroc=min_val_auroc,
            )
            lvl, axis = classify_edkg_event(ep)
            meta["level"] = lvl
            meta["axis"] = axis
            stats[ep] = meta
            if clf is not None:
                self.edkg_probes[ep] = clf
                self.edkg_meta[ep] = meta
        return stats

    def fit_tox21_entities(
        self,
        tox21_csv: Path,
        exclude_ik14: set[str],
        min_val_auroc: float = 0.70,
    ) -> dict[str, Any]:
        smiles_list: list[str] = []
        rows: list[dict[str, str]] = []
        seen_ik: set[str] = set()
        with tox21_csv.open("r", encoding="utf-8", errors="ignore") as f:
            reader = csv.DictReader(f)
            for row in reader:
                smi = (row.get("smiles") or "").strip()
                if not smi:
                    continue
                m = Chem.MolFromSmiles(smi)
                if m is None:
                    continue
                ik14 = get_ik14(smi)
                if not ik14 or ik14 in exclude_ik14 or ik14 in seen_ik:
                    continue
                seen_ik.add(ik14)
                smiles_list.append(Chem.MolToSmiles(m, canonical=True))
                rows.append(row)

        X_t21, _ = extract_frozen_features(smiles_list, self.chembl_prov)
        stats: dict[str, Any] = {"n_train_mols_leakfree": len(smiles_list), "entities": {}}
        for col, emeta in TOX21_ENTITY_META.items():
            idxs, ys = [], []
            for i, row in enumerate(rows):
                v = (row.get(col) or "").strip()
                if v in ("0", "1", "0.0", "1.0"):
                    idxs.append(i)
                    ys.append(int(float(v)))
            if not idxs:
                continue
            clf, meta = fit_entity_probe(
                X_t21[np.array(idxs, dtype=int)],
                np.array(ys, dtype=int),
                c_val=0.5,
                min_pos=30,
                min_neg=30,
                min_val_auroc=min_val_auroc,
            )
            meta.update(emeta)
            stats["entities"][col] = meta
            if clf is not None:
                self.tox21_probes[col] = clf
                self.tox21_meta[col] = meta
        return stats

    def predict_edkg_matrix(self, X: sparse.csr_matrix) -> tuple[list[str], np.ndarray]:
        names = sorted(self.edkg_probes.keys())
        mat = np.zeros((X.shape[0], len(names)), dtype=np.float32)
        for j, name in enumerate(names):
            mat[:, j] = self.edkg_probes[name].predict_proba(X)[:, 1]
        return names, mat

    def predict_tox21_matrix(self, X: sparse.csr_matrix) -> tuple[list[str], np.ndarray]:
        names = sorted(self.tox21_probes.keys())
        mat = np.zeros((X.shape[0], len(names)), dtype=np.float32)
        for j, name in enumerate(names):
            mat[:, j] = self.tox21_probes[name].predict_proba(X)[:, 1]
        return names, mat

    def format_tox21_state_for_organ(
        self,
        names: list[str],
        probs_row: np.ndarray,
        organ_key: str,
        active_thr: float = 0.85,
        inactive_thr: float = 0.10,
    ) -> str:
        """Sparse high-precision Tox21 NR/SR entity mapping filtered by target organ."""
        act_mie, act_ke, inact_items = [], [], []
        for name, p in zip(names, probs_row):
            meta = self.tox21_meta[name]
            if organ_key not in meta["organs"]:
                continue
            if p >= active_thr:
                tag = f"{name} [{meta['symbol']}:{meta['direction']}] (p={p:.2f})"
                if meta["level"] == "MIE":
                    act_mie.append((float(p), tag))
                else:
                    act_ke.append((float(p), tag))
            elif p <= inactive_thr:
                inact_items.append(f"{name}(p={p:.2f})")

        act_mie.sort(key=lambda x: -x[0])
        act_ke.sort(key=lambda x: -x[0])
        lines = []
        if act_mie:
            lines.append("QSDR Predicted Active Nuclear-Receptor MIEs (p>=0.85): " + "; ".join(x[1] for x in act_mie[:4]))
        if act_ke:
            lines.append("QSDR Predicted Active Cellular-Stress KEs (p>=0.85): " + "; ".join(x[1] for x in act_ke[:4]))
        if inact_items:
            lines.append("QSDR High-Confidence Inactive Entities (p<=0.10): " + ", ".join(inact_items[:6]))
        if not lines:
            lines.append("QSDR Multi-Entity Perturbation State: EVIDENCE_GAP (no high-confidence entity hit)")
        return "\n".join(lines)

    def format_edkg_causal_state(
        self,
        names: list[str],
        probs_row: np.ndarray,
        active_thr: float = 0.80,
        inactive_thr: float = 0.20,
    ) -> str:
        """Organize predicted EDKG entity states into MIE -> KE -> AO causal cascade summary."""
        mies, kes, aos, inacts = [], [], [], []
        axes_hit = Counter()
        for name, p in zip(names, probs_row):
            meta = self.edkg_meta[name]
            lvl, axis = meta["level"], meta["axis"]
            if p >= active_thr:
                axes_hit[axis] += 1
                item = (float(p), f"{name} [{axis}] (p={p:.2f})")
                if lvl == "MIE":
                    mies.append(item)
                elif lvl == "KE":
                    kes.append(item)
                else:
                    aos.append(item)
            elif p <= inactive_thr:
                inacts.append(f"{name}(p={p:.2f})")

        mies.sort(key=lambda x: -x[0])
        kes.sort(key=lambda x: -x[0])
        aos.sort(key=lambda x: -x[0])
        cascade_depth = int(bool(mies)) + int(bool(kes)) + int(bool(aos))
        lines = [
            f"EDKG QSDR Causal Graph Summary: active_MIE={len(mies)}, active_KE={len(kes)}, active_AO={len(aos)}, "
            f"cascade_levels={cascade_depth}/3, inactive_excluded={len(inacts)}, axes_hit={dict(axes_hit)}"
        ]
        if mies:
            lines.append("  Predicted Active MIEs (p>=0.80): " + "; ".join(x[1] for x in mies[:4]))
        if kes:
            lines.append("  Predicted Active KEs (p>=0.80): " + "; ".join(x[1] for x in kes[:4]))
        if aos:
            lines.append("  Predicted Active AOs (p>=0.80): " + "; ".join(x[1] for x in aos[:4]))
        if not (mies or kes or aos):
            lines.append("  Predicted Active Entities: NONE (EVIDENCE_GAP / low perturbation profile)")
        if inacts:
            lines.append("  High-Confidence Inactive Exclusions (p<=0.20): " + ", ".join(inacts[:6]))
        return "\n".join(lines)
