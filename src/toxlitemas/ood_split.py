#!/usr/bin/env python3
"""Phase 1: Build Track 1B (MIE-Signature Group OOD) splits & ML baselines."""

from __future__ import annotations

import argparse
import hashlib
import json
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

import numpy as np
from rdkit import Chem
from rdkit.Chem import AllChem, DataStructs
from rdkit.Chem.MolStandardize import rdMolStandardize
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import average_precision_score, f1_score, matthews_corrcoef, roc_auc_score


ORGANS = ("Hepatotoxicity", "Cardiotoxicity", "Nephrotoxicity")


def canonicalize_smiles(smiles: str) -> str | None:
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        return None
    try:
        lfc = rdMolStandardize.LargestFragmentChooser()
        mol = lfc.choose(mol)
        uncharger = rdMolStandardize.Uncharger()
        mol = uncharger.uncharge(mol)
    except Exception:
        pass
    return Chem.MolToSmiles(mol, canonical=True)


def mie_signature(mie_results: dict[str, str] | None) -> str:
    if not mie_results:
        return "NONE"
    items = sorted((str(k).strip(), str(v).strip()) for k, v in mie_results.items())
    return "|".join(f"{k}:{v}" for k, v in items)


def extract_labels(record: dict[str, Any]) -> list[int]:
    ans = record.get("Answer")
    if isinstance(ans, list):
        lower_set = {str(x).strip().lower() for x in ans}
        return [
            int(any(k in lower_set for k in ("liver toxicity", "hepatotoxicity"))),
            int(any(k in lower_set for k in ("cardiotoxicity", "heart toxicity"))),
            int(any(k in lower_set for k in ("kidney toxicity", "nephrotoxicity"))),
        ]
    ans_dict = ans if isinstance(ans, dict) else (record.get("labels") or record)
    labels = []
    for organ in ORGANS:
        val = ans_dict.get(organ, 0)
        if isinstance(val, str):
            val = 1 if val.strip().lower() in ("1", "true", "yes", "positive", "toxic") else 0
        labels.append(int(bool(val)))
    return labels


def load_jsonl(path: Path) -> list[dict[str, Any]]:
    rows = []
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def save_jsonl(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")


def ecfp4_array(smiles: str, n_bits: int = 1024) -> np.ndarray:
    mol = Chem.MolFromSmiles(smiles)
    arr = np.zeros((n_bits,), dtype=np.float32)
    if mol is None:
        return arr
    fp = AllChem.GetMorganFingerprintAsBitVect(mol, 2, nBits=n_bits)
    DataStructs.ConvertToNumpyArray(fp, arr)
    return arr


def compute_ece(y_true: np.ndarray, y_prob: np.ndarray, n_bins: int = 10) -> float:
    bins = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    n = len(y_true)
    if n == 0:
        return 0.0
    for i in range(n_bins):
        lo, hi = bins[i], bins[i + 1]
        mask = (y_prob >= lo) & (y_prob <= hi if i == n_bins - 1 else y_prob < hi)
        if np.any(mask):
            acc = float(y_true[mask].mean())
            conf = float(y_prob[mask].mean())
            ece += (float(mask.sum()) / n) * abs(acc - conf)
    return float(ece)


def eval_predictions(y_true: np.ndarray, y_pred: np.ndarray, y_prob: np.ndarray | None = None) -> dict[str, Any]:
    per_organ = {}
    f1s, mccs, aucs, praucs, eces = [], [], [], [], []
    for idx, organ in enumerate(ORGANS):
        yt, yp = y_true[:, idx], y_pred[:, idx]
        f1 = float(f1_score(yt, yp, zero_division=0))
        mcc = float(matthews_corrcoef(yt, yp)) if len(set(yt)) > 1 and len(set(yp)) > 1 else 0.0
        auc, prauc, ece = None, None, None
        if y_prob is not None:
            yp_prob = y_prob[:, idx]
            ece = compute_ece(yt, yp_prob)
            eces.append(ece)
            if len(set(yt)) > 1:
                auc = float(roc_auc_score(yt, yp_prob))
                prauc = float(average_precision_score(yt, yp_prob))
                aucs.append(auc)
                praucs.append(prauc)
        f1s.append(f1)
        mccs.append(mcc)
        per_organ[organ] = {
            "f1": round(f1, 4),
            "mcc": round(mcc, 4),
            "auroc": round(auc, 4) if auc is not None else None,
            "pr_auc": round(prauc, 4) if prauc is not None else None,
            "ece": round(ece, 4) if ece is not None else None,
        }
    return {
        "macro_f1": round(float(np.mean(f1s)), 4),
        "macro_mcc": round(float(np.mean(mccs)), 4),
        "macro_auroc": round(float(np.mean(aucs)), 4) if aucs else None,
        "macro_pr_auc": round(float(np.mean(praucs)), 4) if praucs else None,
        "macro_ece": round(float(np.mean(eces)), 4) if eces else None,
        "per_organ": per_organ,
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--raw-train", type=Path, required=True)
    ap.add_argument("--raw-eval", type=Path, required=True)
    ap.add_argument("--out-dir", type=Path, required=True)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    eval_rows = load_jsonl(args.raw_eval)
    eval_canon = {c for r in eval_rows if (c := canonicalize_smiles(r["SMILES"])) is not None}

    raw_train = load_jsonl(args.raw_train)
    seen_smiles: set[str] = set()
    cleaned: list[dict[str, Any]] = []
    skipped_eval_overlap = 0
    skipped_dup = 0
    skipped_invalid = 0

    for i, r in enumerate(raw_train):
        canon = canonicalize_smiles(r["SMILES"])
        if canon is None:
            skipped_invalid += 1
            continue
        if canon in eval_canon:
            skipped_eval_overlap += 1
            continue
        if canon in seen_smiles:
            skipped_dup += 1
            continue
        seen_smiles.add(canon)
        sig = mie_signature(r.get("MIE_Results"))
        labels = extract_labels(r)
        cleaned.append(
            {
                "id": f"tr_{i:05d}",
                "SMILES": r["SMILES"],
                "canon_smiles": canon,
                "MIE_Results": r.get("MIE_Results") or {},
                "mie_signature": sig,
                "labels": labels,
                "AOP_ID": r.get("AOP_ID") or [],
            }
        )

    # Group by MIE signature so dev_ood and val_ood have 0% MIE signature overlap with train
    sig_groups: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in cleaned:
        sig_groups[row["mie_signature"]].append(row)

    rng = np.random.default_rng(args.seed)
    sigs = sorted(sig_groups.keys())
    rng.shuffle(sigs)

    n_total = len(cleaned)
    target_val = int(n_total * 0.10)
    target_dev = int(n_total * 0.10)

    train_rows, dev_ood, val_ood = [], [], []
    for sig in sigs:
        grp = sig_groups[sig]
        if len(val_ood) < target_val:
            val_ood.extend(grp)
        elif len(dev_ood) < target_dev:
            dev_ood.extend(grp)
        else:
            train_rows.extend(grp)

    # Verify zero overlap
    tr_sigs = {r["mie_signature"] for r in train_rows}
    dev_sigs = {r["mie_signature"] for r in dev_ood}
    val_sigs = {r["mie_signature"] for r in val_ood}
    assert tr_sigs.isdisjoint(dev_sigs) and tr_sigs.isdisjoint(val_sigs) and dev_sigs.isdisjoint(val_sigs)

    save_jsonl(args.out_dir / "train.jsonl", train_rows)
    save_jsonl(args.out_dir / "dev_ood.jsonl", dev_ood)
    save_jsonl(args.out_dir / "val_ood.jsonl", val_ood)

    # Compute baselines on val_ood: (1) Majority / MIE lookup fallback, (2) ECFP4-RF, (3) ECFP4+MIE-RF
    y_train = np.array([r["labels"] for r in train_rows], dtype=int)
    y_val = np.array([r["labels"] for r in val_ood], dtype=int)

    maj = (y_train.mean(axis=0) >= 0.5).astype(int)
    y_pred_maj = np.tile(maj, (len(val_ood), 1))
    res_maj = eval_predictions(y_val, y_pred_maj)

    X_tr_fp = np.vstack([ecfp4_array(r["canon_smiles"]) for r in train_rows])
    X_va_fp = np.vstack([ecfp4_array(r["canon_smiles"]) for r in val_ood])

    # Build MIE one-hot features from train targets
    all_mie_keys = sorted({f"{k}:{v}" for r in train_rows for k, v in r["MIE_Results"].items()})
    mie_idx = {k: i for i, k in enumerate(all_mie_keys)}

    def mie_vec(rows: list[dict[str, Any]]) -> np.ndarray:
        mat = np.zeros((len(rows), len(all_mie_keys)), dtype=np.float32)
        for ri, r in enumerate(rows):
            for k, v in r["MIE_Results"].items():
                key = f"{k}:{v}"
                if key in mie_idx:
                    mat[ri, mie_idx[key]] = 1.0
        return mat

    X_tr_both = np.hstack([X_tr_fp, mie_vec(train_rows)])
    X_va_both = np.hstack([X_va_fp, mie_vec(val_ood)])

    def run_rf(X_tr: np.ndarray, X_va: np.ndarray) -> dict[str, Any]:
        preds = np.zeros_like(y_val)
        probs = np.zeros((len(val_ood), len(ORGANS)), dtype=np.float32)
        for oi in range(len(ORGANS)):
            clf = RandomForestClassifier(n_estimators=200, random_state=args.seed, n_jobs=-1)
            clf.fit(X_tr, y_train[:, oi])
            preds[:, oi] = clf.predict(X_va)
            probs[:, oi] = clf.predict_proba(X_va)[:, 1]
        return eval_predictions(y_val, preds, probs)

    res_rf_struct = run_rf(X_tr_fp, X_va_fp)
    res_rf_both = run_rf(X_tr_both, X_va_both)

    summary = {
        "counts": {
            "raw_train": len(raw_train),
            "cleaned": len(cleaned),
            "skipped_invalid": skipped_invalid,
            "skipped_eval_overlap": skipped_eval_overlap,
            "skipped_dup": skipped_dup,
            "train": len(train_rows),
            "dev_ood": len(dev_ood),
            "val_ood": len(val_ood),
            "unique_sigs_train": len(tr_sigs),
            "unique_sigs_dev_ood": len(dev_sigs),
            "unique_sigs_val_ood": len(val_sigs),
        },
        "baselines_on_val_ood": {
            "mie_lookup_fallback_majority": res_maj,
            "rf_ecfp4_only": res_rf_struct,
            "rf_ecfp4_plus_mie": res_rf_both,
        },
    }
    (args.out_dir / "split_summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(summary, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
