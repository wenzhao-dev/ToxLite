#!/usr/bin/env python3
"""Phase 1: Symmetric JEV Judge & 3 Leakage Probes (S_direct, SMILES Randomization, Counterfactual MIE)."""

from __future__ import annotations

import argparse
import json
import math
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
from rdkit import Chem
from transformers import AutoModelForCausalLM, AutoTokenizer

from bio_aop_module import build_bio_aop_profile, build_frozen_aop_index, format_bio_aop_text, load_uniprot_cache
from chem_adme_module import build_chem_adme_profile, format_chem_adme_text
from ood_split import ORGANS, eval_predictions, load_jsonl


def randomize_smiles(smiles: str, seed: int = 42) -> str:
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        return smiles
    return Chem.MolToSmiles(mol, canonical=False, doRandom=True)


def flip_mie_directions(mie_results: dict[str, str]) -> dict[str, str]:
    flipped = {}
    for k, v in mie_results.items():
        vl = str(v).strip().lower()
        if vl == "activation":
            flipped[k] = "Inhibition"
        elif vl == "inhibition":
            flipped[k] = "Activation"
        else:
            flipped[k] = "Inhibition"
    return flipped


class SymmetricJEVJudge:
    def __init__(self, model_path: str, device: str = "cuda"):
        self.tokenizer = AutoTokenizer.from_pretrained(model_path, trust_remote_code=True)
        self.model = AutoModelForCausalLM.from_pretrained(
            model_path,
            torch_dtype=torch.bfloat16 if device == "cuda" else torch.float32,
            device_map="auto" if device == "cuda" else None,
            trust_remote_code=True,
        )
        self.model.eval()
        self.id_a = self.tokenizer.encode("A", add_special_tokens=False)[-1]
        self.id_b = self.tokenizer.encode("B", add_special_tokens=False)[-1]

    @torch.inference_mode()
    def score_ab(self, prompt: str) -> tuple[float, float]:
        inputs = self.tokenizer(prompt, return_tensors="pt", truncation=True, max_length=3072)
        inputs = {k: v.to(self.model.device) for k, v in inputs.items()}
        logits = self.model(**inputs).logits[0, -1]
        return float(logits[self.id_a].item()), float(logits[self.id_b].item())

    def predict_organ_symmetric(self, context: str, organ: str) -> dict[str, Any]:
        p_ab = (
            f"You are a toxicology judge. Assess whether this compound causes {organ}.\n"
            f"{context}\n\n"
            f"Options:\nA. Positive ({organ})\nB. Negative (No {organ})\nAnswer with A or B only: "
        )
        p_ba = (
            f"You are a toxicology judge. Assess whether this compound causes {organ}.\n"
            f"{context}\n\n"
            f"Options:\nA. Negative (No {organ})\nB. Positive ({organ})\nAnswer with A or B only: "
        )
        za_ab, zb_ab = self.score_ab(p_ab)
        za_ba, zb_ba = self.score_ab(p_ba)

        # Semantic alignment
        z_pos_ab, z_neg_ab = za_ab, zb_ab
        z_pos_ba, z_neg_ba = zb_ba, za_ba

        pred_ab = int(z_pos_ab >= z_neg_ab)
        pred_ba = int(z_pos_ba >= z_neg_ba)
        flipped = int(pred_ab != pred_ba)

        z_pos = 0.5 * (z_pos_ab + z_pos_ba)
        z_neg = 0.5 * (z_neg_ab + z_neg_ba)
        diff = z_pos - z_neg
        prob_pos = 1.0 / (1.0 + math.exp(-max(min(diff, 30.0), -30.0)))
        uncertainty = abs((z_pos_ab - z_neg_ab) - (z_pos_ba - z_neg_ba))

        return {
            "pred": int(prob_pos >= 0.5),
            "prob": round(prob_pos, 4),
            "flipped": flipped,
            "uncertainty": round(uncertainty, 4),
        }


def run_condition(
    judge: SymmetricJEVJudge,
    rows: list[dict[str, Any]],
    mode: str,
    aop_index: dict[str, Any],
    uniprot_cache: dict[str, str],
) -> dict[str, Any]:
    t0 = time.time()
    y_true = np.array([r["labels"] for r in rows], dtype=int)
    y_pred = np.zeros_like(y_true)
    y_prob = np.zeros((len(rows), len(ORGANS)), dtype=np.float32)
    flips = 0
    total_calls = 0

    for i, r in enumerate(rows):
        if mode == "probe_s_direct":
            ctx = f"SMILES: {r['canon_smiles']}"
        elif mode == "probe_smiles_random":
            ctx = f"SMILES: {randomize_smiles(r['canon_smiles'], seed=i)}"
        elif mode == "phase1_chem_bio_aop":
            chem = format_chem_adme_text(build_chem_adme_profile(r["canon_smiles"]))
            bio = format_bio_aop_text(build_bio_aop_profile(r["MIE_Results"], aop_index, uniprot_cache))
            ctx = f"{chem}\n\n{bio}"
        elif mode == "probe_counterfactual_mie":
            chem = format_chem_adme_text(build_chem_adme_profile(r["canon_smiles"]))
            flipped_mie = flip_mie_directions(r["MIE_Results"])
            bio = format_bio_aop_text(build_bio_aop_profile(flipped_mie, aop_index, uniprot_cache))
            ctx = f"{chem}\n\n{bio}"
        else:
            raise ValueError(f"Unknown mode: {mode}")

        for oi, organ in enumerate(ORGANS):
            out = judge.predict_organ_symmetric(ctx, organ)
            y_pred[i, oi] = out["pred"]
            y_prob[i, oi] = out["prob"]
            flips += out["flipped"]
            total_calls += 1

    elapsed = round(time.time() - t0, 2)
    metrics = eval_predictions(y_true, y_pred, y_prob)
    return {
        "mode": mode,
        "n_molecules": len(rows),
        "coverage": 1.0,
        "order_flip_rate": round(flips / max(total_calls, 1), 4),
        "elapsed_sec": elapsed,
        "sec_per_mol": round(elapsed / max(len(rows), 1), 3),
        "metrics": metrics,
        "preds": y_pred.tolist(),
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model-path", type=str, required=True)
    ap.add_argument("--val-jsonl", type=Path, required=True)
    ap.add_argument("--train-jsonl", type=Path, required=True)
    ap.add_argument("--raw-train-jsonl", type=Path, required=True)
    ap.add_argument("--uniprot-dir", type=Path, default=None)
    ap.add_argument("--out-json", type=Path, required=True)
    ap.add_argument("--limit", type=int, default=50)
    args = ap.parse_args()

    train_rows = load_jsonl(args.train_jsonl)
    val_rows = load_jsonl(args.val_jsonl)[: args.limit]
    train_smiles = {r["SMILES"] for r in train_rows}

    aop_index = build_frozen_aop_index(args.raw_train_jsonl, train_smiles)
    uniprot_cache = load_uniprot_cache(args.uniprot_dir)

    judge = SymmetricJEVJudge(args.model_path, device="cuda" if torch.cuda.is_available() else "cpu")

    modes = ["probe_s_direct", "probe_smiles_random", "phase1_chem_bio_aop", "probe_counterfactual_mie"]
    results = {}
    for m in modes:
        results[m] = run_condition(judge, val_rows, m, aop_index, uniprot_cache)

    # Compute probe consistency rates
    p_s = np.array(results["probe_s_direct"]["preds"])
    p_r = np.array(results["probe_smiles_random"]["preds"])
    p_main = np.array(results["phase1_chem_bio_aop"]["preds"])
    p_cf = np.array(results["probe_counterfactual_mie"]["preds"])

    summary = {
        "n_evaluated": len(val_rows),
        "smiles_randomization_agreement": round(float((p_s == p_r).mean()), 4),
        "counterfactual_mie_change_rate": round(float((p_main != p_cf).mean()), 4),
        "conditions": {k: {kk: vv for kk, vv in v.items() if kk != "preds"} for k, v in results.items()},
    }
    args.out_json.parent.mkdir(parents=True, exist_ok=True)
    args.out_json.write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(summary, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
