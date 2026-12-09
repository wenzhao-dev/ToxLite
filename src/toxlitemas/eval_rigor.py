#!/usr/bin/env python3
"""Phase 4 Statistical Rigor, Difficulty Stratification, AOP Fidelity, and Risk-Coverage Utilities."""

from __future__ import annotations

from typing import Any

import numpy as np
from scipy.stats import binomtest

from ood_split import ORGANS, eval_predictions


def bootstrap_ci(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    y_prob: np.ndarray | None = None,
    n_boot: int = 1000,
    seed: int = 42,
) -> dict[str, list[float] | None]:
    rng = np.random.default_rng(seed)
    n = len(y_true)
    f1s, mccs, aucs, praucs = [], [], [], []
    for _ in range(n_boot):
        idx = rng.integers(0, n, size=n)
        m = eval_predictions(y_true[idx], y_pred[idx], y_prob[idx] if y_prob is not None else None)
        f1s.append(m["macro_f1"])
        mccs.append(m["macro_mcc"])
        if m["macro_auroc"] is not None:
            aucs.append(m["macro_auroc"])
        if m["macro_pr_auc"] is not None:
            praucs.append(m["macro_pr_auc"])

    def ci(vals: list[float]) -> list[float] | None:
        if not vals:
            return None
        return [round(float(np.percentile(vals, 2.5)), 4), round(float(np.percentile(vals, 97.5)), 4)]

    return {"macro_f1_ci95": ci(f1s), "macro_mcc_ci95": ci(mccs), "macro_auroc_ci95": ci(aucs), "macro_pr_auc_ci95": ci(praucs)}


def paired_mcnemar_pvalue(y_true: np.ndarray, pred_a: np.ndarray, pred_b: np.ndarray) -> dict[str, Any]:
    """Exact two-sided McNemar test over flattened molecule x organ decisions."""
    ca = (pred_a == y_true).ravel()
    cb = (pred_b == y_true).ravel()
    n10 = int(np.sum(ca & (~cb)))  # A right, B wrong
    n01 = int(np.sum((~ca) & cb))  # A wrong, B right
    n_disc = n10 + n01
    pval = float(binomtest(min(n10, n01), n_disc, 0.5).pvalue) if n_disc > 0 else 1.0
    return {"a_right_b_wrong": n10, "a_wrong_b_right": n01, "p_value": round(pval, 6)}


def brier_and_risk_coverage(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    hi: float = 0.8,
    lo: float = 0.2,
) -> dict[str, Any]:
    brier = round(float(np.mean((y_prob - y_true) ** 2)), 4)
    yt = y_true.ravel()
    yp = y_prob.ravel()
    high_mask = yp >= hi
    low_mask = yp <= lo
    auto_mask = high_mask | low_mask
    gray_mask = ~auto_mask

    auto_acc = round(float(((yp[auto_mask] >= 0.5) == yt[auto_mask]).mean()), 4) if np.any(auto_mask) else None
    high_prec = round(float(yt[high_mask].mean()), 4) if np.any(high_mask) else None
    low_npv = round(float((yt[low_mask] == 0).mean()), 4) if np.any(low_mask) else None
    return {
        "brier_score": brier,
        "auto_decision_coverage": round(float(auto_mask.mean()), 4),
        "gray_zone_abstention_rate": round(float(gray_mask.mean()), 4),
        "auto_decision_accuracy": auto_acc,
        "high_risk_block_precision": high_prec,
        "low_risk_pass_npv": low_npv,
    }


def evaluate_aop_fidelity(retrieved_aop_lists: list[list[str]], gold_aop_lists: list[list[str]]) -> dict[str, Any]:
    precs, recs, f1s = [], [], []
    for ret, gold in zip(retrieved_aop_lists, gold_aop_lists):
        rs, gs = set(ret), set(gold)
        if not gs:
            continue
        tp = len(rs & gs)
        p = tp / len(rs) if rs else 0.0
        r = tp / len(gs)
        f1 = (2 * p * r / (p + r)) if (p + r) > 0 else 0.0
        precs.append(p)
        recs.append(r)
        f1s.append(f1)
    return {
        "n_with_gold_aop": len(recs),
        "aop_precision": round(float(np.mean(precs)), 4) if precs else None,
        "aop_recall": round(float(np.mean(recs)), 4) if recs else None,
        "aop_f1": round(float(np.mean(f1s)), 4) if f1s else None,
    }


def stratify_by_difficulty(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    y_prob: np.ndarray,
    max_tanimotos: list[float],
    activity_cliff_flags: list[bool],
) -> dict[str, Any]:
    sims = np.array(max_tanimotos)
    buckets = {
        "far_ood_lt_0.3": sims < 0.3,
        "mid_0.3_to_0.5": (sims >= 0.3) & (sims < 0.5),
        "near_ge_0.5": sims >= 0.5,
        "activity_cliff": np.array(activity_cliff_flags, dtype=bool),
    }
    out = {}
    for name, mask in buckets.items():
        cnt = int(mask.sum())
        if cnt < 3:
            out[name] = {"n_molecules": cnt, "metrics": None}
        else:
            out[name] = {"n_molecules": cnt, "metrics": eval_predictions(y_true[mask], y_pred[mask], y_prob[mask])}
    return out
