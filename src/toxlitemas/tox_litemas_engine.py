#!/usr/bin/env python3
"""Phase 2: Tox-LiteMAS Engine (JEV Control Plane + 3 Domain Modules + On-Demand Critic)."""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch

from bio_aop_module import build_bio_aop_profile, build_frozen_aop_index, format_bio_aop_text, load_uniprot_cache
from chem_adme_module import build_chem_adme_profile, format_chem_adme_text
from jev_symmetric import SymmetricJEVJudge
from ood_split import ORGANS, eval_predictions, load_jsonl
from read_across_module import ReadAcrossIndex, format_read_across_text


class ToxLiteMASEngine:
    """Separates bounded JEV decisions (J_route, J_screen, J_predict) from domain evidence & on-demand Critic."""

    def __init__(
        self,
        judge: SymmetricJEVJudge | None,
        aop_index: dict[str, Any],
        uniprot_cache: dict[str, str],
        read_across_index: ReadAcrossIndex,
        use_chem_adme: bool = True,
        use_read_across: bool = True,
        use_bio_aop: bool = True,
        use_j_screen: bool = True,
        use_critic: bool = True,
        uncertainty_tau: float = 1.5,
    ):
        self.judge = judge
        self.aop_index = aop_index
        self.uniprot_cache = uniprot_cache
        self.ra_index = read_across_index
        self.use_chem_adme = use_chem_adme
        self.use_read_across = use_read_across
        self.use_bio_aop = use_bio_aop
        self.use_j_screen = use_j_screen
        self.use_critic = use_critic
        self.uncertainty_tau = uncertainty_tau

    def _render_state(self, state: dict[str, Any]) -> str:
        parts = []
        if "chem_adme" in state:
            parts.append(format_chem_adme_text(state["chem_adme"]))
        else:
            parts.append(f"SMILES: {state['canon_smiles']}")
        if "bio_aop" in state:
            parts.append(format_bio_aop_text(state["bio_aop"]))
        if "read_across" in state:
            parts.append(format_read_across_text(state["read_across"]))
        if state.get("review_actions"):
            parts.append("CriticAuditFlags: " + "; ".join(state["review_actions"]))
        return "\n\n".join(parts)

    def _j_screen(self, state: dict[str, Any]) -> tuple[str, list[str]]:
        """Bounded J_screen gate: returns PASS or ESCALATE with structured reasons."""
        reasons = []
        ra = state.get("read_across")
        if ra:
            if ra.get("cliff_conflict"):
                reasons.append("bipolar_cliff_conflict")
            for a in ra.get("anchors", []):
                if a["bio_alignment"]["direction_conflicts"]:
                    reasons.append(f"direction_conflict_with_{a['anchor_id']}")
                if a["tanimoto"] < 0.30:
                    reasons.append(f"low_similarity_anchor_{a['anchor_id']}")
        bio = state.get("bio_aop")
        if bio and bio["mie_count"] > 0 and all(not e["aop_paths"] for e in bio["entries"]):
            reasons.append("no_aop_path_coverage")

        if not reasons:
            return "PASS", []
        # If JEV judge is loaded, also screen via bounded A/B option (PASS vs ESCALATE)
        if self.judge is not None and self.use_j_screen:
            ctx = self._render_state(state)
            prompt = (
                "You are a toxicology quality screener. Check if the evidence has unresolved conflicts or weak anchors.\n"
                f"{ctx}\nDetectedFlags: {', '.join(reasons)}\n"
                "Options:\nA. PASS (proceed to final prediction)\nB. ESCALATE (trigger Critic repair)\n"
                "Answer with A or B only: "
            )
            za, zb = self.judge.score_ab(prompt)
            return ("ESCALATE" if zb > za else "PASS"), reasons
        return "ESCALATE", reasons

    def _run_critic_repair(self, state: dict[str, Any], reasons: list[str]) -> None:
        """On-demand Critic: applies structured repair actions ONLY (no subjective prose -> prevents state contamination)."""
        actions = []
        ra = state.get("read_across")
        if ra and ra.get("anchors"):
            filtered = []
            for a in ra["anchors"]:
                if a["tanimoto"] < 0.25 and a["bio_alignment"]["bio_jaccard"] == 0.0:
                    actions.append(f"drop_weak_anchor({a['anchor_id']})")
                    continue
                if a["bio_alignment"]["direction_conflicts"]:
                    actions.append(f"flag_direction_conflict({a['anchor_id']})")
                filtered.append(a)
            ra["anchors"] = filtered
        if "no_aop_path_coverage" in reasons:
            actions.append("mark_aop_gap(rely_on_chem_adme_and_analog)")
        if not actions:
            actions.append("accept_with_gap")
        state["review_actions"].extend(actions)

    def predict_molecule(self, row: dict[str, Any]) -> dict[str, Any]:
        state: dict[str, Any] = {
            "id": row["id"],
            "canon_smiles": row["canon_smiles"],
            "mie": row.get("MIE_Results") or {},
            "review_actions": [],
        }

        # Deterministic fast-path domain evidence modules (J_route bounded dispatch)
        query_alert_ids: set[str] = set()
        if self.use_chem_adme:
            chem = build_chem_adme_profile(row["canon_smiles"])
            state["chem_adme"] = chem
            query_alert_ids = {a["id"] for a in chem.get("adme_alerts", [])}

        if self.use_bio_aop:
            state["bio_aop"] = build_bio_aop_profile(state["mie"], self.aop_index, self.uniprot_cache)

        if self.use_read_across:
            state["read_across"] = self.ra_index.retrieve(
                row["canon_smiles"], state["mie"], query_alert_ids, top_k=3
            )

        # J_screen cascaded gate
        escalated = False
        if self.use_j_screen:
            decision, reasons = self._j_screen(state)
            if decision == "ESCALATE" and self.use_critic:
                escalated = True
                self._run_critic_repair(state, reasons)

        # Final Symmetric JEV Judge (J_predict)
        ctx = self._render_state(state)
        preds, probs, flips, uncertainties = [], [], 0, []
        if self.judge is not None:
            for organ in ORGANS:
                out = self.judge.predict_organ_symmetric(ctx, organ)
                preds.append(out["pred"])
                probs.append(out["prob"])
                flips += out["flipped"]
                uncertainties.append(out["uncertainty"])
        else:
            preds, probs, uncertainties = [0, 0, 0], [0.5, 0.5, 0.5], [0.0, 0.0, 0.0]

        return {
            "id": row["id"],
            "preds": preds,
            "probs": probs,
            "flips": flips,
            "max_uncertainty": max(uncertainties),
            "escalated": escalated,
            "review_actions": state["review_actions"],
        }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model-path", type=str, default="")
    ap.add_argument("--train-jsonl", type=Path, required=True)
    ap.add_argument("--val-jsonl", type=Path, required=True)
    ap.add_argument("--raw-train-jsonl", type=Path, required=True)
    ap.add_argument("--uniprot-dir", type=Path, default=None)
    ap.add_argument("--out-json", type=Path, required=True)
    ap.add_argument("--limit", type=int, default=5)
    ap.add_argument("--dry-run", action="store_true", help="Test pipeline without loading LLM weights")
    args = ap.parse_args()

    train_rows = load_jsonl(args.train_jsonl)
    val_rows = load_jsonl(args.val_jsonl)[: args.limit]
    train_smiles = {r["SMILES"] for r in train_rows}

    aop_index = build_frozen_aop_index(args.raw_train_jsonl, train_smiles)
    uniprot_cache = load_uniprot_cache(args.uniprot_dir)
    ra_index = ReadAcrossIndex(train_rows)

    judge = None
    if not args.dry_run and args.model_path:
        judge = SymmetricJEVJudge(args.model_path, device="cuda" if torch.cuda.is_available() else "cpu")

    ablation_configs = {
        "full_tox_litemas": dict(use_chem_adme=True, use_read_across=True, use_bio_aop=True, use_j_screen=True, use_critic=True),
        "no_critic_fastpath": dict(use_chem_adme=True, use_read_across=True, use_bio_aop=True, use_j_screen=False, use_critic=False),
        "no_read_across": dict(use_chem_adme=True, use_read_across=False, use_bio_aop=True, use_j_screen=True, use_critic=True),
    }

    y_true = np.array([r["labels"] for r in val_rows], dtype=int)
    summary = {"n_evaluated": len(val_rows), "dry_run": args.dry_run, "ablations": {}}

    for name, cfg in ablation_configs.items():
        t0 = time.time()
        engine = ToxLiteMASEngine(judge, aop_index, uniprot_cache, ra_index, **cfg)
        outs = [engine.predict_molecule(r) for r in val_rows]
        elapsed = round(time.time() - t0, 3)

        y_pred = np.array([o["preds"] for o in outs], dtype=int)
        y_prob = np.array([o["probs"] for o in outs], dtype=np.float32)
        esc_rate = round(sum(o["escalated"] for o in outs) / max(len(outs), 1), 4)
        flip_rate = round(sum(o["flips"] for o in outs) / max(len(outs) * len(ORGANS), 1), 4)

        summary["ablations"][name] = {
            "coverage": 1.0,
            "escalation_rate": esc_rate,
            "fast_path_ratio": round(1.0 - esc_rate, 4),
            "order_flip_rate": flip_rate,
            "elapsed_sec": elapsed,
            "metrics": eval_predictions(y_true, y_pred, y_prob),
            "sample_review_actions": [o["review_actions"] for o in outs[:3]],
        }

    args.out_json.parent.mkdir(parents=True, exist_ok=True)
    args.out_json.write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(summary, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
