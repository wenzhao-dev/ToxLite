#!/usr/bin/env python3
"""Module 2: Fold-Isolated Similarity Retrieval & Read-Across (Chem Delta + Bio Alignment)."""

from __future__ import annotations

from typing import Any

from rdkit import Chem, DataStructs
from rdkit.Chem import AllChem

from chem_adme_module import build_chem_adme_profile
from ood_split import ORGANS


def _ecfp4_bv(smiles: str, n_bits: int = 1024):
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        return None
    return AllChem.GetMorganFingerprintAsBitVect(mol, 2, nBits=n_bits)


class ReadAcrossIndex:
    """Offline-precomputed fold-isolated anchor drug index for zero-latency Read-Across."""

    def __init__(self, train_rows: list[dict[str, Any]]):
        self.entries: list[dict[str, Any]] = []
        self.fps = []
        for r in train_rows:
            canon = r.get("canon_smiles") or r["SMILES"]
            fp = _ecfp4_bv(canon)
            if fp is None:
                continue
            chem = build_chem_adme_profile(canon)
            alert_ids = {a["id"] for a in chem.get("adme_alerts", [])}
            self.fps.append(fp)
            self.entries.append(
                {
                    "id": r["id"],
                    "canon_smiles": canon,
                    "labels": r["labels"],
                    "mie": r.get("MIE_Results") or {},
                    "adme_alert_ids": alert_ids,
                }
            )

    def retrieve(
        self,
        query_smiles: str,
        query_mie: dict[str, str],
        query_adme_alert_ids: set[str],
        top_k: int = 3,
        min_tanimoto: float = 0.0,
    ) -> dict[str, Any]:
        q_fp = _ecfp4_bv(query_smiles)
        if q_fp is None or not self.fps:
            return {"anchors": [], "max_tanimoto": 0.0}

        sims = DataStructs.BulkTanimotoSimilarity(q_fp, self.fps)
        ranked = sorted(range(len(sims)), key=lambda i: sims[i], reverse=True)

        q_mie_pairs = {(k, v) for k, v in query_mie.items()}
        anchors = []
        for idx in ranked:
            e = self.entries[idx]
            # Strict leak guard: exclude exact canonical SMILES match
            if e["canon_smiles"] == query_smiles:
                continue
            sim = round(float(sims[idx]), 4)
            if sim < min_tanimoto:
                break

            # 1. Chemical Delta (anti-toxicity-cliff)
            shared_alerts = sorted(query_adme_alert_ids & e["adme_alert_ids"])
            lost_alerts = sorted(e["adme_alert_ids"] - query_adme_alert_ids)
            gained_alerts = sorted(query_adme_alert_ids - e["adme_alert_ids"])

            # 2. Biological Alignment (MIE overlap & direction conflicts)
            a_mie_pairs = {(k, v) for k, v in e["mie"].items()}
            shared_mie = sorted(f"{k}:{v}" for k, v in (q_mie_pairs & a_mie_pairs))
            dir_conflicts = sorted(
                f"{k}(query={query_mie[k]} vs anchor={e['mie'][k]})"
                for k in (set(query_mie.keys()) & set(e["mie"].keys()))
                if query_mie[k] != e["mie"][k]
            )
            union_sz = len(q_mie_pairs | a_mie_pairs)
            bio_jaccard = round(len(q_mie_pairs & a_mie_pairs) / union_sz, 3) if union_sz else 0.0

            tox_pos = [ORGANS[i] for i, v in enumerate(e["labels"]) if v == 1]
            anchors.append(
                {
                    "anchor_id": e["id"],
                    "tanimoto": sim,
                    "known_toxic_organs": tox_pos,
                    "chem_delta": {
                        "shared_alerts": shared_alerts,
                        "anchor_only_alerts": lost_alerts,
                        "query_only_alerts": gained_alerts,
                    },
                    "bio_alignment": {
                        "shared_mie": shared_mie,
                        "direction_conflicts": dir_conflicts,
                        "bio_jaccard": bio_jaccard,
                    },
                }
            )
            if len(anchors) >= top_k:
                break

        return {
            "scope": "analog_evidence",
            "max_tanimoto": anchors[0]["tanimoto"] if anchors else 0.0,
            "anchors": anchors,
        }


def format_read_across_text(ra: dict[str, Any]) -> str:
    anchors = ra.get("anchors") or []
    if not anchors:
        return "Read-Across Analog Evidence: None found."
    lines = ["Read-Across Analog Evidence (scope=analog_evidence, NOT direct test observation):"]
    for a in anchors:
        tox_str = ", ".join(a["known_toxic_organs"]) if a["known_toxic_organs"] else "None"
        cd = a["chem_delta"]
        ba = a["bio_alignment"]
        lines.append(
            f"- Anchor {a['anchor_id']} (Tanimoto={a['tanimoto']}): KnownToxic=[{tox_str}]; "
            f"BioOverlap(Jaccard={ba['bio_jaccard']}): shared={ba['shared_mie'] or 'none'}, "
            f"dir_conflicts={ba['direction_conflicts'] or 'none'}; "
            f"ChemDelta: shared_alerts={cd['shared_alerts'] or 'none'}, "
            f"anchor_only={cd['anchor_only_alerts'] or 'none'}, query_only={cd['query_only_alerts'] or 'none'}"
        )
    return "\n".join(lines)


class DualPolarityAnchorIndex:
    """Contrastive Dual-Polarity Read-Across Index (Top-K Toxic vs. Top-K Confirmed Safe anchors)
    with strict source-dataset and InChIKey-14 leak guards.
    """

    def __init__(self, anchor_db_json: str | Any):
        import json
        from pathlib import Path

        obj = json.loads(Path(anchor_db_json).read_text(encoding="utf-8"))
        self.entries: list[dict[str, Any]] = []
        self.fps = []
        for a in obj.get("anchors") or []:
            fp = _ecfp4_bv(a["canon_smiles"])
            if fp is None:
                continue
            chem = build_chem_adme_profile(a["canon_smiles"])
            alert_ids = {x["id"] for x in chem.get("adme_alerts", [])}
            self.fps.append(fp)
            self.entries.append({**a, "adme_alert_ids": alert_ids})

    def retrieve_bipolar(
        self,
        query_smiles: str,
        query_adme_alert_ids: set[str],
        top_k_per_polarity: int = 2,
        min_tanimoto: float = 0.35,
        exclude_sources: set[str] | None = None,
        exclude_inchikey14: set[str] | None = None,
        allow_eats_only_safe: bool = False,
    ) -> dict[str, Any]:
        q_fp = _ecfp4_bv(query_smiles)
        if q_fp is None or not self.fps:
            return {"toxic_anchors": [], "safe_anchors": [], "sim_delta": 0.0, "cliff_conflict": False}

        ex_src = exclude_sources or set()
        ex_ik = exclude_inchikey14 or set()
        sims = DataStructs.BulkTanimotoSimilarity(q_fp, self.fps)
        ranked = sorted(range(len(sims)), key=lambda i: sims[i], reverse=True)

        toxic_hits, safe_hits = [], []
        for idx in ranked:
            sim = round(float(sims[idx]), 4)
            if sim < min_tanimoto:
                break
            e = self.entries[idx]
            if e["canon_smiles"] == query_smiles:
                continue
            if e.get("inchikey14") and e["inchikey14"] in ex_ik:
                continue
            if ex_src and any(s in ex_src for s in e.get("source_datasets", [])):
                continue

            pol = e["polarity"]
            rec = {
                "anchor_id": e["anchor_id"],
                "name": e.get("name", e["anchor_id"]),
                "polarity": pol,
                "safe_scope": e.get("safe_scope", ""),
                "tanimoto": sim,
                "known_toxic_organs": e.get("known_toxic_organs", []),
                "chem_delta": {
                    "shared_alerts": sorted(query_adme_alert_ids & e["adme_alert_ids"]),
                    "anchor_only_alerts": sorted(e["adme_alert_ids"] - query_adme_alert_ids),
                    "query_only_alerts": sorted(query_adme_alert_ids - e["adme_alert_ids"]),
                },
            }
            if pol == "CONFIRMED_TOXIC" and len(toxic_hits) < top_k_per_polarity:
                toxic_hits.append(rec)
            elif (
                (pol == "CONFIRMED_SAFE_CLINICAL" or (allow_eats_only_safe and pol == "CONFIRMED_SAFE_EATS_ONLY"))
                and len(safe_hits) < top_k_per_polarity
            ):
                safe_hits.append(rec)
            if len(toxic_hits) >= top_k_per_polarity and len(safe_hits) >= top_k_per_polarity:
                break

        max_tox = toxic_hits[0]["tanimoto"] if toxic_hits else 0.0
        max_safe = safe_hits[0]["tanimoto"] if safe_hits else 0.0
        sim_delta = round(max_tox - max_safe, 4)
        cliff_conflict = (max_tox >= 0.45 and max_safe >= 0.45)

        return {
            "scope": "dual_polarity_analog_evidence",
            "max_toxic_tanimoto": max_tox,
            "max_safe_tanimoto": max_safe,
            "sim_delta": sim_delta,
            "cliff_conflict": cliff_conflict,
            "toxic_anchors": toxic_hits,
            "safe_anchors": safe_hits,
        }


def format_dual_polarity_text(ra: dict[str, Any]) -> str:
    tox = ra.get("toxic_anchors") or []
    safe = ra.get("safe_anchors") or []
    if not tox and not safe:
        return "Dual-Polarity Read-Across: No analog above similarity threshold."
    lines = [
        f"Dual-Polarity Read-Across (sim_delta={ra.get('sim_delta', 0.0):+.3f}, "
        f"cliff_conflict={ra.get('cliff_conflict', False)}):"
    ]
    for a in tox:
        cd = a["chem_delta"]
        lines.append(
            f"- [TOXIC] {a['name']} (Tanimoto={a['tanimoto']}): Organs={a['known_toxic_organs']}; "
            f"ChemDelta(query_only={cd['query_only_alerts'] or 'none'}, anchor_only={cd['anchor_only_alerts'] or 'none'})"
        )
    for a in safe:
        cd = a["chem_delta"]
        lines.append(
            f"- [CONFIRMED_SAFE:{a['safe_scope']}] {a['name']} (Tanimoto={a['tanimoto']}): "
            f"ChemDelta(query_only={cd['query_only_alerts'] or 'none'}, anchor_only={cd['anchor_only_alerts'] or 'none'})"
        )
    return "\n".join(lines)
