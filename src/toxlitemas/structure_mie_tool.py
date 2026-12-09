#!/usr/bin/env python3
"""Structure_MIE_Tool: Leak-free lightweight SMILES -> MIE multi-label predictor for Track 2."""

from __future__ import annotations

from collections import Counter
from typing import Any

import numpy as np
from sklearn.ensemble import RandomForestClassifier

from ood_split import ecfp4_array


class StructureMIETool:
    """Predicts candidate (target, direction) MIEs from SMILES alone using fold-isolated train data."""

    def __init__(self, min_pos: int = 20, seed: int = 42):
        self.min_pos = min_pos
        self.seed = seed
        self.mie_keys: list[str] = []
        self.models: dict[str, RandomForestClassifier] = {}

    def fit(self, train_rows: list[dict[str, Any]]) -> "StructureMIETool":
        counts: Counter[str] = Counter()
        for r in train_rows:
            for k, v in (r.get("MIE_Results") or {}).items():
                counts[f"{k}:{v}"] += 1

        self.mie_keys = sorted(k for k, c in counts.items() if c >= self.min_pos)
        X = np.vstack([ecfp4_array(r.get("canon_smiles") or r["SMILES"]) for r in train_rows])

        for key in self.mie_keys:
            t, d = key.split(":", 1)
            y = np.array([int((r.get("MIE_Results") or {}).get(t) == d) for r in train_rows], dtype=int)
            if len(set(y)) < 2:
                continue
            clf = RandomForestClassifier(n_estimators=100, max_depth=16, random_state=self.seed, n_jobs=-1)
            clf.fit(X, y)
            self.models[key] = clf
        return self

    def predict(self, canon_smiles: str, threshold: float = 0.5, top_k: int = 3) -> dict[str, Any]:
        x = ecfp4_array(canon_smiles).reshape(1, -1)
        scored: list[tuple[str, float]] = []
        for key, clf in self.models.items():
            prob = float(clf.predict_proba(x)[0, 1])
            if prob >= threshold:
                scored.append((key, round(prob, 3)))
        scored.sort(key=lambda kv: kv[1], reverse=True)
        top = scored[:top_k]

        pred_mie: dict[str, str] = {}
        probs: dict[str, float] = {}
        for key, p in top:
            t, d = key.split(":", 1)
            if t not in pred_mie:
                pred_mie[t] = d
                probs[key] = p
        return {"scope": "predicted_mie", "mie_results": pred_mie, "probs": probs}
