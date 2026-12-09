#!/usr/bin/env python3
"""OpenAI-compatible API adapter for Symmetric JEV (OpenAI / vLLM / compatible endpoints).
Uses Python stdlib urllib so it works anywhere without extra SDK dependencies.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import urllib.error
import urllib.request
from typing import Any


class APISymmetricJEVJudge:
    """Drop-in API equivalent of SymmetricJEVJudge using max_tokens=1 + top_logprobs."""

    def __init__(
        self,
        base_url: str | None = None,
        api_key: str | None = None,
        model: str | None = None,
        top_logprobs: int = 5,
        timeout: int = 30,
    ):
        self.base_url = (base_url or os.environ.get("LLM_BASE_URL", "")).rstrip("/")
        self.api_key = api_key or os.environ.get("LLM_API_KEY", "")
        self.model = model or os.environ.get("LLM_MODEL", "")
        self.top_logprobs = top_logprobs
        self.timeout = timeout
        if not self.base_url or not self.api_key or not self.model:
            raise ValueError("LLM_BASE_URL, LLM_API_KEY, and LLM_MODEL must be provided.")

    def _chat_completion(
        self,
        prompt: str,
        max_tokens: int = 1,
        logprobs: bool = True,
        temperature: float = 1.0,
    ) -> dict[str, Any]:
        url = f"{self.base_url}/chat/completions"
        payload: dict[str, Any] = {
            "model": self.model,
            "messages": [{"role": "user", "content": prompt}],
            "max_tokens": max_tokens,
            "temperature": temperature,
            "enable_thinking": False,
            "chat_template_kwargs": {"enable_thinking": False},
        }
        if logprobs:
            payload["logprobs"] = True
            payload["top_logprobs"] = self.top_logprobs

        import time

        last_err: Exception | None = None
        for attempt in range(5):
            req = urllib.request.Request(
                url,
                data=json.dumps(payload).encode("utf-8"),
                headers={
                    "Content-Type": "application/json",
                    "Authorization": f"Bearer {self.api_key}",
                },
                method="POST",
            )
            try:
                with urllib.request.urlopen(req, timeout=self.timeout) as resp:
                    return json.loads(resp.read().decode("utf-8"))
            except urllib.error.HTTPError as e:
                body = e.read().decode("utf-8", errors="ignore")
                if e.code in (429, 500, 502, 503, 504) and attempt < 4:
                    time.sleep(1.5 * (2**attempt))
                    last_err = RuntimeError(f"HTTP {e.code} from {url}: {body[:300]}")
                    continue
                raise RuntimeError(f"HTTP {e.code} from {url}: {body[:500]}") from e
        raise last_err or RuntimeError("Request failed after retries")

    def score_ab(self, prompt: str) -> tuple[float, float]:
        data = self._chat_completion(prompt, max_tokens=1, logprobs=True)
        choice = data["choices"][0]
        lp_obj = choice.get("logprobs")
        if not lp_obj or not lp_obj.get("content"):
            raise RuntimeError(f"Gateway/model did NOT return logprobs! Raw choice: {json.dumps(choice)[:300]}")

        top_lps = lp_obj["content"][0].get("top_logprobs") or []
        lp_a, lp_b = None, None
        min_lp = -10.0
        for item in top_lps:
            tok = str(item.get("token", "")).strip()
            val = float(item["logprob"])
            min_lp = min(min_lp, val)
            if tok == "A" and lp_a is None:
                lp_a = val
            elif tok == "B" and lp_b is None:
                lp_b = val

        fallback = min_lp - 2.0
        return (lp_a if lp_a is not None else fallback), (lp_b if lp_b is not None else fallback)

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

        z_pos_ab, z_neg_ab = za_ab, zb_ab
        z_pos_ba, z_neg_ba = zb_ba, za_ba

        flipped = int((z_pos_ab >= z_neg_ab) != (z_pos_ba >= z_neg_ba))
        diff = 0.5 * ((z_pos_ab - z_neg_ab) + (z_pos_ba - z_neg_ba))
        prob_pos = 1.0 / (1.0 + math.exp(-max(min(diff, 30.0), -30.0)))
        uncertainty = abs((z_pos_ab - z_neg_ab) - (z_pos_ba - z_neg_ba))
        return {
            "pred": int(prob_pos >= 0.5),
            "prob": round(prob_pos, 4),
            "flipped": flipped,
            "uncertainty": round(uncertainty, 4),
        }

    def check_logprobs(self) -> dict[str, Any]:
        prompt = "Options:\nA. Positive\nB. Negative\nAnswer with A or B only:"
        data = self._chat_completion(prompt, max_tokens=1, logprobs=True)
        choice = data["choices"][0]
        lp_obj = choice.get("logprobs")
        has_lp = bool(lp_obj and lp_obj.get("content"))
        top_lps = lp_obj["content"][0].get("top_logprobs", []) if has_lp else []
        return {
            "model": self.model,
            "base_url": self.base_url,
            "output_text": choice.get("message", {}).get("content"),
            "logprobs_supported": has_lp,
            "top_logprobs": [(t.get("token"), round(float(t.get("logprob", 0.0)), 4)) for t in top_lps],
        }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--base-url", type=str, default=None)
    ap.add_argument("--api-key", type=str, default=None)
    ap.add_argument("--model", type=str, default=None)
    ap.add_argument("--check-logprobs", action="store_true")
    args = ap.parse_args()

    judge = APISymmetricJEVJudge(base_url=args.base_url, api_key=args.api_key, model=args.model)
    if args.check_logprobs:
        print(json.dumps(judge.check_logprobs(), indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
