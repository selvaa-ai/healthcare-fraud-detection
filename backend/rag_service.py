"""
Lightweight RAG + Optional LLM Investigation Copilot.

Indexes Medicare fraud investigation policies using TF-IDF + cosine similarity
(zero external vector DB or heavy model downloads required). When a provider is
inspected or questioned, retrieves the top matching policy guidelines based on
the provider's SHAP risk drivers and generates an audit brief.

If GEMINI_API_KEY or OPENAI_API_KEY is set in the environment, enhances the
brief using that LLM API; otherwise uses a reliable offline policy synthesizer.
"""

from __future__ import annotations

import os
import re
from pathlib import Path
from typing import Any

import httpx
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

POLICY_PATH = Path(__file__).resolve().parent / "knowledge" / "medicare_fraud_policies.md"


class RagInvestigationService:
    """Retrieves relevant Medicare fraud audit policies and drafts audit briefs."""

    def __init__(self) -> None:
        self.chunks = self._load_policy_chunks()
        corpus = [f"{c['title']} {c['signals']} {c['body']}" for c in self.chunks]
        self.vectorizer = TfidfVectorizer(stop_words="english")
        self.matrix = self.vectorizer.fit_transform(corpus)

    def _load_policy_chunks(self) -> list[dict[str, str]]:
        raw = POLICY_PATH.read_text(encoding="utf-8")
        sections = re.split(r"\n(?=## )", raw.strip())
        chunks: list[dict[str, str]] = []
        for sec in sections:
            if not sec.startswith("## "):
                continue
            lines = sec.splitlines()
            title = lines[0].replace("## ", "").strip()
            body = "\n".join(lines[1:]).strip()
            signals_match = re.search(r"\*\*Risk Signals:\*\*\s*(.+)", body)
            signals = signals_match.group(1) if signals_match else ""
            chunks.append({"title": title, "signals": signals, "body": body})
        return chunks

    def retrieve(self, query: str, top_k: int = 3) -> list[dict[str, Any]]:
        if not self.chunks:
            return []
        q_vec = self.vectorizer.transform([query])
        scores = cosine_similarity(q_vec, self.matrix).flatten()
        top_indices = np.argsort(scores)[::-1][:top_k]

        results = []
        for idx in top_indices:
            score = float(scores[idx])
            results.append(
                {
                    "title": self.chunks[idx]["title"],
                    "signals": self.chunks[idx]["signals"],
                    "body": self.chunks[idx]["body"],
                    "relevance": round(score, 3),
                }
            )
        return results

    def _build_offline_brief(
        self,
        provider_data: dict[str, Any],
        policies: list[dict[str, Any]],
        question: str | None,
    ) -> str:
        pid = provider_data["provider_id"]
        prob = provider_data["fraud_probability"]
        thr = provider_data["threshold"]
        verdict = "HIGH RISK (Flagged for Investigation)" if provider_data["is_high_risk"] else "LOW RISK (Routine Monitoring)"

        positive_drivers = [
            d for d in provider_data["shap_drivers"] if d["shap_value"] > 0
        ][:3]
        negative_drivers = [
            d for d in provider_data["shap_drivers"] if d["shap_value"] < 0
        ][:2]

        lines = [
            f"### Investigation Summary — {pid}",
            f"- **Model Verdict:** {verdict} (`{prob:.1%}` probability vs F2 threshold `{thr:.1%}`).",
        ]

        if positive_drivers:
            driver_text = ", ".join(
                f"**{d['label']}** (`{d['value']}` vs median `{d['median']}`, SHAP `+{d['shap_value']:.2f}`)"
                for d in positive_drivers
            )
            lines.append(f"- **Primary Risk Drivers:** {driver_text}.")
        else:
            lines.append("- **Primary Risk Drivers:** No major upward risk anomalies detected above baseline.")

        if negative_drivers:
            safe_text = ", ".join(
                f"{d['label']} (`{d['value']}`, SHAP `{d['shap_value']:.2f}`)"
                for d in negative_drivers
            )
            lines.append(f"- **Risk-Reducing Signals:** {safe_text}.")

        if policies:
            lines.append(f"- **Top Matched Policy:** {policies[0]['title']}")

        return "\n".join(lines)

    def _build_offline_answer(
        self,
        provider_data: dict[str, Any],
        policies: list[dict[str, Any]],
        question: str,
    ) -> str:
        q = question.strip().lower()
        pid = provider_data["provider_id"]
        prob = provider_data["fraud_probability"]
        thr = provider_data["threshold"]
        verdict = "HIGH RISK" if provider_data["is_high_risk"] else "LOW RISK"
        positive_drivers = [d for d in provider_data["shap_drivers"] if d["shap_value"] > 0][:3]

        # Handle greetings naturally
        if re.fullmatch(r"(hi+|hello+|hey+|vanakkam|hola)[!.\s]*", q):
            top_feat = positive_drivers[0]["label"] if positive_drivers else "baseline billing metrics"
            return (
                f"Hi! I'm your ClaimGuard RAG Audit Copilot analyzing {pid} "
                f"({prob:.1%} fraud probability — {verdict}, top signal: {top_feat}).\n"
                "Try asking: 'Why was this provider flagged?', 'What documents should we audit first?', "
                "or 'What does the F2 threshold mean?'"
            )

        # Handle threshold / F2 questions
        if any(k in q for k in ("threshold", "f2", "cutoff", "recall", "precision")):
            return (
                f"The active F2 decision threshold is {thr:.1%}. {pid} scored {prob:.1%}, which is "
                f"{'above' if prob >= thr else 'below'} the cutoff ({verdict}). "
                "F2 weights Recall 2x higher than Precision so costly fraud providers are rarely missed."
            )

        # Handle why / reason / shap questions
        if any(k in q for k in ("why", "reason", "flag", "shap", "score", "high", "low", "risk")):
            if positive_drivers:
                reasons = "; ".join(
                    f"{d['label']} = {d['value']} vs median {d['median']} (SHAP +{d['shap_value']:.2f})"
                    for d in positive_drivers
                )
                return (
                    f"{pid} is rated {verdict} ({prob:.1%}) mainly due to: {reasons}. "
                    f"Matched policy: {policies[0]['title'] if policies else 'POL-07'}."
                )
            return (
                f"{pid} scored {prob:.1%} ({verdict}) because its billing features stay near or below "
                "normal dataset medians without major positive SHAP risk spikes."
            )

        # Default: extract Required Audit Actions from top matched RAG policy
        if policies:
            top_policy = policies[0]
            actions = [
                line.strip()
                for line in top_policy["body"].splitlines()
                if line.strip().startswith("- ")
            ]
            action_text = "\n".join(actions[:3]) if actions else top_policy["body"]
            return (
                f"Based on {top_policy['title']} (relevance {top_policy['relevance']}):\n"
                f"{action_text}"
            )

        return f"{pid} scored {prob:.1%} ({verdict}). Review top SHAP drivers for manual audit checks."

    async def _try_llm_brief(
        self,
        provider_data: dict[str, Any],
        policies: list[dict[str, Any]],
        question: str | None,
    ) -> tuple[str, str] | None:
        gemini_key = os.getenv("GEMINI_API_KEY", "").strip()
        openai_key = os.getenv("OPENAI_API_KEY", "").strip()

        if not gemini_key and not openai_key:
            return None

        drivers_summary = "\n".join(
            f"- {d['label']} ({d['feature']}): value={d['value']}, dataset_median={d['median']}, SHAP={d['shap_value']:+.4f}"
            for d in provider_data["shap_drivers"][:6]
        )
        policy_context = "\n\n".join(
            f"[{p['title']}]\n{p['body']}" for p in policies
        )

        prompt = (
            "You are a Medicare Healthcare Fraud Investigation Copilot.\n"
            "For fraud/audit questions, ground your answer strictly in the provider metrics, SHAP drivers, and retrieved Medicare policies below.\n"
            "If the user sends a brief casual greeting or off-topic chat (even in Tanglish/Tamil/English), reply warmly and briefly in their style, then offer to help inspect the current provider.\n"
            f"Provider: {provider_data['provider_id']}\n"
            f"Fraud Probability: {provider_data['fraud_probability']:.1%} (F2 Threshold: {provider_data['threshold']:.1%})\n"
            f"Verdict: {'HIGH RISK' if provider_data['is_high_risk'] else 'LOW RISK'}\n\n"
            f"Top SHAP Drivers:\n{drivers_summary}\n\n"
            f"Retrieved Medicare Fraud Policies:\n{policy_context}\n\n"
            f"Investigator Question: {question or 'Summarize why this provider scored this way and give 3 concrete audit checks.'}"
        )

        try:
            async with httpx.AsyncClient(timeout=15.0) as client:
                if gemini_key:
                    custom_model = os.getenv("GEMINI_MODEL", "").strip()
                    candidates = (
                        [custom_model]
                        if custom_model
                        else ["gemini-2.5-flash", "gemini-3.5-flash-lite", "gemini-3.8-flash"]
                    )
                    for model_name in candidates:
                        url = (
                            "https://generativelanguage.googleapis.com/v1beta/models/"
                            f"{model_name}:generateContent"
                        )
                        resp = await client.post(
                            url,
                            headers={"x-goog-api-key": gemini_key},
                            json={"contents": [{"parts": [{"text": prompt}]}]},
                        )
                        if resp.status_code == 200:
                            data = resp.json()
                            text = data["candidates"][0]["content"]["parts"][0]["text"]
                            return text.strip(), f"rag+{model_name}"
                        print(f"[Gemini API] {model_name} returned {resp.status_code}: {resp.text[:200]}")

                if openai_key:
                    resp = await client.post(
                        "https://api.openai.com/v1/chat/completions",
                        headers={"Authorization": f"Bearer {openai_key}"},
                        json={
                            "model": "gpt-4o-mini",
                            "messages": [{"role": "user", "content": prompt}],
                            "temperature": 0.2,
                        },
                    )
                    resp.raise_for_status()
                    data = resp.json()
                    text = data["choices"][0]["message"]["content"]
                    return text.strip(), "rag+openai"
        except Exception:
            return None

        return None

    async def investigate(
        self, provider_data: dict[str, Any], question: str | None = None
    ) -> dict[str, Any]:
        top_features = " ".join(
            f"{d['feature']} {d['label']}"
            for d in provider_data["shap_drivers"][:5]
            if d["shap_value"] > 0
        )
        if not top_features:
            top_features = "F2-Threshold Investigation Triage Protocol fraud_probability"

        query = f"{top_features} {question or ''}".strip()
        policies = self.retrieve(query, top_k=3)

        llm_res = await self._try_llm_brief(provider_data, policies, question)
        if llm_res is not None:
            brief, mode = llm_res
            answer = brief if question else None
        else:
            brief = self._build_offline_brief(provider_data, policies, question)
            answer = (
                self._build_offline_answer(provider_data, policies, question)
                if question
                else None
            )
            mode = "rag+offline"

        return {
            "mode": mode,
            "brief": brief,
            "answer": answer,
            "matched_policies": policies,
        }
