"""
ML Inference & SHAP Explainability Service.

Loads the trained XGBoost model, tuned F2 decision threshold, and engineered
provider_features dataset once at startup, and exposes clean prediction,
TreeSHAP attribution, What-If simulation, and batch CSV scoring helpers.
"""

from __future__ import annotations

import io
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
import xgboost as xgb

BASE_DIR = Path(__file__).resolve().parent.parent
MODEL_PATH = BASE_DIR / "models" / "xgb_best.pkl"
THRESHOLD_PATH = BASE_DIR / "models" / "threshold.pkl"
DATA_PATH = BASE_DIR / "data" / "provider_features.csv"

# Human-readable labels for the 28 engineered features so the dashboard is easy to read
FEATURE_LABELS: dict[str, str] = {
    "TotalClaims": "Total Claims Filed",
    "AvgReimbursed": "Avg Reimbursed per Claim ($)",
    "TotalReimbursed": "Total Reimbursed ($)",
    "MaxReimbursed": "Max Single Claim ($)",
    "StdReimbursed": "Claim Amount Std Dev ($)",
    "UniqueBene": "Unique Patients",
    "UniquePhysicians": "Unique Physicians",
    "InpatientRatio": "Inpatient Admission Ratio",
    "AvgClaimDays": "Avg Stay / Claim Days",
    "AvgAge": "Avg Patient Age",
    "DeceasedRatio": "Deceased Patient Claim Ratio",
    "AvgDiagCodes": "Avg Diagnosis Codes / Claim",
    "AvgProcCodes": "Avg Procedure Codes / Claim",
    "AvgDeductible": "Avg Patient Deductible ($)",
    "RenalRatio": "Renal Disease Patient Ratio",
    "ClaimsPerBene": "Claims per Patient",
    "ClaimsPerPhysician": "Claims per Physician",
    "ChronicCond_Alzheimer_mean": "Alzheimer's Share",
    "ChronicCond_Heartfailure_mean": "Heart Failure Share",
    "ChronicCond_KidneyDisease_mean": "Kidney Disease Share",
    "ChronicCond_Cancer_mean": "Cancer Share",
    "ChronicCond_ObstrPulmonary_mean": "COPD Share",
    "ChronicCond_Depression_mean": "Depression Share",
    "ChronicCond_Diabetes_mean": "Diabetes Share",
    "ChronicCond_IschemicHeart_mean": "Ischemic Heart Share",
    "ChronicCond_Osteoporasis_mean": "Osteoporosis Share",
    "ChronicCond_rheumatoidarthritis_mean": "Rheumatoid Arthritis Share",
    "ChronicCond_stroke_mean": "Stroke Share",
}


class FraudModelService:
    """Encapsulates model inference, TreeSHAP explanations, and provider analytics."""

    def __init__(self) -> None:
        self.model = joblib.load(MODEL_PATH)
        self.threshold = float(joblib.load(THRESHOLD_PATH))
        self.raw_df = pd.read_csv(DATA_PATH)

        self.features: list[str] = [
            c for c in self.raw_df.columns if c not in ("Provider", "PotentialFraud")
        ]
        self.medians: pd.Series = self.raw_df[self.features].median()

        # Precompute batch probabilities & TreeSHAP contributions for fast dashboard queries
        X_all = self.raw_df[self.features]
        probs = self.model.predict_proba(X_all)[:, 1]
        contribs = self.model.get_booster().predict(
            xgb.DMatrix(X_all), pred_contribs=True
        )[:, :-1]

        self.df = self.raw_df.copy()
        self.df["risk_score"] = probs.astype(float)
        self.df["is_high_risk"] = self.df["risk_score"] >= self.threshold

        # Global mean |SHAP| feature importance across all 5,410 providers
        mean_abs_shap = np.abs(contribs).mean(axis=0)
        self.global_shap = sorted(
            [
                {
                    "feature": feat,
                    "label": FEATURE_LABELS.get(feat, feat),
                    "importance": round(float(val), 4),
                }
                for feat, val in zip(self.features, mean_abs_shap)
            ],
            key=lambda x: x["importance"],
            reverse=True,
        )

    def _predict_single(self, row_df: pd.DataFrame) -> tuple[float, pd.Series]:
        ordered = row_df[self.features].astype(float)
        proba = float(self.model.predict_proba(ordered)[:, 1][0])
        contribs = self.model.get_booster().predict(
            xgb.DMatrix(ordered), pred_contribs=True
        )[0][:-1]
        return proba, pd.Series(contribs, index=self.features)

    def _format_shap_drivers(
        self, row_series: pd.Series, contribs: pd.Series, top_n: int = 10
    ) -> list[dict[str, Any]]:
        ranked_idx = contribs.abs().sort_values(ascending=False).head(top_n).index
        drivers = []
        for feat in ranked_idx:
            sv = float(contribs[feat])
            drivers.append(
                {
                    "feature": feat,
                    "label": FEATURE_LABELS.get(feat, feat),
                    "value": round(float(row_series[feat]), 4),
                    "median": round(float(self.medians[feat]), 4),
                    "shap_value": round(sv, 4),
                    "direction": "increases" if sv >= 0 else "decreases",
                }
            )
        return drivers

    def get_overview(self) -> dict[str, Any]:
        total = int(len(self.df))
        high_risk = int(self.df["is_high_risk"].sum())
        actual_fraud = int((self.df["PotentialFraud"] == 1).sum())

        # Risk histogram in 10 buckets (0-10% ... 90-100%)
        bins = np.linspace(0.0, 1.0, 11)
        counts, _ = np.histogram(self.df["risk_score"], bins=bins)
        histogram = [
            {
                "range": f"{int(bins[i]*100)}-{int(bins[i+1]*100)}%",
                "count": int(counts[i]),
                "flagged": bool(bins[i + 1] > self.threshold),
            }
            for i in range(10)
        ]

        # Fraud vs Normal behavioral averages for educational comparison
        fraud_df = self.df[self.df["PotentialFraud"] == 1]
        normal_df = self.df[self.df["PotentialFraud"] == 0]
        compare_cols = [
            "TotalClaims",
            "AvgReimbursed",
            "MaxReimbursed",
            "InpatientRatio",
            "AvgClaimDays",
            "ClaimsPerBene",
        ]
        comparison = [
            {
                "feature": col,
                "label": FEATURE_LABELS.get(col, col),
                "fraud_avg": round(float(fraud_df[col].mean()), 2),
                "normal_avg": round(float(normal_df[col].mean()), 2),
            }
            for col in compare_cols
        ]

        return {
            "total_providers": total,
            "high_risk_count": high_risk,
            "high_risk_pct": round(high_risk / total * 100, 2),
            "low_risk_count": total - high_risk,
            "actual_fraud_count": actual_fraud,
            "actual_fraud_pct": round(actual_fraud / total * 100, 2),
            "threshold": round(self.threshold, 4),
            "avg_risk_score": round(float(self.df["risk_score"].mean()), 4),
            "feature_count": len(self.features),
            "risk_histogram": histogram,
            "global_shap": self.global_shap[:10],
            "behavior_comparison": comparison,
        }

    def list_providers(
        self,
        search: str = "",
        filter_mode: str = "all",
        sort_by: str = "risk_score",
        sort_dir: str = "desc",
        page: int = 1,
        page_size: int = 15,
    ) -> dict[str, Any]:
        sub = self.df

        if filter_mode == "high_risk":
            sub = sub[sub["is_high_risk"]]
        elif filter_mode == "low_risk":
            sub = sub[~sub["is_high_risk"]]
        elif filter_mode == "actual_fraud":
            sub = sub[sub["PotentialFraud"] == 1]

        if search.strip():
            q = search.strip().lower()
            sub = sub[sub["Provider"].str.lower().str.contains(q, na=False)]

        allowed_sorts = {
            "risk_score",
            "TotalClaims",
            "TotalReimbursed",
            "AvgReimbursed",
            "InpatientRatio",
            "ClaimsPerBene",
            "Provider",
        }
        sort_col = sort_by if sort_by in allowed_sorts else "risk_score"
        ascending = sort_dir.lower() == "asc"
        sub = sub.sort_values(by=sort_col, ascending=ascending)

        total = int(len(sub))
        page_size = max(1, min(page_size, 100))
        total_pages = max(1, (total + page_size - 1) // page_size)
        page = max(1, min(page, total_pages))

        start = (page - 1) * page_size
        chunk = sub.iloc[start : start + page_size]

        items = [
            {
                "provider_id": str(row["Provider"]),
                "risk_score": round(float(row["risk_score"]), 4),
                "is_high_risk": bool(row["is_high_risk"]),
                "actual_fraud": int(row["PotentialFraud"]),
                "total_claims": int(row["TotalClaims"]),
                "unique_patients": int(row["UniqueBene"]),
                "avg_reimbursed": round(float(row["AvgReimbursed"]), 2),
                "total_reimbursed": round(float(row["TotalReimbursed"]), 2),
                "inpatient_ratio": round(float(row["InpatientRatio"]), 3),
                "claims_per_bene": round(float(row["ClaimsPerBene"]), 2),
            }
            for _, row in chunk.iterrows()
        ]

        return {
            "items": items,
            "total": total,
            "page": page,
            "page_size": page_size,
            "total_pages": total_pages,
        }

    def inspect_provider(self, provider_id: str) -> dict[str, Any] | None:
        match = self.df[self.df["Provider"] == provider_id]
        if match.empty:
            return None

        row = match.iloc[0]
        proba, contribs = self._predict_single(match)

        all_features = [
            {
                "feature": feat,
                "label": FEATURE_LABELS.get(feat, feat),
                "value": round(float(row[feat]), 4),
                "median": round(float(self.medians[feat]), 4),
            }
            for feat in self.features
        ]

        return {
            "provider_id": str(row["Provider"]),
            "fraud_probability": round(proba, 4),
            "threshold": round(self.threshold, 4),
            "is_high_risk": bool(proba >= self.threshold),
            "actual_fraud": int(row["PotentialFraud"]),
            "shap_drivers": self._format_shap_drivers(row, contribs, top_n=10),
            "all_features": all_features,
        }

    def predict_manual(self, overrides: dict[str, float]) -> dict[str, Any]:
        row = self.medians.copy()
        for key, val in overrides.items():
            if key in row.index and val is not None:
                row[key] = float(val)

        # Keep derived ratios consistent if base counts were updated without explicit override
        total_claims = float(row["TotalClaims"])
        avg_reimb = float(row["AvgReimbursed"])
        unique_bene = max(float(row["UniqueBene"]), 1.0)
        unique_phys = max(float(row["UniquePhysicians"]), 1.0)

        if "TotalReimbursed" not in overrides:
            row["TotalReimbursed"] = total_claims * avg_reimb
        if "ClaimsPerBene" not in overrides:
            row["ClaimsPerBene"] = total_claims / unique_bene
        if "ClaimsPerPhysician" not in overrides:
            row["ClaimsPerPhysician"] = total_claims / unique_phys

        proba, contribs = self._predict_single(pd.DataFrame([row]))

        return {
            "provider_id": "SIMULATED_PROVIDER",
            "fraud_probability": round(proba, 4),
            "threshold": round(self.threshold, 4),
            "is_high_risk": bool(proba >= self.threshold),
            "shap_drivers": self._format_shap_drivers(row, contribs, top_n=10),
            "inputs_used": {
                k: round(float(row[k]), 4)
                for k in [
                    "TotalClaims",
                    "UniqueBene",
                    "UniquePhysicians",
                    "AvgReimbursed",
                    "TotalReimbursed",
                    "MaxReimbursed",
                    "AvgClaimDays",
                    "InpatientRatio",
                    "AvgDiagCodes",
                    "ClaimsPerBene",
                    "ClaimsPerPhysician",
                ]
            },
        }

    def predict_batch_csv(self, df_upload: pd.DataFrame) -> dict[str, Any]:
        if df_upload.empty:
            raise ValueError("Uploaded CSV has no rows.")

        provider_ids = (
            df_upload["Provider"].astype(str).tolist()
            if "Provider" in df_upload.columns
            else [f"ROW_{i + 1:04d}" for i in range(len(df_upload))]
        )

        matched_cols = [c for c in self.features if c in df_upload.columns]
        missing_cols = [c for c in self.features if c not in df_upload.columns]

        if not matched_cols:
            raise ValueError(
                "No recognized model feature columns found in CSV. "
                "Download the Sample CSV first to see the expected column names."
            )

        X_batch = pd.DataFrame(index=df_upload.index)
        for col in self.features:
            if col in df_upload.columns:
                numeric_col = pd.to_numeric(df_upload[col], errors="coerce")
                X_batch[col] = numeric_col.fillna(self.medians[col])
            else:
                X_batch[col] = float(self.medians[col])

        probs = self.model.predict_proba(X_batch[self.features])[:, 1]
        contribs = self.model.get_booster().predict(
            xgb.DMatrix(X_batch[self.features]), pred_contribs=True
        )[:, :-1]

        results = []
        for idx in range(len(X_batch)):
            prob = float(probs[idx])
            row_sv = contribs[idx]
            top_idx = int(np.argmax(np.abs(row_sv)))
            top_feat = self.features[top_idx]
            results.append(
                {
                    "provider_id": provider_ids[idx],
                    "fraud_probability": round(prob, 4),
                    "is_high_risk": bool(prob >= self.threshold),
                    "risk_level": "High Risk" if prob >= self.threshold else "Low Risk",
                    "top_driver": FEATURE_LABELS.get(top_feat, top_feat),
                    "total_claims": round(float(X_batch.iloc[idx]["TotalClaims"]), 0),
                    "avg_reimbursed": round(
                        float(X_batch.iloc[idx]["AvgReimbursed"]), 2
                    ),
                    "inpatient_ratio": round(
                        float(X_batch.iloc[idx]["InpatientRatio"]), 3
                    ),
                }
            )

        results.sort(key=lambda r: r["fraud_probability"], reverse=True)
        high_risk_count = sum(1 for r in results if r["is_high_risk"])

        return {
            "total_rows": len(results),
            "high_risk_count": high_risk_count,
            "low_risk_count": len(results) - high_risk_count,
            "threshold": round(self.threshold, 4),
            "matched_features_count": len(matched_cols),
            "missing_features_filled": len(missing_cols),
            "results": results[:500],
        }

    def get_sample_csv_bytes(self) -> bytes:
        # Mix of 12 flagged high-risk and 13 low-risk providers without PotentialFraud label
        high = self.df[self.df["is_high_risk"]].head(12)
        low = self.df[~self.df["is_high_risk"]].head(13)
        sample = pd.concat([high, low], ignore_index=True)[
            ["Provider"] + self.features
        ]
        buf = io.StringIO()
        sample.to_csv(buf, index=False)
        return buf.getvalue().encode("utf-8")
