# Medicare Healthcare Fraud Detection & Audit Policy Knowledge Base

## POL-01: Abnormal Inpatient Admission & Upcoding (InpatientRatio / AvgClaimDays)
**Risk Signals:** `InpatientRatio`, `AvgClaimDays`, `AvgReimbursed`
**Pattern Description:** Providers bill routine outpatient visits or minor procedures as higher-paying inpatient hospital admissions ("upcoding"), or artificially extend patient length-of-stay (`AvgClaimDays`) to maximize DRG reimbursement.
**Required Audit Actions:**
- Pull medical necessity documentation and admission physician orders for a sample of inpatient claims.
- Compare length of stay against Medicare clinical guidelines for the primary `ClmAdmitDiagnosisCode`.
- Verify whether same-day or short-stay inpatient claims could have been safely billed as outpatient services.

## POL-02: Inflated Billing & Outlier Reimbursement (AvgReimbursed / MaxReimbursed / TotalReimbursed / StdReimbursed)
**Risk Signals:** `AvgReimbursed`, `MaxReimbursed`, `TotalReimbursed`, `StdReimbursed`, `AvgDeductible`
**Pattern Description:** Excessive claim dollar amounts, extreme single-claim spikes (`MaxReimbursed`), or wide variance (`StdReimbursed`) compared to peer hospitals often indicate unbundling of procedures, phantom services, or systematic overcharging.
**Required Audit Actions:**
- Audit the top 10 highest-dollar claims (`MaxReimbursed` outliers) with itemized hospital invoices.
- Check for unbundled CPT/procedure codes that should be billed under a single composite package.
- Reconcile insurer reimbursement against patient deductible records (`AvgDeductible`).

## POL-03: High Claim Velocity & Duplicate Billing (TotalClaims / ClaimsPerBene)
**Risk Signals:** `TotalClaims`, `ClaimsPerBene`, `UniqueBene`
**Pattern Description:** Submitting unusually high claim counts per unique patient (`ClaimsPerBene`) or extreme total claim volume suggests duplicate billing for a single encounter, ping-ponging patients across visits, or fabricating recurring outpatient claims.
**Required Audit Actions:**
- Inspect beneficiaries with 3+ claims submitted by the same provider within short intervals.
- Cross-check claim dates (`ClaimStartDt`, `ClaimEndDt`) for overlapping or duplicate service entries.
- Contact a random sample of beneficiaries to confirm services were actually received.

## POL-04: Physician Workload Anomaly & Collusion (ClaimsPerPhysician / UniquePhysicians)
**Risk Signals:** `ClaimsPerPhysician`, `UniquePhysicians`, `TotalClaims`
**Pattern Description:** Impossible daily or annual claim volumes attributed to a single `AttendingPhysician` or `OperatingPhysician`, or repetitive billing through a narrow circle of physicians, indicates credential misuse, kickback networks, or automated phantom claim generation.
**Required Audit Actions:**
- Verify physician NPI credentials and active practice hours against `ClaimsPerPhysician` volume.
- Check whether attending and operating physician signatures are identical across unrelated specialties.
- Review referral patterns for potential Stark Law / Anti-Kickback violations.

## POL-05: Excessive Diagnosis & Procedure Coding (AvgDiagCodes / AvgProcCodes)
**Risk Signals:** `AvgDiagCodes`, `AvgProcCodes`, `RenalRatio`, `ChronicCond_*`
**Pattern Description:** Padding claims with excessive diagnosis codes (`ClmDiagnosisCode_1..10`) or unnecessary procedure codes (`ClmProcedureCode_1..6`) artificially increases patient severity scores and justifies higher Medicare payouts.
**Required Audit Actions:**
- Audit secondary diagnosis codes against patient longitudinal history (`ChronicCond_*` indicators).
- Flag claims containing > 6 diagnosis codes without supporting lab or pathology records.
- Verify that billed surgical procedures match the primary admitting diagnosis.

## POL-06: Deceased Beneficiary & Patient Vulnerability Risk (DeceasedRatio / AvgAge)
**Risk Signals:** `DeceasedRatio`, `AvgAge`
**Pattern Description:** Claims submitted with service dates occurring after a beneficiary's Date of Death (`DOD`), or unusually high mortality/elderly concentration combined with high-cost procedures, require immediate integrity verification.
**Required Audit Actions:**
- Cross-match `ClaimStartDt` and `ClaimEndDt` against beneficiary `DOD` records to catch post-mortem billing.
- Review end-of-life billing spikes for hospice or inpatient stay fabrication.

## POL-07: F2-Threshold Investigation Triage Protocol (Recall-Prioritized)
**Risk Signals:** `fraud_probability`, `threshold`
**Pattern Description:** This detection engine tunes its decision threshold using the **F2-score** (weighting Recall 2x higher than Precision) because missing an active fraudulent provider (False Negative) causes far greater financial loss than conducting a preliminary desk audit on a borderline provider (False Positive).
**Required Audit Actions:**
- **High Risk (`probability >= F2 threshold`):** Place provider in priority audit queue; freeze automated fast-track payouts for flagged high-dollar claims if corroborated by 2+ SHAP red flags.
- **Borderline Risk (`0.30 <= probability < threshold`):** Schedule automated quarterly monitoring and peer-group comparison.
- **Low Risk (`probability < 0.30`):** Standard claims processing; no immediate audit escalation required.
