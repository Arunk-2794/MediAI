"""
HL7 FHIR R4 Interoperability Exporter for MediAI.

Generates valid HL7 FHIR R4 Bundle JSON (Patient, LOINC-coded vitals
Observations, ML Condition, and MedicationStatement resources) for seamless
handoff to hospital EHRs and Ayushman Bharat Digital Mission (ABDM) compatible tools.
"""

from __future__ import annotations

from datetime import datetime, timezone
import json
import re
from typing import Any
import uuid


LOINC_VITALS = (
    ("bp_sys", "8480-6", "Systolic blood pressure", "mm[Hg]", "mmHg"),
    ("bp_dia", "8462-4", "Diastolic blood pressure", "mm[Hg]", "mmHg"),
    ("glucose", "1558-6", "Fasting glucose [Mass/volume] in Serum or Plasma", "mg/dL", "mg/dL"),
    ("chol", "2093-3", "Cholesterol [Mass/volume] in Serum or Plasma", "mg/dL", "mg/dL"),
    ("bmi", "39156-5", "Body mass index (BMI) [Ratio]", "kg/m2", "kg/m2"),
)


def _parse_prediction_inputs(raw_inputs: Any) -> dict[str, float]:
    """Parse vitals from a prediction record's Inputs string or JSON dict."""
    extracted: dict[str, float] = {}
    if not raw_inputs:
        return extracted

    if isinstance(raw_inputs, dict):
        mapping = {
            "bp_sys": ("bp_sys", "BloodPressure_Systolic"),
            "bp_dia": ("bp_dia", "BloodPressure_Diastolic"),
            "glucose": ("glucose", "Glucose_Fasting_mg_dL"),
            "chol": ("chol", "Cholesterol_Total_mg_dL"),
            "bmi": ("bmi", "BMI"),
        }
        for out_k, cand_keys in mapping.items():
            for ck in cand_keys:
                if ck in raw_inputs and raw_inputs[ck] not in (None, ""):
                    try:
                        extracted[out_k] = float(raw_inputs[ck])
                        break
                    except (TypeError, ValueError):
                        pass
        return extracted

    text = str(raw_inputs).strip()
    if text.startswith("{"):
        try:
            return _parse_prediction_inputs(json.loads(text))
        except Exception:
            pass

    bp_match = re.search(r"\bBP\s*[:=]\s*(\d+(?:\.\d+)?)\s*/\s*(\d+(?:\.\d+)?)", text, re.IGNORECASE)
    if bp_match:
        extracted["bp_sys"] = float(bp_match.group(1))
        extracted["bp_dia"] = float(bp_match.group(2))

    patterns = {
        "bmi": r"\bBMI\s*[:=]\s*(\d+(?:\.\d+)?)",
        "glucose": r"\b(?:Gluc|Glucose)\s*[:=]\s*(\d+(?:\.\d+)?)",
        "chol": r"\b(?:Chol|Cholesterol)\s*[:=]\s*(\d+(?:\.\d+)?)",
    }
    for key, pat in patterns.items():
        m = re.search(pat, text, re.IGNORECASE)
        if m:
            extracted[key] = float(m.group(1))

    return extracted


def _normalize_fhir_gender(raw_gender: Any) -> str:
    g = str(raw_gender or "").strip().lower()
    if g in {"m", "male"}:
        return "male"
    if g in {"f", "female"}:
        return "female"
    if g:
        return "other"
    return "unknown"


def _make_entry(resource: dict[str, Any]) -> dict[str, Any]:
    return {
        "fullUrl": f"urn:uuid:{uuid.uuid4()}",
        "resource": resource,
    }


def build_fhir_r4_bundle(
    patient_profile: dict[str, Any] | None,
    predictions: list[dict[str, Any]] | None,
    scanned_meds: list[Any] | None = None,
    vitals_override: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """
    Build a compliant HL7 FHIR R4 Bundle (`collection`) from patient profile,
    longitudinal predictions/vitals, and scanned or mentioned medications.
    """
    now_iso = datetime.now(timezone.utc).replace(microsecond=0).isoformat().replace("+00:00", "Z")
    profile = dict(patient_profile or {})
    preds = list(predictions or [])

    patient_id = str(profile.get("Patient ID") or profile.get("patient_id") or "guest").strip() or "guest"
    patient_name = str(profile.get("Name") or profile.get("name") or "Guest Patient").strip()
    fhir_gender = _normalize_fhir_gender(profile.get("Gender") or profile.get("gender"))
    city = str(profile.get("City/Village") or profile.get("Address") or profile.get("city") or "").strip()

    raw_age = profile.get("Age") or profile.get("age")
    approx_birth_year = None
    age_val = None
    if raw_age not in (None, ""):
        try:
            age_val = int(float(raw_age))
            if 0 <= age_val <= 125:
                approx_birth_year = f"{datetime.now(timezone.utc).year - age_val}-01-01"
        except (TypeError, ValueError):
            age_val = None

    patient_resource: dict[str, Any] = {
        "resourceType": "Patient",
        "id": patient_id,
        "name": [{"use": "official", "text": patient_name}],
        "gender": fhir_gender,
    }
    if approx_birth_year:
        patient_resource["birthDate"] = approx_birth_year
    if age_val is not None:
        patient_resource["extension"] = [
            {
                "url": "https://mediai.local/fhir/StructureDefinition/patient-age",
                "valueInteger": age_val,
            }
        ]
    if city:
        patient_resource["address"] = [{"use": "home", "city": city, "country": "IN"}]
    contact_num = str(profile.get("Contact") or "").strip()
    if contact_num:
        patient_resource["telecom"] = [{"system": "phone", "value": contact_num, "use": "mobile"}]

    patient_ref = {"reference": f"Patient/{patient_id}", "display": patient_name}
    entries: list[dict[str, Any]] = [_make_entry(patient_resource)]

    # Extract latest vitals from latest prediction + optional session overrides
    merged_vitals: dict[str, float] = {}
    latest_pred = preds[0] if preds else None
    if latest_pred:
        merged_vitals.update(_parse_prediction_inputs(latest_pred.get("Inputs") or latest_pred.get("inputs_json")))

    if isinstance(vitals_override, dict):
        vo_parsed = _parse_prediction_inputs(vitals_override)
        for k, v in vo_parsed.items():
            merged_vitals.setdefault(k, v)
        bp_raw = str(vitals_override.get("bp", "")).strip()
        if "/" in bp_raw and "bp_sys" not in merged_vitals:
            try:
                s_str, d_str = bp_raw.split("/", 1)
                merged_vitals["bp_sys"] = float(s_str)
                merged_vitals["bp_dia"] = float(d_str)
            except ValueError:
                pass

    effective_dt = now_iso
    if latest_pred and latest_pred.get("Date"):
        effective_dt = str(latest_pred["Date"]).replace(" ", "T")
        if not effective_dt.endswith("Z"):
            effective_dt += "Z"

    for v_key, loinc_code, loinc_display, ucum_code, unit_label in LOINC_VITALS:
        if v_key not in merged_vitals:
            continue
        obs_resource = {
            "resourceType": "Observation",
            "id": f"obs-{patient_id}-{loinc_code}",
            "status": "final",
            "category": [
                {
                    "coding": [
                        {
                            "system": "http://terminology.hl7.org/CodeSystem/observation-category",
                            "code": "vital-signs",
                            "display": "Vital Signs",
                        }
                    ]
                }
            ],
            "code": {
                "coding": [
                    {
                        "system": "http://loinc.org",
                        "code": loinc_code,
                        "display": loinc_display,
                    }
                ],
                "text": loinc_display,
            },
            "subject": patient_ref,
            "effectiveDateTime": effective_dt,
            "valueQuantity": {
                "value": round(float(merged_vitals[v_key]), 1),
                "unit": unit_label,
                "system": "http://unitsofmeasure.org",
                "code": ucum_code,
            },
        }
        entries.append(_make_entry(obs_resource))

    # Condition resource for latest ML screening
    if latest_pred:
        disease_name = str(latest_pred.get("Disease") or "Healthy").strip()
        risk_score = latest_pred.get("Risk Score")
        clinical_code = "resolved" if disease_name == "Healthy" else "active"
        cond_resource: dict[str, Any] = {
            "resourceType": "Condition",
            "id": f"cond-{patient_id}-latest",
            "clinicalStatus": {
                "coding": [
                    {
                        "system": "http://terminology.hl7.org/CodeSystem/condition-clinical",
                        "code": clinical_code,
                    }
                ]
            },
            "verificationStatus": {
                "coding": [
                    {
                        "system": "http://terminology.hl7.org/CodeSystem/condition-ver-status",
                        "code": "provisional",
                        "display": "Provisional AI Clinical Screening",
                    }
                ]
            },
            "code": {"text": disease_name},
            "subject": patient_ref,
            "recordedDate": effective_dt,
            "note": [
                {
                    "text": (
                        f"MediAI 13-feature Random Forest screening: {disease_name}"
                        + (f" (confidence score: {risk_score}%)" if risk_score is not None else "")
                    )
                }
            ],
        }
        if risk_score is not None:
            try:
                cond_resource["extension"] = [
                    {
                        "url": "https://mediai.local/fhir/StructureDefinition/ml-confidence-score",
                        "valueDecimal": round(float(risk_score), 2),
                    }
                ]
            except (TypeError, ValueError):
                pass
        entries.append(_make_entry(cond_resource))

    # MedicationStatement resources for scanned / mentioned medications
    for idx, med in enumerate(scanned_meds or [], start=1):
        if isinstance(med, dict):
            med_name = str(med.get("name") or med.get("generic_salt") or "").strip()
            generic = str(med.get("generic_salt") or "").strip()
            dosage_txt = " ".join(
                p for p in [str(med.get("dosage_schedule") or "").strip(), str(med.get("food_instruction") or "").strip()] if p
            )
        else:
            med_name = str(med).strip()
            generic = ""
            dosage_txt = ""

        if not med_name:
            continue

        display_label = f"{med_name} ({generic})" if generic and generic.lower() != med_name.lower() else med_name
        med_resource: dict[str, Any] = {
            "resourceType": "MedicationStatement",
            "id": f"med-{patient_id}-{idx}",
            "status": "active",
            "medicationCodeableConcept": {"text": display_label},
            "subject": patient_ref,
            "effectiveDateTime": now_iso,
        }
        if dosage_txt:
            med_resource["dosage"] = [{"text": dosage_txt}]
        entries.append(_make_entry(med_resource))

    return {
        "resourceType": "Bundle",
        "id": f"mediai-bundle-{patient_id}-{uuid.uuid4().hex[:8]}",
        "type": "collection",
        "timestamp": now_iso,
        "entry": entries,
    }
