"""
Autonomous Clinical Agent Orchestrator & Confidence-Gated HITL Evaluator (v4.0).

Coordinates 4 internal clinical tools via Gemini function calling (with a
deterministic multi-step pipeline fallback when GEMINI_API_KEY is absent):
  1. tool_run_ml_risk_assessment(vitals_dict)
  2. tool_check_medication_safety(medicines_list, patient_context)
  3. tool_match_specialist_doctor(predicted_disease, city=None)
  4. tool_draft_sbar_brief(session_state)
"""

from __future__ import annotations

import json
import os
import re
from typing import Any, Callable

try:
    from google import genai
    from google.genai import types

    HAS_GENAI = True
except ImportError:
    genai = None
    types = None
    HAS_GENAI = False

from llm_assistant import (
    _check_local_medicine_interactions,
    _get_gemini_api_key,
    build_sbar_doctor_brief,
    get_specialist_for_disease,
    retrieve_clinical_context,
)
from utils import search_doctors

SPECIALIST_ALIASES = {
    "Endocrinologist": "General Physician",
    "Pulmonologist": "General Physician",
    "Gastroenterologist": "General Physician",
    "Nephrologist": "General Physician",
}

CRITICAL_CONFLICT_SYMPTOMS = {
    "Chest Pain",
    "Chest Tightness",
    "Chest Pressure",
    "Shortness of Breath",
    "Dysarthria",
    "Severe Headache",
    "Motor Weakness",
}

KNOWN_MEDICINE_KEYWORDS = (
    "ibuprofen",
    "metformin",
    "paracetamol",
    "acetaminophen",
    "aspirin",
    "atorvastatin",
    "amlodipine",
    "diclofenac",
    "naproxen",
    "prednisolone",
    "dexamethasone",
    "losartan",
    "glimepiride",
)

KNOWN_CITIES = (
    "Hyderabad",
    "Secunderabad",
    "Visakhapatnam",
    "Vijayawada",
    "Tirupati",
    "Guntur",
    "Kurnool",
    "Rajahmundry",
    "Kakinada",
    "Anantapur",
    "Ongole",
    "Vizianagaram",
)


def evaluate_clinical_confidence(
    ml_result: dict[str, Any],
    vitals: dict[str, Any] | None = None,
    extracted_symptoms: list[str] | None = None,
) -> tuple[bool, str | None]:
    """
    Deterministic confidence gate for Human-in-the-Loop (HITL) physician review.

    Flags a case whenever:
      - Top predicted class probability < 0.70 (70%), OR
      - Critical vitals / severe symptoms conflict with a 'Healthy' prediction.
    """
    prediction = str((ml_result or {}).get("prediction", "Healthy"))
    raw_prob = (ml_result or {}).get("probability")
    if raw_prob is None:
        raw_prob = float((ml_result or {}).get("risk_score", 0.0)) / 100.0
    prob = float(raw_prob)

    if prob < 0.70:
        return (
            True,
            f"Low AI model confidence ({round(prob * 100, 1)}% < 70% threshold) requires physician verification.",
        )

    if prediction == "Healthy":
        v = vitals or {}
        try:
            bp_sys = float(v.get("bp_sys", 120) or 120)
            bp_dia = float(v.get("bp_dia", 80) or 80)
            glucose = float(v.get("glucose", 95) or 95)
            chol = float(v.get("chol", 185) or 185)
        except (TypeError, ValueError):
            bp_sys, bp_dia, glucose, chol = 120.0, 80.0, 95.0, 185.0

        if bp_sys >= 140 or bp_dia >= 90 or glucose >= 126 or chol >= 240:
            return (
                True,
                f"Critical vital conflict (BP {int(bp_sys)}/{int(bp_dia)}, Glucose {int(glucose)}, Chol {int(chol)}) with 'Healthy' AI prediction.",
            )

        symptoms = set(extracted_symptoms or [])
        if symptoms & CRITICAL_CONFLICT_SYMPTOMS:
            return (
                True,
                f"Red-flag symptom conflict ({', '.join(sorted(symptoms & CRITICAL_CONFLICT_SYMPTOMS))}) with 'Healthy' AI prediction.",
            )

    return False, None


def _parse_inline_inputs(message: str, vitals: dict[str, Any] | None, medicines: list[Any] | None, city: str | None) -> tuple[dict[str, Any], list[str], str | None]:
    """Extract clinical numbers, medicines, and city mentioned in natural language."""
    text = message or ""
    low = text.lower()
    merged_vitals: dict[str, Any] = {
        "age": 40,
        "gender": "Male",
        "bmi": 24.5,
        "bp_sys": 120,
        "bp_dia": 80,
        "glucose": 98,
        "chol": 190,
        "smoking": "Never",
        "alcohol": "None",
        "activity": "Moderate",
        "diet": "Good",
        "sleep": 7.0,
        "family_history": "None",
    }
    if isinstance(vitals, dict):
        for k, val in vitals.items():
            if val is not None and val != "":
                merged_vitals[k] = val

    age_m = re.search(r"\b(?:age|aged)\s*[:=]?\s*(\d{1,3})\b", low)
    if age_m and (not vitals or "age" not in vitals):
        merged_vitals["age"] = int(age_m.group(1))

    bp_m = re.search(r"\b(\d{2,3})\s*/\s*(\d{2,3})\b", low)
    if bp_m and (not vitals or "bp_sys" not in vitals):
        merged_vitals["bp_sys"] = int(bp_m.group(1))
        merged_vitals["bp_dia"] = int(bp_m.group(2))

    gluc_m = re.search(r"(?:glucose|sugar|fbs)\s*[:=]?\s*(\d{2,3})", low)
    if gluc_m and (not vitals or "glucose" not in vitals):
        merged_vitals["glucose"] = int(gluc_m.group(1))

    chol_m = re.search(r"(?:cholesterol|chol)\s*[:=]?\s*(\d{2,3})", low)
    if chol_m and (not vitals or "chol" not in vitals):
        merged_vitals["chol"] = int(chol_m.group(1))

    med_list: list[str] = []
    for m in medicines or []:
        if isinstance(m, dict):
            n = str(m.get("name", "")).strip()
            if n:
                med_list.append(n)
        elif str(m).strip():
            med_list.append(str(m).strip())

    for kw in KNOWN_MEDICINE_KEYWORDS:
        if kw in low and not any(kw in existing.lower() for existing in med_list):
            med_list.append(kw.capitalize())

    chosen_city = city
    if not chosen_city:
        for c in KNOWN_CITIES:
            if c.lower() in low:
                chosen_city = c
                break

    return merged_vitals, med_list, chosen_city


class ClinicalOrchestrator:
    """Supervisor agent orchestrating ML + SHAP, Medication Safety, Doctor Match & SBAR."""

    def __init__(self, ml_runner: Callable[[dict[str, Any]], dict[str, Any]]):
        self._ml_runner = ml_runner

    def tool_run_ml_risk_assessment(self, vitals_dict: dict[str, Any]) -> dict[str, Any]:
        """Run the 13-feature Random Forest clinical model and compute top 4 SHAP drivers."""
        res = self._ml_runner(vitals_dict)
        return {
            "prediction": res["prediction"],
            "probability": res["probability"],
            "risk_score": res["risk_score"],
            "class_probabilities": res["class_probabilities"],
            "recommended_specialist": res["recommended_specialist"],
            "key_risk_drivers": res["key_risk_drivers"],
        }

    def tool_check_medication_safety(
        self,
        medicines_list: list[Any],
        patient_context: dict[str, Any],
        language: str = "en",
    ) -> dict[str, Any]:
        """Check medicine list for drug-condition or duplicate-NSAID interactions."""
        normalized_meds = []
        for item in medicines_list or []:
            if isinstance(item, dict):
                normalized_meds.append(item)
            else:
                normalized_meds.append({"name": str(item), "generic_salt": str(item)})
        warnings = _check_local_medicine_interactions(normalized_meds, patient_context, language)
        return {
            "medicines_checked": [m.get("name", "") for m in normalized_meds],
            "interaction_warnings": warnings,
        }

    def tool_match_specialist_doctor(
        self, predicted_disease: str, city: str | None = None
    ) -> dict[str, Any]:
        """Query top-rated specialist doctors from doctor_dataset.csv."""
        spec = get_specialist_for_disease(predicted_disease)
        search_spec = SPECIALIST_ALIASES.get(spec, spec)
        doctors = search_doctors(city=city, specialization=search_spec)
        if not doctors and city:
            doctors = search_doctors(city=None, specialization=search_spec)
        doctors.sort(
            key=lambda d: (
                float(d.get("Rating", 0) or 0),
                int(d.get("Doctor Experience (Years)", 0) or 0),
            ),
            reverse=True,
        )
        return {
            "recommended_specialist": spec,
            "directory_specialization": search_spec,
            "matched_doctors": doctors[:3],
        }

    def tool_draft_sbar_brief(
        self,
        session_state: dict[str, Any],
        patient_profile: dict[str, Any] | None = None,
        trend_alerts: dict[str, Any] | None = None,
        care_plan: dict[str, Any] | None = None,
        language: str = "en",
    ) -> dict[str, Any]:
        """Synthesize the 4-part SBAR clinical handoff note."""
        return build_sbar_doctor_brief(
            session_state,
            patient_profile=patient_profile,
            trend_alerts=trend_alerts,
            care_plan=care_plan,
            language=language,
        )

    def _try_gemini_tool_plan(
        self,
        message: str,
        merged_vitals: dict[str, Any],
        med_list: list[str],
        city: str | None,
        session_state: dict[str, Any],
        patient_profile: dict[str, Any] | None,
        trend_alerts: dict[str, Any] | None,
        care_plan: dict[str, Any] | None,
        language: str,
    ) -> dict[str, Any] | None:
        """Attempt autonomous Gemini function calling across the 4 clinical tools."""
        api_key = _get_gemini_api_key()
        if not api_key or not HAS_GENAI:
            return None

        model_name = os.environ.get("GEMINI_MODEL", "gemini-2.5-flash")
        state_box: dict[str, Any] = {
            "ml_result": None,
            "med_safety": None,
            "doctor_match": None,
            "sbar": None,
            "agent_steps": [],
        }

        def _t_ml(age: int = 40, bp_sys: int = 120, bp_dia: int = 80, glucose: int = 98, chol: int = 190) -> dict[str, Any]:
            """Run 13-feature Random Forest risk prediction and SHAP explanation."""
            v = dict(merged_vitals)
            v.update({"age": age, "bp_sys": bp_sys, "bp_dia": bp_dia, "glucose": glucose, "chol": chol})
            res = self.tool_run_ml_risk_assessment(v)
            state_box["ml_result"] = res
            state_box["agent_steps"].append({
                "step": len(state_box["agent_steps"]) + 1,
                "tool": "tool_run_ml_risk_assessment",
                "label": "ML + SHAP",
                "reason": "Evaluate 13-feature clinical risk and top SHAP drivers.",
                "summary": f"Predicted {res['prediction']} ({res['risk_score']}% confidence).",
            })
            return res

        def _t_med(medicines: list[str]) -> dict[str, Any]:
            """Check medication safety against patient conditions and vitals."""
            pred = (state_box["ml_result"] or {}).get("prediction") or session_state.get("latest_ml", {}).get("label", "Healthy")
            pctx = {
                "latest_prediction": pred,
                "medical_history": (patient_profile or {}).get("Medical History", ""),
                "vitals": merged_vitals,
            }
            res = self.tool_check_medication_safety(medicines, pctx, language=language)
            state_box["med_safety"] = res
            state_box["agent_steps"].append({
                "step": len(state_box["agent_steps"]) + 1,
                "tool": "tool_check_medication_safety",
                "label": "Safety Check",
                "reason": "Cross-check medications against predicted condition and vitals.",
                "summary": f"Checked {len(res['medicines_checked'])} medicine(s); {len(res['interaction_warnings'])} warning(s).",
            })
            return res

        def _t_doc(predicted_disease: str, preferred_city: str = "") -> dict[str, Any]:
            """Match top-rated specialists from doctor_dataset.csv."""
            res = self.tool_match_specialist_doctor(predicted_disease, city=preferred_city or city)
            state_box["doctor_match"] = res
            state_box["agent_steps"].append({
                "step": len(state_box["agent_steps"]) + 1,
                "tool": "tool_match_specialist_doctor",
                "label": "Specialist Match",
                "reason": f"Find top-rated specialists for {predicted_disease}.",
                "summary": f"Recommended {res['recommended_specialist']} ({len(res['matched_doctors'])} top matches).",
            })
            return {"recommended_specialist": res["recommended_specialist"], "count": len(res["matched_doctors"])}

        def _t_sbar() -> dict[str, Any]:
            """Draft 4-part SBAR clinical handoff note."""
            updated_state = dict(session_state)
            if state_box["ml_result"]:
                updated_state["latest_ml"] = {
                    "label": state_box["ml_result"]["prediction"],
                    "score": state_box["ml_result"]["risk_score"],
                }
                updated_state["key_risk_drivers"] = state_box["ml_result"]["key_risk_drivers"]
                updated_state["recommended_specialist"] = state_box["ml_result"]["recommended_specialist"]
            if med_list:
                updated_state["scanned_medicines"] = [{"name": m, "generic_salt": m, "food_instruction": "As directed"} for m in med_list]
            if state_box["med_safety"]:
                updated_state["medicine_warnings"] = state_box["med_safety"]["interaction_warnings"]
            sbar = self.tool_draft_sbar_brief(
                updated_state,
                patient_profile=patient_profile,
                trend_alerts=trend_alerts,
                care_plan=care_plan,
                language=language,
            )
            state_box["sbar"] = sbar
            state_box["agent_steps"].append({
                "step": len(state_box["agent_steps"]) + 1,
                "tool": "tool_draft_sbar_brief",
                "label": "SBAR Draft",
                "reason": "Synthesize structured 4-part SBAR doctor handoff sheet.",
                "summary": "SBAR brief drafted with 3 tailored doctor questions.",
            })
            return {"status": "SBAR drafted"}

        tool_map = {
            "_t_ml": _t_ml,
            "_t_med": _t_med,
            "_t_doc": _t_doc,
            "_t_sbar": _t_sbar,
        }

        try:
            client = genai.Client(api_key=api_key)
            contents: list[Any] = [
                (
                    "You are MediAI's Supervisor Clinical Agent. Call the available tools in logical sequence "
                    "to evaluate the patient's risk, check any listed medicines, match a specialist doctor, "
                    "and draft an SBAR brief, then provide a concise plain-language summary.\n"
                    f"Patient Query: {message}\n"
                    f"Vitals: {json.dumps(merged_vitals)}\n"
                    f"Medicines: {json.dumps(med_list)}\n"
                    f"City: {city or 'Any'}\n"
                    f"Language: {'Telugu (తెలుగు)' if language == 'te' else 'English'}"
                )
            ]
            config = types.GenerateContentConfig(
                tools=[_t_ml, _t_med, _t_doc, _t_sbar],
                automatic_function_calling=types.AutomaticFunctionCallingConfig(disable=True),
                temperature=0.1,
            )

            final_text = ""
            for _ in range(6):
                resp = client.models.generate_content(
                    model=model_name,
                    contents=contents,
                    config=config,
                )
                fcalls = getattr(resp, "function_calls", None) or []
                if not fcalls:
                    final_text = getattr(resp, "text", "") or ""
                    break

                contents.append(resp.candidates[0].content)
                tool_parts = []
                for fc in fcalls:
                    fn = tool_map.get(fc.name)
                    args = dict(fc.args or {})
                    out = fn(**args) if fn else {"error": "Unknown tool"}
                    tool_parts.append(
                        types.Part.from_function_response(name=fc.name, response={"result": out})
                    )
                contents.append(types.Content(role="user", parts=tool_parts))

            if state_box["ml_result"] is None or state_box["sbar"] is None:
                return None

            state_box["final_summary"] = final_text
            state_box["source"] = "gemini_agent_orchestrator"
            return state_box
        except Exception:
            return None

    def consult(
        self,
        message: str,
        vitals: dict[str, Any] | None = None,
        medicines: list[Any] | None = None,
        city: str | None = None,
        session_state: dict[str, Any] | None = None,
        patient_profile: dict[str, Any] | None = None,
        trend_alerts: dict[str, Any] | None = None,
        care_plan: dict[str, Any] | None = None,
        language: str = "en",
    ) -> dict[str, Any]:
        """Execute autonomous multi-tool clinical consultation with confidence gating."""
        lang = "te" if str(language).lower().startswith("te") else "en"
        base_state = dict(session_state or {})
        merged_vitals, med_list, chosen_city = _parse_inline_inputs(message, vitals, medicines, city)
        retrieved = retrieve_clinical_context(message)
        extracted_symptoms = retrieved.get("extracted_symptoms") or list(base_state.get("extracted_symptoms") or [])

        gemini_res = self._try_gemini_tool_plan(
            message,
            merged_vitals,
            med_list,
            chosen_city,
            base_state,
            patient_profile,
            trend_alerts,
            care_plan,
            lang,
        )

        if gemini_res is not None:
            ml_result = gemini_res["ml_result"]
            med_safety = gemini_res["med_safety"] or {"medicines_checked": [], "interaction_warnings": []}
            doctor_match = gemini_res["doctor_match"] or self.tool_match_specialist_doctor(ml_result["prediction"], chosen_city)
            sbar = gemini_res["sbar"]
            agent_steps = gemini_res["agent_steps"]
            summary = gemini_res.get("final_summary") or ""
            source = gemini_res["source"]
        else:
            agent_steps = []

            # Step 1: ML + SHAP Risk Assessment
            ml_result = self.tool_run_ml_risk_assessment(merged_vitals)
            agent_steps.append({
                "step": 1,
                "tool": "tool_run_ml_risk_assessment",
                "label": "ML + SHAP",
                "reason": "Evaluate 13-feature clinical risk and top SHAP contributors.",
                "summary": f"Predicted {ml_result['prediction']} ({ml_result['risk_score']}% confidence).",
            })

            # Step 2: Medication Safety Check (if medicines provided or previously scanned)
            meds_to_check = med_list or [m.get("name") for m in base_state.get("scanned_medicines", []) if m.get("name")]
            med_safety = {"medicines_checked": [], "interaction_warnings": []}
            if meds_to_check:
                pctx = {
                    "latest_prediction": ml_result["prediction"],
                    "medical_history": (patient_profile or {}).get("Medical History", ""),
                    "vitals": merged_vitals,
                }
                med_safety = self.tool_check_medication_safety(meds_to_check, pctx, language=lang)
                agent_steps.append({
                    "step": len(agent_steps) + 1,
                    "tool": "tool_check_medication_safety",
                    "label": "Safety Check",
                    "reason": "Cross-check medicines against predicted risk and health history.",
                    "summary": (
                        f"Checked {', '.join(med_safety['medicines_checked'])}; "
                        f"{len(med_safety['interaction_warnings'])} safety alert(s)."
                    ),
                })

            # Step 3: Specialist Doctor Matching
            doctor_match = self.tool_match_specialist_doctor(ml_result["prediction"], city=chosen_city)
            agent_steps.append({
                "step": len(agent_steps) + 1,
                "tool": "tool_match_specialist_doctor",
                "label": "Specialist Match",
                "reason": f"Find highest-rated specialists for {ml_result['prediction']}.",
                "summary": f"Matched {doctor_match['recommended_specialist']} ({len(doctor_match['matched_doctors'])} top doctor(s)).",
            })

            # Step 4: Draft SBAR Clinical Brief
            updated_state = dict(base_state)
            updated_state["extracted_symptoms"] = extracted_symptoms
            updated_state["latest_ml"] = {"label": ml_result["prediction"], "score": ml_result["risk_score"]}
            updated_state["vitals"] = {
                "bpm": (base_state.get("vitals") or {}).get("bpm", 74),
                "spo2": (base_state.get("vitals") or {}).get("spo2", 98),
                "bp": f"{int(merged_vitals['bp_sys'])}/{int(merged_vitals['bp_dia'])}",
                "glucose": int(merged_vitals["glucose"]),
            }
            updated_state["key_risk_drivers"] = ml_result["key_risk_drivers"]
            updated_state["recommended_specialist"] = doctor_match["recommended_specialist"]
            if meds_to_check:
                updated_state["scanned_medicines"] = [
                    {"name": m, "generic_salt": m, "food_instruction": "As directed"}
                    for m in meds_to_check
                ]
            if med_safety["interaction_warnings"]:
                updated_state["medicine_warnings"] = med_safety["interaction_warnings"]

            sbar = self.tool_draft_sbar_brief(
                updated_state,
                patient_profile=patient_profile,
                trend_alerts=trend_alerts,
                care_plan=care_plan,
                language=lang,
            )
            agent_steps.append({
                "step": len(agent_steps) + 1,
                "tool": "tool_draft_sbar_brief",
                "label": "SBAR Draft",
                "reason": "Synthesize 4-part SBAR clinical handoff note and doctor questions.",
                "summary": "SBAR Doctor Visit Brief drafted cleanly.",
            })

            source = "clinical_orchestrator_fallback"
            summary = (
                f"మల్టీ-స్టెప్ క్లినికల్ ఏజెంట్ విశ్లేషణ పూర్తయింది: {ml_result['prediction']} ({ml_result['risk_score']}%). "
                f"సూచించిన వైద్యులు: {doctor_match['recommended_specialist']}."
                if lang == "te"
                else (
                    f"Multi-step clinical assessment complete: {ml_result['prediction']} "
                    f"({ml_result['risk_score']}% confidence). "
                    f"Recommended specialist: {doctor_match['recommended_specialist']}."
                )
            )

        needs_review, flag_reason = evaluate_clinical_confidence(
            ml_result, vitals=merged_vitals, extracted_symptoms=extracted_symptoms
        )

        return {
            "summary": summary,
            "prediction": ml_result["prediction"],
            "probability": ml_result["probability"],
            "risk_score": ml_result["risk_score"],
            "class_probabilities": ml_result["class_probabilities"],
            "key_risk_drivers": ml_result["key_risk_drivers"],
            "recommended_specialist": doctor_match["recommended_specialist"],
            "matched_doctors": doctor_match["matched_doctors"],
            "medicines_checked": med_safety["medicines_checked"],
            "medication_warnings": med_safety["interaction_warnings"],
            "sbar": sbar,
            "agent_steps": agent_steps,
            "needs_physician_review": needs_review,
            "flag_reason": flag_reason,
            "extracted_symptoms": extracted_symptoms,
            "vitals_used": merged_vitals,
            "source": source,
        }
