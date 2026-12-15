"""
MediAI LLM + RAG Healthcare Assistant.

Combines local clinical guideline retrieval (data/medical_guidelines.json)
with Gemini structured JSON generation (google-genai) and strict schema
validation, plus a resilient local guideline-based fallback when the API key
is missing, rate-limited, or unavailable.
"""

from __future__ import annotations

import json
import os
import re
from typing import Any

try:
    from dotenv import load_dotenv

    load_dotenv()
except ImportError:
    pass

try:
    from google import genai
    from google.genai import types

    HAS_GENAI = True
except ImportError:
    genai = None
    types = None
    HAS_GENAI = False

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
GUIDELINES_PATH = os.path.join(BASE_DIR, "data", "medical_guidelines.json")

VALID_URGENCY_LEVELS = {"Low", "Moderate", "High", "Emergency"}

REQUIRED_RESPONSE_KEYS = (
    "analysis_text",
    "extracted_symptoms",
    "urgency_level",
    "recommended_specialist",
    "disclaimer",
)

_GUIDELINES_CACHE: dict[str, Any] | None = None


def load_guidelines(force_reload: bool = False) -> dict[str, Any]:
    """Load curated clinical guidelines from data/medical_guidelines.json."""
    global _GUIDELINES_CACHE
    if _GUIDELINES_CACHE is not None and not force_reload:
        return _GUIDELINES_CACHE

    if not os.path.exists(GUIDELINES_PATH):
        _GUIDELINES_CACHE = {
            "standard_disclaimer": (
                "MediAI provides informational clinical decision support and does not "
                "replace a licensed physician's diagnosis or emergency care."
            ),
            "red_flag_indicators": [],
            "clusters": [],
            "disease_to_specialist": {},
        }
        return _GUIDELINES_CACHE

    with open(GUIDELINES_PATH, "r", encoding="utf-8") as fh:
        _GUIDELINES_CACHE = json.load(fh)
    return _GUIDELINES_CACHE


def get_specialist_for_disease(disease_label: str) -> str:
    """Map an ML prediction label to a recommended medical specialist."""
    guidelines = load_guidelines()
    mapping = guidelines.get("disease_to_specialist", {})
    if disease_label in mapping:
        return mapping[disease_label]
    return "General Physician"


def _normalize_text(text: str) -> str:
    return re.sub(r"\s+", " ", text.lower()).strip()


def _keyword_matches(normalized_text: str, tokens: set[str], keyword: str) -> bool:
    kw = keyword.lower().strip()
    if " " in kw:
        return kw in normalized_text
    return kw in tokens or re.search(rf"\b{re.escape(kw)}\b", normalized_text) is not None


def retrieve_clinical_context(user_message: str) -> dict[str, Any]:
    """Match user input tokens/phrases against medical_guidelines.json."""
    guidelines = load_guidelines()
    normalized = _normalize_text(user_message)
    tokens = set(re.findall(r"[a-z0-9]+", normalized))

    matched_red_flags: list[str] = []
    for rf in guidelines.get("red_flag_indicators", []):
        pattern = rf.get("pattern", "")
        if pattern and _keyword_matches(normalized, tokens, pattern):
            matched_red_flags.append(rf["alert"])

    scored_clusters: list[tuple[int, dict[str, Any], list[str]]] = []
    extracted_symptoms: list[str] = []
    seen_symptoms: set[str] = set()

    for cluster in guidelines.get("clusters", []):
        hits = 0
        cluster_symptoms: list[str] = []
        symptom_labels = cluster.get("symptom_labels", {})

        for kw in cluster.get("keywords", []):
            if _keyword_matches(normalized, tokens, kw):
                hits += 2 if " " in kw else 1
                label = symptom_labels.get(kw)
                if label and label not in seen_symptoms:
                    seen_symptoms.add(label)
                    extracted_symptoms.append(label)
                    cluster_symptoms.append(label)

        # Also inspect symptom_labels keys directly if not listed in keywords
        for kw, label in symptom_labels.items():
            if label not in seen_symptoms and _keyword_matches(normalized, tokens, kw):
                hits += 1
                seen_symptoms.add(label)
                extracted_symptoms.append(label)
                cluster_symptoms.append(label)

        if hits > 0:
            scored_clusters.append((hits, cluster, cluster_symptoms))

    scored_clusters.sort(key=lambda item: item[0], reverse=True)
    top_clusters = [item[1] for item in scored_clusters[:3]]

    # Deduplicate overlapping clinical synonyms
    if "Shortness of Breath" in extracted_symptoms and "Dyspnea" in extracted_symptoms:
        extracted_symptoms.remove("Dyspnea")
    if "Mild Fever" in extracted_symptoms and "Fever" in extracted_symptoms:
        extracted_symptoms.remove("Fever")
    if "Dry Cough" in extracted_symptoms and "Cough" in extracted_symptoms:
        extracted_symptoms.remove("Cough")
    if "Persistent Cough" in extracted_symptoms and "Cough" in extracted_symptoms:
        extracted_symptoms.remove("Cough")

    primary_cluster = top_clusters[0] if top_clusters else None
    recommended_specialist = (
        primary_cluster["recommended_specialist"] if primary_cluster else "General Physician"
    )
    urgency = primary_cluster["urgency_default"] if primary_cluster else "Low"

    if matched_red_flags:
        urgency = "Emergency"

    preventive_guidance: list[str] = []
    for cl in top_clusters:
        for tip in cl.get("preventive_guidance", []):
            if tip not in preventive_guidance:
                preventive_guidance.append(tip)

    context_snippets = [
        f"[{cl['title']}] {cl['clinical_context']}" for cl in top_clusters
    ]

    return {
        "top_clusters": top_clusters,
        "extracted_symptoms": extracted_symptoms,
        "red_flags": matched_red_flags,
        "recommended_specialist": recommended_specialist,
        "urgency_level": urgency,
        "preventive_guidance": preventive_guidance[:4],
        "context_text": "\n".join(context_snippets),
        "match_strength": scored_clusters[0][0] if scored_clusters else 0,
    }


def _strip_json_fences(raw_text: str) -> str:
    cleaned = raw_text.strip()
    if cleaned.startswith("```"):
        cleaned = re.sub(r"^```(?:json)?\s*", "", cleaned)
        cleaned = re.sub(r"\s*```$", "", cleaned)
    return cleaned.strip()


def validate_response_schema(
    payload: Any, default_disclaimer: str
) -> tuple[bool, dict[str, Any] | None]:
    """Validate that an LLM response contains all required keys with expected types."""
    if not isinstance(payload, dict):
        return False, None

    for key in REQUIRED_RESPONSE_KEYS:
        if key not in payload:
            return False, None

    analysis_text = payload.get("analysis_text")
    if not isinstance(analysis_text, str) or not analysis_text.strip():
        return False, None

    symptoms = payload.get("extracted_symptoms")
    if not isinstance(symptoms, list) or not all(isinstance(s, str) for s in symptoms):
        return False, None
    cleaned_symptoms = [s.strip() for s in symptoms if s.strip()][:8]

    urgency_raw = payload.get("urgency_level")
    if not isinstance(urgency_raw, str):
        return False, None
    urgency_norm = urgency_raw.strip().capitalize()
    if urgency_norm not in VALID_URGENCY_LEVELS:
        return False, None

    specialist = payload.get("recommended_specialist")
    if not isinstance(specialist, str) or not specialist.strip():
        return False, None

    disclaimer = payload.get("disclaimer")
    if not isinstance(disclaimer, str) or not disclaimer.strip():
        disclaimer = default_disclaimer

    return True, {
        "analysis_text": analysis_text.strip(),
        "extracted_symptoms": cleaned_symptoms,
        "urgency_level": urgency_norm,
        "recommended_specialist": specialist.strip(),
        "disclaimer": disclaimer.strip(),
    }


def _compute_diagnostic_insights(
    extracted_symptoms: list[str],
    urgency_level: str,
    retrieved: dict[str, Any],
    patient_context: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Build dynamic node weights for the AI Diagnostic Insights SVG network."""
    symptom_count = len(extracted_symptoms)
    symptom_weight = min(96, max(38, 35 + symptom_count * 16 + retrieved.get("match_strength", 0) * 5))

    has_context = bool(retrieved.get("top_clusters"))
    context_weight = 84 if has_context else 52
    if patient_context and patient_context.get("latest_prediction"):
        context_weight = min(96, context_weight + 10)

    urgency_score_map = {
        "Low": 34,
        "Moderate": 62,
        "High": 82,
        "Emergency": 95,
    }
    risk_score = urgency_score_map.get(urgency_level, 45)
    if patient_context and isinstance(patient_context.get("risk_score"), (int, float)):
        ml_score = float(patient_context["risk_score"])
        if patient_context.get("latest_prediction") not in (None, "Healthy"):
            risk_score = round((risk_score * 0.55) + (ml_score * 0.45))

    primary_title = (
        retrieved["top_clusters"][0]["title"]
        if retrieved.get("top_clusters")
        else "General Clinical Triage"
    )

    return {
        "symptom_pattern": {
            "label": ", ".join(extracted_symptoms[:3]) if extracted_symptoms else "General Query",
            "weight": int(symptom_weight),
        },
        "clinical_context": {
            "label": primary_title,
            "weight": int(context_weight),
        },
        "risk_assessment": {
            "label": f"{urgency_level} Priority",
            "urgency": urgency_level,
            "weight": int(risk_score),
        },
    }


def _call_gemini_structured(
    user_message: str,
    retrieved: dict[str, Any],
    patient_context: dict[str, Any] | None = None,
) -> dict[str, Any] | None:
    """Invoke Gemini via google-genai with strict JSON output and schema validation."""
    api_key = os.environ.get("GEMINI_API_KEY", "").strip()
    if not api_key or not HAS_GENAI:
        return None

    guidelines = load_guidelines()
    default_disclaimer = guidelines.get("standard_disclaimer", "")
    model_name = os.environ.get("GEMINI_MODEL", "gemini-2.5-flash")

    context_block = retrieved.get("context_text") or (
        "No specific cluster matched; apply general primary care clinical triage."
    )
    red_flag_block = (
        "\n".join(f"- {rf}" for rf in retrieved.get("red_flags", []))
        or "None automatically detected."
    )
    vitals_block = json.dumps(patient_context, default=str) if patient_context else "Guest Demo Session"

    system_instruction = (
        "You are MediAI, a clinical decision-support assistant. "
        "Provide clear, empathetic, evidence-aligned guidance grounded in the retrieved clinical guidelines. "
        "Never claim to issue a definitive medical diagnosis. "
        "Respond ONLY with a valid JSON object matching this exact schema:\n"
        "{\n"
        '  "analysis_text": "concise clinical evaluation and actionable next steps (2-4 sentences)",\n'
        '  "extracted_symptoms": ["Symptom 1", "Symptom 2"],\n'
        '  "urgency_level": "Low" | "Moderate" | "High" | "Emergency",\n'
        '  "recommended_specialist": "Cardiologist | General Physician | Endocrinologist | Pulmonologist | Neurologist | ENT Specialist | Orthopedic | Dermatologist",\n'
        '  "disclaimer": "concise medical disclaimer"\n'
        "}"
    )

    prompt = (
        f"Patient Message: {user_message}\n\n"
        f"Retrieved Clinical Guidelines:\n{context_block}\n\n"
        f"Detected Red-Flag Warnings:\n{red_flag_block}\n\n"
        f"Pre-extracted Symptom Candidates: {retrieved.get('extracted_symptoms', [])}\n"
        f"Patient / Session Context: {vitals_block}\n"
    )

    try:
        client = genai.Client(api_key=api_key)
        response = client.models.generate_content(
            model=model_name,
            contents=prompt,
            config=types.GenerateContentConfig(
                system_instruction=system_instruction,
                response_mime_type="application/json",
                temperature=0.2,
            ),
        )
        raw = getattr(response, "text", None)
        if not raw:
            return None

        parsed = json.loads(_strip_json_fences(raw))
        is_valid, cleaned = validate_response_schema(parsed, default_disclaimer)
        if not is_valid or cleaned is None:
            return None

        # Enforce safety floor if local red-flag indicators triggered
        if retrieved.get("red_flags") and cleaned["urgency_level"] in {"Low", "Moderate"}:
            cleaned["urgency_level"] = "Emergency"

        # Merge any locally extracted symptoms if Gemini returned empty list
        if not cleaned["extracted_symptoms"] and retrieved.get("extracted_symptoms"):
            cleaned["extracted_symptoms"] = retrieved["extracted_symptoms"]

        return cleaned
    except Exception:
        return None


def _build_fallback_response(
    user_message: str,
    retrieved: dict[str, Any],
    patient_context: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Deterministic clinical-guideline fallback so chat never breaks without an API key."""
    guidelines = load_guidelines()
    disclaimer = guidelines.get("standard_disclaimer", "")
    top_clusters = retrieved.get("top_clusters", [])
    symptoms = retrieved.get("extracted_symptoms", [])
    red_flags = retrieved.get("red_flags", [])
    specialist = retrieved.get("recommended_specialist", "General Physician")
    urgency = retrieved.get("urgency_level", "Low")
    guidance = retrieved.get("preventive_guidance", [])

    if red_flags:
        analysis_parts = [
            f"Urgent clinical alert: {red_flags[0]}",
            f"Based on your description, immediate evaluation by an emergency team or {specialist} is strongly advised.",
        ]
    elif top_clusters:
        primary = top_clusters[0]
        symptom_str = ", ".join(symptoms) if symptoms else "your reported concerns"
        analysis_parts = [
            f"Clinical Triage ({primary['title']}): Your input mentioning {symptom_str} aligns with {primary['title'].lower()}.",
            primary["clinical_context"],
        ]
        if guidance:
            analysis_parts.append(f"Recommended next steps: {guidance[0]}")
    else:
        analysis_parts = [
            "Thank you for sharing your symptoms with MediAI. To refine your clinical triage, please note symptom onset, duration, severity (1-10), and any recent vital sign changes such as temperature or blood pressure.",
            "A General Physician can perform an initial physical assessment and coordinate targeted lab work if needed.",
        ]
        if not symptoms and user_message.strip():
            symptoms = ["General Consultation"]

    if patient_context and patient_context.get("latest_prediction") and patient_context.get("latest_prediction") != "Healthy":
        analysis_parts.append(
            f"Context note: Your recent ML screening also flagged {patient_context['latest_prediction']} risk, which should be reviewed alongside these symptoms."
        )

    return {
        "analysis_text": " ".join(analysis_parts),
        "extracted_symptoms": symptoms,
        "urgency_level": urgency,
        "recommended_specialist": specialist,
        "disclaimer": disclaimer,
    }


FOLLOW_UP_BY_CLUSTER = {
    "cardiovascular": [
        "Does the chest discomfort worsen on exertion or radiate to your arm or jaw?",
        "What is your current resting heart rate and blood pressure?",
    ],
    "respiratory_pulmonary": [
        "How many days has the cough persisted, and is it dry or productive?",
        "Have you measured your oxygen saturation (SpO2) or temperature?",
    ],
    "endocrine_metabolic": [
        "Have you recorded any recent fasting or post-meal blood glucose readings?",
        "Are you experiencing unintended weight changes or blurred vision?",
    ],
    "general_viral_fever": [
        "When did the fever start, and what is your highest recorded temperature?",
        "Are you able to keep fluids down comfortably?",
    ],
    "hypertension_vascular": [
        "What were your last two resting blood pressure readings?",
        "Are you currently taking any antihypertensive medications?",
    ],
    "neurological": [
        "Did these neurological symptoms start suddenly or progress gradually?",
        "Are you experiencing any vision changes, weakness, or speech difficulty?",
    ],
    "prescription_review": [
        "Which exact medications and dosages are you taking daily?",
        "Have you started any new over-the-counter pain relievers or supplements?",
    ],
}


def _get_follow_up_questions(retrieved: dict[str, Any]) -> list[str]:
    top_clusters = retrieved.get("top_clusters", [])
    if top_clusters:
        cid = top_clusters[0].get("id", "")
        if cid in FOLLOW_UP_BY_CLUSTER:
            return FOLLOW_UP_BY_CLUSTER[cid]
    return [
        "How long have these symptoms been present, and are they worsening?",
        "Do you have any existing medical conditions or current medications?",
    ]


def analyze_symptoms(
    message: str, patient_context: dict[str, Any] | None = None
) -> dict[str, Any]:
    """Analyze a patient symptom message using RAG + Gemini (with resilient fallback)."""
    clean_message = (message or "").strip()
    retrieved = retrieve_clinical_context(clean_message)

    llm_result = _call_gemini_structured(clean_message, retrieved, patient_context)
    if llm_result is not None:
        result = llm_result
        source = "gemini"
    else:
        result = _build_fallback_response(clean_message, retrieved, patient_context)
        source = "clinical_guidelines_fallback"

    insights = _compute_diagnostic_insights(
        result["extracted_symptoms"],
        result["urgency_level"],
        retrieved,
        patient_context,
    )

    return {
        "analysis_text": result["analysis_text"],
        "extracted_symptoms": result["extracted_symptoms"],
        "urgency_level": result["urgency_level"],
        "recommended_specialist": result["recommended_specialist"],
        "disclaimer": result["disclaimer"],
        "preventive_guidance": retrieved.get("preventive_guidance", []),
        "red_flags": retrieved.get("red_flags", []),
        "follow_up_questions": _get_follow_up_questions(retrieved),
        "source": source,
        "diagnostic_insights": insights,
    }


SUPPORTED_REPORT_MIMES = {
    "image/jpeg",
    "image/png",
    "image/webp",
    "application/pdf",
}

REPORT_VITAL_KEYS = (
    "age",
    "gender",
    "bmi",
    "bp_sys",
    "bp_dia",
    "glucose",
    "chol",
    "smoking",
    "alcohol",
    "activity",
    "diet",
    "sleep",
    "family_history",
)

NUMERIC_VITAL_KEYS = {"age", "bmi", "bp_sys", "bp_dia", "glucose", "chol", "sleep"}

ALLOWED_CATEGORICAL_VALUES = {
    "gender": {"Male", "Female"},
    "smoking": {"Never", "Former", "Current"},
    "alcohol": {"None", "Moderate", "High"},
    "activity": {"Low", "Moderate", "High"},
    "diet": {"Good", "Poor"},
    "family_history": {
        "None",
        "Diabetes",
        "Hypertension",
        "HeartDisease",
        "Stroke",
        "KidneyDisease",
        "LiverDisease",
        "Asthma",
        "Multiple",
    },
}


def _empty_vitals_dict() -> dict[str, Any]:
    return {k: None for k in REPORT_VITAL_KEYS}


def _validate_lab_report_payload(payload: Any) -> dict[str, Any] | None:
    """Validate and normalize multimodal lab extraction JSON."""
    if not isinstance(payload, dict):
        return None

    raw_vitals = payload.get("extracted_vitals")
    if not isinstance(raw_vitals, dict):
        return None

    clean_vitals = _empty_vitals_dict()
    for key in REPORT_VITAL_KEYS:
        val = raw_vitals.get(key)
        if val is None or val == "":
            clean_vitals[key] = None
            continue

        if key in NUMERIC_VITAL_KEYS:
            try:
                num = float(val)
                clean_vitals[key] = int(num) if key in {"age", "bp_sys", "bp_dia", "glucose", "chol"} else round(num, 1)
            except (TypeError, ValueError):
                clean_vitals[key] = None
        else:
            sval = str(val).strip()
            allowed = ALLOWED_CATEGORICAL_VALUES.get(key, set())
            matched = next((opt for opt in allowed if opt.lower() == sval.lower()), None)
            clean_vitals[key] = matched

    raw_markers = payload.get("abnormal_markers", [])
    clean_markers: list[dict[str, str]] = []
    if isinstance(raw_markers, list):
        for item in raw_markers[:10]:
            if not isinstance(item, dict):
                continue
            marker = str(item.get("marker", "")).strip()
            value = str(item.get("value", "")).strip()
            ref_range = str(item.get("reference_range", "")).strip()
            summary = str(item.get("summary", "")).strip()
            if marker and value:
                clean_markers.append(
                    {
                        "marker": marker,
                        "value": value,
                        "reference_range": ref_range or "See lab reference",
                        "summary": summary or "Outside standard reference interval.",
                    }
                )

    return {
        "extracted_vitals": clean_vitals,
        "abnormal_markers": clean_markers,
    }


def extract_vitals_from_report(file_bytes: bytes, mime_type: str) -> dict[str, Any]:
    """Extract structured vitals and abnormal lab markers from an image or PDF lab report."""
    if not file_bytes:
        return {
            "error": "Uploaded lab report file is empty.",
            "status_code": 400,
            "extracted_vitals": _empty_vitals_dict(),
            "abnormal_markers": [],
        }

    norm_mime = (mime_type or "").lower().strip()
    if norm_mime == "image/jpg":
        norm_mime = "image/jpeg"

    if norm_mime not in SUPPORTED_REPORT_MIMES:
        return {
            "error": f"Unsupported file type: {mime_type}. Allowed types: PNG, JPG, WEBP, PDF.",
            "status_code": 400,
            "extracted_vitals": _empty_vitals_dict(),
            "abnormal_markers": [],
        }

    api_key = os.environ.get("GEMINI_API_KEY", "").strip()
    if not api_key or not HAS_GENAI:
        return {
            "error": (
                "Gemini Vision is unavailable because GEMINI_API_KEY is not configured. "
                "Please set GEMINI_API_KEY in .env or enter values manually."
            ),
            "status_code": 503,
            "extracted_vitals": _empty_vitals_dict(),
            "abnormal_markers": [],
        }

    model_name = os.environ.get("GEMINI_MODEL", "gemini-2.5-flash")

    prompt = (
        "You are a clinical OCR and lab report extraction assistant. "
        "Analyze the attached medical lab report (image or PDF) and extract patient vitals, "
        "demographics, lab markers, and any out-of-range/abnormal results.\n\n"
        "Respond ONLY with a valid JSON object matching this exact schema:\n"
        "{\n"
        '  "extracted_vitals": {\n'
        '    "age": number | null,\n'
        '    "gender": "Male" | "Female" | null,\n'
        '    "bmi": number | null,\n'
        '    "bp_sys": number | null,\n'
        '    "bp_dia": number | null,\n'
        '    "glucose": number | null,\n'
        '    "chol": number | null,\n'
        '    "smoking": "Never" | "Former" | "Current" | null,\n'
        '    "alcohol": "None" | "Moderate" | "High" | null,\n'
        '    "activity": "Low" | "Moderate" | "High" | null,\n'
        '    "diet": "Good" | "Poor" | null,\n'
        '    "sleep": number | null,\n'
        '    "family_history": "None" | "Diabetes" | "Hypertension" | "HeartDisease" | "Stroke" | "KidneyDisease" | "LiverDisease" | "Asthma" | "Multiple" | null\n'
        "  },\n"
        '  "abnormal_markers": [\n'
        '    {\n'
        '      "marker": "Lab test name",\n'
        '      "value": "Measured value with unit",\n'
        '      "reference_range": "Standard reference range",\n'
        '      "summary": "Plain-language explanation of why it is flagged"\n'
        "    }\n"
        "  ]\n"
        "}\n"
        "Rules: Use null for any field not clearly shown in the report. "
        "Convert fasting glucose and total cholesterol to mg/dL if shown in mmol/L."
    )

    try:
        client = genai.Client(api_key=api_key)
        doc_part = types.Part.from_bytes(data=file_bytes, mime_type=norm_mime)
        response = client.models.generate_content(
            model=model_name,
            contents=[doc_part, prompt],
            config=types.GenerateContentConfig(
                response_mime_type="application/json",
                temperature=0.1,
            ),
        )
        raw = getattr(response, "text", None)
        if not raw:
            raise ValueError("Empty response from Gemini Vision")

        parsed = json.loads(_strip_json_fences(raw))
        cleaned = _validate_lab_report_payload(parsed)
        if cleaned is None:
            raise ValueError("Extracted JSON failed schema validation")

        return cleaned
    except Exception as exc:
        return {
            "error": f"Unable to parse lab report via Gemini Vision: {str(exc)}",
            "status_code": 422,
            "extracted_vitals": _empty_vitals_dict(),
            "abnormal_markers": [],
        }
