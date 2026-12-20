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


def _get_gemini_api_key() -> str:
    """Return configured GEMINI_API_KEY, ignoring unedited placeholder strings."""
    raw = (os.environ.get("GEMINI_API_KEY") or "").strip()
    low = raw.lower()
    if not raw or low.startswith(("your-", "replace-with-")):
        return ""
    return raw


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


TELUGU_SYMPTOM_HINTS = {
    "ఛాతి": "chest pain",
    "గుండె": "heart palpitations",
    "షుగర్": "blood sugar diabetes",
    "మధుమేహం": "diabetes",
    "దాహం": "excessive thirst",
    "బీపీ": "high bp blood pressure",
    "తలతిరుగుడు": "dizziness",
    "తలనొప్పి": "headache",
    "దగ్గు": "cough",
    "ఆయాసం": "shortness of breath",
    "శ్వాస": "shortness of breath",
    "జ్వరం": "mild fever",
    "నీరసం": "fatigue",
    "అలసట": "fatigue",
    "కడుపు": "abdominal pain",
    "వాంతి": "vomiting",
}


def retrieve_clinical_context(user_message: str) -> dict[str, Any]:
    """Match user input tokens/phrases against medical_guidelines.json."""
    guidelines = load_guidelines()
    augmented = user_message
    for te_kw, en_hint in TELUGU_SYMPTOM_HINTS.items():
        if te_kw in user_message:
            augmented += " " + en_hint
    normalized = _normalize_text(augmented)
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
    language: str = "en",
    triage_stage: int = 1,
    triage_context: dict[str, Any] | None = None,
) -> dict[str, Any] | None:
    """Invoke Gemini via google-genai with stage-aware doctor triage framing."""
    api_key = _get_gemini_api_key()
    if not api_key or not HAS_GENAI:
        return None

    guidelines = load_guidelines()
    default_disclaimer = TE_DISCLAIMER if language == "te" else guidelines.get("standard_disclaimer", "")
    model_name = os.environ.get("GEMINI_MODEL", "gemini-2.5-flash")

    context_block = retrieved.get("context_text") or (
        "No specific cluster matched; apply general primary care clinical triage."
    )
    red_flag_block = (
        "\n".join(f"- {rf}" for rf in retrieved.get("red_flags", []))
        or "None automatically detected."
    )
    vitals_block = json.dumps(patient_context, default=str) if patient_context else "Guest Demo Session"
    triage_block = json.dumps(triage_context or {}, ensure_ascii=False)

    lang_instruction = (
        "Respond with simple, warm, easy-to-understand Telugu (తెలుగు) for 'analysis_text' and 'disclaimer', while keeping 'urgency_level' and 'recommended_specialist' in English."
        if language == "te"
        else "Respond in clear, warm, everyday English suitable for patients and elders."
    )

    if triage_stage == 1:
        stage_instruction = (
            "TRIAGE STAGE 1 OF 3: Act like a warm family doctor. Do NOT jump to a final diagnosis yet. "
            "Acknowledge the patient's main symptom briefly (1 sentence) and ask 1-2 short, gentle clarifying questions "
            "about how long it has been going on (onset/duration) and how severe it feels."
        )
    elif triage_stage == 2:
        stage_instruction = (
            "TRIAGE STAGE 2 OF 3: Acknowledge what the patient just told you, then ask 1-2 short clarifying questions "
            "about any associated symptoms (e.g., fever, dizziness, breathing) and existing conditions or regular medicines "
            "(like Diabetes/Sugar or High BP) before giving your final summary."
        )
    else:
        stage_instruction = (
            "TRIAGE STAGE 3 OF 3 (FINAL SUMMARY): Synthesize all gathered clinical details into a clear structured summary covering: "
            "1) Most likely possible causes (ranked), 2) Key warning signs to watch for, 3) Safe home care steps, and "
            "4) Recommended specialist and next step."
        )

    system_instruction = (
        "You are MediAI, a caring clinical triage doctor assistant. "
        f"{stage_instruction} {lang_instruction} "
        "Never claim to issue a definitive medical diagnosis. "
        "Respond ONLY with a valid JSON object matching this exact schema:\n"
        "{\n"
        '  "analysis_text": "clear empathetic doctor message (2-4 sentences)",\n'
        '  "extracted_symptoms": ["Symptom 1", "Symptom 2"],\n'
        '  "urgency_level": "Low" | "Moderate" | "High" | "Emergency",\n'
        '  "recommended_specialist": "Cardiologist | General Physician | Endocrinologist | Pulmonologist | Neurologist | ENT Specialist | Orthopedic | Dermatologist",\n'
        '  "disclaimer": "concise medical disclaimer"\n'
        "}"
    )

    prompt = (
        f"Current Triage Stage: {triage_stage}/3\n"
        f"Collected Triage Details: {triage_block}\n"
        f"Latest Patient Message: {user_message}\n\n"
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


SPECIALIST_TE = {
    "Cardiologist": "హృదయ వైద్య నిపుణులు (Cardiologist)",
    "General Physician": "జనరల్ ఫిజీషియన్ (General Physician)",
    "Endocrinologist": "మధుమేహ & హార్మోన్ వైద్యులు (Endocrinologist)",
    "Pulmonologist": "శ్వాసకోశ వైద్య నిపుణులు (Pulmonologist)",
    "Neurologist": "నరాల వైద్య నిపుణులు (Neurologist)",
    "ENT Specialist": "చెవి, ముక్కు, గొంతు వైద్యులు (ENT Specialist)",
    "Orthopedic": "ఎముకల వైద్య నిపుణులు (Orthopedic)",
    "Dermatologist": "చర్మ వైద్య నిపుణులు (Dermatologist)",
}

TE_DISCLAIMER = (
    "MediAI ప్రాథమిక ఆరోగ్య సమాచారం మాత్రమే అందిస్తుంది. ఇది వైద్యుల నిర్ధారణకు లేదా అత్యవసర చికిత్సకు ప్రత్యామ్నాయం కాదు."
)


def detect_emergency_red_flags(
    message: str,
    extracted_symptoms: list[str] | None = None,
    vitals: dict[str, Any] | None = None,
    language: str = "en",
) -> dict[str, Any] | None:
    """Deterministic pre-LLM emergency detector for critical clinical red flags."""
    text = (message or "").lower()
    lang = "te" if str(language).lower().startswith("te") else "en"
    symptoms = list(extracted_symptoms or [])

    trigger_reason = None
    specialist = "General Physician"

    has_chest_pain = any(
        kw in text for kw in ("chest pain", "chest pressure", "chest tightness", "ఛాతి నొప్పి")
    )
    has_cardiac_partner = any(
        kw in text
        for kw in (
            "sweat",
            "sweating",
            "perspiration",
            "shortness of breath",
            "breathless",
            "difficulty breathing",
            "arm pain",
            "left arm",
            "jaw pain",
            "చెమట",
            "ఆయాసం",
            "శ్వాస",
        )
    )

    if (has_chest_pain and has_cardiac_partner) or any(
        kw in text for kw in ("crushing chest", "crushing pain", "heart attack")
    ):
        trigger_reason = "Possible acute cardiac emergency (chest discomfort with sweating/shortness of breath/radiating pain)."
        specialist = "Cardiologist"

    elif any(
        kw in text
        for kw in (
            "slurred speech",
            "facial drooping",
            "sudden weakness",
            "one side weakness",
            "paralysis",
            "loss of consciousness",
            "unresponsive",
            "seizure",
        )
    ):
        trigger_reason = "Sudden neurological warning sign (possible stroke or acute neurological event)."
        specialist = "Neurologist"

    elif any(
        kw in text
        for kw in ("coughing blood", "coughing up blood", "hemoptysis", "blue lips", "cannot breathe")
    ):
        trigger_reason = "Critical airway or pulmonary red flag (coughing blood or severe breathing distress)."
        specialist = "Pulmonologist"

    # Check numeric vitals from session or message text
    bp_sys = None
    bp_dia = None
    glucose = None
    if isinstance(vitals, dict):
        bp_sys = vitals.get("bp_sys")
        bp_dia = vitals.get("bp_dia")
        glucose = vitals.get("glucose")

    bp_match = re.search(r"\b(\d{3})\s*/\s*(\d{2,3})\b", text)
    if bp_match:
        bp_sys = int(bp_match.group(1))
        bp_dia = int(bp_match.group(2))

    gluc_match = re.search(r"(?:glucose|sugar|షుగర్)\D{0,15}(\d{2,3})", text)
    if gluc_match:
        glucose = int(gluc_match.group(1))

    if trigger_reason is None and bp_sys is not None and bp_dia is not None:
        try:
            if float(bp_sys) >= 180 or float(bp_dia) >= 120:
                trigger_reason = f"Hypertensive crisis blood pressure ({int(float(bp_sys))}/{int(float(bp_dia))} mmHg >= 180/120)."
                specialist = "Cardiologist"
        except (TypeError, ValueError):
            pass

    if trigger_reason is None and glucose is not None:
        try:
            gval = float(glucose)
            if gval >= 300 or (0 < gval < 55):
                trigger_reason = f"Critical blood sugar level ({int(gval)} mg/dL)."
                specialist = "Endocrinologist"
        except (TypeError, ValueError):
            pass

    if trigger_reason is None:
        return None

    if lang == "te":
        urgent_msg = (
            "అత్యవసర వైద్య హెచ్చరిక: మీరు తెలిపిన లక్షణాలు లేదా విలువలు ప్రాణాపాయ స్థితిని సూచించవచ్చు. "
            "దయచేసి ఆలస్యం చేయకుండా వెంటనే 108 అంబులెన్స్‌కు కాల్ చేయండి లేదా సమీపంలోని అత్యవసర ఆసుపత్రికి వెళ్ళండి."
        )
        disclaimer = TE_DISCLAIMER
    else:
        urgent_msg = (
            f"CRITICAL EMERGENCY ALERT: {trigger_reason} "
            "Please do not wait — call 108 emergency services immediately or go to the nearest hospital emergency room."
        )
        disclaimer = load_guidelines().get("standard_disclaimer", "")

    return {
        "emergency": True,
        "urgency": "CRITICAL",
        "urgency_level": "Emergency",
        "message": urgent_msg,
        "analysis_text": urgent_msg,
        "helpline": "108",
        "recommended_specialist": specialist,
        "extracted_symptoms": symptoms,
        "red_flags": [trigger_reason],
        "preventive_guidance": [],
        "follow_up_questions": [],
        "quick_replies": [],
        "structured_impression": None,
        "triage_stage": 3,
        "disclaimer": disclaimer,
        "source": "deterministic_red_flag",
    }


def update_triage_context(
    message: str,
    retrieved: dict[str, Any],
    existing_context: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Extract and accumulate onset, severity, associated symptoms, and medical history."""
    ctx = dict(existing_context or {})
    text = (message or "").strip()
    low = text.lower()

    if not ctx.get("initial_complaint") and text:
        ctx["initial_complaint"] = text[:180]

    # Onset / duration detection
    duration_patterns = [
        r"\b(started today|today|since morning|few hours|hours)\b",
        r"\b(\d+\s*[-–to]*\s*\d*\s*(?:day|days|week|weeks|month|months|hr|hrs|hour|hours))\b",
        r"\b(yesterday|over 1 week|for over 1 week)\b",
        r"(ఈరోజే|నేడే|రోజులు|వారం|వారానికి పైగా)",
    ]
    for pat in duration_patterns:
        m = re.search(pat, low)
        if m:
            ctx["onset_duration"] = m.group(0)
            break

    # Severity detection
    for sev_kw, sev_label in (
        ("severe", "Severe"),
        ("intense", "Severe"),
        ("unbearable", "Severe"),
        ("తీవ్రంగా", "Severe"),
        ("moderate", "Moderate"),
        ("మధ్యస్థం", "Moderate"),
        ("mild", "Mild"),
        ("slight", "Mild"),
        ("కొద్దిగా", "Mild"),
    ):
        if sev_kw in low:
            ctx["severity"] = sev_label
            break

    # Associated symptoms accumulation
    assoc = list(ctx.get("associated_symptoms", []))
    for sym in retrieved.get("extracted_symptoms", []):
        if sym not in assoc:
            assoc.append(sym)
    ctx["associated_symptoms"] = assoc[:8]

    # Existing conditions detection
    cond_matches = []
    for cond_kw, cond_label in (
        ("diabetes", "Diabetes"),
        ("sugar", "Diabetes"),
        ("షుగర్", "Diabetes"),
        ("high bp", "Hypertension"),
        ("hypertension", "Hypertension"),
        ("బీపీ", "Hypertension"),
        ("asthma", "Asthma"),
        ("ఆస్తమా", "Asthma"),
        ("heart", "Heart Condition"),
        ("regular medicines", "On Regular Medication"),
        ("no existing", "None reported"),
        ("no other", "None reported"),
        ("ఏమీ లేదు", "None reported"),
    ):
        if cond_kw in low and cond_label not in cond_matches:
            cond_matches.append(cond_label)
    if cond_matches:
        existing = list(ctx.get("existing_conditions", []))
        for c in cond_matches:
            if c not in existing:
                existing.append(c)
        ctx["existing_conditions"] = existing[:5]

    return ctx


def _quick_replies_for_stage(stage: int, language: str) -> list[str]:
    if language == "te":
        if stage == 1:
            return ["ఈరోజే మొదలైంది", "2–3 రోజులు", "వారానికి పైగా", "కొద్దిగా", "మధ్యస్థం", "తీవ్రంగా"]
        if stage == 2:
            return ["ఇతర లక్షణాలు లేవు", "జ్వరం / చలి ఉంది", "షుగర్ ఉంది", "బీపీ ఉంది", "మందులు వాడుతున్నాను"]
        return ["వైద్యులను చూడండి", "కొత్త లక్షణం పరీక్షించండి"]

    if stage == 1:
        return ["Started today", "2–3 days", "Over 1 week", "Mild", "Moderate", "Severe"]
    if stage == 2:
        return ["No other symptoms", "Have fever / chills", "Have Sugar / Diabetes", "Have High BP", "Taking regular medicines"]
    return ["Consult specialist", "Start new symptom check"]


def _build_structured_impression(
    retrieved: dict[str, Any],
    triage_context: dict[str, Any],
    language: str,
) -> dict[str, Any]:
    clusters = retrieved.get("top_clusters", [])
    specialist = retrieved.get("recommended_specialist", "General Physician")
    guidance = retrieved.get("preventive_guidance", [])

    if language == "te":
        spec_te = SPECIALIST_TE.get(specialist, specialist)
        causes = (
            [f"{i+1}. {c['title']}" for i, c in enumerate(clusters[:3])]
            if clusters
            else ["1. సాధారణ వైరల్ లేదా జీవనశైలి సంబంధిత సమస్య", "2. ప్రాథమిక వైద్య పరీక్ష అవసరం"]
        )
        warnings = [
            "ఛాతి నొప్పి, శ్వాస తీసుకోవడంలో ఇబ్బంది, లేదా తీవ్రమైన తలతిరుగుడు కలిగితే వెంటనే 108 కు కాల్ చేయండి.",
            "జ్వరం 3 రోజులకు మించి కొనసాగితే వెంటనే ఆసుపత్రికి వెళ్ళండి.",
        ]
        home_care = [
            "తగినంత నీరు త్రాగండి మరియు విశ్రాంతి తీసుకోండి.",
            "వైద్యుని సలహా లేకుండా కొత్త మందులు మార్చకండి లేదా ఆపకండి.",
        ]
        next_action = f"{spec_te} తో సమగ్ర పరీక్ష కోసం అపాయింట్‌మెంట్ తీసుకోండి."
    else:
        causes = (
            [f"{i+1}. {c['title']}" for i, c in enumerate(clusters[:3])]
            if clusters
            else ["1. Mild viral or non-specific systemic condition", "2. Lifestyle or stress-related symptoms"]
        )
        warnings = [
            "Chest pain with sweating, trouble breathing, sudden weakness, or fainting — call 108 immediately.",
            "Symptoms rapidly worsening or fever lasting beyond 3 days.",
        ]
        home_care = guidance[:2] if guidance else [
            "Stay well hydrated with water/fluids and get adequate rest.",
            "Continue prescribed regular medicines unless advised otherwise by your doctor.",
        ]
        next_action = f"Book a consultation with a {specialist} for a complete checkup."

    return {
        "possible_causes": causes,
        "warning_signs": warnings,
        "home_care": home_care,
        "recommended_specialist": specialist,
        "next_action": next_action,
    }


def _build_fallback_response(
    user_message: str,
    retrieved: dict[str, Any],
    patient_context: dict[str, Any] | None = None,
    language: str = "en",
    triage_stage: int = 1,
    triage_context: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Deterministic 3-stage doctor triage fallback so chat never breaks without an API key."""
    guidelines = load_guidelines()
    disclaimer = TE_DISCLAIMER if language == "te" else guidelines.get("standard_disclaimer", "")
    top_clusters = retrieved.get("top_clusters", [])
    symptoms = retrieved.get("extracted_symptoms", [])
    specialist = retrieved.get("recommended_specialist", "General Physician")
    urgency = retrieved.get("urgency_level", "Low")
    ctx = triage_context or {}

    if not symptoms and ctx.get("associated_symptoms"):
        symptoms = list(ctx["associated_symptoms"])
    elif not symptoms and user_message.strip():
        symptoms = ["General Consultation"]

    if language == "te":
        spec_te = SPECIALIST_TE.get(specialist, specialist)
        if triage_stage == 1:
            symptom_str = ", ".join(symptoms) if symptoms else "మీరు చెప్పిన లక్షణాలు"
            analysis_text = (
                f"మీరు తెలిపిన {symptom_str} గురించి అర్థమైంది. ఖచ్చితమైన సలహా ఇవ్వడానికి దయచేసి రెండు చిన్న వివరాలు చెప్పండి: "
                "1) ఈ సమస్య ఎప్పటి నుండి ఉంది? 2) ప్రస్తుతం ఇది కొద్దిగా ఉందా లేదా తీవ్రంగా ఉందా?"
            )
        elif triage_stage == 2:
            dur = ctx.get("onset_duration") or "ఇటీవలి"
            sev = ctx.get("severity") or ""
            ack = f"ధన్యవాదాలు ({dur} {sev}). ".strip()
            analysis_text = (
                f"{ack} మీకు జ్వరం లేదా తలతిరుగుడు వంటి ఇతర లక్షణాలు ఏమైనా ఉన్నాయా? "
                "అలాగే షుగర్, బీపీ లేదా ఇతర దీర్ఘకాలిక సమస్యలు, మందులు ఏమైనా ఉన్నాయా?"
            )
        else:
            impression = _build_structured_impression(retrieved, ctx, "te")
            causes_str = "; ".join(impression["possible_causes"])
            analysis_text = (
                f"మీ వివరాల ఆధారంగా ప్రాథమిక అంచనా — సంభావ్య కారణాలు: {causes_str}. "
                f"సురక్షిత సూచన: {impression['home_care'][0]} "
                f"తదుపరి చర్య: {spec_te} ను సంప్రదించండి."
            )

        return {
            "analysis_text": analysis_text,
            "extracted_symptoms": symptoms,
            "urgency_level": urgency,
            "recommended_specialist": specialist,
            "disclaimer": disclaimer,
        }

    # English 3-stage fallback
    if triage_stage == 1:
        symptom_str = ", ".join(symptoms) if symptoms else "your symptoms"
        analysis_text = (
            f"I understand you are dealing with {symptom_str}. To guide you safely like a family doctor, "
            "could you share two quick details? 1) When did this start? 2) Does it feel mild, moderate, or severe right now?"
        )
    elif triage_stage == 2:
        details = [x for x in (ctx.get("onset_duration"), ctx.get("severity")) if x]
        ack = f"Thank you for sharing ({', '.join(details)}). " if details else "Thank you for that update. "
        analysis_text = (
            f"{ack}Are you noticing any other symptoms like fever or dizziness, and do you have any existing conditions "
            "such as Diabetes/Sugar, High BP, or Asthma, or take daily medicines?"
        )
    else:
        impression = _build_structured_impression(retrieved, ctx, "en")
        causes_str = " | ".join(impression["possible_causes"])
        analysis_text = (
            f"Clinical Summary — Likely possibilities: {causes_str}. "
            f"Safe home care: {impression['home_care'][0]} "
            f"Recommended next step: {impression['next_action']}"
        )

    return {
        "analysis_text": analysis_text,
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
    message: str,
    patient_context: dict[str, Any] | None = None,
    language: str = "en",
    triage_stage: int = 1,
    triage_context: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Analyze symptoms with deterministic red-flag triage + 3-turn doctor follow-up flow."""
    clean_message = (message or "").strip()
    lang = "te" if str(language).lower().startswith("te") else "en"

    # Combine initial complaint + latest message for full RAG context across turns
    combined_for_rag = clean_message
    if triage_context and triage_context.get("initial_complaint") and triage_stage > 1:
        combined_for_rag = f"{triage_context['initial_complaint']} {clean_message}"

    retrieved = retrieve_clinical_context(combined_for_rag)
    updated_triage_ctx = update_triage_context(clean_message, retrieved, triage_context)

    # 1. Deterministic Emergency Red-Flag Detector BEFORE calling LLM
    vitals = patient_context.get("vitals") if isinstance(patient_context, dict) else None
    emergency_hit = detect_emergency_red_flags(
        clean_message,
        extracted_symptoms=retrieved.get("extracted_symptoms", []),
        vitals=vitals,
        language=lang,
    )
    if emergency_hit is not None:
        emergency_hit["triage_context"] = updated_triage_ctx
        emergency_hit["diagnostic_insights"] = _compute_diagnostic_insights(
            emergency_hit["extracted_symptoms"],
            "Emergency",
            retrieved,
            patient_context,
        )
        return emergency_hit

    # Determine effective stage (advance to 3 automatically if onset, severity, and conditions are all collected)
    effective_stage = max(1, min(3, int(triage_stage)))
    if (
        effective_stage < 3
        and updated_triage_ctx.get("onset_duration")
        and updated_triage_ctx.get("severity")
        and updated_triage_ctx.get("existing_conditions")
    ):
        effective_stage = 3

    llm_result = _call_gemini_structured(
        clean_message,
        retrieved,
        patient_context,
        language=lang,
        triage_stage=effective_stage,
        triage_context=updated_triage_ctx,
    )
    if llm_result is not None:
        result = llm_result
        source = "gemini"
    else:
        result = _build_fallback_response(
            clean_message,
            retrieved,
            patient_context,
            language=lang,
            triage_stage=effective_stage,
            triage_context=updated_triage_ctx,
        )
        source = "clinical_guidelines_fallback"

    insights = _compute_diagnostic_insights(
        result["extracted_symptoms"],
        result["urgency_level"],
        retrieved,
        patient_context,
    )

    structured_impression = (
        _build_structured_impression(retrieved, updated_triage_ctx, lang)
        if effective_stage >= 3
        else None
    )

    return {
        "emergency": False,
        "urgency": result["urgency_level"].upper(),
        "analysis_text": result["analysis_text"],
        "extracted_symptoms": result["extracted_symptoms"],
        "urgency_level": result["urgency_level"],
        "recommended_specialist": result["recommended_specialist"],
        "disclaimer": result["disclaimer"],
        "preventive_guidance": retrieved.get("preventive_guidance", []),
        "red_flags": retrieved.get("red_flags", []),
        "follow_up_questions": _get_follow_up_questions(retrieved) if effective_stage < 3 else [],
        "quick_replies": _quick_replies_for_stage(effective_stage, lang),
        "triage_stage": effective_stage,
        "triage_context": updated_triage_ctx,
        "structured_impression": structured_impression,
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

    api_key = _get_gemini_api_key()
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


DEFAULT_PHARMACIST_NOTE_EN = (
    "Always confirm dosage, timing, and medicine changes with your licensed doctor or pharmacist."
)
DEFAULT_PHARMACIST_NOTE_TE = (
    "మందుల మోతాదు లేదా సమయాలను మార్చే ముందు తప్పనిసరిగా మీ వైద్యుడిని లేదా ఫార్మసిస్ట్‌ను సంప్రదించండి."
)

CONDITION_DRUG_RULES = [
    {
        "conditions": {"kidneydisease", "kidney"},
        "salts": ("ibuprofen", "naproxen", "diclofenac", "ketorolac", "aceclofenac", "piroxicam", "nsaid"),
        "alert_en": "Kidney Safety Alert: NSAID painkillers (such as Ibuprofen/Diclofenac) can strain kidney function. Consult your doctor before taking this.",
        "alert_te": "కిడ్నీ జాగ్రత్త హెచ్చరిక: Ibuprofen/Diclofenac వంటి నొప్పి నివారణ మందులు కిడ్నీలపై భారం వేయగలవు. వాడే ముందు డాక్టర్‌ను అడగండి.",
    },
    {
        "conditions": {"kidneydisease", "kidney"},
        "salts": ("metformin",),
        "alert_en": "Kidney Precaution: Metformin requires kidney function (eGFR) monitoring—confirm your dose with your doctor.",
        "alert_te": "కిడ్నీ జాగ్రత్త: Metformin వాడేవారు కిడ్నీ పరీక్షల ఆధారంగా మోతాదును వైద్యునితో నిర్ధారించుకోవాలి.",
    },
    {
        "conditions": {"liverdisease", "liver"},
        "salts": ("paracetamol", "acetaminophen", "atorvastatin", "simvastatin", "rosuvastatin", "methotrexate"),
        "alert_en": "Liver Precaution: This medicine is processed by the liver. Verify safe daily limits with your doctor.",
        "alert_te": "లివర్ జాగ్రత్త: ఈ మందు కాలేయం ద్వారా పనిచేస్తుంది. రోజువారీ సురక్షిత మోతాదును డాక్టర్‌తో నిర్ధారించుకోండి.",
    },
    {
        "conditions": {"hypertension", "heartdisease", "bp"},
        "salts": ("ibuprofen", "naproxen", "diclofenac", "pseudoephedrine", "phenylephrine"),
        "alert_en": "Blood Pressure & Heart Alert: Certain painkillers or decongestants can raise blood pressure. Check with your physician.",
        "alert_te": "బీపీ & గుండె జాగ్రత్త: కొన్ని నొప్పి లేదా జలుబు మందులు బీపీని పెంచగలవు. వైద్య సలహా తీసుకోండి.",
    },
    {
        "conditions": {"diabetes", "sugar"},
        "salts": ("prednisolone", "prednisone", "dexamethasone", "hydrocortisone", "steroid"),
        "alert_en": "Blood Sugar Alert: Steroid medicines can spike blood glucose levels. Monitor sugar closely and inform your doctor.",
        "alert_te": "షుగర్ జాగ్రత్త: స్టెరాయిడ్ మందులు రక్తంలో షుగర్ స్థాయిని పెంచగలవు. మీ డాక్టర్‌కు తెలియజేయండి.",
    },
]


def _check_local_medicine_interactions(
    medicines: list[dict[str, Any]],
    patient_context: dict[str, Any] | None,
    language: str,
) -> list[str]:
    """Deterministic interaction guard cross-checking medicines vs patient conditions."""
    warnings: list[str] = []
    ctx = patient_context or {}

    condition_tokens: set[str] = set()
    latest_pred = str(ctx.get("latest_prediction") or "").lower()
    if latest_pred and latest_pred != "healthy":
        condition_tokens.add(latest_pred)

    med_hist = str(ctx.get("medical_history") or "").lower()
    for token in ("kidney", "kidneydisease", "liver", "liverdisease", "hypertension", "heartdisease", "diabetes", "asthma", "bp", "sugar"):
        if token in med_hist or token in latest_pred:
            condition_tokens.add(token)

    vitals = ctx.get("vitals") or {}
    try:
        if float(vitals.get("bp_sys", 0)) >= 140 or float(vitals.get("bp_dia", 0)) >= 90:
            condition_tokens.add("hypertension")
        if float(vitals.get("glucose", 0)) >= 126:
            condition_tokens.add("diabetes")
    except (TypeError, ValueError):
        pass

    med_corpus = " ".join(
        f"{m.get('name', '')} {m.get('generic_salt', '')}".lower() for m in medicines
    )

    for rule in CONDITION_DRUG_RULES:
        if condition_tokens & rule["conditions"]:
            if any(salt in med_corpus for salt in rule["salts"]):
                msg = rule["alert_te"] if language == "te" else rule["alert_en"]
                if msg not in warnings:
                    warnings.append(msg)

    # Check duplicate NSAIDs if multiple medicines detected
    nsaid_hits = sum(
        1 for m in medicines
        if any(s in f"{m.get('name', '')} {m.get('generic_salt', '')}".lower() for s in ("ibuprofen", "diclofenac", "naproxen", "aceclofenac", "aspirin"))
    )
    if nsaid_hits >= 2:
        dup_msg = (
            "బహుళ నొప్పి నివారణ మందులు (NSAIDs) ఒకేసారి కనిపించాయి — కడుపు మరియు కిడ్నీ సమస్యల నివారణకు డాక్టర్‌తో సరిచూసుకోండి."
            if language == "te"
            else "Multiple anti-inflammatory painkillers (NSAIDs) detected together — confirm with your doctor to avoid stomach or kidney irritation."
        )
        if dup_msg not in warnings:
            warnings.append(dup_msg)

    return warnings


def _validate_medicine_payload(
    payload: Any,
    patient_context: dict[str, Any] | None,
    language: str,
) -> dict[str, Any] | None:
    if not isinstance(payload, dict):
        return None

    raw_meds = payload.get("medicines")
    if not isinstance(raw_meds, list):
        return None

    cleaned_meds: list[dict[str, Any]] = []
    for item in raw_meds[:12]:
        if not isinstance(item, dict):
            continue
        name = str(item.get("name", "")).strip()
        if not name:
            continue
        side_effects = item.get("common_side_effects", [])
        if not isinstance(side_effects, list):
            side_effects = [str(side_effects)] if side_effects else []
        cleaned_meds.append(
            {
                "name": name,
                "generic_salt": str(item.get("generic_salt", "")).strip() or "Check strip label",
                "purpose": str(item.get("purpose", "")).strip() or "Consult doctor for exact indication.",
                "dosage_schedule": str(item.get("dosage_schedule", "")).strip() or "As prescribed",
                "food_instruction": str(item.get("food_instruction", "")).strip() or "As directed",
                "common_side_effects": [str(s).strip() for s in side_effects if str(s).strip()][:5],
            }
        )

    raw_warnings = payload.get("interaction_warnings", [])
    cleaned_warnings: list[str] = []
    if isinstance(raw_warnings, list):
        for w in raw_warnings[:8]:
            wt = str(w).strip()
            if wt and wt not in cleaned_warnings:
                cleaned_warnings.append(wt)

    # Merge deterministic safety alerts so critical condition-drug pairs are never missed
    for local_w in _check_local_medicine_interactions(cleaned_meds, patient_context, language):
        if local_w not in cleaned_warnings:
            cleaned_warnings.append(local_w)

    default_note = DEFAULT_PHARMACIST_NOTE_TE if language == "te" else DEFAULT_PHARMACIST_NOTE_EN
    pharmacist_note = str(payload.get("pharmacist_note", "")).strip() or default_note

    return {
        "medicines": cleaned_meds,
        "interaction_warnings": cleaned_warnings,
        "pharmacist_note": pharmacist_note,
    }


def analyze_prescription_or_medicine(
    file_bytes: bytes,
    mime_type: str,
    patient_context: dict[str, Any] | None = None,
    language: str = "en",
) -> dict[str, Any]:
    """Analyze a medicine strip, bottle, or handwritten/printed prescription via Gemini Vision."""
    lang = "te" if str(language).lower().startswith("te") else "en"
    default_note = DEFAULT_PHARMACIST_NOTE_TE if lang == "te" else DEFAULT_PHARMACIST_NOTE_EN

    if not file_bytes:
        return {
            "error": "Uploaded medicine/prescription file is empty.",
            "status_code": 400,
            "medicines": [],
            "interaction_warnings": [],
            "pharmacist_note": default_note,
        }

    norm_mime = (mime_type or "").lower().strip()
    if norm_mime == "image/jpg":
        norm_mime = "image/jpeg"

    if norm_mime not in SUPPORTED_REPORT_MIMES:
        return {
            "error": f"Unsupported file type: {mime_type}. Allowed types: PNG, JPG, WEBP, PDF.",
            "status_code": 400,
            "medicines": [],
            "interaction_warnings": [],
            "pharmacist_note": default_note,
        }

    api_key = _get_gemini_api_key()
    if not api_key or not HAS_GENAI:
        err_msg = (
            "GEMINI_API_KEY సెట్ చేయబడలేదు కాబట్టి మందుల స్కానర్ ప్రస్తుతం అందుబాటులో లేదు."
            if lang == "te"
            else "Medicine Vision Scanner is unavailable because GEMINI_API_KEY is not configured."
        )
        return {
            "error": err_msg,
            "status_code": 503,
            "medicines": [],
            "interaction_warnings": [],
            "pharmacist_note": default_note,
        }

    model_name = os.environ.get("GEMINI_MODEL", "gemini-2.5-flash")
    ctx_json = json.dumps(patient_context or {}, default=str, ensure_ascii=False)
    lang_rule = (
        "Write 'purpose', 'dosage_schedule', 'food_instruction', 'common_side_effects', 'interaction_warnings', and 'pharmacist_note' in simple, warm Telugu (తెలుగు). Keep 'name' and 'generic_salt' readable (English/medical name)."
        if lang == "te"
        else "Write all explanations in clear, plain everyday English suitable for elders."
    )

    prompt = (
        "You are MediAI's Prescription & Medicine Safety Scanner. "
        "Examine the uploaded photo or PDF of a prescription, medicine strip, or medicine bottle. "
        "Identify every medicine shown, explain its purpose in simple terms, when to take it, and check for "
        "potential interactions between multiple medicines OR against the patient's health context.\n\n"
        f"Patient Context: {ctx_json}\n"
        f"Language Requirement: {lang_rule}\n\n"
        "Respond ONLY with a valid JSON object matching this exact schema:\n"
        "{\n"
        '  "medicines": [\n'
        "    {\n"
        '      "name": "Brand or medicine name",\n'
        '      "generic_salt": "Active ingredient / salt",\n'
        '      "purpose": "Plain-language explanation of what it treats",\n'
        '      "dosage_schedule": "Timing/frequency if visible, else As prescribed",\n'
        '      "food_instruction": "Before food | After food | With food | As directed",\n'
        '      "common_side_effects": ["Side effect 1", "Side effect 2"]\n'
        "    }\n"
        "  ],\n"
        '  "interaction_warnings": ["Plain-language safety warning if any drug-condition or drug-drug interaction exists"],\n'
        '  "pharmacist_note": "Short reminder to confirm dosage changes with a licensed doctor."\n'
        "}"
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
        cleaned = _validate_medicine_payload(parsed, patient_context, lang)
        if cleaned is None:
            raise ValueError("Extracted medicine JSON failed schema validation")

        return cleaned
    except Exception as exc:
        err_msg = (
            f"మందుల చిత్రాన్ని స్పష్టంగా చదవలేకపోయాము: {str(exc)}"
            if lang == "te"
            else f"Unable to read prescription/medicine image clearly: {str(exc)}"
        )
        return {
            "error": err_msg,
            "status_code": 422,
            "medicines": [],
            "interaction_warnings": [],
            "pharmacist_note": default_note,
        }


_FALLBACK_PLANS_EN: dict[str, list[dict[str, Any]]] = {
    "Diabetes": [
        {"day": 1, "diet_tip": "Swap white rice at lunch with 1 cup cooked brown rice, foxtail millet (korralu), or 2 phulkas + dal.", "activity_goal": "15-minute relaxed walk after dinner.", "habit_focus": "Check and note morning fasting sugar."},
        {"day": 2, "diet_tip": "Start morning with soaked methi (fenugreek) seeds water; have 2 ragi or moong dal chilla with mint chutney.", "activity_goal": "20-minute brisk morning walk.", "habit_focus": "Avoid sugary tea/coffee and biscuits."},
        {"day": 3, "diet_tip": "Fill half your plate with bottle gourd (sorakaya), ridge gourd, or leafy palak curry before eating carbs.", "activity_goal": "20-minute walk + 5 min gentle stretching.", "habit_focus": "Drink 8 glasses of water through the day."},
        {"day": 4, "diet_tip": "Replace evening fried snacks with roasted chana (putnalu) or unsweetened buttermilk (majjiga).", "activity_goal": "25-minute steady walk.", "habit_focus": "Eat dinner before 8:00 PM."},
        {"day": 5, "diet_tip": "Choose 2 steamed idlis with vegetable sambar (skip sugary coconut chutney) or vegetable upma with oats.", "activity_goal": "15-minute walk after lunch and dinner.", "habit_focus": "Sleep 7–8 hours at a fixed bedtime."},
        {"day": 6, "diet_tip": "Include sprouted green moong salad with cucumber and lemon at lunch for steady blood sugar.", "activity_goal": "30-minute morning walk in comfortable shoes.", "habit_focus": "Inspect feet for dryness or cuts."},
        {"day": 7, "diet_tip": "Review your week's meals: keep portions balanced (half veggies, quarter dal/protein, quarter millet/roti).", "activity_goal": "25-minute family walk + 10 min deep breathing.", "habit_focus": "Plan next week's groceries and doctor checkup."},
    ],
    "Hypertension": [
        {"day": 1, "diet_tip": "Skip table salt, pickles (avakaya), and papads; season sambar/rasam with jeera, curry leaves, and lemon.", "activity_goal": "20-minute morning walk.", "habit_focus": "Measure sitting blood pressure after 5 min rest."},
        {"day": 2, "diet_tip": "Have potassium-rich foods: 1 banana or coconut water (if kidneys are healthy) and palak dal.", "activity_goal": "20-minute walk + 10 min Anulom Vilom breathing.", "habit_focus": "Limit tea/coffee to 1–2 mild cups."},
        {"day": 3, "diet_tip": "Use garlic, ginger, and turmeric generously in curries to naturally flavor low-salt home cooking.", "activity_goal": "25-minute moderate walk.", "habit_focus": "Take prescribed BP tablets at the exact same hour."},
        {"day": 4, "diet_tip": "Avoid bakery biscuits, namkeen, and packaged chips high in hidden sodium.", "activity_goal": "20-minute evening walk.", "habit_focus": "Practice 10 minutes of quiet relaxation before bed."},
        {"day": 5, "diet_tip": "Enjoy fresh curd/buttermilk (without added salt) alongside steamed rice/millet and boiled vegetables.", "activity_goal": "25-minute brisk walk.", "habit_focus": "Stay hydrated and avoid late-night screens."},
        {"day": 6, "diet_tip": "Cook with minimal cold-pressed groundnut or mustard oil; include steamed fish or boiled egg/paneer if preferred.", "activity_goal": "30-minute walk.", "habit_focus": "Re-check BP and write down the reading."},
        {"day": 7, "diet_tip": "Prepare a low-sodium home meal with fresh greens, drumstick sambar, and whole grains.", "activity_goal": "20-minute walk + 10 min slow breathing.", "habit_focus": "Keep weekly BP log ready for your physician."},
    ],
    "Healthy": [
        {"day": 1, "diet_tip": "Enjoy a balanced South Indian breakfast: 2–3 idlis or pesarattu with vegetable sambar.", "activity_goal": "25-minute brisk morning walk.", "habit_focus": "Drink 2–2.5 liters of clean water."},
        {"day": 2, "diet_tip": "Include colorful seasonal vegetables (carrots, beans, greens) with lunch and dinner.", "activity_goal": "30-minute walk or cycling.", "habit_focus": "Keep screens away 30 min before sleep."},
        {"day": 3, "diet_tip": "Add a handful of soaked almonds or walnuts and 1 seasonal fruit (guava/papaya) as a snack.", "activity_goal": "20-minute walk + 10 min stretching.", "habit_focus": "Avoid deep-fried evening snacks."},
        {"day": 4, "diet_tip": "Pair whole-grain rotis or millet rice with protein-rich dal, rajma, or curd.", "activity_goal": "30-minute brisk walk.", "habit_focus": "Take 5-minute movement breaks every hour."},
        {"day": 5, "diet_tip": "Keep dinner light—such as vegetable khichdi or ragi soup—at least 2 hours before sleeping.", "activity_goal": "25-minute evening walk.", "habit_focus": "Aim for 7–8 hours of restful sleep."},
        {"day": 6, "diet_tip": "Limit added sugar and extra salt in home cooking; use fresh herbs and lemon.", "activity_goal": "30-minute outdoor activity.", "habit_focus": "Practice 10 minutes of deep breathing."},
        {"day": 7, "diet_tip": "Plan healthy home-cooked meals for the coming week.", "activity_goal": "25-minute relaxing walk.", "habit_focus": "Schedule periodic preventive checkups."},
    ],
}

_FALLBACK_PLANS_TE: dict[str, list[dict[str, Any]]] = {
    "Diabetes": [
        {"day": 1, "diet_tip": "మధ్యాహ్న భోజనంలో తెల్ల అన్నం తగ్గించి కొర్రలు/జొన్న రొట్టె లేదా 2 పుల్కాలు + పప్పు తీసుకోండి.", "activity_goal": "రాత్రి భోజనం తర్వాత 15 నిమిషాలు నడవండి.", "habit_focus": "ఉదయం ఖాళీ కడుపు షుగర్ రీడింగ్ నోట్ చేయండి."},
        {"day": 2, "diet_tip": "ఉదయం నానబెట్టిన మెంతుల నీరు తాగి, రాగి లేదా పెసరట్టు తీసుకోండి.", "activity_goal": "ఉదయం 20 నిమిషాలు చురుకుగా నడవండి.", "habit_focus": "చక్కెర టీ, బిస్కెట్లు మానేయండి."},
        {"day": 3, "diet_tip": "సొరకాయ, బీరకాయ లేదా పాలకూర వంటి కూరగాయలు సగం ప్లేట్‌లో ఉంచుకోండి.", "activity_goal": "20 నిమిషాల నడక + 5 నిమిషాల స్ట్రెచింగ్.", "habit_focus": "రోజుకు 8 గ్లాసుల నీరు తాగండి."},
        {"day": 4, "diet_tip": "సాయంత్రం వేయించిన తినుబండారాలకు బదులుగా వేయించిన శనగలు లేదా మజ్జిగ తీసుకోండి.", "activity_goal": "25 నిమిషాల నడక.", "habit_focus": "రాత్రి 8 గంటలలోపు భోజనం చేయండి."},
        {"day": 5, "diet_tip": "కూరగాయల సాంబార్‌తో 2 ఆవిరి ఇడ్లీలు లేదా ఓట్స్ ఉప్మా తీసుకోండి.", "activity_goal": "భోజనం తర్వాత 15 నిమిషాలు నడవండి.", "habit_focus": "ప్రతిరోజూ 7–8 గంటలు నిద్రపోండి."},
        {"day": 6, "diet_tip": "మధ్యాహ్నం మొలకెత్తిన పెసలు, కీరా, నిమ్మరసం సలాడ్ తినండి.", "activity_goal": "30 నిమిషాలు ఉదయం నడవండి.", "habit_focus": "పాదాలను శుభ్రంగా, పొడిగా ఉంచుకోండి."},
        {"day": 7, "diet_tip": "వారమంతా సమతుల్య ఇంటి ఆహారాన్ని కొనసాగించండి.", "activity_goal": "25 నిమిషాల నడక + 10 నిమిషాల ప్రాణాయామం.", "habit_focus": "వైద్యుల తదుపరి తనిఖీని ప్లాన్ చేయండి."},
    ],
    "Healthy": [
        {"day": 1, "diet_tip": "ఉదయం అల్పాహారంలో కూరగాయల సాంబార్‌తో ఇడ్లీ లేదా పెసరట్టు తీసుకోండి.", "activity_goal": "25 నిమిషాలు ఉదయం నడక.", "habit_focus": "రోజుకు 2–2.5 లీటర్ల నీరు తాగండి."},
        {"day": 2, "diet_tip": "భోజనంలో ఆకుకూరలు, క్యారెట్, బీన్స్ వంటి రంగుల కూరగాయలు చేర్చండి.", "activity_goal": "30 నిమిషాల నడక.", "habit_focus": "నిద్రకు 30 నిమిషాల ముందు ఫోన్ దూరంగా ఉంచండి."},
        {"day": 3, "diet_tip": "నానబెట్టిన బాదం/వాల్‌నట్స్ మరియు జామ లేదా బొప్పాయి పండు తీసుకోండి.", "activity_goal": "20 నిమిషాల నడక + తేలికపాటి వ్యాయామం.", "habit_focus": "బయటి వేపుడు ఆహారం తగ్గించండి."},
        {"day": 4, "diet_tip": "జొన్న రొట్టె లేదా మిల్లెట్ అన్నంతో పప్పు మరియు పెరుగు తీసుకోండి.", "activity_goal": "30 నిమిషాల నడక.", "habit_focus": "గంటకోసారి 5 నిమిషాలు లేచి నడవండి."},
        {"day": 5, "diet_tip": "రాత్రి భోజనం తేలికగా (కిచిడీ లేదా రాగి జావ) నిద్రకు 2 గంటల ముందే చేయండి.", "activity_goal": "25 నిమిషాల సాయంత్రం నడక.", "habit_focus": "7–8 గంటల ప్రశాంత నిద్ర పొందండి."},
        {"day": 6, "diet_tip": "వంటలో ఉప్పు మరియు చక్కెర పరిమితంగా వాడండి.", "activity_goal": "30 నిమిషాల వ్యాయామం.", "habit_focus": "10 నిమిషాలు దీర్ఘ శ్వాస వ్యాయామం చేయండి."},
        {"day": 7, "diet_tip": "వచ్చే వారానికి తాజా కూరగాయలతో ఇంటి భోజనం ప్లాన్ చేయండి.", "activity_goal": "25 నిమిషాల నడక.", "habit_focus": "క్రమం తప్పకుండా ఆరోగ్య పరీక్షలు చేయించుకోండి."},
    ],
}


def _validate_care_plan(payload: Any) -> dict[str, Any] | None:
    if not isinstance(payload, dict):
        return None
    raw_days = payload.get("days")
    if not isinstance(raw_days, list) or len(raw_days) < 7:
        return None
    cleaned_days: list[dict[str, Any]] = []
    for idx, item in enumerate(raw_days[:7], start=1):
        if not isinstance(item, dict):
            return None
        diet = str(item.get("diet_tip", "")).strip()
        act = str(item.get("activity_goal", "")).strip()
        hab = str(item.get("habit_focus", "")).strip()
        if not diet or not act or not hab:
            return None
        cleaned_days.append(
            {
                "day": idx,
                "diet_tip": diet,
                "activity_goal": act,
                "habit_focus": hab,
            }
        )
    return {"days": cleaned_days}


def generate_seven_day_care_plan(
    disease: str,
    vitals: dict[str, Any] | None = None,
    shap_drivers: list[dict[str, Any]] | None = None,
    language: str = "en",
) -> dict[str, Any]:
    """Generate a culturally relatable 7-day Indian/South Indian lifestyle & diet plan."""
    lang = "te" if str(language).lower().startswith("te") else "en"
    focus = str(disease or "Healthy").strip()

    api_key = _get_gemini_api_key()
    if api_key and HAS_GENAI:
        model_name = os.environ.get("GEMINI_MODEL", "gemini-2.5-flash")
        lang_rule = (
            "Write all 'diet_tip', 'activity_goal', and 'habit_focus' values in simple, warm Telugu (తెలుగు)."
            if lang == "te"
            else "Write in warm, plain English for Indian elders and families."
        )
        prompt = (
            "Create a practical, culturally relatable 7-day Indian/South Indian diet, activity, and daily habit plan "
            f"for a patient whose ML screening focus is '{focus}'.\n"
            f"Vitals: {json.dumps(vitals or {}, default=str)}\n"
            f"Top Risk Drivers (SHAP): {json.dumps(shap_drivers or [], default=str)}\n"
            f"Language: {lang_rule}\n"
            "Include practical local foods (e.g., idli, pesarattu, ragi, millets, dal, sambar, sorakaya, buttermilk) "
            "and safe walking/breathing goals.\n"
            "Respond ONLY with strict JSON:\n"
            '{"days": [{"day": 1, "diet_tip": "...", "activity_goal": "...", "habit_focus": "..."}, ... (7 items)]}'
        )
        try:
            client = genai.Client(api_key=api_key)
            resp = client.models.generate_content(
                model=model_name,
                contents=prompt,
                config=types.GenerateContentConfig(
                    response_mime_type="application/json",
                    temperature=0.3,
                ),
            )
            raw = getattr(resp, "text", None)
            if raw:
                parsed = json.loads(_strip_json_fences(raw))
                validated = _validate_care_plan(parsed)
                if validated is not None:
                    validated["condition_focus"] = focus
                    validated["source"] = "gemini"
                    return validated
        except Exception:
            pass

    # Rule-based fallback tailored to condition
    if lang == "te":
        bank = _FALLBACK_PLANS_TE
        key = "Diabetes" if focus == "Diabetes" else "Healthy"
    else:
        bank = _FALLBACK_PLANS_EN
        if focus in bank:
            key = focus
        elif focus in {"HeartDisease", "StrokeRisk", "KidneyDisease"}:
            key = "Hypertension"
        else:
            key = "Healthy"

    return {
        "condition_focus": focus,
        "days": [dict(item) for item in bank[key]],
        "source": "clinical_guidelines_fallback",
    }


def _generate_tailored_doctor_questions(
    disease: str,
    symptoms: list[str],
    abnormal_markers: list[dict[str, Any]],
    medications: list[dict[str, Any]],
    language: str,
) -> list[str]:
    """Build 3 tailored clinical questions for the patient to ask their doctor."""
    if language == "te":
        questions = [
            f"నా ప్రస్తుత ఫలితాలు ({disease}) మరియు లక్షణాలను బట్టి ఏ నిర్ధారణ పరీక్షలు చేయించుకోవాలి?",
            "ఇంటి వద్ద ఆహారం, నడక మరియు మందులలో నేను వెంటనే చేసుకోవాల్సిన మార్పులు ఏమిటి?",
            "ఏ హెచ్చరిక లక్షణాలు కనిపిస్తే నేను వెంటనే ఆసుపత్రికి లేదా అత్యవసర విభాగానికి రావాలి?",
        ]
        if medications:
            med_names = ", ".join(m.get("name", "") for m in medications[:2] if m.get("name"))
            if med_names:
                questions[1] = f"నేను వాడుతున్న {med_names} మందులు నా ప్రస్తుత ఆరోగ్య పరిస్థితికి సురక్షితమేనా, మోతాదు మార్చాలా?"
        return questions

    questions = [
        f"Based on my screening ({disease}) and symptoms ({', '.join(symptoms[:3]) or 'general checkup'}), which confirmatory lab tests do you recommend next?",
        "What specific adjustments to my daily diet, activity, or blood pressure/sugar targets should I follow over the next 4 weeks?",
        "Which exact warning signs mean I should seek urgent care before my next scheduled follow-up?",
    ]
    if medications:
        med_names = ", ".join(m.get("name", "") for m in medications[:2] if m.get("name"))
        if med_names:
            questions[1] = f"Are my current medicines ({med_names}) safe together given my health profile, or does any dosage need adjustment?"
    elif abnormal_markers:
        top_m = abnormal_markers[0].get("marker", "abnormal lab result")
        questions[0] = f"My report flagged {top_m} ({abnormal_markers[0].get('value', '')})—what confirmatory tests or treatment do you advise?"

    return questions


def build_sbar_doctor_brief(
    session_data: dict[str, Any],
    patient_profile: dict[str, Any] | None = None,
    trend_alerts: dict[str, Any] | None = None,
    care_plan: dict[str, Any] | None = None,
    language: str = "en",
) -> dict[str, Any]:
    """Synthesize a structured medical SBAR Doctor Handoff Brief."""
    lang = "te" if str(language).lower().startswith("te") else "en"
    ctx = session_data or {}
    triage_ctx = ctx.get("triage_context") or {}

    # S — Situation
    symptoms = list(ctx.get("extracted_symptoms") or triage_ctx.get("associated_symptoms") or [])
    urgency = str(ctx.get("latest_urgency") or "Low")
    duration = str(triage_ctx.get("onset_duration") or "Not specified")
    severity = str(triage_ctx.get("severity") or "Not specified")
    complaint = str(triage_ctx.get("initial_complaint") or "").strip()

    # B — Background
    demographics = (
        {
            "mode": "Registered Patient",
            "patient_id": patient_profile.get("Patient ID", ""),
            "name": patient_profile.get("Name", ""),
            "age": patient_profile.get("Age", "N/A"),
            "gender": patient_profile.get("Gender", "N/A"),
            "blood_group": patient_profile.get("Blood Group", "N/A") or "N/A",
            "location": patient_profile.get("City/Village", "N/A") or "N/A",
            "medical_history": patient_profile.get("Medical History", "") or "None reported",
        }
        if patient_profile
        else {
            "mode": "Guest Demo Session",
            "patient_id": "GUEST",
            "name": "Walk-in / Guest User",
            "age": "N/A",
            "gender": "N/A",
            "blood_group": "N/A",
            "location": "N/A",
            "medical_history": ", ".join(triage_ctx.get("existing_conditions", [])) or "None reported",
        }
    )

    medications = list(ctx.get("scanned_medicines") or [])
    med_warnings = list(ctx.get("medicine_warnings") or [])
    alerts_list = list((trend_alerts or {}).get("alerts") or [])

    # A — Assessment
    latest_ml = ctx.get("latest_ml") or {"label": "Healthy", "score": 92.0}
    ml_disease = str(latest_ml.get("label", "Healthy"))
    ml_score = latest_ml.get("score", 92.0)
    vitals = ctx.get("vitals") or {"bpm": 74, "bp": "120/80", "glucose": 98, "spo2": 98}
    shap_drivers = list(ctx.get("key_risk_drivers") or [])
    abnormal_markers = list(ctx.get("abnormal_markers") or [])

    # R — Recommendation & Questions
    specialist = str(ctx.get("recommended_specialist") or get_specialist_for_disease(ml_disease))
    care_status = "Not started yet"
    if care_plan:
        done = len(care_plan.get("completed_days") or [])
        focus = care_plan.get("condition_focus") or ml_disease
        care_status = f"Active ({focus}) — {done}/7 days completed"

    doctor_questions = _generate_tailored_doctor_questions(
        ml_disease, symptoms, abnormal_markers, medications, lang
    )

    situation_summary = (
        f"Patient presents with {', '.join(symptoms) if symptoms else 'general wellness inquiry'}"
        f"{f' (duration: {duration}, severity: {severity})' if duration != 'Not specified' or severity != 'Not specified' else ''}."
    )
    if complaint:
        situation_summary = f"Chief complaint: \"{complaint}\". Triage urgency: {urgency}."

    assessment_note = (
        f"13-factor ML risk classification indicates {ml_disease} ({ml_score}% confidence). "
        + (
            f"Top SHAP contributor: {shap_drivers[0]['label']} ({shap_drivers[0]['value']}). "
            if shap_drivers
            else ""
        )
        + (
            f"{len(abnormal_markers)} abnormal lab marker(s) flagged on uploaded report."
            if abnormal_markers
            else "No uploaded abnormal lab markers on record."
        )
    )

    # Optional Gemini clinical polish for situation & assessment summaries
    api_key = _get_gemini_api_key()
    if api_key and HAS_GENAI:
        model_name = os.environ.get("GEMINI_MODEL", "gemini-2.5-flash")
        try:
            client = genai.Client(api_key=api_key)
            polish_prompt = (
                "Summarize these clinical handoff inputs into crisp SBAR doctor-ready notes. "
                "Return strict JSON with keys: situation_summary (1-2 sentences), assessment_note (1-2 sentences), "
                "and doctor_questions (array of 3 concise questions).\n"
                f"Data: {json.dumps({'symptoms': symptoms, 'urgency': urgency, 'duration': duration, 'ml': latest_ml, 'shap': shap_drivers[:3], 'abnormal_markers': abnormal_markers[:3], 'medicines': medications[:3], 'trends': alerts_list[:2]}, default=str)}"
            )
            resp = client.models.generate_content(
                model=model_name,
                contents=polish_prompt,
                config=types.GenerateContentConfig(
                    response_mime_type="application/json",
                    temperature=0.2,
                ),
            )
            raw = getattr(resp, "text", None)
            if raw:
                parsed = json.loads(_strip_json_fences(raw))
                if isinstance(parsed.get("situation_summary"), str) and parsed["situation_summary"].strip():
                    situation_summary = parsed["situation_summary"].strip()
                if isinstance(parsed.get("assessment_note"), str) and parsed["assessment_note"].strip():
                    assessment_note = parsed["assessment_note"].strip()
                if isinstance(parsed.get("doctor_questions"), list) and len(parsed["doctor_questions"]) >= 3:
                    doctor_questions = [str(q).strip() for q in parsed["doctor_questions"][:3] if str(q).strip()]
        except Exception:
            pass

    return {
        "situation": {
            "chief_complaints": symptoms,
            "urgency_level": urgency,
            "duration": duration,
            "severity": severity,
            "summary": situation_summary,
        },
        "background": {
            "demographics": demographics,
            "medical_history": demographics["medical_history"],
            "medications": medications,
            "medicine_warnings": med_warnings,
            "trend_alerts": alerts_list,
        },
        "assessment": {
            "ml_prediction": ml_disease,
            "ml_risk_score": ml_score,
            "vitals": vitals,
            "shap_drivers": shap_drivers,
            "abnormal_markers": abnormal_markers,
            "clinical_note": assessment_note,
        },
        "recommendation": {
            "recommended_specialist": specialist,
            "care_plan_status": care_status,
            "doctor_questions": doctor_questions[:3],
            "next_steps": f"Schedule clinical evaluation with a {specialist} and bring this SBAR summary.",
        },
    }


SUPPORTED_AUDIO_MIMES = {
    "audio/webm",
    "audio/mp4",
    "audio/mpeg",
    "audio/wav",
    "audio/ogg",
}

AUDIO_MIME_ALIASES = {
    "audio/mp3": "audio/mpeg",
    "audio/x-wav": "audio/wav",
    "audio/wave": "audio/wav",
    "audio/m4a": "audio/mp4",
    "audio/x-m4a": "audio/mp4",
    "video/webm": "audio/webm",
}

VOICE_VITAL_KEYS = ("bp_sys", "bp_dia", "glucose", "age", "sleep", "bmi", "chol")


def _normalize_audio_mime(mime_type: str) -> str:
    base = (mime_type or "").split(";", 1)[0].strip().lower()
    return AUDIO_MIME_ALIASES.get(base, base)


def _empty_voice_vitals() -> dict[str, Any]:
    return {k: None for k in VOICE_VITAL_KEYS}


def _validate_voice_consult_payload(payload: Any, lang: str) -> dict[str, Any] | None:
    if not isinstance(payload, dict):
        return None

    transcript = str(payload.get("transcript", "")).strip()
    if not transcript:
        return None

    raw_symptoms = payload.get("extracted_symptoms", [])
    symptoms: list[str] = []
    if isinstance(raw_symptoms, list):
        for s in raw_symptoms[:8]:
            txt = str(s).strip()
            if txt and txt not in symptoms:
                symptoms.append(txt)

    raw_vitals = payload.get("extracted_vitals")
    clean_vitals = _empty_voice_vitals()
    if isinstance(raw_vitals, dict):
        for key in VOICE_VITAL_KEYS:
            val = raw_vitals.get(key)
            if val is None or val == "":
                continue
            try:
                num = float(val)
                clean_vitals[key] = round(num, 1) if key in {"sleep", "bmi"} else int(num)
            except (TypeError, ValueError):
                clean_vitals[key] = None

    raw_meds = payload.get("mentioned_medicines", [])
    meds: list[str] = []
    if isinstance(raw_meds, list):
        for m in raw_meds[:8]:
            txt = str(m).strip()
            if txt and txt not in meds:
                meds.append(txt)

    dur_sev = str(payload.get("duration_and_severity", "")).strip() or "Mentioned in voice consult"
    doc_resp = str(payload.get("doctor_response", "")).strip()
    if not doc_resp:
        doc_resp = (
            "మీరు చెప్పిన లక్షణాలను నమోదు చేశాను. ఇవి ఎప్పటి నుండి ఉన్నాయి మరియు ఎంత తీవ్రంగా ఉన్నాయి?"
            if lang == "te"
            else "I have noted your spoken symptoms and readings. How long have you noticed these symptoms, and are they mild or severe?"
        )

    return {
        "transcript": transcript,
        "extracted_symptoms": symptoms,
        "extracted_vitals": clean_vitals,
        "mentioned_medicines": meds,
        "duration_and_severity": dur_sev,
        "doctor_response": doc_resp,
    }


def process_ambient_voice_consult(
    audio_bytes: bytes,
    mime_type: str,
    language: str = "en",
) -> dict[str, Any]:
    """Transcribe and extract clinical SBAR & triage data from Telugu/English audio."""
    lang = "te" if str(language).lower().startswith("te") else "en"
    guidelines = load_guidelines()
    disclaimer = guidelines.get(
        "standard_disclaimer",
        "MediAI provides informational clinical guidance only and does not replace a licensed doctor.",
    )

    if not audio_bytes:
        return {
            "error": "Recorded audio is empty.",
            "status_code": 400,
            "transcript": "",
            "extracted_symptoms": [],
            "extracted_vitals": _empty_voice_vitals(),
            "mentioned_medicines": [],
            "duration_and_severity": "",
            "doctor_response": "",
        }

    norm_mime = _normalize_audio_mime(mime_type)
    if norm_mime not in SUPPORTED_AUDIO_MIMES:
        return {
            "error": (
                f"Unsupported audio format '{mime_type}'. "
                "Allowed: audio/webm, audio/mp4, audio/mpeg, audio/wav, audio/ogg."
            ),
            "status_code": 400,
            "transcript": "",
            "extracted_symptoms": [],
            "extracted_vitals": _empty_voice_vitals(),
            "mentioned_medicines": [],
            "duration_and_severity": "",
            "doctor_response": "",
        }

    api_key = _get_gemini_api_key()
    if not api_key or not HAS_GENAI:
        fallback_msg = (
            "వాయిస్ ఆడియో అందింది, కానీ లైవ్ ఆడియో ట్రాన్స్‌క్రిప్షన్ కోసం GEMINI_API_KEY అవసరం. దయచేసి మీ లక్షణాలను టైప్ చేయండి లేదా ట్యాప్ కార్డులను ఉపయోగించండి."
            if lang == "te"
            else (
                "Voice recording received, but live audio transcription requires GEMINI_API_KEY. "
                "Please type your symptoms below or use the quick symptom tap cards."
            )
        )
        return {
            "transcript": "[Voice audio uploaded — configure GEMINI_API_KEY for live Telugu/English speech transcription]",
            "extracted_symptoms": [],
            "extracted_vitals": _empty_voice_vitals(),
            "mentioned_medicines": [],
            "duration_and_severity": "Audio capture recorded (offline fallback mode)",
            "doctor_response": fallback_msg,
            "recommended_specialist": "General Physician",
            "disclaimer": disclaimer,
            "source": "ambient_voice_fallback",
        }

    model_name = os.environ.get("GEMINI_MODEL", "gemini-2.5-flash")
    target_lang_label = "Telugu (తెలుగు)" if lang == "te" else "English"
    prompt = (
        "You are MediAI's ambient clinical scribe and empathetic physician assistant. "
        "Listen carefully to the patient or caregiver's Telugu or English voice recording and extract clinical SBAR details.\n\n"
        "Respond ONLY with a strict valid JSON object matching this exact schema:\n"
        "{\n"
        '  "transcript": "Clean verbatim transcription of what the patient/caregiver said (in English or Telugu as spoken)",\n'
        '  "extracted_symptoms": ["Short symptom names in English e.g. Chest Pain, Fever, Dizziness"],\n'
        '  "extracted_vitals": {\n'
        '    "bp_sys": number | null,\n'
        '    "bp_dia": number | null,\n'
        '    "glucose": number | null,\n'
        '    "age": number | null,\n'
        '    "sleep": number | null,\n'
        '    "bmi": number | null,\n'
        '    "chol": number | null\n'
        "  },\n"
        '  "mentioned_medicines": ["Any tablet or medicine names mentioned"],\n'
        '  "duration_and_severity": "Concise SBAR Situation/Background summary of duration and severity",\n'
        f'  "doctor_response": "Warm, empathetic triage response + 1 crisp clarifying question in {target_lang_label}"\n'
        "}\n"
        "Rules: Use null for any vital reading not clearly spoken in the recording. "
        "Translate colloquial Telugu clinical terms cleanly into standardized symptom labels inside extracted_symptoms."
    )

    try:
        client = genai.Client(api_key=api_key)
        audio_part = types.Part.from_bytes(data=audio_bytes, mime_type=norm_mime)
        response = client.models.generate_content(
            model=model_name,
            contents=[audio_part, prompt],
            config=types.GenerateContentConfig(
                response_mime_type="application/json",
                temperature=0.15,
            ),
        )
        raw = getattr(response, "text", None)
        if not raw:
            raise ValueError("Empty response from Gemini Multimodal Audio")

        parsed = json.loads(_strip_json_fences(raw))
        cleaned = _validate_voice_consult_payload(parsed, lang)
        if cleaned is None:
            raise ValueError("Voice consult JSON failed schema validation")

        retrieved = retrieve_clinical_context(
            " ".join([cleaned["transcript"], *cleaned["extracted_symptoms"]])
        )
        cleaned["recommended_specialist"] = retrieved.get(
            "recommended_specialist", "General Physician"
        )
        cleaned["disclaimer"] = disclaimer
        cleaned["source"] = "gemini_ambient_voice"
        return cleaned
    except Exception as exc:
        fallback_err = (
            f"ఆడియోను విశ్లేషించడంలో సమస్య ఎదురైంది ({str(exc)}). దయచేసి మళ్ళీ మాట్లాడండి లేదా టైప్ చేయండి."
            if lang == "te"
            else f"Could not transcribe audio cleanly ({str(exc)}). Please try speaking again or type your symptoms."
        )
        return {
            "error": str(exc),
            "status_code": 422,
            "transcript": "",
            "extracted_symptoms": [],
            "extracted_vitals": _empty_voice_vitals(),
            "mentioned_medicines": [],
            "duration_and_severity": "",
            "doctor_response": fallback_err,
            "disclaimer": disclaimer,
            "source": "ambient_voice_error",
        }
