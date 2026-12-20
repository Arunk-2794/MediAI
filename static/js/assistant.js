/**
 * MediAI Structured 3-Turn Doctor Triage, Emergency 108 Banner, Quick-Reply Chips & Voice Mic
 */

(function () {
    "use strict";

    const form = document.getElementById("simple-chat-form");
    const input = document.getElementById("simple-chat-input");
    const sendBtn = document.getElementById("simple-chat-send");
    const agentBtn = document.getElementById("btn-agent-consult");
    const replyArea = document.getElementById("assistant-reply-area");
    const emergencySlot = document.getElementById("emergency-banner-slot");
    const micBtn = document.getElementById("btn-voice-mic");
    const micLabel = document.getElementById("voice-mic-label");
    const voiceNote = document.getElementById("voice-status-note");

    function getLang() {
        return window.MediAI_Lang ? window.MediAI_Lang.get() : "en";
    }

    function escapeHtml(txt) {
        const d = document.createElement("div");
        d.textContent = txt == null ? "" : String(txt);
        return d.innerHTML;
    }

    async function parseJsonSafe(res) {
        const raw = await res.text();
        try {
            return raw ? JSON.parse(raw) : {};
        } catch (e) {
            return { error: raw ? raw.slice(0, 180) : `HTTP ${res.status}` };
        }
    }

    function renderEmergencyBanner(data) {
        if (!emergencySlot) return;
        const lang = getLang();
        const helpline = data.helpline || "108";
        const headline =
            lang === "te"
                ? "తక్షణ అత్యవసర వైద్య సహాయం అవసరం!"
                : "EMERGENCY WARNING — SEEK IMMEDIATE CARE";
        const callText =
            lang === "te"
                ? `ఇప్పుడే ${helpline} అత్యవసర సేవకు కాల్ చేయండి`
                : `Call ${helpline} Emergency`;

        emergencySlot.style.display = "block";
        emergencySlot.innerHTML = `
            <div class="emergency-banner-card">
                <div class="emergency-banner-header">
                    <i class="fas fa-ambulance" style="font-size:26px;"></i>
                    <span>${escapeHtml(headline)}</span>
                </div>
                <p style="font-size:17.5px; font-weight:600; margin:6px 0 14px; color:#7f1d1d;">
                    ${escapeHtml(data.message || data.analysis_text)}
                </p>
                <div class="d-flex" style="flex-wrap:wrap; gap:12px; align-items:center;">
                    <a href="tel:${escapeHtml(helpline)}" class="btn-call-108">
                        <i class="fas fa-phone-alt"></i> ${escapeHtml(callText)}
                    </a>
                    <a href="/find_doctor?specialization=${encodeURIComponent(data.recommended_specialist || "Cardiologist")}" class="btn btn-outline-secondary">
                        <i class="fas fa-hospital"></i> ${lang === "te" ? "దగ్గరలోని నిపుణులను చూడండి" : "Find Nearest Specialist"}
                    </a>
                </div>
            </div>
        `;
    }

    function clearEmergencyBanner() {
        if (emergencySlot) {
            emergencySlot.style.display = "none";
            emergencySlot.innerHTML = "";
        }
    }

    function renderStructuredImpression(imp, lang) {
        if (!imp) return "";
        const causesHtml = (imp.possible_causes || []).map((c) => `<li>${escapeHtml(c)}</li>`).join("");
        const warnHtml = (imp.warning_signs || []).map((w) => `<li>${escapeHtml(w)}</li>`).join("");
        const homeHtml = (imp.home_care || []).map((h) => `<li>${escapeHtml(h)}</li>`).join("");

        return `
            <div class="structured-impression-grid">
                <div class="impression-box">
                    <h4><i class="fas fa-search-plus text-primary mr-1"></i> ${lang === "te" ? "సంభావ్య కారణాలు" : "Possible Causes (Ranked)"}</h4>
                    <ul>${causesHtml}</ul>
                </div>
                <div class="impression-box" style="border-left:4px solid #dc2626;">
                    <h4><i class="fas fa-exclamation-triangle text-danger mr-1"></i> ${lang === "te" ? "గమనించాల్సిన హెచ్చరికలు" : "Warning Signs to Watch"}</h4>
                    <ul>${warnHtml}</ul>
                </div>
                <div class="impression-box" style="border-left:4px solid #15803d;">
                    <h4><i class="fas fa-home text-success mr-1"></i> ${lang === "te" ? "సురక్షిత ఇంటి సంరక్షణ" : "Safe Home Care Steps"}</h4>
                    <ul>${homeHtml}</ul>
                </div>
                <div class="impression-box" style="border-left:4px solid #0f766e;">
                    <h4><i class="fas fa-user-md text-primary mr-1"></i> ${lang === "te" ? "తదుపరి చర్య" : "Recommended Next Step"}</h4>
                    <p style="margin:0; font-size:15px;">${escapeHtml(imp.next_action)}</p>
                </div>
            </div>
        `;
    }

    function renderAssistantReply(userText, data) {
        if (!replyArea) return;
        const lang = getLang();

        if (data.emergency === true || data.urgency === "CRITICAL") {
            renderEmergencyBanner(data);
        } else {
            clearEmergencyBanner();
        }

        const urgency = (data.urgency_level || "Low").toLowerCase();
        const spec = data.recommended_specialist || "General Physician";
        const stage = Number(data.triage_stage || 1);

        const stageBadgeText =
            data.emergency
                ? (lang === "te" ? "అత్యవసర నిర్ధారణ" : "Emergency Alert")
                : stage >= 3
                ? (lang === "te" ? "పూర్తి వైద్య సారాంశం (3/3)" : "Complete Doctor Summary (3/3)")
                : (lang === "te" ? `డాక్టర్ ప్రశ్నలు (${stage}/3)` : `Doctor Check-in (${stage}/3)`);

        const consultText =
            lang === "te" ? `${spec} ను సంప్రదించండి` : `Find ${spec} Near You`;

        const chips = (data.extracted_symptoms || [])
            .map((s) => `<span class="symptom-chip"><i class="fas fa-check"></i> ${escapeHtml(s)}</span>`)
            .join("");

        const quickRepliesHtml = (data.quick_replies || [])
            .map(
                (qr) =>
                    `<button type="button" class="quick-reply-chip" data-reply="${escapeHtml(qr)}">${escapeHtml(qr)}</button>`
            )
            .join("");

        const impressionHtml = renderStructuredImpression(data.structured_impression, lang);

        replyArea.innerHTML = `
            <div class="simple-ai-card urgency-${escapeHtml(urgency)}">
                <div class="d-flex justify-content-between align-items-center mb-2" style="flex-wrap:wrap; gap:8px;">
                    <span class="badge ${data.emergency ? 'badge-danger' : stage >= 3 ? 'badge-success' : 'badge-info'}">
                        ${escapeHtml(stageBadgeText)}
                    </span>
                    <span class="text-muted" style="font-size:14px;">
                        ${lang === "te" ? "మీరు తెలిపినది:" : "You said:"} "${escapeHtml(userText)}"
                    </span>
                </div>

                <p style="font-size:18px; font-weight:500; margin:8px 0 12px; color:#0f172a;">
                    ${escapeHtml(data.analysis_text)}
                </p>

                ${impressionHtml}

                ${quickRepliesHtml ? `<div class="quick-reply-chips">${quickRepliesHtml}</div>` : ""}

                ${chips ? `<div class="d-flex mb-3 mt-2" style="flex-wrap:wrap; gap:8px;">${chips}</div>` : ""}

                <div class="d-flex mb-3" style="flex-wrap:wrap; gap:10px;">
                    <a href="/find_doctor?specialization=${encodeURIComponent(spec)}" class="btn btn-primary">
                        <i class="fas fa-user-md"></i> ${escapeHtml(consultText)}
                    </a>
                    <a href="/predict" class="btn btn-outline-primary">
                        <i class="fas fa-heartbeat"></i> ${lang === "te" ? "3-దశల ఆరోగ్య పరీక్ష" : "Run 3-Step Checkup"}
                    </a>
                </div>

                <div class="ai-disclaimer">
                    <i class="fas fa-info-circle" style="margin-top:3px;"></i>
                    <span>${escapeHtml(data.disclaimer)}</span>
                </div>
            </div>
        `;
    }

    async function askAssistant(message, resetTriage = false) {
        const trimmed = (message || "").trim();
        if (!trimmed) return;
        const lang = getLang();

        if (sendBtn) sendBtn.disabled = true;
        if (replyArea) {
            replyArea.innerHTML = `
                <div class="simple-ai-card">
                    <i class="fas fa-spinner fa-spin text-primary mr-2"></i>
                    ${lang === "te" ? "దయచేసి వేచి ఉండండి, డాక్టర్ అంచనా సిద్ధమవుతోంది..." : "Reviewing your symptoms..."}
                </div>
            `;
        }

        try {
            const res = await fetch("/api/chat", {
                method: "POST",
                headers: { "Content-Type": "application/json" },
                body: JSON.stringify({
                    message: trimmed,
                    language: lang,
                    reset_triage: resetTriage,
                }),
            });
            const data = await parseJsonSafe(res);
            if (!res.ok) {
                renderAssistantReply(trimmed, {
                    analysis_text: data.error || data.message || "Unable to respond right now. Please try again.",
                    urgency_level: "Low",
                    recommended_specialist: "General Physician",
                    extracted_symptoms: [],
                    quick_replies: [],
                    disclaimer: "MediAI provides informational guidance only.",
                });
                return;
            }
            renderAssistantReply(trimmed, data);
        } catch (err) {
            renderAssistantReply(trimmed, {
                analysis_text:
                    lang === "te"
                        ? "నెట్‌వర్క్ సమస్య ఏర్పడింది. దయచేసి మళ్ళీ ప్రయత్నించండి."
                        : "Network error. Please check your connection and try again.",
                urgency_level: "Low",
                recommended_specialist: "General Physician",
                extracted_symptoms: [],
                quick_replies: [],
                disclaimer: "MediAI provides informational guidance only.",
            });
        } finally {
            if (sendBtn) sendBtn.disabled = false;
        }
    }

    if (form) {
        form.addEventListener("submit", function (e) {
            e.preventDefault();
            const val = input ? input.value : "";
            if (input) input.value = "";
            askAssistant(val, false);
        });
    }

    function renderAgentConsultResult(userText, data) {
        if (!replyArea) return;
        const lang = getLang();
        const steps = Array.isArray(data.agent_steps) ? data.agent_steps : [];
        const docs = Array.isArray(data.matched_doctors) ? data.matched_doctors : [];
        const warnings = Array.isArray(data.medication_warnings) ? data.medication_warnings : [];
        const spec = data.recommended_specialist || "General Physician";

        const hitlHtml = data.needs_physician_review
            ? `<div class="hitl-verification-banner" style="margin-top:10px; margin-bottom:12px;">
                    <div>
                        <span class="hitl-pill"><i class="fas fa-user-shield"></i> ${
                            lang === "te" ? "డాక్టర్ పరిశీలనకు పంపబడింది" : "Queued for Doctor Verification"
                        }${data.review_id ? " (#" + escapeHtml(data.review_id) + ")" : ""}</span>
                        <div style="font-size:14px; margin-top:6px;">${escapeHtml(data.flag_reason || "")}</div>
                    </div>
               </div>`
            : "";

        const stepsHtml = steps.length
            ? `<details class="agent-trace-details" open>
                    <summary class="agent-trace-summary">
                        <span><i class="fas fa-project-diagram text-primary mr-2"></i> ${
                            lang === "te" ? "AI ఏజెంట్ విశ్లేషణ దశలు" : "AI Agent Reasoning Steps"
                        } (${steps.length})</span>
                        <span class="text-muted" style="font-size:13px;">${escapeHtml(data.source || "agent")}</span>
                    </summary>
                    <div class="agent-trace-timeline">
                        ${steps
                            .map(
                                (s) => `
                            <div class="agent-step-card">
                                <strong>${escapeHtml((s.step ? s.step + ". " : "") + (s.label || s.tool || "Step"))}</strong>
                                ${s.reason ? `<div style="font-size:13.5px; color:#475569;">${escapeHtml(s.reason)}</div>` : ""}
                                <div style="font-size:13.5px; color:#0f766e; margin-top:3px;">${escapeHtml(s.summary || "")}</div>
                            </div>`
                            )
                            .join("")}
                    </div>
               </details>`
            : "";

        const warnHtml = warnings.length
            ? `<div class="med-safety-alert mt-3">
                    <strong><i class="fas fa-exclamation-triangle mr-1"></i> Medication Safety Alerts:</strong>
                    <ul style="margin:6px 0 0; padding-left:18px;">
                        ${warnings.map((w) => `<li>${escapeHtml(w)}</li>`).join("")}
                    </ul>
               </div>`
            : "";

        const docsHtml = docs.length
            ? `<div class="mt-3" style="font-size:14.5px;">
                    <strong><i class="fas fa-user-md text-primary mr-1"></i> ${
                        lang === "te" ? "సూచించిన డాక్టర్లు:" : "Top Matched Doctors:"
                    }</strong>
                    <ul style="margin:4px 0 0; padding-left:18px;">
                        ${docs
                            .slice(0, 3)
                            .map((d) => {
                                const docName = d["Doctor Name"] || d.Name || d.name || "Specialist";
                                const docSpec = d["Doctor Specialization"] || d.Specialization || d.specialization || spec;
                                const docLoc = d["Hospital Location"] || d.City || d.city || d.Hospital || "";
                                const docRating = d.Rating || d.rating || "";
                                return `<li><strong>${escapeHtml(docName)}</strong> (${escapeHtml(docSpec)})${docLoc ? " — " + escapeHtml(docLoc) : ""}${docRating ? ", Rating " + escapeHtml(docRating) : ""}</li>`;
                            })
                            .join("")}
                    </ul>
               </div>`
            : "";

        replyArea.innerHTML = `
            <div class="simple-ai-card">
                <div class="d-flex justify-content-between align-items-center mb-2" style="flex-wrap:wrap; gap:8px;">
                    <span class="badge badge-info"><i class="fas fa-robot mr-1"></i> ${
                        lang === "te" ? "స్వయంచాలక AI కేర్ ప్యాకేజీ" : "Autonomous Multi-Tool Clinical Care Package"
                    }</span>
                    <span class="text-muted" style="font-size:13.5px;">"${escapeHtml(userText)}"</span>
                </div>
                ${hitlHtml}
                <p style="font-size:17px; font-weight:500; margin:8px 0 10px; color:#0f172a;">
                    ${escapeHtml(data.summary || "")}
                </p>
                ${warnHtml}
                ${docsHtml}
                ${stepsHtml}
                <div class="d-flex mt-3" style="flex-wrap:wrap; gap:10px;">
                    <a href="/find_doctor?specialization=${encodeURIComponent(spec)}" class="btn btn-primary">
                        <i class="fas fa-user-md"></i> ${lang === "te" ? `${spec} ను సంప్రదించండి` : `Consult ${spec}`}
                    </a>
                    <a href="/doctor_brief" class="btn btn-outline-primary">
                        <i class="fas fa-file-medical-alt"></i> ${lang === "te" ? "SBAR డాక్టర్ సారాంశం" : "Open SBAR Brief"}
                    </a>
                </div>
            </div>
        `;
    }

    async function runAgentConsult() {
        const val = (input ? input.value : "").trim() || "Run full clinical assessment, safety check, specialist match, and SBAR brief.";
        const lang = getLang();
        if (agentBtn) agentBtn.disabled = true;
        if (replyArea) {
            replyArea.innerHTML = `
                <div class="simple-ai-card">
                    <i class="fas fa-spinner fa-spin text-primary mr-2"></i>
                    ${lang === "te" ? "AI కేర్ ఏజెంట్ అన్ని పరీక్షలు నిర్వహిస్తోంది..." : "Autonomous AI Clinical Agent running multi-tool assessment..."}
                </div>
            `;
        }
        try {
            const res = await fetch("/api/agent/consult", {
                method: "POST",
                headers: { "Content-Type": "application/json" },
                body: JSON.stringify({ message: val, language: lang }),
            });
            const data = await parseJsonSafe(res);
            if (res.ok) {
                renderAgentConsultResult(val, data);
            } else {
                replyArea.innerHTML = `<div class="mediai-alert alert-danger">${escapeHtml(data.error || data.message || "Agent consultation failed.")}</div>`;
            }
        } catch (err) {
            replyArea.innerHTML = `<div class="mediai-alert alert-danger">Network error running AI Clinical Agent.</div>`;
        } finally {
            if (agentBtn) agentBtn.disabled = false;
        }
    }

    if (agentBtn) {
        agentBtn.addEventListener("click", runAgentConsult);
    }

    // Event delegation for clickable Quick-Reply Chips
    if (replyArea) {
        replyArea.addEventListener("click", function (e) {
            const chip = e.target.closest(".quick-reply-chip");
            if (!chip) return;
            const replyText = chip.getAttribute("data-reply") || "";
            if (!replyText) return;

            if (replyText === "Consult specialist" || replyText === "వైద్యులను చూడండి") {
                const docLink = replyArea.querySelector('a[href^="/find_doctor"]');
                if (docLink) window.location.href = docLink.getAttribute("href");
                return;
            }
            if (replyText === "Start new symptom check" || replyText === "కొత్త లక్షణం పరీక్షించండి") {
                fetch("/api/chat/reset", { method: "POST" }).then(() => {
                    clearEmergencyBanner();
                    replyArea.innerHTML = "";
                    if (input) input.focus();
                });
                return;
            }

            askAssistant(replyText, false);
        });
    }

    // Tap-to-Ask Symptom Cards (start a fresh 3-turn triage)
    document.querySelectorAll(".tap-symptom-card").forEach(function (card) {
        card.addEventListener("click", function () {
            const lang = getLang();
            const msg =
                lang === "te"
                    ? card.getAttribute("data-te-msg")
                    : card.getAttribute("data-en-msg");
            if (input) input.value = "";
            askAssistant(msg, true);
        });
    });

    // Web Speech API Voice Mic (en-IN / te-IN)
    const SpeechRecognition = window.SpeechRecognition || window.webkitSpeechRecognition;
    let recognition = null;
    let isListening = false;

    if (micBtn) {
        micBtn.addEventListener("click", function () {
            const lang = getLang();
            if (!SpeechRecognition) {
                if (voiceNote) {
                    voiceNote.style.display = "block";
                    voiceNote.textContent =
                        lang === "te"
                            ? "ఈ బ్రౌజర్‌లో వాయిస్ మైక్ సపోర్ట్ లేదు. దయచేసి టైప్ చేయండి లేదా కార్డ్‌ను నొక్కండి."
                            : "Voice mic is not supported in this browser. Please tap a card above or type your symptoms.";
                }
                return;
            }

            if (isListening && recognition) {
                recognition.stop();
                return;
            }

            recognition = new SpeechRecognition();
            recognition.lang = lang === "te" ? "te-IN" : "en-IN";
            recognition.interimResults = false;
            recognition.maxAlternatives = 1;

            recognition.onstart = function () {
                isListening = true;
                micBtn.classList.add("listening");
                if (micLabel) {
                    micLabel.textContent = lang === "te" ? "వింటోంది..." : "Listening...";
                }
                if (voiceNote) {
                    voiceNote.style.display = "block";
                    voiceNote.textContent =
                        lang === "te"
                            ? "తెలుగులో మాట్లాడండి..."
                            : "Speak clearly in English (India)...";
                }
            };

            recognition.onresult = function (event) {
                const transcript = event.results?.[0]?.[0]?.transcript || "";
                if (transcript) {
                    askAssistant(transcript, false);
                }
            };

            recognition.onerror = function () {
                if (voiceNote) {
                    voiceNote.style.display = "block";
                    voiceNote.textContent =
                        lang === "te"
                            ? "వాయిస్ వినిపించలేదు. మళ్ళీ ప్రయత్నించండి."
                            : "Could not hear clearly. Please try again or tap a symptom card.";
                }
            };

            recognition.onend = function () {
                isListening = false;
                micBtn.classList.remove("listening");
                if (micLabel) {
                    micLabel.textContent = getLang() === "te" ? "మాట్లాడండి" : "Speak";
                }
            };

            recognition.start();
        });
    }

    // Home Lab Report Upload Modal (Auto-Read)
    const labModal = document.getElementById("home-lab-modal");
    const openLabBtn = document.getElementById("btn-home-lab-upload");
    const closeLabBtn = document.getElementById("btn-close-home-lab");
    const cancelLabBtn = document.getElementById("btn-cancel-home-lab");
    const selectLabBtn = document.getElementById("btn-select-home-lab");
    const labFileInput = document.getElementById("home-lab-file");
    const labDropzone = document.getElementById("home-lab-dropzone");
    const labStatus = document.getElementById("home-lab-status");
    const labResults = document.getElementById("home-lab-results");
    const gotoWizardBtn = document.getElementById("btn-goto-wizard-prefilled");

    if (openLabBtn && labModal) {
        openLabBtn.addEventListener("click", function () {
            labModal.classList.add("open");
        });
    }
    [closeLabBtn, cancelLabBtn].forEach(function (b) {
        if (b && labModal) {
            b.addEventListener("click", function () {
                labModal.classList.remove("open");
            });
        }
    });

    async function uploadHomeLabReport(file) {
        if (!file || !labStatus) return;
        const lang = getLang();
        labStatus.innerHTML =
            '<i class="fas fa-spinner fa-spin text-primary mr-1"></i> ' +
            (lang === "te" ? "రిపోర్ట్‌ను చదువుతున్నాము..." : "Reading lab report with Gemini Vision...");
        if (selectLabBtn) selectLabBtn.disabled = true;

        const formData = new FormData();
        formData.append("report_file", file);

        try {
            const res = await fetch("/api/analyze_report", { method: "POST", body: formData });
            const rawTxt = await res.text();
            let data = {};
            try { data = rawTxt ? JSON.parse(rawTxt) : {}; } catch (e) { data = { error: `HTTP ${res.status}` }; }

            if (!res.ok) {
                labStatus.innerHTML = `<span class="text-danger font-weight-bold">${escapeHtml(
                    data.error || data.message || "Unable to read report."
                )}</span>`;
                if (labResults) labResults.style.display = "none";
                return;
            }

            sessionStorage.setItem(
                "mediai_prefill_vitals",
                JSON.stringify({
                    extracted_vitals: data.extracted_vitals || {},
                    abnormal_markers: data.abnormal_markers || [],
                })
            );

            labStatus.innerHTML = `<span class="text-success font-weight-bold"><i class="fas fa-check-circle mr-1"></i> ${
                lang === "te" ? "రిపోర్ట్ చదవడం పూర్తయింది!" : "Lab report read successfully!"
            }</span>`;

            if (gotoWizardBtn) gotoWizardBtn.style.display = "inline-flex";

            if (labResults) {
                labResults.style.display = "block";
                const markers = data.abnormal_markers || [];
                if (markers.length > 0) {
                    labResults.className = "abnormal-markers-card";
                    labResults.innerHTML = `
                        <div style="font-weight:700; color:#9a3412;">
                            <i class="fas fa-exclamation-triangle mr-1"></i>
                            ${lang === "te" ? "గమనించాల్సిన విలువలు" : "Abnormal Lab Values Found"} (${markers.length})
                        </div>
                        ${markers
                            .map(
                                (m) => `
                            <div class="abnormal-marker-row">
                                <strong>${escapeHtml(m.marker)}:</strong> ${escapeHtml(m.value)}
                                <span class="text-muted">(${escapeHtml(m.reference_range)})</span>
                                <div>${escapeHtml(m.summary)}</div>
                            </div>`
                            )
                            .join("")}
                    `;
                } else {
                    labResults.className = "mediai-alert alert-success";
                    labResults.innerHTML =
                        lang === "te"
                            ? "<span>ప్రమాదకరమైన అసాధారణ విలువలు కనిపించలేదు. 3-దశల పరీక్షకు కొనసాగవచ్చు.</span>"
                            : "<span>No abnormal markers flagged. Continue to the 3-Step Checkup with auto-filled values.</span>";
                }
            }
        } catch (err) {
            labStatus.innerHTML = '<span class="text-danger">Network error while uploading report.</span>';
        } finally {
            if (selectLabBtn) selectLabBtn.disabled = false;
        }
    }

    if (selectLabBtn && labFileInput) {
        selectLabBtn.addEventListener("click", function () { labFileInput.click(); });
        labFileInput.addEventListener("change", function () {
            if (labFileInput.files?.[0]) uploadHomeLabReport(labFileInput.files[0]);
        });
    }
    if (labDropzone) {
        labDropzone.addEventListener("dragover", function (e) { e.preventDefault(); labDropzone.classList.add("dragover"); });
        labDropzone.addEventListener("dragleave", function () { labDropzone.classList.remove("dragover"); });
        labDropzone.addEventListener("drop", function (e) {
            e.preventDefault();
            labDropzone.classList.remove("dragover");
            if (e.dataTransfer?.files?.[0]) uploadHomeLabReport(e.dataTransfer.files[0]);
        });
    }
})();


// ==================== MEDICINE & PRESCRIPTION SAFETY SCANNER ====================
(function () {
    const medModal = document.getElementById("med-scanner-modal");
    const openMedBtn = document.getElementById("btn-open-med-scanner");
    const closeMedBtn = document.getElementById("btn-close-med-modal");
    const cancelMedBtn = document.getElementById("btn-cancel-med-modal");
    const selectMedBtn = document.getElementById("btn-select-med-file");
    const medFileInput = document.getElementById("med-scan-file");
    const medDropzone = document.getElementById("med-scan-dropzone");
    const medStatus = document.getElementById("med-scan-status");
    const medResults = document.getElementById("med-scan-results");

    function getLang() {
        return window.MediAI_Lang ? window.MediAI_Lang.get() : "en";
    }

    function esc(t) {
        const d = document.createElement("div");
        d.textContent = t == null ? "" : String(t);
        return d.innerHTML;
    }

    if (openMedBtn && medModal) {
        openMedBtn.addEventListener("click", () => medModal.classList.add("open"));
    }
    [closeMedBtn, cancelMedBtn].forEach((b) => {
        if (b && medModal) b.addEventListener("click", () => medModal.classList.remove("open"));
    });

    async function scanMedicineFile(file) {
        if (!file || !medStatus) return;
        const lang = getLang();
        medStatus.innerHTML =
            '<i class="fas fa-spinner fa-spin text-primary mr-1"></i> ' +
            (lang === "te" ? "మందుల వివరాలు & భద్రతా తనిఖీ జరుగుతోంది..." : "Scanning medicines & checking safety interactions...");
        if (selectMedBtn) selectMedBtn.disabled = true;

        const formData = new FormData();
        formData.append("medicine_file", file);
        formData.append("language", lang);

        try {
            const res = await fetch("/api/scan_medicine", { method: "POST", body: formData });
            const rawTxt = await res.text();
            let data = {};
            try { data = rawTxt ? JSON.parse(rawTxt) : {}; } catch (e) { data = { error: `HTTP ${res.status}` }; }

            if (!res.ok) {
                medStatus.innerHTML = `<span class="text-danger font-weight-bold">${esc(
                    data.error || data.message || "Unable to scan medicine."
                )}</span>`;
                if (medResults) medResults.style.display = "none";
                return;
            }

            const meds = data.medicines || [];
            const warnings = data.interaction_warnings || [];
            medStatus.innerHTML = `<span class="text-success font-weight-bold"><i class="fas fa-check-circle mr-1"></i> ${
                lang === "te" ? `${meds.length} మందు(లు) గుర్తించబడ్డాయి.` : `Identified ${meds.length} medicine(s).`
            }</span>`;

            if (medResults) {
                medResults.style.display = "block";

                const alertHtml =
                    warnings.length > 0
                        ? `<div class="med-safety-alert">
                                <div style="font-weight:800; font-size:16px; margin-bottom:6px;">
                                    <i class="fas fa-exclamation-triangle mr-1"></i>
                                    ${lang === "te" ? "భద్రతా & ఆరోగ్య పరిస్థితి హెచ్చరిక" : "Safety & Condition Alert"}
                                </div>
                                <ul style="margin:0; padding-left:18px; font-size:15px;">
                                    ${warnings.map((w) => `<li>${esc(w)}</li>`).join("")}
                                </ul>
                           </div>`
                        : "";

                const cardsHtml =
                    meds.length > 0
                        ? `<div class="med-cards-grid">
                                ${meds
                                    .map(
                                        (m) => `
                                    <div class="med-item-card">
                                        <div class="d-flex justify-content-between align-items-start mb-2" style="flex-wrap:wrap; gap:8px;">
                                            <div>
                                                <div style="font-size:18px; font-weight:800; color:#0f172a;">${esc(m.name)}</div>
                                                <div style="font-size:13.5px; color:#526377;">${esc(m.generic_salt)}</div>
                                            </div>
                                            <span class="med-food-badge">
                                                <i class="fas fa-utensils"></i> ${esc(m.food_instruction)}
                                            </span>
                                        </div>
                                        <p style="margin:4px 0 6px; font-size:15.5px;">
                                            <strong>${lang === "te" ? "ఉపయోగం:" : "Purpose:"}</strong> ${esc(m.purpose)}
                                        </p>
                                        <p style="margin:0 0 6px; font-size:15px; color:#334155;">
                                            <strong>${lang === "te" ? "మోతాదు:" : "Schedule:"}</strong> ${esc(m.dosage_schedule)}
                                        </p>
                                        ${
                                            m.common_side_effects && m.common_side_effects.length > 0
                                                ? `<div style="font-size:14px; color:#526377;">
                                                        <strong>${lang === "te" ? "సాధారణ దుష్ప్రభావాలు:" : "Side Effects:"}</strong> ${esc(
                                                            m.common_side_effects.join(", ")
                                                        )}
                                                   </div>`
                                                : ""
                                        }
                                    </div>`
                                    )
                                    .join("")}
                           </div>`
                        : `<div class="mediai-alert alert-info"><span>${
                              lang === "te" ? "మందుల పేరు స్పష్టంగా కనిపించలేదు." : "No medicine names were clearly readable."
                          }</span></div>`;

                const noteHtml = data.pharmacist_note
                    ? `<div class="ai-disclaimer mt-3">
                            <i class="fas fa-user-md" style="margin-top:3px;"></i>
                            <span>${esc(data.pharmacist_note)}</span>
                       </div>`
                    : "";

                medResults.innerHTML = alertHtml + cardsHtml + noteHtml;
            }
        } catch (err) {
            medStatus.innerHTML = '<span class="text-danger">Network error while scanning medicine.</span>';
        } finally {
            if (selectMedBtn) selectMedBtn.disabled = false;
        }
    }

    if (selectMedBtn && medFileInput) {
        selectMedBtn.addEventListener("click", () => medFileInput.click());
        medFileInput.addEventListener("change", () => {
            if (medFileInput.files?.[0]) scanMedicineFile(medFileInput.files[0]);
        });
    }
    if (medDropzone) {
        medDropzone.addEventListener("dragover", (e) => { e.preventDefault(); medDropzone.classList.add("dragover"); });
        medDropzone.addEventListener("dragleave", () => medDropzone.classList.remove("dragover"));
        medDropzone.addEventListener("drop", (e) => {
            e.preventDefault();
            medDropzone.classList.remove("dragover");
            if (e.dataTransfer?.files?.[0]) scanMedicineFile(e.dataTransfer.files[0]);
        });
    }

    // ==================== AMBIENT VOICE-TO-SBAR RECORDER (MediaRecorder) ====================
    const replyArea = document.getElementById("assistant-reply-area");
    const emergencySlot = document.getElementById("emergency-banner-slot");
    const recConsultBtn = document.getElementById("btn-voice-consult");
    const stopConsultBtn = document.getElementById("btn-voice-consult-stop");
    const recTimerBadge = document.getElementById("voice-consult-timer");

    let activeRecorder = null;
    let activeStream = null;
    let recordedChunks = [];
    let recTimerInterval = null;
    let recSeconds = 0;

    function formatTimer(sec) {
        const mm = String(Math.floor(sec / 60)).padStart(2, "0");
        const ss = String(sec % 60).padStart(2, "0");
        return `REC ${mm}:${ss} / 01:00`;
    }

    function stopRecordingTracks() {
        if (recTimerInterval) {
            clearInterval(recTimerInterval);
            recTimerInterval = null;
        }
        if (activeStream) {
            activeStream.getTracks().forEach((t) => t.stop());
            activeStream = null;
        }
        if (recConsultBtn) recConsultBtn.style.display = "";
        if (stopConsultBtn) stopConsultBtn.style.display = "none";
        if (recTimerBadge) recTimerBadge.style.display = "none";
    }

    function renderAmbientVoiceResult(data) {
        if (!replyArea) return;
        const lang = getLang();

        if (data.emergency === true || data.urgency === "CRITICAL") {
            if (emergencySlot) {
                emergencySlot.style.display = "block";
                emergencySlot.innerHTML = `
                    <div class="emergency-banner-card">
                        <div class="emergency-banner-header">
                            <i class="fas fa-ambulance" style="font-size:26px;"></i>
                            <span>${lang === "te" ? "తక్షణ అత్యవసర హెచ్చరిక!" : "EMERGENCY WARNING DETECTED IN VOICE CONSULT"}</span>
                        </div>
                        <p style="font-size:17px; font-weight:600; color:#7f1d1d;">
                            ${esc(data.emergency_message || data.doctor_response)}
                        </p>
                        <a href="tel:${esc(data.helpline || "108")}" class="btn-call-108">
                            <i class="fas fa-phone-alt"></i> Call ${esc(data.helpline || "108")} Emergency
                        </a>
                    </div>
                `;
            }
        }

        const symptoms = Array.isArray(data.extracted_symptoms) ? data.extracted_symptoms : [];
        const meds = Array.isArray(data.mentioned_medicines) ? data.mentioned_medicines : [];
        const vitals = data.extracted_vitals || {};
        const vitalBadges = [];
        if (vitals.bp_sys && vitals.bp_dia) vitalBadges.push(`BP: ${vitals.bp_sys}/${vitals.bp_dia} mmHg`);
        if (vitals.glucose) vitalBadges.push(`Sugar: ${vitals.glucose} mg/dL`);
        if (vitals.age) vitalBadges.push(`Age: ${vitals.age}`);
        if (vitals.sleep) vitalBadges.push(`Sleep: ${vitals.sleep} hrs`);

        const spec = data.recommended_specialist || "General Physician";

        replyArea.innerHTML = `
            <div class="simple-ai-card">
                <div class="d-flex justify-content-between align-items-center mb-2" style="flex-wrap:wrap; gap:8px;">
                    <span class="badge badge-info"><i class="fas fa-microphone-alt mr-1"></i> ${
                        lang === "te" ? "వాయిస్ నుండి SBAR సారాంశం" : "Ambient Voice-to-SBAR Consult"
                    }</span>
                    <small class="text-muted">${esc(data.duration_and_severity || "")}</small>
                </div>

                <div style="background:#ffffff; border:1px solid #dce5e3; border-radius:10px; padding:10px 14px; margin-bottom:12px;">
                    <div style="font-size:12.5px; font-weight:700; color:#526377; text-transform:uppercase;">
                        ${lang === "te" ? "మీరు మాట్లాడినది (ట్రాన్స్‌క్రిప్ట్):" : "Captured Transcript:"}
                    </div>
                    <div style="font-size:15.5px; color:#0f172a; margin-top:3px;">"${esc(data.transcript || "")}"</div>
                </div>

                <p style="font-size:17.5px; font-weight:500; margin:8px 0 12px; color:#0f172a;">
                    ${esc(data.doctor_response || "")}
                </p>

                ${
                    symptoms.length || vitalBadges.length || meds.length
                        ? `<div class="d-flex mb-3" style="flex-wrap:wrap; gap:8px;">
                            ${symptoms.map((s) => `<span class="symptom-chip"><i class="fas fa-notes-medical"></i> ${esc(s)}</span>`).join("")}
                            ${vitalBadges.map((v) => `<span class="symptom-chip" style="background:#e0f2fe; color:#075985;"><i class="fas fa-heartbeat"></i> ${esc(v)}</span>`).join("")}
                            ${meds.map((m) => `<span class="symptom-chip" style="background:#fef3c7; color:#92400e;"><i class="fas fa-pills"></i> ${esc(m)}</span>`).join("")}
                           </div>`
                        : ""
                }

                <div class="d-flex mb-3" style="flex-wrap:wrap; gap:10px;">
                    <a href="/doctor_brief" class="btn btn-primary">
                        <i class="fas fa-file-medical-alt"></i> ${lang === "te" ? "SBAR డాక్టర్ బ్రీఫ్ చూడండి" : "Open Auto-Filled SBAR Brief"}
                    </a>
                    <a href="/find_doctor?specialization=${encodeURIComponent(spec)}" class="btn btn-outline-primary">
                        <i class="fas fa-user-md"></i> ${lang === "te" ? `${spec} ను చూడండి` : `Consult ${spec}`}
                    </a>
                </div>

                ${
                    data.disclaimer
                        ? `<div class="ai-disclaimer"><i class="fas fa-info-circle" style="margin-top:3px;"></i><span>${esc(data.disclaimer)}</span></div>`
                        : ""
                }
            </div>
        `;
    }

    async function uploadVoiceConsultBlob(audioBlob, mimeType) {
        const lang = getLang();
        if (replyArea) {
            replyArea.innerHTML = `
                <div class="simple-ai-card">
                    <i class="fas fa-spinner fa-spin text-primary mr-2"></i>
                    ${lang === "te" ? "వాయిస్ రికార్డింగ్‌ను విశ్లేషిస్తోంది..." : "Transcribing voice consult & extracting SBAR details..."}
                </div>
            `;
        }
        const fd = new FormData();
        const ext = (mimeType || "").includes("ogg")
            ? "ogg"
            : (mimeType || "").includes("mp4")
            ? "mp4"
            : (mimeType || "").includes("wav")
            ? "wav"
            : "webm";
        fd.append("audio_file", audioBlob, `voice_consult.${ext}`);
        fd.append("language", lang);

        try {
            const res = await fetch("/api/voice_consult", { method: "POST", body: fd });
            const rawTxt = await res.text();
            let data = {};
            try { data = rawTxt ? JSON.parse(rawTxt) : {}; } catch (e) { data = { error: `HTTP ${res.status}` }; }
            if (!res.ok) {
                replyArea.innerHTML = `<div class="mediai-alert alert-danger">${esc(data.error || data.message || "Voice consult failed.")}</div>`;
                return;
            }
            renderAmbientVoiceResult(data);
        } catch (err) {
            replyArea.innerHTML = `<div class="mediai-alert alert-danger">Network error uploading voice consult.</div>`;
        }
    }

    if (recConsultBtn) {
        recConsultBtn.addEventListener("click", async function () {
            const lang = getLang();
            if (!navigator.mediaDevices || !navigator.mediaDevices.getUserMedia || typeof MediaRecorder === "undefined") {
                if (replyArea) {
                    replyArea.innerHTML = `<div class="mediai-alert alert-warning">${
                        lang === "te"
                            ? "ఈ బ్రౌజర్‌లో ఆడియో రికార్డింగ్ సపోర్ట్ లేదు. దయచేసి Chrome/Edge ఉపయోగించండి."
                            : "Audio recording is not supported in this browser. Please use Chrome or Edge."
                    }</div>`;
                }
                return;
            }
            try {
                activeStream = await navigator.mediaDevices.getUserMedia({ audio: true });
                const preferredMimes = ["audio/webm;codecs=opus", "audio/webm", "audio/ogg;codecs=opus", "audio/mp4"];
                const chosenMime = preferredMimes.find((m) => MediaRecorder.isTypeSupported(m)) || "";
                activeRecorder = chosenMime ? new MediaRecorder(activeStream, { mimeType: chosenMime }) : new MediaRecorder(activeStream);
                recordedChunks = [];
                recSeconds = 0;

                activeRecorder.ondataavailable = (ev) => {
                    if (ev.data && ev.data.size > 0) recordedChunks.push(ev.data);
                };
                activeRecorder.onstop = () => {
                    const outMime = activeRecorder?.mimeType || "audio/webm";
                    const blob = new Blob(recordedChunks, { type: outMime });
                    stopRecordingTracks();
                    if (blob.size > 0) {
                        uploadVoiceConsultBlob(blob, outMime);
                    }
                };

                activeRecorder.start(250);
                recConsultBtn.style.display = "none";
                if (stopConsultBtn) stopConsultBtn.style.display = "inline-flex";
                if (recTimerBadge) {
                    recTimerBadge.style.display = "inline-flex";
                    recTimerBadge.textContent = formatTimer(0);
                }

                recTimerInterval = setInterval(() => {
                    recSeconds += 1;
                    if (recTimerBadge) recTimerBadge.textContent = formatTimer(recSeconds);
                    if (recSeconds >= 60 && activeRecorder && activeRecorder.state === "recording") {
                        activeRecorder.stop();
                    }
                }, 1000);
            } catch (err) {
                stopRecordingTracks();
                if (replyArea) {
                    replyArea.innerHTML = `<div class="mediai-alert alert-warning">${
                        lang === "te"
                            ? "మైక్రోఫోన్ అనుమతి నిరాకరించబడింది."
                            : "Microphone access was denied. Please allow mic permissions to record."
                    }</div>`;
                }
            }
        });
    }

    if (stopConsultBtn) {
        stopConsultBtn.addEventListener("click", function () {
            if (activeRecorder && activeRecorder.state === "recording") {
                activeRecorder.stop();
            }
        });
    }
})();
