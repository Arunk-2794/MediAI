/**
 * MediAI Smart Assistant & Telemetry Workspace Controller (assistant.js)
 */

(function () {
    "use strict";

    const chatThread = document.getElementById("chat-thread");
    const chatForm = document.getElementById("chat-form");
    const chatInput = document.getElementById("chat-input");
    const chatSendBtn = document.getElementById("chat-send-btn");
    const symptomsBar = document.getElementById("extracted-symptoms-bar");
    const scheduleBtn = document.getElementById("btn-schedule-consultation");
    const headerSpecialist = document.getElementById("header-specialist-name");
    const msgCountEl = document.getElementById("sidebar-msg-count");

    let currentInsights = window.MEDIAI_INITIAL_INSIGHTS || {
        symptom_pattern: { label: "Fatigue, Cough, Mild Fever", weight: 78 },
        clinical_context: { label: "Febrile & Systemic Viral Syndrome", weight: 84 },
        risk_assessment: { label: "Low Priority", urgency: "Low", weight: 34 },
    };

    function escapeHtml(text) {
        const div = document.createElement("div");
        div.textContent = text == null ? "" : String(text);
        return div.innerHTML;
    }

    function formatTimeNow() {
        const now = new Date();
        return now.toLocaleTimeString([], { hour: "2-digit", minute: "2-digit" });
    }

    function scrollToBottom() {
        if (chatThread) {
            chatThread.scrollTop = chatThread.scrollHeight;
        }
    }

    function updateMessageCount() {
        if (msgCountEl && chatThread) {
            const count = chatThread.querySelectorAll(".chat-msg").length;
            msgCountEl.textContent = count;
        }
    }

    function updateVitalStatusTag(el, state, label) {
        if (!el) return;
        el.className = "vital-status-tag " + state;
        el.textContent = label;
    }

    function refreshVitalStatuses(bpm, bpSys, bpDia, glucose) {
        if (bpm != null) {
            const b = Number(bpm);
            const bpmTag = document.getElementById("status-bpm");
            if (b >= 100 || b < 55) updateVitalStatusTag(bpmTag, "watch", "Monitor");
            else updateVitalStatusTag(bpmTag, "optimal", "Normal");
        }
        if (bpSys != null && bpDia != null) {
            const sys = Number(bpSys);
            const dia = Number(bpDia);
            const bpTag = document.getElementById("status-bp");
            if (sys >= 140 || dia >= 90) updateVitalStatusTag(bpTag, "alert", "High");
            else if (sys >= 125 || dia >= 82) updateVitalStatusTag(bpTag, "watch", "Elevated");
            else updateVitalStatusTag(bpTag, "optimal", "Optimal");
        }
        if (glucose != null) {
            const g = Number(glucose);
            const gTag = document.getElementById("status-glucose");
            if (g >= 126) updateVitalStatusTag(gTag, "alert", "High");
            else if (g >= 100) updateVitalStatusTag(gTag, "watch", "Borderline");
            else updateVitalStatusTag(gTag, "optimal", "Normal");
        }
    }

    function updateSpecialistTarget(specialist) {
        if (!specialist) return;
        if (headerSpecialist) {
            headerSpecialist.textContent = specialist;
        }
        if (scheduleBtn) {
            scheduleBtn.setAttribute(
                "href",
                "/find_doctor?specialization=" + encodeURIComponent(specialist)
            );
        }
    }

    function updateSymptomsStrip(symptoms) {
        if (!symptomsBar) return;
        const labelHtml =
            '<span class="strip-label"><i class="fas fa-tags mr-1"></i>Extracted Symptoms:</span>';
        if (!symptoms || symptoms.length === 0) {
            symptomsBar.innerHTML =
                labelHtml +
                '<span class="symptom-chip"><i class="fas fa-circle"></i> General Screening</span>';
            return;
        }
        const chipsHtml = symptoms
            .map(
                (sym) =>
                    `<span class="symptom-chip"><i class="fas fa-circle"></i> ${escapeHtml(sym)}</span>`
            )
            .join("");
        symptomsBar.innerHTML = labelHtml + chipsHtml;
    }

    function updateDiagnosticNetwork(insights) {
        if (!insights) return;
        currentInsights = insights;

        const symWeightEl = document.getElementById("node-symptom-weight");
        const ctxWeightEl = document.getElementById("node-context-weight");
        const riskWeightEl = document.getElementById("node-risk-weight");
        const riskRectEl = document.getElementById("node-risk-rect");
        const detailLabel = document.getElementById("insights-detail-label");
        const detailScore = document.getElementById("insights-detail-score");

        if (symWeightEl && insights.symptom_pattern) {
            symWeightEl.textContent = insights.symptom_pattern.weight + "%";
        }
        if (ctxWeightEl && insights.clinical_context) {
            ctxWeightEl.textContent = insights.clinical_context.weight + "%";
        }
        if (riskWeightEl && insights.risk_assessment) {
            riskWeightEl.textContent = insights.risk_assessment.weight + "%";
        }

        if (riskRectEl && insights.risk_assessment) {
            const urgency = (insights.risk_assessment.urgency || "Low").toLowerCase();
            if (urgency === "high" || urgency === "emergency") {
                riskRectEl.setAttribute("fill", "#fef2f2");
                riskRectEl.setAttribute("stroke", "#ef4444");
            } else if (urgency === "moderate") {
                riskRectEl.setAttribute("fill", "#fffbeb");
                riskRectEl.setAttribute("stroke", "#f59e0b");
            } else {
                riskRectEl.setAttribute("fill", "#ecfdf5");
                riskRectEl.setAttribute("stroke", "#10b981");
            }
        }

        if (detailLabel && insights.clinical_context) {
            detailLabel.innerHTML = `<strong>Pipeline:</strong> ${escapeHtml(
                insights.clinical_context.label
            )}`;
        }
        if (detailScore && insights.risk_assessment) {
            detailScore.textContent = insights.risk_assessment.label;
        }
    }

    function buildDriversHtml(drivers) {
        if (!drivers || drivers.length === 0) return "";
        const maxImpact = Math.max(...drivers.map((d) => Number(d.impact || 0)), 0.01);
        return drivers
            .map((d) => {
                const imp = Number(d.impact || 0);
                const pctBar = Math.max(8, Math.round((imp / maxImpact) * 100));
                const sign = d.direction === "increases_risk" ? "+" : "-";
                const unitStr = d.unit ? " " + escapeHtml(d.unit) : "";
                return `
                    <div class="xai-driver-item">
                        <div class="xai-driver-meta">
                            <span>
                                <span class="xai-driver-name">${escapeHtml(d.label)}</span>
                                <span class="xai-driver-val">(${escapeHtml(d.value)}${unitStr})</span>
                            </span>
                            <span class="xai-driver-badge ${escapeHtml(d.direction)}">
                                ${sign}${(imp * 100).toFixed(1)}%
                            </span>
                        </div>
                        <div class="xai-bar-track">
                            <div class="xai-bar-fill ${escapeHtml(d.direction)}" style="width:${pctBar}%;"></div>
                        </div>
                    </div>
                `;
            })
            .join("");
    }

    function updateKeyRiskDrivers(drivers) {
        const listEl = document.getElementById("xai-drivers-list");
        if (!listEl) return;
        const html = buildDriversHtml(drivers);
        listEl.innerHTML =
            html ||
            '<div style="font-size:11.5px; color:#64748b;">Run Quick Risk Check to compute SHAP feature drivers.</div>';
    }

    function appendUserMessage(text) {
        const wrapper = document.createElement("div");
        wrapper.className = "chat-msg user";
        wrapper.innerHTML = `
            <div class="msg-meta">
                <span>You</span> &middot; <span>${escapeHtml(formatTimeNow())}</span>
            </div>
            <div class="user-bubble">${escapeHtml(text)}</div>
        `;
        chatThread.appendChild(wrapper);
        updateMessageCount();
        scrollToBottom();
    }

    function appendTypingIndicator() {
        const loader = document.createElement("div");
        loader.className = "chat-msg assistant";
        loader.id = "chat-typing-indicator";
        loader.innerHTML = `
            <div class="msg-meta">
                <i class="fas fa-circle-notch fa-spin text-primary"></i>
                <span>MediAI Clinical Engine is analyzing guidelines...</span>
            </div>
        `;
        chatThread.appendChild(loader);
        scrollToBottom();
        return loader;
    }

    function appendAssistantCard(data) {
        const urgency = (data.urgency_level || "Low").toLowerCase();
        const redFlagHtml =
            data.red_flags && data.red_flags.length > 0
                ? `<div class="ai-redflag-box">
                        <i class="fas fa-exclamation-triangle"></i>
                        <span>${escapeHtml(data.red_flags[0])}</span>
                   </div>`
                : "";

        const chipsHtml =
            data.extracted_symptoms && data.extracted_symptoms.length > 0
                ? `<div class="ai-card-chips">
                        ${data.extracted_symptoms
                            .map(
                                (s) =>
                                    `<span class="symptom-chip"><i class="fas fa-check"></i> ${escapeHtml(
                                        s
                                    )}</span>`
                            )
                            .join("")}
                   </div>`
                : "";

        const guidanceHtml =
            data.preventive_guidance && data.preventive_guidance.length > 0
                ? `<ul class="ai-guidance-list">
                        ${data.preventive_guidance
                            .map((g) => `<li>${escapeHtml(g)}</li>`)
                            .join("")}
                   </ul>`
                : "";

        const followUpHtml =
            data.follow_up_questions && data.follow_up_questions.length > 0
                ? `<div class="followup-row">
                        ${data.follow_up_questions
                            .map(
                                (q) =>
                                    `<button type="button" class="followup-chip" data-followup="${escapeHtml(
                                        q
                                    )}"><i class="fas fa-reply mr-1"></i>${escapeHtml(q)}</button>`
                            )
                            .join("")}
                   </div>`
                : "";

        const wrapper = document.createElement("div");
        wrapper.className = "chat-msg assistant";
        wrapper.innerHTML = `
            <div class="msg-meta">
                <i class="fas fa-stethoscope text-primary"></i>
                <span>MediAI Clinical Evaluation</span> &middot; <span>${escapeHtml(
                    data.timestamp || formatTimeNow()
                )}</span>
            </div>
            <div class="ai-eval-card urgency-${escapeHtml(urgency)}">
                <div class="ai-eval-top">
                    <span class="ai-eval-heading">
                        <i class="fas fa-clipboard-check text-primary"></i> Clinical Triage Summary
                    </span>
                    <div class="ai-eval-badges">
                        <span class="urgency-badge urgency-${escapeHtml(urgency)}">
                            Urgency: ${escapeHtml(data.urgency_level || "Low")}
                        </span>
                        <span class="specialist-pill">
                            <i class="fas fa-user-md mr-1"></i>${escapeHtml(
                                data.recommended_specialist || "General Physician"
                            )}
                        </span>
                        <button type="button" class="btn-copy-eval" data-copy-text="${escapeHtml(
                            data.analysis_text
                        )}" title="Copy clinical summary">
                            <i class="fas fa-copy"></i> Copy
                        </button>
                    </div>
                </div>
                ${redFlagHtml}
                <div class="ai-eval-body">${escapeHtml(data.analysis_text)}</div>
                ${chipsHtml}
                ${guidanceHtml}
                ${followUpHtml}
                <div class="ai-disclaimer">
                    <i class="fas fa-info-circle" style="margin-top:2px;"></i>
                    <span>${escapeHtml(data.disclaimer)}</span>
                </div>
            </div>
        `;
        chatThread.appendChild(wrapper);
        updateMessageCount();
        scrollToBottom();
    }

    function enrichMessageWithContext(rawMessage) {
        const sev = document.getElementById("triage-severity")?.value || "";
        const dur = document.getElementById("triage-duration")?.value || "";
        const parts = [];
        if (sev) parts.push(`Severity: ${sev}`);
        if (dur) parts.push(`Duration: ${dur}`);
        if (parts.length === 0) return rawMessage;
        return `${rawMessage} (${parts.join(", ")})`;
    }

    async function sendChatMessage(messageText, includeContext = false) {
        const trimmed = (messageText || "").trim();
        if (!trimmed) return;

        const finalMessage = includeContext ? enrichMessageWithContext(trimmed) : trimmed;

        appendUserMessage(finalMessage);
        if (chatInput) chatInput.value = "";
        if (chatSendBtn) chatSendBtn.disabled = true;

        const typingEl = appendTypingIndicator();

        try {
            const response = await fetch("/api/chat", {
                method: "POST",
                headers: { "Content-Type": "application/json" },
                body: JSON.stringify({ message: finalMessage }),
            });
            const data = await response.json();
            if (typingEl && typingEl.parentNode) typingEl.remove();

            if (!response.ok) {
                appendAssistantCard({
                    analysis_text:
                        data.error || "Unable to complete analysis right now. Please try again.",
                    extracted_symptoms: [],
                    urgency_level: "Low",
                    recommended_specialist: "General Physician",
                    disclaimer:
                        "MediAI provides informational decision support and does not replace professional medical care.",
                });
                return;
            }

            appendAssistantCard(data);
            updateSymptomsStrip(data.extracted_symptoms);
            updateSpecialistTarget(data.recommended_specialist);
            updateDiagnosticNetwork(data.diagnostic_insights);
        } catch (err) {
            if (typingEl && typingEl.parentNode) typingEl.remove();
            appendAssistantCard({
                analysis_text:
                    "Network error while contacting MediAI assistant. Please check your connection and retry.",
                extracted_symptoms: [],
                urgency_level: "Low",
                recommended_specialist: "General Physician",
                disclaimer:
                    "MediAI provides informational decision support and does not replace professional medical care.",
            });
        } finally {
            if (chatSendBtn) chatSendBtn.disabled = false;
            if (chatInput) chatInput.focus();
        }
    }

    if (chatForm) {
        chatForm.addEventListener("submit", function (e) {
            e.preventDefault();
            sendChatMessage(chatInput ? chatInput.value : "", true);
        });
    }

    // Event delegation for Copy and Follow-up chips inside chat thread
    if (chatThread) {
        chatThread.addEventListener("click", function (e) {
            const copyBtn = e.target.closest(".btn-copy-eval");
            if (copyBtn) {
                const txt = copyBtn.getAttribute("data-copy-text") || "";
                if (navigator.clipboard && txt) {
                    navigator.clipboard.writeText(txt).then(function () {
                        copyBtn.innerHTML = '<i class="fas fa-check"></i> Copied';
                        setTimeout(function () {
                            copyBtn.innerHTML = '<i class="fas fa-copy"></i> Copy';
                        }, 1600);
                    });
                }
                return;
            }

            const followChip = e.target.closest(".followup-chip");
            if (followChip && chatInput) {
                const q = followChip.getAttribute("data-followup") || "";
                chatInput.value = "Regarding '" + q + "': ";
                chatInput.focus();
            }
        });
    }

    // Prompt suggestion chips
    document.querySelectorAll(".suggestion-chip").forEach(function (chip) {
        chip.addEventListener("click", function () {
            const promptText = chip.getAttribute("data-prompt");
            if (promptText) {
                sendChatMessage(promptText, false);
            }
        });
    });

    // Prescription Review Modal
    const rxBackdrop = document.getElementById("rx-modal-backdrop");
    const rxBtn = document.getElementById("btn-prescription-review");
    const rxCloseBtn = document.getElementById("btn-close-rx-modal");
    const rxCancelBtn = document.getElementById("btn-cancel-rx-modal");
    const rxForm = document.getElementById("rx-review-form");

    if (rxBtn && rxBackdrop) {
        rxBtn.addEventListener("click", function () {
            rxBackdrop.classList.add("open");
        });
    }
    [rxCloseBtn, rxCancelBtn].forEach(function (btn) {
        if (btn && rxBackdrop) {
            btn.addEventListener("click", function () {
                rxBackdrop.classList.remove("open");
            });
        }
    });
    if (rxForm && rxBackdrop) {
        rxForm.addEventListener("submit", function (e) {
            e.preventDefault();
            const meds = document.getElementById("rx-meds")?.value.trim() || "";
            const concern = document.getElementById("rx-concern")?.value.trim() || "";
            if (!meds) return;
            const query = concern
                ? `Prescription review for ${meds}: ${concern}`
                : `Please perform a prescription medication review for ${meds}, including dosage precautions and interactions.`;
            rxBackdrop.classList.remove("open");
            rxForm.reset();
            sendChatMessage(query, false);
        });
    }

    // Reset chat session
    const resetBtn = document.getElementById("btn-reset-chat");
    if (resetBtn) {
        resetBtn.addEventListener("click", async function () {
            try {
                await fetch("/api/chat/reset", { method: "POST" });
                window.location.reload();
            } catch (e) {
                window.location.reload();
            }
        });
    }

    // Interactive Diagnostic Node Inspection
    document.querySelectorAll(".network-node").forEach(function (node) {
        node.addEventListener("click", function () {
            const kind = node.getAttribute("data-node");
            const detailLabel = document.getElementById("insights-detail-label");
            const detailScore = document.getElementById("insights-detail-score");
            if (!detailLabel || !detailScore) return;

            if (kind === "symptom" && currentInsights.symptom_pattern) {
                detailLabel.innerHTML = `<strong>Symptoms:</strong> ${escapeHtml(
                    currentInsights.symptom_pattern.label
                )}`;
                detailScore.textContent = currentInsights.symptom_pattern.weight + "% Signal";
            } else if (kind === "context" && currentInsights.clinical_context) {
                detailLabel.innerHTML = `<strong>Context:</strong> ${escapeHtml(
                    currentInsights.clinical_context.label
                )}`;
                detailScore.textContent = currentInsights.clinical_context.weight + "% Match";
            } else if (kind === "risk" && currentInsights.risk_assessment) {
                detailLabel.innerHTML = `<strong>Risk:</strong> ${escapeHtml(
                    currentInsights.risk_assessment.label
                )}`;
                detailScore.textContent = currentInsights.risk_assessment.weight + "% Index";
            }
        });
    });

    // Sidebar navigation helpers
    const navSymptom = document.getElementById("nav-symptom-checker");
    if (navSymptom && chatInput) {
        navSymptom.addEventListener("click", function () {
            chatInput.focus();
            chatInput.scrollIntoView({ behavior: "smooth", block: "center" });
        });
    }

    const navMessages = document.getElementById("nav-messages");
    if (navMessages) {
        navMessages.addEventListener("click", function () {
            scrollToBottom();
        });
    }

    // ML Modal Logic
    const mlBackdrop = document.getElementById("ml-modal-backdrop");
    const openMlBtns = [
        document.getElementById("btn-open-ml-modal"),
        document.getElementById("btn-summary-ml-modal"),
    ];
    const closeMlBtns = [
        document.getElementById("btn-close-ml-modal"),
        document.getElementById("btn-cancel-ml-modal"),
    ];
    const mlForm = document.getElementById("ml-predict-form");
    const mlResultBox = document.getElementById("ml-modal-result");

    openMlBtns.forEach(function (btn) {
        if (btn && mlBackdrop) {
            btn.addEventListener("click", function () {
                mlBackdrop.classList.add("open");
            });
        }
    });

    closeMlBtns.forEach(function (btn) {
        if (btn && mlBackdrop) {
            btn.addEventListener("click", function () {
                mlBackdrop.classList.remove("open");
            });
        }
    });

    if (mlForm) {
        mlForm.addEventListener("submit", async function (e) {
            e.preventDefault();
            const submitBtn = document.getElementById("btn-submit-ml-modal");
            if (submitBtn) submitBtn.disabled = true;

            const formData = new FormData(mlForm);
            const payload = {};
            formData.forEach(function (val, key) {
                payload[key] = val;
            });

            try {
                const res = await fetch("/api/predict", {
                    method: "POST",
                    headers: { "Content-Type": "application/json" },
                    body: JSON.stringify(payload),
                });
                const data = await res.json();

                if (!res.ok) {
                    if (mlResultBox) {
                        mlResultBox.style.display = "block";
                        mlResultBox.className = "mediai-alert alert-danger";
                        mlResultBox.textContent = data.error || "Prediction failed.";
                    }
                    return;
                }

                const bpStr = `${payload.bp_sys}/${payload.bp_dia}`;
                const vitalBp = document.getElementById("vital-bp");
                const summaryBp = document.getElementById("summary-bp");
                const vitalGlucose = document.getElementById("vital-glucose");
                const summaryMl = document.getElementById("summary-ml-risk");

                if (vitalBp) vitalBp.textContent = bpStr;
                if (summaryBp) summaryBp.textContent = bpStr;
                if (vitalGlucose) vitalGlucose.textContent = payload.glucose;
                if (summaryMl) {
                    summaryMl.textContent = `${data.prediction} (${data.risk_score}%)`;
                }

                refreshVitalStatuses(null, payload.bp_sys, payload.bp_dia, payload.glucose);

                if (data.diagnostic_insights) {
                    updateDiagnosticNetwork(data.diagnostic_insights);
                }
                if (data.key_risk_drivers) {
                    updateKeyRiskDrivers(data.key_risk_drivers);
                }
                if (data.recommended_specialist) {
                    updateSpecialistTarget(data.recommended_specialist);
                }

                if (mlResultBox) {
                    mlResultBox.style.display = "block";
                    mlResultBox.className =
                        data.prediction === "Healthy"
                            ? "mediai-alert alert-success"
                            : "mediai-alert alert-warning";
                    const driversHtml = buildDriversHtml(data.key_risk_drivers || []);
                    mlResultBox.innerHTML = `
                        <div style="width:100%;">
                            <div>
                                <strong>ML Prediction: ${escapeHtml(data.prediction)}</strong>
                                (Confidence: ${escapeHtml(data.risk_score)}%) &mdash;
                                Recommended Specialist: <strong>${escapeHtml(
                                    data.recommended_specialist
                                )}</strong>
                            </div>
                            ${driversHtml ? `<div class="xai-drivers-section">${driversHtml}</div>` : ""}
                        </div>
                    `;
                }
            } catch (err) {
                if (mlResultBox) {
                    mlResultBox.style.display = "block";
                    mlResultBox.className = "mediai-alert alert-danger";
                    mlResultBox.textContent = "Network error executing ML model.";
                }
            } finally {
                if (submitBtn) submitBtn.disabled = false;
            }
        });
    }

    // Lab Report Vision Upload inside ML Modal
    const modalLabDrop = document.getElementById("modal-lab-dropzone");
    const modalLabFile = document.getElementById("modal-lab-file");
    const modalLabBtn = document.getElementById("btn-modal-lab-upload");
    const modalLabStatus = document.getElementById("modal-lab-status");
    const modalLabMarkers = document.getElementById("modal-lab-markers");

    const MODAL_FIELD_MAP = {
        age: "ml-age",
        gender: "ml-gender",
        bmi: "ml-bmi",
        bp_sys: "ml-bp-sys",
        bp_dia: "ml-bp-dia",
        glucose: "ml-glucose",
        chol: "ml-chol",
        smoking: "ml-smoking",
        alcohol: "ml-alcohol",
        activity: "ml-activity",
        diet: "ml-diet",
        sleep: "ml-sleep",
        family_history: "ml-history",
    };

    async function handleModalLabUpload(file) {
        if (!file || !modalLabStatus) return;
        modalLabStatus.innerHTML =
            '<i class="fas fa-spinner fa-spin text-primary mr-1"></i> Analyzing lab report...';
        if (modalLabBtn) modalLabBtn.disabled = true;

        const formData = new FormData();
        formData.append("report_file", file);

        try {
            const res = await fetch("/api/analyze_report", {
                method: "POST",
                body: formData,
            });
            const data = await res.json();

            if (!res.ok) {
                modalLabStatus.innerHTML = `<span class="text-danger">${escapeHtml(
                    data.error || "Unable to extract report."
                )}</span>`;
                if (modalLabMarkers) modalLabMarkers.style.display = "none";
                return;
            }

            const vitals = data.extracted_vitals || {};
            let filled = 0;
            Object.keys(vitals).forEach(function (k) {
                const targetId = MODAL_FIELD_MAP[k];
                const el = targetId ? document.getElementById(targetId) : null;
                if (el && vitals[k] !== null && vitals[k] !== undefined && vitals[k] !== "") {
                    el.value = vitals[k];
                    el.classList.remove("autofilled-flash");
                    void el.offsetWidth;
                    el.classList.add("autofilled-flash");
                    filled++;
                }
            });

            modalLabStatus.innerHTML = `<span class="text-success font-weight-bold"><i class="fas fa-check-circle mr-1"></i>Auto-filled ${filled} field(s) from ${escapeHtml(
                file.name
            )}.</span>`;

            const markers = data.abnormal_markers || [];
            if (modalLabMarkers) {
                modalLabMarkers.style.display = "block";
                if (markers.length > 0) {
                    modalLabMarkers.className = "abnormal-markers-card";
                    modalLabMarkers.innerHTML = `
                        <div style="font-weight:700; color:#9a3412; font-size:12px;">
                            <i class="fas fa-exclamation-triangle mr-1"></i> Abnormal Markers (${markers.length})
                        </div>
                        ${markers
                            .map(
                                (m) => `
                            <div class="abnormal-marker-row">
                                <strong>${escapeHtml(m.marker)}:</strong> ${escapeHtml(m.value)}
                                <span class="text-muted">(Ref: ${escapeHtml(
                                    m.reference_range
                                )})</span> &mdash; ${escapeHtml(m.summary)}
                            </div>`
                            )
                            .join("")}
                    `;
                } else {
                    modalLabMarkers.className = "mediai-alert alert-success mb-2";
                    modalLabMarkers.innerHTML =
                        '<span><i class="fas fa-check-circle mr-1"></i> No abnormal markers flagged.</span>';
                }
            }
        } catch (err) {
            modalLabStatus.innerHTML =
                '<span class="text-danger">Network error while analyzing report.</span>';
        } finally {
            if (modalLabBtn) modalLabBtn.disabled = false;
        }
    }

    if (modalLabBtn && modalLabFile) {
        modalLabBtn.addEventListener("click", function () {
            modalLabFile.click();
        });
        modalLabFile.addEventListener("change", function () {
            if (modalLabFile.files && modalLabFile.files[0]) {
                handleModalLabUpload(modalLabFile.files[0]);
            }
        });
    }
    if (modalLabDrop) {
        modalLabDrop.addEventListener("dragover", function (e) {
            e.preventDefault();
            modalLabDrop.classList.add("dragover");
        });
        modalLabDrop.addEventListener("dragleave", function () {
            modalLabDrop.classList.remove("dragover");
        });
        modalLabDrop.addEventListener("drop", function (e) {
            e.preventDefault();
            modalLabDrop.classList.remove("dragover");
            if (e.dataTransfer?.files?.[0]) {
                handleModalLabUpload(e.dataTransfer.files[0]);
            }
        });
    }

    // Settings Modal
    const settingsBackdrop = document.getElementById("settings-modal-backdrop");
    const openSettingsBtn = document.getElementById("nav-settings");
    const closeSettingsBtn = document.getElementById("btn-close-settings-modal");
    const saveSettingsBtn = document.getElementById("btn-save-settings");

    if (openSettingsBtn && settingsBackdrop) {
        openSettingsBtn.addEventListener("click", function () {
            settingsBackdrop.classList.add("open");
        });
    }
    if (closeSettingsBtn && settingsBackdrop) {
        closeSettingsBtn.addEventListener("click", function () {
            settingsBackdrop.classList.remove("open");
        });
    }
    if (saveSettingsBtn && settingsBackdrop) {
        saveSettingsBtn.addEventListener("click", function () {
            const bpmVal = document.getElementById("setting-bpm")?.value;
            const spo2Val = document.getElementById("setting-spo2")?.value;
            if (bpmVal && document.getElementById("vital-bpm")) {
                document.getElementById("vital-bpm").textContent = bpmVal;
                refreshVitalStatuses(bpmVal, null, null, null);
            }
            if (spo2Val && document.getElementById("summary-spo2")) {
                document.getElementById("summary-spo2").textContent = spo2Val + "%";
            }
            settingsBackdrop.classList.remove("open");
        });
    }

    updateMessageCount();
    scrollToBottom();
})();
