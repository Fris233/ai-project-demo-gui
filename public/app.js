const API_BASE = "http://127.0.0.1:8000";

const ALL_HOTEL_FEATURES = [
    { name: "LeadTime", type: "number", step: "1", defaultValue: 30 },
    { name: "ArrivalDateYear", type: "number", step: "1", defaultValue: 2016 },
    { name: "ArrivalDateWeekNumber", type: "number", step: "1", defaultValue: 29 },
    { name: "ArrivalDateDayOfMonth", type: "number", step: "1", defaultValue: 15 },
    { name: "StaysInWeekendNights", type: "number", step: "1", defaultValue: 1 },
    { name: "StaysInWeekNights", type: "number", step: "1", defaultValue: 2 },
    { name: "Adults", type: "number", step: "1", defaultValue: 2 },
    { name: "Children", type: "number", step: "1", defaultValue: 0 },
    { name: "Babies", type: "number", step: "1", defaultValue: 0 },
    { name: "IsRepeatedGuest", type: "select", asNumber: true, defaultValue: "0", options: ["0", "1"] },
    { name: "PreviousCancellations", type: "number", step: "1", defaultValue: 0 },
    { name: "PreviousBookingsNotCanceled", type: "number", step: "1", defaultValue: 0 },
    { name: "BookingChanges", type: "number", step: "1", defaultValue: 0 },
    { name: "DaysInWaitingList", type: "number", step: "1", defaultValue: 0 },
    { name: "ADR", type: "number", step: "0.01", defaultValue: 100.0 },
    { name: "RequiredCarParkingSpaces", type: "number", step: "1", defaultValue: 0 },
    { name: "TotalOfSpecialRequests", type: "number", step: "1", defaultValue: 1 },
    {
        name: "ArrivalDateMonth",
        type: "select",
        defaultValue: "July",
        options: [
            "January", "February", "March", "April", "May", "June",
            "July", "August", "September", "October", "November", "December"
        ]
    },
    {
        name: "Meal",
        type: "select",
        defaultValue: "BB",
        options: ["BB", "HB", "FB", "SC", "Undefined"]
    },
    { name: "Country", type: "text", defaultValue: "PRT" },
    { name: "MarketSegment", type: "text", defaultValue: "Online TA" },
    {
        name: "DistributionChannel",
        type: "select",
        defaultValue: "TA/TO",
        options: ["TA/TO", "Direct", "Corporate", "GDS", "Undefined"]
    },
    { name: "ReservedRoomType", type: "text", defaultValue: "A" },
    { name: "AssignedRoomType", type: "text", defaultValue: "A" },
    {
        name: "DepositType",
        type: "select",
        defaultValue: "No Deposit",
        options: ["No Deposit", "Non Refund", "Refundable"]
    },
    { name: "Agent", type: "text", defaultValue: "9" },
    {
        name: "CustomerType",
        type: "select",
        defaultValue: "Transient",
        options: ["Contract", "Group", "Transient", "Transient-party"]
    },
    { name: "Company", type: "text", defaultValue: "NULL" },
    { name: "IsCanceled", type: "select", asNumber: true, defaultValue: "0", options: ["0", "1"] },
    {
        name: "ReservationStatus",
        type: "select",
        defaultValue: "Check-Out",
        options: ["Check-Out", "Canceled", "No-Show"]
    },
    { name: "ReservationStatusDate", type: "date", defaultValue: "2016-07-18" }
];

const FEATURE_BY_NAME = {};
ALL_HOTEL_FEATURES.forEach(function (f) {
    FEATURE_BY_NAME[f.name] = f;
});

const CLASSIFICATION_DEFAULT_COLS = [
    "LeadTime", "ArrivalDateYear", "ArrivalDateWeekNumber", "ArrivalDateDayOfMonth",
    "StaysInWeekendNights", "StaysInWeekNights", "Adults", "Children", "Babies",
    "IsRepeatedGuest", "PreviousCancellations", "PreviousBookingsNotCanceled",
    "BookingChanges", "DaysInWaitingList", "ADR", "RequiredCarParkingSpaces",
    "TotalOfSpecialRequests",
    "ArrivalDateMonth", "Meal", "Country", "MarketSegment", "DistributionChannel",
    "ReservedRoomType", "AssignedRoomType", "DepositType", "Agent", "CustomerType"
];

const ICONS = {
    regression:
        '<svg width="12" height="12" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2.2"><path d="M3 3v18h18"/><path d="m19 9-5 5-4-4-3 3"/></svg>',
    classification:
        '<svg width="12" height="12" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2.2"><circle cx="12" cy="12" r="9"/><circle cx="12" cy="12" r="4"/></svg>',
    clustering:
        '<svg width="12" height="12" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2.2"><circle cx="12" cy="5" r="3"/><circle cx="6" cy="17" r="3"/><circle cx="18" cy="17" r="3"/><path d="M10.5 7.5 7.5 14.5"/><path d="M13.5 7.5 16.5 14.5"/></svg>',
    eda:
        '<svg width="12" height="12" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2.2"><path d="M3 3v18h18"/><path d="M7 16v-3"/><path d="M11 16V9"/><path d="M15 16v-5"/><path d="M19 16V7"/></svg>'
};

const TASK_META = {
    regression: {
        label: "REGRESSION",
        titleWhite: "REGRESSION",
        titleGreen: "ANALYSIS",
        subtitle: "Predict continuous values side-by-side: Baseline vs Tuned.",
        fallbackModels: [],
        defaultCols: ALL_HOTEL_FEATURES.map(function (f) { return f.name; })
    },
    classification: {
        label: "CLASSIFICATION",
        titleWhite: "CLASSIFICATION",
        titleGreen: "ANALYSIS",
        subtitle: "Compare Neural Network, Random Forest, and Logistic Regression models side-by-side.",
        fallbackModels: [
            { key: "neural_network_CX9", display_name: "Neural Network (CX9)", left_label: "Baseline", right_label: "Tuned", comparison_title: "Baseline vs Tuned" },
            { key: "random_forest_final", display_name: "Random Forest (Final)", left_label: "Baseline", right_label: "Tuned", comparison_title: "Baseline vs Tuned" },
            { key: "logistic_regression_final", display_name: "Logistic Regression (Final)", left_label: "Baseline", right_label: "Tuned", comparison_title: "Baseline vs Tuned" },
            { key: "logistic_regression_none", display_name: "Logistic Regression — NONE", left_label: "Unscaled", right_label: "Scaled", comparison_title: "Unscaled vs Scaled" },
            { key: "logistic_regression_pca", display_name: "Logistic Regression — PCA", left_label: "Unscaled", right_label: "Scaled", comparison_title: "Unscaled vs Scaled" },
            { key: "logistic_regression_lda", display_name: "Logistic Regression — LDA", left_label: "Unscaled", right_label: "Scaled", comparison_title: "Unscaled vs Scaled" }
        ],
        defaultCols: CLASSIFICATION_DEFAULT_COLS
    },
    clustering: {
        label: "CLUSTERING",
        titleWhite: "CLUSTERING",
        titleGreen: "ANALYSIS",
        subtitle: "Compare Baseline vs Tuned booking segments side-by-side.",
        fallbackModels: [],
        defaultCols: ALL_HOTEL_FEATURES.map(function (f) { return f.name; })
    }
};

const DELTA_SPECS = [
    { key: "accuracy", label: "ACC", higherBetter: true },
    { key: "balanced_accuracy", label: "BAL ACC", higherBetter: true },
    { key: "precision", label: "PREC", higherBetter: true },
    { key: "recall", label: "REC", higherBetter: true },
    { key: "specificity", label: "SPEC", higherBetter: true },
    { key: "f1", label: "F1", higherBetter: true },
    { key: "roc_auc", label: "ROC-AUC", higherBetter: true },
    { key: "avg_precision", label: "PR-AUC", higherBetter: true },
    { key: "log_loss", label: "LOG LOSS", higherBetter: false }
];

const mainContent = document.getElementById("main-content");
const navButtons = document.querySelectorAll(".nav-link");

function escapeHtml(str) {
    return String(str)
        .replace(/&/g, "&amp;")
        .replace(/</g, "&lt;")
        .replace(/>/g, "&gt;")
        .replace(/"/g, "&quot;");
}

function pct(val) {
    if (val === null || val === undefined || isNaN(val)) return "—";
    return (val * 100).toFixed(2) + "%";
}

function numStr(val, digits) {
    if (val === null || val === undefined || isNaN(val)) return "—";
    return Number(val).toFixed(digits === undefined ? 4 : digits);
}

function rowPct(part, total) {
    if (!total) return "0.0%";
    return ((part / total) * 100).toFixed(1) + "%";
}

navButtons.forEach(function (btn) {
    btn.addEventListener("click", function () {
        navButtons.forEach(function (b) {
            b.classList.remove("active");
        });
        btn.classList.add("active");
        const route = btn.dataset.route;
        if (route === "eda") {
            renderEDA();
        } else {
            renderModelPage(route);
        }
    });
});

function getFeatureDef(name) {
    if (FEATURE_BY_NAME[name]) return FEATURE_BY_NAME[name];
    return { name: name, type: "text", defaultValue: "" };
}

function renderInputField(f, savedValue) {
    const valueToUse = savedValue !== undefined ? savedValue : f.defaultValue;
    if (f.type === "select") {
        const opts = f.options
            .map(function (o) {
                const sel = String(o) === String(valueToUse) ? " selected" : "";
                return '<option value="' + escapeHtml(o) + '"' + sel + ">" + escapeHtml(o) + "</option>";
            })
            .join("");
        return '<select id="feat-' + f.name + '" class="doom-input">' + opts + "</select>";
    }
    const stepAttr = f.step ? ' step="' + f.step + '"' : "";
    return (
        '<input id="feat-' +
        f.name +
        '" type="' +
        f.type +
        '"' +
        stepAttr +
        ' value="' +
        escapeHtml(valueToUse) +
        '" placeholder="Value" class="doom-input" />'
    );
}

function renderFeatureTable(colNames, savedValues) {
    const defs = colNames.map(getFeatureDef);
    const tableHeaders = defs
        .map(function (f) {
            return "<th>" + escapeHtml(f.name) + "</th>";
        })
        .join("");
    const tableInputs = defs
        .map(function (f) {
            const sv = savedValues ? savedValues[f.name] : undefined;
            return "<td>" + renderInputField(f, sv) + "</td>";
        })
        .join("");
    return (
        '<table class="features-table">' +
        "<thead><tr>" + tableHeaders + "</tr></thead>" +
        "<tbody><tr>" + tableInputs + "</tr></tbody>" +
        "</table>"
    );
}

async function parseErrorDetail(res) {
    try {
        const body = await res.json();
        if (body && body.detail) {
            return typeof body.detail === "string"
                ? body.detail
                : JSON.stringify(body.detail);
        }
    } catch (_) {}
    return "HTTP " + res.status;
}

function renderVariantStatusPill(label, info) {
    if (!info) return "";
    if (info.available) {
        const thresh =
            info.threshold !== null && info.threshold !== undefined
                ? " (thr " + Number(info.threshold).toFixed(2) + ")"
                : "";
        return (
            '<span class="model-status-pill ok">' +
            escapeHtml(label) + ": Ready" + escapeHtml(thresh) +
            "</span>"
        );
    }
    return (
        '<span class="model-status-pill err" title="' + escapeHtml(info.error || "Missing") + '">' +
        escapeHtml(label) + ": Unavailable" +
        "</span>"
    );
}

function renderManualVariantCard(roleTitle, isRight, data, task) {
    const cardClass = isRight ? "variant-card tuned" : "variant-card baseline";
    if (!data || !data.available) {
        return (
            '<div class="' + cardClass + '">' +
            '<div class="variant-head">' +
            '<span class="variant-tag">' + escapeHtml(roleTitle.toUpperCase()) + "</span>" +
            '<span class="variant-file">' + escapeHtml((data && data.file) || "—") + "</span>" +
            "</div>" +
            '<div class="variant-error">' +
            escapeHtml((data && data.error) || "Model file not loaded.") +
            "</div>" +
            "</div>"
        );
    }

    if (task === "classification") {
        const isCancel = data.prediction === 1;
        const badgeClass = isCancel ? "pred-badge cancel" : "pred-badge safe";
        const prob = data.probability_cancel;
        const thr = data.threshold !== null && data.threshold !== undefined ? data.threshold : 0.5;
        const probWidth = prob !== null ? Math.max(0, Math.min(100, prob * 100)).toFixed(2) : "0";
        const thrPos = Math.max(0, Math.min(100, thr * 100)).toFixed(2);
        const fillClass = isCancel ? "prob-fill cancel" : "prob-fill safe";

        return (
            '<div class="' + cardClass + '">' +
            '<div class="variant-head">' +
            '<span class="variant-tag">' + escapeHtml(roleTitle.toUpperCase()) + "</span>" +
            '<span class="variant-file">' + escapeHtml(data.file) + "</span>" +
            "</div>" +
            '<div class="variant-main-row">' +
            '<span class="' + badgeClass + '">' + escapeHtml(data.label) + " (" + data.prediction + ")</span>" +
            '<span class="variant-latency">' + data.latency_ms + " ms</span>" +
            "</div>" +
            '<div class="prob-meta">' +
            "<span>Cancel Probability: <strong>" + pct(prob) + "</strong></span>" +
            "<span>Threshold: <strong>" + Number(thr).toFixed(2) + "</strong></span>" +
            "</div>" +
            '<div class="prob-track">' +
            '<div class="' + fillClass + '" style="width:' + probWidth + '%;"></div>' +
            '<div class="threshold-mark" style="left:' + thrPos + '%;" title="Threshold ' + Number(thr).toFixed(2) + '"></div>' +
            "</div>" +
            "</div>"
        );
    }

    return (
        '<div class="' + cardClass + '">' +
        '<div class="variant-head">' +
        '<span class="variant-tag">' + escapeHtml(roleTitle.toUpperCase()) + "</span>" +
        '<span class="variant-file">' + escapeHtml(data.file) + "</span>" +
        "</div>" +
        '<div class="variant-main-row">' +
        '<span class="pred-badge safe">' + escapeHtml(String(data.prediction)) + "</span>" +
        '<span class="variant-latency">' + data.latency_ms + " ms</span>" +
        "</div>" +
        "</div>"
    );
}

function renderInputSummaryNote(summary) {
    if (!summary) return "";
    const parts = ["Used " + summary.used_columns + " feature cols"];
    if (summary.applied_aliases && summary.applied_aliases.length) {
        parts.push("Renamed: " + summary.applied_aliases.join(", "));
    }
    if (summary.ignored_columns && summary.ignored_columns.length) {
        parts.push("Ignored: " + summary.ignored_columns.join(", "));
    }
    const coercedKeys = summary.coerced_nulls ? Object.keys(summary.coerced_nulls) : [];
    if (coercedKeys.length) {
        const desc = coercedKeys
            .map(function (k) { return k + " (" + summary.coerced_nulls[k] + ")"; })
            .join(", ");
        parts.push("Imputed blanks/NaN: " + desc);
    }
    return '<div class="summary-footnote">' + escapeHtml(parts.join("  •  ")) + "</div>";
}

function renderManualComparison(data) {
    const leftLabel = data.left_label || "Baseline";
    const rightLabel = data.right_label || "Tuned";
    let bannerHtml = "";

    if (data.agreement !== null && data.agreement !== undefined) {
        const agreeClass = data.agreement ? "agree-pill yes" : "agree-pill no";
        const agreeText = data.agreement ? "MODELS AGREE" : "MODELS DISAGREE";
        let deltaHtml = "";
        if (data.delta_probability !== null && data.delta_probability !== undefined) {
            const sign = data.delta_probability >= 0 ? "+" : "";
            deltaHtml =
                '<span class="delta-text">Δ Cancel Prob (' +
                escapeHtml(rightLabel + " − " + leftLabel) +
                "): <strong>" +
                sign + (data.delta_probability * 100).toFixed(2) + "%</strong></span>";
        } else if (data.delta_prediction !== null && data.delta_prediction !== undefined) {
            const sign = data.delta_prediction >= 0 ? "+" : "";
            deltaHtml =
                '<span class="delta-text">Δ Prediction: <strong>' + sign + data.delta_prediction + "</strong></span>";
        }
        bannerHtml =
            '<div class="compare-banner">' +
            '<span class="' + agreeClass + '">' + agreeText + "</span>" +
            deltaHtml +
            "</div>";
    }

    return (
        bannerHtml +
        '<div class="compare-grid">' +
        renderManualVariantCard(leftLabel, false, data.baseline, data.task) +
        renderManualVariantCard(rightLabel, true, data.tuned, data.task) +
        "</div>" +
        renderInputSummaryNote(data.input_summary)
    );
}

function renderConfusionMatrix(cm) {
    if (!cm) return "";
    const actual0 = cm.tn + cm.fp;
    const actual1 = cm.fn + cm.tp;
    return (
        '<div class="cm-section">' +
        '<div class="eval-subhead">CONFUSION MATRIX (ACTUAL VS PREDICTED)</div>' +
        '<div class="cm-grid">' +
        '<div class="cm-corner">Actual \\ Pred</div>' +
        '<div class="cm-col-head">Pred 0</div>' +
        '<div class="cm-col-head">Pred 1</div>' +

        '<div class="cm-row-head">Actual 0</div>' +
        '<div class="cm-cell good">' +
        '<span class="cm-label">TN</span>' +
        "<strong>" + cm.tn.toLocaleString() + "</strong>" +
        '<span class="cm-pct">' + rowPct(cm.tn, actual0) + "</span>" +
        "</div>" +
        '<div class="cm-cell bad">' +
        '<span class="cm-label">FP</span>' +
        "<strong>" + cm.fp.toLocaleString() + "</strong>" +
        '<span class="cm-pct">' + rowPct(cm.fp, actual0) + "</span>" +
        "</div>" +

        '<div class="cm-row-head">Actual 1</div>' +
        '<div class="cm-cell bad">' +
        '<span class="cm-label">FN</span>' +
        "<strong>" + cm.fn.toLocaleString() + "</strong>" +
        '<span class="cm-pct">' + rowPct(cm.fn, actual1) + "</span>" +
        "</div>" +
        '<div class="cm-cell good">' +
        '<span class="cm-label">TP</span>' +
        "<strong>" + cm.tp.toLocaleString() + "</strong>" +
        '<span class="cm-pct">' + rowPct(cm.tp, actual1) + "</span>" +
        "</div>" +
        "</div>" +
        "</div>"
    );
}

function renderMetricTiles(metrics) {
    if (!metrics) return "";
    return (
        '<div class="eval-section">' +
        '<div class="eval-subhead">PERFORMANCE VS ACTUAL (ISCANCELED — ' +
        metrics.evaluated_rows.toLocaleString() + " ROWS)</div>" +
        '<div class="metric-row">' +
        '<div class="metric-tile"><span>ACC</span><strong>' + numStr(metrics.accuracy, 4) + "</strong></div>" +
        '<div class="metric-tile"><span>BAL ACC</span><strong>' + numStr(metrics.balanced_accuracy, 4) + "</strong></div>" +
        '<div class="metric-tile"><span>PREC</span><strong>' + numStr(metrics.precision, 4) + "</strong></div>" +
        '<div class="metric-tile"><span>REC</span><strong>' + numStr(metrics.recall, 4) + "</strong></div>" +
        '<div class="metric-tile"><span>SPEC</span><strong>' + numStr(metrics.specificity, 4) + "</strong></div>" +
        '<div class="metric-tile"><span>F1</span><strong>' + numStr(metrics.f1, 4) + "</strong></div>" +
        '<div class="metric-tile"><span>ROC-AUC</span><strong>' + numStr(metrics.roc_auc, 4) + "</strong></div>" +
        '<div class="metric-tile"><span>PR-AUC</span><strong>' + numStr(metrics.avg_precision, 4) + "</strong></div>" +
        '<div class="metric-tile"><span>LOG LOSS</span><strong>' + numStr(metrics.log_loss, 4) + "</strong></div>" +
        "</div>" +
        renderConfusionMatrix(metrics.confusion_matrix) +
        "</div>"
    );
}

function renderDeltaStrip(deltas, leftLabel, rightLabel) {
    if (!deltas) return "";
    const items = DELTA_SPECS
        .filter(function (d) { return deltas[d.key] !== undefined && deltas[d.key] !== null; })
        .map(function (d) {
            const val = Number(deltas[d.key]);
            const sign = val > 0 ? "+" : "";
            let cls = "neutral";
            if (Math.abs(val) >= 0.00005) {
                const improved = d.higherBetter ? val > 0 : val < 0;
                cls = improved ? "gain" : "drop";
            }
            return (
                '<span class="delta-chip ' + cls + '">' +
                escapeHtml(d.label) + " <strong>" + sign + val.toFixed(4) + "</strong>" +
                "</span>"
            );
        })
        .join("");

    if (!items) return "";
    return (
        '<div class="delta-strip">' +
        '<span class="delta-strip-label">Δ ' + escapeHtml(rightLabel.toUpperCase() + " − " + leftLabel.toUpperCase()) + "</span>" +
        '<div class="delta-chip-row">' + items + "</div>" +
        "</div>"
    );
}

function renderEvalPlotPanel(imgB64, modelName, filename) {
    if (!imgB64) return "";
    const dataUrl = "data:image/png;base64," + imgB64;
    const dlName = (filename ? filename.replace(/\.csv$/i, "") : "batch") + "_" + modelName.replace(/\W+/g, "_") + "_eval_curves.png";
    return (
        '<div class="eval-plot-wrap">' +
        '<div class="eval-plot-header">' +
        '<span class="eval-subhead" style="margin-bottom:0;">ROC &amp; PRECISION–RECALL CURVES (VS ACTUAL ISCANCELED)</span>' +
        '<a class="doom-btn secondary compact" href="' + dataUrl + '" download="' + escapeHtml(dlName) + '">Download PNG</a>' +
        "</div>" +
        '<div class="eval-plot-stage">' +
        '<img src="' + dataUrl + '" alt="ROC and Precision-Recall Curves" />' +
        "</div>" +
        "</div>"
    );
}

function renderCsvVariantCard(roleTitle, isRight, data, task) {
    const cardClass = isRight ? "variant-card tuned" : "variant-card baseline";
    if (!data || !data.available) {
        return (
            '<div class="' + cardClass + '">' +
            '<div class="variant-head">' +
            '<span class="variant-tag">' + escapeHtml(roleTitle.toUpperCase()) + "</span>" +
            '<span class="variant-file">' + escapeHtml((data && data.file) || "—") + "</span>" +
            "</div>" +
            '<div class="variant-error">' +
            escapeHtml((data && data.error) || "Model file not loaded.") +
            "</div>" +
            "</div>"
        );
    }

    if (task === "classification") {
        return (
            '<div class="' + cardClass + '">' +
            '<div class="variant-head">' +
            '<span class="variant-tag">' + escapeHtml(roleTitle.toUpperCase()) + "</span>" +
            '<span class="variant-file">' + escapeHtml(data.file) + "</span>" +
            "</div>" +
            '<div class="batch-stats">' +
            "<div><span>Pred Canceled</span><strong>" + data.predicted_canceled.toLocaleString() + " (" + data.canceled_rate_pct + "%)</strong></div>" +
            "<div><span>Pred Not Canc.</span><strong>" + data.predicted_not_canceled.toLocaleString() + "</strong></div>" +
            "<div><span>Avg Prob</span><strong>" + pct(data.avg_probability_cancel) + "</strong></div>" +
            "<div><span>Threshold</span><strong>" + Number(data.threshold).toFixed(2) + "</strong></div>" +
            "<div><span>Latency</span><strong>" + data.latency_ms + " ms</strong></div>" +
            "</div>" +
            renderMetricTiles(data.metrics) +
            "</div>"
        );
    }

    return (
        '<div class="' + cardClass + '">' +
        '<div class="variant-head">' +
        '<span class="variant-tag">' + escapeHtml(roleTitle.toUpperCase()) + "</span>" +
        '<span class="variant-file">' + escapeHtml(data.file) + "</span>" +
        "</div>" +
        '<div class="batch-stats">' +
        "<div><span>Mean</span><strong>" + (data.mean_prediction !== null ? data.mean_prediction : "—") + "</strong></div>" +
        "<div><span>Min</span><strong>" + (data.min_prediction !== null ? data.min_prediction : "—") + "</strong></div>" +
        "<div><span>Max</span><strong>" + (data.max_prediction !== null ? data.max_prediction : "—") + "</strong></div>" +
        "<div><span>Latency</span><strong>" + data.latency_ms + " ms</strong></div>" +
        "</div>" +
        "</div>"
    );
}

function renderResultPill(isCorrect) {
    if (isCorrect === undefined || isCorrect === null) return "—";
    return isCorrect
        ? '<span class="mini-tag yes">Correct</span>'
        : '<span class="mini-tag no">Wrong</span>';
}

function renderCsvComparison(data) {
    const leftLabel = data.left_label || "Baseline";
    const rightLabel = data.right_label || "Tuned";
    const agreeHtml =
        data.agreement_rate_pct !== null && data.agreement_rate_pct !== undefined
            ? '<span class="agree-pill pair" title="How often both models predicted the same class (independent of Actual)">PAIR AGREEMENT: ' + data.agreement_rate_pct + "%</span>"
            : "";

    let gtHtml = "";
    if (data.actual_summary) {
        const a = data.actual_summary;
        const skippedNote = a.skipped_rows > 0 ? ", " + a.skipped_rows.toLocaleString() + " skipped" : "";
        gtHtml =
            '<span class="agree-pill actual">ACTUAL: ' +
            a.actual_canceled_rate_pct + "% Canceled (" +
            a.actual_canceled.toLocaleString() + " / " + a.evaluated_rows.toLocaleString() + skippedNote + ")" +
            "</span>";
    }

    const dlHtml = data.download_url
        ? '<a class="doom-btn secondary compact" href="' + escapeHtml(API_BASE + data.download_url) + '">Download Full CSV</a>'
        : "";

    const hasActual = (data.preview || []).some(function (r) { return r.actual !== undefined; });
    const isCls = data.task === "classification";

    const rowsHtml = (data.preview || [])
        .map(function (r) {
            const matchCell =
                r.agree === undefined
                    ? "—"
                    : r.agree
                        ? '<span class="mini-tag yes">Yes</span>'
                        : '<span class="mini-tag no">No</span>';
            const actualCell = hasActual
                ? "<td>" + (r.actual !== undefined ? escapeHtml(String(r.actual)) : "—") + "</td>"
                : "";
            const baseProbCell = isCls
                ? "<td>" + (r.baseline_prob !== null && r.baseline_prob !== undefined ? pct(r.baseline_prob) : "—") + "</td>"
                : "";
            const tunedProbCell = isCls
                ? "<td>" + (r.tuned_prob !== null && r.tuned_prob !== undefined ? pct(r.tuned_prob) : "—") + "</td>"
                : "";
            const baseResCell = isCls && hasActual ? "<td>" + renderResultPill(r.baseline_correct) + "</td>" : "";
            const tunedResCell = isCls && hasActual ? "<td>" + renderResultPill(r.tuned_correct) + "</td>" : "";

            return (
                "<tr>" +
                "<td>" + r.row + "</td>" +
                actualCell +
                "<td>" + (r.baseline_pred !== undefined ? escapeHtml(String(r.baseline_pred)) : "—") + "</td>" +
                baseProbCell +
                baseResCell +
                "<td>" + (r.tuned_pred !== undefined ? escapeHtml(String(r.tuned_pred)) : "—") + "</td>" +
                tunedProbCell +
                tunedResCell +
                "<td>" + matchCell + "</td>" +
                "</tr>"
            );
        })
        .join("");

    const headerHtml =
        "<tr>" +
        "<th>Row</th>" +
        (hasActual ? "<th>Actual</th>" : "") +
        "<th>" + escapeHtml(leftLabel) + " Pred</th>" +
        (isCls ? "<th>" + escapeHtml(leftLabel) + " Prob</th>" : "") +
        (isCls && hasActual ? "<th>" + escapeHtml(leftLabel) + " vs Actual</th>" : "") +
        "<th>" + escapeHtml(rightLabel) + " Pred</th>" +
        (isCls ? "<th>" + escapeHtml(rightLabel) + " Prob</th>" : "") +
        (isCls && hasActual ? "<th>" + escapeHtml(rightLabel) + " vs Actual</th>" : "") +
        "<th>Pair Agree</th>" +
        "</tr>";

    return (
        '<div class="compare-banner">' +
        '<div class="banner-left">' +
        gtHtml +
        agreeHtml +
        '<span class="delta-text">' + escapeHtml(data.filename || "uploaded.csv") + "  •  " + data.total_rows.toLocaleString() + " rows</span>" +
        "</div>" +
        dlHtml +
        "</div>" +
        renderDeltaStrip(data.metric_deltas, leftLabel, rightLabel) +
        '<div class="compare-grid">' +
        renderCsvVariantCard(leftLabel, false, data.baseline, data.task) +
        renderCsvVariantCard(rightLabel, true, data.tuned, data.task) +
        "</div>" +
        renderInputSummaryNote(data.input_summary) +
        renderEvalPlotPanel(data.eval_plot_base64, data.model_key || "model", data.filename) +
        '<div class="compare-table-wrap">' +
        '<div class="table-caption">Previewing first ' + (data.preview ? data.preview.length : 0) + " of " + data.total_rows.toLocaleString() + " rows" +
        (hasActual && isCls ? " (Pair Agree = models match each other; vs Actual = matches IsCanceled)" : "") + "</div>" +
        '<table class="compare-table">' +
        "<thead>" + headerHtml + "</thead>" +
        "<tbody>" + rowsHtml + "</tbody>" +
        "</table>" +
        "</div>"
    );
}

function renderModelPage(task) {
    document.body.classList.remove("eda-active");
    const meta = TASK_META[task];
    let activeModels = meta.fallbackModels.slice();
    let activeCols = meta.defaultCols.slice();
    const savedInputValues = {};

    function formatOptionLabel(m) {
        const cmp = m.comparison_title || ((m.left_label || "Baseline") + " vs " + (m.right_label || "Tuned"));
        return m.display_name + " (" + cmp + ")";
    }

    const initialOptions =
        activeModels.length > 0
            ? activeModels
                .map(function (m) {
                    return '<option value="' + escapeHtml(m.key) + '">' + escapeHtml(formatOptionLabel(m)) + "</option>";
                })
                .join("")
            : '<option value="">No models registered yet</option>';

    mainContent.innerHTML =
        '<div class="page-header">' +
        '<div class="breadcrumb">' +
        ICONS[task] +
        " INTELLIGENCE DIVISION / " + meta.label +
        "</div>" +
        '<h1 class="page-title">' +
        meta.titleWhite + ' <span class="accent">' + meta.titleGreen + "</span>" +
        "</h1>" +
        '<p class="page-subtitle">' + meta.subtitle + "</p>" +
        "</div>" +

        '<div class="content-card">' +
        '<div class="card-label card-label-spaced">SELECT MODEL PAIR</div>' +
        '<div class="model-select-bar">' +
        '<select id="model-select" class="doom-input">' + initialOptions + "</select>" +
        '<div id="model-status-pills" class="status-pill-row"></div>' +
        "</div>" +
        "</div>" +

        '<div class="content-card">' +
        '<div class="card-label">MANUAL INPUT</div>' +
        '<p class="card-hint" id="manual-hint">Showing ' + activeCols.length + " active features (scroll horizontally to view all).</p>" +
        '<form id="predict-form">' +
        '<div class="table-scroll" id="features-table-wrap">' +
        renderFeatureTable(activeCols, savedInputValues) +
        "</div>" +
        '<div class="action-right">' +
        '<button type="submit" id="predict-btn" class="doom-btn">Predict</button>' +
        "</div>" +
        "</form>" +
        '<div id="manual-result" class="compare-output"></div>' +
        "</div>" +

        '<div class="content-card">' +
        '<div class="card-label">BATCH PREDICTION (CSV)</div>' +
        '<p class="card-hint">Upload any CSV containing the required columns (extra/leaky columns are ignored automatically; if IsCanceled is present, full evaluation metrics, confusion matrices, and ROC/PR curves are computed).</p>' +
        '<form id="csv-form" class="csv-row">' +
        '<input type="file" id="csv-file" accept=".csv" class="doom-input" required />' +
        '<button type="submit" id="csv-btn" class="doom-btn secondary">Upload &amp; Compare</button>' +
        "</form>" +
        '<div id="csv-result" class="compare-output"></div>' +
        "</div>";

    const modelSelect = document.getElementById("model-select");
    const statusPills = document.getElementById("model-status-pills");
    const manualHint = document.getElementById("manual-hint");
    const tableWrap = document.getElementById("features-table-wrap");
    const predictBtn = document.getElementById("predict-btn");

    function captureCurrentInputs() {
        activeCols.forEach(function (colName) {
            const el = document.getElementById("feat-" + colName);
            if (el) savedInputValues[colName] = el.value;
        });
    }

    function currentButtonLabel(chosen) {
        if (!chosen) return "Predict";
        const cmp = chosen.comparison_title || ((chosen.left_label || "Baseline") + " vs " + (chosen.right_label || "Tuned"));
        return "Predict (" + cmp + ")";
    }

    function syncSelectedModelUI() {
        captureCurrentInputs();
        const chosen = activeModels.find(function (m) { return m.key === modelSelect.value; });
        if (!chosen) {
            statusPills.innerHTML =
                '<span class="model-status-pill warn">Register models in backend/main.py</span>';
            predictBtn.textContent = "Predict";
            return;
        }

        const leftLabel = chosen.left_label || "Baseline";
        const rightLabel = chosen.right_label || "Tuned";
        predictBtn.textContent = currentButtonLabel(chosen);

        if (chosen.baseline || chosen.tuned) {
            statusPills.innerHTML =
                renderVariantStatusPill(leftLabel, chosen.baseline) +
                renderVariantStatusPill(rightLabel, chosen.tuned);
        }

        if (chosen.expected_cols && chosen.expected_cols.length) {
            activeCols = chosen.expected_cols.slice();
            tableWrap.innerHTML = renderFeatureTable(activeCols, savedInputValues);
            manualHint.textContent =
                "Showing " + activeCols.length + " active features detected for " + chosen.display_name +
                " (scroll horizontally to view all; engineered features are computed inside the pipeline).";
        }
    }

    modelSelect.addEventListener("change", syncSelectedModelUI);

    fetch(API_BASE + "/models/" + task)
        .then(function (res) { return res.ok ? res.json() : null; })
        .then(function (info) {
            if (!info || !info.models) return;
            activeModels = info.models;
            if (activeModels.length === 0) {
                modelSelect.innerHTML = '<option value="">No models registered yet</option>';
                statusPills.innerHTML =
                    '<span class="model-status-pill warn">Add ' + escapeHtml(task) + " models to MODEL_SPECS</span>";
                predictBtn.textContent = "Predict";
                return;
            }
            modelSelect.innerHTML = activeModels
                .map(function (m) {
                    return '<option value="' + escapeHtml(m.key) + '">' + escapeHtml(formatOptionLabel(m)) + "</option>";
                })
                .join("");
            syncSelectedModelUI();
        })
        .catch(function () {
            statusPills.innerHTML =
                '<span class="model-status-pill err">Backend offline (port 8000)</span>';
        });

    document.getElementById("predict-form").addEventListener("submit", async function (e) {
        e.preventDefault();
        const selectedModel = modelSelect.value;
        const chosen = activeModels.find(function (m) { return m.key === selectedModel; });
        const resultBox = document.getElementById("manual-result");

        if (!selectedModel) {
            resultBox.style.display = "block";
            resultBox.innerHTML = '<div class="plot-error">No model is registered for ' + escapeHtml(task) + " yet.</div>";
            return;
        }

        const features = {};
        activeCols.forEach(function (colName) {
            const f = getFeatureDef(colName);
            const el = document.getElementById("feat-" + colName);
            if (!el) return;
            const val = el.value;
            features[colName] =
                f.type === "number" || f.asNumber ? (val === "" ? null : Number(val)) : val;
        });

        predictBtn.disabled = true;
        predictBtn.textContent = "Predicting...";
        resultBox.style.display = "block";
        resultBox.innerHTML = '<div class="summary-footnote">Running side-by-side inference...</div>';

        try {
            const res = await fetch(API_BASE + "/predict/" + task, {
                method: "POST",
                headers: { "Content-Type": "application/json" },
                body: JSON.stringify({ model: selectedModel, features: features })
            });
            if (!res.ok) throw new Error(await parseErrorDetail(res));
            const data = await res.json();
            resultBox.innerHTML = renderManualComparison(data);
        } catch (err) {
            resultBox.innerHTML =
                '<div class="plot-error">' +
                escapeHtml("Error connecting to " + API_BASE + "/predict/" + task + ":\n" + err.message) +
                "</div>";
        } finally {
            predictBtn.disabled = false;
            predictBtn.textContent = currentButtonLabel(chosen);
        }
    });

    document.getElementById("csv-form").addEventListener("submit", async function (e) {
        e.preventDefault();
        const selectedModel = modelSelect.value;
        const fileInput = document.getElementById("csv-file");
        const resultBox = document.getElementById("csv-result");
        const csvBtn = document.getElementById("csv-btn");

        if (!selectedModel) {
            resultBox.style.display = "block";
            resultBox.innerHTML = '<div class="plot-error">No model is registered for ' + escapeHtml(task) + " yet.</div>";
            return;
        }
        if (!fileInput.files.length) return;

        const formData = new FormData();
        formData.append("file", fileInput.files[0]);
        formData.append("model", selectedModel);

        csvBtn.disabled = true;
        csvBtn.textContent = "Running CSV...";
        resultBox.style.display = "block";
        resultBox.innerHTML = '<div class="summary-footnote">Uploading CSV and evaluating predictions vs actual labels...</div>';

        try {
            const res = await fetch(API_BASE + "/predict-csv/" + task, {
                method: "POST",
                body: formData
            });
            if (!res.ok) throw new Error(await parseErrorDetail(res));
            const data = await res.json();
            resultBox.innerHTML = renderCsvComparison(data);
        } catch (err) {
            resultBox.innerHTML =
                '<div class="plot-error">' +
                escapeHtml("Error uploading CSV:\n" + err.message) +
                "</div>";
        } finally {
            csvBtn.disabled = false;
            csvBtn.textContent = "Upload & Compare";
        }
    });
}

function buildGroupedOptions(numericCols, categoricalCols, defaultVal) {
    let html = "";
    if (numericCols.length > 0) {
        html += '<optgroup label="Numeric">';
        numericCols.forEach(function (col) {
            const sel = col === defaultVal ? " selected" : "";
            html += '<option value="' + escapeHtml(col) + '"' + sel + ">" + escapeHtml(col) + "</option>";
        });
        html += "</optgroup>";
    }
    if (categoricalCols.length > 0) {
        html += '<optgroup label="Categorical / ID / Date">';
        categoricalCols.forEach(function (col) {
            const sel = col === defaultVal ? " selected" : "";
            html += '<option value="' + escapeHtml(col) + '"' + sel + ">" + escapeHtml(col) + "</option>";
        });
        html += "</optgroup>";
    }
    return html;
}

function renderEDA() {
    document.body.classList.add("eda-active");

    const defaultNumeric = ALL_HOTEL_FEATURES
        .filter(function (f) { return f.type === "number"; })
        .map(function (f) { return f.name; });
    const defaultCat = ALL_HOTEL_FEATURES
        .filter(function (f) { return f.type !== "number"; })
        .map(function (f) { return f.name; });

    mainContent.innerHTML =
        '<div class="eda-header">' +
        "<div>" +
        '<div class="breadcrumb">' + ICONS.eda + " INTELLIGENCE DIVISION / EDA</div>" +
        '<h1 class="page-title">EXPLORATORY <span class="accent">DATA ANALYSIS</span></h1>' +
        "</div>" +
        '<div class="eda-dataset-badge" id="dataset-badge">Dataset: backend/H2.csv</div>' +
        "</div>" +

        '<div class="content-card eda-config-card">' +
        '<form id="eda-form" class="eda-toolbar">' +
        '<div class="eda-field">' +
        '<label for="plot-type">Plot Type</label>' +
        '<select id="plot-type" class="doom-input">' +
        '<option value="histogram">Histogram / Distribution</option>' +
        '<option value="boxplot">Boxplot (Numeric)</option>' +
        '<option value="barplot">Barplot (Top 15)</option>' +
        '<option value="scatter">Scatter Plot (2 Features)</option>' +
        '<option value="heatmap">Correlation Heatmap</option>' +
        "</select>" +
        "</div>" +
        '<div class="eda-field">' +
        '<label for="feature-x">Feature 1 (X-axis)</label>' +
        '<select id="feature-x" class="doom-input">' +
        buildGroupedOptions(defaultNumeric, defaultCat, "ADR") +
        "</select>" +
        "</div>" +
        '<div class="eda-field">' +
        '<label for="feature-y">Feature 2 (Y-axis)</label>' +
        '<select id="feature-y" class="doom-input">' +
        buildGroupedOptions(defaultNumeric, defaultCat, "LeadTime") +
        "</select>" +
        "</div>" +
        '<button type="submit" id="plot-btn" class="doom-btn">Plot</button>' +
        "</form>" +
        "</div>" +

        '<div class="content-card eda-plot-card">' +
        '<div class="plot-card-header">' +
        '<div class="plot-meta">' +
        '<div class="card-label" id="plot-heading" style="margin-bottom:0;">VISUALIZATION OUTPUT</div>' +
        '<span class="plot-note" id="plot-note" style="display:none;"></span>' +
        "</div>" +
        '<a id="download-plot-btn" class="doom-btn secondary compact" style="display:none;" download="eda_plot.png">Download PNG</a>' +
        "</div>" +
        '<div class="plot-stage" id="plot-stage">' +
        '<div class="plot-empty">' +
        "Select a plot type and feature(s) above, then click <strong>Plot</strong>.<br/>" +
        "All charts are generated directly from <strong>backend/H2.csv</strong> and fitted to this window." +
        "</div>" +
        "</div>" +
        "</div>";

    const plotTypeSelect = document.getElementById("plot-type");
    const featureXSelect = document.getElementById("feature-x");
    const featureYSelect = document.getElementById("feature-y");
    const plotBtn = document.getElementById("plot-btn");
    const plotHeading = document.getElementById("plot-heading");
    const plotNote = document.getElementById("plot-note");
    const downloadBtn = document.getElementById("download-plot-btn");
    const plotStage = document.getElementById("plot-stage");
    const datasetBadge = document.getElementById("dataset-badge");

    function syncEdaInputs() {
        const type = plotTypeSelect.value;
        featureXSelect.disabled = type === "heatmap";
        featureYSelect.disabled = type !== "scatter";
    }

    plotTypeSelect.addEventListener("change", syncEdaInputs);
    syncEdaInputs();

    fetch(API_BASE + "/eda/columns")
        .then(function (res) { return res.ok ? res.json() : null; })
        .then(function (info) {
            if (!info || !info.columns) return;
            const num = info.numeric || [];
            const cat = info.categorical || [];
            const xDefault = num.indexOf("ADR") !== -1 ? "ADR" : (num[0] || cat[0] || "");
            const yDefault = num.indexOf("LeadTime") !== -1 ? "LeadTime" : (num[1] || num[0] || cat[0] || "");
            featureXSelect.innerHTML = buildGroupedOptions(num, cat, xDefault);
            featureYSelect.innerHTML = buildGroupedOptions(num, cat, yDefault);
            datasetBadge.textContent =
                "H2.csv  •  " + info.rows.toLocaleString() + " rows  •  " + info.columns.length + " cols";
        })
        .catch(function () {});

    document.getElementById("eda-form").addEventListener("submit", async function (e) {
        e.preventDefault();
        const plotType = plotTypeSelect.value;
        const featureX = plotType === "heatmap" ? null : featureXSelect.value;
        const featureY = plotType === "scatter" ? featureYSelect.value : null;

        plotBtn.disabled = true;
        plotBtn.textContent = "Plotting...";
        plotNote.style.display = "none";
        downloadBtn.style.display = "none";
        plotStage.innerHTML = '<div class="plot-empty">Generating visualization from backend...</div>';

        try {
            const res = await fetch(API_BASE + "/eda/plot", {
                method: "POST",
                headers: { "Content-Type": "application/json" },
                body: JSON.stringify({
                    plot_type: plotType,
                    feature_x: featureX,
                    feature_y: featureY
                })
            });
            if (!res.ok) throw new Error(await parseErrorDetail(res));
            const data = await res.json();

            if (data.image_base64) {
                const dataUrl = "data:image/png;base64," + data.image_base64;
                plotStage.innerHTML = '<img src="' + dataUrl + '" alt="EDA Plot" />';
                plotHeading.textContent = (data.title || plotType.toUpperCase()).toUpperCase();
                downloadBtn.href = dataUrl;
                downloadBtn.download =
                    "eda_" + plotType + (featureX ? "_" + featureX : "") + ".png";
                downloadBtn.style.display = "inline-flex";

                if (data.note) {
                    plotNote.textContent = data.note;
                    plotNote.style.display = "inline-block";
                }
            } else {
                plotStage.innerHTML =
                    '<div class="plot-error">Backend did not return image_base64.</div>';
            }
        } catch (err) {
            plotStage.innerHTML =
                '<div class="plot-error">' +
                escapeHtml("Error connecting to " + API_BASE + "/eda/plot:\n" + err.message) +
                "</div>";
        } finally {
            plotBtn.disabled = false;
            plotBtn.textContent = "Plot";
        }
    });
}

renderModelPage("classification");
