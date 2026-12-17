const API_BASE = "http://127.0.0.1:8000";

const HOTEL_FEATURES = [
    { name: "ADR", type: "number", step: "0.01", defaultValue: 100.0 },
    { name: "Adults", type: "number", step: "1", defaultValue: 2 },
    { name: "Agent", type: "text", defaultValue: "9" },
    { name: "ArrivalDateDayOfMonth", type: "number", step: "1", defaultValue: 15 },
    {
        name: "ArrivalDateMonth",
        type: "select",
        defaultValue: "July",
        options: [
            "January", "February", "March", "April", "May", "June",
            "July", "August", "September", "October", "November", "December"
        ]
    },
    { name: "ArrivalDateWeekNumber", type: "number", step: "1", defaultValue: 29 },
    { name: "ArrivalDateYear", type: "number", step: "1", defaultValue: 2016 },
    { name: "AssignedRoomType", type: "text", defaultValue: "A" },
    { name: "Babies", type: "number", step: "1", defaultValue: 0 },
    { name: "BookingChanges", type: "number", step: "1", defaultValue: 0 },
    { name: "Children", type: "number", step: "1", defaultValue: 0 },
    { name: "Company", type: "text", defaultValue: "NULL" },
    { name: "Country", type: "text", defaultValue: "PRT" },
    {
        name: "CustomerType",
        type: "select",
        defaultValue: "Transient",
        options: ["Contract", "Group", "Transient", "Transient-party"]
    },
    { name: "DaysInWaitingList", type: "number", step: "1", defaultValue: 0 },
    {
        name: "DepositType",
        type: "select",
        defaultValue: "No Deposit",
        options: ["No Deposit", "Non Refund", "Refundable"]
    },
    {
        name: "DistributionChannel",
        type: "select",
        defaultValue: "TA/TO",
        options: ["TA/TO", "Direct", "Corporate", "GDS", "Undefined"]
    },
    { name: "IsCanceled", type: "select", defaultValue: "0", options: ["0", "1"] },
    { name: "IsRepeatedGuest", type: "select", defaultValue: "0", options: ["0", "1"] },
    { name: "LeadTime", type: "number", step: "1", defaultValue: 30 },
    { name: "MarketSegment", type: "text", defaultValue: "Online TA" },
    {
        name: "Meal",
        type: "select",
        defaultValue: "BB",
        options: ["BB", "HB", "FB", "SC", "Undefined"]
    },
    { name: "PreviousBookingsNotCanceled", type: "number", step: "1", defaultValue: 0 },
    { name: "PreviousCancellations", type: "number", step: "1", defaultValue: 0 },
    { name: "RequiredCardParkingSpaces", type: "number", step: "1", defaultValue: 0 },
    {
        name: "ReservationStatus",
        type: "select",
        defaultValue: "Check-Out",
        options: ["Check-Out", "Canceled", "No-Show"]
    },
    { name: "ReservationStatusDate", type: "date", defaultValue: "2016-07-18" },
    { name: "ReservedRoomType", type: "text", defaultValue: "A" },
    { name: "StaysInWeekendNights", type: "number", step: "1", defaultValue: 1 },
    { name: "StaysInWeekNights", type: "number", step: "1", defaultValue: 2 },
    { name: "TotalOfSpecialRequests", type: "number", step: "1", defaultValue: 1 }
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
        subtitle: "Predict continuous values using trained machine learning models.",
        models: ["Linear Regression", "Random Forest Regressor", "XGBoost Regressor"]
    },
    classification: {
        label: "CLASSIFICATION",
        titleWhite: "CLASSIFICATION",
        titleGreen: "ANALYSIS",
        subtitle: "Predict booking cancellation and categorical outcomes.",
        models: ["Logistic Regression", "Random Forest Classifier", "Neural Network"]
    },
    clustering: {
        label: "CLUSTERING",
        titleWhite: "CLUSTERING",
        titleGreen: "ANALYSIS",
        subtitle: "Group hotel bookings into meaningful segments using unsupervised learning.",
        models: ["K-Means", "DBSCAN", "Agglomerative Clustering"]
    }
};

const mainContent = document.getElementById("main-content");
const navButtons = document.querySelectorAll(".nav-link");

function escapeHtml(str) {
    return String(str)
        .replace(/&/g, "&amp;")
        .replace(/</g, "&lt;")
        .replace(/>/g, "&gt;")
        .replace(/"/g, "&quot;");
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

function renderInputField(f) {
    if (f.type === "select") {
        const opts = f.options
            .map(function (o) {
                const sel = o === f.defaultValue ? " selected" : "";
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
        escapeHtml(f.defaultValue) +
        '" placeholder="Value" class="doom-input" />'
    );
}

async function parseErrorDetail(res) {
    try {
        const body = await res.json();
        if (body && body.detail) return String(body.detail);
    } catch (_) {}
    return "HTTP " + res.status;
}

function renderModelPage(task) {
    document.body.classList.remove("eda-active");
    const meta = TASK_META[task];

    const modelOptions = meta.models
        .map(function (m) {
            return '<option value="' + escapeHtml(m) + '">' + escapeHtml(m) + "</option>";
        })
        .join("");

    const tableHeaders = HOTEL_FEATURES.map(function (f) {
        return "<th>" + escapeHtml(f.name) + "</th>";
    }).join("");

    const tableInputs = HOTEL_FEATURES.map(function (f) {
        return "<td>" + renderInputField(f) + "</td>";
    }).join("");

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
        '<div class="card-label card-label-spaced">SELECT MODEL</div>' +
        '<div class="model-select-row">' +
        '<select id="model-select" class="doom-input">' + modelOptions + "</select>" +
        "</div>" +
        "</div>" +

        '<div class="content-card">' +
        '<div class="card-label">MANUAL INPUT</div>' +
        '<p class="card-hint">Enter or adjust the 31 feature values below (scroll horizontally to view all).</p>' +
        '<form id="predict-form">' +
        '<div class="table-scroll">' +
        '<table class="features-table">' +
        "<thead><tr>" + tableHeaders + "</tr></thead>" +
        "<tbody><tr>" + tableInputs + "</tr></tbody>" +
        "</table>" +
        "</div>" +
        '<div class="action-right">' +
        '<button type="submit" class="doom-btn">Predict</button>' +
        "</div>" +
        "</form>" +
        '<div id="manual-result" class="result-panel"></div>' +
        "</div>" +

        '<div class="content-card">' +
        '<div class="card-label">BATCH PREDICTION (CSV)</div>' +
        '<p class="card-hint">Upload a CSV file containing the 31 feature columns to predict in bulk.</p>' +
        '<form id="csv-form" class="csv-row">' +
        '<input type="file" id="csv-file" accept=".csv" class="doom-input" required />' +
        '<button type="submit" class="doom-btn secondary">Upload &amp; Predict</button>' +
        "</form>" +
        '<div id="csv-result" class="result-panel"></div>' +
        "</div>";

    document.getElementById("predict-form").addEventListener("submit", async function (e) {
        e.preventDefault();
        const selectedModel = document.getElementById("model-select").value;
        const resultBox = document.getElementById("manual-result");

        const features = {};
        HOTEL_FEATURES.forEach(function (f) {
            const val = document.getElementById("feat-" + f.name).value;
            features[f.name] = f.type === "number" ? (val === "" ? 0 : Number(val)) : val;
        });

        resultBox.style.display = "block";
        resultBox.textContent = "Sending to backend...";

        try {
            const res = await fetch(API_BASE + "/predict/" + task, {
                method: "POST",
                headers: { "Content-Type": "application/json" },
                body: JSON.stringify({ model: selectedModel, features: features })
            });
            if (!res.ok) throw new Error(await parseErrorDetail(res));
            const data = await res.json();
            resultBox.textContent = JSON.stringify(data, null, 2);
        } catch (err) {
            resultBox.textContent =
                "Error connecting to " + API_BASE + "/predict/" + task + ": " + err.message;
        }
    });

    document.getElementById("csv-form").addEventListener("submit", async function (e) {
        e.preventDefault();
        const selectedModel = document.getElementById("model-select").value;
        const fileInput = document.getElementById("csv-file");
        const resultBox = document.getElementById("csv-result");
        if (!fileInput.files.length) return;

        const formData = new FormData();
        formData.append("file", fileInput.files[0]);
        formData.append("model", selectedModel);

        resultBox.style.display = "block";
        resultBox.textContent = "Uploading CSV...";

        try {
            const res = await fetch(API_BASE + "/predict-csv/" + task, {
                method: "POST",
                body: formData
            });
            if (!res.ok) throw new Error(await parseErrorDetail(res));
            const data = await res.json();
            resultBox.textContent = JSON.stringify(data, null, 2);
        } catch (err) {
            resultBox.textContent = "Error uploading CSV: " + err.message;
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

    const defaultNumeric = HOTEL_FEATURES
        .filter(function (f) { return f.type === "number"; })
        .map(function (f) { return f.name; });
    const defaultCat = HOTEL_FEATURES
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

    // Pull exact column names and row count from H2.csv when backend is reachable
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

renderModelPage("regression");
