/**
 * AML Shield v2 — Main Application Logic
 * Handles transaction submission, CSV upload, accounts panel, and multi-currency.
 */

const API_BASE = "http://127.0.0.1:5000/api";

// ─── State ──────────────────────────────────────────────────────────────
let allTransactions = [];
let filterMode = "all";
let selectedCurrency = "INR";

const CURRENCY_SYMBOLS = {
    INR: "\u20B9",
    USD: "$",
    ETH: "\u039E",
    BTC: "\u20BF",
};

// ─── DOM Elements ───────────────────────────────────────────────────────
const form = document.getElementById("transaction-form");
const submitBtn = document.getElementById("submit-btn");
const analysisResult = document.getElementById("analysis-result");
const tbody = document.getElementById("transaction-tbody");

const totalCountEl = document.getElementById("total-count");
const normalCountEl = document.getElementById("normal-count");
const suspiciousCountEl = document.getElementById("suspicious-count");
const detectionRateEl = document.getElementById("detection-rate");
const flaggedCountEl = document.getElementById("flagged-count");

const blockchainStatus = document.getElementById("blockchain-status");
const mlStatus = document.getElementById("ml-status");

// ─── Initialize ─────────────────────────────────────────────────────────
document.addEventListener("DOMContentLoaded", () => {
    checkHealth();
    setInterval(checkHealth, 15000);
    
    form.addEventListener("submit", handleSubmit);
    
    // Filter buttons
    document.getElementById("filter-all").addEventListener("click", () => setFilter("all"));
    document.getElementById("filter-suspicious").addEventListener("click", () => setFilter("suspicious"));
    
    // Chart tabs
    document.querySelectorAll(".chart-tab").forEach(tab => {
        tab.addEventListener("click", () => switchChart(tab.dataset.chart));
    });
    
    // Currency selector
    document.querySelectorAll(".currency-pill").forEach(pill => {
        pill.addEventListener("click", () => {
            document.querySelectorAll(".currency-pill").forEach(p => p.classList.remove("active"));
            pill.classList.add("active");
            selectedCurrency = pill.dataset.currency;
            document.getElementById("currency-prefix").textContent = CURRENCY_SYMBOLS[selectedCurrency] || selectedCurrency;
        });
    });
    
    // CSV Upload
    setupUpload();
    
    // Load existing data from DB
    loadTransactionsFromDB();
    loadAccounts(true);
});

// ─── API Communication ──────────────────────────────────────────────────
async function checkHealth() {
    try {
        const res = await fetch(`${API_BASE}/health`, { signal: AbortSignal.timeout(3000) });
        const data = await res.json();
        
        if (data.ml_model_loaded) {
            const modelType = data.ml_model_type || "Active";
            setStatus(mlStatus, "connected", `ML: ${modelType}`);
        } else {
            setStatus(mlStatus, "warning", "ML: Rules Only");
        }
        
        setStatus(blockchainStatus, "connected", "Backend: Connected");
        
        // Load stats from DB
        const statsRes = await fetch(`${API_BASE}/stats`);
        const stats = await statsRes.json();
        updateStatsFromDB(stats);
        
    } catch (err) {
        setStatus(blockchainStatus, "disconnected", "Backend: Offline");
        setStatus(mlStatus, "disconnected", "ML Model: Offline");
    }
}

function setStatus(el, status, text) {
    el.className = `status-badge status-${status}`;
    el.querySelector(".status-text").textContent = text;
}

async function submitTransaction(data) {
    const res = await fetch(`${API_BASE}/transaction`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify(data),
    });
    
    if (!res.ok) {
        const err = await res.json();
        throw new Error(err.error || "Submission failed");
    }
    
    return await res.json();
}

// ─── Form Submission ────────────────────────────────────────────────────
async function handleSubmit(e) {
    e.preventDefault();
    
    const senderId = document.getElementById("sender-id").value.trim();
    const receiverId = document.getElementById("receiver-id").value.trim();
    const amount = parseFloat(document.getElementById("tx-amount").value);
    const txType = document.getElementById("tx-type").value;
    
    if (!senderId || !receiverId || isNaN(amount) || amount <= 0) {
        showNotification("Please fill all fields correctly", "error");
        return;
    }
    
    submitBtn.disabled = true;
    submitBtn.innerHTML = `<svg class="spinner" viewBox="0 0 24 24"><circle cx="12" cy="12" r="10" stroke="currentColor" stroke-width="3" fill="none" stroke-dasharray="40 60"/></svg> Analyzing...`;
    
    try {
        const result = await submitTransaction({
            sender_id: senderId,
            receiver_id: receiverId,
            amount: amount,
            currency: selectedCurrency,
            tx_type: txType,
        });
        
        const tx = result.transaction;
        allTransactions.unshift(tx);
        
        showAnalysisResult(tx);
        updateTable();
        updateStats();
        loadAccounts(true);
        
        if (typeof updateAllCharts === "function") {
            updateAllCharts(allTransactions);
        }
        
        if (tx.is_suspicious) {
            if (typeof window.ethereum !== "undefined" && !connectedAddress) {
                await connectWallet();
            }
            if (connectedAddress) {
                await recordOnChain(tx.tx_id, tx.sender_id, tx.receiver_id, tx.amount, tx.hybrid_score);
            } else {
                showNotification("Wallet not connected to record on-chain.", "warning");
            }
        }
        
        form.reset();
        
    } catch (err) {
        const localResult = analyzeLocally(senderId, receiverId, amount, txType);
        allTransactions.unshift(localResult);
        showAnalysisResult(localResult);
        updateTable();
        updateStats();
        if (typeof updateAllCharts === "function") {
            updateAllCharts(allTransactions);
        }

        if (localResult.is_suspicious) {
            if (typeof window.ethereum !== "undefined" && !connectedAddress) {
                await connectWallet();
            }
            if (connectedAddress) {
                await recordOnChain(localResult.tx_id, localResult.sender_id, localResult.receiver_id, localResult.amount, localResult.hybrid_score);
            } else {
                showNotification("Wallet not connected to record on-chain.", "warning");
            }
        }
        
        form.reset();
    } finally {
        submitBtn.disabled = false;
        submitBtn.innerHTML = `<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2"><path d="M22 2L11 13"/><polygon points="22 2 15 22 11 13 2 9 22 2"/></svg> Analyze Transaction`;
    }
}

// ─── Local Analysis (when backend is offline) ───────────────────────────
function analyzeLocally(senderId, receiverId, amount, txType) {
    const txId = generateTxId();
    const currency = selectedCurrency;
    const thresholds = {
        INR: 500000, USD: 10000, ETH: 10, BTC: 0.5
    };
    const threshold = thresholds[currency] || 500000;
    
    let ruleScore = 0;
    const rules = {};
    
    // Rule: High amount
    rules.high_amount = amount >= threshold;
    if (rules.high_amount) ruleScore += 0.15;
    
    // Rule: Just below threshold
    rules.just_below_threshold = amount >= threshold * 0.9 && amount < threshold;
    if (rules.just_below_threshold) ruleScore += 0.07;
    
    // Rule: Round amount
    rules.round_amount = amount % (threshold / 10) === 0 && amount > 0;
    if (rules.round_amount) ruleScore += 0.05;
    
    // Rule: Structuring (check recent transactions from same sender)
    const recentFromSender = allTransactions.filter(
        tx => tx.sender_id === senderId && 
        (new Date() - new Date(tx.timestamp)) < 86400000
    );
    const totalVol = recentFromSender.reduce((s, tx) => s + tx.amount, 0) + amount;
    rules.structuring = totalVol >= threshold && amount < threshold && recentFromSender.length >= 2;
    if (rules.structuring) ruleScore += 0.15;
    
    // Rule: Rapid frequency
    const recent1h = allTransactions.filter(
        tx => tx.sender_id === senderId &&
        (new Date() - new Date(tx.timestamp)) < 3600000
    );
    rules.rapid_frequency = recent1h.length >= 5;
    if (rules.rapid_frequency) ruleScore += 0.10;
    
    // Rule: High deviation
    if (recentFromSender.length >= 3) {
        const amounts = recentFromSender.map(tx => tx.amount);
        const mean = amounts.reduce((a, b) => a + b, 0) / amounts.length;
        const std = Math.sqrt(amounts.reduce((s, a) => s + (a - mean) ** 2, 0) / amounts.length);
        rules.high_deviation = std > 0 && Math.abs(amount - mean) / std > 3;
    } else {
        rules.high_deviation = false;
    }
    if (rules.high_deviation) ruleScore += 0.10;
    
    // Rule: Many recipients
    const uniqueReceivers = new Set(recentFromSender.map(tx => tx.receiver_id));
    uniqueReceivers.add(receiverId);
    rules.many_recipients = uniqueReceivers.size > 10;
    if (rules.many_recipients) ruleScore += 0.08;
    
    // Rule: Circular trading
    const reverseExists = allTransactions.some(
        tx => tx.sender_id === receiverId && tx.receiver_id === senderId
    );
    rules.circular_trading = reverseExists;
    if (rules.circular_trading) ruleScore += 0.10;
    
    rules.rapid_movement = false;
    rules.dormant_spike = false;
    
    // ML-like anomaly score
    const meanAmount = 25000;
    const stdAmount = 15000;
    const zscore = Math.abs((amount - meanAmount) / stdAmount);
    let anomalyScore = Math.min(1, zscore / 10);
    // Boost if structuring detected
    if (rules.structuring) anomalyScore = Math.min(1, anomalyScore + 0.3);
    if (rules.rapid_frequency) anomalyScore = Math.min(1, anomalyScore + 0.2);
    
    const hybridScore = 0.5 * anomalyScore + 0.5 * ruleScore;
    const isSuspicious = hybridScore >= 0.5;
    
    return {
        tx_id: txId,
        timestamp: new Date().toISOString(),
        sender_id: senderId,
        receiver_id: receiverId,
        amount: amount,
        currency: currency,
        tx_type: txType,
        anomaly_score: parseFloat(anomalyScore.toFixed(4)),
        rule_score: parseFloat(ruleScore.toFixed(4)),
        hybrid_score: parseFloat(hybridScore.toFixed(4)),
        is_suspicious: isSuspicious,
        classification: isSuspicious ? "SUSPICIOUS" : "NORMAL",
        rule_breakdown: rules,
        threshold: 0.5,
        local_analysis: true,
    };
}

function generateTxId() {
    return 'tx_' + Math.random().toString(36).substr(2, 8);
}

// ─── Analysis Result Display ────────────────────────────────────────────
function showAnalysisResult(tx) {
    analysisResult.classList.remove("hidden", "result-suspicious", "result-normal");
    
    if (tx.is_suspicious) {
        analysisResult.classList.add("result-suspicious");
        document.getElementById("result-icon").textContent = "\u{1F6A8}";
        document.getElementById("result-classification").textContent = "SUSPICIOUS TRANSACTION";
        document.getElementById("result-classification").style.color = "#ff4757";
    } else {
        analysisResult.classList.add("result-normal");
        document.getElementById("result-icon").textContent = "\u2705";
        document.getElementById("result-classification").textContent = "NORMAL TRANSACTION";
        document.getElementById("result-classification").style.color = "#00e676";
    }
    
    document.getElementById("result-tx-id").textContent = `ID: ${tx.tx_id}`;
    
    setTimeout(() => {
        animateBar("anomaly-score-bar", "anomaly-score-val", tx.anomaly_score);
        animateBar("rule-score-bar", "rule-score-val", tx.rule_score);
        animateBar("hybrid-score-bar", "hybrid-score-val", tx.hybrid_score);
    }, 100);
    
    const breakdownEl = document.getElementById("rule-breakdown");
    breakdownEl.innerHTML = "";
    
    if (tx.rule_breakdown) {
        const ruleLabels = {
            structuring: "Structuring",
            rapid_movement: "Rapid Movement",
            dormant_spike: "Dormant Spike",
            circular_trading: "Circular Trading",
            high_amount: "High Amount",
            round_amount: "Round Amount",
            high_deviation: "High Deviation",
            rapid_frequency: "Rapid Frequency",
            many_recipients: "Many Recipients",
            just_below_threshold: "Just Below Threshold",
        };
        
        Object.entries(tx.rule_breakdown).forEach(([rule, triggered]) => {
            const tag = document.createElement("span");
            tag.className = `rule-tag ${triggered ? "triggered" : "clear"}`;
            tag.innerHTML = `${triggered ? "\u26A0" : "\u2713"} ${ruleLabels[rule] || rule}`;
            breakdownEl.appendChild(tag);
        });
    }
}

function animateBar(barId, valId, score) {
    const bar = document.getElementById(barId);
    const val = document.getElementById(valId);
    bar.style.width = `${score * 100}%`;
    val.textContent = score.toFixed(4);
}

// ─── Table Update ───────────────────────────────────────────────────────
function updateTable() {
    const filtered = filterMode === "suspicious" 
        ? allTransactions.filter(tx => tx.is_suspicious)
        : allTransactions;
    
    if (filtered.length === 0) {
        tbody.innerHTML = `<tr class="empty-row"><td colspan="9">No transactions found.</td></tr>`;
        return;
    }
    
    tbody.innerHTML = filtered.slice(0, 50).map((tx, i) => {
        const statusClass = tx.is_suspicious ? "pill-suspicious" : "pill-normal";
        const rowClass = tx.is_suspicious ? "row-suspicious" : "";
        const animClass = i === 0 ? "row-new" : "";
        const sym = CURRENCY_SYMBOLS[tx.currency] || tx.currency || "\u20B9";
        
        return `
            <tr class="${rowClass} ${animClass}">
                <td>
                    <span class="status-pill ${statusClass}">
                        ${tx.is_suspicious ? "\u{1F6A8} SUSPICIOUS" : "\u2705 NORMAL"}
                    </span>
                </td>
                <td class="mono">${tx.tx_id}</td>
                <td>${tx.sender_id}</td>
                <td>${tx.receiver_id}</td>
                <td class="amount-cell">${sym}${formatAmount(tx.amount, tx.currency)}</td>
                <td class="score-cell ${getScoreClass(tx.anomaly_score)}">${(tx.anomaly_score || 0).toFixed(4)}</td>
                <td class="score-cell ${getScoreClass(tx.rule_score)}">${(tx.rule_score || 0).toFixed(4)}</td>
                <td class="score-cell ${getScoreClass(tx.hybrid_score)} bold">${(tx.hybrid_score || 0).toFixed(4)}</td>
                <td class="mono">${formatTime(tx.timestamp)}</td>
            </tr>
        `;
    }).join("");
}

function getScoreClass(score) {
    if (score >= 0.5) return "high";
    if (score >= 0.25) return "medium";
    return "low";
}

function formatAmount(amount, currency) {
    const curr = currency || selectedCurrency;
    if (curr === "ETH" || curr === "BTC") {
        return parseFloat(amount).toFixed(4);
    }
    if (curr === "INR") return formatINR(amount);
    return parseFloat(amount).toLocaleString("en-US", { minimumFractionDigits: 2, maximumFractionDigits: 2 });
}

function formatINR(amount) {
    const num = parseFloat(amount);
    const parts = num.toFixed(2).split(".");
    let intPart = parts[0];
    const decPart = parts[1];
    const lastThree = intPart.slice(-3);
    const rest = intPart.slice(0, -3);
    if (rest) {
        intPart = rest.replace(/\B(?=(\d{2})+(?!\d))/g, ",") + "," + lastThree;
    } else {
        intPart = lastThree;
    }
    return `${intPart}.${decPart}`;
}

function formatTime(timestamp) {
    const d = new Date(timestamp);
    return d.toLocaleTimeString("en-IN", { hour: "2-digit", minute: "2-digit", second: "2-digit" });
}

// ─── Stats Update ───────────────────────────────────────────────────────
function updateStats() {
    const total = allTransactions.length;
    const suspicious = allTransactions.filter(tx => tx.is_suspicious).length;
    const normal = total - suspicious;
    const rate = total > 0 ? ((suspicious / total) * 100).toFixed(1) : "0.0";
    
    animateCounter(totalCountEl, total);
    animateCounter(normalCountEl, normal);
    animateCounter(suspiciousCountEl, suspicious);
    detectionRateEl.textContent = `${rate}%`;
}

function updateStatsFromDB(stats) {
    animateCounter(totalCountEl, stats.total_transactions || 0);
    animateCounter(normalCountEl, stats.normal_count || 0);
    animateCounter(suspiciousCountEl, stats.suspicious_count || 0);
    if (flaggedCountEl) animateCounter(flaggedCountEl, stats.flagged_accounts || 0);
    detectionRateEl.textContent = `${stats.detection_rate || 0}%`;
}

function animateCounter(el, target) {
    const current = parseInt(el.textContent) || 0;
    if (current === target) return;
    
    const duration = 400;
    const start = performance.now();
    
    function step(now) {
        const elapsed = now - start;
        const progress = Math.min(elapsed / duration, 1);
        const eased = 1 - Math.pow(1 - progress, 3);
        el.textContent = Math.round(current + (target - current) * eased);
        if (progress < 1) requestAnimationFrame(step);
    }
    requestAnimationFrame(step);
}

// ─── Filter ─────────────────────────────────────────────────────────────
function setFilter(mode) {
    filterMode = mode;
    document.querySelectorAll("#feed-section .filter-btn").forEach(btn => btn.classList.remove("active"));
    document.getElementById(`filter-${mode}`).classList.add("active");
    updateTable();
}

// ─── Chart Switching ────────────────────────────────────────────────────
function switchChart(chartType) {
    document.querySelectorAll(".chart-tab").forEach(t => t.classList.remove("active"));
    document.querySelector(`[data-chart="${chartType}"]`).classList.add("active");
    document.querySelectorAll(".chart-container canvas").forEach(c => c.classList.add("hidden"));
    document.getElementById(`chart-${chartType}`).classList.remove("hidden");
}

// ─── CSV Upload ─────────────────────────────────────────────────────────
function setupUpload() {
    const dropzone = document.getElementById("upload-dropzone");
    const fileInput = document.getElementById("file-input");
    
    dropzone.addEventListener("click", () => fileInput.click());
    
    dropzone.addEventListener("dragover", (e) => {
        e.preventDefault();
        dropzone.classList.add("drag-over");
    });
    dropzone.addEventListener("dragleave", () => {
        dropzone.classList.remove("drag-over");
    });
    dropzone.addEventListener("drop", (e) => {
        e.preventDefault();
        dropzone.classList.remove("drag-over");
        if (e.dataTransfer.files.length > 0) {
            handleFileUpload(e.dataTransfer.files[0]);
        }
    });
    
    fileInput.addEventListener("change", (e) => {
        if (e.target.files.length > 0) {
            handleFileUpload(e.target.files[0]);
        }
    });
}

async function handleFileUpload(file) {
    const ext = file.name.split(".").pop().toLowerCase();
    if (!["csv", "xlsx", "xls"].includes(ext)) {
        showNotification("Please upload a CSV or Excel file", "error");
        return;
    }
    
    const progressDiv = document.getElementById("upload-progress");
    const resultsDiv = document.getElementById("upload-results");
    const progressBar = document.getElementById("upload-progress-bar");
    const statusText = document.getElementById("upload-status-text");
    
    progressDiv.classList.remove("hidden");
    resultsDiv.classList.add("hidden");
    progressBar.style.width = "20%";
    statusText.textContent = `Uploading ${file.name}...`;
    
    const formData = new FormData();
    formData.append("file", file);
    
    try {
        progressBar.style.width = "50%";
        statusText.textContent = "Processing transactions...";
        
        const res = await fetch(`${API_BASE}/upload`, {
            method: "POST",
            body: formData,
        });
        
        progressBar.style.width = "90%";
        
        if (!res.ok) {
            const err = await res.json();
            throw new Error(err.error || "Upload failed");
        }
        
        const data = await res.json();
        
        progressBar.style.width = "100%";
        statusText.textContent = "Complete!";
        
        // Show results
        setTimeout(() => {
            progressDiv.classList.add("hidden");
            resultsDiv.classList.remove("hidden");
            
            document.getElementById("upload-total").textContent = data.total_processed;
            document.getElementById("upload-suspicious").textContent = data.suspicious_count;
            document.getElementById("upload-normal").textContent = data.normal_count;
            document.getElementById("upload-rate").textContent = `${data.detection_rate}%`;
            
            // Refresh data
            loadTransactionsFromDB();
            loadAccounts(true);
            checkHealth();
        }, 500);
        
    } catch (err) {
        progressBar.style.width = "0%";
        statusText.textContent = `Error: ${err.message}`;
    }
}

// ─── Load Data from DB ──────────────────────────────────────────────────
async function loadTransactionsFromDB() {
    try {
        const res = await fetch(`${API_BASE}/transactions?per_page=50`);
        const data = await res.json();
        allTransactions = data.transactions || [];
        updateTable();
        updateStats();
        if (typeof updateAllCharts === "function") {
            updateAllCharts(allTransactions);
        }
    } catch (err) {
        // Backend offline, keep local state
    }
}

async function loadAccounts(flaggedOnly) {
    try {
        const res = await fetch(`${API_BASE}/accounts?flagged=${flaggedOnly}`);
        const data = await res.json();
        renderAccounts(data.accounts || []);
        
        // Update button states
        const flaggedBtn = document.getElementById("filter-flagged");
        const allBtn = document.getElementById("filter-all-accounts");
        if (flaggedOnly) {
            flaggedBtn.classList.add("active");
            allBtn.classList.remove("active");
        } else {
            allBtn.classList.add("active");
            flaggedBtn.classList.remove("active");
        }
    } catch (err) {
        // Backend offline
    }
}

function renderAccounts(accounts) {
    const accountsTbody = document.getElementById("accounts-tbody");
    if (accounts.length === 0) {
        accountsTbody.innerHTML = `<tr class="empty-row"><td colspan="8">No accounts found.</td></tr>`;
        return;
    }
    
    accountsTbody.innerHTML = accounts.map(acc => {
        const riskClass = acc.risk_score >= 0.5 ? "high" : acc.risk_score >= 0.25 ? "medium" : "low";
        const statusPill = acc.is_flagged
            ? `<span class="status-pill pill-suspicious">\u{1F6A9} Flagged</span>`
            : `<span class="status-pill pill-normal">\u2705 Clear</span>`;
        
        return `
            <tr class="${acc.is_flagged ? 'row-suspicious' : ''}">
                <td class="mono">${acc.account_id}</td>
                <td class="score-cell ${riskClass} bold">${(acc.risk_score || 0).toFixed(4)}</td>
                <td class="amount-cell">\u20B9${formatINR(acc.total_sent || 0)}</td>
                <td class="amount-cell">\u20B9${formatINR(acc.total_received || 0)}</td>
                <td>${(acc.tx_count_sent || 0) + (acc.tx_count_received || 0)}</td>
                <td>${acc.unique_receivers || 0}</td>
                <td class="mono">${acc.last_seen ? formatTime(acc.last_seen) : 'N/A'}</td>
                <td>${statusPill}</td>
            </tr>
        `;
    }).join("");
}

// ─── Notification ───────────────────────────────────────────────────────
function showNotification(msg, type = "info") {
    console.log(`[${type.toUpperCase()}] ${msg}`);
}
