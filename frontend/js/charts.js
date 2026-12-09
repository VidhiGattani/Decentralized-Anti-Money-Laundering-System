/**
 * AML Shield — Chart.js Visualizations
 * Risk distribution, transaction timeline, and detection breakdown charts.
 */

// ─── Chart Configuration ────────────────────────────────────────────────
const chartColors = {
    blue: "#00d4ff",
    purple: "#7b68ee",
    green: "#00e676",
    red: "#ff4757",
    orange: "#ffa502",
    pink: "#ff6b81",
    blueAlpha: "rgba(0, 212, 255, 0.15)",
    redAlpha: "rgba(255, 71, 87, 0.15)",
    greenAlpha: "rgba(0, 230, 118, 0.15)",
    grid: "rgba(255, 255, 255, 0.04)",
    text: "#8892b0",
};

Chart.defaults.color = chartColors.text;
Chart.defaults.borderColor = chartColors.grid;
Chart.defaults.font.family = "'Inter', sans-serif";

// ─── Chart Instances ────────────────────────────────────────────────────
let distributionChart = null;
let timelineChart = null;
let breakdownChart = null;

// ─── Initialize Charts ─────────────────────────────────────────────────
document.addEventListener("DOMContentLoaded", () => {
    initDistributionChart();
    initTimelineChart();
    initBreakdownChart();
});

function initDistributionChart() {
    const ctx = document.getElementById("chart-distribution").getContext("2d");
    distributionChart = new Chart(ctx, {
        type: "doughnut",
        data: {
            labels: ["Normal", "Suspicious"],
            datasets: [{
                data: [1, 0],
                backgroundColor: [chartColors.green, chartColors.red],
                borderColor: ["rgba(0,230,118,0.3)", "rgba(255,71,87,0.3)"],
                borderWidth: 2,
                hoverBorderWidth: 3,
                hoverOffset: 8,
            }]
        },
        options: {
            responsive: true,
            maintainAspectRatio: false,
            cutout: "68%",
            plugins: {
                legend: {
                    position: "bottom",
                    labels: {
                        padding: 20,
                        usePointStyle: true,
                        pointStyleWidth: 10,
                        font: { size: 12, weight: 600 },
                    }
                },
                tooltip: {
                    backgroundColor: "rgba(10, 14, 39, 0.95)",
                    borderColor: "rgba(255,255,255,0.1)",
                    borderWidth: 1,
                    padding: 12,
                    titleFont: { weight: 700 },
                    callbacks: {
                        label: (ctx) => {
                            const total = ctx.dataset.data.reduce((a, b) => a + b, 0);
                            const pct = total > 0 ? ((ctx.raw / total) * 100).toFixed(1) : 0;
                            return ` ${ctx.label}: ${ctx.raw} (${pct}%)`;
                        }
                    }
                }
            },
            animation: {
                animateRotate: true,
                animateScale: true,
                duration: 800,
                easing: 'easeOutQuart',
            }
        }
    });
}

function initTimelineChart() {
    const ctx = document.getElementById("chart-timeline").getContext("2d");
    timelineChart = new Chart(ctx, {
        type: "line",
        data: {
            labels: [],
            datasets: [
                {
                    label: "Hybrid Risk Score",
                    data: [],
                    borderColor: chartColors.blue,
                    backgroundColor: chartColors.blueAlpha,
                    fill: true,
                    tension: 0.4,
                    borderWidth: 2.5,
                    pointRadius: 4,
                    pointHoverRadius: 7,
                    pointBackgroundColor: chartColors.blue,
                    pointBorderColor: "transparent",
                },
                {
                    label: "Threshold (0.5)",
                    data: [],
                    borderColor: chartColors.red,
                    borderDash: [8, 4],
                    borderWidth: 1.5,
                    pointRadius: 0,
                    fill: false,
                }
            ]
        },
        options: {
            responsive: true,
            maintainAspectRatio: false,
            interaction: {
                intersect: false,
                mode: "index",
            },
            scales: {
                y: {
                    beginAtZero: true,
                    max: 1,
                    grid: { color: chartColors.grid },
                    ticks: { stepSize: 0.25 },
                    title: {
                        display: true,
                        text: "Risk Score",
                        font: { weight: 600 },
                    }
                },
                x: {
                    grid: { display: false },
                    title: {
                        display: true,
                        text: "Transaction (most recent →)",
                        font: { weight: 600 },
                    }
                }
            },
            plugins: {
                legend: {
                    position: "top",
                    align: "end",
                    labels: {
                        usePointStyle: true,
                        pointStyleWidth: 10,
                        padding: 16,
                        font: { size: 11, weight: 600 },
                    }
                },
                tooltip: {
                    backgroundColor: "rgba(10, 14, 39, 0.95)",
                    borderColor: "rgba(255,255,255,0.1)",
                    borderWidth: 1,
                    padding: 12,
                }
            },
            animation: {
                duration: 600,
                easing: 'easeOutCubic',
            }
        }
    });
}

function initBreakdownChart() {
    const ctx = document.getElementById("chart-breakdown").getContext("2d");
    breakdownChart = new Chart(ctx, {
        type: "bar",
        data: {
            labels: ["High Amount", "Rapid Frequency", "Round Amount", "High Deviation", "Many Recipients"],
            datasets: [{
                label: "Trigger Count",
                data: [0, 0, 0, 0, 0],
                backgroundColor: [
                    chartColors.red,
                    chartColors.orange,
                    chartColors.purple,
                    chartColors.pink,
                    chartColors.blue,
                ],
                borderColor: [
                    "rgba(255,71,87,0.4)",
                    "rgba(255,165,2,0.4)",
                    "rgba(123,104,238,0.4)",
                    "rgba(255,107,129,0.4)",
                    "rgba(0,212,255,0.4)",
                ],
                borderWidth: 1.5,
                borderRadius: 6,
                borderSkipped: false,
                barPercentage: 0.6,
            }]
        },
        options: {
            responsive: true,
            maintainAspectRatio: false,
            indexAxis: "y",
            scales: {
                x: {
                    beginAtZero: true,
                    grid: { color: chartColors.grid },
                    ticks: { stepSize: 1, precision: 0 },
                    title: {
                        display: true,
                        text: "Times Triggered",
                        font: { weight: 600 },
                    }
                },
                y: {
                    grid: { display: false },
                }
            },
            plugins: {
                legend: { display: false },
                tooltip: {
                    backgroundColor: "rgba(10, 14, 39, 0.95)",
                    borderColor: "rgba(255,255,255,0.1)",
                    borderWidth: 1,
                    padding: 12,
                }
            },
            animation: {
                duration: 600,
                easing: 'easeOutCubic',
            }
        }
    });
}

// ─── Update All Charts ──────────────────────────────────────────────────
function updateAllCharts(transactions) {
    updateDistributionChart(transactions);
    updateTimelineChart(transactions);
    updateBreakdownChart(transactions);
}

function updateDistributionChart(transactions) {
    if (!distributionChart) return;
    
    const normal = transactions.filter(tx => !tx.is_suspicious).length;
    const suspicious = transactions.filter(tx => tx.is_suspicious).length;
    
    distributionChart.data.datasets[0].data = [normal, suspicious];
    distributionChart.update('active');
}

function updateTimelineChart(transactions) {
    if (!timelineChart) return;
    
    // Show last 20 transactions
    const recent = transactions.slice(0, 20).reverse();
    
    timelineChart.data.labels = recent.map((_, i) => `#${i + 1}`);
    timelineChart.data.datasets[0].data = recent.map(tx => tx.hybrid_score);
    timelineChart.data.datasets[0].pointBackgroundColor = recent.map(tx => 
        tx.is_suspicious ? chartColors.red : chartColors.green
    );
    timelineChart.data.datasets[1].data = recent.map(() => 0.5);
    
    timelineChart.update('active');
}

function updateBreakdownChart(transactions) {
    if (!breakdownChart) return;
    
    const rules = ["high_amount", "rapid_frequency", "round_amount", "high_deviation", "many_recipients"];
    const counts = rules.map(rule => 
        transactions.filter(tx => tx.rule_breakdown && tx.rule_breakdown[rule]).length
    );
    
    breakdownChart.data.datasets[0].data = counts;
    breakdownChart.update('active');
}
