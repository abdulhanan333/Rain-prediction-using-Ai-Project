/* ═══════════════════════════════════════════════════════════════════════
   RainAI — Modern Frontend JS Logic
   ═══════════════════════════════════════════════════════════════════════ */

const API = "http://127.0.0.1:5000";

// ── State ─────────────────────────────────────────────────────────────────
let barChart    = null;
let doughnutChart  = null;
let modelsData  = {};
let currentMetric = "accuracy";

const SLIDER_CONFIG = {
  temperature: { min: 0,   max: 50,   label: "Temperature (°C)", val: 25 },
  humidity:    { min: 10,   max: 100,  label: "Humidity (%)", val: 60 },
  pressure:    { min: 980,  max: 1030, label: "Pressure (hPa)", val: 1005 },
  wind_speed:  { min: 0,    max: 100,   label: "Wind Speed (km/h)", val: 15 },
  cloud_cover: { min: 0,    max: 100,  label: "Cloud Cover (%)", val: 40 },
};

// ── Init ──────────────────────────────────────────────────────────────────
document.addEventListener("DOMContentLoaded", () => {
  checkAPIHealth();
  fetchForecast();
  initSliders();
  loadModelsData();
  loadFeatureImportance();
});

// ── API Health ────────────────────────────────────────────────────────────
async function checkAPIHealth() {
  const dot  = document.querySelector(".status-dot");
  const text = document.querySelector(".status-text");
  try {
    const res  = await fetch(`${API}/health`, { signal: AbortSignal.timeout(4000) });
    if(res.ok) {
      dot.classList.add("online");
      text.textContent = "API Online";
    }
  } catch {
    dot.classList.add("offline");
    text.textContent = "API Offline";
  }
}

// ── Forecast ──────────────────────────────────────────────────────────────
async function fetchForecast() {
  const loader = document.getElementById("forecastLoader");
  const container = document.getElementById("forecastContainer");
  const citySelect = document.getElementById("citySelect");
  
  let lat = 30.1978;
  let lon = 71.4697;
  if(citySelect) {
      const parts = citySelect.value.split(",");
      lat = parseFloat(parts[0]);
      lon = parseFloat(parts[1]);
  }
  
  // Show loader and hide container while fetching
  loader.classList.remove("hidden");
  container.classList.add("hidden");
  
  try {
    const res = await fetch(`${API}/forecast?lat=${lat}&lon=${lon}`);
    if(!res.ok) throw new Error("Failed to fetch");
    const data = await res.json();
    
    populateCard("Today", data.forecast[0]);
    populateCard("Tomorrow", data.forecast[1]);
    
    loader.classList.add("hidden");
    container.classList.remove("hidden");
  } catch (err) {
    loader.innerHTML = `<p style="color:var(--red)">Failed to load live forecast. Ensure backend is running.</p>`;
  }
}

function populateCard(day, data) {
  document.getElementById(`date${day}`).textContent = new Date(data.date).toLocaleDateString('en-US', {weekday:'long', month:'short', day:'numeric'});
  
  const isRain = data.consensus === "Rain";
  const emoji = isRain ? "🌧️" : "☀️";
  const colorClass = isRain ? "text-rain" : "text-norain";
  
  const consensusEl = document.getElementById(`consensus${day}`);
  consensusEl.innerHTML = `
    <div class="fc-emoji">${emoji}</div>
    <div class="fc-label ${colorClass}">${data.consensus}</div>
  `;
  
  document.getElementById(`temp${day}`).textContent = data.weather.temperature;
  document.getElementById(`hum${day}`).textContent = data.weather.humidity;
  document.getElementById(`wind${day}`).textContent = data.weather.wind_speed;
  document.getElementById(`cloud${day}`).textContent = data.weather.cloud_cover;
  
  const prob = data.avg_probability;
  document.getElementById(`prob${day}`).style.width = `${prob}%`;
  
  // Animate number
  animateNumber(`probVal${day}`, 0, prob, 1000, "%");
}

// ── Simulator ─────────────────────────────────────────────────────────────
function initSliders() {
  const container = document.getElementById("slidersContainer");
  Object.keys(SLIDER_CONFIG).forEach(id => {
    const cfg = SLIDER_CONFIG[id];
    const div = document.createElement("div");
    div.className = "slider-group";
    div.innerHTML = `
      <div class="slider-header">
        <span>${cfg.label}</span>
        <span class="slider-val" id="val-${id}">${cfg.val}</span>
      </div>
      <input type="range" id="${id}" min="${cfg.min}" max="${cfg.max}" value="${cfg.val}" step="0.1">
    `;
    container.appendChild(div);
    
    document.getElementById(id).addEventListener("input", (e) => {
      document.getElementById(`val-${id}`).textContent = e.target.value;
    });
  });
}

async function runSimulation() {
  const btn = document.getElementById("predictBtn");
  btn.innerHTML = `<div class="spinner" style="width:20px;height:20px;border-width:2px"></div> Simulating...`;
  
  const payload = {};
  Object.keys(SLIDER_CONFIG).forEach(id => {
    payload[id] = parseFloat(document.getElementById(id).value);
  });
  // calculate dew point approx
  payload.dew_point = payload.temperature - ((100 - payload.humidity) / 5);

  try {
    const res = await fetch(`${API}/predict`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(payload)
    });
    const data = await res.json();
    
    document.getElementById("simPlaceholder").classList.add("hidden");
    document.getElementById("simResult").classList.remove("hidden");
    
    const isRain = data.consensus === "Rain";
    document.getElementById("simEmoji").textContent = isRain ? "🌧️" : "☀️";
    const label = document.getElementById("simLabel");
    label.textContent = data.consensus;
    label.className = isRain ? "text-rain" : "text-norain";
    
    document.getElementById("simVotes").textContent = `${data.votes_for_rain}/${data.total_models}`;
    
    const breakdown = document.getElementById("simModelsBreakdown");
    breakdown.innerHTML = "";
    Object.entries(data.predictions).forEach(([name, p]) => {
      breakdown.innerHTML += `
        <div class="m-row">
          <span class="m-name">${name}</span>
          <span class="m-pred ${p.prediction === 1 ? 'rain' : 'norain'}">${p.probability.toFixed(1)}%</span>
        </div>
      `;
    });
    
  } catch (err) {
    alert("Simulation failed. API might be down.");
  } finally {
    btn.innerHTML = `<span class="btn-icon">⚡</span> Run Simulation`;
  }
}

// ── Charts ────────────────────────────────────────────────────────────────
async function loadModelsData() {
  try {
    const res  = await fetch(`${API}/models`);
    modelsData = await res.json();
    renderBarChart();
  } catch (e) {
    console.error(e);
  }
}

function renderBarChart() {
  const ctx = document.getElementById("barChart").getContext("2d");
  const labels = Object.keys(modelsData);
  const values = labels.map(k => modelsData[k][currentMetric]);
  
  // vibrant colours
  const colours = ["#6366f1", "#22d3ee", "#a855f7", "#ec4899"];

  if (barChart) barChart.destroy();
  barChart = new Chart(ctx, {
    type: "bar",
    data: {
      labels,
      datasets: [{
        data: values,
        backgroundColor: colours,
        borderRadius: 6,
      }],
    },
    options: {
      responsive: true,
      maintainAspectRatio: false,
      plugins: { legend: { display: false } },
      scales: {
        y: { min: 0, max: 100, grid: { color: "rgba(255,255,255,0.05)" }, ticks: { color: "#94a3b8" } },
        x: { grid: { display: false }, ticks: { color: "#94a3b8" } }
      }
    }
  });
}

function switchMetric(metric) {
  currentMetric = metric;
  document.querySelectorAll(".tab-btn").forEach(b => b.classList.remove("active"));
  event.target.classList.add("active");
  renderBarChart();
}

async function loadFeatureImportance() {
  try {
    const res = await fetch(`${API}/feature-importance`);
    const fiData = await res.json();
    
    const ctx = document.getElementById("doughnutChart").getContext("2d");
    const labels = Object.keys(fiData).map(k => k.replace("_", " ").toUpperCase());
    const values = Object.values(fiData);
    
    if (doughnutChart) doughnutChart.destroy();
    doughnutChart = new Chart(ctx, {
      type: "doughnut",
      data: {
        labels,
        datasets: [{
          data: values,
          backgroundColor: ["#6366f1", "#22d3ee", "#a855f7", "#ec4899", "#3b82f6", "#eab308"],
          borderWidth: 0,
          hoverOffset: 10
        }]
      },
      options: {
        responsive: true,
        maintainAspectRatio: false,
        cutout: "70%",
        plugins: {
          legend: { position: 'right', labels: { color: "#94a3b8", boxWidth: 12 } }
        }
      }
    });
  } catch (e) {
    console.error(e);
  }
}

// ── Utils ─────────────────────────────────────────────────────────────────
function animateNumber(id, from, to, duration, suffix = "") {
  const el = document.getElementById(id);
  const start = performance.now();
  function step(now) {
    const t = Math.min((now - start) / duration, 1);
    const val = from + (to - from) * (1 - Math.pow(1 - t, 3)); // easeOutCubic
    el.textContent = val.toFixed(1) + suffix;
    if (t < 1) requestAnimationFrame(step);
  }
  requestAnimationFrame(step);
}
