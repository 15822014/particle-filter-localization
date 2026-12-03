"use strict";

const WORLD = { width: 12, height: 9 };
const landmarks = [
  { x: 1, y: 1 }, { x: 6, y: 0.7 }, { x: 11, y: 1 },
  { x: 0.8, y: 4.5 }, { x: 11.2, y: 4.5 },
  { x: 1, y: 8 }, { x: 6, y: 8.3 }, { x: 11, y: 8 },
];
const initialPose = { x: 2, y: 2, theta: 0.4 };
const waypoints = [
  { x: 9.5, y: 2 }, { x: 10, y: 6.5 }, { x: 6, y: 7.5 },
  { x: 2, y: 6.5 }, { x: 2, y: 2 },
];
const obstacles = [
  { x: 4.2, y: 3.4, width: 1.2, height: 2.2 },
  { x: 7.4, y: 4.8, width: 1.6, height: 1.0 },
  { x: 5.6, y: 1.2, width: 0.9, height: 1.4 },
];
const dt = 0.1;
let rng = mulberry32(42);
let waypointIndex = 0;

let truePose;
let deadReckoning;
let filter;
let ekf;
let running = true;
let time = 0;
let errorHistory = [];
let deadHistory = [];
let ekfHistory = [];
let squaredErrorSum = 0;
let steps = 0;

const map = document.querySelector("#map");
const chart = document.querySelector("#chart");
const mapCtx = map.getContext("2d");
const chartCtx = chart.getContext("2d");

function settings() {
  return {
    particles: Number(document.querySelector("#particles").value),
    motionNoise: Number(document.querySelector("#motionNoise").value),
    sensorNoise: Number(document.querySelector("#sensorNoise").value),
    initialSpread: Number(document.querySelector("#initialSpread").value),
    dropout: Number(document.querySelector("#dropout").value),
    outlier: Number(document.querySelector("#outlier").value),
  };
}

function reset() {
  const s = settings();
  rng = mulberry32(42);
  waypointIndex = 0;
  truePose = { ...initialPose };
  deadReckoning = { ...initialPose };
  time = 0;
  errorHistory = [];
  deadHistory = [];
  ekfHistory = [];
  squaredErrorSum = 0;
  steps = 0;
  filter = new ParticleFilter({
    count: s.particles,
    initialPose,
    initialSpread: s.initialSpread,
    motionNoise: { v: s.motionNoise, omega: s.motionNoise * 0.7 },
    sensorNoise: { range: s.sensorNoise, bearing: s.sensorNoise * 0.5 },
    rng,
  });
  ekf = new ExtendedKalmanFilter(initialPose, s.initialSpread);
  updateLabels();
  draw();
}

function controlAt() {
  const target = waypoints[waypointIndex];
  const dx = target.x - truePose.x;
  const dy = target.y - truePose.y;
  if (Math.hypot(dx, dy) < 0.45) {
    waypointIndex = (waypointIndex + 1) % waypoints.length;
  }
  const desired = Math.atan2(dy, dx);
  const headingError = normalizeAngle(desired - truePose.theta);
  return {
    v: Math.max(0.25, 0.85 * Math.cos(headingError)),
    omega: Math.max(-1.1, Math.min(1.1, 1.8 * headingError)),
  };
}

function step() {
  const s = settings();
  const control = controlAt(time);
  truePose = movePose(truePose, control, dt);

  const noisyControl = {
    v: control.v + gaussian(rng) * s.motionNoise,
    omega: control.omega + gaussian(rng) * s.motionNoise * 0.7,
  };
  deadReckoning = movePose(deadReckoning, noisyControl, dt);

  filter.motionNoise = { v: s.motionNoise, omega: s.motionNoise * 0.7 };
  filter.sensorNoise = { range: s.sensorNoise, bearing: s.sensorNoise * 0.5 };
  filter.predict(control, dt);
  ekf.predict(control, dt, filter.motionNoise);

  const observations = [];
  landmarks.forEach((landmark, landmarkIndex) => {
    const observation = observe(truePose, landmark);
    const visible = observation.range <= 7 &&
      Math.abs(observation.bearing) <= Math.PI * 0.75 &&
      !isOccluded(truePose, landmark, obstacles);
    if (!visible || rng() < s.dropout) return;
    const outlier = rng() < s.outlier;
    observations.push({
      landmarkIndex,
      range: Math.max(0.05, observation.range + gaussian(rng) * s.sensorNoise + (outlier ? 2.5 : 0)),
      bearing: normalizeAngle(
        observation.bearing + gaussian(rng) * s.sensorNoise * 0.5 + (outlier ? 0.8 : 0)
      ),
    });
  });
  filter.update(observations, landmarks);
  for (const observation of observations) {
    ekf.update(observation, landmarks[observation.landmarkIndex], filter.sensorNoise);
  }
  const ess = filter.effectiveSampleSize();
  if (ess < filter.count * 0.08) {
    filter.injectRandomParticles(0.25, { minX: 0, maxX: WORLD.width, minY: 0, maxY: WORLD.height });
  }
  if (ess < filter.count * 0.5) filter.resample();

  const estimate = filter.estimate();
  const error = Math.hypot(truePose.x - estimate.x, truePose.y - estimate.y);
  const deadError = Math.hypot(truePose.x - deadReckoning.x, truePose.y - deadReckoning.y);
  const ekfEstimate = ekf.estimate();
  const ekfError = Math.hypot(truePose.x - ekfEstimate.x, truePose.y - ekfEstimate.y);
  errorHistory.push(error);
  deadHistory.push(deadError);
  ekfHistory.push(ekfError);
  if (errorHistory.length > 240) errorHistory.shift();
  if (deadHistory.length > 240) deadHistory.shift();
  if (ekfHistory.length > 240) ekfHistory.shift();
  squaredErrorSum += error ** 2;
  steps++;
  time += dt;

  document.querySelector("#error").textContent = `${error.toFixed(3)} m`;
  document.querySelector("#rmse").textContent = `${Math.sqrt(squaredErrorSum / steps).toFixed(3)} m`;
  document.querySelector("#deadError").textContent = `${deadError.toFixed(3)} m`;
  document.querySelector("#spread").textContent = `${filter.spread().toFixed(3)} m`;
  document.querySelector("#ess").textContent = `${ess.toFixed(0)} / ${filter.count}`;
  document.querySelector("#headingError").textContent =
    `${Math.abs(normalizeAngle(truePose.theta - estimate.theta) * 180 / Math.PI).toFixed(1)}°`;
  document.querySelector("#observed").textContent = `${observations.length} / ${landmarks.length}`;
  document.querySelector("#ekfError").textContent = `${ekfError.toFixed(3)} m`;
  draw();
}

function toCanvas(pose) {
  return {
    x: (pose.x / WORLD.width) * map.width,
    y: map.height - (pose.y / WORLD.height) * map.height,
  };
}

function drawRobot(pose, color, radius) {
  const p = toCanvas(pose);
  mapCtx.fillStyle = color;
  mapCtx.beginPath();
  mapCtx.arc(p.x, p.y, radius, 0, Math.PI * 2);
  mapCtx.fill();
  mapCtx.strokeStyle = color;
  mapCtx.lineWidth = 3;
  mapCtx.beginPath();
  mapCtx.moveTo(p.x, p.y);
  mapCtx.lineTo(p.x + Math.cos(pose.theta) * 24, p.y - Math.sin(pose.theta) * 24);
  mapCtx.stroke();
}

function draw() {
  mapCtx.clearRect(0, 0, map.width, map.height);
  mapCtx.fillStyle = "#f8fafc";
  mapCtx.fillRect(0, 0, map.width, map.height);
  mapCtx.strokeStyle = "#e2e8f0";
  for (let x = 0; x <= WORLD.width; x++) {
    const p = toCanvas({ x, y: 0 });
    mapCtx.beginPath(); mapCtx.moveTo(p.x, 0); mapCtx.lineTo(p.x, map.height); mapCtx.stroke();
  }
  for (let y = 0; y <= WORLD.height; y++) {
    const p = toCanvas({ x: 0, y });
    mapCtx.beginPath(); mapCtx.moveTo(0, p.y); mapCtx.lineTo(map.width, p.y); mapCtx.stroke();
  }

  mapCtx.strokeStyle = "#cbd5e1";
  mapCtx.setLineDash([6, 6]);
  mapCtx.beginPath();
  waypoints.forEach((waypoint, i) => {
    const p = toCanvas(waypoint);
    if (i === 0) mapCtx.moveTo(p.x, p.y); else mapCtx.lineTo(p.x, p.y);
  });
  mapCtx.closePath();
  mapCtx.stroke();
  mapCtx.setLineDash([]);

  mapCtx.fillStyle = "#64748b";
  for (const obstacle of obstacles) {
    const topLeft = toCanvas({ x: obstacle.x, y: obstacle.y + obstacle.height });
    mapCtx.fillRect(
      topLeft.x,
      topLeft.y,
      (obstacle.width / WORLD.width) * map.width,
      (obstacle.height / WORLD.height) * map.height
    );
  }

  for (const landmark of landmarks) {
    const p = toCanvas(landmark);
    mapCtx.fillStyle = "#f59e0b";
    mapCtx.beginPath();
    mapCtx.moveTo(p.x, p.y - 9);
    mapCtx.lineTo(p.x + 8, p.y + 7);
    mapCtx.lineTo(p.x - 8, p.y + 7);
    mapCtx.closePath();
    mapCtx.fill();
  }

  mapCtx.fillStyle = "rgba(37, 99, 235, 0.35)";
  for (const particle of filter.particles) {
    const p = toCanvas(particle);
    mapCtx.fillRect(p.x, p.y, 2, 2);
  }

  drawRobot(deadReckoning, "#94a3b8", 7);
  drawRobot(ekf.estimate(), "#16a34a", 7);
  drawRobot(filter.estimate(), "#2563eb", 8);
  drawRobot(truePose, "#dc2626", 8);
  drawChart();
}

function drawChart() {
  chartCtx.clearRect(0, 0, chart.width, chart.height);
  chartCtx.fillStyle = "white";
  chartCtx.fillRect(0, 0, chart.width, chart.height);
  chartCtx.fillStyle = "#334155";
  chartCtx.fillText("位置誤差 [m]（青: PF / 緑: EKF / 灰: 移動量だけ）", 12, 20);
  const max = Math.max(1, ...errorHistory, ...deadHistory, ...ekfHistory);
  const drawLine = (history, color) => {
    chartCtx.strokeStyle = color;
    chartCtx.lineWidth = 2;
    chartCtx.beginPath();
    history.forEach((value, i) => {
      const x = (i / 239) * chart.width;
      const y = chart.height - 12 - (value / max) * (chart.height - 42);
      if (i === 0) chartCtx.moveTo(x, y); else chartCtx.lineTo(x, y);
    });
    chartCtx.stroke();
  };
  drawLine(deadHistory, "#94a3b8");
  drawLine(ekfHistory, "#16a34a");
  drawLine(errorHistory, "#2563eb");
}

function updateLabels() {
  const s = settings();
  document.querySelector("#particleValue").textContent = s.particles;
  document.querySelector("#motionValue").textContent = s.motionNoise.toFixed(2);
  document.querySelector("#sensorValue").textContent = s.sensorNoise.toFixed(2);
  document.querySelector("#spreadValue").textContent = s.initialSpread.toFixed(2);
  document.querySelector("#dropoutValue").textContent = `${Math.round(s.dropout * 100)}%`;
  document.querySelector("#outlierValue").textContent = `${Math.round(s.outlier * 100)}%`;
}

document.querySelector("#toggle").addEventListener("click", (event) => {
  running = !running;
  event.target.textContent = running ? "一時停止" : "再開";
});
document.querySelector("#reset").addEventListener("click", reset);
document.querySelector("#teleport").addEventListener("click", () => {
  truePose = {
    x: 1 + rng() * (WORLD.width - 2),
    y: 1 + rng() * (WORLD.height - 2),
    theta: (rng() * 2 - 1) * Math.PI,
  };
  filter.injectRandomParticles(0.35, { minX: 0, maxX: WORLD.width, minY: 0, maxY: WORLD.height });
});
for (const id of ["particles", "initialSpread"]) {
  document.querySelector(`#${id}`).addEventListener("change", reset);
}
for (const id of ["motionNoise", "sensorNoise", "dropout", "outlier"]) {
  document.querySelector(`#${id}`).addEventListener("input", updateLabels);
}

reset();
setInterval(() => { if (running) step(); }, 100);
