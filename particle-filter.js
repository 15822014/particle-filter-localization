"use strict";

// Particle filter localization for a differential-drive robot.
// State: x, y, theta. Observation: range and bearing to known landmarks.

function normalizeAngle(angle) {
  while (angle > Math.PI) angle -= 2 * Math.PI;
  while (angle < -Math.PI) angle += 2 * Math.PI;
  return angle;
}

function mulberry32(seed) {
  let state = seed >>> 0;
  return function () {
    state = (state + 0x6d2b79f5) >>> 0;
    let t = state;
    t = Math.imul(t ^ (t >>> 15), t | 1);
    t ^= t + Math.imul(t ^ (t >>> 7), t | 61);
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

function gaussian(rng = Math.random) {
  let u = 0;
  let v = 0;
  while (u === 0) u = rng();
  while (v === 0) v = rng();
  return Math.sqrt(-2 * Math.log(u)) * Math.cos(2 * Math.PI * v);
}

function movePose(pose, control, dt) {
  const { v, omega } = control;
  const theta = pose.theta + omega * dt;
  if (Math.abs(omega) < 1e-9) {
    return {
      x: pose.x + v * dt * Math.cos(pose.theta),
      y: pose.y + v * dt * Math.sin(pose.theta),
      theta: normalizeAngle(theta),
    };
  }
  const radius = v / omega;
  return {
    x: pose.x + radius * (Math.sin(theta) - Math.sin(pose.theta)),
    y: pose.y - radius * (Math.cos(theta) - Math.cos(pose.theta)),
    theta: normalizeAngle(theta),
  };
}

function observe(pose, landmark) {
  const dx = landmark.x - pose.x;
  const dy = landmark.y - pose.y;
  return {
    range: Math.hypot(dx, dy),
    bearing: normalizeAngle(Math.atan2(dy, dx) - pose.theta),
  };
}

class ParticleFilter {
  constructor({ count, initialPose, initialSpread, motionNoise, sensorNoise, rng = Math.random }) {
    this.count = count;
    this.motionNoise = motionNoise;
    this.sensorNoise = sensorNoise;
    this.rng = rng;
    this.particles = Array.from({ length: count }, () => ({
      x: initialPose.x + gaussian(rng) * initialSpread,
      y: initialPose.y + gaussian(rng) * initialSpread,
      theta: normalizeAngle(initialPose.theta + gaussian(rng) * initialSpread * 0.5),
      weight: 1 / count,
    }));
  }

  predict(control, dt) {
    for (const particle of this.particles) {
      const noisyControl = {
        v: control.v + gaussian(this.rng) * this.motionNoise.v,
        omega: control.omega + gaussian(this.rng) * this.motionNoise.omega,
      };
      Object.assign(particle, movePose(particle, noisyControl, dt));
    }
  }

  update(observations, landmarks) {
    let total = 0;
    for (const particle of this.particles) {
      let logWeight = 0;
      for (const observation of observations) {
        const landmark = landmarks[observation.landmarkIndex];
        const predicted = observe(particle, landmark);
        const rangeError = observation.range - predicted.range;
        const bearingError = normalizeAngle(observation.bearing - predicted.bearing);
        // Cap each error so one outlier observation cannot kill every particle.
        const rangeTerm = Math.min(
          (rangeError ** 2) / (2 * this.sensorNoise.range ** 2),
          18
        );
        const bearingTerm = Math.min(
          (bearingError ** 2) / (2 * this.sensorNoise.bearing ** 2),
          18
        );
        logWeight += -rangeTerm - bearingTerm;
      }
      particle.weight = Math.exp(logWeight);
      total += particle.weight;
    }

    if (total === 0 || !Number.isFinite(total)) {
      for (const particle of this.particles) particle.weight = 1 / this.count;
      return;
    }
    for (const particle of this.particles) particle.weight /= total;
  }

  effectiveSampleSize() {
    const sumSquares = this.particles.reduce((sum, p) => sum + p.weight ** 2, 0);
    return 1 / sumSquares;
  }

  injectRandomParticles(fraction, bounds) {
    const count = Math.floor(this.count * fraction);
    for (let i = 0; i < count; i++) {
      const index = Math.floor(this.rng() * this.count);
      this.particles[index] = {
        x: bounds.minX + this.rng() * (bounds.maxX - bounds.minX),
        y: bounds.minY + this.rng() * (bounds.maxY - bounds.minY),
        theta: (this.rng() * 2 - 1) * Math.PI,
        weight: 1 / this.count,
      };
    }
  }

  resample() {
    const positions = [];
    const step = 1 / this.count;
    let start = this.rng() * step;
    for (let i = 0; i < this.count; i++) positions.push(start + i * step);

    const resampled = [];
    const roughening = Math.max(0.01, Math.min(0.08, this.spread() * 0.15));
    let cumulative = this.particles[0].weight;
    let index = 0;
    for (const position of positions) {
      while (position > cumulative && index < this.count - 1) {
        index++;
        cumulative += this.particles[index].weight;
      }
      const source = this.particles[index];
      resampled.push({
        x: source.x + gaussian(this.rng) * roughening,
        y: source.y + gaussian(this.rng) * roughening,
        theta: normalizeAngle(source.theta + gaussian(this.rng) * roughening * 0.5),
        weight: 1 / this.count,
      });
    }
    this.particles = resampled;
  }

  estimate() {
    let x = 0;
    let y = 0;
    let sin = 0;
    let cos = 0;
    for (const particle of this.particles) {
      x += particle.x * particle.weight;
      y += particle.y * particle.weight;
      sin += Math.sin(particle.theta) * particle.weight;
      cos += Math.cos(particle.theta) * particle.weight;
    }
    return { x, y, theta: Math.atan2(sin, cos) };
  }

  spread() {
    const mean = this.estimate();
    const variance = this.particles.reduce(
      (sum, p) => sum + p.weight * ((p.x - mean.x) ** 2 + (p.y - mean.y) ** 2),
      0
    );
    return Math.sqrt(variance);
  }
}

if (typeof module !== "undefined") {
  module.exports = { ParticleFilter, movePose, observe, normalizeAngle, gaussian, mulberry32 };
}
