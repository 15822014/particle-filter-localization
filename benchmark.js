"use strict";
const { ParticleFilter, movePose, observe, gaussian, mulberry32, normalizeAngle } = require("./particle-filter.js");
const { isOccluded } = require("./geometry.js");
const { ExtendedKalmanFilter } = require("./ekf.js");
const obstacles = [
  { x: 4.2, y: 3.4, width: 1.2, height: 2.2 },
  { x: 7.4, y: 4.8, width: 1.6, height: 1.0 },
  { x: 5.6, y: 1.2, width: 0.9, height: 1.4 },
];

const landmarks = [
  { x: 1, y: 1 }, { x: 6, y: 0.7 }, { x: 11, y: 1 },
  { x: 0.8, y: 4.5 }, { x: 11.2, y: 4.5 },
  { x: 1, y: 8 }, { x: 6, y: 8.3 }, { x: 11, y: 8 },
];

function run({ count, motionNoise, sensorNoise, seed }) {
  const rng = mulberry32(seed);
  let truePose = { x: 2, y: 2, theta: 0.4 };
  const filter = new ParticleFilter({
    count,
    initialPose: truePose,
    initialSpread: 0.6,
    motionNoise: { v: motionNoise, omega: motionNoise * 0.7 },
    sensorNoise: { range: sensorNoise, bearing: sensorNoise * 0.5 },
    rng,
  });
  const ekf = new ExtendedKalmanFilter(truePose, 0.6);
  let squared = 0;
  let ekfSquared = 0;
  const steps = 300;
  for (let i = 0; i < steps; i++) {
    const control = { v: 0.8, omega: 0.45 * Math.sin(i / 35) };
    truePose = movePose(truePose, control, 0.1);
    filter.predict(control, 0.1);
    ekf.predict(control, 0.1, filter.motionNoise);
    const observations = [];
    landmarks.forEach((landmark, landmarkIndex) => {
      const observation = observe(truePose, landmark);
      if (observation.range > 7 || Math.abs(observation.bearing) > Math.PI * 0.75) return;
      if (isOccluded(truePose, landmark, obstacles)) return;
      if (rng() < 0.1) return;
      const outlier = rng() < 0.02;
      observations.push({
        landmarkIndex,
        range: observation.range + gaussian(rng) * sensorNoise + (outlier ? 2.5 : 0),
        bearing: normalizeAngle(observation.bearing + gaussian(rng) * sensorNoise * 0.5),
      });
    });
    filter.update(observations, landmarks);
    for (const observation of observations) {
      ekf.update(observation, landmarks[observation.landmarkIndex], filter.sensorNoise);
    }
    if (filter.effectiveSampleSize() < count * 0.5) filter.resample();
    const estimate = filter.estimate();
    squared += (truePose.x - estimate.x) ** 2 + (truePose.y - estimate.y) ** 2;
    const ekfEstimate = ekf.estimate();
    ekfSquared += (truePose.x - ekfEstimate.x) ** 2 + (truePose.y - ekfEstimate.y) ** 2;
  }
  return { pf: Math.sqrt(squared / steps), ekf: Math.sqrt(ekfSquared / steps) };
}

for (const count of [100, 300, 800, 2000]) {
  const results = [1, 2, 3, 4, 5].map((seed) =>
    run({ count, motionNoise: 0.08, sensorNoise: 0.12, seed })
  );
  const mean = (key) => results.reduce((a, b) => a + b[key], 0) / results.length;
  console.log(`particles=${count} PF RMSE=${mean("pf").toFixed(3)} m / EKF RMSE=${mean("ekf").toFixed(3)} m`);
}
