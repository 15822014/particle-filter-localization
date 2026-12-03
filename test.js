"use strict";
const assert = require("node:assert");
const { ParticleFilter, movePose, observe, normalizeAngle } = require("./particle-filter.js");
const { isOccluded } = require("./geometry.js");
const { ExtendedKalmanFilter } = require("./ekf.js");

assert.ok(Math.abs(normalizeAngle(Math.PI * 1.5) + Math.PI / 2) < 1e-9);
const moved = movePose({ x: 0, y: 0, theta: 0 }, { v: 1, omega: 0 }, 2);
assert.deepEqual(moved, { x: 2, y: 0, theta: 0 });
const observation = observe({ x: 0, y: 0, theta: 0 }, { x: 3, y: 4 });
assert.equal(observation.range, 5);

let seed = 42;
const rng = () => {
  seed = (seed * 1664525 + 1013904223) >>> 0;
  return seed / 4294967296;
};
const landmarks = [{ x: 0, y: 0 }, { x: 10, y: 0 }, { x: 0, y: 10 }, { x: 10, y: 10 }];
let truePose = { x: 2, y: 2, theta: 0.3 };
const filter = new ParticleFilter({
  count: 1000,
  initialPose: truePose,
  initialSpread: 0.5,
  motionNoise: { v: 0.05, omega: 0.03 },
  sensorNoise: { range: 0.1, bearing: 0.05 },
  rng,
});
for (let i = 0; i < 80; i++) {
  const control = { v: 0.7, omega: 0.25 * Math.sin(i / 10) };
  truePose = movePose(truePose, control, 0.1);
  filter.predict(control, 0.1);
  const observations = landmarks.map((landmark, landmarkIndex) => ({
    landmarkIndex,
    ...observe(truePose, landmark),
  }));
  filter.update(observations, landmarks);
  if (filter.effectiveSampleSize() < 500) filter.resample();
}
const estimate = filter.estimate();
const error = Math.hypot(truePose.x - estimate.x, truePose.y - estimate.y);
assert.ok(error < 0.5, `error too large: ${error}`);
assert.equal(
  isOccluded({ x: 0, y: 0 }, { x: 4, y: 0 }, [{ x: 1, y: -1, width: 1, height: 2 }]),
  true
);
assert.equal(
  isOccluded({ x: 0, y: 3 }, { x: 4, y: 3 }, [{ x: 1, y: -1, width: 1, height: 2 }]),
  false
);

const ekf = new ExtendedKalmanFilter({ x: 2.4, y: 1.7, theta: 0.5 }, 0.5);
let ekfTrue = { x: 2, y: 2, theta: 0.3 };
for (let i = 0; i < 80; i++) {
  const control = { v: 0.7, omega: 0.2 * Math.sin(i / 10) };
  ekfTrue = movePose(ekfTrue, control, 0.1);
  ekf.predict(control, 0.1, { v: 0.05, omega: 0.03 });
  for (const landmark of landmarks) {
    ekf.update(observe(ekfTrue, landmark), landmark, { range: 0.1, bearing: 0.05 });
  }
}
const ekfEstimate = ekf.estimate();
const ekfError = Math.hypot(ekfTrue.x - ekfEstimate.x, ekfTrue.y - ekfEstimate.y);
assert.ok(ekfError < 0.5, `EKF error too large: ${ekfError}`);
console.log("ok", { truePose, estimate, error, ekfError });
