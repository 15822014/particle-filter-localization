"use strict";

// Extended Kalman filter used as a comparison baseline.
if (typeof module !== "undefined" && typeof movePose === "undefined") {
  Object.assign(globalThis, require("./particle-filter.js"));
}

function matMul(a, b) {
  return a.map((row, i) => b[0].map((_, j) =>
    row.reduce((sum, value, k) => sum + value * b[k][j], 0)
  ));
}
function transpose(a) { return a[0].map((_, j) => a.map((row) => row[j])); }
function matAdd(a, b) { return a.map((row, i) => row.map((value, j) => value + b[i][j])); }
function matSub(a, b) { return a.map((row, i) => row.map((value, j) => value - b[i][j])); }

class ExtendedKalmanFilter {
  constructor(initialPose, initialSpread) {
    this.state = { ...initialPose };
    const variance = initialSpread ** 2;
    this.covariance = [
      [variance, 0, 0],
      [0, variance, 0],
      [0, 0, variance * 0.25],
    ];
  }

  predict(control, dt, motionNoise) {
    const { theta } = this.state;
    this.state = movePose(this.state, control, dt);
    const jacobian = [
      [1, 0, -control.v * dt * Math.sin(theta)],
      [0, 1, control.v * dt * Math.cos(theta)],
      [0, 0, 1],
    ];
    const processNoise = [
      [motionNoise.v ** 2 * dt, 0, 0],
      [0, motionNoise.v ** 2 * dt, 0],
      [0, 0, motionNoise.omega ** 2 * dt],
    ];
    this.covariance = matAdd(
      matMul(matMul(jacobian, this.covariance), transpose(jacobian)),
      processNoise
    );
  }

  update(observation, landmark, sensorNoise) {
    const dx = landmark.x - this.state.x;
    const dy = landmark.y - this.state.y;
    const rangeSquared = dx ** 2 + dy ** 2;
    const range = Math.sqrt(rangeSquared);
    if (range < 1e-6) return;
    const predicted = observe(this.state, landmark);
    const innovation = [
      observation.range - predicted.range,
      normalizeAngle(observation.bearing - predicted.bearing),
    ];
    const jacobian = [
      [-dx / range, -dy / range, 0],
      [dy / rangeSquared, -dx / rangeSquared, -1],
    ];
    const measurementNoise = [
      [sensorNoise.range ** 2, 0],
      [0, sensorNoise.bearing ** 2],
    ];
    const innovationCovariance = matAdd(
      matMul(matMul(jacobian, this.covariance), transpose(jacobian)),
      measurementNoise
    );
    const determinant =
      innovationCovariance[0][0] * innovationCovariance[1][1] -
      innovationCovariance[0][1] * innovationCovariance[1][0];
    if (Math.abs(determinant) < 1e-12) return;
    const inverse = [
      [innovationCovariance[1][1] / determinant, -innovationCovariance[0][1] / determinant],
      [-innovationCovariance[1][0] / determinant, innovationCovariance[0][0] / determinant],
    ];
    const mahalanobis =
      innovation[0] * (inverse[0][0] * innovation[0] + inverse[0][1] * innovation[1]) +
      innovation[1] * (inverse[1][0] * innovation[0] + inverse[1][1] * innovation[1]);
    if (mahalanobis > 16) return; // Reject likely outliers.
    const gain = matMul(matMul(this.covariance, transpose(jacobian)), inverse);
    this.state.x += gain[0][0] * innovation[0] + gain[0][1] * innovation[1];
    this.state.y += gain[1][0] * innovation[0] + gain[1][1] * innovation[1];
    this.state.theta = normalizeAngle(
      this.state.theta + gain[2][0] * innovation[0] + gain[2][1] * innovation[1]
    );
    const identity = [[1, 0, 0], [0, 1, 0], [0, 0, 1]];
    this.covariance = matMul(matSub(identity, matMul(gain, jacobian)), this.covariance);
  }

  estimate() { return { ...this.state }; }
}

if (typeof module !== "undefined") module.exports = { ExtendedKalmanFilter };
