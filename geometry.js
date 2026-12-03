"use strict";

function segmentsIntersect(a, b, c, d) {
  const cross = (p, q, r) => (q.x - p.x) * (r.y - p.y) - (q.y - p.y) * (r.x - p.x);
  const d1 = cross(c, d, a);
  const d2 = cross(c, d, b);
  const d3 = cross(a, b, c);
  const d4 = cross(a, b, d);
  return ((d1 > 0 && d2 < 0) || (d1 < 0 && d2 > 0)) &&
    ((d3 > 0 && d4 < 0) || (d3 < 0 && d4 > 0));
}

function isOccluded(from, to, obstacles) {
  return obstacles.some((obstacle) => {
    const corners = [
      { x: obstacle.x, y: obstacle.y },
      { x: obstacle.x + obstacle.width, y: obstacle.y },
      { x: obstacle.x + obstacle.width, y: obstacle.y + obstacle.height },
      { x: obstacle.x, y: obstacle.y + obstacle.height },
    ];
    return corners.some((corner, i) =>
      segmentsIntersect(from, to, corner, corners[(i + 1) % corners.length])
    );
  });
}

if (typeof module !== "undefined") module.exports = { isOccluded, segmentsIntersect };
