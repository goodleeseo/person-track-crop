import test from "node:test";
import assert from "node:assert/strict";
import { cropAt, decodeYolox, makeCropPath, OneEuroFilter } from "./tracking.mjs";

test("One Euro filter dampens a sudden crop-position change", () => {
  const filter = new OneEuroFilter();
  assert.equal(filter.filter(0, 0), 0);
  const filtered = filter.filter(100, 0.1);
  assert.ok(filtered > 0 && filtered < 100);
});

test("crop plan keeps a fixed 9:16 window and headroom anchor in bounds", () => {
  const plan = makeCropPath([
    { time: 0, box: { x: 100, y: 80, width: 40, height: 100 } },
    { time: 0.5, box: { x: 200, y: 90, width: 40, height: 100 } },
  ], { width: 1280, height: 720 });
  assert.equal(plan.cropWidth / plan.cropHeight, 9 / 16);
  assert.equal(plan.cropHeight, 100 / 0.9);
  assert.ok(plan.points.every((point) => point.x >= plan.cropWidth / 2));
  assert.ok(plan.points.every((point) => point.y >= plan.cropHeight / 2));
  assert.ok(Math.abs((plan.points[0].y - plan.cropHeight / 2) - (80 - 0.06 * plan.cropHeight)) < 1e-8);
});

test("YOLOX decoder returns a high-confidence person box", () => {
  const output = new Float32Array(8400 * 85);
  output[4] = 0.9;
  output[5] = 0.9;
  const detections = decodeYolox(output, 640, 640);
  assert.equal(detections.length, 1);
  assert.ok(Math.abs(detections[0].score - 0.81) < 1e-6);
});

test("cropAt interpolates valid points and bridges a lost sample", () => {
  const plan = {
    points: [{ time: 0, x: 100, y: 200 }, { time: 1, box: null }, { time: 2, x: 300, y: 400 }],
  };
  assert.deepEqual(cropAt(plan, 1, { width: 640, height: 360 }), { x: 200, y: 300 });
});
