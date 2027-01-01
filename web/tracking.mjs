export class OneEuroFilter {
  constructor({ minCutoff = 1.2, beta = 0.05, derivativeCutoff = 1 } = {}) {
    this.minCutoff = minCutoff;
    this.beta = beta;
    this.derivativeCutoff = derivativeCutoff;
    this.lastTime = null;
    this.lastValue = null;
    this.lastDerivative = 0;
  }

  filter(value, time) {
    if (this.lastTime === null || time <= this.lastTime) {
      this.lastTime = time;
      this.lastValue = value;
      this.lastDerivative = 0;
      return value;
    }

    const dt = time - this.lastTime;
    const derivative = (value - this.lastValue) / dt;
    const derivativeAlpha = smoothingAlpha(dt, this.derivativeCutoff);
    this.lastDerivative += derivativeAlpha * (derivative - this.lastDerivative);
    const cutoff = this.minCutoff + this.beta * Math.abs(this.lastDerivative);
    const alpha = smoothingAlpha(dt, cutoff);
    this.lastValue += alpha * (value - this.lastValue);
    this.lastTime = time;
    return this.lastValue;
  }
}

function smoothingAlpha(dt, cutoff) {
  const tau = 1 / (2 * Math.PI * cutoff);
  return 1 / (1 + tau / dt);
}

export function makeCropPath(samples, frame, occupancy = 0.9, headroom = 0.06, deadZone = 0.008) {
  const first = samples.find((sample) => sample.box);
  if (!first) throw new Error("No detected subject is available for cropping.");
  const maxHeight = Math.min(frame.height, frame.width * 16 / 9);
  const cropHeight = Math.min(maxHeight, first.box.height / occupancy);
  const cropWidth = cropHeight * 9 / 16;
  const xFilter = new OneEuroFilter();
  const yFilter = new OneEuroFilter();
  let priorX;
  let priorY;
  const points = samples.map((sample) => {
    const box = sample.box;
    if (!box) return { time: sample.time, box: null };
    const desiredX = clamp(box.x + box.width / 2, cropWidth / 2, frame.width - cropWidth / 2);
    const desiredY = clamp(
      box.y + (0.5 - headroom) * cropHeight,
      cropHeight / 2,
      frame.height - cropHeight / 2,
    );
    const x = priorX !== undefined && Math.abs(desiredX - priorX) < cropWidth * deadZone
      ? priorX : xFilter.filter(desiredX, sample.time);
    const y = priorY !== undefined && Math.abs(desiredY - priorY) < cropHeight * deadZone
      ? priorY : yFilter.filter(desiredY, sample.time);
    priorX = clamp(x, cropWidth / 2, frame.width - cropWidth / 2);
    priorY = clamp(y, cropHeight / 2, frame.height - cropHeight / 2);
    return { time: sample.time, x: priorX, y: priorY, box };
  });
  return { cropWidth, cropHeight, points };
}

export function cropAt(path, time, frame) {
  const valid = path.points.filter((point) => point.x !== undefined);
  if (!valid.length) return { x: frame.width / 2, y: frame.height / 2 };
  if (time <= valid[0].time) return valid[0];
  if (time >= valid[valid.length - 1].time) return valid[valid.length - 1];
  let right = valid.findIndex((point) => point.time >= time);
  if (right < 1) right = 1;
  const a = valid[right - 1];
  const b = valid[right];
  const ratio = (time - a.time) / (b.time - a.time || 1);
  return { x: a.x + (b.x - a.x) * ratio, y: a.y + (b.y - a.y) * ratio };
}

export function decodeYolox(output, width, height, threshold = 0.35) {
  if (output.length < 8400 * 85) throw new Error("Unsupported YOLOX output shape; expected [1,8400,85].");
  const stride = 85;
  const grids = [];
  for (const step of [8, 16, 32]) {
    const side = 640 / step;
    for (let y = 0; y < side; y += 1) {
      for (let x = 0; x < side; x += 1) grids.push({ x, y, step });
    }
  }
  const scale = Math.min(640 / height, 640 / width);
  const detections = [];
  for (let index = 0; index < grids.length; index += 1) {
    const offset = index * stride;
    const score = output[offset + 4] * output[offset + 5];
    if (score < threshold) continue;
    const grid = grids[index];
    const centerX = (output[offset] + grid.x) * grid.step / scale;
    const centerY = (output[offset + 1] + grid.y) * grid.step / scale;
    const boxWidth = Math.exp(output[offset + 2]) * grid.step / scale;
    const boxHeight = Math.exp(output[offset + 3]) * grid.step / scale;
    const x1 = clamp(centerX - boxWidth / 2, 0, width);
    const y1 = clamp(centerY - boxHeight / 2, 0, height);
    const x2 = clamp(centerX + boxWidth / 2, 0, width);
    const y2 = clamp(centerY + boxHeight / 2, 0, height);
    if (x2 > x1 && y2 > y1) detections.push({
      x: x1, y: y1, width: x2 - x1, height: y2 - y1, score,
    });
  }
  detections.sort((a, b) => b.score - a.score);
  const kept = [];
  for (const detection of detections) {
    if (kept.every((other) => intersectionOverUnion(detection, other) < 0.45)) kept.push(detection);
  }
  return kept;
}

function intersectionOverUnion(a, b) {
  const left = Math.max(a.x, b.x);
  const top = Math.max(a.y, b.y);
  const right = Math.min(a.x + a.width, b.x + b.width);
  const bottom = Math.min(a.y + a.height, b.y + b.height);
  const intersection = Math.max(0, right - left) * Math.max(0, bottom - top);
  return intersection / (a.width * a.height + b.width * b.height - intersection || 1);
}

function clamp(value, min, max) {
  return Math.min(Math.max(value, min), max);
}
