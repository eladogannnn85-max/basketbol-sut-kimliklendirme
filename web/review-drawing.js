import { fitRect } from "./review-data.js";

const mediapipeEdges = [
  [0,1],[1,2],[2,3],[3,7],[0,4],[4,5],[5,6],[6,8],[9,10],
  [11,12],[11,13],[13,15],[15,17],[15,19],[15,21],[17,19],
  [12,14],[14,16],[16,18],[16,20],[16,22],[18,20],
  [11,23],[12,24],[23,24],[23,25],[24,26],[25,27],[26,28],
  [27,29],[28,30],[29,31],[30,32],[27,31],[28,32],
];
const palette = ["#177f68", "#af622d", "#7763af"];

function surface(canvas) {
  const { width, height } = canvas.getBoundingClientRect();
  if (!width || !height) return null;
  const ratio = Math.min(devicePixelRatio || 1, 2);
  const w = Math.round(width * ratio);
  const h = Math.round(height * ratio);
  if (canvas.width !== w || canvas.height !== h) {
    canvas.width = w;
    canvas.height = h;
  }
  const ctx = canvas.getContext("2d");
  ctx.setTransform(ratio, 0, 0, ratio, 0, 0);
  ctx.clearRect(0, 0, width, height);
  return { ctx, width, height };
}

function line(ctx, a, b, stroke, width) {
  if (!a || !b) return;
  ctx.beginPath();
  ctx.moveTo(a[0], a[1]);
  ctx.lineTo(b[0], b[1]);
  ctx.strokeStyle = stroke;
  ctx.lineWidth = width;
  ctx.lineCap = "round";
  ctx.stroke();
}

function circle(ctx, point, radius, fill) {
  if (!point) return;
  ctx.beginPath();
  ctx.arc(point[0], point[1], radius, 0, Math.PI * 2);
  ctx.fillStyle = fill;
  ctx.fill();
}

function court(ctx, width, height, points) {
  const wall = ctx.createLinearGradient(0, 0, 0, height * .68);
  wall.addColorStop(0, "#253846");
  wall.addColorStop(1, "#14222e");
  ctx.fillStyle = wall;
  ctx.fillRect(0, 0, width, height);
  const baseline = height * .69;
  for (let x = width * .09; x < width; x += width * .14) {
    line(ctx, [x, 0], [x, baseline], "#526474", 1.6);
  }
  ctx.fillStyle = "#3c5962";
  ctx.fillRect(0, height * .55, width, height * .13);
  ctx.fillStyle = "#253e49";
  ctx.fillRect(0, height * .56, width, height * .105);
  const wood = ctx.createLinearGradient(0, baseline, 0, height);
  wood.addColorStop(0, "#765440");
  wood.addColorStop(.32, "#b38b67");
  wood.addColorStop(1, "#d7ae82");
  ctx.fillStyle = wood;
  ctx.fillRect(0, baseline, width, height - baseline);
  for (let x = -width; x < width * 2; x += width * .065) {
    line(ctx, [width * .5 + (x - width * .5) * .64, baseline], [x, height], "#86684f", .85);
  }
  line(ctx, [0, baseline], [width, baseline], "#ebc79a", 2);
  const centerX = width * .53;
  ctx.beginPath();
  ctx.ellipse(centerX, height * .92, width * .33, height * .125, 0, Math.PI, Math.PI * 2);
  ctx.lineWidth = 2;
  ctx.strokeStyle = "#ead8ad";
  ctx.stroke();
  const rimX = width * .82;
  const rimY = height * .28;
  ctx.strokeStyle = "#bac7c9";
  ctx.lineWidth = 2;
  ctx.strokeRect(rimX - width * .07, rimY - height * .12, width * .14, height * .12);
  line(ctx, [rimX - width * .042, rimY], [rimX + width * .043, rimY], "#ed9b55", 3.4);
  line(ctx, [rimX - width * .036, rimY], [rimX - width * .021, rimY + height * .095], "#dce5de", 1.4);
  line(ctx, [rimX + width * .036, rimY], [rimX + width * .021, rimY + height * .095], "#dce5de", 1.4);
  line(ctx, [rimX - width * .021, rimY + height * .095], [rimX + width * .021, rimY + height * .095], "#dce5de", 1.4);

  const px = width / 800;
  const [head, ls, rs, le, re, lw, rw, lh, rh, lk, rk, la, ra] = points;
  for (const [a, b] of [[lh, lk], [rh, rk], [lk, la], [rk, ra]]) line(ctx, a, b, "#172737", 17 * px);
  for (const [a, b] of [[ls, le], [rs, re], [le, lw], [re, rw]]) line(ctx, a, b, "#c99576", 13 * px);
  if ([ls, rs, rh, lh].every(Boolean)) {
    ctx.beginPath();
    ctx.moveTo(ls[0] - 6 * px, ls[1]);
    ctx.lineTo(rs[0] + 6 * px, rs[1]);
    ctx.lineTo(rh[0] + 5 * px, rh[1]);
    ctx.lineTo(lh[0] - 5 * px, lh[1]);
    ctx.closePath();
    ctx.fillStyle = "#34628a";
    ctx.fill();
    line(ctx, [lh[0] - 4 * px, lh[1]], [rh[0] + 4 * px, rh[1]], "#5481a3", 4 * px);
  }
  circle(ctx, head, 15 * px, "#c99576");
  for (const ankle of [la, ra]) {
    if (ankle) line(ctx, ankle, [ankle[0] + 11 * px, ankle[1] + 2 * px], "#f2ede3", 7 * px);
  }
}

function skeleton(ctx, points, edges, tint, scale) {
  for (const [from, to] of edges) line(ctx, points[from], points[to], "#112128", 5 * scale);
  for (const [from, to] of edges) line(ctx, points[from], points[to], tint, 2.7 * scale);
  for (const point of points) {
    circle(ctx, point, 3.4 * scale, "#14252a");
    circle(ctx, point, 2.2 * scale, "#effff5");
  }
}

function grid(ctx, w, h) {
  ctx.fillStyle = "#13242d";
  ctx.fillRect(0, 0, w, h);
  for (let x = w / 14; x < w; x += w / 14) line(ctx, [x, 0], [x, h], "#27414b", 1);
  for (let y = h / 9; y < h; y += h / 9) line(ctx, [0, y], [w, y], "#27414b", 1);
}

export function drawPanel(canvas, clip, index, { layer, media } = {}) {
  const target = surface(canvas);
  if (!target) return;
  const { ctx, width, height } = target;
  ctx.fillStyle = "#0c171d";
  ctx.fillRect(0, 0, width, height);
  if (!clip) return;

  const frame = clip.frames[index];
  const rect = fitRect(width, height, clip.width, clip.height);
  if (layer === "processed") {
    grid(ctx, width, height);
    if (!clip.processed) return;
    const normalized = index / Math.max(1, clip.frames.length - 1);
    const pose = clip.processed[Math.round(normalized * (clip.processed.length - 1))];
    const scale = Math.min(width * .4, height * .205);
    const points = pose.map(([x, y, z]) => [width * .5 + (x + .24 * z) * scale, height * .54 + y * scale]);
    skeleton(ctx, points, clip.core_edges, "#cabdff", Math.max(.8, width / 560));
    return;
  }

  ctx.save();
  ctx.translate(rect.x, rect.y);
  ctx.scale(rect.w / clip.width, rect.h / clip.height);
  ctx.beginPath();
  ctx.rect(0, 0, clip.width, clip.height);
  ctx.clip();
  const core = clip.core_indices.map((key) => {
    const point = frame.points[key];
    return point && point[2] >= clip.visibility_threshold ? point : null;
  });
  if (clip.kind === "synthetic") court(ctx, clip.width, clip.height, core);
  else if (media?.readyState >= 2) ctx.drawImage(media, 0, 0, clip.width, clip.height);

  const scale = Math.max(.65, clip.width / 700);
  if (layer === "pose") skeleton(ctx, core, clip.core_edges, "#91f3c9", scale);
  if (layer === "full") {
    const visible = frame.points.map((point) => point && point[2] >= clip.visibility_threshold ? point : null);
    skeleton(ctx, visible, mediapipeEdges, "#91f3c9", scale);
  }
  if (layer === "yolo" && frame.yolo?.status === "tracked") {
    const config = clip.models.yolo;
    const points = config.core_indices.map((key) => {
      const point = frame.yolo.points?.[key];
      return point && point[2] >= config.threshold ? point : null;
    });
    skeleton(ctx, points, clip.core_edges, "#9cd3fc", scale);
    if (frame.yolo.box) {
      const [l, t, r, b] = frame.yolo.box;
      ctx.strokeStyle = frame.yolo.same_subject === false ? "#ffae8c" : "#9cd3fc";
      ctx.lineWidth = 2 * scale;
      ctx.strokeRect(l, t, r - l, b - t);
    }
  }
  ctx.restore();
}

export function drawAngles(canvas, clip, index) {
  const target = surface(canvas);
  if (!target || !clip) return;
  const { ctx, width, height } = target;
  const left = 33;
  const right = width - 4;
  const top = 9;
  const bottom = height - 8;
  const x = (i) => left + (right - left) * i / Math.max(1, clip.frames.length - 1);
  const y = (value) => bottom - (bottom - top) * value / 180;
  ctx.font = "12px system-ui";
  ctx.fillStyle = "#506a70";
  ctx.textBaseline = "middle";
  for (const value of [0, 90, 180]) {
    ctx.fillText(value + "°", 0, y(value));
    line(ctx, [left, y(value)], [right, y(value)], "#d9e4e4", 1);
  }
  for (const gap of clip.quality.missing_runs.filter((run) => run.long)) {
    ctx.fillStyle = "#fbede7";
    ctx.fillRect(x(gap.start), top, Math.max(2, x(gap.end) - x(gap.start)), bottom - top);
  }
  for (const [j, tint] of palette.entries()) {
    let prev = null;
    for (const frame of clip.frames) {
      const a = frame.angles[j];
      const next = a === null ? null : [x(frame.index), y(a)];
      line(ctx, prev, next, tint, 1.6);
      prev = next;
    }
  }
  line(ctx, [x(index), top], [x(index), bottom], "#3c555d", 1);
  for (const [j, a] of clip.frames[index].angles.entries()) {
    if (a !== null) circle(ctx, [x(index), y(a)], 3.1, palette[j]);
  }
}

export function drawTimeComparison(canvas, data) {
  const target = surface(canvas);
  if (!target || !data) return;
  const { ctx, width, height } = target;
  const left = 34;
  const top = 12;
  const bottom = height - 14;
  const x = (ms) => left + (width - left - 8) * ms / data.sample_ms.at(-1);
  const y = (angle) => bottom - (bottom - top) * angle / 180;
  ctx.font = "12px system-ui";
  ctx.fillStyle = "#506a70";
  ctx.textBaseline = "middle";
  for (const angle of [0, 90, 180]) {
    ctx.fillText(angle + "°", 0, y(angle));
    line(ctx, [left, y(angle)], [width - 8, y(angle)], "#d9e4e4", 1);
  }
  for (const ms of data.filled_ms) line(ctx, [x(ms), top], [x(ms), bottom], "#e4c7af", 1);
  for (const ms of data.fallback_ms) line(ctx, [x(ms), bottom + 2], [x(ms), bottom + 9], "#b25828", 2);
  const curves = [
    [data.reference_deg, "#657678", 3.4, []],
    [data.index_deg, "#8b4c2e", 2, [5, 4]],
    [data.timestamp_deg, "#177f68", 2, []],
  ];
  for (const [values, color, weight, dash] of curves) {
    if (!values) continue;
    ctx.setLineDash(dash);
    for (let i = 1; i < values.length; i++) {
      line(ctx,
        [x(data.sample_ms[i - 1]), y(Math.max(0, Math.min(180, values[i - 1])))],
        [x(data.sample_ms[i]), y(Math.max(0, Math.min(180, values[i])))],
        color, weight);
    }
  }
  ctx.setLineDash([]);
}
