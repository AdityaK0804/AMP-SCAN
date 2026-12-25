"use client";

import { useEffect, useRef } from "react";
import coordinates from "@/lib/ubiquitin.json";

const { sin, cos, PI } = Math;
type Brush = CanvasRenderingContext2D;

// RCSB PDB 1UBQ, chain A, ATOM records only. Angstrom coordinates, element, alpha carbon flag.
const points = coordinates as [number, number, number, string, boolean][];
const center = [0, 1, 2].map(
  (i) => points.reduce((sum, p) => sum + Number(p[i]), 0) / points.length,
);

function waves(c: Brush, w: number, h: number, t: number) {
  for (let j = 0; j < 84; j++) {
    const b = j / 84;
    c.beginPath();
    c.strokeStyle =
      "hsla(" +
      (314 + 92 * b) +
      ",98%,66%," +
      (0.14 + 0.46 * Math.pow(cos(b * 8 + t * 0.4), 6)) +
      ")";
    c.lineWidth = 0.85;
    for (let x = 0; x <= w + 4; x += 4) {
      const a = x / w;
      const f =
        sin(8 * a + b * 3 + t * 0.65) + 0.4 * sin(15 * a - b * 5 - t * 0.52);
      const y =
        h *
        (0.52 +
          0.16 * f +
          (0.38 + b * 0.1) * (b - 0.5) * cos(a * 6 + t * 0.25));
      c.lineTo(x, y);
      if (j % 7 === 0 && x % 28 === 0) c.fillRect(x, y, 1.3, 1.3);
    }
    c.stroke();
  }
}
// Pre-render highlights once per hue instead of building hundreds of gradients per frame.
function bead(color: string) {
  const surface = document.createElement("canvas");
  surface.width = surface.height = 96;
  const ctx = surface.getContext("2d")!;
  const fill = ctx.createRadialGradient(31, 22, 1, 48, 48, 47);
  fill.addColorStop(0, "#fff9e6");
  fill.addColorStop(0.28, color);
  fill.addColorStop(1, color);
  ctx.fillStyle = fill;
  ctx.beginPath();
  ctx.arc(48, 48, 47, 0, PI * 2);
  ctx.fill();
  const shade = ctx.createRadialGradient(35, 30, 9, 48, 48, 48);
  shade.addColorStop(0, "#28102000");
  shade.addColorStop(0.76, "#28102036");
  shade.addColorStop(1, "#281020aa");
  ctx.fillStyle = shade;
  ctx.fill();
  return surface;
}
const colors = [
  "#eb7954",
  "#ffb956",
  "#c94362",
  "#49a58e",
  "#8a5982",
  "#ec9977",
];
// Group by residue position along the chain, independent of prediction data.
let residue = -1;
const bands = points.map((p, i) => {
  if (points[i + 1]?.[4]) residue++;
  return Math.floor(Math.max(0, residue) / 13);
});
type ProjectedNode = {
  x: number;
  y: number;
  z: number;
  element: string;
  ca: boolean;
  i: number;
};

type TraceSegment = {
  start: ProjectedNode;
  end: ProjectedNode;
  z: number;
};

// Pre-centered coordinates & reusable scratch arrays avoid 600+ per-frame allocations.
const centered = points.map(([x, y, z, element, ca], i) => ({
  x: x - center[0],
  y: y - center[1],
  z: z - center[2],
  element,
  ca,
  i,
}));
const projectedPool: ProjectedNode[] = centered.map((p) => ({
  x: 0,
  y: 0,
  z: 0,
  element: p.element,
  ca: p.ca,
  i: p.i,
}));
const caIndices = centered.filter((p) => p.ca).map((p) => p.i);

function molecule(
  c: Brush,
  w: number,
  h: number,
  yaw: number,
  pitch: number,
  trace: boolean,
  sprites: HTMLCanvasElement[],
) {
  const sy = sin(yaw),
    cy = cos(yaw),
    sp = sin(pitch),
    cp = cos(pitch);
  for (let idx = 0; idx < centered.length; idx++) {
    const p = centered[idx];
    const side = p.x * cy + p.z * sy;
    const depth = p.z * cy - p.x * sy;
    const out = projectedPool[idx];
    out.x = side;
    out.y = p.y * cp - depth * sp;
    out.z = depth * cp + p.y * sp;
  }
  const scale = Math.min(w, h) / 49;
  c.translate(w / 2, h / 2);
  c.scale(scale, scale);

  const items: (ProjectedNode | TraceSegment)[] = trace
    ? [
        ...caIndices.map((idx) => projectedPool[idx]),
        ...caIndices.slice(1).map((endIdx, k) => {
          const start = projectedPool[caIndices[k]];
          const end = projectedPool[endIdx];
          return { start, end, z: (start.z + end.z) / 2 };
        }),
      ]
    : projectedPool.slice();

  items.sort((a, b) => a.z - b.z);
  for (let k = 0; k < items.length; k++) {
    const node = items[k];
    if ("start" in node) {
      c.lineCap = "round";
      c.strokeStyle = colors[bands[node.start.i]];
      c.lineWidth = 0.62;
      c.beginPath();
      c.moveTo(node.start.x, node.start.y);
      c.lineTo(node.end.x, node.end.y);
      c.stroke();
      continue;
    }
    const { x, y, z, element, i } = node;
    const r = trace
      ? 1.07
      : element === "O"
        ? 1.52
        : element === "N"
          ? 1.55
          : element === "S"
            ? 1.8
            : 1.7;
    c.globalAlpha = Math.min(1, 0.96 + z * 0.009);
    c.drawImage(sprites[bands[i]], x - r, y - r, r * 2, r * 2);
    c.globalAlpha = 1;
  }
}
export default function Sculpture({
  kind,
  view = 0,
}: {
  kind: string;
  view?: number;
}) {
  const ref = useRef<HTMLCanvasElement>(null);
  const wave = kind === "pulse" && view === 0;
  useEffect(() => {
    const canvas = ref.current!,
      ctx = canvas.getContext("2d")!;
    const sprites = wave ? [] : colors.map(bead);
    const reduced = matchMedia("(prefers-reduced-motion: reduce)");
    let visible = false,
      last = 0,
      lastDraw = 0,
      resumeAt = 0;
    let yaw = 0.72 + view * 0.91,
      pitch = 0.46,
      trace = view === 1,
      frame = 0;
    let drag:
      { id: number; x: number; y: number; distance: number } | undefined;
    function draw() {
      const w = canvas.clientWidth,
        h = canvas.clientHeight,
        d = Math.min(1.5, devicePixelRatio);
      if (!w || !h) return;
      if (
        canvas.width !== Math.round(w * d) ||
        canvas.height !== Math.round(h * d)
      ) {
        canvas.width = Math.round(w * d);
        canvas.height = Math.round(h * d);
      }
      ctx.setTransform(d, 0, 0, d, 0, 0);
      ctx.clearRect(0, 0, w, h);
      if (wave) {
        ctx.fillStyle = "#ffde95";
        waves(ctx, w, h, yaw * 2 + pitch);
      } else molecule(ctx, w, h, yaw, pitch, trace, sprites);
    }
    function tick(time: number) {
      frame = 0;
      if (!visible || document.hidden) return;
      const idle = !drag && !reduced.matches && time > resumeAt;
      if (idle) {
        // Throttle passive ambient rotation to ~30fps to cut idle CPU/GPU work in half
        // while keeping pointer drags and taps at full native refresh rate.
        if (time - lastDraw < 32) {
          paint();
          return;
        }
        yaw += Math.min(64, time - last) * (wave ? 0.00033 : 0.00019);
      }
      last = time;
      lastDraw = time;
      draw();
      if (!drag && !reduced.matches) paint();
    }
    function paint() {
      if (!frame && visible && !document.hidden)
        frame = requestAnimationFrame(tick);
    }
    function sync() {
      cancelAnimationFrame(frame);
      frame = 0;
      last = performance.now();
      paint();
    }
    const observer = new IntersectionObserver(([entry]) => {
      visible = entry.isIntersecting;
      sync();
    });
    observer.observe(canvas);
    document.addEventListener("visibilitychange", sync);
    reduced.addEventListener("change", sync);
    function down(e: PointerEvent) {
      if (!e.isPrimary || e.button !== 0) return;
      canvas.setPointerCapture(e.pointerId);
      drag = { id: e.pointerId, x: e.clientX, y: e.clientY, distance: 0 };
    }
    function move(e: PointerEvent) {
      if (!drag || e.pointerId !== drag.id) {
        if (wave && e.pointerType === "mouse") {
          yaw = (e.offsetX / canvas.clientWidth) * 3;
          paint();
        }
        return;
      }
      const x = e.clientX - drag.x,
        y = e.clientY - drag.y;
      drag.distance += Math.hypot(x, y);
      drag.x = e.clientX;
      drag.y = e.clientY;
      yaw += x * 0.012;
      pitch += y * 0.012;
      paint();
    }
    function toggle() {
      if (wave) yaw += 1;
      else trace = !trace;
      paint();
    }
    function up(e: PointerEvent) {
      if (drag?.id === e.pointerId) {
        if (drag.distance < 5) toggle();
        cancel();
      }
    }
    function cancel() {
      drag = undefined;
      resumeAt = performance.now() + 900;
      paint();
    }
    function keys(e: KeyboardEvent) {
      if (e.key === "Enter" || e.key === " ") toggle();
      else if (e.key === "ArrowLeft") yaw -= 0.18;
      else if (e.key === "ArrowRight") yaw += 0.18;
      else if (e.key === "ArrowUp") pitch -= 0.18;
      else if (e.key === "ArrowDown") pitch += 0.18;
      else return;
      resumeAt = performance.now() + 900;
      e.preventDefault();
      paint();
    }
    const resize = new ResizeObserver(paint);
    resize.observe(canvas);
    canvas.addEventListener("pointerdown", down);
    canvas.addEventListener("pointermove", move);
    canvas.addEventListener("pointerup", up);
    canvas.addEventListener("pointercancel", cancel);
    canvas.addEventListener("keydown", keys);
    draw();
    return () => {
      observer.disconnect();
      reduced.removeEventListener("change", sync);
      document.removeEventListener("visibilitychange", sync);
      resize.disconnect();
      cancelAnimationFrame(frame);
      canvas.removeEventListener("pointerdown", down);
      canvas.removeEventListener("pointermove", move);
      canvas.removeEventListener("pointerup", up);
      canvas.removeEventListener("pointercancel", cancel);
      canvas.removeEventListener("keydown", keys);
    };
  }, [kind, view, wave]);
  const label = wave
    ? "Move or drag to reshape the abstract wave"
    : "Ubiquitin reference · Drag or use arrow keys to rotate · Tap or press Enter to switch views";
  return (
    <div className="art">
      <canvas ref={ref} tabIndex={0} aria-label={label} title={label} />
      {!wave && (
        <a
          className="sourceLink"
          href="https://www.rcsb.org/structure/1UBQ"
          target="_blank"
          rel="noreferrer"
        >
          Ubiquitin · 1UBQ ↗
        </a>
      )}
    </div>
  );
}
