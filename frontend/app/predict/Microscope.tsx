"use client";
import { useEffect, useRef } from "react";
import * as T from "three";
import { RoundedBoxGeometry } from "three/examples/jsm/geometries/RoundedBoxGeometry.js";

export default function Microscope({
  moving,
  paused = false,
}: {
  moving: boolean;
  paused?: boolean;
}) {
  const fly = useRef<(active: boolean) => void>(() => {});
  const pauseRef = useRef(paused);
  const cancelRef = useRef<() => void>(() => {});
  const ref = useRef<HTMLCanvasElement>(null);

  useEffect(() => {
    pauseRef.current = paused;
    if (paused) cancelRef.current();
  }, [paused]);

  useEffect(() => {
    const canvas = ref.current!;
    const gl = canvas.getContext("webgl2", {
      alpha: true,
      antialias: true,
      powerPreference: "high-performance",
    });
    if (!gl) return;
    const renderer = new T.WebGLRenderer({
      canvas,
      context: gl,
      alpha: true,
      antialias: true,
    });
    renderer.setPixelRatio(Math.min(1.5, devicePixelRatio));
    const scene = new T.Scene();
    const camera = new T.PerspectiveCamera(26, 1, 0.008, 60);
    camera.position.set(-4, 3, 11);
    camera.lookAt(0, 0, 0);
    const model = new T.Group();
    scene.add(model);
    const sun = new T.DirectionalLight(0xfff0cc, 2.25);
    sun.position.set(-6, 9, 5);
    const rim = new T.DirectionalLight(0xfffdf0, 2.3);
    rim.position.set(4, 3, -6);
    scene.add(sun, rim, new T.HemisphereLight(0xfffdf8, 0x8e9c90, 1.8));
    const mat = (color: string, metalness = 0.15) =>
      new T.MeshStandardMaterial({ color, metalness, roughness: 0.34 });
    const body = mat("#f2efe3"),
      black = mat("#202929"),
      steel = mat("#a8b3ae", 0.65),
      brass = mat("#c5923c", 0.45),
      green = mat("#2e7460");
    function mesh(
      g: T.BufferGeometry,
      m: T.Material,
      x: number,
      y: number,
      z: number,
      parent: T.Object3D = model,
    ) {
      const part = new T.Mesh(g, m);
      part.position.set(x, y, z);
      parent.add(part);
      return part;
    }
    const box = (w: number, h: number, d: number, r = 0.05) =>
      new RoundedBoxGeometry(w, h, d, 2, r);
    const cyl = (r: number, h: number) => new T.CylinderGeometry(r, r, h, 28);
    mesh(box(3.48, 0.24, 2.12, 0.1), black, 0, -2.15, 0);
    mesh(box(3.6, 0.42, 2.24, 0.16), body, 0, -1.92, 0);
    mesh(box(3.4, 0.05, 2.15), green, 0, -2.06, 0);
    mesh(box(0.82, 1.55, 1.23, 0.2), body, 1.13, -1.08, 0);
    const arm = mesh(box(0.6, 2.37, 0.97, 0.16), body, 1.04, 0.25, 0);
    arm.rotation.z = 0.22;
    mesh(box(1.95, 0.51, 1.06, 0.15), body, 0.34, 1.13, 0);
    mesh(box(0.24, 1.45, 0.08), green, 1.02, 0.36, 0.49).rotation.z = 0.22;
    for (const [r, z, m] of [
      [0.48, 0.7, black],
      [0.37, 0.81, steel],
      [0.31, 0.9, black],
      [0.14, 1, brass],
    ] as const) {
      mesh(cyl(r, 0.19), m, 1.06, -0.84, z).rotation.x = Math.PI / 2;
    }
    mesh(cyl(0.51, 0.18), black, -0.46, -1.62, 0);
    mesh(
      cyl(0.37, 0.04),
      new T.MeshBasicMaterial({ color: 0xffef95 }),
      -0.46,
      -1.51,
      0,
    );
    mesh(box(2.36, 0.14, 1.64), black, -0.36, -0.79, 0);
    mesh(box(1.16, 0.052, 0.53), mat("#9fd5c1"), -0.46, -0.68, 0.15);
    mesh(box(0.16, 0.06, 0.85), steel, -0.94, -0.65, 0);
    mesh(cyl(0.5, 0.35), body, -0.45, 1.01, 0);
    mesh(cyl(0.58, 0.2), black, -0.45, 0.73, 0);
    for (const side of [-1, 0, 1]) {
      const lens = new T.Group();
      lens.position.set(-0.45 + side * 0.35, 0.67, 0);
      lens.rotation.z = side * 0.52;
      model.add(lens);
      mesh(cyl(0.154, 0.65), steel, 0, -0.31, 0, lens);
      mesh(cyl(0.17, 0.08), [green, brass, black][side + 1], 0, -0.37, 0, lens);
      mesh(cyl(0.11, 0.16), black, 0, -0.68, 0, lens);
    }
    mesh(box(0.98, 0.65, 1.12, 0.18), body, -0.55, 1.4, 0).rotation.z = 0.32;
    const eye = new T.Object3D();
    for (const z of [-0.3, 0.3]) {
      const tube = new T.Group();
      tube.position.set(-0.72, 1.55, z);
      tube.rotation.z = 0.7;
      model.add(tube);
      if (z > 0) {
        eye.position.y = 0.969;
        tube.add(eye);
      }
      mesh(cyl(0.22, 0.55), steel, 0, 0.22, 0, tube);
      mesh(cyl(0.24, 0.54), black, 0, 0.6, 0, tube);
      mesh(cyl(0.265, 0.12), black, 0, 0.885, 0, tube);
      mesh(cyl(0.192, 0.025), mat("#051e20"), 0, 0.95, 0, tube);
      mesh(
        new T.TorusGeometry(0.194, 0.012, 8, 32),
        steel,
        0,
        0.965,
        0,
        tube,
      ).rotation.x = Math.PI / 2;
    }
    const motion = matchMedia("(prefers-reduced-motion:reduce)");
    let frame = 0,
      target = 0.16;
    const stage = canvas.closest(".stage") as HTMLElement;
    const prop = canvas.parentElement!;
    const home = camera.position.clone(),
      origin = new T.Vector3();
    // Reusable scratch vectors avoid per-frame GC allocations during pointer & zoom motion.
    const scratchFocus = new T.Vector3();
    const scratchAxis = new T.Vector3();
    const scratchFrom = new T.Vector3();
    const scratchLook = new T.Vector3();
    let travel = false,
      started = 0,
      w = 1,
      h = 1,
      cx = 0,
      cy = 0,
      focal = 1;
    function draw() {
      frame = 0;
      if (pauseRef.current && !travel) return;
      const t = travel ? Math.min(1, (performance.now() - started) / 2450) : 0;
      if (!travel) model.rotation.y += (target - model.rotation.y) * 0.14;
      eye.getWorldPosition(scratchFocus);
      scratchAxis.set(0, 1, 0);
      eye.localToWorld(scratchAxis).sub(scratchFocus).normalize();
      const align = T.MathUtils.smootherstep(t, 0, 0.69);
      const approach = T.MathUtils.smoothstep(t, 0, 1);
      const distance =
        home.distanceTo(scratchFocus) * Math.pow(0.004, Math.pow(approach, 1.8));
      scratchFrom
        .copy(home)
        .sub(scratchFocus)
        .normalize()
        .lerp(scratchAxis, align)
        .normalize();
      camera.position.copy(scratchFocus).addScaledVector(scratchFrom, distance);
      scratchLook.copy(origin).lerp(scratchFocus, T.MathUtils.smootherstep(t, 0, 0.59));
      camera.lookAt(scratchLook);
      const shift = 1 - T.MathUtils.smootherstep(t, 0, 0.56);
      camera.fov = T.MathUtils.radToDeg(2 * Math.atan(h / (2 * focal)));
      camera.setViewOffset(
        w,
        h,
        (w / 2 - cx) * shift,
        (h / 2 - cy) * shift,
        w,
        h,
      );
      camera.updateProjectionMatrix();
      renderer.render(scene, camera);
      canvas.dataset.ready = "true";
      if (travel ? t < 1 : !pauseRef.current && Math.abs(target - model.rotation.y) > 0.001)
        frame = requestAnimationFrame(draw);
    }
    cancelRef.current = () => {
      if (frame) {
        cancelAnimationFrame(frame);
        frame = 0;
      }
    };
    function resize() {
      const bounds = stage.getBoundingClientRect(),
        box = prop.getBoundingClientRect();
      w = bounds.width;
      h = bounds.height;
      if (!w || !h) return;
      const left = box.left - bounds.left,
        top = box.top - bounds.top;
      cx = left + box.width / 2;
      cy = top + box.height / 2;
      focal = (box.width * home.length()) / 5.9;
      Object.assign(canvas.style, {
        left: -left + "px",
        top: -top + "px",
        width: w + "px",
        height: h + "px",
      });
      renderer.setSize(w, h, false);
      cancelRef.current();
      draw();
    }
    fly.current = (active) => {
      travel = active && !motion.matches;
      started = performance.now();
      cancelRef.current();
      draw();
    };
    function move(e: PointerEvent) {
      if (pauseRef.current || travel || motion.matches || e.pointerType !== "mouse") return;
      target = 0.16 + (0.5 - e.clientX / innerWidth) * 0.55;
      if (!frame) frame = requestAnimationFrame(draw);
    }
    const ro = new ResizeObserver(resize);
    ro.observe(stage);
    ro.observe(prop);
    resize();
    window.addEventListener("pointermove", move, { passive: true });
    return () => {
      cancelRef.current();
      ro.disconnect();
      window.removeEventListener("pointermove", move);
      scene.traverse((o) => {
        if (o instanceof T.Mesh) {
          o.geometry.dispose();
          o.material.dispose();
        }
      });
      renderer.dispose();
    };
  }, []);
  useEffect(() => {
    fly.current(moving);
  }, [moving]);
  return <canvas ref={ref} className="optics3d" aria-hidden="true" />;
}
