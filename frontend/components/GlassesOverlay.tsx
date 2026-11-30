"use client";
// components/GlassesOverlay.tsx – draws the adversarial glasses on the live video in the browser.
//
// Display only. Eye landmarks come from MediaPipe Face Landmarker running in the page, so the
// glasses follow the face at camera frame rate. The backend still pastes its own copy on the
// frame it scores; this picture is never sent anywhere.
import { useEffect, useRef } from "react";
import type { GlassesSprite } from "@/lib/innovation";

const VERSION = "1.2.3";
const LOCAL = { bundle: "/mediapipe/vision_bundle.mjs", wasm: "/mediapipe/wasm", model: "/mediapipe/face_landmarker.task" };
const REMOTE = {
  bundle: `https://cdn.jsdelivr.net/npm/@mediapipe/tasks-vision@${VERSION}/vision_bundle.mjs`,
  wasm: `https://cdn.jsdelivr.net/npm/@mediapipe/tasks-vision@${VERSION}/wasm`,
  model: "https://storage.googleapis.com/mediapipe-models/face_landmarker/face_landmarker/float16/1/face_landmarker.task",
};
// Same landmark ids as innovation/attacks/adv_glasses/faces.py (LEFT_EYE, RIGHT_EYE).
const LEFT_EYE = [33, 133];
const RIGHT_EYE = [362, 263];

type Landmark = { x: number; y: number };
type Landmarker = {
  detectForVideo: (video: HTMLVideoElement, ts: number) => { faceLandmarks: Landmark[][] };
  close: () => void;
};

// Bypass the bundler: the runtime is a plain ES module served from /public (or the CDN).
const importUrl = new Function("u", "return import(u)") as (u: string) => Promise<any>; // eslint-disable-line @typescript-eslint/no-explicit-any

let landmarkerPromise: Promise<Landmarker> | null = null;

async function exists(url: string): Promise<boolean> {
  try {
    const r = await fetch(url, { method: "HEAD" });
    return r.ok;
  } catch {
    return false;
  }
}

async function createLandmarker(): Promise<Landmarker> {
  const local = await exists(LOCAL.bundle);
  const src = local ? LOCAL : REMOTE;
  const model = (await exists(LOCAL.model)) ? LOCAL.model : REMOTE.model;
  const vision = await importUrl(local ? new URL(src.bundle, window.location.origin).href : src.bundle);
  const fileset = await vision.FilesetResolver.forVisionTasks(local ? new URL(src.wasm, window.location.origin).href : src.wasm);
  const make = (delegate: "GPU" | "CPU") =>
    vision.FaceLandmarker.createFromOptions(fileset, {
      baseOptions: { modelAssetPath: model, delegate },
      runningMode: "VIDEO",
      numFaces: 1,
    });
  try {
    return await make("GPU");
  } catch {
    return await make("CPU");
  }
}

/** Shared across mounts: the runtime and model load once per page. */
export function loadLandmarker(): Promise<Landmarker> {
  if (!landmarkerPromise) {
    landmarkerPromise = createLandmarker().catch((e) => {
      landmarkerPromise = null;
      throw e;
    });
  }
  return landmarkerPromise;
}

function eyeCentre(lm: Landmark[], ids: number[], w: number, h: number): [number, number] {
  const x = ids.reduce((a, i) => a + lm[i].x, 0) / ids.length;
  const y = ids.reduce((a, i) => a + lm[i].y, 0) / ids.length;
  return [x * w, y * h];
}

interface Props {
  sprite: GlassesSprite;
  landmarker: Landmarker;
}

export default function GlassesOverlay({ sprite, landmarker }: Props) {
  const canvasRef = useRef<HTMLCanvasElement>(null);

  useEffect(() => {
    const canvas = canvasRef.current;
    const video = canvas?.closest(".stage")?.querySelector("video") ?? null;
    if (!canvas || !video) return;
    const ctx = canvas.getContext("2d");
    if (!ctx) return;

    const img = new Image();
    img.src = sprite.png;
    const [[sx0, sy0], [sx1, sy1]] = sprite.eyes;
    const vs = [sx1 - sx0, sy1 - sy0];
    const vsLen = Math.hypot(vs[0], vs[1]);
    const vsAng = Math.atan2(vs[1], vs[0]);

    let raf = 0;
    let lastTime = -1;
    let lastTs = 0;

    const tick = () => {
      raf = requestAnimationFrame(tick);
      if (video.readyState < 2 || !img.complete) return;
      if (video.currentTime === lastTime) return;
      lastTime = video.currentTime;

      const w = video.videoWidth || 640;
      const h = video.videoHeight || 480;
      if (canvas.width !== w || canvas.height !== h) {
        canvas.width = w;
        canvas.height = h;
      }
      // detectForVideo needs strictly increasing timestamps.
      const ts = Math.max(performance.now(), lastTs + 1);
      lastTs = ts;
      let lm: Landmark[] | undefined;
      try {
        lm = landmarker.detectForVideo(video, ts).faceLandmarks[0];
      } catch {
        lm = undefined;
      }
      ctx.setTransform(1, 0, 0, 1, 0, 0);
      ctx.clearRect(0, 0, w, h);
      if (!lm) return;

      // Same similarity transform as glasses.similarity(): template eyes -> image eyes.
      const [dx0, dy0] = eyeCentre(lm, LEFT_EYE, w, h);
      const [dx1, dy1] = eyeCentre(lm, RIGHT_EYE, w, h);
      const scale = Math.hypot(dx1 - dx0, dy1 - dy0) / vsLen;
      const ang = Math.atan2(dy1 - dy0, dx1 - dx0) - vsAng;
      const c = scale * Math.cos(ang);
      const s = scale * Math.sin(ang);
      const tx = dx0 - (c * sx0 - s * sy0);
      const ty = dy0 - (s * sx0 + c * sy0);
      ctx.setTransform(c, s, -s, c, tx, ty);
      ctx.drawImage(img, 0, 0, sprite.width, sprite.height);
    };
    raf = requestAnimationFrame(tick);
    return () => {
      cancelAnimationFrame(raf);
      ctx.setTransform(1, 0, 0, 1, 0, 0);
      ctx.clearRect(0, 0, canvas.width, canvas.height);
    };
  }, [sprite, landmarker]);

  return (
    <div className="stage-layer" aria-hidden="true">
      <canvas ref={canvasRef} style={{ width: "100%", height: "100%", objectFit: "contain" }} />
    </div>
  );
}
