// lib/innovation.ts – feature flag and typed client for the innovation API
import { API_BASE } from "@/lib/websocket";

export { INNOVATION } from "@/lib/flags";

export type InnovationConfig = {
  research_mode: boolean;
};

async function call<T>(path: string, init?: RequestInit): Promise<T> {
  const res = await fetch(`${API_BASE}${path}`, init);
  if (!res.ok) {
    let detail = `${res.status} ${res.statusText}`;
    try { const b = await res.json(); if (b?.detail) detail = String(b.detail); } catch { /* not JSON */ }
    throw new Error(detail);
  }
  return res.json() as Promise<T>;
}

export const getInnovationConfig = () => call<InnovationConfig>("/api/innovation/config");

// ── Live defense demo ───────────────────────────────────────────────────────

export type GlassesSlot = "none" | "frame" | "ring";
export type DefenseMode = "none" | "purifier" | "certified";

export type LiveDemoConfig = {
  ready: boolean;
  glasses_available: {
    frame: boolean;
    ring: boolean;
  };
  victims: {
    frame: string | null;
    ring: string | null;
  };
};

export type LiveDemoFrame = {
  face_detected: boolean;
  bbox: [number, number, number, number] | null;
  eyes_ok: boolean;
  skipped: boolean;
  liveness: { label: string; score: number | null; is_real?: boolean | null };
  decision: {
    id: string;
    display: string;
    similarity: number;
    kind: "accepted" | "impersonation" | "rejected";
  };
  branches?: {
    G16?: { id: string; sim: number };
    F?: { id: string; sim: number };
  } | null;
  composited: string | null;
  latency_ms: number;
  timing_ms?: { glasses: number; face: number; defense: number };
  controls?: {
    liveness: boolean;
    glasses: GlassesSlot;
    defense: DefenseMode;
  };
  gen?: number;
};

/** Early message with only the pasted frame, sent before the defense runs. */
export type LiveDemoPartial = { partial: true; composited: string; gen?: number };

export type LiveDemoResult = { status: "loading" } | LiveDemoPartial | LiveDemoFrame;

export const getLiveDemoConfig = () => call<LiveDemoConfig>("/api/innovation/live/config");

/** Display-only glasses picture in template space, drawn by the browser on the live video. */
export type GlassesSprite = {
  png: string;
  width: number;
  height: number;
  eyes: [[number, number], [number, number]];
  victim: string | null;
};

export const getGlassesSprite = (slot: "frame" | "ring") =>
  call<GlassesSprite>(`/api/innovation/live/overlay/${slot}`);

// ── Frame capture (research mode) ───────────────────────────────────────────

export function saveFrame(person: string, session: string, index: number, frame: Blob, clientMs: number) {
  const form = new FormData();
  form.append("person", person);
  form.append("session", session);
  form.append("index", String(index));
  form.append("client_ms", String(clientMs));
  form.append("file", frame, `${index}.jpg`);
  return call<{ saved: string }>("/api/innovation/frames", { method: "POST", body: form });
}
