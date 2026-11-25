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
