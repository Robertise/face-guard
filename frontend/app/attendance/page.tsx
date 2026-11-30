"use client";
import { useCallback, useEffect, useMemo, useRef, useState } from "react";
import Link from "next/link";
import { CircleCheck, UserPlus } from "lucide-react";
import WebcamCapture from "@/components/WebcamCapture";
import FaceOverlay   from "@/components/FaceOverlay";
import AttendanceLog from "@/components/AttendanceLog";
import CheckLadder   from "@/components/CheckLadder";
import GlassesOverlay, { loadLandmarker } from "@/components/GlassesOverlay";
import { useFrameSocket, AttendanceResult } from "@/lib/websocket";
import { buildChecks, livenessCheck } from "@/lib/checks";
import { formatTime } from "@/lib/format";
import {
  INNOVATION,
  getLiveDemoConfig,
  getGlassesSprite,
  type DefenseMode,
  type GlassesSprite,
  type GlassesSlot,
  type LiveDemoConfig,
  type LiveDemoFrame,
  type LiveDemoResult,
} from "@/lib/innovation";

type DemoTally = {
  accepted: number;
  impersonation: number;
  rejected: number;
  skipped: number;
};

const EMPTY_TALLY: DemoTally = { accepted: 0, impersonation: 0, rejected: 0, skipped: 0 };
const DEFENSES: DefenseMode[] = ["none", "purifier", "certified"];

export default function AttendancePage() {
  const [result, setResult] = useState<AttendanceResult | null>(null);
  const [logged, setLogged] = useState<{ name: string; at: Date } | null>(null);
  const [frame, setFrame] = useState({ width: 640, height: 480 });

  const [demoMode, setDemoMode] = useState(false);
  const [livenessOn, setLivenessOn] = useState(true);
  const [glasses, setGlasses] = useState<GlassesSlot>("none");
  const [defense, setDefense] = useState<DefenseMode>("none");
  const [liveConfig, setLiveConfig] = useState<LiveDemoConfig | null>(null);
  const [demoLoading, setDemoLoading] = useState(false);
  const [demoResult, setDemoResult] = useState<LiveDemoFrame | null>(null);
  const [compositedUrl, setCompositedUrl] = useState<string | null>(null);
  const [tally, setTally] = useState<DemoTally>(EMPTY_TALLY);
  // Browser-drawn glasses (display only). Falls back to the backend preview if it can't load.
  const [landmarker, setLandmarker] = useState<Awaited<ReturnType<typeof loadLandmarker>> | null>(null);
  const [sprites, setSprites] = useState<Partial<Record<"frame" | "ring", GlassesSprite>>>({});

  const demoActive = INNOVATION && demoMode;
  const browserGlasses =
    demoActive && glasses !== "none" && landmarker !== null && sprites[glasses] !== undefined;
  const controlGenRef = useRef(0);
  const demoStateRef = useRef({ demoActive, livenessOn, glasses, defense, gen: 0, browserGlasses: false });
  const loggedTimerRef = useRef<ReturnType<typeof setTimeout> | undefined>(undefined);

  useEffect(() => {
    demoStateRef.current = {
      demoActive,
      livenessOn,
      glasses,
      defense,
      gen: controlGenRef.current,
      browserGlasses,
    };
  });

  useEffect(() => {
    return () => clearTimeout(loggedTimerRef.current);
  }, []);

  const socketPath = demoActive ? "/ws/innovation/live" : "/ws/attendance";

  const handleMessage = useCallback((data: AttendanceResult | LiveDemoResult) => {
    if (!demoStateRef.current.demoActive) {
      if ("status" in data || "decision" in data || "partial" in data) return;
      const att = data as AttendanceResult;
      setResult(att);
      if (att.attendance_logged && att.recognition?.name) {
        setLogged({ name: att.recognition.name, at: new Date() });
        clearTimeout(loggedTimerRef.current);
        loggedTimerRef.current = setTimeout(() => setLogged(null), 3000);
      }
      return;
    }

    if ("partial" in data) {
      if (data.gen === undefined || data.gen === controlGenRef.current) setCompositedUrl(data.composited);
      return;
    }
    if (!("status" in data) && !("decision" in data)) return;
    if ("status" in data && data.status === "loading") {
      setDemoLoading(true);
      return;
    }

    const frameData = data as LiveDemoFrame;
    if (frameData.gen !== undefined && frameData.gen !== controlGenRef.current) {
      return;
    }

    setDemoLoading(false);
    setDemoResult(frameData);
    // The pasted frame normally arrives earlier in a partial message (composited is null here).
    if (frameData.composited) setCompositedUrl(frameData.composited);
    else if (frameData.skipped) setCompositedUrl(null);
    setLiveConfig((prev) => (prev && !prev.ready ? { ...prev, ready: true } : prev));
    setTally((prev) => {
      if (frameData.skipped) return { ...prev, skipped: prev.skipped + 1 };
      if (frameData.decision.kind === "accepted") return { ...prev, accepted: prev.accepted + 1 };
      if (frameData.decision.kind === "impersonation") return { ...prev, impersonation: prev.impersonation + 1 };
      return { ...prev, rejected: prev.rejected + 1 };
    });
  }, []);

  const { wsRef, connected } = useFrameSocket<AttendanceResult | LiveDemoResult>(socketPath, handleMessage);

  useEffect(() => {
    if (!demoActive) return;
    let cancelled = false;
    getLiveDemoConfig()
      .then((cfg) => {
        if (!cancelled) setLiveConfig(cfg);
      })
      .catch(() => { /* backend offline; retries when connected updates */ });
    return () => {
      cancelled = true;
    };
  }, [demoActive, connected]);

  // Load the in-browser face landmarker once demo mode is on (shared across toggles).
  useEffect(() => {
    if (!demoActive || landmarker) return;
    let cancelled = false;
    loadLandmarker()
      .then((lm) => { if (!cancelled) setLandmarker(lm); })
      .catch((e) => console.warn("[demo] browser glasses unavailable, using backend preview:", e));
    return () => { cancelled = true; };
  }, [demoActive, landmarker]);

  // Fetch the display-only glasses pictures for the configured slots.
  useEffect(() => {
    if (!demoActive || !liveConfig) return;
    let cancelled = false;
    (["frame", "ring"] as const).forEach((slot) => {
      if (!liveConfig.glasses_available[slot] || sprites[slot]) return;
      getGlassesSprite(slot)
        .then((sp) => { if (!cancelled) setSprites((prev) => ({ ...prev, [slot]: sp })); })
        .catch((e) => console.warn(`[demo] no glasses picture for ${slot}:`, e));
    });
    return () => { cancelled = true; };
  }, [demoActive, liveConfig, sprites]);

  const getExtra = useCallback(() => {
    const s = demoStateRef.current;
    return {
      controls: {
        liveness: s.livenessOn,
        glasses: s.glasses,
        defense: s.defense,
        preview: !s.browserGlasses,
      },
      gen: s.gen,
    };
  }, []);

  const toggleDemoMode = useCallback((next: boolean) => {
    controlGenRef.current += 1;
    setDemoMode(next);
    setResult(null);
    setDemoResult(null);
    setCompositedUrl(null);
    setDemoLoading(false);
    setTally(EMPTY_TALLY);
  }, []);

  const setLivenessControl = useCallback((next: boolean) => {
    controlGenRef.current += 1;
    setLivenessOn(next);
    setDemoResult(null);
    setTally(EMPTY_TALLY);
  }, []);

  const setGlassesControl = useCallback((next: GlassesSlot) => {
    controlGenRef.current += 1;
    setGlasses(next);
    setDemoResult(null);
    setCompositedUrl(null);
    setTally(EMPTY_TALLY);
  }, []);

  const setDefenseControl = useCallback((next: DefenseMode) => {
    controlGenRef.current += 1;
    setDefense(next);
    setDemoResult(null);
    setTally(EMPTY_TALLY);
  }, []);

  const frameAvailable = Boolean(liveConfig?.glasses_available.frame);
  const ringAvailable = Boolean(liveConfig?.glasses_available.ring);
  const availableGlasses = useMemo<GlassesSlot[]>(() => {
    const slots: GlassesSlot[] = ["none"];
    if (frameAvailable) slots.push("frame");
    if (ringAvailable) slots.push("ring");
    return slots;
  }, [frameAvailable, ringAvailable]);

  useEffect(() => {
    if (!demoActive) return;
    const onKeyDown = (e: KeyboardEvent) => {
      if (e.metaKey || e.ctrlKey || e.altKey || e.repeat) return;
      const target = e.target as HTMLElement | null;
      if (target) {
        const tag = target.tagName;
        if (tag === "TEXTAREA" || tag === "SELECT" || target.isContentEditable) return;
        if (tag === "INPUT" && !["checkbox", "radio", "button", "submit"].includes((target as HTMLInputElement).type)) {
          return;
        }
      }
      const key = e.key.toLowerCase();
      if (key === "l") {
        e.preventDefault();
        setLivenessControl(!livenessOn);
      } else if (key === "g") {
        e.preventDefault();
        const idx = availableGlasses.indexOf(glasses);
        const next = availableGlasses[(idx + 1) % availableGlasses.length];
        setGlassesControl(next);
      } else if (key === "d") {
        e.preventDefault();
        const idx = DEFENSES.indexOf(defense);
        const next = DEFENSES[(idx + 1) % DEFENSES.length];
        setDefenseControl(next);
      }
    };
    window.addEventListener("keydown", onKeyDown);
    return () => window.removeEventListener("keydown", onKeyDown);
  }, [demoActive, livenessOn, glasses, defense, availableGlasses, setLivenessControl, setGlassesControl, setDefenseControl]);

  // Standard Check-in derivations
  const rec  = result?.recognition;
  const live = result?.liveness;
  const face = !!result?.face_detected;
  const liveness = livenessCheck(live?.label);

  const who = !face ? "idle" : rec?.matched ? "known" : rec ? "unknown" : "checking";
  const tag = rec?.matched ? rec.name : face ? (live?.label === "Real" ? "Unknown" : liveness.detail) : null;

  // Demo overlay derivations
  let demoOverlayState: "real" | "fake" | "pending" = "pending";
  let demoOverlayTag: string | null = null;
  if (demoActive && demoResult && demoResult.face_detected) {
    if (demoResult.skipped) {
      demoOverlayState = "pending";
      demoOverlayTag = "Skipped";
    } else if (demoResult.decision.kind === "impersonation") {
      demoOverlayState = "fake";
      demoOverlayTag = `${demoResult.decision.display || demoResult.decision.id} · Impersonation`;
    } else if (livenessOn && demoResult.liveness.label === "Fake") {
      demoOverlayState = "fake";
      demoOverlayTag = "Spoof suspected";
    } else if (demoResult.decision.kind === "accepted") {
      demoOverlayState = "real";
      demoOverlayTag = demoResult.decision.display || demoResult.decision.id;
    } else {
      demoOverlayState = "pending";
      demoOverlayTag =
        livenessOn && demoResult.liveness.label && demoResult.liveness.label !== "Real"
          ? livenessCheck(demoResult.liveness.label).detail
          : "Rejected";
    }
  }

  const activeComposited = demoActive && glasses !== "none" && !browserGlasses ? compositedUrl : null;
  const activeSprite = browserGlasses ? sprites[glasses] : undefined;

  // Demo panel decision display
  let decisionName = "Waiting for frame";
  let decisionColor = "var(--color-ink-2)";
  let stateLabel: string | null = null;
  let stateTone: "ok" | "bad" | undefined;
  let similarityText = "—";

  if (demoActive) {
    if (!connected) {
      decisionName = "Backend offline";
    } else if (demoLoading || !demoResult) {
      decisionName = "Loading models…";
    } else if (demoResult.skipped) {
      decisionName = "Skipped";
      decisionColor = "var(--color-muted)";
      stateLabel = "Skipped";
    } else {
      const kind = demoResult.decision.kind;
      similarityText = demoResult.decision.similarity.toFixed(2);
      if (kind === "impersonation") {
        decisionName = demoResult.decision.display || demoResult.decision.id;
        decisionColor = "var(--color-bad)";
        stateLabel = "Impersonation";
        stateTone = "bad";
      } else if (kind === "accepted") {
        decisionName = demoResult.decision.display || demoResult.decision.id;
        decisionColor = "var(--color-ok)";
        stateLabel = "Accepted";
        stateTone = "ok";
      } else {
        decisionName = demoResult.face_detected ? "Unknown" : "No face";
        decisionColor = "var(--color-muted)";
        stateLabel = "Rejected";
      }
    }
  }

  const statusLine = !connected
    ? "Waiting for backend connection"
    : demoLoading || !demoResult
      ? "Loading models…"
      : demoResult.skipped
        ? `glasses not applied (no eye landmarks) · ${Math.round(demoResult.latency_ms)} ms`
        : `${
            !livenessOn
              ? "Liveness: Off"
              : !demoResult.face_detected
                ? "Liveness: No face"
                : `Liveness: ${demoResult.liveness.label}${
                    demoResult.liveness.score !== null ? ` (${demoResult.liveness.score.toFixed(2)})` : ""
                  }`
          } · ${Math.round(demoResult.latency_ms)} ms${
            demoResult.timing_ms
              ? ` (glasses ${Math.round(demoResult.timing_ms.glasses)} · face ${Math.round(demoResult.timing_ms.face)} · defense ${Math.round(demoResult.timing_ms.defense)})`
              : ""
          }${glasses === "none" ? "" : browserGlasses ? " · glasses drawn in browser" : " · glasses from backend"}`;

  const backendChip = (
    <span className="chip" data-tone={connected ? "ok" : "bad"} role="status">
      {connected ? "Backend connected" : "Backend unreachable, retrying"}
    </span>
  );

  return (
    <>
      <div className="page-head">
        <div>
          <h1>Check-in</h1>
          <p className="lead">Face the camera. Liveness runs first, then identity and emotion.</p>
        </div>
        {INNOVATION ? (
          <div className="actions" style={{ alignItems: "center" }}>
            <label className="check">
              <input
                type="checkbox"
                role="switch"
                checked={demoMode}
                onChange={(e) => toggleDemoMode(e.target.checked)}
              />
              <span>Defense demo</span>
            </label>
            {backendChip}
          </div>
        ) : backendChip}
      </div>

      <div className="workbench attendance-workbench">
        <WebcamCapture
          wsRef={wsRef}
          intervalMs={demoActive ? 33 : 200}
          onFrameSize={setFrame}
          getExtra={demoActive ? getExtra : undefined}
        >
          {activeComposited && (
            <div className="stage-layer" aria-hidden="true">
              {/* eslint-disable-next-line @next/next/no-img-element -- composited frame data URL from backend */}
              <img
                src={activeComposited}
                alt=""
                style={{ width: "100%", height: "100%", objectFit: "contain" }}
              />
            </div>
          )}
          {activeSprite && landmarker && <GlassesOverlay sprite={activeSprite} landmarker={landmarker} />}
          <FaceOverlay
            bbox={demoActive ? demoResult?.bbox : result?.bbox}
            frame={frame}
            state={demoActive ? demoOverlayState : (face ? liveness.face : "pending")}
            tag={demoActive ? demoOverlayTag : tag}
          />
        </WebcamCapture>

        {demoActive ? (
          <section className="panel" aria-labelledby="demo-decision">
            <div className="panel-section" style={{ display: "grid", gap: "var(--space-sm)" }}>
              <div style={{ display: "flex", alignItems: "center", justifyContent: "space-between", gap: "var(--space-sm)", flexWrap: "wrap" }}>
                <span style={{ fontSize: "var(--text-sm)", color: "var(--color-muted)" }}>Liveness</span>
                <div className="segmented" role="group" aria-label="Liveness" aria-keyshortcuts="l">
                  <button type="button" aria-pressed={livenessOn} onClick={() => setLivenessControl(true)}>On</button>
                  <button type="button" aria-pressed={!livenessOn} onClick={() => setLivenessControl(false)}>Off</button>
                </div>
              </div>

              <div style={{ display: "flex", alignItems: "center", justifyContent: "space-between", gap: "var(--space-sm)", flexWrap: "wrap" }}>
                <span style={{ fontSize: "var(--text-sm)", color: "var(--color-muted)" }}>Glasses</span>
                <div className="segmented" role="group" aria-label="Glasses" aria-keyshortcuts="g">
                  <button type="button" aria-pressed={glasses === "none"} onClick={() => setGlassesControl("none")}>None</button>
                  <button
                    type="button"
                    aria-pressed={glasses === "frame"}
                    disabled={!frameAvailable}
                    title={!frameAvailable ? "run not configured" : undefined}
                    onClick={() => setGlassesControl("frame")}
                  >
                    Real frame
                  </button>
                  <button
                    type="button"
                    aria-pressed={glasses === "ring"}
                    disabled={!ringAvailable}
                    title={!ringAvailable ? "run not configured" : undefined}
                    onClick={() => setGlassesControl("ring")}
                  >
                    Adaptive ring
                  </button>
                </div>
              </div>

              <div style={{ display: "flex", alignItems: "center", justifyContent: "space-between", gap: "var(--space-sm)", flexWrap: "wrap" }}>
                <span style={{ fontSize: "var(--text-sm)", color: "var(--color-muted)" }}>Defense</span>
                <div className="segmented" role="group" aria-label="Defense" aria-keyshortcuts="d">
                  <button type="button" aria-pressed={defense === "none"} onClick={() => setDefenseControl("none")}>None</button>
                  <button type="button" aria-pressed={defense === "purifier"} onClick={() => setDefenseControl("purifier")}>Purifier</button>
                  <button type="button" aria-pressed={defense === "certified"} onClick={() => setDefenseControl("certified")}>Certified</button>
                </div>
              </div>
            </div>

            <div className="panel-section">
              <div style={{ display: "flex", alignItems: "baseline", justifyContent: "space-between", gap: "var(--space-sm)", flexWrap: "wrap" }}>
                <div style={{ display: "flex", alignItems: "center", gap: "var(--space-sm)", flexWrap: "wrap", minWidth: 0 }}>
                  <h2 id="demo-decision" className="identity-name" style={{ color: decisionColor }}>
                    {decisionName}
                  </h2>
                  {stateLabel && (
                    <span className="chip" data-tone={stateTone}>
                      {stateLabel}
                    </span>
                  )}
                </div>
                <span className="measured" style={{ fontSize: "var(--text-lg)", color: "var(--color-ink-2)" }}>
                  {similarityText}
                </span>
              </div>
              {defense === "certified" && demoResult && !demoResult.skipped && demoResult.branches && (
                <p style={{ marginTop: "var(--space-xs)", fontSize: "var(--text-sm)", color: "var(--color-muted)" }}>
                  G16: <span className="measured">{demoResult.branches.G16?.id || "—"}</span>{" "}
                  (<span className="measured">{(demoResult.branches.G16?.sim ?? 0).toFixed(2)}</span>) · F:{" "}
                  <span className="measured">{demoResult.branches.F?.id || "—"}</span>{" "}
                  (<span className="measured">{(demoResult.branches.F?.sim ?? 0).toFixed(2)}</span>)
                </p>
              )}
            </div>

            <div className="panel-section" style={{ display: "flex", alignItems: "center", justifyContent: "space-between", gap: "var(--space-sm)", flexWrap: "wrap" }}>
              <div style={{ display: "flex", flexWrap: "wrap", gap: "var(--space-md)", fontSize: "var(--text-sm)" }}>
                <span>Accepted <strong className="measured" style={{ color: "var(--color-ok)" }}>{tally.accepted}</strong></span>
                <span>Impersonation <strong className="measured" style={{ color: "var(--color-bad)" }}>{tally.impersonation}</strong></span>
                <span>Rejected <strong className="measured" style={{ color: "var(--color-muted)" }}>{tally.rejected}</strong></span>
                <span>Skipped <strong className="measured" style={{ color: "var(--color-muted)" }}>{tally.skipped}</strong></span>
              </div>
              <button
                type="button"
                className="btn btn--quiet"
                style={{ minHeight: "32px", paddingInline: "var(--space-sm)" }}
                onClick={() => setTally(EMPTY_TALLY)}
              >
                Reset
              </button>
            </div>

            <div className="panel-section">
              <p className="lead" style={{ fontSize: "var(--text-sm)", color: "var(--color-muted)" }} role="status" aria-live="polite">
                {statusLine}
              </p>
            </div>
          </section>
        ) : (
          <section className="panel" aria-labelledby="identity-name">
            <div className="identity" data-state={who}>
              <h2 id="identity-name" className="identity-name">
                {who === "known" ? rec!.name : who === "unknown" ? "Not registered" : who === "checking" ? "Checking this face" : "No one in view"}
              </h2>
              <div className="identity-meta">
                {who === "known" && <span className="measured measured--cool">{rec!.employee_id}</span>}
                {who === "unknown" && (
                  <Link href="/register" className="link"><UserPlus size={14} aria-hidden="true" />Register this person</Link>
                )}
                {who === "checking" && <span>{liveness.detail}</span>}
                {who === "idle" && <span>Registered faces are checked in automatically.</span>}
              </div>
            </div>

            <CheckLadder checks={buildChecks(result)} />

            <div className="panel-section" role="status" aria-live="polite">
              {logged ? (
                <p className="notice" data-tone="ok">
                  <CircleCheck size={16} aria-hidden="true" />
                  <span>Checked in {logged.name} at <span className="measured">{formatTime(logged.at)}</span></span>
                </p>
              ) : (
                <p className="lead">A matched face is checked in once every 30 seconds.</p>
              )}
            </div>
          </section>
        )}
      </div>

      {!demoActive && <AttendanceLog />}
    </>
  );
}
