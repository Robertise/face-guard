"use client";
import { useCallback, useRef } from "react";
import WebcamCapture from "@/components/WebcamCapture";
import FrameCapture from "@/components/FrameCapture";

/** Lab view: Webcam feed with frame capture for research sessions. */
export default function LabView() {
  const noSocket = useRef<WebSocket | null>(null);
  // The latest frame WebcamCapture drew, reused by the frame capture.
  const lastCanvas = useRef<HTMLCanvasElement | null>(null);
  const onFrame = useCallback((c: HTMLCanvasElement) => {
    lastCanvas.current = c;
  }, []);
  const getCanvas = useCallback(() => lastCanvas.current, []);

  return (
    <div className="workbench lab-workbench">
      <WebcamCapture wsRef={noSocket} onFrame={onFrame} />
      <FrameCapture getCanvas={getCanvas} />
    </div>
  );
}
