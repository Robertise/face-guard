"""
live_api.py – REST config and WebSocket endpoint for the live defense demo,
mounted by backend/main.py only when INNOVATION_ENABLED=1.

Never writes attendance or touches the employee database.
"""
from __future__ import annotations

import asyncio
import concurrent.futures
import functools
import json
import threading
import time
import traceback
from typing import Optional

from fastapi import APIRouter, HTTPException, WebSocket, WebSocketDisconnect

from backend.processing import decode_frame
from innovation import config as innovation_config
from innovation.demo.live import LiveEngine, inspect_attack_slot, overlay_sprite

router = APIRouter(tags=["innovation-live"])

_load_lock = threading.Lock()
_load_executor = concurrent.futures.ThreadPoolExecutor(max_workers=1, thread_name_prefix="live-engine-loader")
_load_future: Optional[concurrent.futures.Future] = None
_engine: Optional[LiveEngine] = None
_load_error: Optional[str] = None


def _build_engine() -> LiveEngine:
    global _engine, _load_error
    try:
        eng = LiveEngine()
        with _load_lock:
            _engine = eng
            _load_error = None
        return eng
    except Exception as exc:
        with _load_lock:
            _load_error = f"{type(exc).__name__}: {exc}"
        raise


def _start_loading() -> Optional[concurrent.futures.Future]:
    global _load_future, _load_error
    with _load_lock:
        if _engine is not None:
            return None
        if _load_future is None or _load_future.done():
            _load_error = None
            _load_future = _load_executor.submit(_build_engine)
        return _load_future


def _get_engine_state() -> tuple[Optional[LiveEngine], Optional[concurrent.futures.Future], Optional[str]]:
    with _load_lock:
        return _engine, _load_future, _load_error


@router.get("/api/innovation/live/config")
def get_live_config():
    engine, _, _ = _get_engine_state()
    if engine is not None:
        return {
            "ready": True,
            "glasses_available": engine.glasses_available,
            "victims": engine.victims,
        }

    frame_info = inspect_attack_slot(innovation_config.live_frame_run())
    ring_info = inspect_attack_slot(innovation_config.live_ring_run())
    return {
        "ready": False,
        "glasses_available": {
            "frame": bool(frame_info["available"]),
            "ring": bool(ring_info["available"]),
        },
        "victims": {
            "frame": frame_info["victim"] if frame_info["available"] else None,
            "ring": ring_info["victim"] if ring_info["available"] else None,
        },
    }


@router.get("/api/innovation/live/overlay/{slot}")
def get_live_overlay(slot: str):
    """Display-only glasses picture for the browser overlay (never used for decisions)."""
    if slot == "frame":
        run = innovation_config.live_frame_run()
    elif slot == "ring":
        run = innovation_config.live_ring_run()
    else:
        raise HTTPException(404, f"Unknown glasses slot: {slot}")
    sprite = overlay_sprite(run)
    if sprite is None:
        raise HTTPException(404, f"Glasses slot '{slot}' is not configured")
    return sprite


@router.websocket("/ws/innovation/live")
async def ws_innovation_live(ws: WebSocket):
    await ws.accept()
    _start_loading()

    smoother = None
    smoother_ready = False
    prev_liveness: Optional[bool] = None

    try:
        while True:
            data = await ws.receive_text()
            t = time.monotonic()
            try:
                msg = json.loads(data)
            except Exception:
                await ws.send_json({"error": "invalid json"})
                continue

            frame = decode_frame(msg.get("frame", ""))
            if frame is None:
                await ws.send_json({"error": "invalid frame"})
                continue

            engine, fut, err = _get_engine_state()
            if engine is None:
                if fut is None:
                    fut = _start_loading()
                if fut is not None and not fut.done():
                    await ws.send_json({"status": "loading"})
                    continue
                if fut is not None and fut.done():
                    try:
                        engine = fut.result()
                    except Exception as exc:
                        await ws.send_json({"error": f"{type(exc).__name__}: {exc}"})
                        continue
                if engine is None:
                    await ws.send_json({"error": err or "live engine unavailable"})
                    continue

            if not smoother_ready:
                smoother = engine.make_smoother()
                smoother_ready = True

            controls = msg.get("controls") or {}
            liveness_on = bool(controls.get("liveness", True))
            # False when the browser draws the glasses itself: skip the early preview message.
            want_preview = bool(controls.get("preview", True))
            glasses = str(controls.get("glasses", "none")).lower()
            defense = str(controls.get("defense", "none")).lower()

            if prev_liveness is False and liveness_on and smoother is not None:
                smoother.reset()
            prev_liveness = liveness_on

            loop = asyncio.get_running_loop()
            partial_sends: list[concurrent.futures.Future] = []

            def _send_composited(url: str, _gen=msg.get("gen")) -> None:
                # Called from the executor thread: push the pasted frame to the client
                # right away so the stage does not wait for the defense models.
                partial: dict = {"partial": True, "composited": url}
                if _gen is not None:
                    partial["gen"] = _gen
                partial_sends.append(asyncio.run_coroutine_threadsafe(ws.send_json(partial), loop))

            try:
                result = await loop.run_in_executor(
                    None,
                    functools.partial(
                        engine.process,
                        frame,
                        t,
                        glasses,
                        defense,
                        liveness_on,
                        smoother,
                        on_composited=_send_composited if want_preview else None,
                    ),
                )
            except ValueError as e:
                await ws.send_json({"error": str(e)})
                continue
            except Exception as e:
                traceback.print_exc()
                await ws.send_json({"error": f"{type(e).__name__}: {e}"})
                continue

            # The early message must reach the client before the decision.
            for fut_send in partial_sends:
                try:
                    await asyncio.wrap_future(fut_send)
                except Exception:
                    pass  # a failed early send only costs the preview; the decision still goes out

            payload = dict(result)
            if partial_sends or not want_preview:
                payload["composited"] = None  # already sent early, or not wanted
            payload["controls"] = {
                "liveness": liveness_on,
                "glasses": glasses,
                "defense": defense,
            }
            if "gen" in msg:
                payload["gen"] = msg["gen"]
            await ws.send_json(payload)

    except WebSocketDisconnect:
        pass
