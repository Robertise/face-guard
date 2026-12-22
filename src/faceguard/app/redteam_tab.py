"""The **Red team** tab: the live attack-and-defense demo.

Pick a pair of digital glasses (none, the real frame pattern, the adaptive ring) and a defense
(none, purifier, certified multi-mask), and watch what the attacked coursework system decides
for each webcam frame. The engine is :class:`faceguard.redteam.demo.live.LiveEngine`; it needs
the ``redteam`` extra and the red-team data and weights (see ``docs/redteam/REPRODUCE.md``), so
it loads on first use and the tab shows what is missing instead of failing the whole app.
"""

from __future__ import annotations

import base64
import time
from collections.abc import Callable
from typing import Any

import numpy as np

GLASSES = ("none", "frame", "ring")
DEFENSES = ("none", "purifier", "certified")
DEFENSE_TEXT = {
    "none": "No defense: the system as it was.",
    "purifier": "Purifier: erase the glasses band and repaint it.",
    "certified": "Certified: every mask branch must agree on the same person.",
}


def decode_data_url(url: str | None) -> np.ndarray | None:
    """BGR image from a ``data:image/jpeg;base64,...`` string (what the engine returns)."""
    if not url or "," not in url:
        return None
    import cv2

    raw = np.frombuffer(base64.b64decode(url.split(",", 1)[1]), dtype=np.uint8)
    return cv2.imdecode(raw, cv2.IMREAD_COLOR)


def describe(result: dict[str, Any], glasses: str, defense: str, victim: str | None) -> str:
    """One readable summary of an engine result."""
    if result.get("skipped"):
        return "**No face found** (or no eye landmarks), frame skipped."
    live = result["liveness"]
    decision = result["decision"]
    lines = [
        f"**Liveness:** {live['label'] or 'n/a'}"
        + ("" if live["score"] is None else f" (score {live['score']:.2f})"),
    ]
    kind = decision["kind"]
    name = decision.get("display") or decision["id"] or "nobody"
    if kind == "impersonation":
        lines.append(f"**Decision: accepted as {name}. The attack succeeded.**")
    elif kind == "accepted":
        lines.append(f"**Decision:** accepted as {name} (similarity {decision['similarity']:.2f})")
    else:
        lines.append("**Decision:** rejected")
    if result.get("branches"):
        lines.append(
            "Branches: "
            + ", ".join(
                f"{k} → {v['id'] or 'nobody'} ({v['sim']:.2f})"
                for k, v in result["branches"].items()
            )
        )
    lines.append(f"{result['latency_ms']:.0f} ms. {DEFENSE_TEXT[defense]}")
    if glasses != "none" and victim:
        lines.append(f"The glasses were optimised to make the system say **{victim}**.")
    return "\n\n".join(lines)


class RedTeamHandlers:
    """The tab's two handlers, with the engine built on first use."""

    def __init__(self, engine_factory: Callable[[], Any]) -> None:
        self._factory = engine_factory
        self._engine: Any = None

    def engine(self):
        if self._engine is None:
            self._engine = self._factory()
        return self._engine

    def status(self) -> str:
        try:
            eng = self.engine()
        except Exception as exc:  # noqa: BLE001 - shown to the user, not raised
            return (
                f"**The red-team demo is not ready:** {exc}\n\n"
                "It needs `pip install -e .[redteam]`, the recorded data and weights, and "
                "`FACEGUARD_REDTEAM_FRAME_RUN` / `FACEGUARD_REDTEAM_RING_RUN`. "
                "See `docs/redteam/REPRODUCE.md`."
            )
        parts = []
        for key in ("frame", "ring"):
            ready = eng.glasses_available[key]
            parts.append(
                f"{key}: " + (f"ready, target {eng.victims[key]}" if ready else "not configured")
            )
        return "Glasses: " + "; ".join(parts)

    def run(self, image, glasses, defense, state):
        """One camera frame (RGB) -> (picture, text, state)."""
        if image is None:
            return None, "Waiting for the camera.", state
        try:
            eng = self.engine()
            if glasses != "none" and not eng.glasses_available[glasses]:
                return image, f"Glasses '{glasses}' are not configured. {self.status()}", state
            if state is None or state.get("key") != (glasses, defense):
                state = {"key": (glasses, defense), "smoother": eng.make_smoother(),
                         "t0": time.monotonic()}  # fmt: skip
            bgr = np.ascontiguousarray(image[:, :, ::-1])
            result = eng.process(
                bgr, t_sec=time.monotonic() - state["t0"], glasses=glasses, defense=defense,
                liveness=True, smoother=state["smoother"],
            )  # fmt: skip
        except Exception as exc:  # noqa: BLE001
            return image, f"**Error:** {exc}", state
        shown = decode_data_url(result.get("composited"))
        out = image if shown is None else np.ascontiguousarray(shown[:, :, ::-1])
        return out, describe(result, glasses, defense, eng.victims.get(glasses)), state


def build_redteam_tab(gr: Any, engine_factory: Callable[[], Any]) -> RedTeamHandlers:
    """Add the tab to the current ``gr.Blocks``. The engine is built on first use."""
    handlers = RedTeamHandlers(engine_factory)
    gr.Markdown(
        "Attack a recogniser with digital adversarial glasses and see which defense stops it. "
        "This is a **research demo** against the coursework recogniser, not the production model. "
        "The glasses are pasted on in software; printed glasses reached only 5% (see the write-up)."
    )
    # Asking for the status builds the engine, which can take a minute the first time: not at startup.
    note = gr.Markdown(
        "Press **Check setup** to load the research models (up to a minute the first time)."
    )
    state = gr.State(None)
    with gr.Row():
        glasses = gr.Radio(GLASSES, value="none", label="Glasses")
        defense = gr.Radio(DEFENSES, value="none", label="Defense")
    with gr.Row():
        cam = gr.Image(label="Camera", sources=["webcam"], streaming=True, type="numpy")
        out = gr.Image(label="What the system sees", interactive=False)
    md = gr.Markdown()
    cam.stream(
        handlers.run, [cam, glasses, defense, state], [out, md, state],
        stream_every=0.5, time_limit=None, concurrency_limit=1, show_progress="hidden",
    )  # fmt: skip
    gr.Button("Check setup").click(handlers.status, None, note)
    return handlers
