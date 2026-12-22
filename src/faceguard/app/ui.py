"""The web interface (Gradio), six tabs on top of :class:`~faceguard.app.service.FaceGuardService`.

* **Recognize**  live camera with a box and a name, or a single photo;
* **Enroll**     guided enrolment: five head poses, captured automatically when the pose is right;
* **People**     who is enrolled, delete, the match threshold, enrol everyone again with a new
  model, and the log;
* **Inspector**  what every pipeline stage saw and how long it took, for one photo or the last
  camera frame;
* **Red team**   live attack-and-defense demo against the coursework recogniser (needs the
  ``redteam`` extra and data);
* **Benchmarks** the saved evaluation tables, and what they do not show.

Every handler is a small function that calls the service and one of the helpers in ``render``,
so there is no logic here that is not tested elsewhere. The camera runs in the browser; frames
are sent to this process over localhost and nothing leaves the machine.
"""

from __future__ import annotations

import numpy as np

from faceguard.app import render
from faceguard.app.draw import annotate, mirror_box
from faceguard.app.service import FaceGuardService, FrameReport, ServiceError
from faceguard.pose import instruction_for
from faceguard.store import StoreError


def _default_redteam_engine():
    from faceguard.redteam.demo.live import LiveEngine

    return LiveEngine(device="cpu")


TITLE = "FaceGuard"
INTRO = (
    "Face recognition with a liveness check, built from scratch. Everything runs on this "
    "computer. Faces you enrol are stored in a local database and can be deleted in **People**."
)


def _bgr(image: np.ndarray) -> np.ndarray:
    """Gradio gives RGB; the pipeline wants BGR. A picture with an alpha channel loses it."""
    return np.ascontiguousarray(image[:, :, :3][:, :, ::-1])


def _unmirrored(image: np.ndarray) -> np.ndarray:
    """Undo the mirror of the camera preview.

    Gradio shows the webcam like a mirror, which is what people expect, and sends that mirrored
    picture to the server. Left and right would then be swapped for the head pose: somebody told
    to turn left, and who does, would be seen turning right.
    """
    return image[:, ::-1]


def _picture(
    image: np.ndarray, report: FrameReport, badge: tuple[str, str] | None = None, mirrored=False
) -> np.ndarray:
    """The picture as the user sees it, with the box and a label (the report's own by default)."""
    box = mirror_box(report.box, image.shape[1]) if mirrored else report.box
    status, label = badge or (report.status, report.label)
    return annotate(image[:, :, :3], box, status, label)


def build_ui(service: FaceGuardService, redteam_engine=None):
    """Create the Blocks app. ``gradio`` is imported here so other modules do not need it."""
    import gradio as gr

    webcam = {"sources": ["webcam"], "streaming": True, "type": "numpy"}
    still = {"sources": ["upload", "clipboard"], "type": "numpy"}

    def header() -> str:
        return render.make_status_line(service.store, service.model, service.threshold)

    # ── Recognize ──────────────────────────────────────────────────────────────────────────

    def recognize_frame(image):
        if image is None:
            return None, ""
        report = service.process(_bgr(_unmirrored(image)))
        text = render.status_markdown(report, service.threshold)
        return _picture(image, report, mirrored=True), text

    def recognize_photo(image):
        if image is None:
            return None, "Choose a photo first."
        report = service.process(_bgr(image), live=False)
        text = render.status_markdown(report, service.threshold)
        return _picture(
            image, report
        ), text + "\n\n*A single photo: the liveness check was skipped.*"

    # ── Enroll ─────────────────────────────────────────────────────────────────────────────

    def enroll_start(name, _session):
        try:
            session = service.start_enrollment(name or "")
        except ServiceError as exc:
            return None, f"### {exc}"
        pending = " ".join(f"⬜ {pose}" for pose in session.poses)
        return session, f"### {instruction_for(session.remaining[0])}.\n\n{pending}"

    def _enroll(image, session, live):
        if session is None:
            # The camera keeps running after "Finish": leave the message alone, or the next frame
            # would wipe "Saved Ada" before anyone can read it.
            hint = gr.skip() if live else "Type a name and press **Start** first."
            return image, hint, session
        if image is None:
            return None, render.progress_markdown(None), session
        step = session.feed(_bgr(_unmirrored(image) if live else image), live=live)
        picture = _picture(image, step.report, render.enroll_badge(step), mirrored=live)
        return picture, render.progress_markdown(step, session.poses), session

    def enroll_frame(image, session):
        return _enroll(image, session, True)

    def enroll_photo(image, session):
        return _enroll(image, session, False)

    def enroll_finish(session):
        if session is None:
            return None, "Nothing to save: press **Start** first.", header()
        try:
            saved = session.finish()
        except ServiceError as exc:
            return session, f"### {exc}", header()
        return None, f"### Saved {session.name} ({', '.join(saved)}).", header()

    def enroll_cancel(_session):
        return None, "Cancelled. Nothing was saved."

    # ── People ─────────────────────────────────────────────────────────────────────────────

    def people_view():
        people = service.store.people()
        names = [p.name for p in people]
        return (
            render.people_rows(people, service.model),
            gr.Dropdown(choices=names, value=None),
            render.event_rows(service.store.recent_events(50)),
            header(),
            service.threshold,
        )

    def delete_person(name):
        if not name:
            return (*people_view(), "Choose a person to delete.")
        try:
            removed = service.delete_person(name)
        except StoreError as exc:
            return (*people_view(), str(exc))
        return (*people_view(), f"Deleted {name} and {removed} stored face(s).")

    def save_threshold(value):
        try:
            service.set_threshold(float(value))
        except ServiceError as exc:
            return (*people_view(), str(exc))
        return (*people_view(), f"Threshold for {service.model} set to {float(value):.2f}.")

    def reembed():
        done = service.reembed()
        if done:
            listing = ", ".join(f"{n} ({c})" for n, c in done.items())
            text = f"Enrolled again with {service.model}: {listing}."
        else:
            text = (
                f"Nothing to do: everyone with stored faces already has {service.model} templates."
            )
        return (*people_view(), text)

    def clear_log():
        service.store.clear_events()
        return (*people_view(), "Log cleared.")

    # ── Inspector ──────────────────────────────────────────────────────────────────────────

    def _inspect(report: FrameReport | None):
        if report is None:
            return [], None, "No frame yet."
        crop = None if report.crop is None else np.ascontiguousarray(report.crop[:, :, ::-1])
        return (
            render.stage_rows(report),
            crop,
            render.status_markdown(report, service.threshold),
        )

    def inspect_photo(image):
        if image is None:
            return _inspect(None)
        return _inspect(service.process(_bgr(image), live=False, log=False))

    def inspect_last():
        return _inspect(service.last_report)

    # ── Layout ─────────────────────────────────────────────────────────────────────────────

    with gr.Blocks(title=TITLE, analytics_enabled=False) as demo:
        gr.Markdown(f"# {TITLE}\n{INTRO}")
        status = gr.Markdown(header())
        with gr.Tabs():
            with gr.Tab("Recognize"):
                with gr.Row():
                    cam = gr.Image(label="Camera", **webcam)
                    out_img = gr.Image(label="Result", interactive=False)
                out_md = gr.Markdown()
                cam.stream(
                    recognize_frame, [cam], [out_img, out_md],
                    stream_every=0.3, time_limit=None, concurrency_limit=1, show_progress="hidden",
                )  # fmt: skip
                with gr.Accordion("Or check one photo", open=False):
                    photo = gr.Image(label="Photo", **still)
                    photo_btn = gr.Button("Recognize this photo")
                    photo_out = gr.Image(label="Result", interactive=False)
                    photo_md = gr.Markdown()
                    photo_btn.click(
                        recognize_photo, [photo], [photo_out, photo_md], api_name="recognize_photo"
                    )

            with gr.Tab("Enroll"):
                session = gr.State(None)
                with gr.Row():
                    name = gr.Textbox(label="Name", placeholder="Ada Lovelace", scale=3)
                    start = gr.Button("Start", variant="primary", scale=1)
                    finish = gr.Button("Finish and save", scale=1)
                    cancel = gr.Button("Cancel", scale=1)
                progress = gr.Markdown("Type a name and press **Start**.")
                with gr.Row():
                    ecam = gr.Image(label="Camera", **webcam)
                    eout = gr.Image(label="What the camera sees", interactive=False)
                ecam.stream(
                    enroll_frame, [ecam, session], [eout, progress, session],
                    stream_every=0.3, time_limit=None, concurrency_limit=1, show_progress="hidden",
                )  # fmt: skip
                with gr.Accordion("No camera? Add a photo of the pose shown", open=False):
                    ephoto = gr.Image(label="Photo", **still)
                    ephoto_btn = gr.Button("Use this photo")
                    ephoto_btn.click(
                        enroll_photo, [ephoto, session], [eout, progress, session],
                        api_name="enroll_photo",
                    )  # fmt: skip
                start.click(
                    enroll_start, [name, session], [session, progress], api_name="enroll_start"
                )
                finish.click(
                    enroll_finish, [session], [session, progress, status], api_name="enroll_finish"
                )
                cancel.click(enroll_cancel, [session], [session, progress])

            with gr.Tab("People") as people_tab:
                people_table = gr.Dataframe(
                    headers=["Name", "Faces (this model)", "Models", "Added"],
                    interactive=False,
                    label="Enrolled people",
                )
                with gr.Row():
                    who = gr.Dropdown(label="Person", choices=[], scale=3)
                    delete = gr.Button("Delete this person", variant="stop", scale=1)
                with gr.Row():
                    slider = gr.Slider(
                        -1.0, 1.0, value=service.threshold, step=0.01,
                        label="Match threshold (cosine score)", scale=3,
                    )  # fmt: skip
                    save = gr.Button("Save threshold", scale=1)
                    redo = gr.Button("Enrol everyone again with this model", scale=1)
                note = gr.Markdown()
                log = gr.Dataframe(
                    headers=["Time", "Kind", "Outcome", "Person", "Score", "Detail"],
                    interactive=False,
                    label="Recent events",
                )
                clear = gr.Button("Clear the log")
                view_outputs = [people_table, who, log, status, slider]
                people_tab.select(people_view, None, view_outputs)
                demo.load(people_view, None, view_outputs)
                delete.click(delete_person, [who], [*view_outputs, note], api_name="delete_person")
                save.click(
                    save_threshold, [slider], [*view_outputs, note], api_name="save_threshold"
                )
                redo.click(reembed, None, [*view_outputs, note], api_name="reembed")
                clear.click(clear_log, None, [*view_outputs, note])

            with gr.Tab("Inspector"):
                gr.Markdown(
                    "What each stage saw. Pick a photo, or look at the last frame from the camera."
                )
                with gr.Row():
                    ipic = gr.Image(label="Photo", **still)
                    icrop = gr.Image(label="The 112 x 112 face the model sees", interactive=False)
                with gr.Row():
                    ibtn = gr.Button("Inspect this photo")
                    ilast = gr.Button("Inspect the last camera frame")
                itable = gr.Dataframe(headers=["Stage", "ms", "Found"], interactive=False)
                imd = gr.Markdown()
                ibtn.click(inspect_photo, [ipic], [itable, icrop, imd], api_name="inspect_photo")
                ilast.click(inspect_last, None, [itable, icrop, imd], api_name="inspect_last")

            with gr.Tab("Red team"):
                from faceguard.app.redteam_tab import build_redteam_tab

                build_redteam_tab(gr, redteam_engine or _default_redteam_engine)

            with gr.Tab("Benchmarks") as bench_tab:
                bench_md = gr.Markdown(render.benchmark_markdown())
                bench_tab.select(lambda: render.benchmark_markdown(), None, bench_md)
    return demo
