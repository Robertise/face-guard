"""The web interface, driven through its own API with stand-in pipeline stages.

A real server is started on localhost, and ``gradio_client`` plays the browser: it enrols a
person from a photo, recognises them, inspects a photo, changes the threshold and deletes the
person, the same buttons a user would press.
"""

from __future__ import annotations

import os

import numpy as np
import pytest

os.environ.setdefault("GRADIO_ANALYTICS_ENABLED", "False")
gradio = pytest.importorskip("gradio")
gradio_client = pytest.importorskip("gradio_client")
PIL = pytest.importorskip("PIL")

from test_app_service import ADA, BOB, face, make_service  # noqa: E402

from faceguard.app.draw import ORANGE  # noqa: E402
from faceguard.app.ui import build_ui  # noqa: E402


@pytest.fixture(scope="module")
def client(tmp_path_factory):
    service, *_ = make_service()
    demo = build_ui(service)
    _, url, _ = demo.queue().launch(
        server_name="127.0.0.1", prevent_thread_lock=True, quiet=True, show_error=True
    )
    yield gradio_client.Client(url, verbose=False), service, tmp_path_factory.mktemp("pics")
    demo.close()


def photo(folder, name, colour, seed=0):
    from PIL import Image

    path = folder / f"{name}.png"
    Image.fromarray(face(colour, seed)[:, :, ::-1]).save(path)  # the test face is BGR
    return gradio_client.handle_file(str(path))


def test_enrol_recognise_inspect_and_delete_through_the_buttons(client):
    api, service, pics = client
    # The session object is a hidden State, so the client only gets the visible outputs back.
    started = api.predict("Ada", api_name="/enroll_start")
    assert "straight at the camera" in started and "⬜ front" in started

    _, progress = api.predict(photo(pics, "ada1", ADA), api_name="/enroll_photo")
    assert "✅ front" in progress and "Finish" in progress
    progress, header = api.predict(api_name="/enroll_finish")
    assert "Saved Ada" in progress and "1 of 1 people" in header

    _, text = api.predict(photo(pics, "ada2", ADA, seed=3), api_name="/recognize_photo")
    assert "Hello, Ada." in text and "liveness check was skipped" in text
    _, text = api.predict(photo(pics, "bob", BOB), api_name="/recognize_photo")
    assert "Not recognised" in text

    table, crop, markdown = api.predict(photo(pics, "ada3", ADA), api_name="/inspect_photo")
    stages = [row[0] for row in table["data"]]
    assert stages == ["frontend", "headpose", "recognition"] and crop is not None
    assert "Hello, Ada." in markdown

    assert service.threshold == pytest.approx(0.9999)
    outputs = api.predict(0.5, api_name="/save_threshold")
    assert "set to 0.50" in outputs[-1] and service.threshold == 0.5
    outputs = api.predict("Ada", api_name="/delete_person")
    assert "Deleted Ada" in outputs[-1] and service.store.people() == []


def test_the_enrol_buttons_say_what_to_do_when_pressed_out_of_order(client):
    api, *_ = client
    assert "Start" in api.predict(photo(client[2], "x", ADA), api_name="/enroll_photo")[1]
    assert "Nothing to save" in api.predict(api_name="/enroll_finish")[0]
    assert "name" in api.predict("   ", api_name="/enroll_start")


def camera_handler(service, name):
    """The function behind a camera stream; the API client cannot play a stream."""
    demo = build_ui(service)
    return next(f.fn for f in demo.fns.values() if f.name == name)


def test_camera_frames_are_unmirrored_before_the_pipeline_sees_them(monkeypatch):
    service, *_ = make_service()
    # What the browser sends: the mirrored view. Its left half is red, so in the room red is on
    # the right.
    sent = np.zeros((112, 112, 3), np.uint8)
    sent[:, :56, 0] = 200
    sent[:, 56:, 2] = 200
    seen = []
    process = service.process
    monkeypatch.setattr(service, "process", lambda im, **kw: seen.append(im) or process(im, **kw))

    shown, _ = camera_handler(service, "recognize_frame")(sent)
    assert seen[-1][0, -1].tolist() == [0, 0, 200]  # BGR red, now on the right
    # The user still sees the mirrored picture, with the box moved to match: x 10 becomes 42.
    assert shown[-1, 0].tolist() == [200, 0, 0] and shown[-1, -1].tolist() == [0, 0, 200]
    assert shown[40, 42].tolist() == list(ORANGE) and shown[40, 10].tolist() == [200, 0, 0]

    camera_handler(service, "recognize_photo")(sent)
    assert seen[-1][0, 0].tolist() == [0, 0, 200]  # an uploaded photo is used as it is


def test_the_running_camera_does_not_wipe_the_saved_message():
    service, *_ = make_service()
    feed, finish = (camera_handler(service, n) for n in ("enroll_frame", "enroll_finish"))
    session = service.start_enrollment("Ada")
    picture = face(ADA)[:, :, ::-1]
    _, progress, session = feed(picture, session)
    assert "✅ front" in progress
    session, saved, _ = finish(session)
    assert "Saved Ada" in saved and session is None
    _, update, _ = feed(picture, session)  # the camera is still on
    assert update == gradio.skip()
