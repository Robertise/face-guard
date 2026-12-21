"""The SQLite store: people, templates per model, galleries, crops, events and settings."""

from __future__ import annotations

import numpy as np
import pytest

from faceguard.store import SCHEMA_VERSION, Store, StoreError


def vec(*values) -> np.ndarray:
    return np.array(values, dtype=np.float32)


@pytest.fixture
def store():
    with Store() as s:
        yield s


def test_add_list_and_duplicate_names_are_rejected_case_insensitively(store):
    store.add_person("  Ada   Lovelace ")
    assert [p.name for p in store.people()] == ["Ada Lovelace"]
    with pytest.raises(StoreError, match="already enrolled"):
        store.add_person("ada lovelace")
    assert store.has_person("ada lovelace") and not store.has_person("Bob")


@pytest.mark.parametrize("name", ["", "   ", "x" * 65])
def test_bad_names_are_rejected(store, name):
    with pytest.raises(StoreError):
        store.add_person(name)


def test_templates_are_kept_per_model_and_counted(store):
    store.add_person("Ada")
    store.add_template("Ada", "r1", "front", vec(1, 0), b"png1")
    store.add_template("Ada", "r1", "left", vec(0.9, 0.1), b"png2")
    store.add_template("Ada", "p1", "front", vec(0, 1, 0), b"png3")
    (person,) = store.people()
    assert person.templates == {"p1": 1, "r1": 2}
    assert store.poses("Ada", "r1") == {"front", "left"}
    assert store.poses("Ada", "r2") == set()


def test_gallery_returns_one_models_embeddings_in_order(store):
    store.add_person("Ada")
    store.add_person("Bob")
    store.add_template("Ada", "r1", "front", vec(1, 0), b"a")
    store.add_template("Bob", "r1", "front", vec(0, 1), b"b")
    store.add_template("Bob", "p1", "front", vec(0, 0, 1), b"c")
    gallery = store.gallery("r1")
    assert gallery.labels == ["Ada", "Bob"] and gallery.poses == ["front", "front"]
    assert gallery.embeddings.shape == (2, 2) and gallery.embeddings.dtype == np.float32
    assert np.array_equal(gallery.embeddings, [[1, 0], [0, 1]])
    empty = store.gallery("r2")
    assert empty.embeddings.size == 0 and empty.labels == []


def test_embedding_round_trips_exactly(store):
    store.add_person("Ada")
    original = np.random.default_rng(0).normal(size=512).astype(np.float32)
    store.add_template("Ada", "r2", "front", original, b"x")
    assert np.array_equal(store.gallery("r2").embeddings[0], original)


def test_bad_embeddings_and_unknown_people_are_refused(store):
    store.add_person("Ada")
    for bad in (np.array([]), np.array([1.0, np.nan])):
        with pytest.raises(StoreError, match="embedding"):
            store.add_template("Ada", "r1", "front", bad, b"x")
    with pytest.raises(StoreError, match="not enrolled"):
        store.add_template("Nobody", "r1", "front", vec(1), b"x")


def test_delete_removes_templates_and_crops_too(store):
    store.add_person("Ada")
    store.add_person("Bob")
    store.add_template("Ada", "r1", "front", vec(1, 0), b"a")
    store.add_template("Ada", "r1", "left", vec(1, 0), b"a2")
    store.add_template("Bob", "r1", "front", vec(0, 1), b"b")
    assert store.delete_person("ada") == 2
    assert [p.name for p in store.people()] == ["Bob"]
    assert store.gallery("r1").labels == ["Bob"]
    with pytest.raises(StoreError):
        store.crops("Ada")
    with pytest.raises(StoreError, match="not enrolled"):
        store.delete_person("Ada")


def test_crops_can_be_listed_for_re_enrolment_with_another_model(store):
    store.add_person("Ada")
    store.add_template("Ada", "r1", "front", vec(1, 0), b"front-png")
    store.add_template("Ada", "p1", "left", vec(0, 1), b"left-png")
    assert store.crops("Ada") == [("front", b"front-png"), ("left", b"left-png")]
    assert store.crops("Ada", "p1") == [("left", b"left-png")]


def test_replace_templates_swaps_only_that_model(store):
    store.add_person("Ada")
    store.add_template("Ada", "r1", "front", vec(1, 0), b"a")
    store.add_template("Ada", "p1", "front", vec(0, 1), b"a")
    store.replace_templates(
        "Ada", "r1", [("front", vec(0.5, 0.5), b"n1"), ("up", vec(1, 1), b"n2")]
    )
    assert store.gallery("r1").poses == ["front", "up"]
    assert store.gallery("p1").labels == ["Ada"]
    store.replace_templates("Ada", "r1", [])
    assert store.gallery("r1").labels == []


def test_events_come_back_newest_first_and_can_be_cleared(store):
    store.log_event("recognize", "accepted", "Ada", 0.71, "front")
    store.log_event("recognize", "rejected", None, 0.12)
    events = store.recent_events(10)
    assert [e.outcome for e in events] == ["rejected", "accepted"]
    assert events[1].person == "Ada" and events[1].score == pytest.approx(0.71)
    assert len(store.recent_events(1)) == 1
    store.clear_events()
    assert store.recent_events() == []


def test_settings_are_stored_and_overwritten(store):
    assert store.get_setting("threshold:r1") is None
    assert store.get_setting("threshold:r1", "0.3") == "0.3"
    store.set_setting("threshold:r1", "0.4")
    store.set_setting("threshold:r1", "0.5")
    assert store.get_setting("threshold:r1") == "0.5"


def test_a_database_file_persists_and_a_wrong_version_is_refused(tmp_path):
    path = tmp_path / "sub" / "faces.db"
    with Store(path) as s:
        s.add_person("Ada")
    with Store(path) as s:
        assert [p.name for p in s.people()] == ["Ada"]
    import sqlite3

    db = sqlite3.connect(path)
    db.execute(f"PRAGMA user_version = {SCHEMA_VERSION + 1}")
    db.commit()
    db.close()
    with pytest.raises(StoreError, match="database version"):
        Store(path)


def test_one_store_can_be_used_from_several_threads(tmp_path):
    """The web server calls the store from worker threads, not the thread that opened it."""
    import threading

    store = Store(tmp_path / "t.db")
    errors: list[Exception] = []

    def work(i: int) -> None:
        try:
            for j in range(20):
                store.add_person(f"p{i}-{j}")
                store.log_event("test", "ok", f"p{i}-{j}")
                store.people()
        except Exception as exc:  # noqa: BLE001
            errors.append(exc)

    threads = [threading.Thread(target=work, args=(i,)) for i in range(4)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    assert errors == []
    assert len(store.people()) == 80
    store.close()
