"""The database of enrolled people, their face templates, and the log of what happened.

One SQLite file (default ``data/faceguard.db``; ``:memory:`` for tests). Four tables:

* ``people``     one row per enrolled name;
* ``templates``  one row per enrolled photo: the embedding that matching uses, the model that made
  it, which pose it shows, and the aligned 112 x 112 crop as PNG bytes. An embedding only means
  something for the model that made it, so the gallery is always asked for one model at a time.
  The crop is kept so the same people can be enrolled again with another model
  (:meth:`Store.crops`), without asking everyone to come back to the camera;
* ``events``     what was recognised, refused or enrolled, for the log shown in the app;
* ``settings``   small key/value pairs, such as the threshold chosen for a model.

Face images are personal data. The file stays on the machine, the ``data/`` folder is not
committed, and :meth:`Store.delete_person` removes a person's templates and crops with them.
"""

from __future__ import annotations

import functools
import sqlite3
import threading
import time
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

import numpy as np

SCHEMA_VERSION = 1

_SCHEMA = """
CREATE TABLE people (
    id INTEGER PRIMARY KEY,
    name TEXT NOT NULL UNIQUE COLLATE NOCASE,
    created REAL NOT NULL
);
CREATE TABLE templates (
    id INTEGER PRIMARY KEY,
    person_id INTEGER NOT NULL REFERENCES people(id) ON DELETE CASCADE,
    model TEXT NOT NULL,
    pose TEXT NOT NULL,
    embedding BLOB NOT NULL,
    crop BLOB NOT NULL,
    created REAL NOT NULL
);
CREATE INDEX templates_model ON templates(model);
CREATE TABLE events (
    id INTEGER PRIMARY KEY,
    time REAL NOT NULL,
    kind TEXT NOT NULL,
    person TEXT,
    score REAL,
    outcome TEXT NOT NULL,
    detail TEXT NOT NULL DEFAULT ''
);
CREATE TABLE settings (key TEXT PRIMARY KEY, value TEXT NOT NULL);
"""


def _locked(method):
    """Run a Store method with the store's lock held (the web server calls it from many threads)."""

    @functools.wraps(method)
    def wrapper(self, *args, **kwargs):
        with self._lock:
            return method(self, *args, **kwargs)

    return wrapper


class StoreError(RuntimeError):
    """A request the database cannot honour (unknown person, duplicate name, wrong shape)."""


@dataclass(frozen=True, slots=True)
class Person:
    name: str
    created: float
    templates: dict[str, int]  # model -> number of enrolled photos


@dataclass(frozen=True, slots=True)
class Gallery:
    """All templates of one model, ready for matching."""

    embeddings: np.ndarray  # (N, D) float32
    labels: list[str]  # person of each row
    poses: list[str]


@dataclass(frozen=True, slots=True)
class Event:
    time: float
    kind: str
    person: str | None
    score: float | None
    outcome: str
    detail: str


class Store:
    def __init__(self, path: str | Path = ":memory:") -> None:
        self.path = str(path)
        if self.path != ":memory:":
            Path(self.path).parent.mkdir(parents=True, exist_ok=True)
        # One connection shared by the web server's threads; `_locked` lets one thread in at a time.
        self._lock = threading.RLock()
        self._db = sqlite3.connect(self.path, check_same_thread=False)
        self._db.execute("PRAGMA foreign_keys = ON")
        version = self._db.execute("PRAGMA user_version").fetchone()[0]
        if version == 0:
            self._db.executescript(_SCHEMA)
            self._db.execute(f"PRAGMA user_version = {SCHEMA_VERSION}")
            self._db.commit()
        elif version != SCHEMA_VERSION:
            raise StoreError(
                f"{self.path} has database version {version}, this program expects {SCHEMA_VERSION}"
            )

    @_locked
    def close(self) -> None:
        self._db.close()

    def __enter__(self) -> Store:
        return self

    def __exit__(self, *exc) -> None:
        self.close()

    # ── people ─────────────────────────────────────────────────────────────────────────────

    @_locked
    def add_person(self, name: str) -> None:
        name = self._clean(name)
        try:
            with self._db:
                self._db.execute(
                    "INSERT INTO people (name, created) VALUES (?, ?)", (name, time.time())
                )
        except sqlite3.IntegrityError as exc:
            raise StoreError(f"{name!r} is already enrolled") from exc

    @_locked
    def has_person(self, name: str) -> bool:
        row = self._db.execute("SELECT 1 FROM people WHERE name = ?", (name.strip(),)).fetchone()
        return row is not None

    @_locked
    def delete_person(self, name: str) -> int:
        """Remove a person and all their templates. Returns how many templates went with them."""
        person_id = self._person_id(name)
        count = self._db.execute(
            "SELECT COUNT(*) FROM templates WHERE person_id = ?", (person_id,)
        ).fetchone()[0]
        with self._db:
            self._db.execute("DELETE FROM people WHERE id = ?", (person_id,))
        return int(count)

    @_locked
    def people(self) -> list[Person]:
        rows = self._db.execute(
            "SELECT p.name, p.created, t.model, COUNT(t.id) FROM people p "
            "LEFT JOIN templates t ON t.person_id = p.id GROUP BY p.id, t.model ORDER BY p.name"
        ).fetchall()
        people: dict[str, Person] = {}
        for name, created, model, count in rows:
            person = people.setdefault(name, Person(name, created, {}))
            if model is not None:
                person.templates[model] = count
        return list(people.values())

    # ── templates ──────────────────────────────────────────────────────────────────────────

    @_locked
    def add_template(
        self, name: str, model: str, pose: str, embedding: np.ndarray, crop_png: bytes
    ) -> None:
        vector = np.asarray(embedding, dtype=np.float32).reshape(-1)
        if vector.size == 0 or not np.isfinite(vector).all():
            raise StoreError("the embedding is empty or holds values that are not numbers")
        with self._db:
            self._db.execute(
                "INSERT INTO templates (person_id, model, pose, embedding, crop, created) "
                "VALUES (?, ?, ?, ?, ?, ?)",
                (self._person_id(name), model, pose, vector.tobytes(), crop_png, time.time()),
            )

    @_locked
    def replace_templates(
        self, name: str, model: str, items: Sequence[tuple[str, np.ndarray, bytes]]
    ) -> None:
        """Swap a person's templates for ``model`` for new ones (``pose, embedding, crop``)."""
        person_id = self._person_id(name)
        with self._db:
            self._db.execute(
                "DELETE FROM templates WHERE person_id = ? AND model = ?", (person_id, model)
            )
            for pose, embedding, crop in items:
                vector = np.asarray(embedding, dtype=np.float32).reshape(-1)
                self._db.execute(
                    "INSERT INTO templates (person_id, model, pose, embedding, crop, created) "
                    "VALUES (?, ?, ?, ?, ?, ?)",
                    (person_id, model, pose, vector.tobytes(), crop, time.time()),
                )

    @_locked
    def gallery(self, model: str) -> Gallery:
        rows = self._db.execute(
            "SELECT p.name, t.pose, t.embedding FROM templates t "
            "JOIN people p ON p.id = t.person_id WHERE t.model = ? ORDER BY t.id",
            (model,),
        ).fetchall()
        if not rows:
            return Gallery(np.zeros((0, 0), dtype=np.float32), [], [])
        sizes = {len(blob) for _, _, blob in rows}
        if len(sizes) != 1:
            raise StoreError(f"templates of model {model!r} have different lengths")
        matrix = np.stack([np.frombuffer(blob, dtype=np.float32) for _, _, blob in rows])
        return Gallery(matrix, [r[0] for r in rows], [r[1] for r in rows])

    @_locked
    def crops(self, name: str, model: str | None = None) -> list[tuple[str, bytes]]:
        """``(pose, PNG bytes)`` of the enrolled photos of a person, for one model or any."""
        person_id = self._person_id(name)
        query = "SELECT pose, crop FROM templates WHERE person_id = ?"
        args: list = [person_id]
        if model is not None:
            query += " AND model = ?"
            args.append(model)
        query += " ORDER BY id"
        return [(pose, crop) for pose, crop in self._db.execute(query, args).fetchall()]

    @_locked
    def poses(self, name: str, model: str) -> set[str]:
        person_id = self._person_id(name)
        rows = self._db.execute(
            "SELECT DISTINCT pose FROM templates WHERE person_id = ? AND model = ?",
            (person_id, model),
        ).fetchall()
        return {r[0] for r in rows}

    # ── events ─────────────────────────────────────────────────────────────────────────────

    @_locked
    def log_event(
        self,
        kind: str,
        outcome: str,
        person: str | None = None,
        score: float | None = None,
        detail: str = "",
    ) -> None:
        with self._db:
            self._db.execute(
                "INSERT INTO events (time, kind, person, score, outcome, detail) "
                "VALUES (?, ?, ?, ?, ?, ?)",
                (time.time(), kind, person, score, outcome, detail),
            )

    @_locked
    def recent_events(self, limit: int = 50) -> list[Event]:
        rows = self._db.execute(
            "SELECT time, kind, person, score, outcome, detail FROM events "
            "ORDER BY id DESC LIMIT ?",
            (limit,),
        ).fetchall()
        return [Event(*row) for row in rows]

    @_locked
    def clear_events(self) -> None:
        with self._db:
            self._db.execute("DELETE FROM events")

    # ── settings ───────────────────────────────────────────────────────────────────────────

    @_locked
    def get_setting(self, key: str, default: str | None = None) -> str | None:
        row = self._db.execute("SELECT value FROM settings WHERE key = ?", (key,)).fetchone()
        return row[0] if row else default

    @_locked
    def set_setting(self, key: str, value: str) -> None:
        with self._db:
            self._db.execute(
                "INSERT INTO settings (key, value) VALUES (?, ?) "
                "ON CONFLICT(key) DO UPDATE SET value = excluded.value",
                (key, value),
            )

    # ── helpers ────────────────────────────────────────────────────────────────────────────

    @staticmethod
    def _clean(name: str) -> str:
        name = " ".join(name.split())
        if not name:
            raise StoreError("a name cannot be empty")
        if len(name) > 64:
            raise StoreError("a name can have at most 64 characters")
        return name

    @_locked
    def _person_id(self, name: str) -> int:
        row = self._db.execute("SELECT id FROM people WHERE name = ?", (name.strip(),)).fetchone()
        if row is None:
            raise StoreError(f"{name!r} is not enrolled")
        return int(row[0])
