"""A single-model SQLite registry for opaque artifacts and alias history."""

import argparse
from contextlib import closing
import hashlib
import json
from pathlib import Path
import re
import sqlite3
from tempfile import mkdtemp


def new_output_dir(path: Path | None, prefix: str) -> Path:
    if path is not None:
        path = path.resolve()
        path.mkdir(parents=True, exist_ok=False)
        return path
    base = Path(__file__).resolve().parent / "outputs"
    base.mkdir(exist_ok=True)
    return Path(mkdtemp(prefix=f"{prefix}-", dir=base))


class IntegrityError(ValueError):
    """The stored artifact differs from its recorded digest."""


class AliasConflict(ValueError):
    """The alias changed since the caller last observed it."""


class LocalRegistry:
    """Versions and alias events are append-only through this API."""

    def __init__(self, database: Path):
        self.database = database
        with closing(self._connect()) as connection, connection:
            connection.executescript("""
                CREATE TABLE IF NOT EXISTS versions (
                    version INTEGER PRIMARY KEY,
                    artifact BLOB NOT NULL,
                    sha256 TEXT NOT NULL,
                    metadata TEXT NOT NULL
                );
                CREATE TABLE IF NOT EXISTS alias_events (
                    event_id INTEGER PRIMARY KEY,
                    alias TEXT NOT NULL,
                    previous_version INTEGER REFERENCES versions(version),
                    version INTEGER NOT NULL REFERENCES versions(version)
                );
                CREATE INDEX IF NOT EXISTS alias_event_history
                ON alias_events(alias, event_id);
            """)

    def _connect(self) -> sqlite3.Connection:
        connection = sqlite3.connect(self.database)
        connection.execute("PRAGMA foreign_keys = ON")
        return connection

    def register(self, artifact: bytes, metadata: dict) -> int:
        if not isinstance(artifact, bytes) or not artifact:
            raise ValueError("artifact must be nonempty bytes")
        if not isinstance(metadata, dict):
            raise ValueError("metadata must be a JSON object")
        serialized = json.dumps(metadata, sort_keys=True, allow_nan=False)
        digest = hashlib.sha256(artifact).hexdigest()
        with closing(self._connect()) as connection, connection:
            cursor = connection.execute(
                "INSERT INTO versions(artifact, sha256, metadata) VALUES (?, ?, ?)",
                (artifact, digest, serialized),
            )
            return cursor.lastrowid

    @staticmethod
    def _validate_version(version: int) -> None:
        if type(version) is not int or not 1 <= version < 2**63:
            raise ValueError("version must be a positive SQLite integer")

    @staticmethod
    def _validate_alias(alias: str) -> None:
        if not isinstance(alias, str) or not re.fullmatch(r"[a-z][a-z0-9_-]{0,63}", alias):
            raise ValueError("alias must start with a lowercase letter and use up to 64 safe characters")

    @staticmethod
    def _read_version(connection: sqlite3.Connection, version: int) -> tuple[bytes, dict]:
        row = connection.execute(
            "SELECT artifact, sha256, metadata FROM versions WHERE version = ?", (version,)
        ).fetchone()
        if row is None:
            raise KeyError(f"unknown version {version}")
        artifact, digest, metadata = row
        if hashlib.sha256(artifact).hexdigest() != digest:
            raise IntegrityError(f"artifact digest mismatch for version {version}")
        return artifact, json.loads(metadata)

    def load(self, version: int) -> tuple[bytes, dict]:
        self._validate_version(version)
        with closing(self._connect()) as connection:
            return self._read_version(connection, version)

    @staticmethod
    def _current_version(connection: sqlite3.Connection, alias: str) -> int | None:
        row = connection.execute(
            "SELECT version FROM alias_events WHERE alias = ? ORDER BY event_id DESC LIMIT 1",
            (alias,),
        ).fetchone()
        return row[0] if row is not None else None

    def resolve(self, alias: str) -> int:
        self._validate_alias(alias)
        with closing(self._connect()) as connection:
            version = self._current_version(connection, alias)
        if version is None:
            raise KeyError(f"unknown alias {alias!r}")
        return version

    def set_alias(self, alias: str, version: int, *, expected_version: int | None) -> None:
        self._validate_alias(alias)
        self._validate_version(version)
        if expected_version is not None:
            self._validate_version(expected_version)
        with closing(self._connect()) as connection, connection:
            # Lock before comparing and verifying so another writer cannot slip between the steps.
            connection.execute("BEGIN IMMEDIATE")
            previous = self._current_version(connection, alias)
            if previous != expected_version:
                raise AliasConflict(f"{alias!r} expected {expected_version}, found {previous}")
            self._read_version(connection, version)
            if previous != version:
                connection.execute(
                    "INSERT INTO alias_events(alias, previous_version, version) VALUES (?, ?, ?)",
                    (alias, previous, version),
                )

    def history(self, alias: str) -> list[tuple[int | None, int]]:
        self._validate_alias(alias)
        with closing(self._connect()) as connection:
            return connection.execute(
                "SELECT previous_version, version FROM alias_events WHERE alias = ? ORDER BY event_id",
                (alias,),
            ).fetchall()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, help="New directory. Default: topic outputs/")
    output = new_output_dir(parser.parse_args().output_dir, "sqlite")
    registry = LocalRegistry(output / "registry.db")
    first = registry.register(b"mock model v1", {"kind": "mock", "recipe": "A"})
    second = registry.register(b"mock model v2", {"kind": "mock", "recipe": "B"})
    registry.set_alias("champion", first, expected_version=None)
    registry.set_alias("champion", second, expected_version=first)
    registry.set_alias("champion", first, expected_version=second)

    report = {
        "alias": "champion",
        "transitions": registry.history("champion"),
        "resolved_version": registry.resolve("champion"),
        "restored_metadata": registry.load(first)[1],
    }
    (output / "report.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(f"Output: {output}")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
