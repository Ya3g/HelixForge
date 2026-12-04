"""Atomic artifact writes and content hashes."""

import hashlib
import json
import os
import shutil
import uuid
from pathlib import Path


def command_environment(overrides: dict[str, str]) -> dict[str, str]:
    environment = os.environ.copy()
    for name, value in overrides.items():
        environment[name] = os.environ[value[4:]] if value.startswith("env:") else value
    return environment


def executable_path(
    command: str, cwd: str | Path | None, environment: dict[str, str]
) -> str | None:
    if os.path.dirname(command):
        path = Path(command)
        if not path.is_absolute():
            if cwd is None:
                return None
            path = Path(cwd) / path
        found = shutil.which(str(path))
        return str(Path(found).resolve()) if found else None
    for directory in os.get_exec_path(environment):
        path = Path(directory)
        if not path.is_absolute():
            if cwd is None:
                return None
            path = Path(cwd) / path
        found = shutil.which(command, path=str(path))
        if found:
            return str(Path(found).resolve())
    return None


def write_json(path: Path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + "." + uuid.uuid4().hex + ".tmp")
    with temporary.open("w") as stream:
        json.dump(value, stream, indent=2, allow_nan=False)
        stream.flush()
        os.fsync(stream.fileno())
    temporary.replace(path)


def read_json(path: Path):
    return json.loads(path.read_text())


def file_hash(path: Path) -> str:
    hasher = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            hasher.update(chunk)
    return hasher.hexdigest()


def process_identity(pid: int) -> str | None:
    try:
        import psutil

        process = psutil.Process(pid)
        if process.status() == psutil.STATUS_ZOMBIE:
            return None
        return f"{pid}:{process.create_time():.6f}"
    except ImportError:
        return None
    except Exception as error:
        try:
            import psutil

            if isinstance(error, psutil.Error):
                return None
        except ImportError:
            pass
        if isinstance(error, (OSError, ValueError)):
            return None
        raise
        return None
