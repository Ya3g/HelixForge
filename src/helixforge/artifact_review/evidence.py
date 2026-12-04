"""Snapshot supplied material and verify its documentary provenance."""

import hashlib
import json
import os
import re
import stat
import tempfile
from contextlib import contextmanager
from pathlib import Path, PurePosixPath
from uuid import uuid4

SHA256 = re.compile(r"[0-9a-f]{64}")
INDEX_LIMIT = 4 * 1024 * 1024
ATTACHMENT_LIMIT = 32 * 1024 * 1024
SNAPSHOT_LIMIT = 128 * 1024 * 1024


def _text(value, limit):
    return (
        isinstance(value, str)
        and 0 < len(value) <= limit
        and bool(value.strip())
        and value.isprintable()
    )


def _fields(pairs):
    result = {}
    for key, value in pairs:
        if key in result:
            raise ValueError("duplicate_json_key")
        result[key] = value
    return result


def _json(data):
    return json.loads(data.decode("utf-8-sig"), object_pairs_hook=_fields)


def _parts(name):
    if not _text(name, 512) or "\\" in name or ":" in name:
        raise ValueError("invalid_relative_path")
    path = PurePosixPath(name)
    if path.is_absolute() or not path.parts or ".." in path.parts or path.as_posix() != name:
        raise ValueError("invalid_relative_path")
    return path.parts


@contextmanager
def _secure_file(root, parts):
    # The trusted store is deployment-owned. On POSIX, open every child relative
    # to the already-open parent so a concurrent symlink replacement cannot escape.
    if os.name == "posix":
        directory_flags = os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW
        folder = os.open(root, directory_flags)
        try:
            for part in parts[:-1]:
                child = os.open(part, directory_flags, dir_fd=folder)
                os.close(folder)
                folder = child
            fd = os.open(parts[-1], os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK, dir_fd=folder)
            with os.fdopen(fd, "rb") as source:
                yield source
        finally:
            os.close(folder)
    else:
        path = root
        for part in ("", *parts):
            path = path / part
            if path.is_symlink() or getattr(path, "is_junction", lambda: False)():
                raise ValueError("linked_evidence_path")
        if not path.resolve(strict=True).is_relative_to(root.resolve(strict=True)):
            raise ValueError("invalid_relative_path")
        with path.open("rb") as source:
            yield source


def _read(root, parts, limit):
    with _secure_file(root, parts) as stream:
        original = os.fstat(stream.fileno())
        if not stat.S_ISREG(original.st_mode) or original.st_size <= 0:
            raise ValueError("empty_or_nonregular_file")
        if original.st_size > limit:
            raise ValueError("evidence_size_limit")
        raw = stream.read(limit + 1)
        after = os.fstat(stream.fileno())
        if (
            after.st_mtime_ns != original.st_mtime_ns
            or len(raw) != original.st_size
            or len(raw) > limit
        ):
            raise ValueError("file_changed_during_read")
        return raw


def _candidates(raw, target, legacy_digest=None):
    index = _json(raw)
    if (
        not isinstance(index, dict)
        or type(index.get("schema_version")) is not int
        or index["schema_version"] != 1
    ):
        raise ValueError("invalid_inventory_version")
    field, expected = (
        ("target_sha256", legacy_digest) if legacy_digest else ("target_sequence_sha256", target)
    )
    if index.get(field) != expected or index.get("target_sequence_sha256", target) != target:
        raise ValueError("inventory_target_mismatch")
    rows = index.get("candidates")
    if not isinstance(rows, list) or len(rows) > 4096:
        raise ValueError("invalid_candidates_list")
    seen = set()
    for row in rows:
        if not isinstance(row, dict) or not _text(row.get("candidate_id"), 128):
            raise ValueError("invalid_candidate_id")
        key = row["candidate_id"].strip().casefold()
        if key in seen:
            raise ValueError("duplicate_candidate_id")
        if row.get("target_sequence_sha256", target) != target:
            raise ValueError("candidate_target_mismatch")
        seen.add(key)
    return rows


def _attachment(store, target, spec, row, legacy, remaining):
    if not isinstance(spec, dict) or not _text(spec.get("kind"), 64):
        raise ValueError("invalid_attachment")
    kind = spec["kind"]
    parts = _parts(spec.get("path"))
    claim = spec.get("sha256")
    if (claim is not None or not legacy) and (
        not isinstance(claim, str) or not SHA256.fullmatch(claim.lower())
    ):
        raise ValueError("missing_or_invalid_file_digest")
    limit = min(
        ATTACHMENT_LIMIT, remaining[0], INDEX_LIMIT if kind == "job_receipt" else ATTACHMENT_LIMIT
    )
    raw = _read(store, parts if legacy else (target, *parts), limit)
    remaining[0] -= len(raw)
    digest = hashlib.sha256(raw).hexdigest()
    if claim is not None and digest != claim.lower():
        raise ValueError("file_digest_mismatch")
    if kind == "job_receipt":
        receipt = _json(raw)
        expected = {
            "candidate_id": row["candidate_id"],
            "job_id": row["job_id"],
            "target_sequence_sha256": target,
        }
        if (
            not row["job_id"]
            or not isinstance(receipt, dict)
            or any(receipt.get(key) != value for key, value in expected.items())
        ):
            raise ValueError("job_receipt_identity_mismatch")
    suffix = Path(parts[-1]).suffix
    if not re.fullmatch(r"\.[a-zA-Z0-9]{1,10}", suffix):
        suffix = ".bin"
    return (
        {
            "kind": kind,
            "source_path": spec["path"],
            "sha256": digest,
            "digest_verified": claim is not None,
            "bytes": len(raw),
        },
        raw,
        suffix,
    )


def _archive_row(store, target, entry, folder, archive_name, index, remaining, legacy):
    issues = []
    row = {
        "candidate_id": entry["candidate_id"],
        "source": None,
        "job_id": None,
        "target_sequence_sha256": target,
        "issues": issues,
        "evidence": [],
    }
    for key in ("source", "job_id"):
        if _text(entry.get(key), 512):
            row[key] = entry[key]
        else:
            issues.append(f"missing_or_invalid_{key}")
    items = entry.get("evidence", [])
    if not isinstance(items, list) or len(items) > 32:
        issues.append("invalid_evidence_list")
        items = []
    seen = set()
    kinds = set()
    for number, spec in enumerate(items, 1):
        dest = folder / f"record-{index:04d}" / f"attachment-{number:02d}"
        try:
            if isinstance(spec, dict) and isinstance(spec.get("path"), str):
                if spec["path"] in seen:
                    raise ValueError("duplicate_evidence_path")
                seen.add(spec["path"])
            info, raw, suffix = _attachment(store, target, spec, row, legacy, remaining)
        except FileNotFoundError:
            issues.append(f"attachment_{number}:file_missing")
        except OSError:
            issues.append(f"attachment_{number}:file_inaccessible")
        except (ValueError, RecursionError) as exc:
            reason = (
                "invalid_document_json"
                if isinstance(exc, (UnicodeError, json.JSONDecodeError, RecursionError))
                else str(exc)
            )
            issues.append(f"attachment_{number}:{reason}")
        else:
            if info["digest_verified"]:
                kinds.add(info["kind"])
            else:
                issues.append(f"attachment_{number}:no_declared_digest")
            file = dest.with_suffix(suffix)
            file.parent.mkdir(parents=True, exist_ok=True)
            file.write_bytes(raw)
            info["archive_path"] = archive_name + "/" + file.relative_to(folder).as_posix()
            row["evidence"].append(info)
    for kind in ("candidate_file", "job_receipt"):
        if kind not in kinds:
            issues.append(f"missing_verified_{kind}")
    row["evidence_state"] = "incomplete" if issues else "complete"
    return row


def load_materials(
    store: Path, target_sha256: str, out: Path, *, legacy_file_sha256: str | None = None
) -> dict:
    """Find an optional inventory indexed by the SHA-256 of normalized target residues.

    Each evidence.archive_path and inventory_file is relative to out. Complete
    refers only to traceable files and matching metadata in an archived receipt.
    Per-candidate gaps are recorded on that row. Invalid inventory identity or
    duplicate candidate IDs invalidate the entire inventory before files are copied.
    """
    if not isinstance(target_sha256, str) or not SHA256.fullmatch(target_sha256):
        raise ValueError("invalid_normalized_target_digest")
    if legacy_file_sha256 is not None and (
        not isinstance(legacy_file_sha256, str) or not SHA256.fullmatch(legacy_file_sha256)
    ):
        raise ValueError("invalid_legacy_file_digest")
    store, out = Path(store), Path(out)
    result = {
        "inventory_state": "missing",
        "source_scope": "team_existing_documentary_evidence",
        "target_sequence_sha256": target_sha256,
        "records": [],
        "issues": [],
        "inventory_sha256": None,
        "inventory_file": None,
        "inventory_format": None,
    }
    legacy = False
    try:
        try:
            raw = _read(store, (target_sha256, "inventory.json"), INDEX_LIMIT)
            result["inventory_format"] = "normalized_sequence"
        except FileNotFoundError:
            if legacy_file_sha256 is None:
                return result
            raw = _read(store, (legacy_file_sha256 + ".json",), INDEX_LIMIT)
            legacy = True
            result["inventory_format"] = "legacy_file"
        result["inventory_sha256"] = hashlib.sha256(raw).hexdigest()
        entries = _candidates(raw, target_sha256, legacy_file_sha256 if legacy else None)
    except FileNotFoundError:
        return result
    except (ValueError, OSError, RecursionError) as exc:
        reason = (
            "inventory_unreadable"
            if isinstance(exc, OSError)
            else "invalid_inventory_json"
            if isinstance(exc, (UnicodeError, json.JSONDecodeError, RecursionError))
            else str(exc)
        )
        result.update(inventory_state="invalid", issues=[reason])
        return result
    out.mkdir(parents=True, exist_ok=True)
    archive_name = "archive-" + uuid4().hex
    with tempfile.TemporaryDirectory(dir=out, prefix=".evidence-") as temp:
        folder = Path(temp) / "snapshot"
        folder.mkdir()
        (folder / "inventory.json").write_bytes(raw)
        remaining = [SNAPSHOT_LIMIT]
        rows = [
            _archive_row(store, target_sha256, entry, folder, archive_name, i, remaining, legacy)
            for i, entry in enumerate(entries, 1)
        ]
        folder.rename(out / archive_name)
    result.update(
        inventory_state="present", inventory_file=archive_name + "/inventory.json", records=rows
    )
    return result
