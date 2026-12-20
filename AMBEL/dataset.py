"""Read precomputed BCU records from each application's data directory."""

import json
import os
from pathlib import Path

import config as C
from storage import digest, read

NETWORK = "network-associated"
COMPONENT = "component-associated"
STATIC = "statically-supported"
SIDECARS = {"summary.json", "status.json", "config.json", "metadata.json"}


def app_folders(root):
    labels = [root / name for name in ("benign", "malware") if (root / name).is_dir()]
    if not labels:
        raise ValueError(f"Expected benign/ or malware/ under {root}")

    def fail(error):
        raise error

    folders = {"result_n", "result_c", *C.STATIC_DIRS}
    for label in labels:
        for folder, children, files in os.walk(label, onerror=fail):
            app = Path(folder)
            children[:] = sorted(d for d in children if not d.startswith(".")
                                 and d != "__MACOSX" and d not in folders)
            if any((app / "data" / name).is_dir() for name in folders):
                children.clear()
                yield app
            elif any((app / name).is_dir() for name in folders) or any(
                    f.lower().endswith(".apk") and not f.startswith(".") for f in files):
                raise ValueError(f"Missing stored BCUs under {app / 'data'}")


def record_files(folder):
    if not folder.is_dir():
        return
    files = sorted(p for p in folder.rglob("*") if p.is_file()
                   and p.suffix.lower() in (".json", ".jsonl")
                   and not any(x.startswith(".") or x == "__MACOSX"
                               for x in p.relative_to(folder).parts))
    primary = {p.parent for p in files if p.name == "final_dataset.json"}
    for path in files:
        if path.parent in primary and path.name != "final_dataset.json":
            continue
        if path.name not in SIDECARS:
            yield path


def records(path):
    if path.suffix.lower() == ".jsonl":
        with path.open(encoding="utf-8-sig") as stream:
            for i, line in enumerate(stream):
                if line.strip():
                    yield i, json.loads(line)
    else:
        value = read(path)
        yield from enumerate(value if isinstance(value, list) else [value])


def read_folder(folder, kind):
    for path in record_files(folder):
        try:
            found = False
            for index, record in records(path):
                if not isinstance(record, dict) or not (
                        "source_info_sequence" in record or {"scope", "atoms"} <= record.keys()):
                    if path.name == "final_dataset.json" or path.suffix.lower() == ".jsonl" or (
                            isinstance(record, dict) and any(k in record for k in
                            ("bcu_id", "event_id", "scope", "atoms", "requests", "component_class"))):
                        raise ValueError(f"Expected a precomputed BCU at record {index}")
                    continue
                if record.get("bcu_type", kind) != kind:
                    raise ValueError(f"BCU type conflicts with directory at record {index}")
                found = True
                yield path, index, record
            if not found and path.name == "final_dataset.json":
                raise ValueError("Empty BCU file")
        except (ValueError, OSError) as exc:
            raise ValueError(f"Cannot read {path}: {exc}") from exc


def app_records(data):
    for kind, names in ((NETWORK, ("result_n",)), (COMPONENT, ("result_c",)), (STATIC, C.STATIC_DIRS)):
        for name in names:
            found = False
            for path, index, record in read_folder(data / name, kind):
                found = True
                yield kind, path, index, record
            if found:
                break


def applications(root):
    """Use BCU metadata or the local app folder as an opaque grouping key."""
    root = Path(root).resolve()
    seen_apps = set()
    for app in app_folders(root):
        records = {}
        source_ids, hashes = set(), set()
        for kind, path, index, record in app_records(app / "data"):
            if record.get("app_id"):
                source_ids.add(str(record["app_id"]))
            apk = record.get("apk") or {}
            sha = record.get("apk_sha256") or (apk.get("sha256") if isinstance(apk, dict) else None)
            if sha:
                hashes.add(str(sha).lower())
            if len(source_ids) > 1 or len(hashes) > 1:
                raise ValueError(f"Mixed applications in {app}: check {path}")
            original = record.get("bcu_id") or record.get("event_id")
            origin = dict(file=path.relative_to(root).as_posix(), record=index,
                          source_bcu_id=original, source_app_id=record.get("app_id"))
            identifier = digest([kind, original or digest(record)])
            if identifier in records:
                _, previous, origins = records[identifier]
                if previous != record:
                    raise ValueError(f"Different records share an ID in {path}")
                origins.append(origin)
            else:
                records[identifier] = kind, record, [origin]
        if not records:
            raise ValueError(f"No precomputed BCU records in {app / 'data'}")
        identities = {("id", x) for x in source_ids} | {("sha", x) for x in hashes}
        if seen_apps & identities:
            raise ValueError(f"Application appears in multiple directories. Keep all BCUs together: {app}")
        seen_apps.update(identities)
        key = sorted(identities) or [("folder", app.relative_to(root).as_posix())]
        yield "APP-" + digest(key)[:24], records
