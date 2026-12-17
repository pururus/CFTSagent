"""Pinned full ToolBench mirror when the official Drive archive is inaccessible.

This is a third-party 2023-08-15 snapshot. No COLT/retrieval-only subsets are used.
"""
from __future__ import annotations

import json
import os
from pathlib import Path
import subprocess

from .corpus import DataError, _atomic_json, _checksum

REPOSITORY = "Adorg/ToolBench"
REVISION = "0c25df5e6937aae854c2cc1bb203297600afce8b"


def fetch(raw: Path) -> dict:
    from huggingface_hub import hf_hub_download
    snapshot = raw / "git-full"
    environment = {**os.environ, "GIT_TERMINAL_PROMPT": "0", "GIT_LFS_SKIP_SMUDGE": "1"}
    if not (snapshot / ".git").exists():
        subprocess.run(["git", "clone", "--depth=1", "--no-checkout",
                        f"https://huggingface.co/datasets/{REPOSITORY}", str(snapshot)],
                       env=environment, check=True)
    for command in (["sparse-checkout", "init", "--cone"],
                    ["sparse-checkout", "set", "toolenv/tools"],
                    ["checkout", "--detach", REVISION]):
        subprocess.run(["git", "-C", str(snapshot), *command], env=environment, check=True)
    files = []
    for group in ("G1", "G2", "G3"):
        name = f"instruction/{group}_query.json"
        cached = Path(hf_hub_download(REPOSITORY, name, repo_type="dataset", revision=REVISION,
                                     endpoint="https://huggingface.co", cache_dir=str(raw / "hf-cache")))
        destination = snapshot / name
        destination.parent.mkdir(exist_ok=True)
        if not destination.exists():
            destination.symlink_to(os.path.relpath(cached, destination.parent))
        files.append(destination)
    catalog = sorted((snapshot / "toolenv" / "tools").glob("*/*.json"))
    if not catalog or any(not path.is_file() for path in files):
        raise DataError("Pinned ToolBench mirror lacks full instructions/catalog")
    materialized = {}
    for path in catalog:
        with path.open("rb") as stream:
            prefix = stream.read(256)
        if prefix.startswith(b"version https://git-lfs.github.com/spec/v1\n"):
            name = str(path.relative_to(snapshot))
            expected = prefix.decode().split("oid sha256:", 1)[1].splitlines()[0]
            cached = Path(hf_hub_download(
                REPOSITORY, name, repo_type="dataset", revision=REVISION,
                endpoint="https://huggingface.co", cache_dir=str(raw / "hf-cache")))
            if _checksum(cached)["sha256"] != expected:
                raise DataError(f"Pinned Git LFS payload checksum mismatch: {name}")
            materialized[name] = os.path.relpath(cached, raw)
    checksums = {}
    for path in files + catalog:
        name = path.relative_to(snapshot).as_posix()
        checksums[name] = _checksum(raw / materialized[name] if name in materialized else path)
    metadata = {"repository": REPOSITORY, "revision": REVISION, "snapshot": snapshot.relative_to(raw).as_posix(),
                "source_url": f"https://huggingface.co/datasets/{REPOSITORY}/tree/{REVISION}",
                "catalog_service_files": len(catalog), "materialized_paths": materialized, "files": checksums}
    _atomic_json(raw / "mirror_metadata.json", metadata)
    return metadata


def load(raw: Path):
    metadata = json.loads((raw / "mirror_metadata.json").read_text())
    if metadata["repository"] != REPOSITORY or metadata["revision"] != REVISION:
        raise DataError("ToolBench mirror revision differs from pinned protocol")
    snapshot = raw / metadata["snapshot"]
    for name, record in metadata["files"].items():
        path = raw / metadata["materialized_paths"][name] if name in metadata["materialized_paths"] else snapshot / name
        if _checksum(path)["sha256"] != record["sha256"]:
            raise DataError(f"ToolBench mirror checksum mismatch: {name}")
    groups = {group: json.loads((snapshot / "instruction" / f"{group}_query.json").read_bytes())
              for group in ("G1", "G2", "G3")}
    catalog = []
    for name in sorted(metadata["files"]):
        if not name.startswith("toolenv/tools/"):
            continue
        path = raw / metadata["materialized_paths"][name] if name in metadata["materialized_paths"] else snapshot / name
        tool = json.loads(path.read_bytes())
        for api in tool["api_list"]:
            endpoint = {"category_name": Path(name).parent.name, "tool_name": tool["tool_name"],
                        "api_name": api.get("name", api.get("api_name")),
                        "api_description": api.get("description", api.get("api_description", "")),
                        "tool_description": tool.get("tool_description", "")}
            endpoint.update({key: value for key, value in api.items()
                             if key not in {"name", "api_name", "description", "api_description"}})
            if endpoint["api_name"] is None:
                raise DataError(f"Mirror endpoint without name: {name}")
            catalog.append(endpoint)
    return groups, catalog, metadata
