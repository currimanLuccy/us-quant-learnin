"""Google Drive primary storage & synchronization layer for Paper_Portfolio_America.

All project files (Parquet market/macro/factor caches, portfolios.yaml, reviews,
notebooks, figures, and source modules) reside in the connected Google Drive folder:
    Paper_Portfolio_America (ID: 1U8g7g5bMp_wpNWjXQ6w8M-0SOEQu3UKx)

Supported execution environments:
1. Google Colab (Drive mounted at /content/drive/MyDrive/Paper_Portfolio_America):
   Reads and writes files directly on the mounted Drive filesystem.
2. Cloud Linux Workspace (with `gdrive` CLI on PATH):
   Fetches files on demand from Google Drive via `gdrive readonly download` (staging
   Parquet caches in /tmp/Paper_Portfolio_America) and pushes updates back via
   `gdrive mutate update` / `gdrive mutate upload`.
"""

from __future__ import annotations

import json
import os
import re
import shutil
import subprocess
from pathlib import Path

DRIVE_ROOT_ID = os.getenv("US_QUANT_DRIVE_FOLDER_ID", "1U8g7g5bMp_wpNWjXQ6w8M-0SOEQu3UKx")
PROJECT_ROOT = Path(__file__).resolve().parent.parent
MANIFEST_PATH = PROJECT_ROOT / ".drive_manifest.json"
STAGE_ROOT = Path(os.getenv("US_QUANT_STAGE_DIR", "/tmp/Paper_Portfolio_America"))
COLAB_MOUNT_PATH = Path(os.getenv("US_QUANT_COLAB_ROOT", "/content/drive/MyDrive/Paper_Portfolio_America"))

FOLDER_MIME = "application/vnd.google-apps.folder"
COLAB_MIME = "application/vnd.google.colaboratory"

_ID_RE = re.compile(r"\(ID:\s*([A-Za-z0-9_-]+)\)")


def _gdrive_bin() -> str:
    found = shutil.which("gdrive") or "/opt/antigravity/bin/gdrive"
    if not Path(found).exists():
        raise FileNotFoundError("gdrive CLI not found on PATH or /opt/antigravity/bin/gdrive.")
    return found


def _has_gdrive_cli() -> bool:
    return bool(shutil.which("gdrive") or Path("/opt/antigravity/bin/gdrive").exists())


def is_colab_mounted() -> bool:
    """Return True if Google Drive is mounted directly on the local filesystem (e.g., Colab)."""
    return COLAB_MOUNT_PATH.is_dir()


def _run_gdrive(args: list[str]) -> str:
    cmd = [_gdrive_bin(), *args]
    proc = subprocess.run(cmd, capture_output=True, text=True, check=False)
    if proc.returncode != 0:
        raise RuntimeError(f"gdrive command failed ({' '.join(args)}): {proc.stderr.strip() or proc.stdout.strip()}")
    return proc.stdout.strip()


def load_manifest() -> dict[str, dict[str, str]]:
    """Load local path -> Drive metadata cache ({'folders': {...}, 'files': {...}})."""
    if MANIFEST_PATH.exists():
        try:
            data = json.loads(MANIFEST_PATH.read_text(encoding="utf-8"))
            if "folders" in data and "files" in data:
                return data
        except Exception:  # noqa: BLE001
            pass
    return {"root_id": DRIVE_ROOT_ID, "folders": {"": DRIVE_ROOT_ID}, "files": {}}


def save_manifest(manifest: dict[str, dict[str, str]]) -> None:
    manifest["root_id"] = DRIVE_ROOT_ID
    MANIFEST_PATH.write_text(json.dumps(manifest, indent=2, ensure_ascii=False, sort_keys=True), encoding="utf-8")


def _list_drive_children(folder_id: str) -> list[dict[str, str]]:
    out = _run_gdrive(["readonly", "ls", folder_id, "--json"])
    return json.loads(out) if out else []


def ensure_drive_folder(rel_dir: str, manifest: dict | None = None) -> str:
    """Resolve or create nested folder path under Paper_Portfolio_America on Drive."""
    clean_dir = rel_dir.strip("/").replace("\\", "/")
    if not clean_dir or clean_dir == ".":
        return DRIVE_ROOT_ID

    own_manifest = manifest is None
    if manifest is None:
        manifest = load_manifest()

    if clean_dir in manifest["folders"]:
        return manifest["folders"][clean_dir]

    parts = clean_dir.split("/")
    parent_id = DRIVE_ROOT_ID
    cur_rel = ""
    for part in parts:
        cur_rel = f"{cur_rel}/{part}".lstrip("/")
        if cur_rel in manifest["folders"]:
            parent_id = manifest["folders"][cur_rel]
            continue

        children = _list_drive_children(parent_id)
        match = next((c for c in children if c.get("name") == part and c.get("mimeType") == FOLDER_MIME), None)
        if match:
            folder_id = match["id"]
        else:
            out = _run_gdrive(["mutate", "mkdir", part, "--parent", parent_id])
            m = _ID_RE.search(out)
            if not m:
                raise RuntimeError(f"Could not parse folder ID from gdrive mkdir output: {out}")
            folder_id = m.group(1)

        manifest["folders"][cur_rel] = folder_id
        parent_id = folder_id

    if own_manifest:
        save_manifest(manifest)
    return parent_id


def resolve_drive_file_id(rel_path: str, manifest: dict | None = None, refresh_listing: bool = False) -> str | None:
    """Find the Drive file ID for a relative path inside Paper_Portfolio_America."""
    clean_rel = rel_path.strip("/").replace("\\", "/")
    own_manifest = manifest is None
    if manifest is None:
        manifest = load_manifest()

    if not refresh_listing and clean_rel in manifest["files"]:
        return manifest["files"][clean_rel]["id"]

    p = Path(clean_rel)
    parent_rel = "" if str(p.parent) == "." else str(p.parent)

    # Walk parent folders read-only without creating missing folders
    parent_id = DRIVE_ROOT_ID
    if parent_rel:
        cur_rel = ""
        for part in parent_rel.split("/"):
            cur_rel = f"{cur_rel}/{part}".lstrip("/")
            if not refresh_listing and cur_rel in manifest["folders"]:
                parent_id = manifest["folders"][cur_rel]
            else:
                children = _list_drive_children(parent_id)
                match_dir = next((c for c in children if c.get("name") == part and c.get("mimeType") == FOLDER_MIME), None)
                if not match_dir:
                    return None
                parent_id = match_dir["id"]
                manifest["folders"][cur_rel] = parent_id

    children = _list_drive_children(parent_id)
    for item in children:
        if item.get("mimeType") != FOLDER_MIME:
            item_rel = f"{parent_rel}/{item['name']}".lstrip("/")
            manifest["files"][item_rel] = {
                "id": item["id"],
                "modifiedTime": item.get("modifiedTime", ""),
                "mimeType": item.get("mimeType", ""),
            }

    if own_manifest:
        save_manifest(manifest)
    entry = manifest["files"].get(clean_rel)
    return entry["id"] if entry else None


def fetch_from_drive(
    rel_path: str,
    dest_path: Path | None = None,
    force: bool = False,
) -> Path | None:
    """Fetch a file from Google Drive Paper_Portfolio_America to local destination/stage.

    Returns the local Path if available (either on mounted Colab Drive or downloaded via
    `gdrive readonly download`), or None if the file does not yet exist on Drive.
    """
    clean_rel = rel_path.strip("/").replace("\\", "/")

    if is_colab_mounted():
        colab_file = COLAB_MOUNT_PATH / clean_rel
        return colab_file if colab_file.exists() else None

    target = Path(dest_path) if dest_path is not None else (STAGE_ROOT / clean_rel)
    if target.exists() and not force:
        return target
    if not _has_gdrive_cli():
        return None

    manifest = load_manifest()
    file_id = resolve_drive_file_id(clean_rel, manifest=manifest, refresh_listing=force)
    if file_id is None and not force:
        # Try refreshing parent listing once in case file was added externally on Drive
        file_id = resolve_drive_file_id(clean_rel, manifest=manifest, refresh_listing=True)
    if file_id is None:
        return None

    target.parent.mkdir(parents=True, exist_ok=True)
    _run_gdrive(["readonly", "download", file_id, "--out", str(target)])
    save_manifest(manifest)
    return target


def push_to_drive(local_path: Path, rel_path: str, manifest: dict | None = None) -> str:
    """Upload or update a local file into Google Drive Paper_Portfolio_America/<rel_path>."""
    clean_rel = rel_path.strip("/").replace("\\", "/")
    src = Path(local_path)
    if not src.exists():
        raise FileNotFoundError(f"Local file does not exist: {src}")

    if is_colab_mounted():
        colab_dest = COLAB_MOUNT_PATH / clean_rel
        colab_dest.parent.mkdir(parents=True, exist_ok=True)
        if src.resolve() != colab_dest.resolve():
            shutil.copy2(src, colab_dest)
        return str(colab_dest)

    if not _has_gdrive_cli():
        return str(src)

    own_manifest = manifest is None
    if manifest is None:
        manifest = load_manifest()

    p = Path(clean_rel)
    parent_rel = "" if str(p.parent) == "." else str(p.parent)
    parent_id = ensure_drive_folder(parent_rel, manifest=manifest)

    existing_id = resolve_drive_file_id(clean_rel, manifest=manifest, refresh_listing=False)
    extra_flags: list[str] = []
    if src.suffix.lower() == ".ipynb":
        extra_flags = ["--mime-type", COLAB_MIME]

    if existing_id:
        _run_gdrive(["mutate", "update", existing_id, str(src), *extra_flags])
        file_id = existing_id
    else:
        out = _run_gdrive(["mutate", "upload", str(src), "--parent", parent_id, *extra_flags])
        m = _ID_RE.search(out)
        if not m:
            raise RuntimeError(f"Could not parse file ID from gdrive upload output: {out}")
        file_id = m.group(1)

    manifest["files"][clean_rel] = {
        "id": file_id,
        "mimeType": COLAB_MIME if src.suffix.lower() == ".ipynb" else "",
    }
    if own_manifest:
        save_manifest(manifest)
    return file_id


def load_yaml_from_drive(rel_path: str = "portfolios.yaml", force: bool = True) -> dict:
    """Fetch latest YAML config from Google Drive (syncing local mirror) and parse it."""
    import yaml

    local_mirror = PROJECT_ROOT / rel_path
    fetched = fetch_from_drive(rel_path, dest_path=local_mirror, force=force)
    target = fetched or local_mirror
    with target.open("r", encoding="utf-8") as fh:
        return yaml.safe_load(fh)


def save_yaml_to_drive(data: dict, rel_path: str = "portfolios.yaml") -> str:
    """Write YAML config locally and immediately push update to Google Drive."""
    import yaml

    local_mirror = PROJECT_ROOT / rel_path
    local_mirror.parent.mkdir(parents=True, exist_ok=True)
    with local_mirror.open("w", encoding="utf-8") as fh:
        yaml.safe_dump(data, fh, allow_unicode=True, sort_keys=False)
    return push_to_drive(local_mirror, rel_path)


def save_text_to_drive(content: str, rel_path: str, append: bool = False) -> str:
    """Write or append text (e.g., reviews/*.md) synced with Google Drive."""
    local_mirror = PROJECT_ROOT / rel_path
    local_mirror.parent.mkdir(parents=True, exist_ok=True)
    if append:
        fetch_from_drive(rel_path, dest_path=local_mirror, force=True)
        with local_mirror.open("a", encoding="utf-8") as fh:
            fh.write(content)
    else:
        local_mirror.write_text(content, encoding="utf-8")
    return push_to_drive(local_mirror, rel_path)


if __name__ == "__main__":
    import sys

    action = sys.argv[1] if len(sys.argv) > 1 else "status"
    if action == "status":
        out_tree = _run_gdrive(["readonly", "tree", DRIVE_ROOT_ID])
        print(out_tree)
    elif action == "pull":
        mf = load_manifest()
        tree_items = _list_drive_children(DRIVE_ROOT_ID)
        print(f"Top-level items in Paper_Portfolio_America ({DRIVE_ROOT_ID}): {len(tree_items)}")
        for it in tree_items:
            print(f" - {it['name']} ({it['id']})")
    else:
        print("Usage: python -m src.drive_store [status|pull]")
