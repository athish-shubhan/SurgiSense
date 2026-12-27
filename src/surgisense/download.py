"""Download the public SurgVU tool clips. Does not fetch the 344 GB video set."""

from __future__ import annotations

import hashlib
import urllib.request
import zipfile
from pathlib import Path

URL = "https://storage.googleapis.com/isi-surgvu/cat1_test_set_public.zip"
SHA256 = "43dcaa4fdf6ca691a04cc4742fafece53a133ca4ce6b56601fb69da53d55ec77"


def fetch(url: str, dest: Path, sha256: str) -> None:
    """Download to a temporary name and keep the file only if it is complete and the expected one."""
    if dest.exists():
        print(f"exists {dest}")
        return
    dest.parent.mkdir(parents=True, exist_ok=True)
    part = dest.with_name(dest.name + ".part")
    print(f"downloading {url}")
    urllib.request.urlretrieve(url, part)
    with part.open("rb") as f:
        found = hashlib.file_digest(f, "sha256").hexdigest()
    if found != sha256:
        part.unlink()
        raise SystemExit(f"{url} is not the file these results were made from: SHA-256 {found}, expected {sha256}")
    part.replace(dest)


def main() -> None:
    import argparse

    p = argparse.ArgumentParser(description="Download the public SurgVU tool clips (about 172 MB)")
    p.add_argument("--raw", default="data/raw")
    raw = Path(p.parse_args().raw)
    archive = raw / "cat1_test_set_public.zip"
    fetch(URL, archive, SHA256)
    clips = raw / "cat1"
    if not (clips / "1_fps1.mp4").exists():
        print("extracting tool clips")
        with zipfile.ZipFile(archive) as zf:
            zf.extractall(clips)
    print("ready", clips)


if __name__ == "__main__":
    main()
