"""Download the public AdaptiveHAR team archive and optionally install its data."""
from __future__ import annotations

import argparse
from contextlib import closing
import hashlib
import json
from pathlib import Path, PurePosixPath
import shutil
import time
from urllib.request import Request, urlopen
from zipfile import ZipFile

ROOT = Path(__file__).resolve().parents[1]
RELEASES = "https://github.com/ZipperLy/Adaptive_HAR_DSAA5020/releases/download"
MANIFEST = ROOT / "release" / "team-manifest.json"
CHUNK = 1024 * 1024


def digest(stream, size=None):
    h = hashlib.sha256()
    while size is None or size > 0:
        data = stream.read(CHUNK if size is None else min(CHUNK, size))
        if not data:
            break
        h.update(data)
        if size is not None:
            size -= len(data)
    return h.hexdigest()


def matches(path, expected):
    if not path.is_file() or path.stat().st_size != expected["size"]:
        return False
    with path.open("rb") as src:
        return digest(src) == expected["sha256"]


def receive(out, info, url, local):
    """Append one verified part. A retry rewrites only the incomplete part."""
    start = out.tell()
    attempts = 1 if local else 4
    for attempt in range(attempts):
        out.seek(start)
        out.truncate()
        try:
            if local:
                stream = (local / info["name"]).open("rb")
            else:
                stream = urlopen(Request(url, headers={"User-Agent": "AdaptiveHAR-data"}), timeout=150)
            h = hashlib.sha256()
            with closing(stream):
                while buf := stream.read(CHUNK):
                    if out.tell() + len(buf) > start + info["size"]:
                        raise OSError("Unexpected part size")
                    h.update(buf)
                    out.write(buf)
            if out.tell() != start + info["size"] or h.hexdigest() != info["sha256"]:
                raise OSError("Part length or SHA-256 mismatch")
            return
        except OSError:
            if attempt + 1 == attempts:
                raise
            time.sleep(2 ** attempt)


def assemble(manifest, target, local):
    target.parent.mkdir(parents=True, exist_ok=True)
    if target.exists():
        if not matches(target, manifest["archive"]):
            raise SystemExit(f"Different archive already exists at {target}. Choose --output or move it first.")
        return
    partial = target.with_name(target.name + ".partial")
    tag = manifest["tag"]
    with partial.open("r+b" if partial.exists() else "x+b") as out:
        for i, part in enumerate(manifest["parts"], 1):
            start = out.tell()
            if digest(out, part["size"]) != part["sha256"]:
                out.seek(start)
                receive(out, part, f"{RELEASES}/{tag}/{part['name']}", local)
            print(f"Verified {i}/{len(manifest['parts'])}  {part['name']}", flush=True)
        out.truncate()
    if not matches(partial, manifest["archive"]):
        raise SystemExit("Full archive verification failed")
    partial.rename(target)


def destinations(archive):
    root = "AdaptiveHAR_Team/02_Project/"
    mappings = {
        "data/processed/v1_official/": ROOT / "data/processed/v1_official",
        "exports/AdaptiveHAR_Features_v2_dev/": ROOT / "exports/AdaptiveHAR_Features_v2_dev",
        "Experiment/PAMAP2_Dataset/": ROOT / "Experiment/Dataset/pamap2+physical+activity+monitoring/PAMAP2_Dataset/PAMAP2_Dataset",
    }
    for info in archive.infolist():
        for folder, dest in mappings.items():
            prefix = root + folder
            if info.is_dir() or not info.filename.startswith(prefix):
                continue
            relative = PurePosixPath(info.filename[len(prefix):])
            path = dest.joinpath(*relative.parts)
            if not path.resolve().is_relative_to(dest.resolve()) or not dest.resolve().is_relative_to(ROOT):
                raise ValueError("Unsafe data path")
            yield info, path


def install(target):
    with ZipFile(target) as archive:
        listing = archive.read("AdaptiveHAR_Team/SHA256SUMS.txt").decode("utf-8")
        checksums = {"AdaptiveHAR_Team/" + n: h for h, n in
                     (line.split("  ", 1) for line in listing.splitlines())}
        pending = []
        for item, dest in destinations(archive):
            if dest.exists():
                expected = {"sha256": checksums[item.filename], "size": item.file_size}
                if not matches(dest, expected):
                    raise SystemExit(f"Refusing to overwrite different local data: {dest}")
            else:
                pending.append((item, dest))
        for item, dest in pending:
            dest.parent.mkdir(exist_ok=True, parents=True)
            part = dest.with_name(dest.name + ".partial")
            with archive.open(item) as src, part.open("wb") as out:
                shutil.copyfileobj(src, out, CHUNK)
            if not matches(part, {"size": item.file_size, "sha256": checksums[item.filename]}):
                raise SystemExit(f"Invalid file: {dest}")
            part.rename(dest)
        print(f"Installed {len(pending)} new files. Run python -B check_dev.py to check the development inputs.")


def main():
    manifest = json.loads(MANIFEST.read_text(encoding="utf-8"))
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--install", action="store_true", help="Also unpack the data into this checkout")
    parser.add_argument("--parts-dir", type=Path, help="Use previously downloaded .001 through .024 files")
    parser.add_argument("--output", type=Path, default=ROOT / "exports" / "github" / manifest["archive"]["name"])
    args = parser.parse_args()
    assemble(manifest, args.output, args.parts_dir)
    print(f"Archive verified: {args.output}")
    if args.install:
        install(args.output)


if __name__ == "__main__":
    main()
