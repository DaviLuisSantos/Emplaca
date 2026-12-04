"""Collect real plate images from folders and (nested) zip files into one clean, uniformly named folder.

    python -m placa_train.ingest D:/capturas.zip D:/mais_capturas --out data/real

What it does
  * walks the given zips and folders recursively, including zips inside zips (to ``--max-depth``), in sorted order,
    so the numbering is reproducible;
  * keeps image files only (jpg/jpeg/jfif/png/bmp/webp/tif/tiff/gif) and ignores archive junk (__MACOSX, Thumbs.db...);
  * normalizes each image: applies the EXIF orientation, converts to 8-bit RGB (transparency over white) and writes a PNG
    (``--format jpg``: JPEG; ``--format auto``: JPEGs that need no change are copied byte for byte, the rest become PNG).
    It never resizes or crops: the original resolution is information the models need;
  * drops byte-identical duplicates;
  * renames to ``img_000001.png``... and writes ``manifest.csv`` (new name, size, hash, and where it came from) and
    ``rejected.csv`` (what was skipped and why).

Archives are read in memory and never extracted to disk, so a hostile file name inside a zip cannot write outside ``--out``.

The images are personal data (plate + time + place under the LGPD): keep the output out of git (``data/`` is ignored) and do
not share it. The original file names often contain the plate; use ``--hide-origin`` to keep them out of the manifest.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import io
import os
import tempfile
import zipfile
from collections import deque
from collections.abc import Iterator
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from PIL import Image, ImageOps, UnidentifiedImageError

IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".jfif", ".png", ".bmp", ".webp", ".tif", ".tiff", ".gif"}
JUNK_PARTS = {"__macosx", ".ds_store", "thumbs.db", "desktop.ini"}
MAX_MEMBER_BYTES = 256 * 1024 * 1024  # a single image or nested zip larger than this is rejected (zip-bomb guard)
SPOOL_BYTES = 64 * 1024 * 1024  # nested zips up to this size stay in memory, larger ones go to a temp file

MANIFEST_COLUMNS = ["image_path", "width", "height", "sha256", "original_format", "original_bytes", "source", "inner_path"]


@dataclass(frozen=True)
class Item:
    source: str  # the archive chain, e.g. "capturas.zip!dia1.zip"; the folder name for loose files
    inner_path: str
    data: bytes


@dataclass(frozen=True)
class Rejected:
    source: str
    inner_path: str
    reason: str


def _fix_zip_name(info: zipfile.ZipInfo) -> str:
    """zipfile decodes names without the UTF-8 flag as cp437; many Windows/Brazilian tools wrote cp1252/UTF-8 instead."""
    name = info.filename
    if info.flag_bits & 0x800:
        return name
    raw = name.encode("cp437", errors="ignore")
    for encoding in ("utf-8", "cp1252"):
        try:
            return raw.decode(encoding)
        except UnicodeDecodeError:
            continue
    return name


def _is_junk(name: str) -> bool:
    return any(part.lower() in JUNK_PARTS for part in name.replace("\\", "/").split("/"))


def _is_image_name(name: str) -> bool:
    return Path(name).suffix.lower() in IMAGE_EXTENSIONS


def _walk_zip(archive: zipfile.ZipFile, chain: str, depth: int, max_depth: int, rejected: list[Rejected]) -> Iterator[Item]:
    members = sorted(((_fix_zip_name(i), i) for i in archive.infolist() if not i.is_dir()), key=lambda t: t[0])
    for name, info in members:
        if _is_junk(name):
            continue
        suffix = Path(name).suffix.lower()
        if suffix == ".zip":
            if depth >= max_depth:
                rejected.append(Rejected(chain, name, f"zip nested deeper than --max-depth {max_depth}"))
            elif info.file_size > MAX_MEMBER_BYTES:
                rejected.append(Rejected(chain, name, "nested zip too large"))
            else:
                try:
                    with archive.open(info) as inner, tempfile.SpooledTemporaryFile(max_size=SPOOL_BYTES) as spool:
                        spool.write(inner.read())
                        spool.seek(0)
                        yield from _walk_zip(zipfile.ZipFile(spool), f"{chain}!{name}", depth + 1, max_depth, rejected)
                except (zipfile.BadZipFile, RuntimeError, NotImplementedError, EOFError) as e:
                    rejected.append(Rejected(chain, name, f"cannot read nested zip: {e}"))
        elif suffix in IMAGE_EXTENSIONS:
            if info.file_size > MAX_MEMBER_BYTES:
                rejected.append(Rejected(chain, name, "image too large"))
                continue
            try:
                yield Item(chain, name, archive.read(info))
            except (zipfile.BadZipFile, RuntimeError, NotImplementedError, EOFError) as e:  # RuntimeError: password required
                rejected.append(Rejected(chain, name, f"cannot read: {e}"))


def iter_items(sources: list[Path], max_depth: int, rejected: list[Rejected]) -> Iterator[Item]:
    """Every image under ``sources`` (zips and folders, nested), in a deterministic order."""
    for source in sources:
        if source.is_dir():
            files = sorted(p for p in source.rglob("*") if p.is_file())
            root = source
        elif source.is_file():
            files, root = [source], source.parent
        else:
            rejected.append(Rejected(str(source), "", "not found"))
            continue

        for path in files:
            rel = path.relative_to(root).as_posix()
            if _is_junk(rel):
                continue
            suffix = path.suffix.lower()
            if suffix == ".zip":
                try:
                    with zipfile.ZipFile(path) as archive:
                        yield from _walk_zip(archive, path.name, 0, max_depth, rejected)
                except (zipfile.BadZipFile, OSError) as e:
                    rejected.append(Rejected(path.name, "", f"cannot open zip: {e}"))
            elif suffix in IMAGE_EXTENSIONS:
                if path.stat().st_size > MAX_MEMBER_BYTES:
                    rejected.append(Rejected(str(root), rel, "image too large"))
                    continue
                yield Item(str(root.name or root), rel, path.read_bytes())


def normalize(data: bytes) -> tuple[Image.Image, str]:
    """Decodes ``data`` into an upright 8-bit RGB image. Returns it with the original format name (e.g. "JPEG")."""
    image, fmt, _ = _normalize(data)
    return image, fmt


def _normalize(data: bytes) -> tuple[Image.Image, str, bool]:
    """Like :func:`normalize`, plus whether the original bytes already are the normalized image: a baseline-compatible JPEG
    that is RGB or gray and needs no rotation can be copied as is, with no re-encoding loss. In that case the returned image is
    the decoded original (RGB or gray), good for its size but not converted."""
    with Image.open(io.BytesIO(data)) as opened:
        fmt = opened.format or "?"
        opened.load()  # first frame only for animated files
        rotated = opened.getexif().get(0x0112, 1) not in (0, 1)
        passthrough = fmt == "JPEG" and not rotated and opened.mode in ("RGB", "L")
        if passthrough:
            return opened.copy(), fmt, True  # the bytes are kept as they are; the decode above proved they are readable
        image = ImageOps.exif_transpose(opened)

    if image.mode in ("I;16", "I;16L", "I;16B", "I"):  # 16-bit grayscale: scale the used range to 8 bits
        array = np.asarray(image, dtype=np.float64)
        top = array.max()
        image = Image.fromarray((array / (top if top > 255 else 255.0) * 255).clip(0, 255).astype(np.uint8), "L")
    elif image.mode == "F":
        array = np.asarray(image, dtype=np.float64)
        span = array.max() - array.min()
        image = Image.fromarray(((array - array.min()) / (span if span else 1.0) * 255).astype(np.uint8), "L")

    if image.mode in ("RGBA", "LA", "PA") or (image.mode == "P" and "transparency" in image.info):
        rgba = image.convert("RGBA")
        canvas = Image.new("RGB", rgba.size, (255, 255, 255))
        canvas.paste(rgba, mask=rgba.getchannel("A"))
        return canvas, fmt, False
    return image.convert("RGB"), fmt, False


def ingest(sources: list[Path], out: Path, fmt: str = "png", quality: int = 95, max_depth: int = 5, min_side: int = 8,
           prefix: str = "img", hide_origin: bool = False, dry_run: bool = False, progress_every: int = 500,
           workers: int | None = None) -> dict[str, int]:
    """Runs the whole collection. Returns counts: seen, written, duplicates, rejected."""
    if fmt not in ("png", "jpg", "auto"):
        raise ValueError("fmt must be 'png', 'jpg' or 'auto'")
    workers = workers or min(8, os.cpu_count() or 1)
    rejected: list[Rejected] = []
    seen_hashes: set[str] = set()
    counts = {"seen": 0, "written": 0, "duplicates": 0, "rejected": 0}
    rows: list[list] = []

    if not dry_run:
        (out / "images").mkdir(parents=True, exist_ok=True)

    def prepare(item: Item):
        digest = hashlib.sha256(item.data).hexdigest()
        try:
            return item, digest, _normalize(item.data), None
        except (UnidentifiedImageError, OSError, ValueError, Image.DecompressionBombError) as e:
            return item, digest, None, e

    def consume(result) -> None:
        item, digest, decoded, error = result
        counts["seen"] += 1
        if digest in seen_hashes:
            counts["duplicates"] += 1
            return
        if error is not None:
            rejected.append(Rejected(item.source, item.inner_path, f"not a readable image: {error}"))
            return
        image, original_format, passthrough = decoded
        if min(image.size) < min_side:
            rejected.append(Rejected(item.source, item.inner_path, f"smaller than {min_side}px on one side: {image.size}"))
            return

        seen_hashes.add(digest)
        counts["written"] += 1
        keep_bytes = fmt == "auto" and passthrough  # a clean JPEG is copied untouched
        extension = "jpg" if fmt == "jpg" or keep_bytes else "png"
        name = f"{prefix}_{counts['written']:06d}.{extension}"
        if not dry_run:
            if keep_bytes:
                (out / "images" / name).write_bytes(item.data)
            elif extension == "png":
                image.save(out / "images" / name, format="PNG", compress_level=3)
            else:
                image.save(out / "images" / name, format="JPEG", quality=quality, subsampling=0)
        rows.append([f"images/{name}", image.width, image.height, digest, original_format, len(item.data),
                     "" if hide_origin else item.source, "" if hide_origin else item.inner_path])
        if progress_every and counts["written"] % progress_every == 0:
            print(f"{counts['written']} images written...", flush=True)

    # Decoding is the slow part and Pillow releases the GIL, so decode on threads, but consume the results strictly in order:
    # numbering, duplicate detection (first copy wins) and the manifest stay deterministic. The window bounds memory.
    window: deque = deque()
    with ThreadPoolExecutor(max_workers=workers) as pool:
        for item in iter_items(sources, max_depth, rejected):
            window.append(pool.submit(prepare, item))
            if len(window) >= workers * 4:
                consume(window.popleft().result())
        while window:
            consume(window.popleft().result())

    counts["rejected"] = len(rejected)
    if not dry_run:
        with (out / "manifest.csv").open("w", newline="", encoding="utf-8") as f:
            writer = csv.writer(f)
            writer.writerow(MANIFEST_COLUMNS)
            writer.writerows(rows)
        with (out / "rejected.csv").open("w", newline="", encoding="utf-8") as f:
            writer = csv.writer(f)
            writer.writerow(["source", "inner_path", "reason"])
            writer.writerows([[r.source, "" if hide_origin else r.inner_path, r.reason] for r in rejected])
    return counts


def main(argv: list[str] | None = None) -> None:
    p = argparse.ArgumentParser(description="Collect and normalize real plate images from folders and (nested) zips.")
    p.add_argument("sources", nargs="+", type=Path, help="zip files and/or folders (searched recursively, zips inside zips included)")
    p.add_argument("--out", type=Path, default=Path("data/real"))
    p.add_argument("--format", dest="fmt", choices=["png", "jpg", "auto"], default="png",
                   help="png: lossless, large (default); jpg: re-encoded, smaller; auto: clean JPEGs are copied byte for byte "
                        "(no loss, no growth), everything else becomes PNG")
    p.add_argument("--quality", type=int, default=95, help="JPEG quality, with --format jpg")
    p.add_argument("--max-depth", type=int, default=5, help="how many zips inside zips to open")
    p.add_argument("--min-side", type=int, default=8, help="reject images smaller than this on either side")
    p.add_argument("--prefix", default="img")
    p.add_argument("--hide-origin", action="store_true", help="leave the original file/zip paths out of manifest.csv and rejected.csv")
    p.add_argument("--dry-run", action="store_true", help="count what would be written, write nothing")
    p.add_argument("--workers", type=int, default=None, help="decoder threads (default: min(8, CPUs))")
    args = p.parse_args(argv)

    counts = ingest(args.sources, args.out, args.fmt, args.quality, args.max_depth, args.min_side, args.prefix,
                    args.hide_origin, args.dry_run, workers=args.workers)
    verb = "would write" if args.dry_run else "wrote"
    print(f"{counts['seen']} images found: {verb} {counts['written']}, {counts['duplicates']} duplicates dropped, "
          f"{counts['rejected']} rejected" + ("" if args.dry_run else f" -> {args.out}"))
    if counts["rejected"] and not args.dry_run:
        print(f"see {args.out / 'rejected.csv'} for the reasons")


if __name__ == "__main__":
    main()
