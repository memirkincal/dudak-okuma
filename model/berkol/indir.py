"""Retrieve the six public Berkol benchmark archives and verify their provenance."""

import argparse
from concurrent.futures import ThreadPoolExecutor
import hashlib
from io import BytesIO
import json
from pathlib import Path
import struct
import subprocess
from zipfile import ZipFile
import zlib

LABELS = ("selam", "merhaba", "gunaydin", "hosgeldiniz", "ozurdilerim", "tesekkurederim")
DATASET = "https://data.mendeley.com/public-api/datasets/4t8vs4dr4v/"
DOWNLOAD = "https://data.mendeley.com/public-api/zip/4t8vs4dr4v/download/1"
ROOT = Path(__file__).resolve().parents[2] / "veri" / "berkol"


def curl(*extra, url=DOWNLOAD):
    return ["curl.exe", "--fail", "--location", "--silent", "--show-error",
            "--connect-timeout", "20", *extra, url]


def verified(path, record):
    if not path.is_file() or path.stat().st_size != record["size"]:
        return False
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest() == record["content_details"]["sha256_hash"]


def download_selected(root):
    target = root / "ham"
    target.mkdir(parents=True, exist_ok=True)
    metadata = json.loads(subprocess.check_output(curl(url=DATASET)))
    records = {entry["filename"]: entry for entry in metadata["files"]}
    tail = subprocess.check_output(curl("--range", "-32768", "--max-time", "45"))
    locator = tail.rfind(b"PK\x06\x07")
    footer = tail.rfind(b"PK\x06\x06")
    if min(locator, footer) < 0:
        raise ValueError("ZIP64 dizini bulunamadı.")
    offset_correction = struct.unpack_from("<Q", tail, locator + 8)[0] - footer
    with ZipFile(BytesIO(tail)) as archive:
        entries = {Path(info.filename).name: info for info in archive.infolist()
                   if "/FULL_Visual_Lip_Reading_Dataset/" in info.filename}

    offsets = {}
    for label in LABELS:
        filename = f"{label}.zip"
        path = target / filename
        if verified(path, records[filename]):
            continue
        info = entries[filename]
        offsets[label] = info.header_offset + offset_correction

    def header(label):
        offset = offsets[label]
        prefix = subprocess.check_output(curl("--range", f"{offset}-{offset + 29}", "--max-time", "45"))
        if len(prefix) != 30 or prefix[:4] != b"PK\x03\x04":
            raise ValueError(f"Geçersiz ZIP başlığı: {label}")
        name_size, extra_size = struct.unpack_from("<HH", prefix, 26)
        return offset + 30 + name_size + extra_size

    def fetch(chunk):
        label, index, start, size = chunk
        part = parts_dir / f"{label}.{index:03d}.bin"
        if part.is_file() and part.stat().st_size == size:
            return part
        temp = part.with_suffix(".incomplete")
        subprocess.run(curl("--range", f"{start}-{start + size - 1}", "--max-time", "150",
                            "--retry", "2", "--output", str(temp)), check=True)
        if temp.stat().st_size != size:
            raise ValueError(f"Eksik veri parçası: {part.name}")
        temp.replace(part)
        print(f"Parça tamamlandı {part.name}", flush=True)
        return part

    def assemble(label, paths):
        filename = f"{label}.zip"
        path = target / filename
        record = records[filename]
        temp = path.with_suffix(".partial")
        decoder = zlib.decompressobj(-15)
        with temp.open("wb") as output:
            for part in paths:
                with part.open("rb") as stream:
                    for chunk in iter(lambda: stream.read(1024 * 1024), b""):
                        output.write(decoder.decompress(chunk))
            output.write(decoder.flush())
        if not decoder.eof or not verified(temp, record):
            raise ValueError(f"Mendeley SHA-256 değeriyle uyuşmuyor: {filename}")
        temp.replace(path)
        for part in paths:
            part.unlink()
        print(f"SHA-256 doğrulandı {filename}", flush=True)

    parts_dir = target / ".indirme"
    parts_dir.mkdir(exist_ok=True)
    with ThreadPoolExecutor(max_workers=12) as pool:
        starts = dict(zip(offsets, pool.map(header, offsets)))
        chunk_size = 24 * 1024 * 1024
        per_label = {}
        for label, start in starts.items():
            info = entries[f"{label}.zip"]
            if info.compress_type != 8:
                raise ValueError(f"Beklenmeyen sıkıştırma yöntemi: {label}")
            per_label[label] = [
                (label, index, start + delta, min(chunk_size, info.compress_size - delta))
                for index, delta in enumerate(range(0, info.compress_size, chunk_size))
            ]
        # Prioritize finishing complete class archives so each can be checked and resumed independently.
        labels = sorted(per_label, key=lambda label: len(per_label[label]))
        futures = {label: [pool.submit(fetch, chunk) for chunk in per_label[label]] for label in labels}
        for label in labels:
            assemble(label, [future.result() for future in futures[label]])

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=ROOT)
    download_selected(parser.parse_args().data)


