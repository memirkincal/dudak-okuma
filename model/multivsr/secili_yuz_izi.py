"""Scan public TAR byte ranges and keep the requested Turkish track members."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import csv
from pathlib import Path
import re
import tarfile

import requests

HERE = Path(__file__).resolve().parent
PROJECT = HERE.parents[1]
TAR = "https://huggingface.co/datasets/sindhuhegde/multivsr/resolve/main/multivsr.tar"
ARCHIVE_BYTES = 42_083_102_720
CHUNK = 24 * 1024 * 1024
MEMBER = re.compile(r"multivsr/([A-Za-z0-9_-]{11}/[A-Za-z0-9_.-]+)\.(pckl|txt)")


def fetch(start, size):
    expected = f"bytes {start}-{start+size-1}/{ARCHIVE_BYTES}"
    for attempt in range(2):
        try:
            response = requests.get(TAR, headers={"Range": f"bytes={start}-{start+size-1}"}, timeout=(16,50))
            if response.status_code == 206 and response.headers.get("Content-Range") == expected:
                data = response.content
                if len(data) == size:
                    return data
            raise ValueError(f"Beklenmeyen aralık yanıtı {response.status_code}")
        except (requests.RequestException, ValueError):
            if attempt:
                raise


def scan(start, wanted, output):
    data = fetch(start, min(CHUNK, ARCHIVE_BYTES-start))
    count = 0
    found = set()
    for flag in re.finditer(rb"ustar", data):
        offset = flag.start() - 257
        if offset < 0 or offset % 512 or offset + 512 > len(data):
            continue
        header = data[offset:offset+512]
        filename = header.split(b"\0", 1)[0].decode("ascii", errors="replace")
        match = MEMBER.fullmatch(filename)
        if not match or match[1] not in wanted:
            continue
        try:
            info = tarfile.TarInfo.frombuf(header, "utf-8", "strict")
        except tarfile.HeaderError:
            continue
        if not info.isfile() or not 0 < info.size <= 20_000_000:
            continue
        end = offset + 512 + info.size
        if end <= len(data):
            payload = data[offset+512:end]
        else:
            payload = fetch(start+offset+512, info.size)
        path = output / filename
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_suffix(path.suffix + ".tmp")
        tmp.write_bytes(payload)
        tmp.replace(path)
        found.add(match[1].split('/')[0])
        count += 1
    return count, found


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--blok", type=int, default=32)
    parser.add_argument("--ilk-blok", type=int, default=0)
    args = parser.parse_args()
    manifests = PROJECT / "raporlar/multivsr"
    wanted = set()
    for split in ("egitim","dogrulama","resmi_test"):
        with (manifests/f"tr_{split}.csv").open(encoding="utf-8",newline="") as stream:
            wanted.update(row["file_path"] for row in csv.DictReader(stream))
    output = PROJECT / "veri/multivsr/resmi_yuz_izleri"
    blocks = range(args.ilk_blok, args.ilk_blok+args.blok)
    results, sources = 0, set()
    with ThreadPoolExecutor(max_workers=8) as workers:
        futures = [workers.submit(scan, block*CHUNK, wanted, output) for block in blocks]
        for i, future in enumerate(futures,1):
            count, discovered = future.result()
            results += count
            sources.update(discovered)
            if count or i % 8 == 0:
                print(f"{i}/{args.blok} blok | {results} üye | {len(sources)} kaynak",flush=True)
    print("Kaynaklar", sorted(sources),flush=True)


if __name__ == "__main__":
    main()

