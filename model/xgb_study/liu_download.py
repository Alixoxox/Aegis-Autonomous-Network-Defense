"""Fetch one CSV from the Liu et al. (CNS 2022) corrected CSE-CIC-IDS2018 zip and verify its CRC.

Only the member's own bytes are requested, so the 9.71 GiB archive is never downloaded. The run stops
if the server ignores a range request, because that response would be the whole archive.
"""
import argparse
from datetime import datetime, timezone
import json
from pathlib import Path
import struct
import time
import urllib.error
import urllib.request
import zipfile
import zlib

URL = "https://intrusion-detection.distrinet-research.be/CNS2022/Datasets/CSECICIDS2018_improved.zip"
AGENT = {"User-Agent": "aegis-xgb-study"}
BLOCK = 2**20
RETRIES = 8


def ranged(url, start, end):
    request = urllib.request.Request(url, headers={**AGENT, "Range": f"bytes={start}-{end - 1}"})
    response = urllib.request.urlopen(request, timeout=120)
    if response.status != 206:
        response.close()
        raise SystemExit(f"Server answered {response.status} to a range request; not downloading the whole archive")
    return response


class RemoteZip:
    """The small seekable surface zipfile needs to read the central directory."""

    def __init__(self, url):
        self.url, self.position = url, 0
        with urllib.request.urlopen(urllib.request.Request(url, method="HEAD", headers=AGENT), timeout=60) as response:
            self.size = int(response.headers["Content-Length"])

    def seekable(self):
        return True

    def tell(self):
        return self.position

    def seek(self, offset, whence=0):
        self.position = (0, self.position, self.size)[whence] + offset
        return self.position

    def read(self, count=-1):
        end = self.size if count is None or count < 0 else min(self.position + count, self.size)
        if end <= self.position:
            return b""
        if end - self.position > 8 * BLOCK:
            raise SystemExit("Refusing a large read while listing the archive")
        with ranged(self.url, self.position, end) as response:
            body = response.read()
        self.position += len(body)
        return body


def fetch(url, start, length, path):
    """Append the member's compressed bytes to path, resuming after dropped connections."""
    began, failures = time.perf_counter(), 0
    have = path.stat().st_size if path.exists() else 0
    if have > length:
        raise SystemExit(f"{path} is larger than the member; remove it and rerun")
    first, mark = have, have
    while have < length:
        try:
            with ranged(url, start + have, start + length) as response, path.open("ab") as out:
                while have < length:
                    block = response.read(BLOCK)
                    if not block:
                        raise urllib.error.URLError("connection closed early")
                    out.write(block)
                    have += len(block)
                    if have - mark >= 100 * BLOCK:
                        mark = have
                        speed = (have - first) / max(time.perf_counter() - began, 1e-9)
                        print(f"{have / 2**30:.2f}/{length / 2**30:.2f} GiB, {speed * 8 / 1e6:.1f} Mbps, "
                              f"{(length - have) / max(speed, 1) / 60:.1f} min left", flush=True)
            failures = 0
        except (OSError, urllib.error.URLError) as error:
            failures += 1
            if failures > RETRIES:
                raise SystemExit(f"Stopped after {RETRIES} retries: {error}. Rerun to resume.")
            print(f"Retry {failures}/{RETRIES} at {have:,} bytes: {error}", flush=True)
            time.sleep(min(2**failures, 60))
    print(f"Fetched {length:,} bytes in {time.perf_counter() - began:.0f}s", flush=True)


def inflate(source, target, expected_size, expected_crc):
    """Write the CSV only after its size and CRC match the archive's central directory."""
    partial = target.with_name(target.name + ".part")
    decoder, crc, size = zlib.decompressobj(-15), 0, 0
    with source.open("rb") as raw, partial.open("wb") as out:
        for block in iter(lambda: raw.read(BLOCK), b""):
            data = decoder.decompress(block)
            crc, size = zlib.crc32(data, crc), size + len(data)
            out.write(data)
        data = decoder.flush()
        crc, size = zlib.crc32(data, crc), size + len(data)
        out.write(data)
    if size != expected_size or crc != expected_crc:
        partial.unlink()
        raise SystemExit(f"Integrity check failed: size {size:,}/{expected_size:,}, crc {crc:08x}/{expected_crc:08x}")
    partial.replace(target)
    return crc


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--member", default="Wednesday-28-02-2018.csv")
    parser.add_argument("--output", type=Path, default=Path(r"D:\datasets\liu2022"))
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    target = args.output / args.member
    if target.exists():
        raise SystemExit(f"{target} already exists")

    remote = RemoteZip(URL)
    with zipfile.ZipFile(remote) as archive:
        info = archive.getinfo(args.member)
    if info.compress_type != zipfile.ZIP_DEFLATED:
        raise SystemExit(f"Unexpected compression method {info.compress_type}")
    with ranged(URL, info.header_offset, info.header_offset + 30) as response:
        header = response.read()
    signature, name_length, extra_length = struct.unpack("<I22xHH", header)
    if signature != 0x04034b50:
        raise SystemExit("Local file header not found at the listed offset")
    start = info.header_offset + 30 + name_length + extra_length
    print(f"{args.member}: {info.compress_size:,} compressed, {info.file_size:,} uncompressed, data at {start:,}", flush=True)

    raw = args.output / (args.member + ".deflate")
    fetch(URL, start, info.compress_size, raw)
    crc = inflate(raw, target, info.file_size, info.CRC)
    raw.unlink()
    (args.output / (args.member + ".download.json")).write_text(json.dumps(dict(
        url=URL, member=args.member, compressed_bytes=info.compress_size, uncompressed_bytes=info.file_size,
        crc32=f"{crc:08x}", crc_verified=True, finished_utc=datetime.now(timezone.utc).isoformat()), indent=2), encoding="utf-8")
    print(f"Verified {target}: crc {crc:08x}", flush=True)


if __name__ == "__main__":
    main()
