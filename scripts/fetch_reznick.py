"""Read parts of Reznick et al. 2021's Streaming.mat (CC0, figshare 14558181) without downloading 2.2 GB.

The file is MATLAB v7.3, i.e. HDF5, and figshare serves it from S3, which honours HTTP Range. h5py reads
it through a file object that fetches 1 MiB blocks on demand. figshare's signed S3 link expires after
10 s, so the link is re-resolved whenever it is older than 8 s.

    uv run python scripts/fetch_reznick.py --list AB01            # what a participant has
    uv run python scripts/fetch_reznick.py --get AB01 Tread i0     # one trial -> npz

Raw extracts go to /mnt/anvil/motion-data/reznick (outside git); every fetch is logged with its byte
count in fetch.log there, against the 3 GB budget (manager-18).
"""

from __future__ import annotations

import argparse
import io
import json
import time
import urllib.request
from pathlib import Path

import numpy as np

URL = "https://ndownloader.figshare.com/files/28998048"
OUT = Path("/mnt/anvil/motion-data/reznick")
BLOCK = 1 << 20
UA = {"User-Agent": "anvil-motion-data/0.1 (research)"}


class RangeFile(io.RawIOBase):
    def __init__(self, url: str):
        self.url = url
        self._signed, self._t = None, 0.0
        self.pos = 0
        self.blocks: dict[int, bytes] = {}
        self.fetched = 0
        req = urllib.request.Request(self._s3(), method="GET", headers={**UA, "Range": "bytes=0-0"})
        with urllib.request.urlopen(req) as r:
            self.size = int(r.headers["Content-Range"].split("/")[1])

    def _s3(self) -> str:
        if self._signed is None or time.time() - self._t > 8:
            class NoRedirect(urllib.request.HTTPRedirectHandler):
                def redirect_request(self, *a, **k):
                    return None
            op = urllib.request.build_opener(NoRedirect)
            try:
                op.open(urllib.request.Request(self.url, headers=UA))
                raise RuntimeError("figshare did not redirect")
            except urllib.error.HTTPError as e:
                self._signed = e.headers["Location"]
            self._t = time.time()
        return self._signed

    def readable(self):
        return True

    def seekable(self):
        return True

    def tell(self):
        return self.pos

    def seek(self, off, whence=0):
        self.pos = off if whence == 0 else self.pos + off if whence == 1 else self.size + off
        return self.pos

    def _block(self, k: int) -> bytes:
        b = self.blocks.get(k)
        if b is None:
            lo, hi = k * BLOCK, min(self.size, (k + 1) * BLOCK) - 1
            for attempt in range(4):
                try:
                    req = urllib.request.Request(self._s3(), headers={**UA, "Range": f"bytes={lo}-{hi}"})
                    with urllib.request.urlopen(req, timeout=60) as r:
                        b = r.read()
                    break
                except (urllib.error.URLError, TimeoutError):
                    self._signed = None
                    time.sleep(1 + attempt)
            else:
                raise RuntimeError(f"block {k} failed")
            self.fetched += len(b)
            self.blocks[k] = b
        return b

    def readinto(self, buf):
        n = min(len(buf), self.size - self.pos)
        if n <= 0:
            return 0
        out, p = bytearray(), self.pos
        while len(out) < n:
            k = p // BLOCK
            b = self._block(k)
            off = p - k * BLOCK
            take = b[off: off + n - len(out)]
            out += take
            p += len(take)
        buf[:n] = out
        self.pos += n
        return n


def _open():
    import h5py
    raw = RangeFile(URL)
    return raw, h5py.File(io.BufferedReader(raw, buffer_size=BLOCK), "r")


def _log(entry: dict) -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    with open(OUT / "fetch.log", "a") as fh:
        fh.write(json.dumps({"t": time.strftime("%Y-%m-%d %H:%M:%S"), **entry}) + "\n")


def _tree(g, depth: int, pre: str = "") -> None:
    import h5py
    for k in g:
        o = g[k]
        if isinstance(o, h5py.Group):
            print(f"{pre}{k}/")
            if depth > 0:
                _tree(o, depth - 1, pre + "  ")
        else:
            print(f"{pre}{k} {o.shape} {o.dtype}")


def get(part: str, mode: str, trial: str) -> Path:
    import h5py
    raw, f = _open()
    g = f["Streaming"][part][mode][trial]
    arrays = {}

    def walk(o, path):
        if isinstance(o, h5py.Group):
            for k in o:
                walk(o[k], f"{path}/{k}" if path else k)
        elif o.dtype.kind in "fiu":
            arrays[path] = np.asarray(o[()]).T  # MATLAB is column-major
    walk(g, "")
    OUT.mkdir(parents=True, exist_ok=True)
    dest = OUT / f"{part}_{mode}_{trial}.npz"
    np.savez_compressed(dest, **{k.replace("/", "__"): v for k, v in arrays.items()})
    _log({"file": "Streaming.mat", "group": f"{part}/{mode}/{trial}", "bytes_fetched": raw.fetched,
          "saved": str(dest), "saved_bytes": dest.stat().st_size})
    print(f"{dest}: {len(arrays)} arrays; fetched {raw.fetched / 1e6:.1f} MB")
    return dest


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--list", nargs="*")
    ap.add_argument("--get", nargs=3, metavar=("PART", "MODE", "TRIAL"))
    ap.add_argument("--depth", type=int, default=1)
    a = ap.parse_args()
    if a.get:
        get(*a.get)
        return
    raw, f = _open()
    g = f["Streaming"]
    for k in a.list or []:
        g = g[k]
    _tree(g, a.depth)
    _log({"file": "Streaming.mat", "list": a.list, "bytes_fetched": raw.fetched})
    print(f"(fetched {raw.fetched / 1e6:.1f} MB)")


if __name__ == "__main__":
    main()
