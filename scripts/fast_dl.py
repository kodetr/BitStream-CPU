#!/usr/bin/env python3
"""Expiry-safe, per-part resumable multi-stream HTTP/1.1 Range downloader for Hugging Face."""
from __future__ import annotations

import concurrent.futures
import os
import subprocess
import sys
import time
import urllib.request


def head_info(url: str) -> tuple[int, str]:
    req = urllib.request.Request(url, method="HEAD", headers={"User-Agent": "Mozilla/5.0"})
    with urllib.request.urlopen(req, timeout=30) as r:
        cl = int(r.headers.get("Content-Length", "0"))
        ar = str(r.headers.get("Accept-Ranges", ""))
        return cl, ar


def main() -> None:
    if len(sys.argv) < 3:
        print("Usage: fast_dl.py <url> <out_path> [n_conn]", file=sys.stderr)
        sys.exit(1)

    url: str = sys.argv[1]
    out_path: str = sys.argv[2]
    n_conn: int = int(sys.argv[3]) if len(sys.argv) > 3 else 4

    os.makedirs(os.path.dirname(os.path.abspath(out_path)), exist_ok=True)
    total, ar = head_info(url)
    if total > 0 and os.path.exists(out_path) and os.path.getsize(out_path) == total:
        print(f"Already complete: {out_path} ({total/1e6:.1f} MB)")
        return

    if total <= 64 * 1024 * 1024 or "bytes" not in ar.lower():
        subprocess.check_call(["curl", "-fL", "-C", "-", "--http1.1", "--retry", "20", "--retry-delay", "5", "-o", out_path, url])
        return

    chunk_sz = (total + n_conn - 1) // n_conn
    parts: list[tuple[int, int, int, str]] = []
    for i in range(n_conn):
        s = i * chunk_sz
        e = min(total - 1, s + chunk_sz - 1)
        if s <= e:
            parts.append((i, s, e, f"{out_path}.part{i}"))

    def dl_part(p: tuple[int, int, int, str]) -> None:
        idx, s, e, ppath = p
        need = e - s + 1
        for _attempt in range(40):
            have = os.path.getsize(ppath) if os.path.exists(ppath) else 0
            if have == need:
                return
            if have > need:
                os.remove(ppath)
                have = 0
            cur_s = s + have
            tmp_seg = f"{ppath}.seg"
            if os.path.exists(tmp_seg):
                os.remove(tmp_seg)
            # Always hit original HF URL with -L so every retry gets a fresh non-expired CDN signature!
            cmd = [
                "curl", "-sfL", "--http1.1", "--connect-timeout", "30",
                "--speed-limit", "5000", "--speed-time", "30",
                "-r", f"{cur_s}-{e}", "-o", tmp_seg, url,
            ]
            subprocess.call(cmd)
            if os.path.exists(tmp_seg) and os.path.getsize(tmp_seg) > 0:
                seg_sz = os.path.getsize(tmp_seg)
                take = min(seg_sz, need - have)
                with open(tmp_seg, "rb") as sf, open(ppath, "ab") as pf:
                    rem = take
                    while rem > 0:
                        buf = sf.read(min(4 * 1024 * 1024, rem))
                        if not buf:
                            break
                        pf.write(buf)
                        rem -= len(buf)
                os.remove(tmp_seg)
            if os.path.exists(ppath) and os.path.getsize(ppath) == need:
                return
            time.sleep(3)
        raise RuntimeError(f"part {idx} failed after 40 retries ({os.path.getsize(ppath) if os.path.exists(ppath) else 0}/{need})")

    print(f"Downloading {os.path.basename(out_path)} ({total/1e6:.1f} MB) with {len(parts)} resumable streams...")
    with concurrent.futures.ThreadPoolExecutor(max_workers=len(parts)) as ex:
        list(ex.map(dl_part, parts))

    with open(out_path, "wb") as out_f:
        for _, _, _, ppath in parts:
            with open(ppath, "rb") as pf:
                while True:
                    buf = pf.read(4 * 1024 * 1024)
                    if not buf:
                        break
                    out_f.write(buf)
            os.remove(ppath)

    if os.path.getsize(out_path) != total:
        raise RuntimeError(f"assembled size mismatch: {os.path.getsize(out_path)} != {total}")
    print(f"Completed {out_path} ({total/1e6:.1f} MB)")

if __name__ == "__main__":
    main()
