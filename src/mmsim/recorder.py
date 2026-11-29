"""Record Kraken WebSocket v2 market data (L2 book + trades) to gzipped files.

Each output line is ``<local_recv_ns>\\t<raw json message>``. The raw text is
kept verbatim so that prices and sizes keep their exact decimal formatting,
which the book checksum depends on.

Usage:
    python -m mmsim.recorder --symbols BTC/USD ETH/USD --depth 25 --hours 3
"""
from __future__ import annotations

import argparse
import asyncio
import gzip
import json
import shutil
import time
from pathlib import Path

import aiohttp

WS_URL = "wss://ws.kraken.com/v2"


def _out_path(out_dir: Path) -> Path:
    stamp = time.strftime("%Y%m%dT%H%M%SZ", time.gmtime())
    return out_dir / f"kraken_{stamp}.jsonl.gz"


def _free_gb(path: Path) -> float:
    return shutil.disk_usage(path).free / 1e9


async def record(symbols: list[str], depth: int, out_dir: Path, seconds: float,
                 rotate_seconds: float = 3600.0, min_free_gb: float = 0.0) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    if _free_gb(out_dir) < min_free_gb:
        print(f"only {_free_gb(out_dir):.1f} GB free (< {min_free_gb} GB); not starting", flush=True)
        return
    deadline = time.time() + seconds
    path = _out_path(out_dir)
    fh = gzip.open(path, "at", compresslevel=6)
    opened = time.time()
    n = 0
    print(f"recording {symbols} depth={depth} -> {path}", flush=True)
    try:
        while time.time() < deadline:
            try:
                async with aiohttp.ClientSession() as session:
                    async with session.ws_connect(WS_URL, heartbeat=20) as ws:
                        await ws.send_json({"method": "subscribe", "params": {
                            "channel": "instrument", "snapshot": True}})
                        await ws.send_json({"method": "subscribe", "params": {
                            "channel": "book", "symbol": symbols, "depth": depth}})
                        await ws.send_json({"method": "subscribe", "params": {
                            "channel": "trade", "symbol": symbols, "snapshot": False}})
                        async for msg in ws:
                            if msg.type != aiohttp.WSMsgType.TEXT:
                                if msg.type in (aiohttp.WSMsgType.CLOSED, aiohttp.WSMsgType.ERROR):
                                    break
                                continue
                            data = msg.data
                            if '"heartbeat"' in data[:40]:
                                continue
                            fh.write(f"{time.time_ns()}\t{data}\n")
                            n += 1
                            now = time.time()
                            if now >= deadline:
                                return
                            if now - opened >= rotate_seconds:
                                if _free_gb(out_dir) < min_free_gb:
                                    print(f"disk below {min_free_gb} GB free; stopping", flush=True)
                                    return
                                fh.close()
                                print(f"rotated after {n} msgs", flush=True)
                                path = _out_path(out_dir)
                                fh = gzip.open(path, "at", compresslevel=6)
                                opened = now
                                # Resubscribe so every file starts with fresh snapshots
                                # and is independently replayable.
                                break
            except (aiohttp.ClientError, asyncio.TimeoutError) as e:
                print(f"connection error: {e!r}; reconnecting in 2s", flush=True)
                await asyncio.sleep(2)
            except Exception as e:  # long runs: never die on an unexpected error
                print(f"unexpected error: {e!r}; reconnecting in 10s", flush=True)
                await asyncio.sleep(10)
            # Mark the gap so replay knows state is invalid until the next snapshot.
            fh.write(f"{time.time_ns()}\t{json.dumps({'channel': 'mmsim_gap'})}\n")
    finally:
        fh.close()
        print(f"done: {n} messages", flush=True)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--symbols", nargs="+", default=["BTC/USD"])
    ap.add_argument("--depth", type=int, default=25, choices=[10, 25, 100, 500, 1000])
    ap.add_argument("--out", type=Path, default=Path("data/raw"))
    ap.add_argument("--hours", type=float, default=1.0)
    ap.add_argument("--rotate-minutes", type=float, default=60.0)
    ap.add_argument("--min-free-gb", type=float, default=2.0,
                    help="stop cleanly when free disk space drops below this")
    a = ap.parse_args()
    asyncio.run(record(a.symbols, a.depth, a.out, a.hours * 3600, a.rotate_minutes * 60,
                       a.min_free_gb))


if __name__ == "__main__":
    main()
