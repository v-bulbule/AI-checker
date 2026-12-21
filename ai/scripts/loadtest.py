"""Simulate N people running AI checks at the same time. Prints latency percentiles and how many were rejected.
   python scripts/loadtest.py --url http://localhost:8080 --key <client key> --users 10 --rounds 3
Uses tests/fixtures/form.json + submission.json and checks the first AI-enabled question."""
import argparse
import asyncio
import json
import statistics
import time
from pathlib import Path

import httpx


async def one(c: httpx.AsyncClient, body: dict, out: list) -> None:
    t = time.perf_counter()
    try:
        r = await c.post("/v1/check/field", json=body)
        out.append((r.status_code, time.perf_counter() - t, (r.json() or {}).get("verdict") if r.status_code == 200 else None))
    except Exception as e:  # noqa: BLE001
        out.append((type(e).__name__, time.perf_counter() - t, None))


async def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--url", default="http://localhost:8080"); ap.add_argument("--key", required=True)
    ap.add_argument("--users", type=int, default=10); ap.add_argument("--rounds", type=int, default=3)
    a = ap.parse_args()
    fx = Path(__file__).resolve().parent.parent / "tests" / "fixtures"
    form, sub = json.loads((fx / "form.json").read_text()), json.loads((fx / "submission.json").read_text())
    qid = next(q["id"] for s in form["sections"] for q in s["questions"] if (q.get("aiChecker") or {}).get("enabled"))
    body = {"form": form, "submission": sub, "questionId": qid}
    out: list = []
    async with httpx.AsyncClient(base_url=a.url, headers={"X-API-Key": a.key}, timeout=900) as c:
        for r in range(a.rounds):
            t = time.perf_counter()
            await asyncio.gather(*(one(c, body, out) for _ in range(a.users)))
            print(f"round {r + 1}: {a.users} simultaneous checks finished in {time.perf_counter() - t:.1f}s")
    ok = sorted(d for s, d, _ in out if s == 200)
    print(f"requests {len(out)}  ok {len(ok)}  other {[s for s, _, _ in out if s != 200][:10]}")
    if ok:
        pct = lambda p: ok[min(len(ok) - 1, int(len(ok) * p))]
        print(f"latency s: median {statistics.median(ok):.1f}  p90 {pct(.9):.1f}  max {ok[-1]:.1f}")


if __name__ == "__main__":
    asyncio.run(main())
