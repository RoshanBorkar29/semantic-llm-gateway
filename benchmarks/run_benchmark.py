"""Async replay benchmark measuring cache hit rate, latency, and USD cost."""

import argparse
import asyncio
from collections import Counter
import json
from pathlib import Path
import statistics
import time

import httpx


async def replay_prompts(
    gateway_url: str,
    api_key: str,
    dataset_path: Path,
) -> None:
    """Replay prompts sequentially from a JSONL file and print summary metrics."""
    lines = [
        json.loads(line)
        for line in dataset_path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    if not lines:
        print("No prompts found in dataset.")
        return

    cache_counts: Counter[str] = Counter()
    latencies_ms: list[float] = []
    total_cost_usd = 0.0
    errors = 0

    headers = {
        "Authorization": f"Bearer {api_key}",
        "Content-Type": "application/json",
    }

    async with httpx.AsyncClient(base_url=gateway_url, timeout=60.0) as client:
        for idx, payload in enumerate(lines, start=1):
            start = time.perf_counter()
            resp = await client.post("/v1/chat/completions", headers=headers, json=payload)
            elapsed_ms = round((time.perf_counter() - start) * 1000, 2)

            if resp.status_code != 200:
                errors += 1
                print(f"[{idx}/{len(lines)}] ERROR {resp.status_code}: {resp.text[:120]}")
                continue

            data = resp.json()
            meta = data.get("gateway_meta") or {}
            cache_status = meta.get("cache_status", "MISS")
            cost = float(meta.get("cost_usd", 0.0))
            routed_model = meta.get("routed_model", data.get("model", "unknown"))

            cache_counts[cache_status] += 1
            latencies_ms.append(elapsed_ms)
            total_cost_usd += cost

            print(
                f"[{idx:02d}/{len(lines)}] {cache_status:<6} | "
                f"model={routed_model:<24} | {elapsed_ms:>7.1f} ms | ${cost:.6f}"
            )

    succeeded = len(latencies_ms)
    hits = cache_counts["HIT_L1"] + cache_counts["HIT_L2"]
    hit_rate = (hits / succeeded * 100) if succeeded else 0.0
    avg_lat = statistics.mean(latencies_ms) if latencies_ms else 0.0
    p95_lat = (
        statistics.quantiles(latencies_ms, n=20)[-1]
        if len(latencies_ms) >= 2
        else avg_lat
    )

    print("\n--- Benchmark Summary ---")
    print(f"Total prompts : {len(lines)} (succeeded={succeeded}, errors={errors})")
    print(
        f"Cache hits    : {hits}/{succeeded} ({hit_rate:.1f}%) "
        f"[L1={cache_counts['HIT_L1']}, L2={cache_counts['HIT_L2']}, MISS={cache_counts['MISS']}]"
    )
    print(f"Avg latency   : {avg_lat:.1f} ms (P95={p95_lat:.1f} ms)")
    print(f"Total cost    : ${total_cost_usd:.6f}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Replay benchmark for semantic-llm-gateway")
    parser.add_argument("--url", default="http://localhost:8000", help="Gateway base URL")
    parser.add_argument("--api-key", required=True, help="Virtual API key")
    parser.add_argument(
        "--dataset",
        type=Path,
        default=Path(__file__).parent / "sample_prompts.jsonl",
        help="Path to JSONL prompt dataset",
    )
    args = parser.parse_args()
    asyncio.run(replay_prompts(args.url, args.api_key, args.dataset))


if __name__ == "__main__":
    main()
