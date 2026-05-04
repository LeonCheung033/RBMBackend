import asyncio
import time
import json
import httpx
import os
from datetime import datetime

BASE_URL = "http://localhost:8000"
USER_ID = "eval_user"


class MemoryBenchmark:
    def __init__(self):
        self.results = {
            "timestamp": datetime.now().isoformat(),
            "metrics": {},
        }

    async def setup(self):
        async with httpx.AsyncClient(base_url=BASE_URL, timeout=30) as client:
            eval_data = [
                ("用户名字叫小明，是一名软件工程师", "semantic"),
                ("用户喜欢喝冰美式咖啡，不加糖不加奶", "semantic"),
                ("用户最喜欢的编程语言是 Python", "semantic"),
                ("用户的生日是1995年3月15日", "semantic"),
                ("用户对花粉过敏", "semantic"),
                ("今天用户说他刚完成了一个 React 项目", "episodic"),
                ("用户昨天跑了5公里", "episodic"),
                ("用户上周去了日本旅行", "episodic"),
                ("用户今天说心情不错，因为项目顺利上线了", "episodic"),
                ("用户分享了他养的橘猫的照片，猫叫小橘", "multimodal"),
            ]

            for content, layer in eval_data:
                await client.post("/api/memory/add", json={
                    "content": content, "user_id": USER_ID, "layer": layer
                })
                await asyncio.sleep(0.3)

            print(f"✅ Loaded {len(eval_data)} eval memories")

    async def metric_1_preference_recall(self):
        print("\n--- Metric 1: Preference Recall Accuracy ---")
        test_cases = [
            {"query": "用户喜欢喝什么", "expected_keywords": ["冰美式", "咖啡"]},
            {"query": "用户的职业是什么", "expected_keywords": ["软件工程师", "工程师"]},
            {"query": "用户擅长什么编程语言", "expected_keywords": ["Python"]},
            {"query": "用户生日是哪天", "expected_keywords": ["3月15", "1995"]},
            {"query": "用户有什么过敏症状", "expected_keywords": ["花粉"]},
        ]

        correct = 0
        total = len(test_cases)

        async with httpx.AsyncClient(base_url=BASE_URL, timeout=30) as client:
            for tc in test_cases:
                r = await client.post("/api/memory/search", json={
                    "query": tc["query"], "user_id": USER_ID, "limit": 3
                })
                results_text = json.dumps(r.json()["data"], ensure_ascii=False)
                hit = any(kw in results_text for kw in tc["expected_keywords"])
                if hit:
                    correct += 1
                status = "✅" if hit else "❌"
                print(f"  {status} '{tc['query']}' → expected {tc['expected_keywords']}")

        accuracy = correct / total
        self.results["metrics"]["preference_recall_accuracy"] = {
            "value": accuracy,
            "correct": correct,
            "total": total,
            "target": 0.8,
            "passed": accuracy >= 0.8,
        }
        print(f"  📊 Accuracy: {accuracy:.1%} (target: ≥80%)")
        return accuracy

    async def metric_2_retrieval_latency(self):
        print("\n--- Metric 2: Retrieval Latency ---")
        queries = [
            "用户的爱好", "用户最近做了什么", "用户的宠物",
            "用户的工作", "用户的饮食偏好",
        ]

        latencies = []
        async with httpx.AsyncClient(base_url=BASE_URL, timeout=30) as client:
            for q in queries:
                start = time.perf_counter()
                await client.post("/api/memory/search", json={
                    "query": q, "user_id": USER_ID, "limit": 5
                })
                elapsed = (time.perf_counter() - start) * 1000
                latencies.append(elapsed)
                print(f"  ⏱️ '{q}': {elapsed:.0f}ms")

        latencies.sort()
        p50 = latencies[len(latencies) // 2]
        p95 = latencies[int(len(latencies) * 0.95)]
        avg = sum(latencies) / len(latencies)

        self.results["metrics"]["retrieval_latency_ms"] = {
            "avg": round(avg, 1),
            "p50": round(p50, 1),
            "p95": round(p95, 1),
            "target_p95": 500,
            "passed": p95 <= 500,
        }
        print(f"  📊 Avg: {avg:.0f}ms | P50: {p50:.0f}ms | P95: {p95:.0f}ms (target: ≤500ms)")
        return p95

    async def metric_3_memory_precision(self):
        print("\n--- Metric 3: Memory Precision ---")
        negative_queries = [
            {"query": "用户的银行卡号", "should_be_empty": True},
            {"query": "用户的家庭住址", "should_be_empty": True},
            {"query": "用户喜欢的足球队", "should_be_empty": True},
        ]

        false_positives = 0
        total = len(negative_queries)

        async with httpx.AsyncClient(base_url=BASE_URL, timeout=30) as client:
            for nq in negative_queries:
                r = await client.post("/api/memory/search", json={
                    "query": nq["query"], "user_id": USER_ID, "limit": 3
                })
                results = r.json()["data"]
                has_relevant = len(results) > 0
                status = "✅" if not has_relevant else "⚠️"
                if has_relevant:
                    false_positives += 1
                print(f"  {status} '{nq['query']}' → returned {len(results)} results")

        fp_rate = false_positives / total
        self.results["metrics"]["memory_precision"] = {
            "false_positive_rate": round(fp_rate, 2),
            "false_positives": false_positives,
            "total_negative_queries": total,
            "target_fp_rate": 0.2,
            "passed": fp_rate <= 0.2,
        }
        print(f"  📊 False positive rate: {fp_rate:.1%} (target: ≤20%)")

    async def metric_4_consolidation(self):
        print("\n--- Metric 4: Consolidation Effectiveness ---")
        async with httpx.AsyncClient(base_url=BASE_URL, timeout=30) as client:
            r = await client.get(f"/api/memory/all/{USER_ID}")
            before = r.json()["total"]

            r = await client.post("/api/memory/consolidate", json={
                "user_id": USER_ID, "strategy": "merge_similar"
            })
            result = r.json()["data"]

            r = await client.get(f"/api/memory/all/{USER_ID}")
            after = r.json()["total"]

            self.results["metrics"]["consolidation"] = {
                "before": before,
                "after": after,
                "merged": result.get("merged", 0),
                "reduction_rate": round(1 - after / max(before, 1), 2),
            }
            print(f"  📊 Before: {before} → After: {after} (merged: {result.get('merged', 0)})")

    async def run_all(self):
        print("=" * 55)
        print("  C2 Memory Module — Evaluation Benchmark")
        print("=" * 55)

        await self.setup()
        await self.metric_1_preference_recall()
        await self.metric_2_retrieval_latency()
        await self.metric_3_memory_precision()
        await self.metric_4_consolidation()

        output_path = "eval/results/benchmark_results.json"
        os.makedirs(os.path.dirname(output_path), exist_ok=True)
        with open(output_path, "w", encoding="utf-8") as f:
            json.dump(self.results, f, ensure_ascii=False, indent=2)

        print("\n" + "=" * 55)
        print("  BENCHMARK SUMMARY")
        print("=" * 55)
        all_passed = True
        for name, metric in self.results["metrics"].items():
            passed = metric.get("passed", True)
            status = "✅" if passed else "❌"
            if not passed:
                all_passed = False
            print(f"  {status} {name}")
        print("=" * 55)
        overall = "ALL PASSED ✅" if all_passed else "SOME FAILED ⚠️"
        print(f"  {overall}")
        print(f"  Results saved to: {output_path}")
        print("=" * 55)


if __name__ == "__main__":
    asyncio.run(MemoryBenchmark().run_all())
