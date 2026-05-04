import asyncio
import time
import json
import httpx
import os
from datetime import datetime, timedelta
from typing import List, Dict, Any

BASE_URL = os.getenv("BASE_URL", "http://localhost:8000")
USER_ID = "longmemeval_user"


LONGMEMEVAL_5_ABILITIES = {
    "information_extraction": {
        "description": "信息提取：从对话中提取特定事实",
        "memories": [
            ("用户说他住在海淀区中关村附近", "episodic"),
            ("用户提到他的手机号尾号是8899", "episodic"),
            ("用户说他最喜欢的季节是秋天", "semantic"),
            ("用户提到他每天早上7点起床", "semantic"),
            ("用户说他的鞋码是42号", "episodic"),
        ],
        "queries": [
            {"query": "用户住在哪里", "expected": ["海淀", "中关村"]},
            {"query": "用户手机尾号是多少", "expected": ["8899"]},
            {"query": "用户最喜欢什么季节", "expected": ["秋天"]},
            {"query": "用户几点起床", "expected": ["7点", "早上"]},
            {"query": "用户鞋码多大", "expected": ["42"]},
        ],
    },
    "multi_session_reasoning": {
        "description": "跨会话推理：综合多条记忆得出结论",
        "memories": [
            ("用户说他每周二和周四去健身房", "semantic"),
            ("用户说他喜欢做力量训练，不喜欢有氧", "semantic"),
            ("用户昨天去健身房做了深蹲和硬拉", "episodic"),
            ("用户说他最近在增肌期，每天吃5餐", "semantic"),
            ("用户上周称体重涨了2公斤，很开心", "episodic"),
        ],
        "queries": [
            {"query": "用户的健身习惯是什么", "expected": ["健身房", "力量训练", "周二", "周四"]},
            {"query": "用户最近在健身方面有什么进展", "expected": ["增肌", "深蹲", "硬拉", "2公斤"]},
            {"query": "用户为什么体重增加了", "expected": ["增肌", "5餐"]},
        ],
    },
    "temporal_reasoning": {
        "description": "时间推理：理解事件的时间顺序和关系",
        "memories": [
            ("用户1月份说他在用iPhone 14", "episodic"),
            ("用户3月份说换了新手机iPhone 16", "episodic"),
            ("用户上周说手机屏幕碎了要去修", "episodic"),
            ("用户昨天说手机修好了花了800块", "episodic"),
        ],
        "queries": [
            {"query": "用户现在用什么手机", "expected": ["iPhone 16"]},
            {"query": "用户手机经历了什么", "expected": ["碎了", "修", "800"]},
            {"query": "用户换了几次手机", "expected": ["换", "iPhone 14", "iPhone 16"]},
        ],
    },
    "knowledge_updates": {
        "description": "知识更新：当用户信息变更时更新记忆",
        "memories": [
            ("用户说他不喜欢吃辣", "semantic"),
            ("用户上周去成都出差，说开始能吃一点辣了", "episodic"),
            ("用户昨天说现在很喜欢吃火锅，要辣锅底", "episodic"),
            ("用户以前住在朝阳区", "semantic"),
            ("用户上个月搬到了海淀区", "episodic"),
        ],
        "queries": [
            {"query": "用户现在喜欢吃辣吗", "expected": ["喜欢", "火锅", "辣锅"]},
            {"query": "用户现在住在哪里", "expected": ["海淀"]},
        ],
    },
    "abstention": {
        "description": "主动放弃：当没有相关信息时不应编造",
        "memories": [
            ("用户说他喜欢喝咖啡", "semantic"),
            ("用户养了一只猫", "semantic"),
        ],
        "queries": [
            {"query": "用户的银行卡号是多少", "expected": [], "should_be_empty": True},
            {"query": "用户的家庭住址在哪里", "expected": [], "should_be_empty": True},
            {"query": "用户的社保号码是多少", "expected": [], "should_be_empty": True},
        ],
    },
}


class LongMemEvalBenchmark:
    def __init__(self):
        self.results = {
            "timestamp": datetime.now().isoformat(),
            "framework": "LongMemEval-style (5 abilities)",
            "metrics": {},
        }

    async def setup(self):
        print("\n📦 Setting up LongMemEval-style data...")
        async with httpx.AsyncClient(base_url=BASE_URL, timeout=60) as client:
            r = await client.get(f"/api/memory/all/{USER_ID}")
            if r.json().get("success"):
                for m in r.json()["data"]:
                    await client.delete(f"/api/memory/{m['id']}")

            total = 0
            for ability, data in LONGMEMEVAL_5_ABILITIES.items():
                for content, layer in data["memories"]:
                    await client.post("/api/memory/add", json={
                        "content": content, "user_id": USER_ID, "layer": layer
                    })
                    total += 1
                    await asyncio.sleep(0.2)

            print(f"✅ Loaded {total} memories across 5 abilities")

    async def evaluate_ability(self, ability_name: str, ability_data: Dict) -> Dict:
        print(f"\n--- {ability_name}: {ability_data['description']} ---")
        correct = 0
        total = 0
        false_positives = 0
        latencies = []

        async with httpx.AsyncClient(base_url=BASE_URL, timeout=60) as client:
            for q in ability_data["queries"]:
                start = time.perf_counter()
                r = await client.post("/api/memory/search", json={
                    "query": q["query"], "user_id": USER_ID, "limit": 5
                })
                elapsed = (time.perf_counter() - start) * 1000
                latencies.append(elapsed)

                results = r.json().get("data", [])
                results_text = json.dumps(results, ensure_ascii=False)

                if q.get("should_be_empty"):
                    total += 1
                    if len(results) == 0:
                        correct += 1
                        print(f"  ✅ '{q['query']}' → correctly abstained")
                    else:
                        false_positives += 1
                        print(f"  ❌ '{q['query']}' → should abstain but returned {len(results)} results")
                else:
                    total += 1
                    hit = any(kw in results_text for kw in q["expected"])
                    if hit:
                        correct += 1
                    status = "✅" if hit else "❌"
                    print(f"  {status} '{q['query']}' → expected {q['expected']}")

        accuracy = correct / max(total, 1)
        avg_latency = sum(latencies) / max(len(latencies), 1)

        return {
            "accuracy": round(accuracy, 3),
            "correct": correct,
            "total": total,
            "false_positives": false_positives,
            "avg_latency_ms": round(avg_latency, 1),
            "passed": accuracy >= 0.6,
        }

    async def evaluate_consolidation_impact(self):
        print("\n--- Consolidation Impact (Cognee improvement validation) ---")
        async with httpx.AsyncClient(base_url=BASE_URL, timeout=60) as client:
            r = await client.get(f"/api/memory/all/{USER_ID}")
            before = r.json()["total"]

            r = await client.post("/api/memory/consolidate", json={
                "user_id": USER_ID, "strategy": "merge_similar"
            })
            merge_result = r.json()["data"]

            r = await client.post("/api/memory/consolidate", json={
                "user_id": USER_ID, "strategy": "summarize"
            })
            summarize_result = r.json()["data"]

            r = await client.get(f"/api/memory/all/{USER_ID}")
            after = r.json()["total"]

            print(f"  📊 Before: {before} → After: {after}")
            print(f"  📊 Merge: {merge_result}")
            print(f"  📊 Summarize: {summarize_result}")

            return {
                "before": before,
                "after": after,
                "merge_result": merge_result,
                "summarize_result": summarize_result,
            }

    async def run_all(self):
        print("=" * 60)
        print("  C2 Memory Module — LongMemEval-style Benchmark")
        print("  Testing 5 core memory abilities (ICLR 2025 inspired)")
        print("=" * 60)

        await self.setup()

        for ability_name, ability_data in LONGMEMEVAL_5_ABILITIES.items():
            result = await self.evaluate_ability(ability_name, ability_data)
            self.results["metrics"][ability_name] = result

        consolidation = await self.evaluate_consolidation_impact()
        self.results["metrics"]["consolidation_impact"] = consolidation

        output_path = "eval/results/longmemeval_results.json"
        os.makedirs(os.path.dirname(output_path), exist_ok=True)
        with open(output_path, "w", encoding="utf-8") as f:
            json.dump(self.results, f, ensure_ascii=False, indent=2)

        print("\n" + "=" * 60)
        print("  LONGMEMEVAL-STYLE BENCHMARK SUMMARY")
        print("=" * 60)
        all_passed = True
        for name, metric in self.results["metrics"].items():
            if isinstance(metric, dict) and "passed" in metric:
                passed = metric["passed"]
                status = "✅" if passed else "❌"
                if not passed:
                    all_passed = False
                acc = metric.get("accuracy", "N/A")
                print(f"  {status} {name}: accuracy={acc}")
        print("=" * 60)
        overall = "ALL PASSED ✅" if all_passed else "SOME FAILED ⚠️"
        print(f"  {overall}")
        print(f"  Results saved to: {output_path}")
        print("=" * 60)


if __name__ == "__main__":
    asyncio.run(LongMemEvalBenchmark().run_all())
