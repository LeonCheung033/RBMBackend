import json
import time
import asyncio
from datetime import datetime, timedelta
from typing import List, Dict, Any, Optional, Tuple
from dataclasses import dataclass, field


@dataclass
class BenchmarkQuery:
    query_id: str
    query: str
    relevant_memory_ids: List[str]
    query_type: str = "general"
    difficulty: str = "medium"


@dataclass
class RetrievalResult:
    query_id: str
    method: str
    retrieved_ids: List[str]
    scores: List[float]
    latency_ms: float


@dataclass
class MetricResult:
    method: str
    precision_at_k: Dict[int, float] = field(default_factory=dict)
    recall_at_k: Dict[int, float] = field(default_factory=dict)
    mrr: float = 0.0
    ndcg_at_k: Dict[int, float] = field(default_factory=dict)
    avg_latency_ms: float = 0.0
    query_count: int = 0


BENCHMARK_DATASET = [
    BenchmarkQuery(
        query_id="Q01", query="我喜欢喝什么咖啡？",
        relevant_memory_ids=["M01"], query_type="preference", difficulty="easy"
    ),
    BenchmarkQuery(
        query_id="Q02", query="我的工作是什么？",
        relevant_memory_ids=["M02"], query_type="fact", difficulty="easy"
    ),
    BenchmarkQuery(
        query_id="Q03", query="我住在哪里？",
        relevant_memory_ids=["M03"], query_type="fact", difficulty="easy"
    ),
    BenchmarkQuery(
        query_id="Q04", query="我有什么运动习惯？",
        relevant_memory_ids=["M04"], query_type="habit", difficulty="easy"
    ),
    BenchmarkQuery(
        query_id="Q05", query="我在学什么乐器？",
        relevant_memory_ids=["M05"], query_type="hobby", difficulty="easy"
    ),
    BenchmarkQuery(
        query_id="Q06", query="我有没有宠物？",
        relevant_memory_ids=["M06"], query_type="fact", difficulty="easy"
    ),
    BenchmarkQuery(
        query_id="Q07", query="我最喜欢的电影是什么类型的？",
        relevant_memory_ids=["M07"], query_type="preference", difficulty="easy"
    ),
    BenchmarkQuery(
        query_id="Q08", query="我最近有什么压力？",
        relevant_memory_ids=["M08"], query_type="emotional", difficulty="medium"
    ),
    BenchmarkQuery(
        query_id="Q09", query="我有没有什么过敏的？",
        relevant_memory_ids=["M09"], query_type="health", difficulty="easy"
    ),
    BenchmarkQuery(
        query_id="Q10", query="我最近有什么旅行计划？",
        relevant_memory_ids=["M10"], query_type="plan", difficulty="easy"
    ),
    BenchmarkQuery(
        query_id="Q11", query="我的日常作息是怎样的？",
        relevant_memory_ids=["M01", "M04", "M08"], query_type="lifestyle", difficulty="medium"
    ),
    BenchmarkQuery(
        query_id="Q12", query="我下班后一般做什么？",
        relevant_memory_ids=["M04", "M05", "M07"], query_type="lifestyle", difficulty="medium"
    ),
    BenchmarkQuery(
        query_id="Q13", query="跟我说说关于我兴趣爱好的事",
        relevant_memory_ids=["M05", "M07", "M04"], query_type="open-ended", difficulty="hard"
    ),
    BenchmarkQuery(
        query_id="Q14", query="我需要注意什么健康问题？",
        relevant_memory_ids=["M09", "M08"], query_type="health", difficulty="medium"
    ),
    BenchmarkQuery(
        query_id="Q15", query="我有没有提到过想去日本？",
        relevant_memory_ids=["M10"], query_type="fact", difficulty="medium"
    ),
    BenchmarkQuery(
        query_id="Q16", query="我对什么食物过敏？能吃什么？",
        relevant_memory_ids=["M09"], query_type="health", difficulty="easy"
    ),
    BenchmarkQuery(
        query_id="Q17", query="给我推荐点什么，基于我的喜好",
        relevant_memory_ids=["M01", "M05", "M07"], query_type="recommendation", difficulty="hard"
    ),
    BenchmarkQuery(
        query_id="Q18", query="我最近心情怎么样？",
        relevant_memory_ids=["M08"], query_type="emotional", difficulty="medium"
    ),
    BenchmarkQuery(
        query_id="Q19", query="我平时怎么放松的？",
        relevant_memory_ids=["M05", "M07", "M04"], query_type="lifestyle", difficulty="medium"
    ),
    BenchmarkQuery(
        query_id="Q20", query="综合说说我是怎样一个人",
        relevant_memory_ids=["M01", "M02", "M03", "M04", "M05", "M06", "M07", "M08", "M09", "M10"],
        query_type="open-ended", difficulty="hard"
    ),
]


class RetrievalEvaluator:
    def __init__(self, memory_engine):
        self.engine = memory_engine
        self.results: List[RetrievalResult] = []
        self.metrics: Dict[str, MetricResult] = {}

    async def run_benchmark(
        self, user_id: str = "test_user", methods: Optional[List[str]] = None
    ) -> Dict[str, Any]:
        if methods is None:
            methods = ["bm25_only", "vector_only", "keyword_only", "hybrid_vaf", "hybrid_rrf", "agentic_full"]

        all_results = {}

        for method in methods:
            print(f"📊 Evaluating method: {method}")
            method_results = []

            for bq in BENCHMARK_DATASET:
                start = time.time()
                retrieved = await self._retrieve_with_method(bq.query, user_id, method)
                latency = (time.time() - start) * 1000

                retrieved_ids = [r.id for r in retrieved]
                scores = [r.score or 0 for r in retrieved]

                method_results.append(RetrievalResult(
                    query_id=bq.query_id,
                    method=method,
                    retrieved_ids=retrieved_ids,
                    scores=scores,
                    latency_ms=latency,
                ))

            self.results.extend(method_results)
            metric = self._compute_metrics(method, method_results)
            self.metrics[method] = metric
            all_results[method] = {
                "precision_at_k": metric.precision_at_k,
                "recall_at_k": metric.recall_at_k,
                "mrr": metric.mrr,
                "ndcg_at_k": metric.ndcg_at_k,
                "avg_latency_ms": round(metric.avg_latency_ms, 1),
                "query_count": metric.query_count,
            }

        comparison = self._generate_comparison(all_results)
        return {
            "methods": all_results,
            "comparison": comparison,
            "benchmark_info": {
                "total_queries": len(BENCHMARK_DATASET),
                "query_types": list(set(q.query_type for q in BENCHMARK_DATASET)),
                "difficulty_distribution": {
                    d: len([q for q in BENCHMARK_DATASET if q.difficulty == d])
                    for d in ["easy", "medium", "hard"]
                },
            },
        }

    async def _retrieve_with_method(
        self, query: str, user_id: str, method: str
    ) -> list:
        if method == "bm25_only":
            return await self.engine.search(query, user_id=user_id, limit=5, method="bm25_only")
        elif method == "vector_only":
            return await self.engine.search(query, user_id=user_id, limit=5, method="vector_only")
        elif method == "keyword_only":
            return await self.engine.search(query, user_id=user_id, limit=5, method="keyword_only")
        elif method == "hybrid_vaf":
            return await self.engine.search(query, user_id=user_id, limit=5, method="hybrid_vaf")
        elif method == "hybrid_rrf":
            return await self.engine.search(query, user_id=user_id, limit=5, method="hybrid_rrf")
        elif method == "agentic_full":
            return await self.engine.search(query, user_id=user_id, limit=5, method="agentic")
        else:
            return await self.engine.search(query, user_id=user_id, limit=5)

    def _compute_metrics(self, method: str, results: List[RetrievalResult]) -> MetricResult:
        metric = MetricResult(method=method, query_count=len(results))

        for k in [1, 3, 5]:
            precisions = []
            recalls = []
            for r in results:
                bq = next(q for q in BENCHMARK_DATASET if q.query_id == r.query_id)
                relevant = set(bq.relevant_memory_ids)
                retrieved_k = set(r.retrieved_ids[:k])
                if len(retrieved_k) > 0:
                    precisions.append(len(relevant & retrieved_k) / len(retrieved_k))
                else:
                    precisions.append(0.0)
                if len(relevant) > 0:
                    recalls.append(len(relevant & retrieved_k) / len(relevant))
                else:
                    recalls.append(0.0)
            metric.precision_at_k[k] = round(sum(precisions) / len(precisions), 4)
            metric.recall_at_k[k] = round(sum(recalls) / len(recalls), 4)

        rr_sum = 0.0
        for r in results:
            bq = next(q for q in BENCHMARK_DATASET if q.query_id == r.query_id)
            relevant = set(bq.relevant_memory_ids)
            rr = 0.0
            for rank, mid in enumerate(r.retrieved_ids, 1):
                if mid in relevant:
                    rr = 1.0 / rank
                    break
            rr_sum += rr
        metric.mrr = round(rr_sum / len(results), 4)

        for k in [1, 3, 5]:
            ndcg_sum = 0.0
            for r in results:
                bq = next(q for q in BENCHMARK_DATASET if q.query_id == r.query_id)
                relevant = set(bq.relevant_memory_ids)
                dcg = 0.0
                for i, mid in enumerate(r.retrieved_ids[:k]):
                    rel = 1.0 if mid in relevant else 0.0
                    dcg += rel / (1 + i)
                idcg = 0.0
                for i in range(min(k, len(relevant))):
                    idcg += 1.0 / (1 + i)
                ndcg = dcg / idcg if idcg > 0 else 0.0
                ndcg_sum += ndcg
            metric.ndcg_at_k[k] = round(ndcg_sum / len(results), 4)

        metric.avg_latency_ms = sum(r.latency_ms for r in results) / len(results)

        return metric

    def _generate_comparison(self, all_results: Dict) -> Dict[str, Any]:
        methods = list(all_results.keys())
        if not methods:
            return {}

        best_method = max(methods, key=lambda m: all_results[m]["mrr"])
        fastest_method = min(methods, key=lambda m: all_results[m]["avg_latency_ms"])

        comparison = {
            "best_mrr": {"method": best_method, "value": all_results[best_method]["mrr"]},
            "best_p5": {"method": max(methods, key=lambda m: all_results[m]["precision_at_k"].get(5, 0)),
                        "value": max(all_results[m]["precision_at_k"].get(5, 0) for m in methods)},
            "best_r5": {"method": max(methods, key=lambda m: all_results[m]["recall_at_k"].get(5, 0)),
                        "value": max(all_results[m]["recall_at_k"].get(5, 0) for m in methods)},
            "fastest": {"method": fastest_method, "value": all_results[fastest_method]["avg_latency_ms"]},
            "mrr_ranking": sorted(methods, key=lambda m: all_results[m]["mrr"], reverse=True),
            "speed_ranking": sorted(methods, key=lambda m: all_results[m]["avg_latency_ms"]),
        }

        return comparison

    async def evaluate_by_type(self, user_id: str = "test_user") -> Dict[str, Any]:
        full_results = await self.run_benchmark(user_id, methods=["agentic_full"])

        type_metrics = {}
        for qtype in set(q.query_type for q in BENCHMARK_DATASET):
            type_queries = [q for q in BENCHMARK_DATASET if q.query_type == qtype]
            type_results = [r for r in self.results
                           if r.method == "agentic_full" and r.query_id in [q.query_id for q in type_queries]]

            if not type_results:
                continue

            mrr_sum = 0.0
            p5_sum = 0.0
            for r in type_results:
                bq = next(q for q in BENCHMARK_DATASET if q.query_id == r.query_id)
                relevant = set(bq.relevant_memory_ids)
                rr = 0.0
                for rank, mid in enumerate(r.retrieved_ids, 1):
                    if mid in relevant:
                        rr = 1.0 / rank
                        break
                mrr_sum += rr
                retrieved_5 = set(r.retrieved_ids[:5])
                p5_sum += len(retrieved_5 & relevant) / max(len(retrieved_5), 1)

            type_metrics[qtype] = {
                "mrr": round(mrr_sum / len(type_results), 4),
                "p@5": round(p5_sum / len(type_results), 4),
                "query_count": len(type_results),
            }

        return type_metrics
