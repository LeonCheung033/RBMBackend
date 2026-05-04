import json
import time
import asyncio
from datetime import datetime
from typing import List, Dict, Any, Optional
from dataclasses import dataclass, field


@dataclass
class MemoryCoverageResult:
    user_id: str
    total_categories: int
    covered_categories: int
    coverage_ratio: float
    category_details: Dict[str, Any]


@dataclass
class ContextQualityResult:
    user_id: str
    total_memories_available: int
    memories_injected: int
    injection_ratio: float
    fence_types_used: List[str]
    context_length_tokens: int
    relevance_score: float


@dataclass
class EndToEndResult:
    query: str
    response_quality: float
    memory_relevance: float
    context_coverage: float
    latency_ms: float


MEMORY_CATEGORIES = {
    "preference": {"keywords": ["likes", "prefers", "favorite", "favourite", "loves"], "importance": "high"},
    "identity": {"keywords": ["name is", "called", "my name", "i am"], "importance": "high"},
    "location": {"keywords": ["lives in", "from", "hometown", "city", "resides"], "importance": "high"},
    "occupation": {"keywords": ["works", "job", "profession", "company", "occupation"], "importance": "high"},
    "health": {"keywords": ["allergic", "health", "disease", "symptom", "allergy"], "importance": "critical"},
    "habit": {"keywords": ["every day", "often", "habit", "usually", "regularly"], "importance": "medium"},
    "hobby": {"keywords": ["learning", "practicing", "playing", "hobby"], "importance": "medium"},
    "emotion": {"keywords": ["stress", "anxiety", "happy", "sad", "mood", "feeling"], "importance": "medium"},
    "plan": {"keywords": ["plan", "intend", "prepare", "want to", "going to"], "importance": "medium"},
    "social": {"keywords": ["friend", "family", "colleague", "knows"], "importance": "medium"},
    "pet": {"keywords": ["cat", "dog", "pet"], "importance": "low"},
    "entertainment": {"keywords": ["movie", "music", "game", "book"], "importance": "low"},
}


class MemoryQualityEvaluator:
    def __init__(self, memory_engine, context_engine=None):
        self.engine = memory_engine
        self.context_engine = context_engine

    async def evaluate_coverage(self, user_id: str = "test_user") -> MemoryCoverageResult:
        memories = await self.engine.get_all_memories(user_id)

        category_coverage = {}
        for cat_name, cat_info in MEMORY_CATEGORIES.items():
            matching_memories = []
            for m in memories:
                content_lower = m.content.lower()
                if any(kw in content_lower for kw in cat_info["keywords"]):
                    matching_memories.append({
                        "id": m.id,
                        "content": m.content[:50],
                        "type": m.memory_type or m.layer.value,
                    })

            category_coverage[cat_name] = {
                "covered": len(matching_memories) > 0,
                "count": len(matching_memories),
                "importance": cat_info["importance"],
                "memories": matching_memories[:3],
            }

        covered = sum(1 for v in category_coverage.values() if v["covered"])
        total = len(category_coverage)

        return MemoryCoverageResult(
            user_id=user_id,
            total_categories=total,
            covered_categories=covered,
            coverage_ratio=round(covered / total, 4),
            category_details=category_coverage,
        )

    async def evaluate_context_quality(
        self, query: str, user_id: str = "test_user"
    ) -> ContextQualityResult:
        memories = await self.engine.get_all_memories(user_id)
        search_results = await self.engine.search(query, user_id=user_id, limit=5)

        profile_dict = self.engine.get_profile(user_id)

        fence_types_used = []
        if search_results:
            fence_types_used.append("memory_context")
        if profile_dict and (profile_dict.get("explicit_info") or profile_dict.get("implicit_traits")):
            fence_types_used.append("user_profile")

        relevant_count = 0
        for r in search_results:
            score = getattr(r, 'score', None)
            if score is not None and score > 0.3:
                relevant_count += 1
            elif score is None:
                relevant_count += 1

        relevance_score = relevant_count / max(len(search_results), 1) if search_results else 0.0

        context_text = ""
        for r in search_results:
            content = getattr(r, 'content', str(r))
            if content:
                context_text += " " + content
        if profile_dict:
            items = profile_dict.get("explicit_info", []) + profile_dict.get("implicit_traits", [])
            for item in items:
                if isinstance(item, dict):
                    context_text += " " + item.get("description", "")

        token_estimate = len(context_text) / 1.5

        return ContextQualityResult(
            user_id=user_id,
            total_memories_available=len(memories),
            memories_injected=len(search_results),
            injection_ratio=round(len(search_results) / max(len(memories), 1), 4),
            fence_types_used=fence_types_used,
            context_length_tokens=int(token_estimate),
            relevance_score=round(relevance_score, 4),
        )

    async def run_full_evaluation(self, user_id: str = "test_user") -> Dict[str, Any]:
        print("📊 Running full memory quality evaluation...")

        coverage = await self.evaluate_coverage(user_id)

        test_queries = [
            "我喜欢喝什么？",
            "我的工作是什么？",
            "我有什么爱好？",
            "我最近心情怎么样？",
            "我需要注意什么健康问题？",
        ]

        context_results = []
        for q in test_queries:
            try:
                result = await self.evaluate_context_quality(q, user_id)
                context_results.append({
                    "query": q,
                    "relevance_score": result.relevance_score,
                    "memories_injected": result.memories_injected,
                    "fence_types": result.fence_types_used,
                    "context_tokens": result.context_length_tokens,
                })
            except Exception as e:
                context_results.append({
                    "query": q,
                    "relevance_score": 0.0,
                    "memories_injected": 0,
                    "fence_types": [],
                    "context_tokens": 0,
                })

        avg_relevance = sum(r["relevance_score"] for r in context_results) / len(context_results)
        avg_injected = sum(r["memories_injected"] for r in context_results) / len(context_results)

        return {
            "coverage": {
                "ratio": coverage.coverage_ratio,
                "covered_categories": coverage.covered_categories,
                "total_categories": coverage.total_categories,
                "details": {
                    k: {"covered": v["covered"], "count": v["count"], "importance": v["importance"]}
                    for k, v in coverage.category_details.items()
                },
            },
            "context_quality": {
                "avg_relevance_score": round(avg_relevance, 4),
                "avg_memories_injected": round(avg_injected, 1),
                "per_query": context_results,
            },
            "overall_score": round(
                (coverage.coverage_ratio * 0.4 + avg_relevance * 0.6), 4
            ),
            "recommendations": self._generate_recommendations(coverage, context_results),
        }

    def _generate_recommendations(
        self, coverage: MemoryCoverageResult, context_results: List[Dict]
    ) -> List[str]:
        recs = []

        uncovered = [
            k for k, v in coverage.category_details.items()
            if not v["covered"] and v["importance"] in ("high", "critical")
        ]
        if uncovered:
            recs.append(f"⚠️ Critical/High-importance categories not covered: {', '.join(uncovered)}. "
                       "Consider adding more extraction patterns for these categories.")

        low_relevance = [r for r in context_results if r["relevance_score"] < 0.3]
        if low_relevance:
            queries = [r["query"] for r in low_relevance]
            recs.append(f"⚠️ Low relevance for queries: {', '.join(queries)}. "
                       "Consider tuning retrieval parameters or adding more memories.")

        if coverage.coverage_ratio < 0.5:
            recs.append("⚠️ Coverage ratio below 50%. The memory system may not capture enough user information. "
                       "Consider increasing extraction frequency or adding more memory types.")

        if not recs:
            recs.append("✅ Memory quality looks good! All critical categories covered and relevance scores are healthy.")

        return recs
