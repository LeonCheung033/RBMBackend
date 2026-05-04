from datetime import datetime, timedelta
from typing import List, Dict, Any, Optional
from openai import OpenAI

import sys
import os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from models import MemoryItem, MemoryLayer
from config import config


class TimeAwareSearch:
    TIME_KEYWORDS_ZH = {
        "最近": 7, "最近几天": 7, "这周": 7, "本周": 7,
        "最近一周": 7, "这几天": 5,
        "上个月": 30, "上月": 30, "一个月前": 30,
        "最近一个月": 30, "上个月": 30,
        "昨天": 1, "今天": 0, "前天": 2,
        "上周": 7, "上周一": 7, "上周五": 7,
        "今年": 365, "去年": 365,
        "之前": 90, "以前": 90, "过去": 30,
    }

    TIME_KEYWORDS_EN = {
        "recently": 7, "lately": 7, "this week": 7,
        "last week": 7, "yesterday": 1, "today": 0,
        "last month": 30, "past month": 30,
        "this year": 365, "last year": 365,
        "before": 90, "previously": 90, "earlier": 30,
    }

    @classmethod
    def detect_time_scope(cls, query: str) -> Optional[int]:
        all_keywords = {**cls.TIME_KEYWORDS_ZH, **cls.TIME_KEYWORDS_EN}
        query_lower = query.lower()
        for keyword, days in all_keywords.items():
            if keyword in query_lower:
                return days
        return None

    @classmethod
    def filter_by_time(
        cls, memories: List[MemoryItem], max_days_ago: int
    ) -> List[MemoryItem]:
        threshold = datetime.now() - timedelta(days=max_days_ago)
        filtered = []
        for m in memories:
            try:
                created = datetime.fromisoformat(m.created_at)
                if created >= threshold:
                    filtered.append(m)
            except Exception:
                filtered.append(m)
        return filtered

    @classmethod
    def boost_temporal_relevance(
        cls, memories: List[MemoryItem], query: str
    ) -> List[tuple]:
        days = cls.detect_time_scope(query)
        if days is None:
            return [(1.0, m) for m in memories]

        threshold = datetime.now() - timedelta(days=days)
        scored = []
        for m in memories:
            try:
                created = datetime.fromisoformat(m.created_at)
                if created >= threshold:
                    recency_boost = 1.0 + (days / 30) * 0.1
                    scored.append((recency_boost, m))
                else:
                    scored.append((0.5, m))
            except Exception:
                scored.append((0.7, m))
        return scored

    @classmethod
    def compute_decay(cls, created_at: str, half_life_days: float = 30.0) -> float:
        try:
            created = datetime.fromisoformat(created_at)
            age_days = (datetime.now() - created).total_seconds() / 86400
            return 2 ** (-age_days / half_life_days)
        except Exception:
            return 0.5

    @classmethod
    def apply_temporal_scoring(
        cls, memories_with_scores: List[tuple], query: str
    ) -> List[tuple]:
        time_scope = cls.detect_time_scope(query)
        rescored = []
        for score, item in memories_with_scores:
            decay = cls.compute_decay(item.created_at, half_life_days=60.0)
            if time_scope is not None:
                threshold = datetime.now() - timedelta(days=time_scope)
                try:
                    created = datetime.fromisoformat(item.created_at)
                    if created >= threshold:
                        temporal_boost = 1.5
                    else:
                        temporal_boost = 0.3
                except Exception:
                    temporal_boost = 1.0
            else:
                temporal_boost = 1.0

            if item.layer == MemoryLayer.SEMANTIC:
                decay = max(decay, 0.7)

            final_score = score * temporal_boost * (0.3 + 0.7 * decay)
            rescored.append((final_score, item))

        rescored.sort(key=lambda x: x[0], reverse=True)
        return rescored


class FactAugmentedIndexer:
    def __init__(self, client: Optional[OpenAI] = None):
        self._client = client

    async def extract_facts(self, content: str) -> List[str]:
        if not self._client:
            return self._simple_fact_extract(content)

        try:
            resp = self._client.chat.completions.create(
                model=config.LLM_MODEL,
                messages=[
                    {"role": "system", "content": (
                        "You are an information extraction assistant. Extract key facts from the given memory content. "
                        "Each fact should be a concise noun phrase (e.g. 'iced Americano', 'backend developer', 'orange tabby cat'). "
                        "Do NOT use key=value format. Output only the fact list, comma-separated, no explanations. "
                        "IMPORTANT: ALL output MUST be in English."
                    )},
                    {"role": "user", "content": content},
                ],
                max_tokens=100,
                temperature=0,
            )
            text = resp.choices[0].message.content.strip()
            facts = [f.strip() for f in text.split(",") if f.strip()]
            return facts[:8]
        except Exception:
            return self._simple_fact_extract(content)

    def _simple_fact_extract(self, content: str) -> List[str]:
        import re
        patterns = [
            r'likes?\s+([^\s,.]+)',
            r'dislikes?\s+([^\s,.]+)',
            r'is\s+a\s+([^\s,.]+)',
            r'named?\s+([^\s,.]+)',
            r'lives?\s+in\s+([^\s,.]+)',
            r'has\s+a?\s*([^\s,.]+)',
            r'allerg\w+\s+to\s+([^\s,.]+)',
        ]
        facts = []
        for p in patterns:
            matches = re.findall(p, content, re.IGNORECASE)
            facts.extend(matches)
        return list(set(facts))[:5]

    async def expand_search_keys(self, content: str, facts: List[str]) -> List[str]:
        if not self._client:
            return facts

        try:
            resp = self._client.chat.completions.create(
                model=config.LLM_MODEL,
                messages=[
                    {"role": "system", "content": (
                        "Given memory content and extracted facts, generate 5 synonym/related search keywords "
                        "to improve search recall. Output ONLY the keyword list, comma-separated. ALL keywords MUST be in English."
                    )},
                    {"role": "user", "content": f"Memory: {content}\nFacts: {', '.join(facts)}"},
                ],
                max_tokens=80,
                temperature=0.3,
            )
            text = resp.choices[0].message.content.strip()
            expanded = [k.strip() for k in text.split(",") if k.strip()]
            return list(set(facts + expanded))[:10]
        except Exception:
            return facts


class AbstentionDetector:
    RELEVANCE_THRESHOLD = 0.15

    @classmethod
    def should_abstain(
        cls, query: str, results: List[MemoryItem], min_score: float = 0.15
    ) -> bool:
        if not results:
            return True

        max_score = max((r.score or 0) for r in results)
        if max_score < min_score:
            return True

        return False

    @classmethod
    async def llm_abstain_check(
        cls, query: str, results: List[MemoryItem], client: Optional[OpenAI] = None
    ) -> bool:
        if not client or not results:
            return not results

        try:
            contents = "\n".join([f"- {r.content}" for r in results[:3]])
            resp = client.chat.completions.create(
                model=config.LLM_MODEL,
                messages=[
                    {"role": "system", "content": (
                        "Determine whether the following memory content can answer the user's query. "
                        "If the memory content is completely unrelated to the query, answer ABSTAIN. "
                        "If there is any relevant content, answer ANSWER. Output only one word."
                    )},
                    {"role": "user", "content": f"Query: {query}\nMemories:\n{contents}"},
                ],
                max_tokens=5,
                temperature=0,
            )
            answer = resp.choices[0].message.content.strip().upper()
            return "ABSTAIN" in answer
        except Exception:
            return cls.should_abstain(query, results)


class KnowledgeUpdater:
    @classmethod
    def detect_update_keywords(cls, content: str) -> bool:
        update_signals = [
            "换了", "改成", "不再", "现在", "更新", "变更",
            "搬到了", "换成了", "变成了", "改成了",
            "changed", "updated", "now", "switched", "moved to",
        ]
        content_lower = content.lower()
        return any(sig in content_lower for sig in update_signals)

    @classmethod
    async def find_conflicting_memories(
        cls, content: str, existing_memories: List[MemoryItem],
        client: Optional[OpenAI] = None,
    ) -> List[MemoryItem]:
        if not client:
            return cls._simple_conflict_detect(content, existing_memories)

        try:
            existing_text = "\n".join([f"[{m.id}] {m.content}" for m in existing_memories[:10]])
            resp = client.chat.completions.create(
                model=config.LLM_MODEL,
                messages=[
                    {"role": "system", "content": (
                        "判断新记忆是否与已有记忆矛盾。"
                        "输出矛盾的已有记忆ID列表，用逗号分隔。"
                        "如果没有矛盾，输出 NONE。"
                    )},
                    {"role": "user", "content": f"新记忆: {content}\n已有记忆:\n{existing_text}"},
                ],
                max_tokens=50,
                temperature=0,
            )
            answer = resp.choices[0].message.content.strip()
            if "NONE" in answer.upper():
                return []
            conflict_ids = [cid.strip() for cid in answer.split(",")]
            return [m for m in existing_memories if m.id in conflict_ids]
        except Exception:
            return cls._simple_conflict_detect(content, existing_memories)

    @classmethod
    def _simple_conflict_detect(
        cls, content: str, memories: List[MemoryItem]
    ) -> List[MemoryItem]:
        if not cls.detect_update_keywords(content):
            return []

        import re
        content_keywords = set(re.findall(r'[\u4e00-\u9fff]+|[a-zA-Z]{3,}', content))
        conflicts = []
        for m in memories:
            m_keywords = set(re.findall(r'[\u4e00-\u9fff]+|[a-zA-Z]{3,}', m.content))
            overlap = len(content_keywords & m_keywords)
            if overlap >= 2:
                conflicts.append(m)
        return conflicts
