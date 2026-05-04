import math
import re
import json
import asyncio
from typing import List, Dict, Optional, Tuple
from dataclasses import dataclass, field
from collections import Counter

import httpx
from openai import OpenAI

from config import config
from models import MemoryItem, MemoryLayer


@dataclass
class SearchResult:
    item: MemoryItem
    score: float
    source: str = ""


class BM25Search:
    def __init__(self, k1: float = 1.5, b: float = 0.75):
        self.k1 = k1
        self.b = b
        self._doc_freqs: Dict[str, int] = Counter()
        self._doc_tokens: Dict[str, List[str]] = {}
        self._avg_dl: float = 0.0
        self._n_docs: int = 0
        self._indexed_ids: set = set()

    def _tokenize(self, text: str, is_query: bool = False) -> List[str]:
        from fusion.text_utils import TextTokenizer
        return TextTokenizer.tokenize_for_bm25(text, is_query=is_query)

    def index(self, memories: List[MemoryItem]):
        self._doc_tokens.clear()
        self._doc_freqs.clear()
        self._indexed_ids.clear()
        self._n_docs = len(memories)
        total_len = 0

        for m in memories:
            tokens = self._tokenize(m.content)
            self._doc_tokens[m.id] = tokens
            total_len += len(tokens)
            seen = set()
            for t in tokens:
                if t not in seen:
                    self._doc_freqs[t] += 1
                    seen.add(t)

        self._avg_dl = total_len / max(self._n_docs, 1)
        self._indexed_ids = {m.id for m in memories}

    def add_document(self, memory: MemoryItem):
        if memory.id in self._indexed_ids:
            return
        tokens = self._tokenize(memory.content)
        self._doc_tokens[memory.id] = tokens
        self._n_docs += 1
        self._indexed_ids.add(memory.id)

        seen = set()
        for t in tokens:
            if t not in seen:
                self._doc_freqs[t] += 1
                seen.add(t)

        total_len = sum(len(v) for v in self._doc_tokens.values())
        self._avg_dl = total_len / max(self._n_docs, 1)

    def remove_document(self, memory_id: str):
        if memory_id not in self._indexed_ids:
            return
        tokens = self._doc_tokens.pop(memory_id, [])
        self._n_docs -= 1
        self._indexed_ids.discard(memory_id)

        for t in set(tokens):
            self._doc_freqs[t] = max(0, self._doc_freqs.get(t, 0) - 1)

        total_len = sum(len(v) for v in self._doc_tokens.values())
        self._avg_dl = total_len / max(self._n_docs, 1)

    def search(self, query: str, memories: List[MemoryItem], limit: int = 20) -> List[SearchResult]:
        if not self._doc_tokens or self._n_docs == 0:
            self.index(memories)

        query_tokens = self._tokenize(query, is_query=True)
        if not query_tokens:
            return []

        memory_map = {m.id: m for m in memories}
        scores: Dict[str, float] = {}

        for token in query_tokens:
            df = self._doc_freqs.get(token, 0)
            if df == 0:
                continue
            idf = math.log((self._n_docs - df + 0.5) / (df + 0.5) + 1.0)

            for doc_id, doc_tokens in self._doc_tokens.items():
                tf = doc_tokens.count(token)
                if tf == 0:
                    continue
                dl = len(doc_tokens)
                numerator = tf * (self.k1 + 1)
                denominator = tf + self.k1 * (1 - self.b + self.b * dl / max(self._avg_dl, 1))
                bm25_score = idf * numerator / denominator
                scores[doc_id] = scores.get(doc_id, 0.0) + bm25_score

        ranked = sorted(scores.items(), key=lambda x: x[1], reverse=True)[:limit]
        return [
            SearchResult(item=memory_map[doc_id], score=score, source="bm25")
            for doc_id, score in ranked
            if doc_id in memory_map
        ]


class RerankerService:
    def __init__(self):
        self._model = config.RERANKER_MODEL
        self._endpoint = config.RERANKER_ENDPOINT
        self._api_key = config.RERANKER_API_KEY

    async def rerank(
        self, query: str, results: List[SearchResult], top_n: int = 10
    ) -> List[SearchResult]:
        if not self._api_key or not results:
            return results[:top_n]

        documents = [r.item.content for r in results]

        try:
            async with httpx.AsyncClient(timeout=30.0) as client:
                resp = await client.post(
                    f"{self._endpoint}/rerank",
                    headers={
                        "Authorization": f"Bearer {self._api_key}",
                        "Content-Type": "application/json",
                    },
                    json={
                        "model": self._model,
                        "query": query,
                        "documents": documents,
                        "top_n": min(top_n, len(documents)),
                        "return_documents": False,
                    },
                )
                resp.raise_for_status()
                data = resp.json()

            reranked = []
            for item in data.get("results", []):
                idx = item.get("index", 0)
                score = item.get("relevance_score", 0.0)
                if idx < len(results):
                    reranked.append(SearchResult(
                        item=results[idx].item,
                        score=score,
                        source="reranker",
                    ))

            reranked.sort(key=lambda x: x.score, reverse=True)
            return reranked[:top_n]

        except Exception as e:
            print(f"⚠️ Reranker failed: {e}, using original order")
            return results[:top_n]


class RRFFusion:
    @staticmethod
    def fuse(
        result_lists: List[List[SearchResult]], k: int = 60, limit: int = 20
    ) -> List[SearchResult]:
        rrf_scores: Dict[str, float] = {}
        item_map: Dict[str, MemoryItem] = {}
        source_map: Dict[str, List[str]] = {}

        for results in result_lists:
            for rank, sr in enumerate(results):
                doc_id = sr.item.id
                if doc_id not in rrf_scores:
                    rrf_scores[doc_id] = 0.0
                    item_map[doc_id] = sr.item
                    source_map[doc_id] = []
                rrf_scores[doc_id] += 1.0 / (k + rank + 1)
                if sr.source not in source_map[doc_id]:
                    source_map[doc_id].append(sr.source)

        ranked = sorted(rrf_scores.items(), key=lambda x: x[1], reverse=True)[:limit]

        return [
            SearchResult(
                item=item_map[doc_id],
                score=score,
                source="+".join(source_map[doc_id]),
            )
            for doc_id, score in ranked
        ]


class AgenticRetriever:
    def __init__(self, client: Optional[OpenAI] = None):
        self._client = client

    async def judge_sufficiency(
        self, query: str, results: List[SearchResult]
    ) -> Tuple[bool, Optional[str]]:
        if not self._client or not results:
            return True, None

        result_texts = "\n".join([
            f"{i+1}. [{r.item.layer.value}] {r.item.content}"
            for i, r in enumerate(results[:5])
        ])

        try:
            resp = self._client.chat.completions.create(
                model=config.LLM_MODEL,
                messages=[
                    {"role": "system", "content": (
                        "You are an information sufficiency assessment assistant.\n"
                        "Based on the user's query and retrieved memories, determine if the information is sufficient.\n"
                        "If sufficient, return JSON: {\"sufficient\": true}\n"
                        "If insufficient, return JSON: {\"sufficient\": false, \"supplement_query\": \"supplementary query content\"}\n"
                        "The supplementary query should approach from a different angle, not repeat the original query.\n"
                        "Output ONLY JSON, no explanations."
                    )},
                    {"role": "user", "content": (
                        f"User query: {query}\n\n"
                        f"Retrieved memories:\n{result_texts}"
                    )},
                ],
                max_tokens=100,
                temperature=0,
            )
            text = resp.choices[0].message.content.strip()
            if text.startswith("```"):
                text = re.sub(r'^```\w*\n?', '', text)
                text = re.sub(r'\n?```$', '', text)
            result = json.loads(text)

            sufficient = result.get("sufficient", True)
            supplement = result.get("supplement_query")
            return sufficient, supplement

        except Exception as e:
            print(f"⚠️ Sufficiency judge failed: {e}")
            return True, None

    async def agentic_search(
        self,
        query: str,
        search_fn,
        reranker: RerankerService,
        max_rounds: int = 2,
        limit: int = 10,
    ) -> List[SearchResult]:
        all_results = []

        current_query = query
        for round_idx in range(max_rounds):
            results = await search_fn(current_query, limit=limit * 2)
            if results:
                all_results.extend(results)

            if round_idx == 0 and len(all_results) > 0:
                reranked = await reranker.rerank(query, all_results, top_n=limit * 2)
                all_results = reranked

            sufficient, supplement = await self.judge_sufficiency(query, all_results[:limit])
            if sufficient or not supplement:
                break

            print(f"🔄 Agentic round {round_idx+1}: supplement query = '{supplement}'")
            current_query = supplement

        seen_ids = set()
        deduped = []
        for r in all_results:
            if r.item.id not in seen_ids:
                seen_ids.add(r.item.id)
                deduped.append(r)

        deduped.sort(key=lambda x: x.score, reverse=True)
        return deduped[:limit]


class ForesightGenerator:
    def __init__(self, client: Optional[OpenAI] = None):
        self._client = client

    async def generate_foresights(
        self, memories: List[MemoryItem], user_id: str
    ) -> List[Dict]:
        if not self._client or not memories:
            return []

        memory_texts = "\n".join([
            f"- [{m.layer.value}] {m.content}"
            for m in memories[-15:]
        ])

        try:
            resp = self._client.chat.completions.create(
                model=config.LLM_MODEL,
                messages=[
                    {"role": "system", "content": (
                        "You are a foresight memory generation assistant. Based on the user's historical memories, predict what information or help the user may need in the future.\n\n"
                        "Generation rules:\n"
                        "1. Make reasonable inferences based on existing memories\n"
                        "2. Predict the user's possible needs, questions, or scenarios\n"
                        "3. Each foresight memory contains: foresight (predicted content), reason (inference basis), "
                        "trigger_scenario (trigger scenario), confidence (confidence 0-1)\n"
                        "4. Generate 1-3 foresight memories\n"
                        "5. Do not fabricate predictions without basis\n\n"
                        "Return a JSON array. Output ONLY JSON."
                    )},
                    {"role": "user", "content": f"User memories:\n{memory_texts}"},
                ],
                max_tokens=400,
                temperature=0.3,
            )
            text = resp.choices[0].message.content.strip()
            if text.startswith("```"):
                text = re.sub(r'^```\w*\n?', '', text)
                text = re.sub(r'\n?```$', '', text)
            results = json.loads(text)

            foresights = []
            for r in results:
                content = r.get("foresight", "").strip()
                if not content:
                    continue
                foresights.append({
                    "content": content,
                    "reason": r.get("reason", ""),
                    "trigger_scenario": r.get("trigger_scenario", ""),
                    "confidence": float(r.get("confidence", 0.5)),
                    "user_id": user_id,
                })
            return foresights

        except Exception as e:
            print(f"⚠️ Foresight generation failed: {e}")
            return []

    def match_foresights(
        self, query: str, foresights: List[MemoryItem], limit: int = 3
    ) -> List[SearchResult]:
        if not foresights:
            return []

        from fusion.text_utils import TextTokenizer
        query_tokens = set(TextTokenizer.tokenize(query))

        scored = []
        for f in foresights:
            f_tokens = set(TextTokenizer.tokenize(f.content))
            overlap = len(query_tokens & f_tokens)
            if overlap > 0:
                score = overlap / max(len(query_tokens), 1)
                meta = f.metadata or {}
                if "confidence" in meta:
                    score *= float(meta["confidence"])
                scored.append(SearchResult(item=f, score=score, source="foresight"))

        scored.sort(key=lambda x: x.score, reverse=True)
        return scored[:limit]
