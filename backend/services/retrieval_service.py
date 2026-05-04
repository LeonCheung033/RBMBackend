import asyncio
import json
import numpy as np
from typing import List, Dict, Any, Optional

from openai import OpenAI
from config import config
from models import MemoryItem, MemoryLayer
from retrieval import BM25Search, RerankerService, RRFFusion, AgenticRetriever, ForesightGenerator, SearchResult
from fusion.cognee_enhancements import TimeAwareSearch, FactAugmentedIndexer, AbstentionDetector, KnowledgeUpdater
from fusion.cam_graph import CAMGraphBuilder
from fusion.vector_anchored_fusion import VectorAnchoredFusion
from fusion.text_utils import TextTokenizer


class RetrievalService:
    def __init__(self, client: Optional[OpenAI] = None):
        self._client = client
        self._bm25 = BM25Search()
        self._reranker = RerankerService()
        self._rrf = RRFFusion()
        self._vaf = VectorAnchoredFusion()
        self._agentic: Optional[AgenticRetriever] = None
        self._foresight_gen: Optional[ForesightGenerator] = None
        self._time_aware = TimeAwareSearch()
        self._fact_indexer: Optional[FactAugmentedIndexer] = None
        self._abstention = AbstentionDetector()
        self._knowledge_updater: Optional[KnowledgeUpdater] = None
        self._cam_graphs: Dict[str, CAMGraphBuilder] = {}

        if client:
            self._agentic = AgenticRetriever(client)
            self._foresight_gen = ForesightGenerator(client)
            self._fact_indexer = FactAugmentedIndexer(client)
            self._knowledge_updater = KnowledgeUpdater()

    def index_memories(self, memories: List[MemoryItem]):
        self._bm25.index(memories)

    async def hybrid_search(
        self,
        query: str,
        user_memories: List[MemoryItem],
        user_id: str,
        limit: int = 10,
        layer: Optional[MemoryLayer] = None,
        use_agentic: bool = False,
        use_cognee: bool = False,
        use_graph: bool = True,
    ) -> List[SearchResult]:
        if not user_memories:
            return []

        if layer:
            user_memories = [m for m in user_memories if m.layer == layer]

        if not user_memories:
            return []

        bm25_results = self._bm25.search(query, top_k=limit * 3)
        embedding_results = await self._embedding_search(query, user_memories, top_k=limit * 3)

        fused = self._rrf.fuse(
            bm25_results=bm25_results,
            embedding_results=embedding_results,
            bm25_weight=0.4,
            embedding_weight=0.6,
        )

        if use_graph and user_id in self._cam_graphs:
            graph = self._cam_graphs[user_id]
            graph_results = graph.prune_and_grow_search(query, top_k=limit)
            if graph_results:
                fused = self._rrf.fuse(
                    bm25_results=fused,
                    embedding_results=graph_results,
                    bm25_weight=0.5,
                    embedding_weight=0.5,
                )

        if self._reranker:
            try:
                fused = await asyncio.wait_for(
                    self._reranker.rerank(query, fused, top_k=limit),
                    timeout=5.0,
                )
            except asyncio.TimeoutError:
                fused = fused[:limit]

        if use_agentic and self._agentic:
            try:
                agentic_results = await asyncio.wait_for(
                    self._agentic.retrieve(query, user_memories, top_k=limit),
                    timeout=10.0,
                )
                if agentic_results:
                    fused = self._rrf.fuse(
                        bm25_results=fused,
                        embedding_results=agentic_results,
                        bm25_weight=0.4,
                        embedding_weight=0.6,
                    )[:limit]
            except asyncio.TimeoutError:
                pass

        return fused[:limit]

    async def _embedding_search(
        self, query: str, memories: List[MemoryItem], top_k: int = 10
    ) -> List[SearchResult]:
        if not self._client:
            return []
        try:
            resp = self._client.embeddings.create(
                model=config.EMBEDDING_MODEL,
                input=query,
            )
            query_emb = np.array(resp.data[0].embedding)

            memory_embeddings = []
            valid_memories = []
            for m in memories:
                if m.metadata and "embedding" in m.metadata:
                    memory_embeddings.append(np.array(m.metadata["embedding"]))
                    valid_memories.append(m)

            if not memory_embeddings:
                return []

            emb_matrix = np.array(memory_embeddings)
            scores = np.dot(emb_matrix, query_emb) / (
                np.linalg.norm(emb_matrix, axis=1) * np.linalg.norm(query_emb) + 1e-8
            )

            top_indices = np.argsort(scores)[::-1][:top_k]
            return [
                SearchResult(item=valid_memories[idx], score=float(scores[idx]), source="embedding")
                for idx in top_indices
            ]
        except Exception:
            return []

    def rebuild_cam_graph(self, user_id: str, memories: List[MemoryItem]):
        graph = CAMGraphBuilder()
        graph.build_from_memories(memories)
        self._cam_graphs[user_id] = graph

    @property
    def foresight_generator(self) -> Optional[ForesightGenerator]:
        return self._foresight_gen

    @property
    def fact_indexer(self) -> Optional[FactAugmentedIndexer]:
        return self._fact_indexer

    @property
    def knowledge_updater(self) -> Optional[KnowledgeUpdater]:
        return self._knowledge_updater
