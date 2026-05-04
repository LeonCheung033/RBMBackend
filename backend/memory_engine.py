import asyncio
import hashlib
import json
import re
import os
import sqlite3
import threading
import numpy as np
from datetime import datetime, timedelta
from typing import Optional, List, Dict, Any

from openai import OpenAI

from models import MemoryLayer, MemoryItem, MemoryType, GraphNode, GraphEdge, GraphData
from config import config
from fusion.cognee_enhancements import (
    TimeAwareSearch, FactAugmentedIndexer, AbstentionDetector, KnowledgeUpdater
)
from fusion.text_utils import TextTokenizer, EntityNormalizer, EdgeLabelInferencer
from memory_policy import MemoryDeduplicator, MemoryWritePolicy
from retrieval import BM25Search, RerankerService, RRFFusion, AgenticRetriever, ForesightGenerator, SearchResult
from fusion.memory_types import (
    MEMORY_TYPE_CONFIG, memory_type_to_layer, layer_to_memory_type,
)
from fusion.extraction_scheduler import ExtractionScheduler
from fusion.context_fencing import ContextFencing
from fusion.forgetting_engine import ForgettingEngine, ForgettingMode
from fusion.profile_engine import ProfileEngine
from fusion.skill_engine import SkillEngine
from fusion.security import SecurityScanner
from fusion.vector_anchored_fusion import VectorAnchoredFusion
from fusion.graph_retriever import GraphRetriever, graph_retriever
from fusion.cam_graph import CAMGraphBuilder, ENTITY_TYPE_COLORS


class MemoryEngine:
    COGNEE_TIMEOUT = 3.0
    RERANKER_TIMEOUT = 5.0
    LLM_TIMEOUT = 8.0

    def __init__(self):
        self._initialized = False
        self._memory_index: Dict[str, MemoryItem] = {}
        self._fact_index: Dict[str, List[str]] = {}
        self._client: Optional[OpenAI] = None
        self._cognee_available = False
        self._cognee_db_ready = False
        self._fact_indexer: Optional[FactAugmentedIndexer] = None
        self._db: Optional[sqlite3.Connection] = None
        self._write_policy: Optional[MemoryWritePolicy] = None
        self._bm25: Optional[BM25Search] = None
        self._reranker: Optional[RerankerService] = None
        self._agentic: Optional[AgenticRetriever] = None
        self._foresight_gen: Optional[ForesightGenerator] = None
        self._vaf: Optional[VectorAnchoredFusion] = None
        self._forgetting_engine: Optional[ForgettingEngine] = None
        self._profile_engine: Optional[ProfileEngine] = None
        self._skill_engine: Optional[SkillEngine] = None
        self._extraction_scheduler: Optional[ExtractionScheduler] = None
        self._global_round: int = 0

    def _init_db(self):
        os.makedirs(os.path.dirname(config.SQLITE_PATH), exist_ok=True)
        self._db = sqlite3.connect(config.SQLITE_PATH, check_same_thread=False)
        self._db_lock = threading.Lock()
        self._db.execute("PRAGMA journal_mode=WAL")
        self._db.execute("""
            CREATE TABLE IF NOT EXISTS memories (
                id TEXT PRIMARY KEY,
                content TEXT NOT NULL,
                layer TEXT NOT NULL,
                user_id TEXT NOT NULL,
                created_at TEXT NOT NULL,
                metadata TEXT,
                memory_type TEXT,
                importance REAL DEFAULT 0.5,
                retrieval_count INTEGER DEFAULT 0,
                last_retrieved TEXT,
                forgetting_score REAL DEFAULT 0.0,
                birth_round INTEGER DEFAULT 0,
                retrieval_history TEXT
            )
        """)
        self._db.execute("""
            CREATE TABLE IF NOT EXISTS fact_index (
                memory_id TEXT PRIMARY KEY,
                facts TEXT NOT NULL,
                FOREIGN KEY (memory_id) REFERENCES memories(id)
            )
        """)
        self._db.execute("""
            CREATE TABLE IF NOT EXISTS profiles (
                user_id TEXT PRIMARY KEY,
                profile_data TEXT NOT NULL,
                last_updated TEXT
            )
        """)
        self._db.execute("""
            CREATE TABLE IF NOT EXISTS skills (
                id TEXT PRIMARY KEY,
                user_id TEXT NOT NULL,
                name TEXT NOT NULL,
                description TEXT,
                content TEXT,
                confidence REAL DEFAULT 0.5,
                maturity_score REAL DEFAULT 0.0,
                usage_count INTEGER DEFAULT 0,
                created_at TEXT
            )
        """)
        self._db.commit()

    def _save_to_db(self, item: MemoryItem, facts: List[str]):
        if not self._db:
            return
        self._db.execute(
            "INSERT OR REPLACE INTO memories VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
            (item.id, item.content, item.layer.value, item.user_id,
             item.created_at, json.dumps(item.metadata, ensure_ascii=False),
             item.memory_type, item.importance, item.retrieval_count,
             item.last_retrieved, item.forgetting_score, item.birth_round,
             json.dumps(item.retrieval_history))
        )
        self._db.execute(
            "INSERT OR REPLACE INTO fact_index VALUES (?, ?)",
            (item.id, json.dumps(facts, ensure_ascii=False))
        )
        self._db.commit()

    def _delete_from_db(self, memory_id: str):
        if not self._db:
            return
        self._db.execute("DELETE FROM memories WHERE id = ?", (memory_id,))
        self._db.execute("DELETE FROM fact_index WHERE memory_id = ?", (memory_id,))
        self._db.commit()

    def _load_from_db(self):
        if not self._db:
            return
        cursor = self._db.execute(
            "SELECT id, content, layer, user_id, created_at, metadata, "
            "memory_type, importance, retrieval_count, last_retrieved, "
            "forgetting_score, birth_round, retrieval_history FROM memories"
        )
        for row in cursor:
            retrieval_hist = []
            try:
                retrieval_hist = json.loads(row[12]) if row[12] else []
            except Exception:
                retrieval_hist = []

            item = MemoryItem(
                id=row[0], content=row[1], layer=MemoryLayer(row[2]),
                user_id=row[3], created_at=row[4],
                metadata=json.loads(row[5]) if row[5] else None,
                memory_type=row[6],
                importance=row[7] if row[7] is not None else 0.5,
                retrieval_count=row[8] if row[8] is not None else 0,
                last_retrieved=row[9],
                forgetting_score=row[10] if row[10] is not None else 0.0,
                birth_round=row[11] if row[11] is not None else 0,
                retrieval_history=retrieval_hist,
            )
            self._memory_index[item.id] = item
        cursor = self._db.execute("SELECT memory_id, facts FROM fact_index")
        for row in cursor:
            self._fact_index[row[0]] = json.loads(row[1])
        print(f"✅ Loaded {len(self._memory_index)} memories from SQLite")

    def _load_profiles_from_db(self):
        if not self._db:
            return
        try:
            cursor = self._db.execute("SELECT user_id, profile_data FROM profiles")
            for row in cursor:
                user_id = row[0]
                profile_data = json.loads(row[1])
                from fusion.profile_engine import ProfileMemory, ProfileItem
                profile = ProfileMemory(user_id=user_id)
                for item_data in profile_data.get("explicit_info", []):
                    profile.explicit_info.append(ProfileItem(**item_data))
                for item_data in profile_data.get("implicit_traits", []):
                    profile.implicit_traits.append(ProfileItem(**item_data))
                profile.last_updated = profile_data.get("last_updated", "")
                self._profile_engine.set_profile(user_id, profile)
            print(f"✅ Loaded profiles from SQLite")
        except Exception as e:
            print(f"⚠️ Profile loading failed: {e}")

    def _save_profile_to_db(self, user_id: str):
        if not self._db or not self._profile_engine:
            return
        profile = self._profile_engine.get_profile(user_id)
        try:
            self._db.execute(
                "INSERT OR REPLACE INTO profiles VALUES (?, ?, ?)",
                (user_id, json.dumps(profile.to_dict(), ensure_ascii=False),
                 profile.last_updated)
            )
            self._db.commit()
        except Exception as e:
            print(f"⚠️ Profile save failed: {e}")

    def _load_skills_from_db(self):
        if not self._db:
            return
        try:
            cursor = self._db.execute(
                "SELECT id, user_id, name, description, content, confidence, "
                "maturity_score, usage_count, created_at FROM skills"
            )
            from fusion.skill_engine import SkillItem
            for row in cursor:
                skill = SkillItem(
                    id=row[0], user_id=row[1], name=row[2],
                    description=row[3] or "", content=row[4] or "",
                    confidence=row[5] or 0.5, maturity_score=row[6] or 0.0,
                    usage_count=row[7] or 0, created_at=row[8] or "",
                )
                self._skill_engine._get_user_skills(row[1]).append(skill)
            print(f"✅ Loaded skills from SQLite")
        except Exception as e:
            print(f"⚠️ Skill loading failed: {e}")

    def _save_skill_to_db(self, skill):
        if not self._db:
            return
        try:
            self._db.execute(
                "INSERT OR REPLACE INTO skills VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)",
                (skill.id, skill.user_id, skill.name, skill.description,
                 skill.content, skill.confidence, skill.maturity_score,
                 skill.usage_count, skill.created_at)
            )
            self._db.commit()
        except Exception as e:
            print(f"⚠️ Skill save failed: {e}")

    async def initialize(self):
        if self._initialized:
            return

        from services.repository import memory_repository
        memory_repository.initialize()
        self._db = memory_repository.db
        self._db_lock = memory_repository.lock

        loaded = memory_repository.load_all_memories()
        for item in loaded:
            self._memory_index[item.id] = item
        fact_idx = memory_repository.load_fact_index()
        self._fact_index.update(fact_idx)
        print(f"✅ Loaded {len(self._memory_index)} memories from SQLite")

        self._client = OpenAI(
            api_key=config.OPENAI_API_KEY,
            base_url=config.OPENAI_BASE_URL,
        )

        from services.retrieval_service import RetrievalService
        from services.extraction_service import ExtractionService
        self._retrieval_service = RetrievalService(self._client)
        self._extraction_service = ExtractionService(self._client)

        self._fact_indexer = FactAugmentedIndexer(self._client)
        self._write_policy = MemoryWritePolicy(self._client)
        self._bm25 = BM25Search(k1=config.BM25_K1, b=config.BM25_B)
        self._reranker = RerankerService()
        self._agentic = AgenticRetriever(self._client)
        self._foresight_gen = ForesightGenerator(self._client)
        self._vaf = VectorAnchoredFusion(alpha=config.VAF_ALPHA, saturation_k=config.VAF_SATURATION_K)
        self._forgetting_engine = ForgettingEngine(max_memories=config.MAX_MEMORIES_PER_USER)
        self._profile_engine = ProfileEngine(self._client)
        self._skill_engine = SkillEngine(self._client)
        self._extraction_scheduler = ExtractionScheduler()
        self._cam_graph_builder = CAMGraphBuilder(self._client)

        self._load_profiles_from_db()
        self._load_skills_from_db()

        await self._init_cognee()

        self._initialized = True
        status_parts = ["✅ Memory engine initialized (Fusion)"]
        status_parts.append(f"  SQLite: {len(self._memory_index)} memories")
        status_parts.append(f"  Cognee: {'✅ available' if self._cognee_available else '⚠️ not available'}")
        status_parts.append(f"  Reranker: {config.RERANKER_MODEL}")
        status_parts.append(f"  VAF: alpha={config.VAF_ALPHA}, saturation_k={config.VAF_SATURATION_K}")
        status_parts.append(f"  Forgetting: {config.DEFAULT_FORGETTING_MODE} mode, max={config.MAX_MEMORIES_PER_USER}")
        status_parts.append(f"  Profile: max_items={config.PROFILE_MAX_ITEMS}")
        status_parts.append(f"  Skill: min_quality={config.SKILL_MIN_QUALITY_SCORE}")
        print("\n".join(status_parts))

    async def _init_cognee(self):
        try:
            import cognee

            try:
                from cognee.infrastructure.databases.vector.embeddings.OpenAICompatibleEmbeddingEngine import (
                    OpenAICompatibleEmbeddingEngine,
                )
                if not hasattr(OpenAICompatibleEmbeddingEngine, "max_completion_tokens"):
                    OpenAICompatibleEmbeddingEngine.max_completion_tokens = 512
                    print("✅ Patched OpenAICompatibleEmbeddingEngine.max_completion_tokens")
                if not hasattr(OpenAICompatibleEmbeddingEngine, "tokenizer"):
                    OpenAICompatibleEmbeddingEngine.tokenizer = None
                    print("✅ Patched OpenAICompatibleEmbeddingEngine.tokenizer")
            except ImportError:
                pass

            import glob
            pkl_files = glob.glob(os.path.join(config.COGNEE_SYSTEM_DIR, "databases", "**", "*.pkl"), recursive=True)
            for f in pkl_files:
                try:
                    os.remove(f)
                except Exception:
                    pass
            if pkl_files:
                print(f"🧹 Cleaned {len(pkl_files)} Kuzu lock files")

            cognee.config.set_llm_api_key(config.OPENAI_API_KEY)
            cognee.config.set_llm_provider("openai")
            cognee.config.set_llm_model(config.COGNEE_LLM_MODEL)
            cognee.config.set_llm_endpoint(config.OPENAI_BASE_URL)

            try:
                await asyncio.wait_for(cognee.prune.prune_data(), timeout=5.0)
                await asyncio.wait_for(cognee.prune.prune_system(metadata=True), timeout=5.0)
            except asyncio.TimeoutError:
                print("⚠️ Cognee prune timed out, continuing anyway")
            except Exception:
                pass

            self._cognee_available = True
            self._cognee_db_ready = False
            print(f"✅ Cognee initialized → {config.COGNEE_SYSTEM_DIR}")
        except ImportError:
            self._cognee_available = False
            print("⚠️ Cognee not installed, graph search unavailable")
        except Exception as e:
            self._cognee_available = False
            print(f"⚠️ Cognee init failed ({e}), graph search unavailable")

    async def _ensure_cognee_db(self):
        if not self._cognee_available or self._cognee_db_ready:
            return self._cognee_db_ready

        try:
            import cognee
            if not self._memory_index:
                return False

            sample = list(self._memory_index.values())[:1]
            for item in sample:
                tagged = f"[{item.layer.value}][user:{item.user_id}] {item.content}"
                await asyncio.wait_for(cognee.add(tagged), timeout=self.COGNEE_TIMEOUT)
                await asyncio.wait_for(cognee.cognify(), timeout=self.COGNEE_TIMEOUT)

            self._cognee_db_ready = True
            print("✅ Cognee database initialized with seed data")
            return True
        except asyncio.TimeoutError:
            print("⚠️ Cognee DB init timed out, will retry later")
            return False
        except Exception as e:
            print(f"⚠️ Cognee DB init failed: {e}")
            return False

    def _generate_id(self, content: str, user_id: str) -> str:
        raw = f"{user_id}:{content}:{datetime.now().isoformat()}"
        return hashlib.md5(raw.encode()).hexdigest()[:12]

    def _layer_color(self, layer: MemoryLayer) -> str:
        colors = {
            MemoryLayer.EPISODIC: "#FF6B6B",
            MemoryLayer.SEMANTIC: "#4ECDC4",
            MemoryLayer.MULTIMODAL: "#FFE66D",
            MemoryLayer.FORESIGHT: "#9B59B6",
        }
        return colors.get(layer, "#95E1D3")

    async def add_memory(
        self,
        content: str,
        user_id: str = "default_user",
        layer: MemoryLayer = MemoryLayer.EPISODIC,
        metadata: Optional[Dict[str, Any]] = None,
        skip_dedup: bool = False,
        skip_cognee: bool = False,
        memory_type: Optional[str] = None,
        importance: Optional[float] = None,
        skip_knowledge_update: bool = False,
        skip_security_scan: bool = False,
    ) -> MemoryItem:
        if not skip_security_scan:
            content, threat = SecurityScanner.scan_and_sanitize(content, config.MEMORY_CHAR_LIMIT)
            if threat:
                print(f"⚠️ Memory content sanitized: {threat}")

        if not skip_dedup and self._write_policy:
            should_write, reason = self._write_policy.should_write(content, user_id)
            if not should_write:
                print(f"⏭️ 跳过写入: {reason} | {content[:40]}...")
                return None

            user_memories = [m for m in self._memory_index.values() if m.user_id == user_id]
            dedup_result = self._write_policy.check_dedup(content, user_memories)
            if dedup_result.is_duplicate:
                print(f"⏭️ 跳过重复记忆: {content[:40]}... (相似度={dedup_result.similarity:.2f})")
                return None

        memory_id = self._generate_id(content, user_id)

        if not skip_knowledge_update and KnowledgeUpdater.detect_update_keywords(content):
            user_memories = [m for m in self._memory_index.values() if m.user_id == user_id]
            try:
                conflicts = await asyncio.wait_for(
                    KnowledgeUpdater.find_conflicting_memories(content, user_memories, self._client),
                    timeout=self.LLM_TIMEOUT,
                )
                if conflicts:
                    for c in conflicts:
                        if c.id in self._memory_index:
                            old_content = self._memory_index[c.id].content
                            self._memory_index[c.id] = self._memory_index[c.id].model_copy(
                                update={
                                    "content": f"[已更新] {old_content} → {content}",
                                    "metadata": {
                                        **(self._memory_index[c.id].metadata or {}),
                                        "superseded_by": memory_id,
                                        "updated_at": datetime.now().isoformat(),
                                    },
                                }
                            )
                            print(f"🔄 Knowledge update detected, superseded: {c.id}")
            except (asyncio.TimeoutError, Exception) as e:
                print(f"⚠️ Conflict detection skipped: {e}")

        mt = memory_type
        if mt is None:
            mt = layer_to_memory_type(layer, metadata).value

        if importance is None:
            mt_enum = None
            try:
                mt_enum = MemoryType(mt)
            except ValueError:
                mt_enum = MemoryType.EPISODIC
            importance = MEMORY_TYPE_CONFIG.get(mt_enum, {}).get("default_importance", 0.5)

        persist_to_cognee = False
        try:
            mt_enum = MemoryType(mt)
            persist_to_cognee = MEMORY_TYPE_CONFIG.get(mt_enum, {}).get("persist_to_cognee", False)
        except ValueError:
            pass

        if not skip_cognee and self._cognee_available and persist_to_cognee:
            asyncio.create_task(self._background_cognee_add(content, layer, user_id))

        facts = []
        if self._fact_indexer and self._client:
            asyncio.create_task(self._background_fact_extract(memory_id, content))

        self._global_round += 1
        birth_round = self._global_round

        item = MemoryItem(
            id=memory_id,
            content=content,
            layer=layer,
            user_id=user_id,
            created_at=datetime.now().isoformat(),
            metadata=metadata or {"layer": layer.value, "facts": [], "expanded_keys": []},
            memory_type=mt,
            importance=importance,
            retrieval_count=0,
            birth_round=birth_round,
            retrieval_history=[],
        )
        self._memory_index[memory_id] = item
        self._fact_index[memory_id] = []
        self._save_to_db(item, [])

        if self._write_policy:
            self._write_policy.record_write(user_id)

        asyncio.create_task(self._background_graph_update(item))

        await self._run_forgetting(user_id)

        print(f"📝 Memory added [{layer.value}/{mt}] importance={importance:.2f}: {content[:60]}...")
        return item

    async def _run_forgetting(self, user_id: str):
        if not self._forgetting_engine:
            return
        user_memories = [m for m in self._memory_index.values() if m.user_id == user_id]
        if len(user_memories) <= config.MAX_MEMORIES_PER_USER:
            return

        memory_dicts = []
        for m in user_memories:
            memory_dicts.append({
                "id": m.id,
                "memory_type": m.memory_type or "episodic",
                "birth_round": m.birth_round,
                "retrieval_history": m.retrieval_history or [],
                "importance": m.importance,
            })

        scores = self._forgetting_engine.compute_all_scores(
            memory_dicts, self._global_round,
        )
        keep_ids, prune_ids = self._forgetting_engine.prune(scores)

        for pid in prune_ids:
            if pid in self._memory_index:
                old = self._memory_index[pid]
                if old.memory_type in (None, "episodic"):
                    summary_content = f"[Summary degraded] {old.content[:100]}"
                    await self.add_memory(
                        content=summary_content,
                        user_id=user_id,
                        layer=MemoryLayer.EPISODIC,
                        memory_type="summary",
                        importance=old.importance * 0.5,
                        skip_dedup=True,
                        skip_knowledge_update=True,
                    )
                self._delete_from_db(pid)
                del self._memory_index[pid]
                self._fact_index.pop(pid, None)

        if prune_ids:
            print(f"🗑️ Pruned {len(prune_ids)} memories for {user_id}")

    async def _background_cognee_add(self, content: str, layer: MemoryLayer, user_id: str):
        pass

    async def _background_fact_extract(self, memory_id: str, content: str):
        try:
            facts = await asyncio.wait_for(
                self._fact_indexer.extract_facts(content),
                timeout=self.LLM_TIMEOUT,
            )
            if facts:
                self._fact_index[memory_id] = facts
                if memory_id in self._memory_index:
                    meta = self._memory_index[memory_id].metadata or {}
                    meta["extracted_facts"] = facts
                    self._memory_index[memory_id] = self._memory_index[memory_id].model_copy(
                        update={"metadata": meta}
                    )
                asyncio.create_task(self._background_expand_keys(memory_id, content, facts))
                asyncio.create_task(self._background_graph_update_facts(memory_id, facts))
        except (asyncio.TimeoutError, Exception) as e:
            print(f"⚠️ Background fact_extract skipped: {e}")

    async def _background_graph_update(self, item: MemoryItem):
        try:
            await asyncio.to_thread(
                self._cam_graph_builder.add_memory_to_graph,
                item, self._fact_index.get(item.id, []), item.user_id,
            )
        except Exception:
            pass

    async def _background_graph_update_facts(self, memory_id: str, facts: List[str]):
        try:
            if memory_id in self._memory_index:
                item = self._memory_index[memory_id]
                G = self._cam_graph_builder._graph_store.get(item.user_id)
                if G and G.has_node(memory_id):
                    for ent_id in list(G.neighbors(memory_id)):
                        if G.nodes[ent_id].get("node_type") == "entity":
                            G.remove_edge(memory_id, ent_id)
                    cleaned = [EntityNormalizer.clean_entity(k) for k in facts]
                    entities = [k for k in cleaned if not EntityNormalizer.is_noisy_entity(k)]
                    for ent in entities:
                        canonical = EntityNormalizer.normalize(ent)
                        ent_id = f"entity_{hashlib.md5(canonical.lower().encode()).hexdigest()[:8]}"
                        if not G.has_node(ent_id):
                            G.add_node(
                                ent_id,
                                node_type="entity",
                                label=canonical,
                                content=canonical,
                                entity_type="CONCEPT",
                                color=ENTITY_TYPE_COLORS["DEFAULT"],
                                level=0,
                            )
                        G.add_edge(memory_id, ent_id, edge_type="mentions", weight=1.0)
                    self._cam_graph_builder._invalidate_cache(item.user_id)
        except Exception:
            pass

    async def _background_expand_keys(self, memory_id: str, content: str, facts: List[str]):
        try:
            expanded_keys = await asyncio.wait_for(
                self._fact_indexer.expand_search_keys(content, facts),
                timeout=self.LLM_TIMEOUT,
            )
            if memory_id in self._memory_index:
                meta = self._memory_index[memory_id].metadata or {}
                meta["expanded_keys"] = expanded_keys
                self._memory_index[memory_id] = self._memory_index[memory_id].model_copy(
                    update={"metadata": meta}
                )
                self._save_to_db(self._memory_index[memory_id], facts)
        except (asyncio.TimeoutError, Exception) as e:
            print(f"⚠️ Background expand_keys skipped: {e}")

    async def search_memory(
        self,
        query: str,
        user_id: str = "default_user",
        limit: int = 10,
        layer: Optional[MemoryLayer] = None,
        use_agentic: bool = True,
        use_vaf: bool = True,
        use_graph: bool = True,
        use_cognee: bool = True,
    ) -> List[MemoryItem]:
        return await self._hybrid_search(query, user_id, limit, layer, use_agentic, use_vaf, use_graph, use_cognee)

    async def search(
        self,
        query: str,
        user_id: str = "default_user",
        limit: int = 10,
        method: str = "agentic",
    ) -> List[MemoryItem]:
        user_memories = [m for m in self._memory_index.values() if m.user_id == user_id]
        if not user_memories:
            return []

        if method == "bm25_only":
            self._bm25.index(user_memories)
            results = self._bm25.search(query, user_memories, limit=limit)
            return [r.item for r in results]

        elif method == "keyword_only":
            results = await self._keyword_search(query, user_memories, limit=limit)
            return [r.item for r in results]

        elif method == "hybrid_vaf":
            return await self._hybrid_search(query, user_id, limit, use_agentic=False, use_vaf=True)

        elif method == "hybrid_rrf":
            return await self._hybrid_search(query, user_id, limit, use_agentic=False, use_vaf=False)

        elif method == "agentic":
            return await self._hybrid_search(query, user_id, limit, use_agentic=True, use_vaf=True)

        else:
            return await self._hybrid_search(query, user_id, limit, use_agentic=True, use_vaf=True)

    async def _cognee_search(self, query: str, user_id: str, limit: int) -> List[SearchResult]:
        if not self._cognee_available:
            return []

        if not self._cognee_db_ready:
            await self._ensure_cognee_db()
            if not self._cognee_db_ready:
                return []

        try:
            import cognee
            cognee_results = await asyncio.wait_for(
                cognee.search(query),
                timeout=self.COGNEE_TIMEOUT,
            )

            results = []
            for i, result in enumerate(cognee_results[:limit]):
                if hasattr(result, "search_result"):
                    texts = result.search_result
                    result_text = " ".join(str(t) for t in texts) if isinstance(texts, list) else str(texts)
                else:
                    result_text = str(result)

                if not result_text or len(result_text.strip()) < 5:
                    continue
                if f"[user:{user_id}]" not in result_text and f"user:{user_id}" not in result_text:
                    continue

                detected_layer = MemoryLayer.EPISODIC
                if "[semantic]" in result_text.lower():
                    detected_layer = MemoryLayer.SEMANTIC
                elif "[multimodal]" in result_text.lower():
                    detected_layer = MemoryLayer.MULTIMODAL

                clean_text = result_text
                for tag in [f"[{detected_layer.value}]", f"[user:{user_id}]"]:
                    clean_text = clean_text.replace(tag, "").strip()

                local_match = None
                for m in self._memory_index.values():
                    if m.user_id == user_id and clean_text and m.content in clean_text:
                        local_match = m
                        break

                item = local_match or MemoryItem(
                    id=f"cognee_{i}",
                    content=clean_text,
                    layer=detected_layer,
                    user_id=user_id,
                    created_at=datetime.now().isoformat(),
                )
                score = 1.0 / (i + 1)
                results.append(SearchResult(item=item, score=score, source="cognee"))

            return results
        except asyncio.TimeoutError:
            print("⚠️ Cognee search timed out, skipping")
            return []
        except Exception as e:
            print(f"⚠️ Cognee search failed: {e}")
            return []

    async def _hybrid_search(
        self,
        query: str,
        user_id: str,
        limit: int,
        layer: Optional[MemoryLayer] = None,
        use_agentic: bool = True,
        use_vaf: bool = True,
        use_graph: bool = True,
        use_cognee: bool = True,
    ) -> List[MemoryItem]:
        import time as _t
        _t0 = _t.time()

        user_memories = [m for m in self._memory_index.values() if m.user_id == user_id]
        if not user_memories:
            return []

        if layer:
            user_memories = [m for m in user_memories if m.layer == layer]

        # ── Stage 1: Sparse retrieval (BM25) ──
        self._bm25.index(user_memories)
        bm25_results = self._bm25.search(query, user_memories, limit=limit * 3)
        _t1 = _t.time()

        # ── Stage 2: Dense retrieval (Embedding) ──
        embedding_results = []
        if self._client and user_memories:
            try:
                embedding_results = await asyncio.wait_for(
                    self._embedding_search(query, user_memories, limit=limit * 2),
                    timeout=5.0,
                )
            except (asyncio.TimeoutError, Exception):
                embedding_results = []
        _t2 = _t.time()

        # ── Stage 3: Graph retrieval (CAM Prune-and-Grow) ──
        graph_results = []
        if use_graph:
            try:
                graph_search_results = await asyncio.wait_for(
                    asyncio.to_thread(
                        self._cam_graph_builder.prune_and_grow_search,
                        query, None, None, user_id, limit * 2, 0, 0, True,
                    ),
                    timeout=5.0,
                )
                memory_map = {m.id: m for m in user_memories}
                for gsr in graph_search_results:
                    mid = gsr.get("id", "")
                    if mid in memory_map:
                        graph_results.append(SearchResult(
                            item=memory_map[mid],
                            score=gsr.get("graph_score", gsr.get("importance", 0.5)),
                            source="graph",
                        ))
            except asyncio.TimeoutError:
                pass
            except Exception:
                pass
        _t3 = _t.time()

        print(f"⏱️ hybrid_search: bm25={_t1-_t0:.2f}s({len(bm25_results)}), dense={_t2-_t1:.2f}s({len(embedding_results)}), graph={_t3-_t2:.2f}s({len(graph_results)})")

        # ── Stage 4: RRF Fusion (sparse + dense + graph) ──
        result_lists = [bm25_results, embedding_results]
        if graph_results:
            result_lists.append(graph_results)
        fused = RRFFusion.fuse(result_lists, k=config.RRF_K, limit=limit * 3)

        time_scope = TimeAwareSearch.detect_time_scope(query)
        if time_scope is not None:
            for sr in fused:
                decay = TimeAwareSearch.compute_decay(sr.item.created_at, half_life_days=60.0)
                temporal_boost = 1.5 if time_scope <= 7 else 0.3
                if sr.item.layer == MemoryLayer.SEMANTIC:
                    decay = max(decay, 0.7)
                sr.score *= temporal_boost * (0.3 + 0.7 * decay)

        fused.sort(key=lambda x: x.score, reverse=True)

        # ── Stage 5: Reranker ──
        if use_agentic and self._agentic and self._reranker:
            async def _search_fn(q, limit=limit * 2):
                bm25_r = self._bm25.search(q, user_memories, limit=limit)
                emb_r = await self._embedding_search(q, user_memories, limit=limit)
                lists = [bm25_r, emb_r]
                return RRFFusion.fuse(lists, k=config.RRF_K, limit=limit)

            try:
                agentic_results = await asyncio.wait_for(
                    self._agentic.agentic_search(
                        query=query,
                        search_fn=_search_fn,
                        reranker=self._reranker,
                        max_rounds=2,
                        limit=limit,
                    ),
                    timeout=30.0,
                )
                if agentic_results:
                    fused = agentic_results
            except asyncio.TimeoutError:
                pass
            except Exception:
                pass
        else:
            if self._reranker and fused:
                try:
                    fused = await asyncio.wait_for(
                        self._reranker.rerank(query, fused, top_n=limit),
                        timeout=self.RERANKER_TIMEOUT,
                    )
                except asyncio.TimeoutError:
                    pass
                except Exception:
                    pass

        foresight_memories = [m for m in user_memories if m.layer == MemoryLayer.FORESIGHT]
        if foresight_memories:
            foresight_hits = self._foresight_gen.match_foresights(query, foresight_memories, limit=3)
            fused.extend(foresight_hits)
            fused.sort(key=lambda x: x.score, reverse=True)

        items = []
        seen_ids = set()
        for sr in fused[:limit * 2]:
            if sr.item.id in seen_ids:
                continue
            seen_ids.add(sr.item.id)
            item_copy = sr.item.model_copy(update={"score": round(sr.score, 3)})
            items.append(item_copy)
            self._record_retrieval(sr.item)
            if len(items) >= limit:
                break

        if AbstentionDetector.should_abstain(query, items, min_score=0.001):
            return []

        return items

    async def _semantic_match(
        self,
        query: str,
        user_memories: List[MemoryItem],
        limit: int = 10,
    ) -> List[SearchResult]:
        if not self._client or not user_memories:
            return []

        memory_summaries = []
        for m in user_memories[:20]:
            memory_summaries.append(f"[{m.id}] {m.content[:80]}")

        try:
            resp = self._client.chat.completions.create(
                model=config.LLM_MODEL,
                messages=[
                    {"role": "system", "content": (
                        "Given a user query and a list of memories, identify which memories are semantically relevant. "
                        "Return a JSON array of objects with 'id' and 'relevance' (0-1). "
                        "Only include memories with relevance > 0.3. "
                        "Output ONLY the JSON array, no explanations."
                    )},
                    {"role": "user", "content": f"Query: {query}\n\nMemories:\n" + "\n".join(memory_summaries)},
                ],
                max_tokens=300,
                temperature=0,
            )
            text = resp.choices[0].message.content.strip()
            if text.startswith("```"):
                text = re.sub(r'^```\w*\n?', '', text)
                text = re.sub(r'\n?```$', '', text)
            matches = json.loads(text)

            memory_map = {m.id: m for m in user_memories}
            results = []
            for match in matches:
                mid = match.get("id", "")
                rel = float(match.get("relevance", 0))
                if mid in memory_map and rel > 0.3:
                    results.append(SearchResult(
                        item=memory_map[mid],
                        score=rel,
                        source="semantic",
                    ))

            results.sort(key=lambda x: x.score, reverse=True)
            return results[:limit]
        except Exception:
            return []

    def _record_retrieval(self, item: MemoryItem):
        if item.id in self._memory_index:
            m = self._memory_index[item.id]
            m.retrieval_count += 1
            m.last_retrieved = datetime.now().isoformat()
            m.retrieval_history.append(self._global_round)
            self._memory_index[item.id] = m

    async def _keyword_search(
        self,
        query: str,
        user_memories: List[MemoryItem],
        limit: int = 20,
    ) -> List[SearchResult]:
        query_keywords = set(await self._extract_keywords(query, is_query=True))
        if not query_keywords:
            return []

        scored = []
        for item in user_memories:
            item_keys = set()
            if item.id in self._fact_index and self._fact_index[item.id]:
                item_keys.update(self._fact_index[item.id])
            meta = item.metadata or {}
            if meta.get("expanded_keys"):
                item_keys.update(meta["expanded_keys"])
            if not item_keys:
                item_keys = set(await self._extract_keywords(item.content))

            overlap = len(query_keywords & item_keys)
            if overlap > 0:
                score = overlap / max(len(query_keywords), 1)
                scored.append(SearchResult(item=item, score=score, source="keyword"))

        scored.sort(key=lambda x: x.score, reverse=True)
        return scored[:limit]

    async def get_all_memories(self, user_id: str = "default_user") -> List[MemoryItem]:
        return [
            item for item in self._memory_index.values()
            if item.user_id == user_id
        ]

    async def delete_memory(self, memory_id: str) -> bool:
        if memory_id in self._memory_index:
            del self._memory_index[memory_id]
            if memory_id in self._fact_index:
                del self._fact_index[memory_id]
            self._delete_from_db(memory_id)
            print(f"🗑️ Memory deleted: {memory_id}")
            return True
        return False

    async def get_graph_data(
        self, user_id: str = "default_user", limit: int = 200
    ) -> GraphData:
        user_memories = [m for m in self._memory_index.values() if m.user_id == user_id]

        cam_result = await asyncio.to_thread(
            self._cam_graph_builder.build_graph,
            user_memories, self._fact_index, user_id,
        )

        graph_nodes = []
        graph_edges = []
        for n in cam_result.get("nodes", [])[:limit]:
            graph_nodes.append(GraphNode(
                id=n["id"],
                label=n["label"],
                layer=n["layer"],
                color=n["color"],
                size=n["size"],
                entity_type=n.get("entity_type"),
                level=n.get("level"),
            ))
        for e in cam_result.get("edges", [])[:limit * 3]:
            graph_edges.append(GraphEdge(
                source=e["source"],
                target=e["target"],
                label=e["label"],
                weight=e["weight"],
            ))

        return GraphData(nodes=graph_nodes, edges=graph_edges)

    def _infer_edge_label(self, content: str, entity: str) -> str:
        return EdgeLabelInferencer.infer(content, entity)

    async def _embedding_search(
        self,
        query: str,
        user_memories: List[MemoryItem],
        limit: int = 20,
    ) -> List[SearchResult]:
        if not self._client or not user_memories:
            return []

        query_emb = await asyncio.to_thread(
            self._cam_graph_builder._get_embeddings_batch, [query], cache_prefix="qry"
        )
        if query_emb is None:
            return []

        texts = [m.content for m in user_memories]
        doc_emb = await asyncio.to_thread(
            self._cam_graph_builder._get_embeddings_batch, texts, cache_prefix="mem"
        )
        if doc_emb is None:
            return []

        from sklearn.metrics.pairwise import cosine_similarity
        sims = cosine_similarity(query_emb, doc_emb)[0]

        top_indices = np.argsort(-sims)[:limit]
        results = []
        for idx in top_indices:
            score = float(sims[idx])
            if score < 0.1:
                continue
            results.append(SearchResult(
                item=user_memories[idx],
                score=score,
                source="embedding",
            ))
        return results

    async def _extract_keywords(self, text: str, is_query: bool = False) -> List[str]:
        min_len = 1 if is_query else 3
        return TextTokenizer.tokenize(text, min_cn_len=min_len, max_results=8)

    async def process_chat(
        self,
        messages: List[Dict[str, str]],
        user_id: str = "default_user",
    ) -> List[MemoryItem]:
        from ingestion_pipeline import MemoryIngestionPipeline
        pipeline = MemoryIngestionPipeline(self, self._profile_engine)
        results = await pipeline.ingest(messages, user_id, source="chat_api")
        return [r["item"] for r in results if "item" in r]

    async def update_profile(self, user_id: str, new_episode: str, episode_id: str = ""):
        if not self._profile_engine:
            return None
        profile = await self._profile_engine.update_profile(user_id, new_episode, episode_id)
        self._save_profile_to_db(user_id)
        return profile.to_dict()

    def get_profile(self, user_id: str):
        if not self._profile_engine:
            return None
        profile = self._profile_engine.get_profile(user_id)
        return profile.to_dict()

    async def create_skill(self, user_id: str, task_intent: str, approach: str,
                           quality_score: float = 0.0, key_insight: str = ""):
        if not self._skill_engine:
            return None
        skill = await self._skill_engine.maybe_create_skill(
            user_id, task_intent, approach, quality_score, key_insight
        )
        if skill:
            self._save_skill_to_db(skill)
        return skill.to_dict() if skill else None

    def create_skill_direct(self, user_id: str, name: str, content: str, description: str = ""):
        from fusion.skill_engine import Skill
        skill_id = f"skill_{uuid.uuid4().hex[:12]}"
        skill = Skill(
            id=skill_id,
            user_id=user_id,
            name=name,
            content=content,
            description=description or content[:100],
            confidence=0.8,
            created_at=datetime.now().isoformat(),
        )
        if self._skill_engine:
            self._skill_engine._skills[user_id].append(skill)
        self._save_skill_to_db(skill)
        return skill.to_dict()

    def delete_skill(self, user_id: str, name: str):
        if not self._skill_engine:
            return
        skills = self._skill_engine._skills.get(user_id, [])
        self._skill_engine._skills[user_id] = [s for s in skills if s.name != name]
        if self._db:
            with self._db_lock:
                self._db.execute("DELETE FROM skills WHERE user_id = ? AND name = ?", (user_id, name))
                self._db.commit()

    def search_skills(self, query: str, user_id: str, top_k: int = 3):
        if not self._skill_engine:
            return []
        skills = self._skill_engine.retrieve_skills(query, user_id, top_k)
        return [s.to_dict() for s in skills]

    def get_all_skills(self, user_id: str):
        if not self._skill_engine:
            return []
        return [s.to_dict() for s in self._skill_engine.get_all_skills(user_id)]

    def get_forgetting_scores(self, user_id: str):
        if not self._forgetting_engine:
            return []
        user_memories = [m for m in self._memory_index.values() if m.user_id == user_id]
        memory_dicts = []
        for m in user_memories:
            memory_dicts.append({
                "id": m.id,
                "memory_type": m.memory_type or "episodic",
                "birth_round": m.birth_round,
                "retrieval_history": m.retrieval_history or [],
                "importance": m.importance,
            })
        scores = self._forgetting_engine.compute_all_scores(memory_dicts, self._global_round)
        return [{"id": fs.memory_id, "score": round(fs.score, 4),
                 "mode": fs.mode.value, "inhibited": fs.inhibited}
                for fs in scores]

    async def prune_memories(self, user_id: str):
        await self._run_forgetting(user_id)
        user_memories = [m for m in self._memory_index.values() if m.user_id == user_id]
        return {"remaining": len(user_memories), "max": config.MAX_MEMORIES_PER_USER}

    async def rebuild_fact_index(self, user_id: str = None):
        target = {mid: item for mid, item in self._memory_index.items()
                  if user_id is None or item.user_id == user_id}
        print(f"🔄 Rebuilding fact index for {len(target)} memories (user={user_id or 'all'})...")
        count = 0

        async def _extract_one(mid, item):
            try:
                facts = await asyncio.wait_for(
                    self._fact_indexer.extract_facts(item.content),
                    timeout=self.LLM_TIMEOUT,
                )
            except (asyncio.TimeoutError, Exception):
                facts = []
            self._fact_index[mid] = facts
            meta = item.metadata or {}
            meta["facts"] = facts
            self._memory_index[mid] = item.model_copy(update={"metadata": meta})
            self._save_to_db(self._memory_index[mid], facts)
            if self._client and facts:
                asyncio.create_task(self._background_expand_keys(mid, item.content, facts))
            return 1

        batch_size = 5
        items = list(target.items())
        for i in range(0, len(items), batch_size):
            batch = items[i:i + batch_size]
            results = await asyncio.gather(*[_extract_one(mid, item) for mid, item in batch])
            count += sum(results)
            print(f"  Rebuilt {count}/{len(items)}...")

        print(f"✅ Rebuilt fact index for {count} memories")

    async def consolidate(
        self, user_id: str, strategy: str = "merge_similar"
    ) -> Dict[str, Any]:
        user_memories = [m for m in self._memory_index.values() if m.user_id == user_id]

        if strategy == "merge_similar":
            return await self._merge_similar(user_memories)
        elif strategy == "decay_old":
            return await self._decay_old(user_memories)
        elif strategy == "summarize":
            return await self._summarize_episodes(user_memories)
        else:
            return {"error": f"Unknown strategy: {strategy}"}

    async def _merge_similar(self, memories: List[MemoryItem]) -> Dict[str, Any]:
        merged_count = 0
        to_remove = set()
        memory_list = list(memories)

        for i in range(len(memory_list)):
            if memory_list[i].id in to_remove:
                continue
            kw_i = set(await self._extract_keywords(memory_list[i].content))
            fact_i = set(self._fact_index.get(memory_list[i].id, []))
            all_i = kw_i | fact_i
            for j in range(i + 1, len(memory_list)):
                if memory_list[j].id in to_remove:
                    continue
                kw_j = set(await self._extract_keywords(memory_list[j].content))
                fact_j = set(self._fact_index.get(memory_list[j].id, []))
                all_j = kw_j | fact_j
                overlap = len(all_i & all_j) / max(len(all_i | all_j), 1)
                if overlap > 0.5:
                    to_remove.add(memory_list[j].id)
                    merged_count += 1

        for mid in to_remove:
            if mid in self._memory_index:
                del self._memory_index[mid]
            if mid in self._fact_index:
                del self._fact_index[mid]

        return {"strategy": "merge_similar", "merged": merged_count, "remaining": len(self._memory_index)}

    async def _decay_old(self, memories: List[MemoryItem]) -> Dict[str, Any]:
        threshold = datetime.now() - timedelta(days=30)
        decayed = 0
        for m in memories:
            try:
                created = datetime.fromisoformat(m.created_at)
                if created < threshold and m.layer == MemoryLayer.EPISODIC:
                    if m.id in self._memory_index:
                        del self._memory_index[m.id]
                        if m.id in self._fact_index:
                            del self._fact_index[m.id]
                        decayed += 1
            except Exception:
                pass
        return {"strategy": "decay_old", "decayed": decayed}

    async def _summarize_episodes(self, memories: List[MemoryItem]) -> Dict[str, Any]:
        episodes = [m for m in memories if m.layer == MemoryLayer.EPISODIC]
        if len(episodes) < 3:
            return {"strategy": "summarize", "message": "Not enough episodes to summarize"}

        combined = " | ".join([e.content for e in episodes[:10]])

        summary_content = f"[Summary] Based on {len(episodes)} interactions: {combined[:500]}"
        if self._client:
            try:
                resp = await asyncio.wait_for(
                    self._client.chat.completions.create(
                        model=config.LLM_MODEL,
                        messages=[
                            {"role": "system", "content": "You are a memory summarization assistant. Summarize multiple conversation memories into concise semantic memories (preferences/facts)."},
                            {"role": "user", "content": f"Please summarize the following conversation memories into 1-2 concise preferences or facts:\n{combined[:1000]}"},
                        ],
                        max_tokens=200,
                        temperature=0.3,
                    ),
                    timeout=self.LLM_TIMEOUT,
                )
                llm_summary = resp.choices[0].message.content.strip()
                summary_content = f"[Summary] {llm_summary}"
            except (asyncio.TimeoutError, Exception) as e:
                print(f"⚠️ LLM summarization skipped: {e}")

        await self.add_memory(
            content=summary_content,
            user_id=memories[0].user_id if memories else "default_user",
            layer=MemoryLayer.SEMANTIC,
            metadata={"source": "consolidation", "episode_count": len(episodes)},
            memory_type="summary",
        )

        return {"strategy": "summarize", "episodes_processed": len(episodes), "summary_created": True}


memory_engine = MemoryEngine()
