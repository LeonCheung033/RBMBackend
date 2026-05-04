import asyncio
import hashlib
import json
import time
from typing import List, Dict, Any, Optional, Set, Tuple
from collections import defaultdict

import numpy as np
import networkx as nx
from openai import OpenAI

from config import config
from models import MemoryItem
from fusion.text_utils import EntityNormalizer, TextTokenizer


ENTITY_TYPE_COLORS = {
    "PERSON": "#FF6B6B",
    "PET": "#FF9FF3",
    "ANIMAL": "#FF9FF3",
    "HOBBY": "#54A0FF",
    "ACTIVITY": "#54A0FF",
    "FOOD": "#FECA57",
    "DRINK": "#FECA57",
    "BEVERAGE": "#FECA57",
    "LOCATION": "#1DD1A1",
    "PLACE": "#1DD1A1",
    "OCCUPATION": "#C44DFF",
    "PROFESSION": "#C44DFF",
    "ROLE": "#C44DFF",
    "SKILL": "#48DBFB",
    "TECHNOLOGY": "#48DBFB",
    "EVENT": "#FF9F43",
    "DATE": "#EE5A24",
    "TIME": "#EE5A24",
    "HEALTH": "#A3CB38",
    "ALLERGY": "#A3CB38",
    "CONCEPT": "#D6A2E8",
    "PREFERENCE": "#7ED6DF",
    "EMOTION": "#F8C291",
    "DEFAULT": "#A8E6CF",
}


class CAMGraphBuilder:
    def __init__(self, client: Optional[OpenAI] = None):
        self._client = client
        self._embedding_client = None
        if config.EMBEDDING_API_KEY:
            self._embedding_client = OpenAI(
                api_key=config.EMBEDDING_API_KEY,
                base_url=config.EMBEDDING_ENDPOINT,
            )
        self._activation_threshold = 0.5
        self._w_text = 0.7
        self._sigma = 2.0
        self._top_k = 8
        self._max_cluster_size = 12
        self._max_hierarchy_level = 3
        self._cache: Dict[str, Tuple[float, Any]] = {}
        self._cache_ttl = 300.0
        self._emb_cache: Dict[str, Tuple[float, np.ndarray]] = {}
        self._emb_cache_ttl = 600.0
        self._emb_cache_max = 500
        self._graph_store: Dict[str, nx.Graph] = {}
        self._graph_emb_store: Dict[str, np.ndarray] = {}
        self._graph_mem_ids: Dict[str, List[str]] = {}
        self._graph_cluster_ids: Dict[str, List[str]] = {}
        self._graph_cluster_emb: Dict[str, np.ndarray] = {}

    def _get_embeddings_batch(self, texts: List[str], cache_prefix: str = "") -> Optional[np.ndarray]:
        client = self._embedding_client or self._client
        if not client or not texts:
            return None
        now = time.time()

        if len(self._emb_cache) > self._emb_cache_max:
            sorted_keys = sorted(self._emb_cache.keys(), key=lambda k: self._emb_cache[k][0])
            for k in sorted_keys[:len(self._emb_cache) - self._emb_cache_max + 100]:
                del self._emb_cache[k]

        uncached_indices = []
        uncached_texts = []
        results = [None] * len(texts)

        for i, t in enumerate(texts):
            key = f"{cache_prefix}:{t[:128]}"
            if key in self._emb_cache:
                cached_time, emb = self._emb_cache[key]
                if now - cached_time < self._emb_cache_ttl:
                    results[i] = emb
                    continue
            uncached_indices.append(i)
            uncached_texts.append(t)

        if uncached_texts:
            try:
                all_embs = []
                batch_size = 32
                for i in range(0, len(uncached_texts), batch_size):
                    batch = [t[:512] for t in uncached_texts[i:i + batch_size]]
                    resp = client.embeddings.create(
                        model=config.EMBEDDING_MODEL,
                        input=batch,
                    )
                    embs = [d.embedding for d in sorted(resp.data, key=lambda x: x.index)]
                    all_embs.extend(embs)
                for idx, emb in zip(uncached_indices, all_embs):
                    arr = np.array(emb, dtype=np.float32)
                    results[idx] = arr
                    key = f"{cache_prefix}:{texts[idx][:128]}"
                    self._emb_cache[key] = (now, arr)
            except Exception as e:
                print(f"⚠️ Batch embedding failed: {type(e).__name__}: {e}")
                return None

        if any(r is None for r in results):
            return None
        return np.stack(results, axis=0)

    def build_graph(
        self,
        memories: List[MemoryItem],
        fact_index: Dict[str, List[str]],
        user_id: str = "default_user",
    ) -> Dict[str, Any]:
        cache_key = f"{user_id}:{hashlib.md5(str(sorted([m.id for m in memories])).encode()).hexdigest()[:10]}"
        now = time.time()
        if cache_key in self._cache:
            cached_time, cached_result = self._cache[cache_key]
            if now - cached_time < self._cache_ttl:
                return cached_result

        G = self.build_graph_internal(memories, fact_index, user_id)

        result = self._to_vis_format(G)
        self._cache = {cache_key: (now, result)}
        return result

    def _extract_and_build_entities(
        self,
        G: nx.Graph,
        memories: List[MemoryItem],
        fact_index: Dict[str, List[str]],
    ) -> Dict[str, Any]:
        memory_texts = {item.id: item.content for item in memories}
        raw_entities_per_memory: Dict[str, List[str]] = {}

        for item in memories:
            facts = fact_index.get(item.id, [])
            if facts:
                cleaned = [EntityNormalizer.clean_entity(k) for k in facts]
                entities = [k for k in cleaned if not EntityNormalizer.is_noisy_entity(k)]
            else:
                keywords = TextTokenizer.tokenize(item.content, min_cn_len=3, max_results=8)
                entities = [k for k in keywords if not EntityNormalizer.is_noisy_entity(k) and len(k.split()) >= 2]
            raw_entities_per_memory[item.id] = entities

        all_raw = []
        for ents in raw_entities_per_memory.values():
            all_raw.extend(ents)
        unique_entities = list(dict.fromkeys(all_raw))

        unified_result = self._unified_entity_extraction(unique_entities, memory_texts)
        merge_map = unified_result.get("merge_map", {})
        typed_entities = unified_result.get("typed_entities", {})
        triplets_raw = unified_result.get("triplets", [])

        entity_nodes = {}
        memory_entity_map = defaultdict(list)

        for item in memories:
            for ent in raw_entities_per_memory.get(item.id, []):
                canonical = merge_map.get(ent, EntityNormalizer.normalize(ent))
                ent_id = f"entity_{hashlib.md5(canonical.lower().encode()).hexdigest()[:8]}"
                if ent_id not in entity_nodes:
                    entity_nodes[ent_id] = canonical
                    ent_type = typed_entities.get(canonical, typed_entities.get(ent, "CONCEPT"))
                    ent_color = ENTITY_TYPE_COLORS.get(ent_type, ENTITY_TYPE_COLORS["DEFAULT"])
                    G.add_node(
                        ent_id,
                        node_type="entity",
                        label=canonical,
                        content=canonical,
                        entity_type=ent_type,
                        color=ent_color,
                        level=0,
                    )
                G.add_edge(item.id, ent_id, edge_type="mentions", weight=1.0)
                memory_entity_map[item.id].append(ent_id)

        name_to_id = {v.lower(): k for k, v in entity_nodes.items()}
        for trip in triplets_raw:
            s = trip.get("subject", "").strip()
            p = trip.get("predicate", "").strip()
            o = trip.get("object", "").strip()
            if not s or not p or not o:
                continue
            s_id = name_to_id.get(s.lower())
            o_id = name_to_id.get(o.lower())
            if s_id and o_id and s_id != o_id:
                if G.has_edge(s_id, o_id):
                    if G[s_id][o_id].get("edge_type") == "co-occurs":
                        G[s_id][o_id]["edge_type"] = p
                        G[s_id][o_id]["weight"] = 0.8
                else:
                    G.add_edge(s_id, o_id, edge_type=p, weight=0.8)

        for mem_id, ent_ids in memory_entity_map.items():
            for i in range(len(ent_ids)):
                for j in range(i + 1, len(ent_ids)):
                    if not G.has_edge(ent_ids[i], ent_ids[j]):
                        G.add_edge(ent_ids[i], ent_ids[j], edge_type="co-occurs", weight=0.3)

        return {"entity_nodes": entity_nodes, "triplets": triplets_raw}

    def _unified_entity_extraction(
        self,
        entities: List[str],
        memory_texts: Dict[str, str],
    ) -> Dict[str, Any]:
        result = {
            "merge_map": {},
            "typed_entities": {e: "CONCEPT" for e in entities},
            "triplets": [],
        }
        if not self._client or len(entities) <= 1:
            return result

        entity_list = "\n".join(f"{i+1}. {e}" for i, e in enumerate(entities))
        context_snippets = "\n".join(v[:100] for v in list(memory_texts.values())[:8])

        try:
            resp = self._client.chat.completions.create(
                model=config.LLM_MODEL,
                messages=[
                    {"role": "system", "content": (
                        "You are an entity analysis assistant. Given a list of entities and context, perform ALL three tasks:\n\n"
                        "1. MERGE: Identify entities that refer to the SAME real-world concept. Output as 'SOURCE -> TARGET' lines.\n"
                        "2. TYPE: Classify each UNIQUE entity into one type. Available types: "
                        "PERSON, PET, ANIMAL, HOBBY, ACTIVITY, FOOD, DRINK, BEVERAGE, "
                        "LOCATION, PLACE, OCCUPATION, PROFESSION, ROLE, SKILL, TECHNOLOGY, "
                        "EVENT, DATE, TIME, HEALTH, ALLERGY, CONCEPT, PREFERENCE, EMOTION.\n"
                        "3. RELATIONS: Extract relationship triplets (subject, predicate, object) between entities.\n"
                        "   Predicates: likes, dislikes, works_as, lives_in, owns, learns, "
                        "allergic_to, prefers, related_to, part_of, happens_at, has, experiences, seeks.\n\n"
                        "Output ONLY valid JSON with keys: 'merges' (list of {source, target}), "
                        "'types' (object: entity -> type), 'triplets' (list of {subject, predicate, object}).\n"
                        "No explanations, no markdown."
                    )},
                    {"role": "user", "content": f"Context:\n{context_snippets}\n\nEntities:\n{entity_list}"},
                ],
                max_tokens=1500,
                temperature=0,
            )
            text = resp.choices[0].message.content.strip()
            if not text:
                return result
            if text.startswith("```"):
                text = text.split("```")[1]
                if text.startswith("json"):
                    text = text[4:]
                text = text.strip()
            json_start = text.find("{")
            json_end = text.rfind("}") + 1
            if json_start >= 0 and json_end > json_start:
                text = text[json_start:json_end]
            try:
                parsed = json.loads(text)
            except json.JSONDecodeError:
                import re
                text = re.sub(r',\s*([}\]])', r'\1', text)
                text = re.sub(r'"\s*\n\s*"', '", "', text)
                parsed = json.loads(text)

            merge_map = {}
            entity_lower_map = {e.lower(): e for e in entities}
            for m in parsed.get("merges", []):
                src_raw = m.get("source", "").strip()
                tgt_raw = m.get("target", "").strip()
                if not src_raw or not tgt_raw or src_raw == tgt_raw:
                    continue
                src = entity_lower_map.get(src_raw.lower(), src_raw)
                tgt = entity_lower_map.get(tgt_raw.lower(), tgt_raw)
                merge_map[src] = tgt
            result["merge_map"] = merge_map

            typed = {}
            types_raw = parsed.get("types", {})
            types_lower = {k.lower(): v for k, v in types_raw.items()}
            for e in entities:
                canonical = merge_map.get(e, e)
                t = types_lower.get(e.lower(), types_lower.get(canonical.lower(), "CONCEPT"))
                typed[e] = t
                typed[canonical] = t
            result["typed_entities"] = typed

            result["triplets"] = parsed.get("triplets", [])

            all_canonical_lower = {}
            for e in entities:
                canonical = merge_map.get(e, e)
                all_canonical_lower[e.lower()] = canonical
                all_canonical_lower[canonical.lower()] = canonical

            normalized_triplets = []
            for t in result["triplets"]:
                s = t.get("subject", "").strip()
                p = t.get("predicate", "").strip()
                o = t.get("object", "").strip()
                if not s or not p or not o:
                    continue
                s_canonical = all_canonical_lower.get(s.lower(), s)
                o_canonical = all_canonical_lower.get(o.lower(), o)
                normalized_triplets.append({
                    "subject": s_canonical,
                    "predicate": p,
                    "object": o_canonical,
                })
            result["triplets"] = normalized_triplets

            return result
        except Exception as e:
            print(f"⚠️ Unified entity extraction failed: {type(e).__name__}: {e}")

        emb_merge = self._embedding_normalize(entities)
        if emb_merge:
            result["merge_map"] = emb_merge
        return result

    def _normalize_entities(self, entities: List[str]) -> Dict[str, str]:
        if len(entities) <= 1:
            return {}

        emb_merge = self._embedding_normalize(entities)
        if emb_merge:
            remaining = [e for e in entities if e not in emb_merge]
            if len(remaining) > 1:
                llm_merge = self._llm_normalize(remaining)
                emb_merge.update(llm_merge)
            return emb_merge

        return self._llm_normalize(entities)

    def _llm_normalize(self, entities: List[str]) -> Dict[str, str]:
        if not self._client or len(entities) <= 1:
            return {}
        try:
            loop = asyncio.new_event_loop()
            try:
                merge_map = loop.run_until_complete(
                    EntityNormalizer.llm_normalize_entities(
                        entities, self._client, config.LLM_MODEL
                    )
                )
            finally:
                loop.close()
            return merge_map
        except Exception:
            return {}

    def _embedding_normalize(self, entities: List[str]) -> Dict[str, str]:
        if len(entities) <= 1 or not self._embedding_client:
            return {}
        try:
            embs = self._get_embeddings_batch(entities, cache_prefix="ent")
            if embs is None or len(embs) != len(entities):
                return {}
            from sklearn.metrics.pairwise import cosine_similarity
            sim = cosine_similarity(embs, embs)
            np.fill_diagonal(sim, 0.0)

            merge_map = {}
            merged_into = set()
            threshold = 0.80

            for i in range(len(entities)):
                if entities[i] in merged_into:
                    continue
                for j in range(i + 1, len(entities)):
                    if entities[j] in merged_into:
                        continue
                    if sim[i][j] >= threshold:
                        shorter = entities[i] if len(entities[i]) <= len(entities[j]) else entities[j]
                        longer = entities[j] if shorter == entities[i] else entities[i]
                        merge_map[longer] = shorter
                        merged_into.add(longer)

            return merge_map
        except Exception:
            return {}

    def _detect_communities(self, G: nx.Graph, mem_ids: List[str]) -> Dict[str, Set[str]]:
        mem_node_ids = [n for n in G.nodes() if G.nodes[n].get("node_type") == "memory"]
        mem_subgraph = G.subgraph(mem_node_ids)
        if mem_subgraph.number_of_nodes() < 2 or mem_subgraph.number_of_edges() == 0:
            return {}

        try:
            communities = nx.community.greedy_modularity_communities(mem_subgraph)
            overlap_communities = []
            for comm in communities:
                if len(comm) >= 2:
                    overlap_communities.append(set(comm))

            limited = []
            for comm in overlap_communities:
                if len(comm) <= self._max_cluster_size:
                    limited.append(comm)
                else:
                    comm_list = list(comm)
                    for i in range(0, len(comm_list), self._max_cluster_size):
                        limited.append(set(comm_list[i:i + self._max_cluster_size]))

            result = {}
            for idx, comm in enumerate(limited):
                result[f"cluster_{idx + 1}"] = comm
            return result

        except Exception as e:
            print(f"⚠️ Community detection failed: {e}")
            return {}

    def _generate_cluster_label(self, G: nx.Graph, member_ids: Set[str]) -> str:
        contents = []
        for mid in member_ids:
            node_data = G.nodes.get(mid)
            if node_data and node_data.get("content"):
                contents.append(node_data["content"][:60])

        if not contents:
            return "Untitled Cluster"

        if self._client and len(contents) >= 2:
            try:
                resp = self._client.chat.completions.create(
                    model=config.LLM_MODEL,
                    messages=[
                        {"role": "system", "content": "Summarize the common theme of these memories in 2-5 English words. Output ONLY the theme, no explanations."},
                        {"role": "user", "content": "\n".join(contents[:5])},
                    ],
                    max_tokens=20,
                    temperature=0,
                )
                return resp.choices[0].message.content.strip()[:40]
            except Exception:
                pass

        return " / ".join(c[:15] for c in contents[:3])

    def _to_vis_format(self, G: nx.Graph) -> Dict[str, Any]:
        nodes = []
        edges = []

        layer_colors = {
            "episodic": "#5B9BD5", "semantic": "#70AD47", "multimodal": "#F5A623",
            "kv": "#FFC000", "atomic_fact": "#ED7D31", "foresight": "#FF6B6B",
            "profile": "#9B59B6", "skill": "#48DBFB", "procedural": "#1ABC9C",
            "summary": "#95A5A6",
            "cluster": "#E8D5B7",
        }

        for nid, ndata in G.nodes(data=True):
            ntype = ndata.get("node_type", "memory")
            if ntype == "entity":
                color = ndata.get("color", ENTITY_TYPE_COLORS.get(
                    ndata.get("entity_type", "DEFAULT"), ENTITY_TYPE_COLORS["DEFAULT"]
                ))
            else:
                display_layer = ndata.get("memory_type", ndata.get("layer", ""))
                color = layer_colors.get(ntype, layer_colors.get(display_layer, "#999"))

            size_map = {"cluster": 40, "memory": 25, "entity": 18}
            size = size_map.get(ntype, 20)

            node_data = {
                "id": nid,
                "label": ndata.get("label", str(nid))[:40],
                "layer": ntype if ntype != "memory" else display_layer,
                "color": color,
                "size": size,
            }
            if ntype == "entity" and ndata.get("entity_type"):
                node_data["entity_type"] = ndata["entity_type"]
            if ndata.get("level") is not None:
                node_data["level"] = ndata["level"]
            nodes.append(node_data)

        for u, v, edata in G.edges(data=True):
            edge_data = {
                "source": u,
                "target": v,
                "label": edata.get("edge_type", ""),
                "weight": edata.get("weight", 1.0),
            }
            edges.append(edge_data)

        return {"nodes": nodes, "edges": edges}

    def build_graph_internal(
        self,
        memories: List[MemoryItem],
        fact_index: Dict[str, List[str]],
        user_id: str = "default_user",
    ) -> nx.Graph:
        G = nx.Graph()
        texts = [item.content for item in memories]
        mem_ids_all = [item.id for item in memories]
        time_indices_all = list(range(len(memories)))

        embeddings = self._get_embeddings_batch(texts, cache_prefix="mem")

        dedup_map: Dict[str, str] = {}
        representative_ids: List[str] = []
        representative_indices: List[int] = []

        if embeddings is not None and len(embeddings) == len(memories):
            from sklearn.metrics.pairwise import cosine_similarity
            sim = cosine_similarity(embeddings, embeddings)
            np.fill_diagonal(sim, 0.0)

            merged = set()
            for i in range(len(memories)):
                if i in merged:
                    continue
                representative_ids.append(mem_ids_all[i])
                representative_indices.append(i)
                for j in range(i + 1, len(memories)):
                    if j in merged:
                        continue
                    if sim[i][j] >= 0.85:
                        dedup_map[mem_ids_all[j]] = mem_ids_all[i]
                        merged.add(j)

            if dedup_map:
                print(f"📊 CAM graph: deduplicated {len(dedup_map)} similar memories")
        else:
            representative_ids = mem_ids_all
            representative_indices = time_indices_all

        mem_ids = representative_ids
        time_indices = [time_indices_all[i] for i in representative_indices]

        for rep_idx, (mem_idx, mid) in enumerate(zip(representative_indices, representative_ids)):
            item = memories[mem_idx]
            merged_ids = [k for k, v in dedup_map.items() if v == mid]
            count = 1 + len(merged_ids)
            G.add_node(
                mid,
                node_type="memory",
                label=item.content[:40] + ("..." if len(item.content) > 40 else ""),
                content=item.content,
                memory_type=item.memory_type or item.layer.value,
                layer=item.layer.value,
                importance=item.importance,
                created_at=item.created_at,
                time_index=rep_idx,
                level=0,
                merged_count=count,
            )

        if embeddings is not None and len(embeddings) == len(mem_ids_all):
            from sklearn.metrics.pairwise import cosine_similarity
            rep_emb = embeddings[representative_indices]
            text_sim = cosine_similarity(rep_emb, rep_emb)
            np.fill_diagonal(text_sim, 0.0)
            text_sim = np.maximum(0, text_sim)

            time_arr = np.array(time_indices, dtype=np.float64)
            diff = np.abs(time_arr[:, None] - time_arr[None, :])
            max_diff = max(diff.max(), 1.0)
            proximity_sim = np.exp(-(diff ** 2) / (2 * (self._sigma ** 2) * max_diff))
            np.fill_diagonal(proximity_sim, 0.0)

            sim = self._w_text * text_sim + (1 - self._w_text) * proximity_sim

            for i in range(len(mem_ids)):
                sims_i = sim[i]
                above = np.where(sims_i >= self._activation_threshold)[0]
                if above.size == 0:
                    continue
                top_idx = above[np.argsort(-sims_i[above], kind='stable')][:min(self._top_k, above.size)]
                for j in top_idx:
                    if i != j:
                        G.add_edge(mem_ids[i], mem_ids[j],
                                   edge_type="similar",
                                   weight=float(sims_i[j]))

        merged_fact_index = {}
        for mid in mem_ids:
            facts = list(fact_index.get(mid, []))
            for dup_id, rep_id in dedup_map.items():
                if rep_id == mid:
                    facts.extend(fact_index.get(dup_id, []))
            merged_fact_index[mid] = list(dict.fromkeys(facts))

        self._extract_and_build_entities(G, [memories[i] for i in representative_indices], merged_fact_index)

        clusters = self._detect_communities(G, mem_ids)
        community_dict: Dict[str, List[str]] = defaultdict(list)
        for cluster_id, member_ids in clusters.items():
            if len(member_ids) < 2:
                continue
            label = self._generate_cluster_label(G, member_ids)
            G.add_node(cluster_id, node_type="cluster", label=label, content=label, level=1)
            for mid in member_ids:
                G.add_edge(cluster_id, mid, edge_type="contains", weight=0.5)
                community_dict[mid].append(cluster_id)

        nx.set_node_attributes(G, dict(community_dict), "community")

        for c1, c2 in [(a, b) for a in clusters for b in clusters if a < b]:
            shared = set(clusters[c1]) & set(clusters[c2])
            if shared:
                G.add_edge(c1, c2, edge_type="shares", weight=round(len(shared) / 5.0, 2))

        cluster_ids = []
        cluster_texts = []
        for cid in G.nodes():
            ndata = G.nodes[cid]
            if ndata.get("node_type") == "cluster":
                cluster_ids.append(cid)
                member_contents = []
                for nb in G.neighbors(cid):
                    if G.nodes[nb].get("node_type") == "memory":
                        member_contents.append(G.nodes[nb].get("content", "")[:80])
                cluster_text = ndata.get("content", "") + ". " + " ".join(member_contents[:3])
                cluster_texts.append(cluster_text[:256])

        cluster_emb = None
        if cluster_texts:
            cluster_emb = self._get_embeddings_batch(cluster_texts, cache_prefix="clu")

        self._graph_store[user_id] = G
        self._graph_emb_store[user_id] = rep_emb if embeddings is not None else np.array([])
        self._graph_mem_ids[user_id] = mem_ids
        self._graph_cluster_ids[user_id] = cluster_ids
        self._graph_cluster_emb[user_id] = cluster_emb if cluster_emb is not None else np.array([])

        return G

    def add_memory_to_graph(
        self,
        memory: MemoryItem,
        facts: List[str],
        user_id: str = "default_user",
    ) -> bool:
        G = self._graph_store.get(user_id)
        if G is None:
            return False

        mem_ids = self._graph_mem_ids.get(user_id, [])
        emb_arr = self._graph_emb_store.get(user_id, np.array([]))

        new_emb = self._get_embeddings_batch([memory.content], cache_prefix="mem")
        if new_emb is None:
            return False

        time_idx = len(mem_ids)
        G.add_node(
            memory.id,
            node_type="memory",
            label=memory.content[:40] + ("..." if len(memory.content) > 40 else ""),
            content=memory.content,
            memory_type=memory.memory_type or memory.layer.value,
            layer=memory.layer.value,
            importance=memory.importance,
            created_at=memory.created_at,
            time_index=time_idx,
            level=0,
            community=[],
        )
        mem_ids.append(memory.id)

        if emb_arr.size > 0 and new_emb is not None:
            from sklearn.metrics.pairwise import cosine_similarity
            combined = np.vstack([emb_arr, new_emb])
            new_sims = cosine_similarity(new_emb, emb_arr)[0]
            above = np.where(new_sims >= self._activation_threshold)[0]
            if above.size > 0:
                top_idx = above[np.argsort(-new_sims[above], kind='stable')][:min(self._top_k, above.size)]
                for j in top_idx:
                    if j < len(mem_ids) - 1:
                        G.add_edge(memory.id, mem_ids[j],
                                   edge_type="similar",
                                   weight=float(new_sims[j]))

            self._graph_emb_store[user_id] = combined
        else:
            self._graph_emb_store[user_id] = new_emb

        cleaned = [EntityNormalizer.clean_entity(k) for k in facts]
        entities = [k for k in cleaned if not EntityNormalizer.is_noisy_entity(k)]
        if not entities:
            keywords = TextTokenizer.tokenize(memory.content, min_cn_len=3, max_results=8)
            entities = [k for k in keywords if not EntityNormalizer.is_noisy_entity(k) and len(k.split()) >= 2]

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
            G.add_edge(memory.id, ent_id, edge_type="mentions", weight=1.0)

        self._graph_mem_ids[user_id] = mem_ids
        self._invalidate_cache(user_id)
        return True

    def _invalidate_cache(self, user_id: str):
        keys_to_remove = [k for k in self._cache if k.startswith(f"{user_id}:")]
        for k in keys_to_remove:
            del self._cache[k]

    def prune_and_grow_search(
        self,
        query: str,
        memories: Optional[List[MemoryItem]] = None,
        fact_index: Optional[Dict[str, List[str]]] = None,
        user_id: str = "default_user",
        top_k: int = 10,
        max_turns: int = 3,
        tolerance: int = 1,
        fast_mode: bool = True,
    ) -> List[Dict[str, Any]]:
        G = self._graph_store.get(user_id)
        if G is None and memories is not None and fact_index is not None:
            G = self.build_graph_internal(memories, fact_index, user_id)

        emb_arr = self._graph_emb_store.get(user_id)
        cluster_emb = self._graph_cluster_emb.get(user_id)
        if G is None or emb_arr is None or emb_arr.size == 0:
            return []

        q_emb = self._get_embeddings_batch([query], cache_prefix="qry")
        if q_emb is None:
            return []

        from sklearn.metrics.pairwise import cosine_similarity

        # ── Phase 1: Top-down — search cluster embeddings first ──
        cluster_ids = self._graph_cluster_ids.get(user_id, [])
        cluster_hits: Dict[str, float] = {}

        if cluster_emb is not None and cluster_emb.size > 0 and len(cluster_ids) > 0:
            c_scores = cosine_similarity(q_emb, cluster_emb)[0]
            c_top = np.argsort(-c_scores)[:min(5, len(cluster_ids))]
            for i in c_top:
                if c_scores[i] >= 0.3:
                    cluster_hits[cluster_ids[i]] = float(c_scores[i])

        # ── Phase 2: Drill down — from matched clusters, get member memories ──
        expanded: Dict[str, float] = {}

        for cid, c_score in cluster_hits.items():
            if not G.has_node(cid):
                continue
            for nb in G.neighbors(cid):
                if G.nodes[nb].get("node_type") == "memory":
                    expanded[nb] = max(expanded.get(nb, 0), c_score)
                elif G.nodes[nb].get("node_type") == "entity":
                    for ent_nb in G.neighbors(nb):
                        if G.nodes[ent_nb].get("node_type") == "memory":
                            expanded[ent_nb] = max(expanded.get(ent_nb, 0), c_score * 0.7)

        # ── Phase 3: Bottom-up — also search memory embeddings directly ──
        mem_ids = self._graph_mem_ids.get(user_id, [])
        mem_node_ids = [n for n in G.nodes() if G.nodes[n].get("node_type") == "memory"]

        id_to_idx = {mid: i for i, mid in enumerate(mem_ids)}
        valid_indices = []
        valid_ids = []
        for nid in mem_node_ids:
            idx = id_to_idx.get(nid)
            if idx is not None and idx < len(emb_arr):
                valid_indices.append(idx)
                valid_ids.append(nid)

        if valid_indices:
            valid_emb = emb_arr[valid_indices]
            m_scores = cosine_similarity(q_emb, valid_emb)[0]
            m_top = np.argsort(-m_scores)[:min(top_k, len(valid_indices))]
            for i in m_top:
                nid = valid_ids[i]
                score = float(m_scores[i])
                if nid in expanded:
                    expanded[nid] = max(expanded[nid], score)
                else:
                    expanded[nid] = score

        # ── Phase 4: Grow — expand from top hits via graph edges ──
        grow_candidates = sorted(expanded.items(), key=lambda x: -x[1])[:top_k]
        for nid, score in grow_candidates:
            for nb in G.neighbors(nid):
                if G.nodes[nb].get("node_type") == "memory" and nb not in expanded:
                    expanded[nb] = score * 0.5

            if G.nodes[nid].get("node_type") == "memory":
                for nb in G.neighbors(nid):
                    if G.nodes[nb].get("node_type") == "entity":
                        for ent_nb in G.neighbors(nb):
                            if G.nodes[ent_nb].get("node_type") == "memory" and ent_nb not in expanded:
                                expanded[ent_nb] = score * 0.4

        # ── Phase 5: Prune (optional LLM) ──
        if not fast_mode and max_turns > 0 and self._client:
            node_text = [(nid, self._node_text(G, nid)) for nid in expanded]
            prev_set: Set[str] = set()
            local_tol = tolerance

            for turn in range(max_turns):
                curr_set = set(n for n, _ in node_text)
                if curr_set == prev_set:
                    break

                chosen = self._llm_passage_select(query, node_text)
                if chosen is None:
                    if local_tol > 0:
                        local_tol -= 1
                        continue
                    break

                prev_set = curr_set
                if not chosen:
                    continue

                pruned: Dict[str, float] = {}
                for idx in chosen:
                    if idx < len(node_text):
                        nid = node_text[idx][0]
                        pruned[nid] = expanded.get(nid, 0.5)

                        for nb in G.neighbors(nid):
                            if G.nodes[nb].get("node_type") == "memory" and nb not in pruned:
                                pruned[nb] = expanded.get(nid, 0.5) * 0.5

                expanded = pruned
                node_text = [(nid, self._node_text(G, nid)) for nid in expanded]

        results = []
        for nid, score in expanded.items():
            ndata = G.nodes.get(nid, {})
            results.append({
                "id": nid,
                "content": self._node_text(G, nid),
                "memory_type": ndata.get("memory_type", ""),
                "importance": ndata.get("importance", 0.5),
                "graph_score": score,
                "retrieval_path": "graph_top_down",
            })

        results.sort(key=lambda x: x["graph_score"], reverse=True)
        return results

    def _node_text(self, G: nx.Graph, nid: str) -> str:
        ndata = G.nodes.get(nid, {})
        txt = ndata.get("content", ndata.get("label", ""))
        return txt.strip() if isinstance(txt, str) else ""

    def _llm_passage_select(
        self,
        query: str,
        candidates: List[Tuple[str, str]],
    ) -> Optional[List[int]]:
        if not self._client or not candidates:
            return list(range(min(5, len(candidates))))

        txt = "\n".join(f"Passage {i+1}: {c[1][:100]}" for i, c in enumerate(candidates[:15]))
        try:
            resp = self._client.chat.completions.create(
                model=config.LLM_MODEL,
                messages=[
                    {"role": "system", "content": (
                        "Select ALL passage numbers that may be helpful for answering the question. "
                        "Output ONLY a Python list of integers, e.g. [1, 3, 5]. No explanations."
                    )},
                    {"role": "user", "content": f"Question: {query}\n\n{txt}"},
                ],
                max_tokens=100,
                temperature=0,
            )
            text = resp.choices[0].message.content.strip()
            import ast
            idx_list = ast.literal_eval(text)
            out = []
            for i in idx_list:
                j = int(i) - 1
                if 0 <= j < len(candidates):
                    out.append(j)
            return out
        except Exception:
            return None

    def bfs_expand_search(
        self,
        query: str,
        memories: Optional[List[MemoryItem]] = None,
        fact_index: Optional[Dict[str, List[str]]] = None,
        user_id: str = "default_user",
        top_k: int = 10,
        max_hops: int = 2,
    ) -> List[Dict[str, Any]]:
        G = self._graph_store.get(user_id)
        if G is None and memories is not None and fact_index is not None:
            G = self.build_graph_internal(memories, fact_index, user_id)
        if G is None:
            return []

        seed_nodes = self._find_bfs_seeds(query, G)
        if not seed_nodes:
            return []

        activated: Dict[str, Dict[str, Any]] = {}
        for seed_id, seed_score in seed_nodes:
            ndata = G.nodes.get(seed_id, {})
            activated[seed_id] = {
                "id": seed_id,
                "content": self._node_text(G, seed_id),
                "memory_type": ndata.get("memory_type", ""),
                "importance": ndata.get("importance", 0.5),
                "graph_score": seed_score,
                "hop": 0,
                "retrieval_path": "bfs_seed",
            }

        for hop in range(1, max_hops + 1):
            new_activated = {}
            for node_id, result in list(activated.items()):
                neighbors = list(G.neighbors(node_id))
                community = G.nodes[node_id].get("community", [])
                expand_targets = set(neighbors + community)

                for neighbor_id in expand_targets:
                    if neighbor_id in activated or neighbor_id in new_activated:
                        continue
                    ndata = G.nodes.get(neighbor_id, {})
                    ntype = ndata.get("node_type", "")
                    if ntype == "entity":
                        continue

                    decay = 0.7 ** hop
                    edge_data = G.edges[node_id, neighbor_id] if G.has_edge(node_id, neighbor_id) else {}
                    edge_weight = edge_data.get("weight", 0.5)
                    new_score = result["graph_score"] * decay * edge_weight

                    if ntype == "cluster":
                        for member_id in G.neighbors(neighbor_id):
                            m_ndata = G.nodes.get(member_id, {})
                            if m_ndata.get("node_type") == "memory" and member_id not in activated and member_id not in new_activated:
                                new_activated[member_id] = {
                                    "id": member_id,
                                    "content": self._node_text(G, member_id),
                                    "memory_type": m_ndata.get("memory_type", ""),
                                    "importance": m_ndata.get("importance", 0.5),
                                    "graph_score": new_score * 0.8,
                                    "hop": hop,
                                    "retrieval_path": "bfs_cluster",
                                }
                        continue

                    if ndata.get("content") or ndata.get("label"):
                        new_activated[neighbor_id] = {
                            "id": neighbor_id,
                            "content": self._node_text(G, neighbor_id),
                            "memory_type": ndata.get("memory_type", ""),
                            "importance": ndata.get("importance", 0.5),
                            "graph_score": new_score,
                            "hop": hop,
                            "retrieval_path": "bfs_expanded",
                        }

            activated.update(new_activated)

        memory_results = {
            nid: r for nid, r in activated.items()
            if G.nodes.get(nid, {}).get("node_type") not in ("entity", "cluster")
            and r.get("content")
        }

        sorted_results = sorted(memory_results.values(), key=lambda x: x["graph_score"], reverse=True)
        return sorted_results[:top_k]

    def _find_bfs_seeds(self, query: str, G: nx.Graph) -> List[Tuple[str, float]]:
        query_tokens = set(TextTokenizer.tokenize(query))
        seeds = []

        for nid, ndata in G.nodes(data=True):
            if ndata.get("node_type") != "memory":
                continue
            content = ndata.get("content", "")
            content_tokens = set(TextTokenizer.tokenize(content))
            overlap = len(query_tokens & content_tokens)
            if overlap > 0:
                score = overlap / max(len(query_tokens), 1)
                for nb in G.neighbors(nid):
                    nb_data = G.nodes.get(nb, {})
                    if nb_data.get("node_type") == "entity":
                        label = nb_data.get("label", "")
                        if label and (label in query or any(t in label for t in query_tokens)):
                            score += 0.3
                seeds.append((nid, score))

        seeds.sort(key=lambda x: x[1], reverse=True)
        return seeds[:5]
