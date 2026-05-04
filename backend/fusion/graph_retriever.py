import asyncio
import json
import re
from typing import List, Dict, Any, Optional, Set, Tuple
from dataclasses import dataclass, field
from collections import defaultdict

from config import config
from models import MemoryItem


@dataclass
class GraphNode:
    node_id: str
    node_type: str
    label: str
    content: str = ""
    level: int = 0
    community: List[str] = field(default_factory=list)
    metadata: Dict[str, Any] = field(default_factory=dict)


@dataclass
class GraphEdge:
    source: str
    target: str
    edge_type: str
    weight: float = 1.0


@dataclass
class GraphSearchResult:
    node_id: str
    content: str
    score: float
    source: str = "graph"
    hop: int = 0
    path: List[str] = field(default_factory=list)


class MemoryGraph:
    def __init__(self):
        self._nodes: Dict[str, GraphNode] = {}
        self._edges: List[GraphEdge] = []
        self._adj: Dict[str, Set[str]] = defaultdict(set)
        self._edge_map: Dict[Tuple[str, str], GraphEdge] = {}
        self._entity_to_memories: Dict[str, Set[str]] = defaultdict(set)
        self._memory_to_entities: Dict[str, Set[str]] = defaultdict(set)
        self._clusters: Dict[str, Set[str]] = defaultdict(set)
        self._dirty = True

    def build_from_memories(self, memories: List[MemoryItem], fact_index: Dict[str, List[str]]):
        self._nodes.clear()
        self._edges.clear()
        self._adj.clear()
        self._edge_map.clear()
        self._entity_to_memories.clear()
        self._memory_to_entities.clear()
        self._clusters.clear()

        for item in memories:
            self._nodes[item.id] = GraphNode(
                node_id=item.id,
                node_type=item.memory_type or item.layer.value,
                label=item.content[:40],
                content=item.content,
                level=0,
                metadata={
                    "layer": item.layer.value,
                    "importance": item.importance,
                    "created_at": item.created_at,
                    "memory_type": item.memory_type,
                },
            )

            facts = fact_index.get(item.id, [])
            for fact in facts:
                self._add_entity_edge(item.id, fact, "mentions")

        self._build_semantic_edges()
        self._detect_clusters()
        self._dirty = False

    def _add_entity_edge(self, memory_id: str, entity: str, edge_type: str):
        entity_id = f"ent_{entity}"
        if entity_id not in self._nodes:
            self._nodes[entity_id] = GraphNode(
                node_id=entity_id,
                node_type="entity",
                label=entity,
                content=entity,
                level=0,
            )

        edge = GraphEdge(source=memory_id, target=entity_id, edge_type=edge_type, weight=1.0)
        self._edges.append(edge)
        self._adj[memory_id].add(entity_id)
        self._adj[entity_id].add(memory_id)
        self._edge_map[(memory_id, entity_id)] = edge
        self._entity_to_memories[entity_id].add(memory_id)
        self._memory_to_entities[memory_id].add(entity_id)

    def _build_semantic_edges(self):
        mem_ids = [nid for nid, n in self._nodes.items() if n.node_type != "entity"]

        for i in range(len(mem_ids)):
            ents_i = self._memory_to_entities.get(mem_ids[i], set())
            if not ents_i:
                continue
            for j in range(i + 1, len(mem_ids)):
                ents_j = self._memory_to_entities.get(mem_ids[j], set())
                if not ents_j:
                    continue
                overlap = ents_i & ents_j
                if len(overlap) >= 1:
                    jaccard = len(overlap) / max(len(ents_i | ents_j), 1)
                    edge = GraphEdge(
                        source=mem_ids[i],
                        target=mem_ids[j],
                        edge_type="related",
                        weight=round(jaccard, 2),
                    )
                    self._edges.append(edge)
                    self._adj[mem_ids[i]].add(mem_ids[j])
                    self._adj[mem_ids[j]].add(mem_ids[i])

    def _detect_clusters(self):
        mem_ids = [nid for nid, n in self._nodes.items() if n.node_type != "entity"]
        visited = set()
        cluster_counter = 0

        for mid in mem_ids:
            if mid in visited:
                continue
            mem_neighbors = [n for n in self._adj.get(mid, set())
                             if n in self._nodes and self._nodes[n].node_type != "entity"]
            if not mem_neighbors:
                continue

            cluster = set()
            queue = [mid]
            while queue:
                node = queue.pop(0)
                if node in visited:
                    continue
                visited.add(node)
                cluster.add(node)
                for neighbor in self._adj.get(node, set()):
                    if neighbor not in visited and neighbor in self._nodes and self._nodes[neighbor].node_type != "entity":
                        queue.append(neighbor)

            if len(cluster) >= 2:
                cluster_counter += 1
                cluster_id = f"cluster_{cluster_counter}"
                self._clusters[cluster_id] = cluster

                self._nodes[cluster_id] = GraphNode(
                    node_id=cluster_id,
                    node_type="cluster",
                    label=f"聚类 {cluster_counter}",
                    content="",
                    level=1,
                    community=list(cluster),
                )

                for member_id in cluster:
                    self._adj[cluster_id].add(member_id)
                    self._adj[member_id].add(cluster_id)
                    self._edges.append(GraphEdge(
                        source=cluster_id, target=member_id,
                        edge_type="contains", weight=0.5,
                    ))

    def get_neighbors(self, node_id: str, edge_types: Optional[List[str]] = None) -> List[str]:
        neighbors = []
        for nid in self._adj.get(node_id, set()):
            edge = self._edge_map.get((node_id, nid)) or self._edge_map.get((nid, node_id))
            if edge_types and edge and edge.edge_type not in edge_types:
                continue
            neighbors.append(nid)
        return neighbors

    def get_community(self, node_id: str) -> List[str]:
        node = self._nodes.get(node_id)
        if node and node.community:
            return node.community
        for cluster_id, members in self._clusters.items():
            if node_id in members:
                return list(members)
        return []

    def get_node(self, node_id: str) -> Optional[GraphNode]:
        return self._nodes.get(node_id)

    def get_all_memory_nodes(self) -> List[GraphNode]:
        return [n for n in self._nodes.values() if n.node_type != "entity" and n.node_type != "cluster"]


class GraphRetriever:
    MAX_EXPLORE_TURNS = 3
    EXPANSION_EDGE_TYPES = ["related", "contains"]
    SEED_EDGE_TYPES = ["mentions", "likes", "learns", "works_at", "lives_in", "knows", "allergic_to", "plans"]

    def __init__(self, client=None):
        self._client = client
        self._graph = MemoryGraph()
        self._last_build_count = 0

    def rebuild_if_needed(self, memories: List[MemoryItem], fact_index: Dict[str, List[str]]):
        if len(memories) != self._last_build_count or self._graph._dirty:
            self._graph.build_from_memories(memories, fact_index)
            self._last_build_count = len(memories)

    async def graph_search(
        self,
        query: str,
        memories: List[MemoryItem],
        fact_index: Dict[str, List[str]],
        user_id: str = "default_user",
        top_k: int = 10,
        max_hops: int = 2,
    ) -> List[GraphSearchResult]:
        self.rebuild_if_needed(memories, fact_index)

        if not self._graph._nodes:
            return []

        seed_nodes = self._find_seed_nodes(query, memories)
        if not seed_nodes:
            return []

        activated = {}
        for seed_id, seed_score in seed_nodes:
            activated[seed_id] = GraphSearchResult(
                node_id=seed_id,
                content=self._graph.get_node(seed_id).content if self._graph.get_node(seed_id) else "",
                score=seed_score,
                source="seed",
                hop=0,
                path=[seed_id],
            )

        for hop in range(1, max_hops + 1):
            new_activated = {}
            for node_id, result in list(activated.items()):
                neighbors = self._graph.get_neighbors(node_id, self.EXPANSION_EDGE_TYPES)
                community = self._graph.get_community(node_id)
                expand_targets = set(neighbors + community)

                for neighbor_id in expand_targets:
                    if neighbor_id in activated or neighbor_id in new_activated:
                        continue

                    neighbor_node = self._graph.get_node(neighbor_id)
                    if not neighbor_node:
                        continue

                    if neighbor_node.node_type == "entity":
                        continue

                    decay = 0.7 ** hop
                    edge = self._edge_map_get(node_id, neighbor_id)
                    edge_weight = edge.weight if edge else 0.5
                    new_score = result.score * decay * edge_weight

                    if neighbor_node.node_type == "cluster":
                        for member_id in self._graph.get_community(neighbor_id):
                            if member_id not in activated and member_id not in new_activated:
                                member_node = self._graph.get_node(member_id)
                                if member_node and member_node.content:
                                    new_activated[member_id] = GraphSearchResult(
                                        node_id=member_id,
                                        content=member_node.content,
                                        score=new_score * 0.8,
                                        source="cluster_member",
                                        hop=hop,
                                        path=result.path + [neighbor_id, member_id],
                                    )
                        continue

                    if neighbor_node.content:
                        new_activated[neighbor_id] = GraphSearchResult(
                            node_id=neighbor_id,
                            content=neighbor_node.content,
                            score=new_score,
                            source="expanded",
                            hop=hop,
                            path=result.path + [neighbor_id],
                        )

            activated.update(new_activated)

        memory_results = {
            nid: r for nid, r in activated.items()
            if self._graph.get_node(nid) and self._graph.get_node(nid).node_type not in ("entity", "cluster")
            and r.content
        }

        if self._client and len(memory_results) > top_k:
            memory_results = await self._llm_prune(query, memory_results, top_k)

        sorted_results = sorted(memory_results.values(), key=lambda x: x.score, reverse=True)
        return sorted_results[:top_k]

    def _find_seed_nodes(self, query: str, memories: List[MemoryItem]) -> List[Tuple[str, float]]:
        from fusion.text_utils import TextTokenizer

        query_tokens = set(TextTokenizer.tokenize(query))

        seeds = []
        for item in memories:
            score = 0.0

            content_tokens = set(TextTokenizer.tokenize(item.content))
            overlap = len(query_tokens & content_tokens)
            if overlap > 0:
                score += overlap / max(len(query_tokens), 1)

            entity_neighbors = self._graph.get_neighbors(item.id, self.SEED_EDGE_TYPES)
            for ent_id in entity_neighbors:
                ent_node = self._graph.get_node(ent_id)
                if ent_node and ent_node.label:
                    if ent_node.label in query or any(t in ent_node.label for t in query_tokens):
                        score += 0.3

            if score > 0:
                seeds.append((item.id, score))

        seeds.sort(key=lambda x: x[1], reverse=True)
        return seeds[:5]

    def _edge_map_get(self, src: str, tgt: str):
        edge = self._graph._edge_map.get((src, tgt))
        if edge:
            return edge
        return self._graph._edge_map.get((tgt, src))

    async def _llm_prune(
        self,
        query: str,
        results: Dict[str, GraphSearchResult],
        top_k: int,
    ) -> Dict[str, GraphSearchResult]:
        if not self._client or len(results) <= top_k:
            return results

        try:
            items = list(results.items())[:20]
            passages = "\n".join([
                f"Passage {i+1}: {r.content[:100]}"
                for i, (_, r) in enumerate(items)
            ])

            resp = self._client.chat.completions.create(
                model=config.LLM_MODEL,
                messages=[
                    {"role": "system", "content": (
                        "Given a question and several passages, select the most relevant passage numbers.\n"
                        "Return ONLY a Python list of integers, e.g. [1, 3, 5]. No explanation."
                    )},
                    {"role": "user", "content": f"Question: {query}\n\n{passages}"},
                ],
                max_tokens=100,
                temperature=0,
            )
            text = resp.choices[0].message.content.strip()
            import ast
            selected_indices = ast.literal_eval(text)
            selected_ids = set()
            for idx in selected_indices:
                idx = int(idx) - 1
                if 0 <= idx < len(items):
                    selected_ids.add(items[idx][0])

            return {nid: r for nid, r in results.items() if nid in selected_ids}

        except Exception as e:
            print(f"⚠️ LLM prune failed: {e}")
            return results


graph_retriever = GraphRetriever()
