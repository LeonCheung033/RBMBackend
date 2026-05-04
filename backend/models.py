from pydantic import BaseModel
from typing import Optional, List, Dict, Any
from enum import Enum


class MemoryLayer(str, Enum):
    EPISODIC = "episodic"
    SEMANTIC = "semantic"
    MULTIMODAL = "multimodal"
    FORESIGHT = "foresight"


class MemoryType(str, Enum):
    EPISODIC = "episodic"
    ATOMIC_FACT = "atomic_fact"
    FORESIGHT = "foresight"
    PROFILE = "profile"
    SKILL = "skill"
    PROCEDURAL = "procedural"
    KV = "kv"
    SUMMARY = "summary"


class MemoryItem(BaseModel):
    id: str
    content: str
    layer: MemoryLayer = MemoryLayer.EPISODIC
    user_id: str = "default_user"
    created_at: str = ""
    metadata: Optional[Dict[str, Any]] = None
    score: float = 0.0
    memory_type: Optional[str] = None
    importance: float = 0.5
    retrieval_count: int = 0
    last_retrieved: Optional[str] = None
    forgetting_score: float = 0.0
    birth_round: int = 0
    retrieval_history: List[int] = []


class GraphNode(BaseModel):
    id: str
    label: str
    layer: str = ""
    color: str = "#95E1D3"
    size: int = 15
    entity_type: Optional[str] = None
    level: Optional[int] = None


class GraphEdge(BaseModel):
    source: str
    target: str
    label: str = ""
    weight: float = 1.0


class GraphData(BaseModel):
    nodes: List[GraphNode] = []
    edges: List[GraphEdge] = []


class ChatMessage(BaseModel):
    role: str
    content: str


class ChatMemoryRequest(BaseModel):
    messages: List[ChatMessage]
    user_id: str = "default_user"


class ProfileItemModel(BaseModel):
    item_type: str = "explicit_info"
    category: str = ""
    description: str = ""
    evidence: List[str] = []
    sources: List[str] = []
    trait_name: str = ""
    basis: str = ""


class ProfileModel(BaseModel):
    user_id: str
    explicit_info: List[ProfileItemModel] = []
    implicit_traits: List[ProfileItemModel] = []
    last_updated: str = ""


class SkillModel(BaseModel):
    id: str
    name: str
    description: str
    content: str = ""
    confidence: float = 0.5
    maturity_score: float = 0.0
    usage_count: int = 0
    user_id: str = ""


class MemoryAddRequest(BaseModel):
    content: str
    user_id: str = "default_user"
    layer: MemoryLayer = MemoryLayer.EPISODIC
    metadata: Optional[Dict[str, Any]] = None


class MemorySearchRequest(BaseModel):
    query: str
    user_id: str = "default_user"
    limit: int = 10
    layer: Optional[MemoryLayer] = None


class ConsolidateRequest(BaseModel):
    user_id: str = "default_user"
    strategy: str = "merge_similar"


class GraphDataRequest(BaseModel):
    user_id: str = "default_user"
    limit: int = 200
