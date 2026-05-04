from enum import Enum
from dataclasses import dataclass, field
from datetime import datetime
from typing import List, Dict, Any, Optional


class MemoryType(str, Enum):
    EPISODIC = "episodic"
    ATOMIC_FACT = "atomic_fact"
    FORESIGHT = "foresight"
    PROFILE = "profile"
    SKILL = "skill"
    PROCEDURAL = "procedural"
    KV = "kv"
    SUMMARY = "summary"


MEMORY_TYPE_CONFIG = {
    MemoryType.EPISODIC: {
        "label": "Episodic Memory",
        "description": "Complete conversation fragments and event records",
        "default_forgetting": "exp",
        "default_importance": 0.5,
        "persist_to_cognee": True,
    },
    MemoryType.ATOMIC_FACT: {
        "label": "Atomic Fact",
        "description": "Independent knowledge units, such as preferences and facts",
        "default_forgetting": "exp_add",
        "default_importance": 0.7,
        "persist_to_cognee": True,
    },
    MemoryType.FORESIGHT: {
        "label": "Foresight Memory",
        "description": "Predictive knowledge, inferring future user needs",
        "default_forgetting": "ebbinghaus",
        "default_importance": 0.6,
        "persist_to_cognee": False,
    },
    MemoryType.PROFILE: {
        "label": "User Profile",
        "description": "Explicit information and implicit traits",
        "default_forgetting": "exp_only_time",
        "default_importance": 0.85,
        "persist_to_cognee": False,
    },
    MemoryType.SKILL: {
        "label": "Skill Memory",
        "description": "Reusable methods and workflows",
        "default_forgetting": "exp",
        "default_importance": 0.7,
        "persist_to_cognee": False,
    },
    MemoryType.PROCEDURAL: {
        "label": "Procedural Memory",
        "description": "Task cases and execution experience",
        "default_forgetting": "exp_add",
        "default_importance": 0.6,
        "persist_to_cognee": False,
    },
    MemoryType.KV: {
        "label": "Key-Value Memory",
        "description": "Structured attributes, e.g., occupation=developer",
        "default_forgetting": "exp_add",
        "default_importance": 0.7,
        "persist_to_cognee": True,
    },
    MemoryType.SUMMARY: {
        "label": "Summary Memory",
        "description": "Compressed and summarized historical information",
        "default_forgetting": "exp_only_time",
        "default_importance": 0.4,
        "persist_to_cognee": False,
    },
}


@dataclass
class UnifiedMemory:
    id: str
    memory_type: MemoryType
    user_id: str
    content: str
    timestamp: str = ""
    importance: float = 0.5
    retrieval_count: int = 0
    last_retrieved: Optional[str] = None
    metadata: Dict[str, Any] = field(default_factory=dict)

    episode: str = ""
    subject: str = ""
    summary: str = ""
    participants: List[str] = field(default_factory=list)

    atomic_fact: str = ""
    evidence: List[str] = field(default_factory=list)

    foresight_content: str = ""
    foresight_reason: str = ""
    trigger_scenario: str = ""
    confidence: float = 0.0
    start_time: Optional[str] = None
    end_time: Optional[str] = None
    duration_days: Optional[int] = None

    profile_item_type: str = ""
    category: str = ""
    description: str = ""
    trait_name: str = ""
    basis: str = ""
    sources: List[str] = field(default_factory=list)

    skill_name: str = ""
    skill_description: str = ""
    skill_content: str = ""
    maturity_score: float = 0.0
    cluster_id: str = ""

    task_intent: str = ""
    approach: str = ""
    quality_score: Optional[float] = None
    key_insight: str = ""

    kv_key: str = ""
    kv_value: str = ""

    summary_tier: int = 0

    forgetting_score: float = 0.0
    birth_round: int = 0
    retrieval_history: List[int] = field(default_factory=list)

    def __post_init__(self):
        if not self.timestamp:
            self.timestamp = datetime.now().isoformat()

    def to_dict(self) -> Dict[str, Any]:
        d = {
            "id": self.id,
            "memory_type": self.memory_type.value,
            "user_id": self.user_id,
            "content": self.content,
            "timestamp": self.timestamp,
            "importance": self.importance,
            "retrieval_count": self.retrieval_count,
            "last_retrieved": self.last_retrieved,
            "metadata": self.metadata,
        }
        type_specific = self._type_specific_fields()
        if type_specific:
            d["type_data"] = type_specific
        return d

    def _type_specific_fields(self) -> Dict[str, Any]:
        mt = self.memory_type
        if mt == MemoryType.EPISODIC:
            return {"episode": self.episode, "subject": self.subject,
                    "summary": self.summary, "participants": self.participants}
        elif mt == MemoryType.ATOMIC_FACT:
            return {"atomic_fact": self.atomic_fact, "evidence": self.evidence}
        elif mt == MemoryType.FORESIGHT:
            return {"foresight_content": self.foresight_content,
                    "foresight_reason": self.foresight_reason,
                    "trigger_scenario": self.trigger_scenario,
                    "confidence": self.confidence,
                    "duration_days": self.duration_days}
        elif mt == MemoryType.PROFILE:
            return {"profile_item_type": self.profile_item_type,
                    "category": self.category, "description": self.description,
                    "trait_name": self.trait_name, "basis": self.basis,
                    "sources": self.sources}
        elif mt == MemoryType.SKILL:
            return {"skill_name": self.skill_name,
                    "skill_description": self.skill_description,
                    "skill_content": self.skill_content,
                    "maturity_score": self.maturity_score,
                    "cluster_id": self.cluster_id}
        elif mt == MemoryType.PROCEDURAL:
            return {"task_intent": self.task_intent, "approach": self.approach,
                    "quality_score": self.quality_score, "key_insight": self.key_insight}
        elif mt == MemoryType.KV:
            return {"kv_key": self.kv_key, "kv_value": self.kv_value}
        elif mt == MemoryType.SUMMARY:
            return {"summary_tier": self.summary_tier}
        return {}

    @classmethod
    def from_dict(cls, d: Dict[str, Any]) -> "UnifiedMemory":
        type_data = d.pop("type_data", {})
        d.update(type_data)
        if "memory_type" in d and isinstance(d["memory_type"], str):
            d["memory_type"] = MemoryType(d["memory_type"])
        return cls(**{k: v for k, v in d.items() if k in cls.__dataclass_fields__})

    def record_retrieval(self, current_round: int):
        self.retrieval_count += 1
        self.last_retrieved = datetime.now().isoformat()
        self.retrieval_history.append(current_round)


def memory_type_to_layer(mt: MemoryType):
    from models import MemoryLayer
    mapping = {
        MemoryType.EPISODIC: MemoryLayer.EPISODIC,
        MemoryType.ATOMIC_FACT: MemoryLayer.SEMANTIC,
        MemoryType.FORESIGHT: MemoryLayer.FORESIGHT,
        MemoryType.PROFILE: MemoryLayer.SEMANTIC,
        MemoryType.SKILL: MemoryLayer.SEMANTIC,
        MemoryType.PROCEDURAL: MemoryLayer.EPISODIC,
        MemoryType.KV: MemoryLayer.SEMANTIC,
        MemoryType.SUMMARY: MemoryLayer.EPISODIC,
    }
    return mapping.get(mt, MemoryLayer.EPISODIC)


def layer_to_memory_type(layer, metadata: Optional[Dict] = None) -> MemoryType:
    from models import MemoryLayer
    if metadata and "memory_type" in metadata:
        try:
            return MemoryType(metadata["memory_type"])
        except ValueError:
            pass
    mapping = {
        MemoryLayer.EPISODIC: MemoryType.EPISODIC,
        MemoryLayer.SEMANTIC: MemoryType.ATOMIC_FACT,
        MemoryLayer.FORESIGHT: MemoryType.FORESIGHT,
        MemoryLayer.MULTIMODAL: MemoryType.EPISODIC,
    }
    return mapping.get(layer, MemoryType.EPISODIC)
