import re
import time
from typing import List, Dict, Any, Optional, Tuple
from dataclasses import dataclass, field
from openai import OpenAI

from config import config
from models import MemoryItem, MemoryLayer


@dataclass
class ExtractedMemory:
    content: str
    layer: MemoryLayer
    importance: float = 0.5
    reason: str = ""


@dataclass
class DedupResult:
    is_duplicate: bool = False
    similar_memory_id: Optional[str] = None
    similarity: float = 0.0
    action: str = "add"


class MemoryImportanceScorer:
    HIGH_IMPORTANCE_PATTERNS = [
        (r'(?:allerg|cannot eat|doctor said|health condition)', 0.95, 'Health safety info'),
        (r'(?:birthday|born|age|years old)', 0.9, 'Core personal info'),
        (r'(?:my name is|i\'m called|call me)', 0.9, 'Core personal info'),
        (r'(?:live in|moving to|address|relocat)', 0.85, 'Residence info'),
        (r'(?:job|work as|developer|engineer|designer|profession)', 0.85, 'Occupation info'),
        (r'(?:like|love|prefer|favorite|enjoy)', 0.75, 'Preference info'),
        (r'(?:dislike|hate|don\'t like|can\'t stand)', 0.75, 'Negative preference'),
        (r'(?:goal|plan|intend|going to|decided to)', 0.7, 'Goal/plan info'),
        (r'(?:allergic|cannot eat|contraindicated|must avoid)', 0.95, 'Health safety info'),
        (r'(?:birthday|born|age)', 0.9, 'Core personal info'),
        (r'(?:name is|called|my name)', 0.9, 'Core personal info'),
        (r'(?:live in|address|moving|relocat)', 0.85, 'Residence info'),
        (r'(?:occupation|job|work as|profession)', 0.85, 'Occupation info'),
        (r'(?:likes|prefers|favorite|favourite)', 0.75, 'Preference info'),
        (r'(?:dislikes|hates|can\'t stand|detests)', 0.75, 'Negative preference'),
        (r'(?:goal|plan|intend|going to|decided to)', 0.7, 'Goal/plan info'),
    ]

    MEDIUM_IMPORTANCE_PATTERNS = [
        (r'(?:recently|today|yesterday)', 0.5, 'Recent event'),
        (r'(?:learning|practicing|preparing)', 0.55, 'Ongoing activity'),
        (r'(?:feel|stress|mood|emotion)', 0.5, 'Emotional state'),
    ]

    LOW_IMPORTANCE_PATTERNS = [
        (r'^(?:ok|okay|yeah|yes|no|sure|right|hm|mm)$', 0.1, 'No substantial content'),
        (r'(?:haha|lol|hehe)', 0.1, 'Filler word'),
    ]

    @classmethod
    def score(cls, content: str) -> Tuple[float, str]:
        for pattern, score, reason in cls.LOW_IMPORTANCE_PATTERNS:
            if re.search(pattern, content, re.IGNORECASE):
                return score, reason

        for pattern, score, reason in cls.HIGH_IMPORTANCE_PATTERNS:
            if re.search(pattern, content, re.IGNORECASE):
                return score, reason

        for pattern, score, reason in cls.MEDIUM_IMPORTANCE_PATTERNS:
            if re.search(pattern, content, re.IGNORECASE):
                return score, reason

        if len(content) < 5:
            return 0.1, 'Content too short'
        if len(content) > 50:
            return 0.6, 'Detailed description'
        return 0.4, 'General info'

    @classmethod
    def classify_layer(cls, content: str) -> MemoryLayer:
        semantic_signals_en = ['likes', 'loves', 'prefers', 'dislikes', 'hates',
                              'birthday', 'allergic', 'works as', 'named',
                              'favorite', 'profession', 'occupation']
        multimodal_signals = ['photo', 'picture', 'image', 'screenshot']

        for sig in multimodal_signals:
            if sig in content.lower():
                return MemoryLayer.MULTIMODAL

        for sig in semantic_signals_en:
            if sig in content.lower():
                return MemoryLayer.SEMANTIC

        return MemoryLayer.EPISODIC


class MemoryDeduplicator:
    def __init__(self, client: Optional[OpenAI] = None):
        self._client = client

    def check_duplicate(
        self, content: str, existing_memories: List[MemoryItem], threshold: float = 0.6
    ) -> DedupResult:
        from fusion.text_utils import TextTokenizer
        new_keywords = set(TextTokenizer.tokenize_for_bm25(content))

        best_match = None
        best_sim = 0.0

        for m in existing_memories:
            m_keywords = set(TextTokenizer.tokenize_for_bm25(m.content))

            if not new_keywords or not m_keywords:
                continue

            overlap = len(new_keywords & m_keywords)
            union = len(new_keywords | m_keywords)
            sim = overlap / max(union, 1)

            if sim > best_sim:
                best_sim = sim
                best_match = m

        if best_sim >= threshold and best_match:
            return DedupResult(
                is_duplicate=True,
                similar_memory_id=best_match.id,
                similarity=best_sim,
                action="skip",
            )

        if best_sim >= 0.4 and best_match:
            return DedupResult(
                is_duplicate=False,
                similar_memory_id=best_match.id,
                similarity=best_sim,
                action="add",
            )

        return DedupResult(is_duplicate=False, similarity=best_sim, action="add")

    async def llm_dedup_check(
        self, new_content: str, existing_content: str
    ) -> DedupResult:
        if not self._client:
            return DedupResult(is_duplicate=False, action="add")

        try:
            resp = self._client.chat.completions.create(
                model=config.LLM_MODEL,
                messages=[
                    {"role": "system", "content": (
                        "Determine if two memories express the same core information. "
                        "Return JSON: {\"duplicate\": true/false, \"reason\": \"...\"}\n"
                        "If they are only topically related but contain different info, they are NOT duplicates. "
                        "If the new info is an update to the old info (e.g. changed preference), they are NOT duplicates."
                    )},
                    {"role": "user", "content": (
                        f"Existing memory: {existing_content}\n"
                        f"New memory: {new_content}"
                    )},
                ],
                max_tokens=50,
                temperature=0,
            )
            import json
            result = json.loads(resp.choices[0].message.content.strip())
            return DedupResult(
                is_duplicate=result.get("duplicate", False),
                similarity=0.9 if result.get("duplicate") else 0.3,
                action="skip" if result.get("duplicate") else "add",
            )
        except Exception:
            return DedupResult(is_duplicate=False, action="add")


class ChatMemoryExtractor:
    KV_TEMPLATE_KEYS = {
        "identity": ["Name", "Age", "Birthday", "Gender", "MBTI"],
        "preferences": ["Favorite food/drink", "Favorite animal", "Favorite activity",
                        "Favorite music", "Favorite movie", "Favorite book",
                        "Favorite game", "Other likes", "Disliked food",
                        "Disliked activity", "Other dislikes"],
        "life": ["Occupation", "School", "Major", "Residence", "Hometown"],
        "status": ["Relationships", "Plans & expectations", "Past experiences",
                   "Events", "Health-related", "Financial status", "Lifestyle habits"],
    }

    def __init__(self, client: Optional[OpenAI] = None):
        self._client = client

    async def extract_memories(
        self, messages: List[Dict[str, str]], user_id: str = "default_user"
    ) -> List[ExtractedMemory]:
        if not self._client:
            return self._rule_based_extract(messages)

        try:
            conversation = "\n".join([
                f"{'User' if m['role'] == 'user' else 'Assistant'}: {m['content']}"
                for m in messages
            ])

            kv_keys_flat = []
            for category, keys in self.KV_TEMPLATE_KEYS.items():
                kv_keys_flat.extend(keys)
            kv_keys_str = ", ".join(kv_keys_flat)

            resp = self._client.chat.completions.create(
                model=config.LLM_MODEL,
                messages=[
                    {"role": "system", "content": (
                        "You are a memory extraction assistant. Extract user information worth remembering long-term from the conversation.\n\n"
                        "Extraction rules:\n"
                        "1. Only extract information about the USER, ignore what the assistant says\n"
                        "2. Ignore greetings, filler words, simple responses (e.g. 'ok', 'yeah', 'haha')\n"
                        "3. Rewrite information as concise factual statements in THIRD PERSON, do NOT use 'you', 'I', or 'he/she'\n"
                        "4. IMPORTANT: Output ALL content in ENGLISH regardless of the input language\n"
                        "5. Try to categorize into these keys: " + kv_keys_str + "\n"
                        "6. If unable to categorize, use a custom key\n"
                        "7. Rate importance (0-1): allergy/health=0.95, core personal info=0.9, preference=0.75, event=0.5\n\n"
                        "Return a JSON array: [{\"key\": \"Favorite food/drink\", \"value\": \"iced Americano\", "
                        "\"content\": \"Likes iced Americano coffee, no sugar\", \"importance\": 0.75, \"reason\": \"Preference info\"}]\n"
                        "If nothing worth remembering, return empty array []\n"
                        "Output ONLY JSON, no explanations."
                    )},
                    {"role": "user", "content": f"Conversation:\n{conversation}"},
                ],
                max_tokens=600,
                temperature=0,
            )
            import json
            text = resp.choices[0].message.content.strip()
            if text.startswith("```"):
                text = re.sub(r'^```\w*\n?', '', text)
                text = re.sub(r'\n?```$', '', text)
            results = json.loads(text)

            extracted = []
            for r in results:
                content = r.get("content", "").strip()
                if not content or len(content) < 3:
                    continue
                importance = float(r.get("importance", 0.5))
                layer = MemoryImportanceScorer.classify_layer(content)
                extracted.append(ExtractedMemory(
                    content=content,
                    layer=layer,
                    importance=importance,
                    reason=r.get("reason", ""),
                ))
            return extracted
        except Exception as e:
            print(f"⚠️ LLM memory extraction failed: {e}, using rule-based")
            return self._rule_based_extract(messages)

    def _rule_based_extract(self, messages: List[Dict[str, str]]) -> List[ExtractedMemory]:
        extracted = []
        for m in messages:
            if m["role"] != "user":
                continue
            content = m["content"].strip()
            if len(content) < 3:
                continue
            importance, reason = MemoryImportanceScorer.score(content)
            if importance < 0.2:
                continue
            layer = MemoryImportanceScorer.classify_layer(content)
            extracted.append(ExtractedMemory(
                content=content, layer=layer, importance=importance, reason=reason,
            ))
        return extracted


class MemoryWritePolicy:
    def __init__(self, client: Optional[OpenAI] = None):
        self._scorer = MemoryImportanceScorer()
        self._dedup = MemoryDeduplicator(client)
        self._extractor = ChatMemoryExtractor(client)
        self._write_timestamps: Dict[str, float] = {}
        self._min_write_interval: float = 2.0
        self._importance_threshold: float = 0.2

    def should_write(self, content: str, user_id: str) -> Tuple[bool, str]:
        importance, reason = self._scorer.score(content)
        if importance < self._importance_threshold:
            return False, f"Importance too low ({importance:.2f}): {reason}"

        now = time.time()
        last_write = self._write_timestamps.get(user_id, 0)
        if now - last_write < self._min_write_interval:
            return False, f"Write rate too high, only {now - last_write:.1f}s since last write"

        return True, f"Allowed (importance={importance:.2f})"

    def check_dedup(
        self, content: str, existing_memories: List[MemoryItem]
    ) -> DedupResult:
        return self._dedup.check_duplicate(content, existing_memories)

    async def process_chat_messages(
        self,
        messages: List[Dict[str, str]],
        user_id: str,
        existing_memories: List[MemoryItem],
    ) -> List[ExtractedMemory]:
        extracted = await self._extractor.extract_memories(messages, user_id)

        filtered = []
        for mem in extracted:
            if mem.importance < self._importance_threshold:
                continue

            dedup_result = self._dedup.check_duplicate(mem.content, existing_memories)
            if dedup_result.is_duplicate:
                print(f"⏭️ Skipped duplicate: {mem.content[:40]}... (sim={dedup_result.similarity:.2f})")
                continue

            filtered.append(mem)

        self._write_timestamps[user_id] = time.time()
        return filtered

    def record_write(self, user_id: str):
        self._write_timestamps[user_id] = time.time()
