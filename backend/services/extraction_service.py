import asyncio
import json
from typing import List, Dict, Any, Optional
from openai import OpenAI

from config import config
from models import MemoryItem, MemoryLayer
from fusion.text_utils import TextTokenizer, EntityNormalizer, EdgeLabelInferencer
from fusion.extraction_scheduler import ExtractionScheduler


class ExtractionService:
    def __init__(self, client: Optional[OpenAI] = None):
        self._client = client
        self._scheduler = ExtractionScheduler()
        self._entity_normalizer = EntityNormalizer()
        self._edge_inferrer = EdgeLabelInferencer()

    async def extract_facts(self, content: str, memory_id: str) -> List[str]:
        if not self._client:
            return TextTokenizer.tokenize_for_bm25(content)

        try:
            resp = self._client.chat.completions.create(
                model=config.LLM_MODEL,
                messages=[
                    {"role": "system", "content": (
                        "Extract atomic facts from the text. Return a JSON array of strings.\n"
                        "Each fact should be a simple, self-contained statement.\n"
                        "Output ONLY JSON, no explanations."
                    )},
                    {"role": "user", "content": content},
                ],
                max_tokens=300,
                temperature=0,
            )
            text = resp.choices[0].message.content.strip()
            if text.startswith("```"):
                text = text.strip("`").strip()
                if text.startswith("json"):
                    text = text[4:].strip()
            return json.loads(text)
        except Exception:
            return TextTokenizer.tokenize_for_bm25(content)

    async def expand_key_memories(
        self, memories: List[MemoryItem], user_id: str
    ) -> Dict[str, Any]:
        high_importance = [m for m in memories if m.importance >= 0.7]
        expanded = {}
        for m in high_importance[:10]:
            facts = await self.extract_facts(m.content, m.id)
            expanded[m.id] = facts
        return expanded

    def get_scheduler(self) -> ExtractionScheduler:
        return self._scheduler
