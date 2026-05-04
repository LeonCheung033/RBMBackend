import asyncio
import traceback
from typing import List, Dict, Optional
from openai import OpenAI

from config import config
from memory_policy import ChatMemoryExtractor, ExtractedMemory
from models import MemoryLayer


class MemoryIngestionPipeline:
    def __init__(self, memory_engine, profile_engine=None):
        self._engine = memory_engine
        self._profile_engine = profile_engine
        self._client = OpenAI(
            api_key=config.OPENAI_API_KEY,
            base_url=config.OPENAI_BASE_URL,
        )

    async def ingest(
        self,
        messages: List[Dict[str, str]],
        user_id: str = "default_user",
        source: str = "chat",
        max_turns: Optional[int] = None,
    ) -> List[dict]:
        if max_turns:
            messages = messages[-max_turns:]

        extractor = ChatMemoryExtractor(self._client)
        extracted = await extractor.extract_memories(messages, user_id)
        return await self._store_extracted(extracted, user_id, source)

    async def _store_extracted(
        self,
        extracted: List[ExtractedMemory],
        user_id: str,
        source: str,
    ) -> List[dict]:
        added = []
        for mem in extracted:
            mt = "kv" if mem.reason and "preference" in mem.reason.lower() else None
            item = await self._engine.add_memory(
                content=mem.content,
                user_id=user_id,
                layer=mem.layer,
                metadata={
                    "importance": mem.importance,
                    "reason": mem.reason,
                    "source": source,
                },
                skip_dedup=True,
                memory_type=mt,
                importance=mem.importance,
            )
            if item:
                added.append({"item": item, "mem": mem})
                if mem.content and len(mem.content) > 5 and self._profile_engine:
                    await self._engine.update_profile(user_id, mem.content, item.id)

        if added:
            print(f"🧠 [{source}] Ingested {len(added)} memories for {user_id}")
        return added

    async def ingest_extracted(
        self,
        extracted: List[ExtractedMemory],
        user_id: str,
        source: str = "external",
    ) -> List[dict]:
        return await self._store_extracted(extracted, user_id, source)

    def ingest_sync(
        self,
        messages: List[Dict[str, str]],
        user_id: str = "default_user",
        source: str = "chat",
        max_turns: Optional[int] = None,
    ) -> List[dict]:
        try:
            loop = asyncio.new_event_loop()
            try:
                result = loop.run_until_complete(
                    self.ingest(messages, user_id, source, max_turns)
                )
                return result
            finally:
                loop.close()
        except Exception as e:
            print(f"⚠️ Sync ingestion failed for {user_id}: {e}")
            traceback.print_exc()
            return []
