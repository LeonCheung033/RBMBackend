import json
import re
import os
import time
import asyncio
from typing import List, Dict, Any, Optional, Tuple
from datetime import datetime
from dataclasses import dataclass, field
from openai import OpenAI

from config import config
from memory_engine import memory_engine
from models import MemoryLayer
from fusion.context_fencing import ContextFencing
from fusion.extraction_scheduler import ExtractionScheduler
from ingestion_pipeline import MemoryIngestionPipeline

CONTEXT_PERSIST_DIR = os.path.join(config.DATA_DIR, "contexts")


CONTEXT_WINDOW_TOKENS = 128000
COMPACT_MAX_OUTPUT_TOKENS = 4000
AUTOCOMPACT_BUFFER_TOKENS = 8000
WARNING_BUFFER_TOKENS = 12000
MICROCOMPACT_AGE_TURNS = 10
EARLY_COMPACT_MIN_MESSAGES = 20
EARLY_COMPACT_KEEP_RECENT = 10
EARLY_COMPACT_TOKEN_THRESHOLD = 10000

COMPACT_SYSTEM_PROMPT = """You are a conversation summarization expert. Your task is to generate a structured summary of the previous conversation, ensuring seamless continuation.

Output the summary in the following structure:

1. User Intent: The core requests and intentions of the user
2. Key Information: Important facts, preferences, and decisions discussed
3. Emotional State: The user's emotional changes and current state
4. Pending Items: Unresolved items that need follow-up
5. Current Work: The specific topic being discussed most recently

Output ONLY the summary content, no explanations or extra comments."""

COMPACT_USER_PROMPT_TEMPLATE = """Please generate a structured summary of the following conversation:

{conversation}

Ensure the summary includes:
- All important personal information and preferences shared by the user
- Emotions and feelings expressed by the user
- Unresolved pending items that need follow-up
- The most recently discussed topic"""

POST_COMPACT_MEMORY_BUDGET = 3000
POST_COMPACT_PROFILE_BUDGET = 1500
POST_COMPACT_FORESIGHT_BUDGET = 800


@dataclass
class ConversationFrame:
    frame_id: str
    topic: str = ""
    messages: List[Dict[str, str]] = field(default_factory=list)
    started_at: str = ""
    ended_at: str = ""
    summary: str = ""
    memory_extracted: bool = False
    extraction_turn: int = 0
    compacted: bool = False
    pre_compact_token_count: int = 0

    def token_estimate(self) -> int:
        total = 0
        for m in self.messages:
            total += len(m.get("content", "")) // 2
        total += len(self.summary) // 2
        total += len(self.topic) // 2
        return total

    def to_dict(self) -> Dict[str, Any]:
        return {
            "frame_id": self.frame_id,
            "topic": self.topic,
            "messages": self.messages,
            "started_at": self.started_at,
            "ended_at": self.ended_at,
            "summary": self.summary,
            "memory_extracted": self.memory_extracted,
            "extraction_turn": self.extraction_turn,
            "compacted": self.compacted,
            "pre_compact_token_count": self.pre_compact_token_count,
        }

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "ConversationFrame":
        return cls(
            frame_id=data.get("frame_id", f"frame_{int(time.time())}"),
            topic=data.get("topic", ""),
            messages=data.get("messages", []),
            started_at=data.get("started_at", ""),
            ended_at=data.get("ended_at", ""),
            summary=data.get("summary", ""),
            memory_extracted=data.get("memory_extracted", False),
            extraction_turn=data.get("extraction_turn", 0),
            compacted=data.get("compacted", False),
            pre_compact_token_count=data.get("pre_compact_token_count", 0),
        )


@dataclass
class HeapNote:
    sections: Dict[str, List[str]] = field(default_factory=lambda: {
        "user_profile": [],
        "active_topics": [],
        "recent_events": [],
        "emotional_state": [],
        "pending_items": [],
    })

    def to_text(self) -> str:
        lines = []
        for section, items in self.sections.items():
            if items:
                header = {
                    "user_profile": "## User Profile",
                    "active_topics": "## Active Topics",
                    "recent_events": "## Recent Events",
                    "emotional_state": "## Emotional State",
                    "pending_items": "## Pending Items",
                }.get(section, f"## {section}")
                lines.append(header)
                for item in items:
                    lines.append(f"- {item}")
                lines.append("")
        return "\n".join(lines)

    def update_section(self, section: str, items: List[str]):
        self.sections[section] = items

    def add_to_section(self, section: str, item: str):
        if section not in self.sections:
            self.sections[section] = []
        if item not in self.sections[section]:
            self.sections[section].append(item)

    def remove_from_section(self, section: str, item: str):
        if section in self.sections and item in self.sections[section]:
            self.sections[section].remove(item)

    def apply_patch(self, patches: List[Dict[str, str]]):
        for p in patches:
            action = p.get("action", "add")
            section = p.get("section", "")
            content = p.get("content", "")
            if action == "add" and section and content:
                if section == "emotional_state":
                    self.sections[section] = [content]
                elif section == "recent_events":
                    self.add_to_section(section, content)
                    if len(self.sections.get(section, [])) > 5:
                        self.sections[section] = self.sections[section][-5:]
                elif section == "active_topics":
                    self.add_to_section(section, content)
                    if len(self.sections.get(section, [])) > 3:
                        self.sections[section] = self.sections[section][-3:]
                else:
                    self.add_to_section(section, content)
            elif action == "remove" and section and content:
                self.remove_from_section(section, content)

    def to_dict(self) -> Dict[str, Any]:
        return {"sections": self.sections}

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "HeapNote":
        sections = data.get("sections", {})
        default_sections = {
            "user_profile": [],
            "active_topics": [],
            "recent_events": [],
            "emotional_state": [],
            "pending_items": [],
        }
        default_sections.update(sections)
        return cls(sections=default_sections)


class TokenBudget:
    def __init__(self, context_window: int = CONTEXT_WINDOW_TOKENS):
        self.context_window = context_window
        self.compact_max_output = COMPACT_MAX_OUTPUT_TOKENS
        self.autocompact_buffer = AUTOCOMPACT_BUFFER_TOKENS
        self.warning_buffer = WARNING_BUFFER_TOKENS

    def effective_window(self) -> int:
        return self.context_window - self.compact_max_output

    def autocompact_threshold(self) -> int:
        return self.effective_window() - self.autocompact_buffer

    def warning_threshold(self) -> int:
        return self.autocompact_threshold() - self.warning_buffer

    def blocking_threshold(self) -> int:
        return self.effective_window() - 2000

    def calculate_state(self, token_usage: int) -> Dict[str, Any]:
        threshold = self.autocompact_threshold()
        percent_left = max(0, round(((threshold - token_usage) / threshold) * 100))
        return {
            "token_usage": token_usage,
            "percent_left": percent_left,
            "is_above_warning": token_usage >= self.warning_threshold(),
            "is_above_autocompact": token_usage >= self.autocompact_threshold(),
            "is_at_blocking": token_usage >= self.blocking_threshold(),
        }


class ContextEngine:
    MAX_CONTEXT_TOKENS = config.MAX_CONTEXT_TOKENS
    MIN_RECENT_MESSAGES = config.MIN_RECENT_MESSAGES

    def __init__(self, client: Optional[OpenAI] = None):
        self._client = client
        self._frames: Dict[str, List[ConversationFrame]] = {}
        self._notes: Dict[str, HeapNote] = {}
        self._current_frame: Dict[str, ConversationFrame] = {}
        self._turn_counter: Dict[str, int] = {}
        self._last_extraction_turn: Dict[str, int] = {}
        self._extraction_scheduler = ExtractionScheduler()
        self._frame_token_budget: int = 6000
        self._note_token_budget: int = 3000
        self._token_budget = TokenBudget()
        self._consecutive_compact_failures: Dict[str, int] = {}
        self._max_consecutive_failures = 3
        self._dirty_users: set = set()
        self._persist_dir = CONTEXT_PERSIST_DIR
        os.makedirs(self._persist_dir, exist_ok=True)
        self.load_all_contexts()

    def _user_context_path(self, user_id: str) -> str:
        safe_id = re.sub(r'[^\w\-.]', '_', user_id)
        return os.path.join(self._persist_dir, f"{safe_id}.json")

    def save_user_context(self, user_id: str):
        path = self._user_context_path(user_id)
        frames = self._frames.get(user_id, [])
        current_frame = self._current_frame.get(user_id)
        current_frame_id = current_frame.frame_id if current_frame else None

        data = {
            "user_id": user_id,
            "saved_at": datetime.now().isoformat(),
            "frames": [f.to_dict() for f in frames],
            "current_frame_id": current_frame_id,
            "note": self._notes.get(user_id, HeapNote()).to_dict(),
            "turn_counter": self._turn_counter.get(user_id, 0),
            "last_extraction_turn": self._last_extraction_turn.get(user_id, 0),
        }

        with open(path, "w", encoding="utf-8") as f:
            json.dump(data, f, ensure_ascii=False, indent=2)

        self._dirty_users.discard(user_id)

    def load_user_context(self, user_id: str) -> bool:
        path = self._user_context_path(user_id)
        if not os.path.exists(path):
            return False

        try:
            with open(path, "r", encoding="utf-8") as f:
                data = json.load(f)

            frames = [ConversationFrame.from_dict(fd) for fd in data.get("frames", [])]
            self._frames[user_id] = frames

            current_frame_id = data.get("current_frame_id")
            current_frame = None
            if current_frame_id:
                for f in frames:
                    if f.frame_id == current_frame_id:
                        current_frame = f
                        break
            if current_frame:
                self._current_frame[user_id] = current_frame

            self._notes[user_id] = HeapNote.from_dict(data.get("note", {}))
            self._turn_counter[user_id] = data.get("turn_counter", 0)
            self._last_extraction_turn[user_id] = data.get("last_extraction_turn", 0)

            return True
        except Exception as e:
            print(f"⚠️ Failed to load context for {user_id}: {e}")
            return False

    def load_all_contexts(self):
        if not os.path.exists(self._persist_dir):
            return

        loaded = 0
        for filename in os.listdir(self._persist_dir):
            if not filename.endswith(".json"):
                continue
            user_id = filename[:-5]
            if self.load_user_context(user_id):
                loaded += 1

        if loaded > 0:
            print(f"✅ Loaded {loaded} user contexts from disk")

    def _mark_dirty(self, user_id: str):
        self._dirty_users.add(user_id)

    def save_dirty_contexts(self):
        for user_id in list(self._dirty_users):
            try:
                self.save_user_context(user_id)
            except Exception as e:
                print(f"⚠️ Failed to save context for {user_id}: {e}")

    def _get_user_frames(self, user_id: str) -> List[ConversationFrame]:
        if user_id not in self._frames:
            self._frames[user_id] = []
        return self._frames[user_id]

    def _get_note(self, user_id: str) -> HeapNote:
        if user_id not in self._notes:
            self._notes[user_id] = HeapNote()
        return self._notes[user_id]

    def _estimate_tokens(self, text: str) -> int:
        return len(text) // 2

    def _estimate_messages_tokens(self, messages: List[Dict[str, str]]) -> int:
        return sum(self._estimate_tokens(m.get("content", "")) for m in messages)

    def _get_total_context_tokens(self, user_id: str) -> int:
        note = self._get_note(user_id)
        frames = self._get_user_frames(user_id)
        current = self._current_frame.get(user_id)
        total = self._estimate_tokens(note.to_text())
        for f in frames:
            if f is current and f.messages:
                total += self._estimate_messages_tokens(f.messages)
            elif f.summary:
                total += self._estimate_tokens(f.summary)
            elif f.messages:
                total += self._estimate_messages_tokens(f.messages[-4:])
        return total

    def push_frame(self, user_id: str, topic: str = "") -> ConversationFrame:
        if user_id in self._current_frame:
            self.pop_frame(user_id)

        frame = ConversationFrame(
            frame_id=f"frame_{int(time.time())}",
            topic=topic,
            started_at=datetime.now().isoformat(),
        )
        self._current_frame[user_id] = frame
        self._get_user_frames(user_id).append(frame)
        self.save_user_context(user_id)
        return frame

    def pop_frame(self, user_id: str) -> Optional[str]:
        if user_id not in self._current_frame:
            return None

        frame = self._current_frame[user_id]
        frame.ended_at = datetime.now().isoformat()

        last_ext = self._last_extraction_turn.get(user_id, 0)
        current_turn = self._turn_counter.get(user_id, 0)
        if current_turn > last_ext:
            asyncio.ensure_future(asyncio.to_thread(
                self._sync_consolidate, user_id, frame.messages
            ))
            self._last_extraction_turn[user_id] = current_turn

        summary = ""
        if len(frame.messages) >= 4:
            summary = self._summarize_frame(frame)

        frame.summary = summary
        del self._current_frame[user_id]

        if summary:
            self._update_note_from_summary(user_id, summary)

        self.save_user_context(user_id)
        return summary

    def add_message(self, user_id: str, role: str, content: str):
        if user_id not in self._current_frame:
            self.push_frame(user_id)

        frame = self._current_frame[user_id]
        frame.messages.append({"role": role, "content": content})

        self._turn_counter[user_id] = self._turn_counter.get(user_id, 0) + 1

        if self._should_extract(user_id):
            self._trigger_extraction(user_id)

        self.save_user_context(user_id)

    CONSOLIDATION_MIN_TURNS = 8
    CONSOLIDATION_MAX_TURNS = 16

    def _should_extract(self, user_id: str) -> bool:
        frame = self._current_frame.get(user_id)
        if not frame:
            return False
        turns_since = self._turn_counter.get(user_id, 0) - self._last_extraction_turn.get(user_id, 0)
        if turns_since >= self.CONSOLIDATION_MAX_TURNS:
            return True
        if turns_since >= self.CONSOLIDATION_MIN_TURNS and len(frame.messages) >= self.CONSOLIDATION_MIN_TURNS * 2:
            return True
        return False

    def _trigger_extraction(self, user_id: str):
        frame = self._current_frame.get(user_id)
        if not frame:
            return
        last_ext = self._last_extraction_turn.get(user_id, 0)
        current = self._turn_counter.get(user_id, 0)
        msg_offset = (last_ext * 2) if last_ext > 0 else 0
        new_messages = frame.messages[msg_offset:]
        if len(new_messages) < 2:
            return
        asyncio.ensure_future(asyncio.to_thread(
            self._sync_consolidate, user_id, new_messages
        ))
        self._last_extraction_turn[user_id] = current
        frame.memory_extracted = True
        frame.extraction_turn = current

    def _sync_consolidate(self, user_id: str, messages: List[Dict[str, str]]):
        try:
            loop = asyncio.new_event_loop()
            loop.run_until_complete(self._consolidate(user_id, messages))
            loop.close()
        except Exception as e:
            print(f"⚠️ Consolidation failed for {user_id}: {e}")

    async def _consolidate(self, user_id: str, messages: List[Dict[str, str]]):
        pipeline = MemoryIngestionPipeline(memory_engine, memory_engine._profile_engine)
        await pipeline.ingest(messages, user_id, source="consolidation")

    async def consolidate_session(self, user_id: str):
        frame = self._current_frame.get(user_id)
        if not frame or not frame.messages:
            return 0
        all_messages = frame.messages
        last_ext = self._last_extraction_turn.get(user_id, 0)
        msg_offset = (last_ext * 2) if last_ext > 0 else 0
        new_messages = all_messages[msg_offset:]
        if len(new_messages) < 2:
            return 0
        await self._consolidate(user_id, new_messages)
        self._last_extraction_turn[user_id] = self._turn_counter.get(user_id, 0)
        frame = self._current_frame.get(user_id)
        if frame:
            frame.memory_extracted = True
            frame.extraction_turn = self._turn_counter.get(user_id, 0)
        self.save_user_context(user_id)
        return len(new_messages)

    async def _async_extract(self, user_id: str, messages: List[Dict[str, str]]):
        from memory_policy import ChatMemoryExtractor
        extractor = ChatMemoryExtractor(self._client)
        user_memories = await memory_engine.get_all_memories(user_id)
        extracted = await extractor.extract_memories(messages, user_id)

        added = 0
        for mem in extracted:
            mt = "kv" if mem.reason and "preference" in mem.reason.lower() else None
            item = await memory_engine.add_memory(
                content=mem.content,
                user_id=user_id,
                layer=mem.layer,
                metadata={"importance": mem.importance, "reason": mem.reason, "source": "chat"},
                skip_dedup=True,
                memory_type=mt,
                importance=mem.importance,
            )
            if item:
                added += 1
                user_memories.append(item)
                if mem.content and len(mem.content) > 5:
                    await memory_engine.update_profile(user_id, mem.content, item.id)

        if added > 0:
            print(f"🧠 Auto-extracted {added} memories for {user_id}")

        frame = self._current_frame.get(user_id)
        if frame:
            frame.memory_extracted = True
            frame.extraction_turn = self._turn_counter.get(user_id, 0)

        return added

    def _should_early_compact(self, user_id: str) -> bool:
        frame = self._current_frame.get(user_id)
        if not frame:
            return False
        msg_count = len(frame.messages)
        if msg_count < EARLY_COMPACT_MIN_MESSAGES:
            return False
        token_count = self._estimate_messages_tokens(frame.messages)
        return token_count > EARLY_COMPACT_TOKEN_THRESHOLD

    async def _early_compact(self, user_id: str) -> bool:
        frame = self._current_frame.get(user_id)
        if not frame or len(frame.messages) < EARLY_COMPACT_MIN_MESSAGES:
            return False

        split_point = len(frame.messages) - EARLY_COMPACT_KEEP_RECENT
        old_messages = frame.messages[:split_point]
        recent_messages = frame.messages[split_point:]

        if not old_messages:
            return False

        summary = await self._generate_structured_summary(old_messages)
        if not summary:
            return False

        if frame.summary:
            frame.summary = summary + "\n\n---Earlier conversation---\n" + frame.summary
        else:
            frame.summary = summary

        frame.messages = recent_messages
        frame.compacted = True

        self._update_note_from_summary(user_id, summary)

        last_ext = self._last_extraction_turn.get(user_id, 0)
        current_turn = self._turn_counter.get(user_id, 0)
        if current_turn > last_ext:
            asyncio.ensure_future(asyncio.to_thread(
                self._sync_consolidate, user_id, old_messages
            ))
            self._last_extraction_turn[user_id] = current_turn

        print(f" Early Compact for {user_id}: summarized {len(old_messages)} old messages, kept {len(recent_messages)} recent")
        self.save_user_context(user_id)
        return True

    def should_autocompact(self, user_id: str) -> bool:
        failures = self._consecutive_compact_failures.get(user_id, 0)
        if failures >= self._max_consecutive_failures:
            return False

        total_tokens = self._get_total_context_tokens(user_id)
        state = self._token_budget.calculate_state(total_tokens)
        return state["is_above_autocompact"]

    async def autocompact(self, user_id: str) -> bool:
        if not self.should_autocompact(user_id):
            return False

        try:
            result = await self._compact_current_frame(user_id)
            if result:
                self._consecutive_compact_failures[user_id] = 0
                return True
            return False
        except Exception as e:
            print(f"⚠️ Autocompact failed for {user_id}: {e}")
            self._consecutive_compact_failures[user_id] = self._consecutive_compact_failures.get(user_id, 0) + 1
            return False

    async def _compact_current_frame(self, user_id: str) -> bool:
        frame = self._current_frame.get(user_id)
        if not frame or len(frame.messages) < 4:
            return False

        pre_tokens = self._estimate_messages_tokens(frame.messages)
        frame.pre_compact_token_count = pre_tokens

        summary = await self._generate_structured_summary(frame.messages)
        if not summary:
            return False

        recent_count = min(self.MIN_RECENT_MESSAGES, len(frame.messages))
        recent_messages = frame.messages[-recent_count:]

        frame.messages = recent_messages
        frame.summary = summary
        frame.compacted = True

        self._update_note_from_summary(user_id, summary)

        post_tokens = self._estimate_messages_tokens(frame.messages) + self._estimate_tokens(summary)
        print(f"📦 AutoCompact for {user_id}: {pre_tokens} → {post_tokens} tokens (saved {pre_tokens - post_tokens})")

        self.save_user_context(user_id)
        return True

    async def _generate_structured_summary(self, messages: List[Dict[str, str]]) -> str:
        if not self._client:
            return self._summarize_frame_fallback(messages)

        conversation = "\n".join([
            f"{'User' if m['role'] == 'user' else 'Assistant'}: {m['content']}"
        ])

        try:
            resp = self._client.chat.completions.create(
                model=config.LLM_MODEL,
                messages=[
                    {"role": "system", "content": COMPACT_SYSTEM_PROMPT},
                    {"role": "user", "content": COMPACT_USER_PROMPT_TEMPLATE.format(conversation=conversation)},
                ],
                max_tokens=COMPACT_MAX_OUTPUT_TOKENS,
                temperature=0,
            )
            return resp.choices[0].message.content.strip()
        except Exception as e:
            print(f"⚠️ Structured summary failed: {e}")
            return self._summarize_frame_fallback(messages)

    def _summarize_frame_fallback(self, frame_or_messages) -> str:
        if isinstance(frame_or_messages, ConversationFrame):
            messages = frame_or_messages.messages
        else:
            messages = frame_or_messages

        if not messages:
            return ""

        user_msgs = [m for m in messages if m["role"] == "user"]
        assistant_msgs = [m for m in messages if m["role"] == "assistant"]

        summary_parts = []
        if user_msgs:
            last_user = user_msgs[-1]["content"][:100]
            summary_parts.append(f"User intent: {last_user}")
        if assistant_msgs:
            last_asst = assistant_msgs[-1]["content"][:100]
            summary_parts.append(f"Assistant response: {last_asst}")

        return " | ".join(summary_parts)

    def _summarize_frame(self, frame: ConversationFrame) -> str:
        if not self._client:
            return self._summarize_frame_fallback(frame)

        try:
            conversation = "\n".join([
                f"{'User' if m['role'] == 'user' else 'Assistant'}: {m['content']}"
                for m in frame.messages
            ])

            resp = self._client.chat.completions.create(
                model=config.LLM_MODEL,
                messages=[
                    {"role": "system", "content": COMPACT_SYSTEM_PROMPT},
                    {"role": "user", "content": COMPACT_USER_PROMPT_TEMPLATE.format(conversation=conversation)},
                ],
                max_tokens=COMPACT_MAX_OUTPUT_TOKENS,
                temperature=0,
            )
            return resp.choices[0].message.content.strip()
        except Exception as e:
            print(f"⚠️ Frame summarization failed: {e}")
            return self._summarize_frame_fallback(frame)

    def _update_note_from_summary(self, user_id: str, summary: str):
        note = self._get_note(user_id)

        if not self._client:
            note.add_to_section("recent_events", summary[:100])
            if len(note.sections["recent_events"]) > 5:
                note.sections["recent_events"] = note.sections["recent_events"][-5:]
            return

        try:
            note_text = note.to_text()
            resp = self._client.chat.completions.create(
                model=config.LLM_MODEL,
                messages=[
                    {"role": "system", "content": (
                        "Update the user's notes based on the conversation summary. Return JSON update instructions:\n"
                        "[{\"action\": \"add\", \"section\": \"recent_events\", \"content\": \"...\"}]\n"
                        "or [{\"action\": \"remove\", \"section\": \"active_topics\", \"content\": \"...\"}]\n\n"
                        "Available sections: user_profile, active_topics, recent_events, emotional_state, pending_items\n"
                        "Rules:\n"
                        "- User profile info → user_profile\n"
                        "- Currently discussed topics → active_topics (max 3)\n"
                        "- Recent events → recent_events (max 5, new replaces old)\n"
                        "- Emotional state → emotional_state (keep only latest 1)\n"
                        "- Pending items → pending_items (max 3)\n"
                        "- IMPORTANT: ALL content MUST be in English\n"
                        "Output ONLY the JSON array."
                    )},
                    {"role": "user", "content": f"Current notes:\n{note_text}\n\nConversation summary:\n{summary}"},
                ],
                max_tokens=300,
                temperature=0,
            )
            text = resp.choices[0].message.content.strip()
            if text.startswith("```"):
                text = re.sub(r'^```\w*\n?', '', text)
                text = re.sub(r'\n?```$', '', text)
            patches = json.loads(text)
            note.apply_patch(patches)

        except Exception as e:
            print(f"⚠️ Note update failed: {e}")
            note.add_to_section("recent_events", summary[:100])

        self.save_user_context(user_id)

    def _update_heap_from_extraction(self, user_id: str, extracted_memories: List[Dict]):
        note = self._get_note(user_id)
        for mem in extracted_memories:
            content = mem.get("content", "")
            layer = mem.get("layer", "episodic")
            if not content:
                continue

            if layer in ("semantic", "atomic_fact", "kv"):
                note.add_to_section("user_profile", content)
                if len(note.sections.get("user_profile", [])) > 8:
                    note.sections["user_profile"] = note.sections["user_profile"][-8:]
            elif layer == "foresight":
                note.add_to_section("pending_items", content)
                if len(note.sections.get("pending_items", [])) > 3:
                    note.sections["pending_items"] = note.sections["pending_items"][-3:]
            else:
                note.add_to_section("recent_events", content)
                if len(note.sections.get("recent_events", [])) > 5:
                    note.sections["recent_events"] = note.sections["recent_events"][-5:]

        self.save_user_context(user_id)

    def should_extract_now(self, user_id: str) -> bool:
        turn = self._turn_counter.get(user_id, 0)
        last_ext = self._last_extraction_turn.get(user_id, 0)
        frame = self._current_frame.get(user_id)
        if not frame or frame.memory_extracted:
            return False
        if len(frame.messages) < config.EXTRACTION_MIN_TURNS:
            return False

        should, reason = self._extraction_scheduler.should_extract(
            turn_count=turn,
            last_extraction_turn=last_ext,
            messages=frame.messages[-8:],
        )
        return should

    async def _build_post_compact_context(self, user_id: str) -> List[Dict[str, str]]:
        context = []
        used_tokens = 0

        try:
            memories = await memory_engine.search_memories(
                query="", user_id=user_id, limit=5,
            )
            if memories:
                mem_texts = []
                for m in memories[:5]:
                    mem_texts.append(f"- {m.content[:80]}")
                mem_text = "\n".join(mem_texts)
                if self._estimate_tokens(mem_text) <= POST_COMPACT_MEMORY_BUDGET:
                    context.append({
                        "role": "system",
                        "content": f"<relevant-memories>\n{mem_text}\n</relevant-memories>",
                    })
                    used_tokens += self._estimate_tokens(mem_text)
        except Exception:
            pass

        profile_data = memory_engine.get_profile(user_id)
        if profile_data:
            profile_items = profile_data.get("explicit_info", [])[:3]
            if profile_items:
                profile_text = "\n".join(
                    f"- {item.get('description', '')}" for item in profile_items
                )
                if self._estimate_tokens(profile_text) <= POST_COMPACT_PROFILE_BUDGET:
                    context.append({
                        "role": "system",
                        "content": f"<user-profile>\n{profile_text}\n</user-profile>",
                    })
                    used_tokens += self._estimate_tokens(profile_text)

        try:
            foresights = await memory_engine.get_memories_by_layer(
                user_id, MemoryLayer.FORESIGHT, limit=3,
            )
            if foresights:
                foresight_text = "\n".join(f"- {f.content[:60]}" for f in foresights[:3])
                if self._estimate_tokens(foresight_text) <= POST_COMPACT_FORESIGHT_BUDGET:
                    context.append({
                        "role": "system",
                        "content": f"<foresight-reminders>\n{foresight_text}\n</foresight-reminders>",
                    })
        except Exception:
            pass

        return context

    def build_context(self, user_id: str, current_query: str = "") -> Dict[str, Any]:
        note = self._get_note(user_id)
        frames = self._get_user_frames(user_id)
        current_frame = self._current_frame.get(user_id)

        note_text = note.to_text()
        note_tokens = self._estimate_tokens(note_text)

        if note_tokens > self._note_token_budget:
            trimmed_sections = {}
            for section, items in note.sections.items():
                budget = self._note_token_budget // len(note.sections)
                section_text = "\n".join(items)
                if self._estimate_tokens(section_text) > budget:
                    max_items = max(1, budget // 10)
                    trimmed_sections[section] = items[-max_items:]
                else:
                    trimmed_sections[section] = items
            note = HeapNote(sections=trimmed_sections)
            note_text = note.to_text()

        context_messages = []

        if note_text.strip():
            fenced_note = ContextFencing.build_heap_note(note_text)
            context_messages.append({
                "role": "system",
                "content": fenced_note,
            })

        profile_data = memory_engine.get_profile(user_id)
        if profile_data:
            from fusion.profile_engine import ProfileMemory, ProfileItem
            profile = ProfileMemory(user_id=user_id)
            for item_data in profile_data.get("explicit_info", []):
                profile.explicit_info.append(ProfileItem(**item_data))
            for item_data in profile_data.get("implicit_traits", []):
                profile.implicit_traits.append(ProfileItem(**item_data))
            profile_text = profile.to_text()
            if profile_text.strip():
                fenced_profile = ContextFencing.build_profile_context(profile_text)
                context_messages.append({
                    "role": "system",
                    "content": fenced_profile,
                })

        summarized_frames = frames[:-3] if len(frames) > 3 else []
        if summarized_frames:
            summaries = []
            for f in summarized_frames:
                if f.summary:
                    tag = f"[{f.topic}]" if f.topic else ""
                    summaries.append(f"- {tag} {f.summary}")
            if summaries:
                context_messages.append({
                    "role": "system",
                    "content": f"<stack-history>\n[Conversation Summaries]\n" + "\n".join(summaries) + "\n</stack-history>",
                })

        recent_frames = frames[-3:] if len(frames) > 3 else frames
        for f in recent_frames:
            if f is current_frame:
                continue
            if f.messages:
                recent_msgs = f.messages[-4:]
                for m in recent_msgs:
                    context_messages.append(m)

        if current_frame and current_frame.messages:
            recent = current_frame.messages[-self.MIN_RECENT_MESSAGES:]
            for m in recent:
                if m not in context_messages:
                    context_messages.append(m)

        total_tokens = sum(self._estimate_tokens(m.get("content", "")) for m in context_messages)

        budget_state = self._token_budget.calculate_state(total_tokens)

        if budget_state["is_above_autocompact"]:
            try:
                loop = asyncio.get_event_loop()
                if loop.is_running():
                    asyncio.ensure_future(self.autocompact(user_id))
            except Exception:
                pass
        elif self._should_early_compact(user_id):
            try:
                loop = asyncio.get_event_loop()
                if loop.is_running():
                    asyncio.ensure_future(self._early_compact(user_id))
            except Exception:
                pass

        while total_tokens > self.MAX_CONTEXT_TOKENS and len(context_messages) > 4:
            removed = context_messages.pop(2)
            total_tokens -= self._estimate_tokens(removed.get("content", ""))

        return {
            "messages": context_messages,
            "note": note,
            "total_frames": len(frames),
            "estimated_tokens": total_tokens,
            "budget_state": budget_state,
        }

    def get_stats(self, user_id: str) -> Dict[str, Any]:
        frames = self._get_user_frames(user_id)
        note = self._get_note(user_id)
        current = self._current_frame.get(user_id)
        total_tokens = self._get_total_context_tokens(user_id)
        budget_state = self._token_budget.calculate_state(total_tokens)

        return {
            "user_id": user_id,
            "total_frames": len(frames),
            "current_frame": current.frame_id if current else None,
            "current_frame_messages": len(current.messages) if current else 0,
            "note_sections": {k: len(v) for k, v in note.sections.items()},
            "turn_counter": self._turn_counter.get(user_id, 0),
            "last_extraction_turn": self._last_extraction_turn.get(user_id, 0),
            "extraction_min_turns": config.EXTRACTION_MIN_TURNS,
            "extraction_max_turns": config.EXTRACTION_MAX_TURNS,
            "total_context_tokens": total_tokens,
            "budget_state": budget_state,
        }

    def get_visualization_data(self, user_id: str) -> Dict[str, Any]:
        frames = self._get_user_frames(user_id)
        note = self._get_note(user_id)
        current = self._current_frame.get(user_id)
        total_tokens = self._get_total_context_tokens(user_id)
        budget_state = self._token_budget.calculate_state(total_tokens)

        stack = []
        for i, f in enumerate(frames):
            is_current = (f is current)
            stack.append({
                "frame_id": f.frame_id,
                "topic": f.topic or f"Topic {i+1}",
                "started_at": f.started_at,
                "ended_at": f.ended_at,
                "summary": f.summary,
                "message_count": len(f.messages),
                "is_current": is_current,
                "memory_extracted": f.memory_extracted,
                "extraction_turn": f.extraction_turn,
                "compacted": f.compacted,
                "pre_compact_token_count": f.pre_compact_token_count,
                "token_estimate": f.token_estimate(),
                "messages": [
                    {"role": m["role"], "content": m["content"][:80]}
                    for m in (f.messages[-6:] if is_current else f.messages[-3:])
                ],
            })

        heap = {
            "sections": {},
            "total_items": 0,
        }
        section_icons = {
            "user_profile": "👤",
            "active_topics": "💬",
            "recent_events": "📅",
            "emotional_state": "😊",
            "pending_items": "📌",
        }
        section_names = {
            "user_profile": "User Profile",
            "active_topics": "Active Topics",
            "recent_events": "Recent Events",
            "emotional_state": "Emotional State",
            "pending_items": "Pending Items",
        }
        for section, items in note.sections.items():
            heap["sections"][section] = {
                "name": section_names.get(section, section),
                "icon": section_icons.get(section, "📝"),
                "items": items,
                "count": len(items),
            }
            heap["total_items"] += len(items)

        return {
            "user_id": user_id,
            "stack": stack,
            "heap": heap,
            "current_frame_id": current.frame_id if current else None,
            "turn_counter": self._turn_counter.get(user_id, 0),
            "last_extraction_turn": self._last_extraction_turn.get(user_id, 0),
            "extraction_config": {
                "min_turns": config.EXTRACTION_MIN_TURNS,
                "max_turns": config.EXTRACTION_MAX_TURNS,
            },
            "context_config": {
                "max_tokens": self.MAX_CONTEXT_TOKENS,
                "min_recent_messages": self.MIN_RECENT_MESSAGES,
            },
            "budget_state": budget_state,
            "total_context_tokens": total_tokens,
            "total_memories": len([m for m in memory_engine._memory_index.values() if m.user_id == user_id]),
        }


context_engine = ContextEngine()
