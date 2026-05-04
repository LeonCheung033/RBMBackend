import json
import re
from typing import List, Dict, Any, Optional, Tuple
from dataclasses import dataclass, field
from openai import OpenAI

from config import config


TRAJECTORY_KEYS = ["Career", "Finance", "Health", "Social Status", "Lifestyle", "Life Events"]

PROFILE_EXTRACTION_PROMPT = """You are a user profile incremental update assistant. Based on new conversation content, update the user profile.

Current user profile:
{current_profile}

New conversation content:
{new_episode}

Profile dimensions (trajectory keys): {trajectory_keys}

Please perform the following operations (JSON array format):
1. "add" - Add new profile item
2. "update" - Update existing profile item (content change)
3. "delete" - Delete outdated profile item

Each item contains:
- action: "add" | "update" | "delete"
- item_type: "explicit_info" (directly stated by user) | "implicit_traits" (inferred characteristics)
- category: Categorize into one of the trajectory keys, or custom
- description: Profile item description
- evidence: Basis (quote original text)
- old_description: Only needed for update, the previous description

Rules:
- Only extract user information, ignore what the assistant said
- Explicit info: What the user directly stated (e.g., "I am a programmer", "I live in Beijing")
- Implicit traits: Inferred from behavior (e.g., frequently chats late at night → likely a night owl)
- Each profile item must have evidence
- Do not duplicate existing profile items
- If nothing needs updating, return an empty array []
- IMPORTANT: ALL output (description, category, evidence) MUST be in English. Translate any non-English content to English.

Output ONLY the JSON array, no explanations."""


@dataclass
class ProfileItem:
    item_type: str
    category: str
    description: str
    evidence: List[str] = field(default_factory=list)
    sources: List[str] = field(default_factory=list)
    trait_name: str = ""
    basis: str = ""


@dataclass
class ProfileMemory:
    user_id: str
    explicit_info: List[ProfileItem] = field(default_factory=list)
    implicit_traits: List[ProfileItem] = field(default_factory=list)
    last_updated: str = ""

    def to_text(self) -> str:
        lines = []
        if self.explicit_info:
            lines.append("## Explicit Info")
            for item in self.explicit_info:
                lines.append(f"- [{item.category}] {item.description}")
                if item.evidence:
                    lines.append(f"  Evidence: {'; '.join(item.evidence[:2])}")
        if self.implicit_traits:
            lines.append("## Implicit Traits")
            for item in self.implicit_traits:
                lines.append(f"- [{item.category}] {item.description}")
                if item.basis:
                    lines.append(f"  Inference basis: {item.basis}")
        return "\n".join(lines)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "user_id": self.user_id,
            "explicit_info": [
                {"category": i.category, "description": i.description,
                 "evidence": i.evidence, "item_type": i.item_type}
                for i in self.explicit_info
            ],
            "implicit_traits": [
                {"category": i.category, "description": i.description,
                 "basis": i.basis, "trait_name": i.trait_name, "item_type": i.item_type}
                for i in self.implicit_traits
            ],
            "last_updated": self.last_updated,
        }

    def total_items(self) -> int:
        return len(self.explicit_info) + len(self.implicit_traits)


class ProfileEngine:
    MAX_ITEMS = 30

    def __init__(self, client: Optional[OpenAI] = None):
        self._client = client
        self._profiles: Dict[str, ProfileMemory] = {}

    def get_profile(self, user_id: str) -> ProfileMemory:
        if user_id not in self._profiles:
            self._profiles[user_id] = ProfileMemory(user_id=user_id)
        return self._profiles[user_id]

    def set_profile(self, user_id: str, profile: ProfileMemory):
        self._profiles[user_id] = profile

    async def update_profile(
        self,
        user_id: str,
        new_episode: str,
        episode_id: str = "",
    ) -> ProfileMemory:
        profile = self.get_profile(user_id)

        if not self._client:
            self._rule_based_update(profile, new_episode)
            return profile

        try:
            current_text = profile.to_text() or "(empty)"
            keys_str = ", ".join(TRAJECTORY_KEYS)

            resp = self._client.chat.completions.create(
                model=config.LLM_MODEL,
                messages=[
                    {"role": "system", "content": PROFILE_EXTRACTION_PROMPT.format(
                        current_profile=current_text,
                        new_episode=new_episode,
                        trajectory_keys=keys_str,
                    )},
                    {"role": "user", "content": new_episode},
                ],
                max_tokens=500,
                temperature=0,
            )
            text = resp.choices[0].message.content.strip()
            if text.startswith("```"):
                text = re.sub(r'^```\w*\n?', '', text)
                text = re.sub(r'\n?```$', '', text)
            updates = json.loads(text)

            for u in updates:
                action = u.get("action", "")
                item_type = u.get("item_type", "explicit_info")
                category = u.get("category", "")
                description = u.get("description", "")
                evidence = u.get("evidence", [])
                if isinstance(evidence, str):
                    evidence = [evidence]

                if action == "add":
                    item = ProfileItem(
                        item_type=item_type,
                        category=category,
                        description=description,
                        evidence=evidence,
                        sources=[episode_id] if episode_id else [],
                    )
                    if item_type == "explicit_info":
                        profile.explicit_info.append(item)
                    else:
                        item.basis = u.get("basis", "")
                        item.trait_name = u.get("trait_name", category)
                        profile.implicit_traits.append(item)

                elif action == "update":
                    old_desc = u.get("old_description", "")
                    target_list = profile.explicit_info if item_type == "explicit_info" else profile.implicit_traits
                    for i, existing in enumerate(target_list):
                        if existing.description == old_desc or old_desc in existing.description:
                            target_list[i] = ProfileItem(
                                item_type=item_type,
                                category=category,
                                description=description,
                                evidence=evidence,
                                sources=existing.sources + ([episode_id] if episode_id else []),
                            )
                            break

                elif action == "delete":
                    target_list = profile.explicit_info if item_type == "explicit_info" else profile.implicit_traits
                    profile.explicit_info = [i for i in profile.explicit_info
                                             if not (i.item_type == item_type and i.description == description)]
                    profile.implicit_traits = [i for i in profile.implicit_traits
                                               if not (i.item_type == item_type and i.description == description)]

            self._enforce_max_items(profile)
            from datetime import datetime
            profile.last_updated = datetime.now().isoformat()

        except Exception as e:
            print(f"⚠️ Profile update failed: {e}")
            self._rule_based_update(profile, new_episode)

        return profile

    def _rule_based_update(self, profile: ProfileMemory, text: str):
        for key in TRAJECTORY_KEYS:
            if key in text:
                item = ProfileItem(
                    item_type="explicit_info",
                    category=key,
                    description=text[:80],
                    evidence=[text[:50]],
                )
                profile.explicit_info.append(item)
                break

        self._enforce_max_items(profile)

    def _enforce_max_items(self, profile: ProfileMemory):
        if len(profile.explicit_info) > self.MAX_ITEMS:
            profile.explicit_info = profile.explicit_info[-self.MAX_ITEMS:]
        if len(profile.implicit_traits) > self.MAX_ITEMS // 2:
            profile.implicit_traits = profile.implicit_traits[-(self.MAX_ITEMS // 2):]

    def align_trajectory_keys(self, profile: ProfileMemory):
        covered = set()
        for item in profile.explicit_info:
            if item.category in TRAJECTORY_KEYS:
                covered.add(item.category)
        for item in profile.implicit_traits:
            if item.category in TRAJECTORY_KEYS:
                covered.add(item.category)
        return covered
