import json
import re
from typing import List, Dict, Any, Optional
from dataclasses import dataclass, field
from openai import OpenAI

from config import config


SKILL_CREATION_PROMPT = """You are a skill extraction assistant. Based on the task execution process, extract a reusable skill.

Task description: {task_intent}
Execution process: {approach}
Key insight: {key_insight}

Please generate a skill containing:
- name: Skill name (short, in English)
- description: One-sentence description
- content: Detailed step-by-step instructions (Markdown format)
- confidence: Confidence level (0-1)

Output ONLY JSON, no explanations."""


@dataclass
class SkillItem:
    id: str
    name: str
    description: str
    content: str
    confidence: float = 0.5
    maturity_score: float = 0.0
    cluster_id: str = ""
    created_at: str = ""
    usage_count: int = 0
    user_id: str = ""

    def to_dict(self) -> Dict[str, Any]:
        return {
            "id": self.id, "name": self.name, "description": self.description,
            "content": self.content, "confidence": self.confidence,
            "maturity_score": self.maturity_score, "cluster_id": self.cluster_id,
            "created_at": self.created_at, "usage_count": self.usage_count,
            "user_id": self.user_id,
        }


class SkillEngine:
    MIN_QUALITY_SCORE = 0.7
    MATURITY_INCREMENT = 0.1
    MAX_SKILL_CONTENT_CHARS = 100000

    def __init__(self, client: Optional[OpenAI] = None):
        self._client = client
        self._skills: Dict[str, List[SkillItem]] = {}

    def _get_user_skills(self, user_id: str) -> List[SkillItem]:
        if user_id not in self._skills:
            self._skills[user_id] = []
        return self._skills[user_id]

    async def maybe_create_skill(
        self,
        user_id: str,
        task_intent: str,
        approach: str,
        quality_score: float = 0.0,
        key_insight: str = "",
    ) -> Optional[SkillItem]:
        if quality_score < self.MIN_QUALITY_SCORE and not key_insight:
            return None

        if not self._client:
            return None

        try:
            resp = self._client.chat.completions.create(
                model=config.LLM_MODEL,
                messages=[
                    {"role": "system", "content": SKILL_CREATION_PROMPT.format(
                        task_intent=task_intent, approach=approach, key_insight=key_insight,
                    )},
                    {"role": "user", "content": f"Task: {task_intent}\nProcess: {approach}"},
                ],
                max_tokens=500,
                temperature=0.3,
            )
            text = resp.choices[0].message.content.strip()
            if text.startswith("```"):
                text = re.sub(r'^```\w*\n?', '', text)
                text = re.sub(r'\n?```$', '', text)
            result = json.loads(text)

            name = result.get("name", "").strip()
            if not name:
                return None

            from fusion.security import SecurityScanner
            content = result.get("content", "")
            threat = SecurityScanner.scan_content(content)
            if threat:
                print(f"⚠️ Skill creation blocked: {threat}")
                return None

            import hashlib
            from datetime import datetime
            skill_id = f"skill_{hashlib.md5(f'{user_id}:{name}'.encode()).hexdigest()[:8]}"

            existing = None
            for s in self._get_user_skills(user_id):
                if s.name == name:
                    existing = s
                    break

            if existing:
                existing.content = content
                existing.description = result.get("description", existing.description)
                existing.confidence = max(existing.confidence, float(result.get("confidence", 0.5)))
                existing.maturity_score = min(1.0, existing.maturity_score + self.MATURITY_INCREMENT)
                return existing

            skill = SkillItem(
                id=skill_id,
                name=name,
                description=result.get("description", ""),
                content=content,
                confidence=float(result.get("confidence", 0.5)),
                maturity_score=self.MATURITY_INCREMENT,
                user_id=user_id,
                created_at=datetime.now().isoformat(),
            )
            self._get_user_skills(user_id).append(skill)
            print(f"🔧 Skill created: {name}")
            return skill

        except Exception as e:
            print(f"⚠️ Skill creation failed: {e}")
            return None

    def retrieve_skills(self, query: str, user_id: str, top_k: int = 3) -> List[SkillItem]:
        import jieba
        query_tokens = set(
            [w for w in jieba.cut(query) if re.match(r'[\u4e00-\u9fff]+', w) and len(w) >= 2]
            + re.findall(r'[a-zA-Z]{3,}', query)
        )

        scored = []
        for skill in self._get_user_skills(user_id):
            skill_tokens = set(
                [w for w in jieba.cut(skill.description + " " + skill.content)
                 if re.match(r'[\u4e00-\u9fff]+', w) and len(w) >= 2]
                + re.findall(r'[a-zA-Z]{3,}', skill.description + " " + skill.name)
            )
            overlap = len(query_tokens & skill_tokens)
            if overlap > 0:
                score = overlap / max(len(query_tokens), 1)
                score *= (1 + skill.maturity_score)
                scored.append((skill, score))

        scored.sort(key=lambda x: x[1], reverse=True)
        return [s for s, _ in scored[:top_k]]

    def increment_usage(self, skill_id: str, user_id: str):
        for skill in self._get_user_skills(user_id):
            if skill.id == skill_id:
                skill.usage_count += 1
                skill.maturity_score = min(1.0, skill.maturity_score + self.MATURITY_INCREMENT)
                break

    def get_all_skills(self, user_id: str) -> List[SkillItem]:
        return self._get_user_skills(user_id)
