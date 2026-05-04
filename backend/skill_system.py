import os
import re
import json
import yaml
import logging
from typing import List, Dict, Any, Optional
from dataclasses import dataclass, field
from pathlib import Path

from config import config

logger = logging.getLogger(__name__)

SKILLS_DIR = os.path.join(config.DATA_DIR, "skills")
BUILTIN_SKILLS_DIR = os.path.join(os.path.dirname(__file__), "skills")


@dataclass
class SkillDefinition:
    name: str = ""
    description: str = ""
    version: str = "1.0.0"
    author: str = ""
    user_invocable: bool = True
    disable_model_invocation: bool = False
    triggers: List[str] = field(default_factory=list)
    requires_env: List[str] = field(default_factory=list)
    requires_bins: List[str] = field(default_factory=list)
    capabilities: List[str] = field(default_factory=list)
    metadata: Dict[str, Any] = field(default_factory=dict)
    body: str = ""
    skill_dir: str = ""
    source: str = "builtin"
    user_id: str = ""

    @property
    def has_scripts(self) -> bool:
        if not self.skill_dir:
            return False
        scripts_dir = os.path.join(self.skill_dir, "scripts")
        return os.path.isdir(scripts_dir) and bool(os.listdir(scripts_dir))

    @property
    def has_references(self) -> bool:
        if not self.skill_dir:
            return False
        refs_dir = os.path.join(self.skill_dir, "references")
        return os.path.isdir(refs_dir) and bool(os.listdir(refs_dir))

    def get_scripts(self) -> List[str]:
        if not self.skill_dir:
            return []
        scripts_dir = os.path.join(self.skill_dir, "scripts")
        if not os.path.isdir(scripts_dir):
            return []
        return [
            os.path.join(scripts_dir, f)
            for f in sorted(os.listdir(scripts_dir))
            if f.endswith((".py", ".sh", ".js"))
        ]

    def get_references(self) -> Dict[str, str]:
        if not self.skill_dir:
            return {}
        refs_dir = os.path.join(self.skill_dir, "references")
        if not os.path.isdir(refs_dir):
            return {}
        result = {}
        for f in sorted(os.listdir(refs_dir)):
            if f.endswith((".md", ".txt", ".json")):
                path = os.path.join(refs_dir, f)
                try:
                    with open(path, "r", encoding="utf-8") as fh:
                        result[f] = fh.read()
                except Exception:
                    pass
        return result

    def get_level1_summary(self) -> str:
        return f"- {self.name}: {self.description}"

    def get_level2_body(self) -> str:
        body = self.body
        if self.skill_dir:
            body = body.replace("{baseDir}", self.skill_dir)
        return body

    def to_dict(self) -> Dict[str, Any]:
        return {
            "name": self.name,
            "description": self.description,
            "version": self.version,
            "author": self.author,
            "user_invocable": self.user_invocable,
            "triggers": self.triggers,
            "requires_env": self.requires_env,
            "requires_bins": self.requires_bins,
            "capabilities": self.capabilities,
            "has_scripts": self.has_scripts,
            "has_references": self.has_references,
            "source": self.source,
            "user_id": self.user_id,
        }


def parse_skill_md(content: str, skill_dir: str = "", source: str = "builtin", user_id: str = "") -> Optional[SkillDefinition]:
    if not content.strip():
        return None

    frontmatter = {}
    body = content

    fm_match = re.match(r'^---\s*\n(.*?)\n---\s*\n(.*)', content, re.DOTALL)
    if fm_match:
        try:
            frontmatter = yaml.safe_load(fm_match.group(1)) or {}
        except yaml.YAMLError as e:
            logger.warning(f"Failed to parse skill frontmatter: {e}")
            return None
        body = fm_match.group(2)

    name = frontmatter.get("name", "")
    if not name:
        dirname = os.path.basename(skill_dir) if skill_dir else "unknown"
        name = dirname.replace("_", "-")

    description = frontmatter.get("description", "")
    metadata = frontmatter.get("metadata", {}) or {}
    openclaw_meta = metadata.get("openclaw", {}) or metadata.get("clawdbot", {}) or {}
    requires = openclaw_meta.get("requires", {}) or {}

    return SkillDefinition(
        name=name,
        description=description,
        version=str(frontmatter.get("version", "1.0.0")),
        author=frontmatter.get("author", ""),
        user_invocable=frontmatter.get("user-invocable", True),
        disable_model_invocation=frontmatter.get("disable-model-invocation", False),
        triggers=frontmatter.get("triggers", []),
        requires_env=requires.get("env", []),
        requires_bins=requires.get("bins", []),
        capabilities=frontmatter.get("capabilities", []),
        metadata=frontmatter,
        body=body.strip(),
        skill_dir=skill_dir,
        source=source,
        user_id=user_id,
    )


class SkillLoader:
    def __init__(self):
        self._skills: Dict[str, SkillDefinition] = {}
        self._user_skills: Dict[str, Dict[str, SkillDefinition]] = {}

    def load_all(self):
        self._skills.clear()
        self._load_directory(BUILTIN_SKILLS_DIR, source="builtin")
        self._load_directory(SKILLS_DIR, source="user")
        logger.info(f"Loaded {len(self._skills)} skills")

    def _load_directory(self, base_dir: str, source: str = "builtin", user_id: str = ""):
        if not os.path.isdir(base_dir):
            return

        for entry in sorted(os.listdir(base_dir)):
            skill_dir = os.path.join(base_dir, entry)
            if not os.path.isdir(skill_dir):
                continue

            skill_md_path = os.path.join(skill_dir, "SKILL.md")
            if not os.path.isfile(skill_md_path):
                continue

            try:
                with open(skill_md_path, "r", encoding="utf-8") as f:
                    content = f.read()
                skill = parse_skill_md(content, skill_dir=skill_dir, source=source, user_id=user_id)
                if skill and skill.name:
                    self._skills[skill.name] = skill
                    if user_id:
                        if user_id not in self._user_skills:
                            self._user_skills[user_id] = {}
                        self._user_skills[user_id][skill.name] = skill
            except Exception as e:
                logger.error(f"Failed to load skill from {skill_dir}: {e}")

    def load_user_skills(self, user_id: str):
        user_dir = os.path.join(SKILLS_DIR, user_id)
        if user_id not in self._user_skills:
            self._user_skills[user_id] = {}
        existing = {name for name, s in self._skills.items() if s.user_id == user_id}
        for name in existing:
            self._skills.pop(name, None)
        self._load_directory(user_dir, source="user", user_id=user_id)

    def get_skill(self, name: str) -> Optional[SkillDefinition]:
        return self._skills.get(name)

    def get_all_skills(self) -> List[SkillDefinition]:
        return list(self._skills.values())

    def get_skills_for_user(self, user_id: str) -> List[SkillDefinition]:
        skills = list(self._skills.values())
        user_specific = self._user_skills.get(user_id, {})
        for name, skill in user_specific.items():
            if name not in self._skills:
                skills.append(skill)
        return skills

    def find_matching_skills(self, query: str, user_id: str = "", top_k: int = 3) -> List[SkillDefinition]:
        query_lower = query.lower()
        query_tokens = set(re.findall(r'[a-zA-Z]{2,}', query_lower))
        query_tokens.update(re.findall(r'[\u4e00-\u9fff]{2,}', query))

        candidates = self.get_skills_for_user(user_id)
        scored = []

        for skill in candidates:
            if skill.disable_model_invocation:
                continue
            score = 0.0

            desc_lower = skill.description.lower()
            name_lower = skill.name.lower()
            if query_lower in desc_lower or query_lower in name_lower:
                score += 1.0

            skill_tokens = set(re.findall(r'[a-zA-Z]{2,}', desc_lower + " " + name_lower))
            skill_tokens.update(re.findall(r'[\u4e00-\u9fff]{2,}', desc_lower))
            overlap = len(query_tokens & skill_tokens)
            if overlap > 0:
                score += 0.5 * overlap / max(len(query_tokens), 1)

            for trigger in skill.triggers:
                if trigger.lower() in query_lower:
                    score += 0.8

            if score > 0:
                scored.append((skill, score))

        scored.sort(key=lambda x: x[1], reverse=True)
        return [s for s, _ in scored[:top_k]]

    def create_skill_from_definition(self, skill: SkillDefinition, user_id: str = "") -> bool:
        if user_id:
            skill_dir = os.path.join(SKILLS_DIR, user_id, skill.name)
        else:
            skill_dir = os.path.join(SKILLS_DIR, skill.name)

        os.makedirs(skill_dir, exist_ok=True)
        skill.skill_dir = skill_dir
        skill.source = "user" if user_id else "user"
        skill.user_id = user_id

        frontmatter = {
            "name": skill.name,
            "description": skill.description,
            "version": skill.version,
        }
        if skill.triggers:
            frontmatter["triggers"] = skill.triggers
        if skill.requires_env:
            frontmatter["metadata"] = {
                "openclaw": {"requires": {"env": skill.requires_env}}
            }

        content = f"---\n{yaml.dump(frontmatter, allow_unicode=True, default_flow_style=False).strip()}\n---\n\n{skill.body}\n"

        skill_md_path = os.path.join(skill_dir, "SKILL.md")
        with open(skill_md_path, "w", encoding="utf-8") as f:
            f.write(content)

        self._skills[skill.name] = skill
        if user_id:
            if user_id not in self._user_skills:
                self._user_skills[user_id] = {}
            self._user_skills[user_id][skill.name] = skill

        logger.info(f"Skill '{skill.name}' created at {skill_dir}")
        return True

    def delete_skill(self, name: str, user_id: str = "") -> bool:
        skill = self._skills.get(name)
        if not skill:
            return False

        if skill.skill_dir and os.path.isdir(skill.skill_dir):
            import shutil
            shutil.rmtree(skill.skill_dir, ignore_errors=True)

        self._skills.pop(name, None)
        if user_id and user_id in self._user_skills:
            self._user_skills[user_id].pop(name, None)

        return True


skill_loader = SkillLoader()
