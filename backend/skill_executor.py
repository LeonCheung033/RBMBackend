import asyncio
import json
import os
import logging
from typing import List, Dict, Any, Optional
from dataclasses import dataclass, field

from openai import OpenAI

from config import config
from skill_system import SkillDefinition, skill_loader

logger = logging.getLogger(__name__)


@dataclass
class SkillExecutionResult:
    success: bool = False
    output: str = ""
    artifacts: Dict[str, Any] = field(default_factory=dict)
    error: str = ""


class SkillExecutor:
    SKILL_EXECUTION_PROMPT = """You are executing the skill "{skill_name}".

## Skill Instructions
{skill_body}

## User Request
{user_request}

## Available Context
{context}

## Execution Rules
1. Follow the skill instructions step by step
2. If the skill references scripts, output them as executable code blocks tagged with the language
3. If you need to run code, output it in a code block with ```python or ```bash
4. Be precise and follow the skill's output format
5. If the skill requires information you don't have, say so clearly

Execute the skill now:"""

    def __init__(self, client: Optional[OpenAI] = None):
        self._client = client

    async def execute(
        self,
        skill: SkillDefinition,
        user_request: str,
        context: str = "",
        user_id: str = "default_user",
    ) -> SkillExecutionResult:
        skill_body = skill.get_level2_body()

        if skill.has_references:
            refs = skill.get_references()
            if refs:
                ref_text = "\n".join(
                    f"### {filename}\n{content[:2000]}"
                    for filename, content in refs.items()
                )
                skill_body += f"\n\n## References\n{ref_text}"

        prompt = self.SKILL_EXECUTION_PROMPT.format(
            skill_name=skill.name,
            skill_body=skill_body,
            user_request=user_request,
            context=context or "No additional context provided.",
        )

        if not self._client:
            return SkillExecutionResult(
                success=False,
                error="LLM client not available for skill execution",
            )

        try:
            resp = self._client.chat.completions.create(
                model=config.LLM_MODEL,
                messages=[{"role": "user", "content": prompt}],
                max_tokens=1024,
                temperature=0.3,
            )
            output = resp.choices[0].message.content.strip()

            code_blocks = self._extract_code_blocks(output)
            code_results = {}
            if code_blocks:
                code_results = await self._execute_code_blocks(code_blocks, user_id)

            artifacts = {}
            if code_results:
                artifacts["code_results"] = code_results
                output += "\n\n" + self._format_code_results(code_results)

            return SkillExecutionResult(
                success=True,
                output=output,
                artifacts=artifacts,
            )
        except Exception as e:
            logger.error(f"Skill execution failed for '{skill.name}': {e}")
            return SkillExecutionResult(success=False, error=str(e))

    async def execute_script(
        self,
        script_path: str,
        args: List[str] = None,
        stdin: str = None,
        user_id: str = "default_user",
    ) -> SkillExecutionResult:
        from sandbox_service import sandbox_service

        if not sandbox_service.available:
            return SkillExecutionResult(
                success=False,
                error="Sandbox not available for script execution",
            )

        if not os.path.isfile(script_path):
            return SkillExecutionResult(
                success=False,
                error=f"Script not found: {script_path}",
            )

        try:
            with open(script_path, "r", encoding="utf-8") as f:
                code = f.read()
        except Exception as e:
            return SkillExecutionResult(success=False, error=f"Failed to read script: {e}")

        if script_path.endswith(".py"):
            language = "python"
            if args:
                code = f"import sys\nsys.argv = ['{os.path.basename(script_path)}'] + {json.dumps(args)}\n\n{code}"
        elif script_path.endswith(".sh"):
            language = "bash"
            if args:
                code = " ".join([code] + args)
        elif script_path.endswith(".js"):
            language = "javascript"
        else:
            language = "python"

        result = await sandbox_service.run_code(
            code=code,
            language=language,
            stdin=stdin,
        )

        return SkillExecutionResult(
            success=result.success,
            output=result.stdout,
            artifacts={
                "stderr": result.stderr,
                "return_code": result.return_code,
                "execution_time": result.execution_time,
            },
            error=result.error,
        )

    def _extract_code_blocks(self, text: str) -> List[Dict[str, str]]:
        import re
        blocks = []
        pattern = r'```(\w+)?\s*\n(.*?)```'
        for match in re.finditer(pattern, text, re.DOTALL):
            lang = match.group(1) or "python"
            code = match.group(2).strip()
            if lang in ("python", "bash", "javascript") and code:
                blocks.append({"language": lang, "code": code})
        return blocks

    async def _execute_code_blocks(
        self, blocks: List[Dict[str, str]], user_id: str
    ) -> Dict[int, Dict[str, Any]]:
        from sandbox_service import sandbox_service

        if not sandbox_service.available:
            return {}

        results = {}
        for i, block in enumerate(blocks):
            result = await sandbox_service.run_code(
                code=block["code"],
                language=block["language"],
            )
            results[i] = {
                "language": block["language"],
                "success": result.success,
                "stdout": result.stdout,
                "stderr": result.stderr,
                "error": result.error,
            }

        return results

    def _format_code_results(self, results: Dict[int, Dict[str, Any]]) -> str:
        parts = ["---\n**Execution Results:**"]
        for idx, r in results.items():
            status = "✅" if r["success"] else "❌"
            parts.append(f"\n{status} Code block {idx + 1} ({r['language']}):")
            if r.get("stdout"):
                parts.append(f"```\n{r['stdout']}\n```")
            if r.get("stderr"):
                parts.append(f"stderr: `{r['stderr']}`")
            if r.get("error"):
                parts.append(f"error: `{r['error']}`")
        return "\n".join(parts)


skill_executor = SkillExecutor()

def _ensure_skill_executor_client():
    from openai import OpenAI
    from config import config
    if not skill_executor._client:
        skill_executor._client = OpenAI(
            api_key=config.OPENAI_API_KEY,
            base_url=config.OPENAI_BASE_URL,
        )
    return skill_executor
