import json
import logging
from datetime import datetime
from typing import List, Dict, Any, Optional
from dataclasses import dataclass, field
from openai import OpenAI

from config import config
from proactive_scheduler import ProactiveAction

logger = logging.getLogger(__name__)


@dataclass
class UserContext:
    user_id: str
    profile: Dict[str, Any] = field(default_factory=dict)
    recent_emotions: List[Dict[str, Any]] = field(default_factory=list)
    recent_topics: List[str] = field(default_factory=list)
    last_interaction: Optional[str] = None
    active_goals: List[str] = field(default_factory=list)
    time_of_day: str = ""
    day_of_week: str = ""
    silence_duration_minutes: float = 0.0


class ProactiveDecisionEngine:
    DECISION_PROMPT = """You are a proactive companion decision engine. Based on the user context, decide whether the companion should proactively reach out.

User Context:
- Profile: {profile_summary}
- Recent emotions: {emotion_summary}
- Recent topics: {topic_summary}
- Active goals/plans: {goals_summary}
- Time: {time_info}
- Silence duration: {silence_info}
- Last interaction: {last_interaction_info}

Decision Rules:
1. DO NOT reach out if silence < 30 minutes (too frequent)
2. DO NOT reach out during typical sleep hours (23:00-07:00)
3. DO reach out if the user has an upcoming plan/event within 2 hours
4. DO reach out if the user's emotional trend is declining over 3+ interactions
5. DO reach out if there's a relevant time-based trigger (morning greeting, evening check-in)
6. DO reach out if the user mentioned something important earlier that deserves follow-up
7. Vary your approach — don't always use the same greeting pattern
8. Consider the user's communication style from their profile

Return JSON:
{{
    "should_act": true/false,
    "scenario": "morning_greeting|evening_checkin|goal_followup|emotional_support|event_reminder|curiosity_share|idle_checkin",
    "message": "the actual message to send (in the user's language)",
    "urgency": 0.0-1.0,
    "reason": "why this proactive action is appropriate"
}}

If should_act is false, return: {{"should_act": false}}
Output ONLY JSON, no explanations."""

    def __init__(self, client: Optional[OpenAI] = None):
        self._client = client or OpenAI(
            api_key=config.OPENAI_API_KEY,
            base_url=config.OPENAI_BASE_URL,
        )

    async def decide(self, context: UserContext) -> Optional[ProactiveAction]:
        if context.silence_duration_minutes < 30:
            return None

        hour = datetime.now().hour
        if 23 <= hour or hour < 7:
            return None

        prompt = self.DECISION_PROMPT.format(
            profile_summary=self._summarize_profile(context.profile),
            emotion_summary=self._summarize_emotions(context.recent_emotions),
            topic_summary=", ".join(context.recent_topics[-5:]) or "none",
            goals_summary=", ".join(context.active_goals) or "none",
            time_info=context.time_of_day or datetime.now().strftime("%H:%M %A"),
            silence_info=f"{context.silence_duration_minutes:.0f} minutes",
            last_interaction_info=context.last_interaction or "unknown",
        )

        try:
            resp = self._client.chat.completions.create(
                model=config.LLM_MODEL,
                messages=[{"role": "user", "content": prompt}],
                max_tokens=200,
                temperature=0.7,
            )
            text = resp.choices[0].message.content.strip()
            if text.startswith("```"):
                text = text.strip("`").strip()
                if text.startswith("json"):
                    text = text[4:].strip()
            result = json.loads(text)

            if not result.get("should_act", False):
                return None

            return ProactiveAction(
                scenario=result.get("scenario", "idle_checkin"),
                message=result.get("message", ""),
                urgency=float(result.get("urgency", 0.5)),
                channel="sse",
                metadata={"reason": result.get("reason", ""), "user_id": context.user_id},
            )
        except Exception as e:
            logger.error(f"Proactive decision failed: {e}")
            return self._fallback_decide(context)

    def _fallback_decide(self, context: UserContext) -> Optional[ProactiveAction]:
        hour = datetime.now().hour

        if 7 <= hour <= 9 and context.silence_duration_minutes > 120:
            return ProactiveAction(
                scenario="morning_greeting",
                message="早上好！新的一天开始啦～",
                urgency=0.3,
                channel="sse",
                metadata={"user_id": context.user_id, "fallback": True},
            )

        if 21 <= hour <= 23 and context.silence_duration_minutes > 120:
            return ProactiveAction(
                scenario="evening_checkin",
                message="今天辛苦了，早点休息哦～",
                urgency=0.3,
                channel="sse",
                metadata={"user_id": context.user_id, "fallback": True},
            )

        if context.silence_duration_minutes > 360:
            return ProactiveAction(
                scenario="idle_checkin",
                message="好久没聊了，最近怎么样？",
                urgency=0.2,
                channel="sse",
                metadata={"user_id": context.user_id, "fallback": True},
            )

        return None

    def _summarize_profile(self, profile: Dict[str, Any]) -> str:
        if not profile:
            return "No profile data"
        items = profile.get("explicit_info", []) + profile.get("implicit_traits", [])
        if not items:
            return "No profile items"
        return "; ".join(
            f"{item.get('category', '?')}: {item.get('description', '?')}"
            for item in items[:10]
        )

    def _summarize_emotions(self, emotions: List[Dict[str, Any]]) -> str:
        if not emotions:
            return "No recent emotion data"
        labels = [e.get("emotion_label", "?") for e in emotions[-5:]]
        avg_valence = sum(e.get("valence", 0) for e in emotions[-5:]) / max(len(emotions[-5:]), 1)
        trend = "declining" if len(emotions) >= 3 and emotions[-1].get("valence", 0) < emotions[-3].get("valence", 0) else "stable"
        return f"Recent: {', '.join(labels)}, avg valence: {avg_valence:.2f}, trend: {trend}"

    async def build_context(self, user_id: str, memory_engine, companion_engine=None) -> UserContext:
        from memory_engine import memory_engine as me
        engine = memory_engine or me

        profile = engine.get_profile(user_id) or {}

        recent_memories = [
            m for m in engine._memory_index.values()
            if m.user_id == user_id
        ]
        recent_memories.sort(key=lambda m: m.created_at if hasattr(m, 'created_at') else "", reverse=True)
        recent_topics = [m.content[:50] for m in recent_memories[:10]]

        active_goals = [
            m.content for m in recent_memories[:20]
            if any(kw in m.content.lower() for kw in ["plan", "goal", "going to", "打算", "计划", "准备"])
        ][:5]

        now = datetime.now()
        time_of_day = now.strftime("%H:%M %A")

        silence_minutes = 0.0
        if recent_memories:
            try:
                last_time = datetime.fromisoformat(recent_memories[0].created_at) if hasattr(recent_memories[0], 'created_at') and recent_memories[0].created_at else now
                silence_minutes = (now - last_time).total_seconds() / 60
            except (ValueError, TypeError):
                pass

        return UserContext(
            user_id=user_id,
            profile=profile,
            recent_topics=recent_topics,
            active_goals=active_goals,
            time_of_day=time_of_day,
            day_of_week=now.strftime("%A"),
            silence_duration_minutes=silence_minutes,
        )


proactive_decision_engine = ProactiveDecisionEngine()
