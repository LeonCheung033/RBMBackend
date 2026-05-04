from datetime import datetime
from typing import List, Dict, Any, Optional
from dataclasses import dataclass
from openai import OpenAI
from config import config
from models import MemoryItem, MemoryLayer


@dataclass
class EmotionResult:
    valence: float = 0.0
    arousal: float = 0.0
    emotion_label: str = "neutral"
    confidence: float = 0.0


class EmotionAnalyzer:
    EMOTION_LABELS_ZH = {
        "joy": "开心", "sadness": "悲伤", "anger": "愤怒",
        "fear": "恐惧", "surprise": "惊讶", "disgust": "厌恶",
        "trust": "信任", "anticipation": "期待", "neutral": "中性"
    }

    def __init__(self, client: Optional[OpenAI] = None):
        self._client = client

    async def analyze(self, text: str) -> EmotionResult:
        if not self._client:
            return self._rule_based_analyze(text)

        try:
            resp = self._client.chat.completions.create(
                model=config.LLM_MODEL,
                messages=[
                    {"role": "system", "content": (
                        "You are an emotion analysis assistant. Analyze the emotional state of the text and return JSON format:\n"
                        '{"valence": -1 to 1 (negative to positive), "arousal": 0 to 1 (calm to excited), '
                        '"emotion_label": "joy/sadness/anger/fear/surprise/disgust/trust/anticipation/neutral", '
                        '"confidence": 0 to 1}\nOutput ONLY JSON, no explanations.'
                    )},
                    {"role": "user", "content": text},
                ],
                max_tokens=100,
                temperature=0,
            )
            import json
            result = json.loads(resp.choices[0].message.content.strip())
            return EmotionResult(
                valence=float(result.get("valence", 0)),
                arousal=float(result.get("arousal", 0)),
                emotion_label=result.get("emotion_label", "neutral"),
                confidence=float(result.get("confidence", 0)),
            )
        except Exception:
            return self._rule_based_analyze(text)

    def _rule_based_analyze(self, text: str) -> EmotionResult:
        positive_words = {"happy", "glad", "like", "great", "good", "nice", "satisfied", "thanks",
                         "joy", "blessed", "excited", "looking forward", "awesome", "perfect", "smooth",
                         "wonderful", "amazing", "love", "fantastic"}
        positive_words_zh = {"开心", "高兴", "喜欢", "好", "棒", "满意", "谢谢", "快乐", "兴奋",
                            "期待", "完美", "顺利", "精彩", "爱", "幸福", "不错", "赞", "舒服"}
        negative_words = {"sad", "upset", "hate", "annoyed", "tired", "stress", "anxiety", "worry",
                         "afraid", "nervous", "disappointed", "angry", "furious", "overwhelmed", "bad",
                         "depressed", "frustrated", "exhausted"}
        negative_words_zh = {"难过", "伤心", "讨厌", "烦", "累", "压力", "焦虑", "担心",
                            "害怕", "紧张", "失望", "生气", "愤怒", "崩溃", "糟糕",
                            "抑郁", "沮丧", "疲惫", "无聊", "郁闷", "不舒服", "痛"}
        high_arousal_words = {"excited", "thrilled", "furious", "overwhelmed", "super", "very", "extremely",
                             "incredibly", "absolutely", "passionate"}
        high_arousal_words_zh = {"超级", "非常", "极其", "太", "特别", "超级", "疯狂", "激动"}

        text_lower = text.lower()
        pos_count = sum(1 for w in positive_words if w in text_lower)
        pos_count += sum(1 for w in positive_words_zh if w in text)
        neg_count = sum(1 for w in negative_words if w in text_lower)
        neg_count += sum(1 for w in negative_words_zh if w in text)
        arousal_count = sum(1 for w in high_arousal_words if w in text_lower)
        arousal_count += sum(1 for w in high_arousal_words_zh if w in text)

        valence = (pos_count - neg_count) / max(pos_count + neg_count, 1)
        arousal = min(arousal_count / 3.0, 1.0)

        if valence > 0.3:
            label = "joy"
        elif valence < -0.3:
            label = "sadness" if arousal < 0.5 else "anger"
        else:
            label = "neutral"

        return EmotionResult(
            valence=valence,
            arousal=arousal,
            emotion_label=label,
            confidence=0.6,
        )


class CompanionScheduler:
    SCENARIOS = {
        "morning_greeting": {
            "time_range": (7, 9),
            "conditions": ["has_routine", "new_day"],
            "message_template": "早上好！{greeting}",
        },
        "evening_companion": {
            "time_range": (21, 23),
            "conditions": ["has_stress_signal", "low_mood"],
            "message_template": "今天辛苦了，{comfort}",
        },
        "exercise_check": {
            "time_range": (17, 19),
            "conditions": ["has_exercise_plan"],
            "message_template": "该运动啦！{motivation}",
        },
        "study_reminder": {
            "time_range": (19, 21),
            "conditions": ["has_study_goal"],
            "message_template": "学习时间到～{encouragement}",
        },
    }

    def __init__(self, client: Optional[OpenAI] = None):
        self._client = client

    async def should_interact(
        self, user_id: str, profile_dict: Optional[Dict], recent_emotions: List[EmotionResult]
    ) -> Optional[Dict[str, Any]]:
        now = datetime.now()
        hour = now.hour

        for scenario_name, scenario in self.SCENARIOS.items():
            start, end = scenario["time_range"]
            if not (start <= hour <= end):
                continue

            if self._check_conditions(scenario["conditions"], profile_dict, recent_emotions):
                return {
                    "scenario": scenario_name,
                    "message_template": scenario["message_template"],
                    "user_id": user_id,
                    "confidence": 0.7,
                }

        if recent_emotions:
            latest = recent_emotions[-1]
            if latest.valence < -0.5 and latest.arousal > 0.5:
                return {
                    "scenario": "emotional_support",
                    "message_template": "看起来你不太开心，{comfort}",
                    "user_id": user_id,
                    "confidence": 0.8,
                }

        return None

    def _check_conditions(
        self, conditions: List[str], profile_dict: Optional[Dict], emotions: List[EmotionResult]
    ) -> bool:
        if not profile_dict:
            return False

        all_items = profile_dict.get("explicit_info", []) + profile_dict.get("implicit_traits", [])
        categories = [item.get("category", "") for item in all_items]
        descriptions = " ".join(item.get("description", "") for item in all_items)

        for cond in conditions:
            if cond == "has_routine":
                if any(c in ("生活习惯", "发生事件") for c in categories):
                    return True
            if cond == "has_stress_signal":
                if "压力" in descriptions or "健康相关" in categories:
                    return True
            if cond == "low_mood" and emotions:
                if emotions[-1].valence < -0.3:
                    return True
            if cond == "has_exercise_plan":
                if "运动" in descriptions or "跑步" in descriptions:
                    return True
            if cond == "has_study_goal":
                if "吉他" in descriptions or "学习" in descriptions:
                    return True
        return False
