import re
from typing import List, Dict, Optional
from dataclasses import dataclass


@dataclass
class ExtractionSignal:
    signal_type: str
    confidence: float
    description: str


class ExtractionScheduler:
    MIN_TURNS = 2
    MAX_TURNS = 8
    IMPORTANCE_THRESHOLD = 0.7

    HIGH_IMPORTANCE_PATTERNS = [
        (r'(?:allerg|cannot eat|doctor said|medical)', "health_safety"),
        (r'(?:actually I|to be honest|frankly|I like|I don\'t like|I love|I hate|I prefer|my favorite)', "preference_declaration"),
        (r'(?:decided to|planning to|going to|I will|I\'m going to|I want to)', "goal_commitment"),
        (r'(?:moved to|changed job|broke up|got married|my name is|I\'m called|I work as|I am a)', "life_event"),
        (r'(?:纠正|不对|不是这样的|我说的是)', "user_correction"),
        (r'(?:其实我|说实话|坦白讲|我喜欢|我不喜欢|我爱|我讨厌|我偏好)', "preference_declaration"),
        (r'(?:决定了|打算|计划|一定要|我要|我准备)', "goal_commitment"),
        (r'(?:搬家|换工作|分手|离职|结婚|我叫|我的名字)', "life_event"),
        (r'(?:过敏|禁忌|不能吃|不能做|医生说)', "health_safety"),
    ]

    TOPIC_CHANGE_PATTERNS = [
        r'(?:by the way|speaking of|anyway|on another note|changing the subject)',
        r'(?:对了|说起|顺便|换个话题|话说回来)',
        r'(?:另外|还有|不过|但是呢)',
    ]

    ENDING_PATTERNS = [
        r'(?:goodbye|bye|good night|see you|talk later|gotta go|I should go)',
        r'(?:再见|拜拜|晚安|下次聊|先这样)',
        r'(?:我要去|我得去|先忙|回头聊)',
    ]

    def detect_signals(self, messages: List[Dict[str, str]]) -> List[ExtractionSignal]:
        signals = []
        for msg in messages:
            if msg.get("role") != "user":
                continue
            content = msg.get("content", "")

            for pattern, sig_type in self.HIGH_IMPORTANCE_PATTERNS:
                if re.search(pattern, content, re.IGNORECASE):
                    signals.append(ExtractionSignal(
                        signal_type=sig_type,
                        confidence=0.9,
                        description=f"High importance: {sig_type}",
                    ))

            for pattern in self.TOPIC_CHANGE_PATTERNS:
                if re.search(pattern, content, re.IGNORECASE):
                    signals.append(ExtractionSignal(
                        signal_type="topic_change",
                        confidence=0.7,
                        description="Topic shift detected",
                    ))

            for pattern in self.ENDING_PATTERNS:
                if re.search(pattern, content, re.IGNORECASE):
                    signals.append(ExtractionSignal(
                        signal_type="conversation_ending",
                        confidence=0.8,
                        description="Conversation ending detected",
                    ))

        return signals

    def should_extract(
        self,
        turn_count: int,
        last_extraction_turn: int,
        messages: Optional[List[Dict[str, str]]] = None,
    ) -> tuple:
        gap = turn_count - last_extraction_turn

        if gap >= self.MAX_TURNS:
            return True, "max_interval_reached"

        if messages:
            signals = self.detect_signals(messages)
            for sig in signals:
                if sig.signal_type in ("health_safety", "user_correction",
                                       "preference_declaration", "goal_commitment",
                                       "life_event", "conversation_ending"):
                    if gap >= self.MIN_TURNS:
                        return True, f"high_importance_signal:{sig.signal_type}"
                if sig.signal_type == "topic_change":
                    if gap >= self.MIN_TURNS:
                        return True, "topic_change"

        return False, "not_yet"
