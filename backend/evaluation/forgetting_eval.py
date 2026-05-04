import math
import random
from datetime import datetime, timedelta
from typing import List, Dict, Any, Tuple
from dataclasses import dataclass, field

from fusion.forgetting_engine import ForgettingEngine, ForgettingMode, ForgettingScore
from models import MemoryItem, MemoryLayer


@dataclass
class SimulatedInteraction:
    timestamp: datetime
    memory_id: str
    event_type: str
    round_number: int = 0
    detail: str = ""


@dataclass
class ForgettingSnapshot:
    day: int
    memory_id: str
    mode: str
    score: float
    time_component: float
    retrieve_component: float
    inhibited: bool


@dataclass
class CurveComparisonResult:
    mode: ForgettingMode
    avg_retention_30d: float
    avg_retention_90d: float
    avg_retention_180d: float
    half_life_days: float
    snapshots: List[ForgettingSnapshot] = field(default_factory=list)


class ForgettingEvaluator:
    def __init__(self):
        self.engine = ForgettingEngine(max_memories=200)

    def generate_synthetic_memories(
        self, count: int = 20, start_date: datetime = None
    ) -> List[MemoryItem]:
        if start_date is None:
            start_date = datetime.now() - timedelta(days=180)

        memory_templates = [
            ("我喜欢喝冰美式咖啡", MemoryLayer.SEMANTIC, 0.8),
            ("我的工作是后端开发工程师", MemoryLayer.SEMANTIC, 0.7),
            ("我住在上海浦东", MemoryLayer.SEMANTIC, 0.7),
            ("我每天早上跑步5公里", MemoryLayer.EPISODIC, 0.6),
            ("我在学吉他", MemoryLayer.EPISODIC, 0.5),
            ("我有一只橘猫叫小橘", MemoryLayer.SEMANTIC, 0.7),
            ("我最喜欢的电影是星际穿越", MemoryLayer.EPISODIC, 0.5),
            ("我最近工作压力很大", MemoryLayer.EPISODIC, 0.6),
            ("我对花生过敏", MemoryLayer.SEMANTIC, 0.9),
            ("我计划下个月去京都旅行", MemoryLayer.EPISODIC, 0.5),
            ("我每天早上7点起床", MemoryLayer.SEMANTIC, 0.6),
            ("我午餐一般吃沙拉", MemoryLayer.EPISODIC, 0.4),
            ("我周末喜欢去公园散步", MemoryLayer.EPISODIC, 0.5),
            ("我的生日是3月15日", MemoryLayer.SEMANTIC, 0.8),
            ("我最近在学Python", MemoryLayer.EPISODIC, 0.5),
            ("我有一个好朋友叫小李", MemoryLayer.SEMANTIC, 0.6),
            ("我最近睡眠不太好", MemoryLayer.EPISODIC, 0.6),
            ("我习惯晚上11点睡觉", MemoryLayer.SEMANTIC, 0.5),
            ("我上个月去了杭州出差", MemoryLayer.EPISODIC, 0.4),
            ("我正在准备一个重要考试", MemoryLayer.EPISODIC, 0.7),
        ]

        memories = []
        for i in range(min(count, len(memory_templates))):
            content, layer, importance = memory_templates[i]
            created_at = start_date + timedelta(days=random.randint(0, 30))

            memories.append(MemoryItem(
                id=f"FM_{i+1:03d}",
                content=content,
                layer=layer,
                user_id="sim_user",
                created_at=created_at.isoformat(),
                metadata={
                    "importance": importance,
                    "birth_round": random.randint(1, 50),
                    "memory_type": "atomic_fact" if layer == MemoryLayer.SEMANTIC else "episodic",
                },
            ))

        return memories

    def generate_interaction_timeline(
        self, memories: List[MemoryItem], days: int = 180
    ) -> List[SimulatedInteraction]:
        interactions = []

        for m in memories:
            created = datetime.fromisoformat(m.created_at)
            birth_round = m.metadata.get("birth_round", 1)
            interactions.append(SimulatedInteraction(
                timestamp=created, memory_id=m.id,
                event_type="create", round_number=birth_round,
            ))

        for day in range(1, days + 1):
            for m in memories:
                if random.random() < 0.05:
                    created = datetime.fromisoformat(m.created_at)
                    interaction_time = created + timedelta(days=day)
                    birth_round = m.metadata.get("birth_round", 1)
                    round_at_time = birth_round + day * 10
                    if interaction_time <= datetime.now():
                        interactions.append(SimulatedInteraction(
                            timestamp=interaction_time, memory_id=m.id,
                            event_type="retrieve", round_number=round_at_time,
                            detail=f"Retrieved on day {day}"
                        ))

        interactions.sort(key=lambda x: x.timestamp)
        return interactions

    def simulate_forgetting_curve(
        self,
        memories: List[MemoryItem],
        interactions: List[SimulatedInteraction],
        mode: ForgettingMode,
        days: int = 180,
    ) -> CurveComparisonResult:
        snapshots = []
        retrieval_history: Dict[str, List[int]] = {m.id: [] for m in memories}

        for day in range(0, days + 1):
            day_interactions = [
                i for i in interactions
                if i.event_type == "retrieve"
                and self._day_of_interaction(i, memories) == day
            ]
            for interaction in day_interactions:
                retrieval_history[interaction.memory_id].append(interaction.round_number)

            if day % 7 == 0 or day == days:
                for m in memories:
                    birth_round = m.metadata.get("birth_round", 1)
                    current_round = birth_round + day * 10
                    importance = m.metadata.get("importance", 0.5)

                    score = self.engine.compute_score(
                        memory_id=m.id,
                        birth_round=birth_round,
                        retrieval_history=retrieval_history.get(m.id, []),
                        current_round=current_round,
                        importance=importance,
                        mode=mode,
                    )

                    snapshots.append(ForgettingSnapshot(
                        day=day, memory_id=m.id, mode=mode.value,
                        score=score.score,
                        time_component=score.time_component,
                        retrieve_component=score.retrieve_component,
                        inhibited=score.inhibited,
                    ))

        retention_30 = self._compute_avg_retention(snapshots, 30)
        retention_90 = self._compute_avg_retention(snapshots, 90)
        retention_180 = self._compute_avg_retention(snapshots, 180)
        half_life = self._estimate_half_life(snapshots)

        return CurveComparisonResult(
            mode=mode,
            avg_retention_30d=round(retention_30, 4),
            avg_retention_90d=round(retention_90, 4),
            avg_retention_180d=round(retention_180, 4),
            half_life_days=round(half_life, 1),
            snapshots=snapshots,
        )

    def _day_of_interaction(self, interaction: SimulatedInteraction, memories: List[MemoryItem]) -> int:
        for m in memories:
            if m.id == interaction.memory_id:
                created = datetime.fromisoformat(m.created_at)
                delta = (interaction.timestamp - created).days
                return max(0, delta)
        return 0

    def _compute_avg_retention(self, snapshots: List[ForgettingSnapshot], day: int) -> float:
        day_snaps = [s for s in snapshots if s.day == day]
        if not day_snaps:
            return 0.0
        return sum(s.score for s in day_snaps) / len(day_snaps)

    def _estimate_half_life(self, snapshots: List[ForgettingSnapshot]) -> float:
        if not snapshots:
            return 0.0

        first_memory_id = snapshots[0].memory_id
        mem_snaps = sorted(
            [s for s in snapshots if s.memory_id == first_memory_id],
            key=lambda s: s.day,
        )

        if len(mem_snaps) < 2:
            return 0.0

        initial_score = mem_snaps[0].score
        if initial_score <= 0:
            return 0.0

        threshold = initial_score / 2.0
        for s in mem_snaps:
            if s.score <= threshold:
                return float(s.day)

        return float(mem_snaps[-1].day)

    def compare_all_modes(
        self, days: int = 180, memory_count: int = 20
    ) -> Dict[str, Any]:
        memories = self.generate_synthetic_memories(memory_count)
        interactions = self.generate_interaction_timeline(memories, days)

        results = {}
        for mode in ForgettingMode:
            print(f"📈 Simulating forgetting curve: {mode.value}")
            result = self.simulate_forgetting_curve(memories, interactions, mode, days)
            results[mode.value] = {
                "avg_retention_30d": result.avg_retention_30d,
                "avg_retention_90d": result.avg_retention_90d,
                "avg_retention_180d": result.avg_retention_180d,
                "half_life_days": result.half_life_days,
            }

        curve_data = self._generate_curve_data(memories, days)

        best_30 = max(results.items(), key=lambda x: x[1]["avg_retention_30d"])
        best_90 = max(results.items(), key=lambda x: x[1]["avg_retention_90d"])
        best_180 = max(results.items(), key=lambda x: x[1]["avg_retention_180d"])

        return {
            "mode_comparison": results,
            "curve_data": curve_data,
            "analysis": {
                "best_short_term_30d": {"mode": best_30[0], "retention": best_30[1]["avg_retention_30d"]},
                "best_mid_term_90d": {"mode": best_90[0], "retention": best_90[1]["avg_retention_90d"]},
                "best_long_term_180d": {"mode": best_180[0], "retention": best_180[1]["avg_retention_180d"]},
                "half_life_ranking": sorted(results.items(), key=lambda x: x[1]["half_life_days"], reverse=True),
            },
            "simulation_config": {
                "memory_count": memory_count,
                "simulation_days": days,
                "retrieval_probability": 0.05,
            },
        }

    def _generate_curve_data(
        self, memories: List[MemoryItem], days: int,
    ) -> Dict[str, List[Dict]]:
        curve_data = {}
        sample_memory = memories[0]

        for mode in ForgettingMode:
            points = []
            birth_round = sample_memory.metadata.get("birth_round", 1)
            importance = sample_memory.metadata.get("importance", 0.5)

            for day in range(0, days + 1, 3):
                current_round = birth_round + day * 10

                score = self.engine.compute_score(
                    memory_id=sample_memory.id,
                    birth_round=birth_round,
                    retrieval_history=[],
                    current_round=current_round,
                    importance=importance,
                    mode=mode,
                )
                points.append({"day": day, "score": round(score.score, 4)})

            curve_data[mode.value] = points

        return curve_data

    def validate_competition_inhibition(self) -> Dict[str, Any]:
        memories_data = [
            {"id": "comp_1", "content": "我喜欢喝冰美式咖啡", "importance": 0.8,
             "birth_round": 10, "retrieval_history": [20, 30, 40, 50, 55]},
            {"id": "comp_2", "content": "我爱喝冰美式", "importance": 0.6,
             "birth_round": 10, "retrieval_history": [25, 35]},
            {"id": "comp_3", "content": "我每天跑步5公里", "importance": 0.5,
             "birth_round": 10, "retrieval_history": [30]},
        ]

        scores_before = []
        for md in memories_data:
            score = self.engine.compute_score(
                memory_id=md["id"], mode=ForgettingMode.EXP_ADD,
                birth_round=md["birth_round"],
                retrieval_history=md["retrieval_history"],
                current_round=60,
                importance=md["importance"],
            )
            scores_before.append({
                "id": md["id"], "score": round(score.score, 4),
                "content": md["content"][:20],
            })

        similarity_groups = {
            "coffee_group": ["comp_1", "comp_2"],
        }

        all_scores = []
        for md in memories_data:
            score = self.engine.compute_score(
                memory_id=md["id"], mode=ForgettingMode.EXP_ADD,
                birth_round=md["birth_round"],
                retrieval_history=md["retrieval_history"],
                current_round=60,
                importance=md["importance"],
            )
            all_scores.append(score)

        inhibited = self.engine.apply_competition_inhibition(all_scores, similarity_groups)

        scores_after = []
        for fs in inhibited:
            scores_after.append({
                "id": fs.memory_id, "score": round(fs.score, 4),
                "inhibited": fs.inhibited,
            })

        return {
            "before_inhibition": scores_before,
            "after_inhibition": scores_after,
            "analysis": {
                "similar_memories_detected": len([s for s in scores_after if s["inhibited"]]),
                "inhibition_factor": 0.5,
                "expected_behavior": "comp_2 (lower score in coffee_group) should be inhibited by factor 0.5",
            },
        }
