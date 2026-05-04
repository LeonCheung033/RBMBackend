import math
import random
from enum import Enum
from typing import List, Dict, Tuple, Optional
from dataclasses import dataclass


class ForgettingMode(str, Enum):
    EXP = "exp"
    EXP_ADD = "exp_add"
    EXP_ONLY_TIME = "exp_only_time"
    EBBINGHAUS = "ebbinghaus"


@dataclass
class ForgettingScore:
    memory_id: str
    score: float
    mode: ForgettingMode
    time_component: float = 0.0
    retrieve_component: float = 0.0
    inhibited: bool = False


class ForgettingEngine:
    MAX_MEMORIES_PER_USER = 200

    EXP_SIGMA = 0.05
    EXP_TIME_ALPHA = 0.1
    EXP_TIME_GAMMA = 1.0
    EXP_RETRIEVE_DELTA = 1.0
    EBBINGHAUS_S_INCREMENT = 1
    INHIBITION_FACTOR = 0.5
    IMPORTANCE_WEIGHT = 0.3

    def __init__(self, max_memories: int = 200):
        self._max_memories = max_memories

    def compute_score(
        self,
        memory_id: str,
        birth_round: int,
        retrieval_history: List[int],
        current_round: int,
        importance: float = 0.5,
        mode: ForgettingMode = ForgettingMode.EXP_ADD,
    ) -> ForgettingScore:
        if mode == ForgettingMode.EXP:
            score, tc, rc = self._exp_mode(birth_round, retrieval_history, current_round)
        elif mode == ForgettingMode.EXP_ADD:
            score, tc, rc = self._exp_add_mode(birth_round, retrieval_history, current_round)
        elif mode == ForgettingMode.EXP_ONLY_TIME:
            score, tc, rc = self._exp_only_time_mode(birth_round, current_round)
        elif mode == ForgettingMode.EBBINGHAUS:
            score, tc, rc = self._ebbinghaus_mode(birth_round, retrieval_history, current_round)
        else:
            score, tc, rc = self._exp_add_mode(birth_round, retrieval_history, current_round)

        score += importance * self.IMPORTANCE_WEIGHT

        return ForgettingScore(
            memory_id=memory_id,
            score=score,
            mode=mode,
            time_component=tc,
            retrieve_component=rc,
        )

    def _exp_mode(self, birth: int, retrieve: List[int], c: int) -> Tuple[float, float, float]:
        x = (c - birth) * 2 / max(c, 1)
        h = 0.0
        for a in retrieve:
            exp_arg = self.EXP_SIGMA * (c - a)
            h += math.exp(-exp_arg) if exp_arg < 700 else 0.0
        if not retrieve:
            exp_arg = self.EXP_SIGMA * (c - birth)
            h = math.exp(-exp_arg) if exp_arg < 700 else 0.0
        f = h ** x if h > 0 else 0.0
        exp_arg = self.EXP_SIGMA * (c - birth)
        time_comp = math.exp(-exp_arg) if exp_arg < 700 else 0.0
        return f, time_comp, h

    def _exp_add_mode(self, birth: int, retrieve: List[int], c: int) -> Tuple[float, float, float]:
        epsilon = 1e-6
        exp_arg = self.EXP_TIME_GAMMA * (c - birth)
        time_score = self.EXP_TIME_ALPHA / (math.exp(min(exp_arg, 700)) + epsilon)

        retrieve_score = 0.0
        if retrieve:
            for r in retrieve:
                gap = c - r
                if gap > 0:
                    retrieve_score += 1.0 / (self.EXP_RETRIEVE_DELTA * gap)
        retrieve_score *= (1.0 - self.EXP_TIME_ALPHA)

        return time_score + retrieve_score, time_score, retrieve_score

    def _exp_only_time_mode(self, birth: int, c: int) -> Tuple[float, float, float]:
        epsilon = 1e-6
        exp_arg = 0.1 * (c - birth)
        time_score = 0.3 / (math.exp(min(exp_arg, 700)) + epsilon)
        return time_score, time_score, 0.0

    def _ebbinghaus_mode(self, birth: int, retrieve: List[int], c: int) -> Tuple[float, float, float]:
        S = 1 + len(retrieve) * self.EBBINGHAUS_S_INCREMENT
        t = c - (retrieve[-1] if retrieve else birth)
        if t <= 0:
            t = 1
        prob = math.exp(-t / (5 * S))
        if random.random() < prob:
            score = 999999.0
        else:
            score = 0.0
        return score, prob, float(S)

    def apply_competition_inhibition(
        self,
        scores: List[ForgettingScore],
        similarity_groups: Dict[str, List[str]],
    ) -> List[ForgettingScore]:
        group_map: Dict[str, List[ForgettingScore]] = {}
        for fs in scores:
            group_id = None
            for gid, members in similarity_groups.items():
                if fs.memory_id in members:
                    group_id = gid
                    break
            if group_id:
                group_map.setdefault(group_id, []).append(fs)

        for gid, group_scores in group_map.items():
            if len(group_scores) <= 1:
                continue
            group_scores.sort(key=lambda x: x.score, reverse=True)
            for i, fs in enumerate(group_scores):
                if i > 0 and fs.score > 0:
                    fs.score *= self.INHIBITION_FACTOR
                    fs.inhibited = True
                elif i > 0 and fs.score <= 0:
                    fs.score *= 2.0
                    fs.inhibited = True

        return scores

    def prune(
        self,
        scores: List[ForgettingScore],
    ) -> Tuple[List[str], List[str]]:
        scores.sort(key=lambda x: x.score, reverse=True)
        keep_ids = [fs.memory_id for fs in scores[:self._max_memories]]
        prune_ids = [fs.memory_id for fs in scores[self._max_memories:]]
        return keep_ids, prune_ids

    def compute_all_scores(
        self,
        memories: List[Dict],
        current_round: int,
        similarity_groups: Optional[Dict[str, List[str]]] = None,
    ) -> List[ForgettingScore]:
        from fusion.memory_types import MemoryType, MEMORY_TYPE_CONFIG

        scores = []
        for m in memories:
            mt_str = m.get("memory_type", "episodic")
            try:
                mt = MemoryType(mt_str)
            except ValueError:
                mt = MemoryType.EPISODIC

            mode_str = MEMORY_TYPE_CONFIG.get(mt, {}).get("default_forgetting", "exp_add")
            try:
                mode = ForgettingMode(mode_str)
            except ValueError:
                mode = ForgettingMode.EXP_ADD

            fs = self.compute_score(
                memory_id=m.get("id", ""),
                birth_round=m.get("birth_round", 0),
                retrieval_history=m.get("retrieval_history", []),
                current_round=current_round,
                importance=m.get("importance", 0.5),
                mode=mode,
            )
            scores.append(fs)

        if similarity_groups:
            scores = self.apply_competition_inhibition(scores, similarity_groups)

        return scores
