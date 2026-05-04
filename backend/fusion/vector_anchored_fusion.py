from typing import List, Dict, Tuple, Optional
from dataclasses import dataclass


@dataclass
class VAFResult:
    doc_id: str
    score: float
    vector_score: float = 0.0
    bm25_score: float = 0.0
    bm25_saturated: float = 0.0


class VectorAnchoredFusion:
    def __init__(self, alpha: float = 0.7, saturation_k: float = 50.0):
        self._alpha = alpha
        self._saturation_k = saturation_k

    def fuse(
        self,
        vector_scores: Dict[str, float],
        bm25_scores: Dict[str, float],
        limit: int = 20,
    ) -> List[VAFResult]:
        all_ids = set(vector_scores.keys()) | set(bm25_scores.keys())
        results = []

        for doc_id in all_ids:
            vec_s = vector_scores.get(doc_id, 0.0)
            bm25_raw = bm25_scores.get(doc_id, 0.0)

            if bm25_raw > 0:
                bm25_sat = bm25_raw / (bm25_raw + self._saturation_k)
            else:
                bm25_sat = 0.0

            final = self._alpha * vec_s + (1 - self._alpha) * bm25_sat

            results.append(VAFResult(
                doc_id=doc_id,
                score=final,
                vector_score=vec_s,
                bm25_score=bm25_raw,
                bm25_saturated=bm25_sat,
            ))

        results.sort(key=lambda x: x.score, reverse=True)
        return results[:limit]

    @staticmethod
    def normalize_scores(scores: Dict[str, float]) -> Dict[str, float]:
        if not scores:
            return {}
        max_score = max(scores.values())
        if max_score <= 0:
            return {k: 0.0 for k in scores}
        return {k: v / max_score for k, v in scores.items()}
