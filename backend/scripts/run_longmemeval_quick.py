import json
import asyncio
import sys
import os
import re

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from memory_engine import MemoryEngine
from models import MemoryLayer
from fusion.text_utils import TextTokenizer


DATA_PATH = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                         '..', 'data', 'longmemeval', 'longmemeval_s_cleaned.json')

PERSONAL_INFO_PATTERNS = [
    (r'(?:my name is|i\'m called|call me)\s+(\w+)', "identity"),
    (r'(?:i (?:work|am working) (?:at|for|as))\s+(.+?)(?:\.|,|$)', "occupation"),
    (r'(?:i live (?:in|at))\s+(.+?)(?:\.|,|$)', "location"),
    (r'(?:i (?:like|love|enjoy|prefer))\s+(.+?)(?:\.|,|$)', "preference"),
    (r'(?:i (?:have|own))\s+(.+?)(?:\.|,|$)', "possession"),
    (r'(?:i (?:study|am studying|am learning))\s+(.+?)(?:\.|,|$)', "education"),
    (r'(?:i\'m|i am)\s+(?:a|an)\s+(.+?)(?:\.|,|$)', "identity"),
    (r'(?:my (?:favorite|fav))\s+(.+?)(?:is)\s+(.+?)(?:\.|,|$)', "preference"),
    (r'(?:i (?:graduated|have a degree))\s+(.+?)(?:\.|,|$)', "education"),
    (r'(?:i (?:hate|dislike|don\'t like))\s+(.+?)(?:\.|,|$)', "preference"),
    (r'(?:i (?:allergic|allergy))\s+(?:to\s+)?(.+?)(?:\.|,|$)', "health"),
    (r'(?:i (?:plan|planning|going) (?:to|on))\s+(.+?)(?:\.|,|$)', "plan"),
    (r'(?:i (?:moved|relocated))\s+(?:to\s+)?(.+?)(?:\.|,|$)', "location"),
    (r'(?:i (?:changed|switched))\s+(.+?)(?:\.|,|$)', "update"),
]


def should_store(text: str, role: str) -> bool:
    if role != "user" or len(text) < 15 or len(text) > 500:
        return False
    text_lower = text.lower().strip()
    skip = r'^(hi|hello|hey|thanks|ok|sure|yes|no|bye|can you|could you|please|what|how|why|tell me)'
    if re.match(skip, text_lower):
        return False
    indicators = ["i ", "i'm", "i am", "i have", "i like", "i love", "i work",
                  "i live", "i study", "i graduated", "my name", "my favorite",
                  "my birthday", "i moved", "i changed", "my ", "i allergic"]
    return any(ind in text_lower for ind in indicators)


def extract_facts(text: str) -> list:
    facts = []
    for pattern, category in PERSONAL_INFO_PATTERNS:
        matches = re.finditer(pattern, text.lower(), re.IGNORECASE)
        for m in matches:
            value = m.group(1).strip() if m.lastindex >= 1 else m.group(0).strip()
            if len(value) > 1:
                facts.append(f"{category}={value}")
    return facts


def check_hit(answer, retrieved_contents):
    if isinstance(answer, list):
        answer_list = [str(a).lower().strip() for a in answer]
    else:
        answer_list = [str(answer).lower().strip()]

    for content in retrieved_contents:
        content_lower = content.lower()
        for ans in answer_list:
            if not ans:
                continue
            if ans in content_lower:
                return True, 1
            ans_words = [w for w in re.findall(r'\b\w{2,}\b', ans) if len(w) >= 2]
            if ans_words:
                matched = sum(1 for w in ans_words if w in content_lower)
                if matched / len(ans_words) >= 0.4:
                    return True, 1
    return False, -1


async def main():
    print("🚀 Starting LongMemEval quick evaluation...")
    engine = MemoryEngine()
    engine._cognee_available = False
    engine._cognee_search = lambda *a, **k: asyncio.sleep(0) or []
    from retrieval import BM25Search, RerankerService, RRFFusion, AgenticRetriever, ForesightGenerator
    engine._bm25 = BM25Search()
    try:
        engine._reranker = RerankerService()
        print("✅ Reranker loaded")
    except Exception:
        engine._reranker = None
        print("⚠️ Reranker not available")
    try:
        engine._agentic = AgenticRetriever(engine._client if hasattr(engine, '_client') and engine._client else None)
    except Exception:
        engine._agentic = None
    engine._foresight_gen = ForesightGenerator()
    engine._vaf = __import__('fusion.vector_anchored_fusion', fromlist=['VectorAnchoredFusion']).VectorAnchoredFusion()
    engine._global_round = 0
    engine._write_policy = __import__('memory_policy', fromlist=['MemoryWritePolicy']).MemoryWritePolicy()
    engine._record_retrieval = lambda *a, **k: None

    with open(DATA_PATH) as f:
        data = json.load(f)

    max_instances = 20
    top_k = 10
    data = data[:max_instances]

    print(f"📂 Loading {max_instances} instances...")

    type_stats = {}
    all_results = {}

    for method in ["bm25_only", "agentic"]:
        hits = 0
        mrr_sum = 0.0
        type_hits = {}
        type_counts = {}
        latencies = []

        for i, inst in enumerate(data):
            uid = f'lme_{inst["question_id"]}'
            qt = inst["question_type"]

            if method == "bm25_only":
                user_mems = [m for m in engine._memory_index.values() if m.user_id == uid]
                if not user_mems:
                    sessions = inst["haystack_sessions"]
                    for session in sessions:
                        for turn in session:
                            if should_store(turn.get("content", ""), turn.get("role", "")):
                                content = turn["content"]
                                layer = MemoryLayer.SEMANTIC if any(
                                    ind in content.lower() for ind in
                                    ["my name", "i live", "i work", "i graduated", "i have a", "i'm a", "i am a"]
                                ) else MemoryLayer.EPISODIC
                                facts = extract_facts(content)
                                importance = 0.8 if facts else 0.5
                                await engine.add_memory(
                                    content=content, user_id=uid, layer=layer,
                                    memory_type="atomic_fact" if layer == MemoryLayer.SEMANTIC else "episodic",
                                    metadata={"importance": importance, "source": "longmemeval",
                                             "question_type": qt, "facts": facts},
                                    skip_dedup=True, skip_cognee=True,
                                )

            import time
            start = time.time()
            try:
                results = await engine.search(inst["question"], user_id=uid, limit=top_k, method=method)
                latency = (time.time() - start) * 1000
            except Exception as e:
                print(f"  ❌ Search error for {uid}: {e}")
                latency = 0
                results = []

            retrieved = [r.content for r in results] if results else []
            hit, pos = check_hit(inst["answer"], retrieved)

            if hit:
                hits += 1
                mrr_sum += 1.0 / pos

            type_counts[qt] = type_counts.get(qt, 0) + 1
            if hit:
                type_hits[qt] = type_hits.get(qt, 0) + 1
            latencies.append(latency)

            if (i + 1) % 5 == 0:
                print(f"  [{method}] {i+1}/{max_instances}: accuracy={hits/(i+1):.3f} hit={hit} retrieved={len(retrieved)}")

        total = len(data)
        accuracy = hits / total if total > 0 else 0
        mrr = mrr_sum / total if total > 0 else 0
        avg_latency = sum(latencies) / len(latencies) if latencies else 0

        per_type = {}
        for qt in type_counts:
            per_type[qt] = round(type_hits.get(qt, 0) / type_counts[qt], 4)

        all_results[method] = {
            "accuracy": round(accuracy, 4),
            "mrr": round(mrr, 4),
            "hits": hits,
            "total": total,
            "avg_latency_ms": round(avg_latency, 1),
            "per_type_accuracy": per_type,
        }

        print(f"\n📊 {method}: accuracy={accuracy*100:.1f}% MRR={mrr:.4f} hits={hits}/{total} latency={avg_latency:.0f}ms")
        for qt, acc in sorted(per_type.items(), key=lambda x: -x[1]):
            print(f"  {qt}: {acc*100:.1f}%")

    output_path = os.path.join(os.path.dirname(DATA_PATH), 'eval_results.json')
    with open(output_path, 'w') as f:
        json.dump(all_results, f, indent=2, ensure_ascii=False)
    print(f"\n💾 Results saved to {output_path}")


if __name__ == "__main__":
    asyncio.run(main())
