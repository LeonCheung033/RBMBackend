import json
import sys
import os
import re
import asyncio
import time
from datetime import datetime, timedelta
from typing import List, Dict, Any, Optional, Tuple
from dataclasses import dataclass, field

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))

from models import MemoryItem, MemoryLayer
from memory_engine import MemoryEngine


DATA_PATH = os.path.join(os.path.dirname(__file__), '..', '..', 'data', 'longmemeval', 'longmemeval_s_cleaned.json')

TYPE_TO_MEMORY_TYPE = {
    "single-session-user": "episodic",
    "single-session-assistant": "episodic",
    "single-session-preference": "atomic_fact",
    "multi-session": "episodic",
    "temporal-reasoning": "episodic",
    "knowledge-update": "atomic_fact",
}

PERSONAL_INFO_PATTERNS = [
    (r'(?:my name is|i\'m called|call me)\s+(\w+)', "identity"),
    (r'(?:i (?:work|am working) (?:at|for|as))\s+(.+?)(?:\.|,|$)', "occupation"),
    (r'(?:i live (?:in|at))\s+(.+?)(?:\.|,|$)', "location"),
    (r'(?:i (?:like|love|enjoy|prefer))\s+(.+?)(?:\.|,|$)', "preference"),
    (r'(?:i (?:have|own))\s+(.+?)(?:\.|,|$)', "possession"),
    (r'(?:i (?:study|am studying|am learning))\s+(.+?)(?:\.|,|$)', "education"),
    (r'(?:i (?:am|feel|was))\s+(.+?)(?:\.|,|$)', "state"),
    (r'(?:my (?:favorite|fav))\s+(.+?)(?:is)\s+(.+?)(?:\.|,|$)', "preference"),
    (r'(?:i (?:graduated|have a degree))\s+(.+?)(?:\.|,|$)', "education"),
    (r'(?:i\'m|i am)\s+(?:a|an)\s+(.+?)(?:\.|,|$)', "identity"),
    (r'(?:my (?:birthday|bday))\s+(?:is|falls on)\s+(.+?)(?:\.|,|$)', "identity"),
    (r'(?:i (?:hate|dislike|don\'t like|don\'t enjoy))\s+(.+?)(?:\.|,|$)', "preference"),
    (r'(?:i (?:allergic|allergy))\s+(?:to\s+)?(.+?)(?:\.|,|$)', "health"),
    (r'(?:i (?:plan|planning|going) (?:to|on))\s+(.+?)(?:\.|,|$)', "plan"),
    (r'(?:i (?:moved|relocated))\s+(?:to\s+)?(.+?)(?:\.|,|$)', "location"),
    (r'(?:i (?:changed|switched))\s+(.+?)(?:\.|,|$)', "update"),
]


def extract_personal_info(text: str) -> List[Dict]:
    facts = []
    text_lower = text.lower()
    for pattern, category in PERSONAL_INFO_PATTERNS:
        matches = re.finditer(pattern, text_lower, re.IGNORECASE)
        for m in matches:
            value = m.group(1).strip() if m.lastindex >= 1 else m.group(0).strip()
            if len(value) > 1:
                facts.append({
                    "category": category,
                    "value": value,
                    "source_text": text[:100],
                })
    return facts


def should_store_as_memory(text: str, role: str) -> bool:
    if role != "user":
        return False
    if len(text) < 15:
        return False
    if len(text) > 500:
        return False
    skip_patterns = [
        r'^(hi|hello|hey|thanks|thank you|ok|okay|sure|yes|no|bye|goodbye)',
        r'^(can you|could you|please|help me)',
        r'^(what|how|why|when|where|who|which)',
        r'^(tell me|explain|describe)',
    ]
    text_lower = text.lower().strip()
    for p in skip_patterns:
        if re.match(p, text_lower):
            return False
    personal_indicators = [
        "i ", "i'm", "i am", "i have", "i like", "i love", "i hate",
        "i work", "i live", "i study", "i graduated", "my name", "my favorite",
        "my birthday", "i moved", "i changed", "i prefer", "i enjoy",
        "i don't", "i cannot", "i can't", "i allergic", "i plan",
        "my ", "we ", "our ",
    ]
    has_personal = any(ind in text_lower for ind in personal_indicators)
    if not has_personal:
        return False
    facts = extract_personal_info(text)
    return len(facts) > 0 or has_personal


def determine_memory_layer(content: str) -> MemoryLayer:
    factual_indicators = [
        "my name", "i live", "i work", "i graduated", "i have a",
        "i'm a", "i am a", "my birthday", "i allergic",
    ]
    content_lower = content.lower()
    if any(ind in content_lower for ind in factual_indicators):
        return MemoryLayer.SEMANTIC
    return MemoryLayer.EPISODIC


def parse_date(date_str: str) -> datetime:
    try:
        return datetime.strptime(date_str[:10], "%Y/%m/%d")
    except Exception:
        return datetime.now() - timedelta(days=30)


class LongMemEvalLoader:
    def __init__(self, engine: MemoryEngine):
        self.engine = engine

    async def load_instance(
        self, instance: Dict, user_id: str, max_sessions: int = None
    ) -> Dict[str, Any]:
        sessions = instance["haystack_sessions"]
        dates = instance["haystack_dates"]
        session_ids = instance.get("haystack_session_ids", [])

        if max_sessions:
            sessions = sessions[:max_sessions]
            dates = dates[:max_sessions]
            session_ids = session_ids[:max_sessions]

        stored_count = 0
        skipped_count = 0
        fact_count = 0

        for s_idx, (session, date_str) in enumerate(zip(sessions, dates)):
            session_date = parse_date(date_str)

            for turn in session:
                role = turn.get("role", "")
                content = turn.get("content", "").strip()

                if not should_store_as_memory(content, role):
                    skipped_count += 1
                    continue

                facts = extract_personal_info(content)
                fact_count += len(facts)

                memory_type = TYPE_TO_MEMORY_TYPE.get(instance["question_type"], "episodic")
                layer = determine_memory_layer(content)

                importance = 0.5
                if facts:
                    importance = 0.8
                    for f in facts:
                        if f["category"] in ("identity", "health"):
                            importance = 0.9
                        elif f["category"] in ("occupation", "location"):
                            importance = 0.8

                metadata = {
                    "importance": importance,
                    "memory_type": memory_type,
                    "source": "longmemeval",
                    "session_date": date_str,
                    "question_type": instance["question_type"],
                    "question_id": instance["question_id"],
                }
                if facts:
                    metadata["extracted_facts"] = [f["category"] + "=" + f["value"] for f in facts]

                try:
                    result = await self.engine.add_memory(
                        content=content,
                        user_id=user_id,
                        layer=layer,
                        memory_type=memory_type,
                        metadata=metadata,
                        skip_dedup=True,
                        skip_cognee=True,
                    )
                    if result is not None:
                        stored_count += 1
                    else:
                        skipped_count += 1
                except Exception as e:
                    skipped_count += 1

        return {
            "question_id": instance["question_id"],
            "question_type": instance["question_type"],
            "stored_memories": stored_count,
            "skipped_turns": skipped_count,
            "extracted_facts": fact_count,
        }

    async def load_dataset(
        self, data_path: str = None, user_prefix: str = "lme_user",
        max_instances: int = None, max_sessions: int = None,
    ) -> Dict[str, Any]:
        if data_path is None:
            data_path = DATA_PATH

        with open(data_path) as f:
            data = json.load(f)

        if max_instances:
            data = data[:max_instances]

        print(f"📂 Loading {len(data)} LongMemEval instances...")

        results = []
        total_stored = 0
        total_skipped = 0
        total_facts = 0
        type_stats = {}

        for i, instance in enumerate(data):
            user_id = f"{user_prefix}_{instance['question_id']}"
            result = await self.load_instance(instance, user_id, max_sessions)
            results.append(result)

            total_stored += result["stored_memories"]
            total_skipped += result["skipped_turns"]
            total_facts += result["extracted_facts"]

            qt = result["question_type"]
            if qt not in type_stats:
                type_stats[qt] = {"count": 0, "stored": 0, "facts": 0}
            type_stats[qt]["count"] += 1
            type_stats[qt]["stored"] += result["stored_memories"]
            type_stats[qt]["facts"] += result["extracted_facts"]

            if (i + 1) % 50 == 0:
                print(f"  Progress: {i+1}/{len(data)} instances loaded")

        print(f"✅ Loading complete: {total_stored} memories stored, {total_facts} facts extracted")

        return {
            "total_instances": len(data),
            "total_stored": total_stored,
            "total_skipped": total_skipped,
            "total_facts": total_facts,
            "type_stats": type_stats,
            "per_instance": results,
        }


class LongMemEvalEvaluator:
    def __init__(self, engine: MemoryEngine):
        self.engine = engine

    async def evaluate_instance(
        self, instance: Dict, user_id: str, top_k: int = 10,
    ) -> Dict[str, Any]:
        question = instance["question"]
        answer = instance["answer"]
        question_type = instance["question_type"]
        answer_session_ids = instance.get("answer_session_ids", [])

        try:
            start = time.time()
            search_results = await self.engine.search(
                question, user_id=user_id, limit=top_k, method="agentic",
            )
            latency = (time.time() - start) * 1000
        except Exception as e:
            import traceback
            traceback.print_exc()
            return {
                "question_id": instance["question_id"],
                "question_type": question_type,
                "error": str(e),
                "hit": False,
                "num_retrieved": 0,
                "latency_ms": 0,
            }

        retrieved_contents = []
        for r in search_results:
            content = getattr(r, 'content', '')
            if content:
                retrieved_contents.append(content)

        hit = False
        answer_str = str(answer).lower().strip()

        if isinstance(answer, list):
            answer_list = [str(a).lower().strip() for a in answer]
        else:
            answer_list = [answer_str]

        for content in retrieved_contents:
            content_lower = content.lower()

            for ans in answer_list:
                if not ans:
                    continue
                if ans in content_lower:
                    hit = True
                    break

                ans_words = [w for w in re.findall(r'\b\w{2,}\b', ans) if len(w) >= 2]
                if not ans_words:
                    continue
                matched = sum(1 for w in ans_words if w in content_lower)
                if matched / len(ans_words) >= 0.5:
                    hit = True
                    break

                ans_chars = re.findall(r'[\u4e00-\u9fff]{2,}', ans)
                if ans_chars:
                    char_matched = sum(1 for c in ans_chars if c in content_lower)
                    if char_matched / len(ans_chars) >= 0.5:
                        hit = True
                        break

            if hit:
                break

        hit_position = -1
        for idx, content in enumerate(retrieved_contents):
            content_lower = content.lower()
            found = False
            for ans in answer_list:
                if not ans:
                    continue
                if ans in content_lower:
                    found = True
                    break
                ans_words = [w for w in re.findall(r'\b\w{2,}\b', ans) if len(w) >= 2]
                if ans_words:
                    matched = sum(1 for w in ans_words if w in content_lower)
                    if matched / len(ans_words) >= 0.5:
                        found = True
                        break
            if found:
                hit_position = idx + 1
                break

        return {
            "question_id": instance["question_id"],
            "question_type": question_type,
            "question": question[:80],
            "answer": str(answer)[:80],
            "hit": hit,
            "hit_position": hit_position,
            "num_retrieved": len(retrieved_contents),
            "latency_ms": latency,
        }

    async def evaluate_dataset(
        self, data_path: str = None, user_prefix: str = "lme_user",
        max_instances: int = None, top_k: int = 10,
        methods: List[str] = None,
    ) -> Dict[str, Any]:
        if data_path is None:
            data_path = DATA_PATH

        with open(data_path) as f:
            data = json.load(f)

        if max_instances:
            data = data[:max_instances]

        if methods is None:
            methods = ["agentic"]

        all_results = {}

        for method in methods:
            print(f"\n📊 Evaluating method: {method}")
            instance_results = []
            hits = 0
            mrr_sum = 0.0
            type_hits = {}
            type_counts = {}
            latencies = []

            for i, instance in enumerate(data):
                user_id = f"{user_prefix}_{instance['question_id']}"
                result = await self.evaluate_instance(instance, user_id, top_k)
                result["method"] = method
                instance_results.append(result)

                if result.get("hit", False):
                    hits += 1
                    pos = result.get("hit_position", 1)
                    if pos > 0:
                        mrr_sum += 1.0 / pos

                qt = instance["question_type"]
                type_counts[qt] = type_counts.get(qt, 0) + 1
                if result.get("hit", False):
                    type_hits[qt] = type_hits.get(qt, 0) + 1

                if "latency_ms" in result:
                    latencies.append(result["latency_ms"])

                if (i + 1) % 5 == 0:
                    current_acc = hits / (i + 1)
                    print(f"  Progress: {i+1}/{len(data)}, Accuracy: {current_acc:.4f}, last_hit={result.get('hit')}, retrieved={result.get('num_retrieved', 'N/A')}")

            total = len(data)
            accuracy = hits / total if total > 0 else 0
            mrr = mrr_sum / total if total > 0 else 0
            avg_latency = sum(latencies) / len(latencies) if latencies else 0

            per_type_accuracy = {}
            for qt in type_counts:
                per_type_accuracy[qt] = round(type_hits.get(qt, 0) / type_counts[qt], 4)

            all_results[method] = {
                "accuracy": round(accuracy, 4),
                "mrr": round(mrr, 4),
                "hits": hits,
                "total": total,
                "avg_latency_ms": round(avg_latency, 1),
                "per_type_accuracy": per_type_accuracy,
            }

            print(f"\n  📈 Results for {method}:")
            print(f"  Accuracy: {accuracy:.4f} ({hits}/{total})")
            print(f"  MRR: {mrr:.4f}")
            print(f"  Avg Latency: {avg_latency:.0f}ms")
            print(f"  Per-type accuracy:")
            for qt, acc in sorted(per_type_accuracy.items(), key=lambda x: -x[1]):
                print(f"    {qt}: {acc:.4f} ({type_hits.get(qt, 0)}/{type_counts[qt]})")

        comparison = {}
        if len(methods) > 1:
            best_method = max(methods, key=lambda m: all_results[m]["accuracy"])
            comparison = {
                "best_accuracy": {"method": best_method, "value": all_results[best_method]["accuracy"]},
                "method_ranking": sorted(methods, key=lambda m: all_results[m]["accuracy"], reverse=True),
            }

        return {
            "methods": all_results,
            "comparison": comparison,
            "eval_config": {
                "max_instances": max_instances or len(data),
                "top_k": top_k,
                "methods": methods,
            },
        }


async def main():
    import argparse
    parser = argparse.ArgumentParser(description="LongMemEval Data Loader & Evaluator")
    parser.add_argument("--action", choices=["load", "eval", "full"], default="full",
                       help="Action: load data, evaluate, or full pipeline")
    parser.add_argument("--max-instances", type=int, default=50,
                       help="Max instances to process (default: 50)")
    parser.add_argument("--max-sessions", type=int, default=None,
                       help="Max sessions per instance (default: all)")
    parser.add_argument("--top-k", type=int, default=10,
                       help="Top-K for retrieval (default: 10)")
    parser.add_argument("--methods", nargs="+", default=["bm25_only", "hybrid_vaf", "agentic"],
                       help="Retrieval methods to evaluate")
    args = parser.parse_args()

    from config import config
    engine = MemoryEngine(config)

    if args.action in ("load", "full"):
        loader = LongMemEvalLoader(engine)
        load_result = await loader.load_dataset(
            max_instances=args.max_instances,
            max_sessions=args.max_sessions,
        )
        print(f"\n📊 Load Summary:")
        print(f"  Instances: {load_result['total_instances']}")
        print(f"  Memories stored: {load_result['total_stored']}")
        print(f"  Facts extracted: {load_result['total_facts']}")
        for qt, stats in load_result['type_stats'].items():
            print(f"  {qt}: {stats['count']} instances, {stats['stored']} memories, {stats['facts']} facts")

    if args.action in ("eval", "full"):
        evaluator = LongMemEvalEvaluator(engine)
        eval_result = await evaluator.evaluate_dataset(
            max_instances=args.max_instances,
            top_k=args.top_k,
            methods=args.methods,
        )

        output_path = os.path.join(os.path.dirname(__file__), '..', 'data', 'longmemeval', 'eval_results.json')
        with open(output_path, 'w') as f:
            json.dump(eval_result, f, indent=2, ensure_ascii=False)
        print(f"\n💾 Results saved to {output_path}")


if __name__ == "__main__":
    asyncio.run(main())
