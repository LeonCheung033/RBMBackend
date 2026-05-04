import json
import asyncio
import sys
import os

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from scripts.longmemeval_loader import LongMemEvalLoader, LongMemEvalEvaluator
from memory_engine import MemoryEngine
from config import config


async def main():
    engine = MemoryEngine()
    await engine.initialize()

    loader = LongMemEvalLoader(engine)
    load_result = await loader.load_dataset(max_instances=10)
    print(f'Load: {load_result["total_instances"]} instances, {load_result["total_stored"]} memories, {load_result["total_facts"]} facts')

    evaluator = LongMemEvalEvaluator(engine)
    eval_result = await evaluator.evaluate_dataset(
        max_instances=10, top_k=10, methods=['bm25_only', 'agentic']
    )

    for method, m in eval_result['methods'].items():
        print(f'{method}: accuracy={m["accuracy"]*100:.1f}% MRR={m["mrr"]:.4f} hits={m["hits"]}/{m["total"]} latency={m["avg_latency_ms"]:.0f}ms')
        for qt, acc in m.get('per_type_accuracy', {}).items():
            print(f'  {qt}: {acc*100:.1f}%')

    if eval_result.get('comparison'):
        print(f'Best: {eval_result["comparison"]["best_accuracy"]["method"]} ({eval_result["comparison"]["best_accuracy"]["value"]*100:.1f}%)')

    output_path = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                               '..', 'data', 'longmemeval', 'eval_results.json')
    with open(output_path, 'w') as f:
        json.dump(eval_result, f, indent=2, ensure_ascii=False)
    print(f'Results saved to {output_path}')


if __name__ == "__main__":
    asyncio.run(main())
