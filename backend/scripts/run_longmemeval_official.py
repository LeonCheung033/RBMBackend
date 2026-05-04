import json
import asyncio
import sys
import os
import time
import re
import numpy as np
from datetime import datetime
from typing import List, Dict, Any, Optional, Tuple
from dataclasses import dataclass, field
from collections import defaultdict

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from config import config


DATA_PATH = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                         '..', 'data', 'longmemeval', 'longmemeval_s_cleaned.json')


def dcg(relevances, k):
    relevances = np.asarray(relevances, dtype=float)[:k]
    if relevances.size:
        return relevances[0] + np.sum(relevances[1:] / np.log2(np.arange(2, relevances.size + 1)))
    return 0.


def ndcg(rankings, correct_docs, corpus_ids, k=10):
    relevances = [1 if doc_id in correct_docs else 0 for doc_id in corpus_ids]
    sorted_relevances = [relevances[idx] for idx in rankings[:k]]
    ideal_relevance = sorted(relevances, reverse=True)
    ideal_dcg = dcg(ideal_relevance, k)
    actual_dcg = dcg(sorted_relevances, k)
    if ideal_dcg == 0:
        return 0.
    return actual_dcg / ideal_dcg


def evaluate_retrieval(rankings, correct_docs, corpus_ids, k=10):
    recalled_docs = set(corpus_ids[idx] for idx in rankings[:k])
    recall_any = float(any(doc in recalled_docs for doc in correct_docs))
    recall_all = float(all(doc in recalled_docs for doc in correct_docs))
    ndcg_score = ndcg(rankings, correct_docs, corpus_ids, k)
    return recall_any, recall_all, ndcg_score


def evaluate_retrieval_turn2session(rankings, correct_docs, corpus_ids, k=10):
    def strip_turn_id(docid):
        return '_'.join(docid.split('_')[:-1])
    correct_docs = list(set([strip_turn_id(x) for x in correct_docs]))
    corpus_ids = [strip_turn_id(x) for x in corpus_ids]
    effective_k = k
    unique_docids = set(corpus_ids[idx] for idx in rankings[:effective_k])
    while effective_k <= len(corpus_ids) and len(unique_docids) < k:
        effective_k += 1
        unique_docids = set(corpus_ids[idx] for idx in rankings[:effective_k])
    return evaluate_retrieval(rankings, correct_docs, corpus_ids, k=effective_k)


def process_item_flat_index(session_data, granularity, sess_id, timestamp):
    corpus = []
    ids = []

    if granularity == 'session':
        text = ' '.join([interact['content'] for interact in session_data if interact['role'] == 'user'])
        corpus.append(text)
        ids.append(sess_id)
    elif granularity == 'turn':
        for i_turn, turn in enumerate(session_data):
            if turn['role'] == 'user':
                corpus.append(turn['content'])
                if 'has_answer' in turn and turn['has_answer']:
                    ids.append(sess_id + '_' + str(i_turn + 1))
                else:
                    ids.append(sess_id + '_noans_' + str(i_turn + 1))

    return corpus, ids, [timestamp for _ in corpus]


def get_anscheck_prompt(task, question, answer, response, abstention=False):
    if not abstention:
        if task in ['single-session-user', 'single-session-assistant', 'multi-session']:
            template = "I will give you a question, a correct answer, and a response from a model. Please answer yes if the response contains the correct answer. Otherwise, answer no. If the response is equivalent to the correct answer or contains all the intermediate steps to get the correct answer, you should also answer yes. If the response only contains a subset of the information required by the answer, answer no. \n\nQuestion: {}\n\nCorrect Answer: {}\n\nModel Response: {}\n\nIs the model response correct? Answer yes or no only."
            return template.format(question, answer, response)
        elif task == 'temporal-reasoning':
            template = "I will give you a question, a correct answer, and a response from a model. Please answer yes if the response contains the correct answer. Otherwise, answer no. If the response is equivalent to the correct answer or contains all the intermediate steps to get the correct answer, you should also answer yes. If the response only contains a subset of the information required by the answer, answer no. In addition, do not penalize off-by-one errors for the number of days. If the question asks for the number of days/weeks/months, etc., and the model makes off-by-one errors (e.g., predicting 19 days when the answer is 18), the model's response is still correct. \n\nQuestion: {}\n\nCorrect Answer: {}\n\nModel Response: {}\n\nIs the model response correct? Answer yes or no only."
            return template.format(question, answer, response)
        elif task == 'knowledge-update':
            template = "I will give you a question, a correct answer, and a response from a model. Please answer yes if the response contains the correct answer. Otherwise, answer no. If the response contains some previous information along with an updated answer, the response should be considered as correct as long as the updated answer is the required answer.\n\nQuestion: {}\n\nCorrect Answer: {}\n\nModel Response: {}\n\nIs the model response correct? Answer yes or no only."
            return template.format(question, answer, response)
        elif task == 'single-session-preference':
            template = "I will give you a question, a rubric for desired personalized response, and a response from a model. Please answer yes if the response satisfies the desired response. Otherwise, answer no. The model does not need to reflect all the points in the rubric. The response is correct as long as it recalls and utilizes the user's personal information correctly.\n\nQuestion: {}\n\nRubric: {}\n\nModel Response: {}\n\nIs the model response correct? Answer yes or no only."
            return template.format(question, answer, response)
        else:
            raise NotImplementedError(f"Unknown task type: {task}")
    else:
        template = "I will give you an unanswerable question, an explanation, and a response from a model. Please answer yes if the model correctly identifies the question as unanswerable. The model could say that the information is incomplete, or some other information is given but the asked information is not.\n\nQuestion: {}\n\nExplanation: {}\n\nModel Response: {}\n\nDoes the model correctly identify the question as unanswerable? Answer yes or no only."
        return template.format(question, answer, response)


class LongMemEvalOfficial:
    def __init__(self):
        self._client = None
        self._bm25 = None
        self._engine = None

    def _get_client(self):
        if self._client is None:
            from openai import OpenAI
            self._client = OpenAI(
                api_key=config.OPENAI_API_KEY,
                base_url=config.OPENAI_BASE_URL,
            )
        return self._client

    def _init_engine(self):
        if self._engine is not None:
            return
        from memory_engine import MemoryEngine
        from models import MemoryLayer
        from retrieval import BM25Search, RerankerService, AgenticRetriever, ForesightGenerator

        self._engine = MemoryEngine()
        self._engine._cognee_available = False
        self._engine._cognee_search = lambda *a, **k: asyncio.sleep(0) or []
        self._engine._bm25 = BM25Search()
        try:
            self._engine._reranker = RerankerService()
            print("✅ Reranker loaded")
        except Exception:
            self._engine._reranker = None
            print("⚠️ Reranker not available")
        try:
            client = self._get_client()
            self._engine._agentic = AgenticRetriever(client)
        except Exception:
            self._engine._agentic = None
        self._engine._foresight_gen = ForesightGenerator()
        self._engine._vaf = __import__('fusion.vector_anchored_fusion', fromlist=['VectorAnchoredFusion']).VectorAnchoredFusion()
        self._engine._global_round = 0
        self._engine._write_policy = __import__('memory_policy', fromlist=['MemoryWritePolicy']).MemoryWritePolicy()
        self._engine._record_retrieval = lambda *a, **k: None
        self._MemoryLayer = MemoryLayer

    async def step1_retrieval_eval(self, data, method="bm25_only", granularity="session", top_k=10):
        print(f"\n{'='*60}")
        print(f"📊 Step 1: Retrieval Evaluation (method={method}, granularity={granularity})")
        print(f"{'='*60}")

        if method == "our_system":
            self._init_engine()

        all_metrics = []
        type2metrics = defaultdict(list)
        results = []

        for i, entry in enumerate(data):
            uid = f'lme_{entry["question_id"]}'
            qt = entry["question_type"]

            if method == "our_system":
                user_mems = [m for m in self._engine._memory_index.values() if m.user_id == uid]
                if not user_mems:
                    await self._load_instance_to_engine(entry, uid)

            corpus, corpus_ids, corpus_timestamps = [], [], []
            for cur_sess_id, sess_entry, ts in zip(
                entry['haystack_session_ids'], entry['haystack_sessions'], entry['haystack_dates']
            ):
                cur_items, cur_ids, cur_ts = process_item_flat_index(sess_entry, granularity, cur_sess_id, ts)
                corpus += cur_items
                corpus_ids += cur_ids
                corpus_timestamps += cur_ts

            correct_docs = list(set([doc_id for doc_id in corpus_ids if "noans" not in doc_id]))

            if not correct_docs:
                continue

            query = entry['question']

            if method == "bm25_only":
                rankings = self._run_bm25_retrieval(query, corpus)
            elif method == "vector_only":
                rankings = self._run_vector_retrieval(query, corpus)
            elif method == "bm25_vector_rrf":
                bm25_r = self._run_bm25_retrieval(query, corpus)
                vec_r = self._run_vector_retrieval(query, corpus)
                rankings = self._run_rrf_retrieval(bm25_r, vec_r)
            elif method == "our_system":
                rankings = await self._run_our_system_retrieval(query, uid, corpus, corpus_ids, top_k)
            else:
                raise ValueError(f"Unknown method: {method}")

            ranked_items = []
            for rid in rankings:
                ranked_items.append({
                    'corpus_id': corpus_ids[rid],
                    'text': corpus[rid],
                    'timestamp': corpus_timestamps[rid],
                })

            cur_metrics = {'session': {}, 'turn': {}}
            for k in [1, 3, 5, 10, 30, 50]:
                recall_any, recall_all, ndcg_score = evaluate_retrieval(rankings, correct_docs, corpus_ids, k=k)
                cur_metrics[granularity].update({
                    f'recall_any@{k}': recall_any,
                    f'recall_all@{k}': recall_all,
                    f'ndcg_any@{k}': ndcg_score,
                })
                if granularity == 'turn':
                    r_any, r_all, n_score = evaluate_retrieval_turn2session(rankings, correct_docs, corpus_ids, k=k)
                    cur_metrics['session'].update({
                        f'recall_any@{k}': r_any,
                        f'recall_all@{k}': r_all,
                        f'ndcg_any@{k}': n_score,
                    })

            is_abstention = '_abs' in entry['question_id']
            if not is_abstention:
                all_metrics.append(cur_metrics)
                type2metrics[qt].append(cur_metrics)

            results.append({
                'question_id': entry['question_id'],
                'question_type': qt,
                'question': query,
                'answer': str(entry['answer']),
                'is_abstention': is_abstention,
                'metrics': cur_metrics,
                'n_corpus': len(corpus),
                'n_correct': len(correct_docs),
                'ranked_items': ranked_items,
            })

            if (i + 1) % 10 == 0:
                print(f"  Progress: {i+1}/{len(data)}")

        averaged = {'session': {}, 'turn': {}}
        for t in ['session', 'turn']:
            metric_keys = all_metrics[0][t].keys() if all_metrics else []
            for mk in metric_keys:
                vals = [m[t][mk] for m in all_metrics if mk in m[t]]
                if vals:
                    averaged[t][mk] = round(np.mean(vals), 4)

        type_averaged = {}
        for qt, metrics_list in type2metrics.items():
            type_averaged[qt] = {'session': {}, 'turn': {}}
            for t in ['session', 'turn']:
                metric_keys = metrics_list[0][t].keys() if metrics_list else []
                for mk in metric_keys:
                    vals = [m[t][mk] for m in metrics_list if mk in m[t]]
                    if vals:
                        type_averaged[qt][t][mk] = round(np.mean(vals), 4)

        print(f"\n📈 Retrieval Results ({method}, {granularity}):")
        for t in ['session', 'turn']:
            if averaged[t]:
                print(f"\n  {t}-level metrics:")
                for mk, mv in sorted(averaged[t].items()):
                    print(f"    {mk} = {mv}")

        print(f"\n  Per-type results:")
        for qt in sorted(type_averaged.keys()):
            t = granularity
            if type_averaged[qt][t]:
                recall_5 = type_averaged[qt][t].get('recall_all@5', 'N/A')
                ndcg_5 = type_averaged[qt][t].get('ndcg_any@5', 'N/A')
                print(f"    {qt}: recall_all@5={recall_5}, ndcg_any@5={ndcg_5}")

        return {
            'averaged': averaged,
            'per_type': type_averaged,
            'per_instance': results,
        }

    def _run_bm25_retrieval(self, query, corpus):
        from rank_bm25 import BM25Okapi
        tokenized_corpus = [doc.split(" ") for doc in corpus]
        bm25 = BM25Okapi(tokenized_corpus)
        scores = bm25.get_scores(query.split(" "))
        return np.argsort(scores)[::-1]

    def _run_vector_retrieval(self, query, corpus):
        from openai import OpenAI
        client = OpenAI(api_key=config.EMBEDDING_API_KEY, base_url=config.EMBEDDING_ENDPOINT)

        def get_embeddings(texts, batch_size=16):
            all_embs = []
            for i in range(0, len(texts), batch_size):
                batch = texts[i:i+batch_size]
                try:
                    resp = client.embeddings.create(model=config.EMBEDDING_MODEL, input=batch)
                    all_embs.extend([d.embedding for d in resp.data])
                except Exception as e:
                    print(f"  ⚠️ Embedding batch error: {e}, retrying one by one")
                    for text in batch:
                        try:
                            resp = client.embeddings.create(model=config.EMBEDDING_MODEL, input=[text[:1500]])
                            all_embs.append(resp.data[0].embedding)
                        except:
                            all_embs.append([0.0] * config.EMBEDDING_DIMENSIONS)
            return np.array(all_embs)

        truncated_corpus = [doc[:1500] if len(doc) > 1500 else doc for doc in corpus]
        query_emb = get_embeddings([query])
        corpus_emb = get_embeddings(truncated_corpus)
        scores = np.dot(corpus_emb, query_emb.T).flatten()
        return np.argsort(scores)[::-1]

    def _run_rrf_retrieval(self, bm25_rankings, vector_rankings, k=60):
        n = max(len(bm25_rankings), len(vector_rankings))
        scores = {}
        for rank, idx in enumerate(bm25_rankings):
            scores[idx] = scores.get(idx, 0) + 1.0 / (k + rank + 1)
        for rank, idx in enumerate(vector_rankings):
            scores[idx] = scores.get(idx, 0) + 1.0 / (k + rank + 1)
        sorted_items = sorted(scores.items(), key=lambda x: x[1], reverse=True)
        return [idx for idx, _ in sorted_items]

    async def _run_our_system_retrieval(self, query, user_id, corpus, corpus_ids, top_k):
        search_results = await self._engine.search(query, user_id=user_id, limit=top_k, method="bm25_only")
        retrieved_contents = [r.content for r in search_results] if search_results else []

        rankings = []
        used_indices = set()
        for content in retrieved_contents:
            content_lower = content.lower()
            best_idx = -1
            best_score = 0
            for idx, doc in enumerate(corpus):
                if idx in used_indices:
                    continue
                doc_lower = doc.lower()
                overlap = len(set(content_lower.split()) & set(doc_lower.split()))
                if overlap > best_score:
                    best_score = overlap
                    best_idx = idx
            if best_idx >= 0:
                rankings.append(best_idx)
                used_indices.add(best_idx)

        for idx in range(len(corpus)):
            if idx not in used_indices:
                rankings.append(idx)

        return rankings

    async def _load_instance_to_engine(self, instance, user_id):
        sessions = instance["haystack_sessions"]
        dates = instance["haystack_dates"]
        session_ids = instance.get("haystack_session_ids", [])

        for s_idx, (session, date_str) in enumerate(zip(sessions, dates)):
            session_text = ""
            for turn in session:
                role = turn.get("role", "")
                content = turn.get("content", "").strip()
                if not content:
                    continue
                session_text += f"{role}: {content}\n"

            if len(session_text.strip()) < 10:
                continue

            session_text = f"[Session Date: {date_str}]\n{session_text.strip()}"

            has_personal = any(
                ind in session_text.lower() for ind in
                ["my name", "i live", "i work", "i graduated", "i have a", "i'm a",
                 "i am a", "i like", "i love", "i prefer", "i hate", "i moved",
                 "i changed", "i allergic", "i plan", "my favorite", "my birthday"]
            )
            layer = self._MemoryLayer.SEMANTIC if has_personal else self._MemoryLayer.EPISODIC
            importance = 0.7 if has_personal else 0.5

            sid = session_ids[s_idx] if s_idx < len(session_ids) else f"sess_{s_idx}"
            await self._engine.add_memory(
                content=session_text, user_id=user_id, layer=layer,
                memory_type="atomic_fact" if layer == self._MemoryLayer.SEMANTIC else "episodic",
                metadata={
                    "importance": importance,
                    "source": "longmemeval",
                    "question_type": instance["question_type"],
                    "session_date": date_str,
                    "session_id": sid,
                },
                skip_dedup=True, skip_cognee=True,
                skip_knowledge_update=True, skip_security_scan=True,
            )

    async def step2_generation_eval(self, data, retrieval_results, granularity="session", top_k=5):
        print(f"\n{'='*60}")
        print(f"🤖 Step 2: Generation Evaluation (top-{top_k} context, granularity={granularity})")
        print(f"{'='*60}")

        client = self._get_client()
        hypotheses = []

        for i, entry in enumerate(data):
            qid = entry['question_id']
            qt = entry['question_type']
            question = entry['question']
            question_date = entry['question_date']

            inst_result = None
            for r in retrieval_results:
                if r['question_id'] == qid:
                    inst_result = r
                    break

            if inst_result is None:
                continue

            corpusid2date, corpusid2entry = {}, {}
            for session_date, session_id, session_entry in zip(
                entry['haystack_dates'], entry['haystack_session_ids'], entry['haystack_sessions']
            ):
                corpusid2date[session_id] = session_date
                corpusid2entry[session_id] = session_entry
                for i_turn, turn_entry in enumerate(session_entry):
                    corpusid2date[session_id + '_' + str(i_turn + 1)] = session_date
                    corpusid2entry[session_id + '_' + str(i_turn + 1)] = turn_entry

            retrieved_chunks = []
            seen_session_ids = set()

            for ret_item in inst_result.get('ranked_items', []):
                corpus_id = ret_item['corpus_id']
                clean_id = corpus_id.replace('noans_', '')

                if granularity == 'session':
                    session_id = clean_id
                    if session_id in seen_session_ids:
                        continue
                    seen_session_ids.add(session_id)
                    if session_id in corpusid2entry:
                        retrieved_chunks.append((corpusid2date[session_id], corpusid2entry[session_id]))
                elif granularity == 'turn':
                    parts = clean_id.rsplit('_', 1)
                    if len(parts) == 2:
                        session_id, turn_num = parts[0], int(parts[1]) - 1
                    else:
                        continue
                    if session_id in corpusid2entry:
                        sess = corpusid2entry[session_id]
                        if 0 <= turn_num < len(sess):
                            cur_round = [sess[turn_num]]
                            if turn_num + 1 < len(sess):
                                cur_round.append(sess[turn_num + 1])
                            retrieved_chunks.append((corpusid2date.get(session_id, ''), cur_round))

                if len(retrieved_chunks) >= top_k:
                    break

            if not retrieved_chunks:
                for session_date, session_entry in zip(entry['haystack_dates'], entry['haystack_sessions']):
                    user_turns = [x for x in session_entry if x['role'] == 'user']
                    if user_turns:
                        retrieved_chunks.append((session_date, session_entry))
                    if len(retrieved_chunks) >= top_k:
                        break

            retrieved_chunks.sort(key=lambda x: x[0])

            history_string = ""
            for j, (chunk_date, chunk_entry) in enumerate(retrieved_chunks):
                sess_string = ""
                if isinstance(chunk_entry, list):
                    for turn_entry in chunk_entry:
                        turn_copy = dict(turn_entry) if isinstance(turn_entry, dict) else {'role': 'unknown', 'content': str(turn_entry)}
                        turn_copy.pop('has_answer', None)
                        sess_string += f"\n{turn_copy['role']}: {turn_copy['content'].strip()}"
                else:
                    sess_string = str(chunk_entry)
                history_string += f'\n### Session {j+1}:\nSession Date: {chunk_date}\nSession Content:{sess_string}\n'

            prompt = f'I will give you several history chats between you and a user. Please answer the question based on the relevant chat history.\n\n\nHistory Chats:\n\n{history_string}\n\nCurrent Date: {question_date}\nQuestion: {question}\nAnswer:'

            try:
                completion = client.chat.completions.create(
                    model=config.LLM_MODEL,
                    messages=[{"role": "user", "content": prompt}],
                    n=1,
                    temperature=0,
                    max_tokens=500,
                    timeout=60,
                )
                hypothesis = completion.choices[0].message.content.strip()
            except Exception as e:
                print(f"  ⚠️ Generation error for {qid}: {e}")
                hypothesis = ""

            hypotheses.append({
                'question_id': qid,
                'question_type': qt,
                'hypothesis': hypothesis,
            })

            if (i + 1) % 5 == 0:
                print(f"  Progress: {i+1}/{len(data)}")

        print(f"✅ Generated {len(hypotheses)} hypotheses")
        return hypotheses

    async def step2_generation_with_retrieval(self, data, method="bm25_only", top_k=10):
        print(f"\n{'='*60}")
        print(f"🤖 Step 2: Generation with Our System Retrieval (top-{top_k} context)")
        print(f"{'='*60}")

        self._init_engine()
        client = self._get_client()
        hypotheses = []

        for i, entry in enumerate(data):
            qid = entry['question_id']
            qt = entry['question_type']
            question = entry['question']
            question_date = entry['question_date']
            uid = f'lme_{qid}'

            user_mems = [m for m in self._engine._memory_index.values() if m.user_id == uid]
            if not user_mems:
                await self._load_instance_to_engine(entry, uid)

            try:
                search_results = await self._engine.search(
                    question, user_id=uid, limit=top_k, method=method
                )
            except Exception as e:
                print(f"  ⚠️ Search error for {qid}: {e}")
                search_results = []

            history_string = ""
            if search_results:
                for j, r in enumerate(search_results):
                    content = getattr(r, 'content', str(r))
                    history_string += f'\n### Session {j+1}:\n{content}\n'

            prompt = f'I will give you several history chats between you and a user. Please answer the question based on the relevant chat history.\n\n\nHistory Chats:\n\n{history_string}\n\nCurrent Date: {question_date}\nQuestion: {question}\nAnswer:'

            try:
                completion = client.chat.completions.create(
                    model=config.LLM_MODEL,
                    messages=[{"role": "user", "content": prompt}],
                    n=1,
                    temperature=0,
                    max_tokens=1000,
                    timeout=120,
                )
                hypothesis = completion.choices[0].message.content.strip()
            except Exception as e:
                print(f"  ⚠️ Generation error for {qid}: {e}")
                hypothesis = ""

            hypotheses.append({
                'question_id': qid,
                'question_type': qt,
                'hypothesis': hypothesis,
            })

            if (i + 1) % 5 == 0:
                print(f"  Progress: {i+1}/{len(data)}")

        print(f"✅ Generated {len(hypotheses)} hypotheses")
        return hypotheses

    async def step3_qa_eval(self, data, hypotheses):
        print(f"\n{'='*60}")
        print(f"📋 Step 3: QA Evaluation (LLM-as-Judge)")
        print(f"{'='*60}")

        client = self._get_client()
        qid2qdata = {entry['question_id']: entry for entry in data}

        type2acc = defaultdict(list)
        all_acc = []
        abstention_acc = []
        eval_results = []

        for idx, hyp_entry in enumerate(hypotheses):
            qid = hyp_entry['question_id']
            if qid not in qid2qdata:
                continue

            qdata = qid2qdata[qid]
            qt = qdata['question_type']
            q = qdata['question']
            ans = qdata['answer']
            hyp = hyp_entry['hypothesis']
            is_abstention = '_abs' in qid

            prompt = get_anscheck_prompt(qt, q, ans, hyp, abstention=is_abstention)

            label = False
            for attempt in range(3):
                try:
                    completion = client.chat.completions.create(
                        model=config.LLM_MODEL,
                        messages=[{"role": "user", "content": prompt}],
                        n=1,
                        temperature=0,
                        max_tokens=10,
                        timeout=30,
                    )
                    eval_response = completion.choices[0].message.content.strip()
                    label = 'yes' in eval_response.lower()
                    break
                except Exception as e:
                    if attempt < 2:
                        await asyncio.sleep(2)
                    else:
                        print(f"  ⚠️ Eval error for {qid}: {e}")

            eval_results.append({
                'question_id': qid,
                'question_type': qt,
                'question': q,
                'answer': str(ans),
                'hypothesis': hyp[:200],
                'autoeval_label': label,
                'is_abstention': is_abstention,
            })

            type2acc[qt].append(1 if label else 0)
            all_acc.append(1 if label else 0)
            if is_abstention:
                abstention_acc.append(1 if label else 0)

            if (idx + 1) % 5 == 0:
                cur_acc = round(np.mean(all_acc), 4) if all_acc else 0
                print(f"  Progress: {idx+1}/{len(hypotheses)}, running acc={cur_acc}")

        overall_acc = round(np.mean(all_acc), 4) if all_acc else 0
        task_accs = []
        print(f"\n📈 QA Evaluation Results:")
        print(f"\n  Per-type accuracy:")
        for qt in sorted(type2acc.keys()):
            acc = round(np.mean(type2acc[qt]), 4)
            count = len(type2acc[qt])
            print(f"    {qt}: {acc} ({count})")
            task_accs.append(np.mean(type2acc[qt]))

        task_averaged = round(np.mean(task_accs), 4) if task_accs else 0
        print(f"\n  Task-averaged Accuracy: {task_averaged}")
        print(f"  Overall Accuracy: {overall_acc}")
        if abstention_acc:
            print(f"  Abstention Accuracy: {round(np.mean(abstention_acc), 4)} ({len(abstention_acc)})")

        return {
            'overall_accuracy': overall_acc,
            'task_averaged_accuracy': task_averaged,
            'abstention_accuracy': round(np.mean(abstention_acc), 4) if abstention_acc else None,
            'per_type_accuracy': {qt: round(np.mean(v), 4) for qt, v in type2acc.items()},
            'per_type_count': {qt: len(v) for qt, v in type2acc.items()},
            'per_instance': eval_results,
        }

    async def run_full_eval(
        self,
        max_instances=None,
        methods=None,
        granularity="session",
        top_k_retrieval=10,
        top_k_generation=10,
        stratified=True,
    ):
        with open(DATA_PATH) as f:
            data = json.load(f)

        if methods is None:
            methods = ["bm25_only"]

        non_abs_data = [d for d in data if '_abs' not in d['question_id']]
        abs_data = [d for d in data if '_abs' in d['question_id']]

        if max_instances and stratified:
            from collections import defaultdict
            type2items = defaultdict(list)
            for d in non_abs_data:
                type2items[d['question_type']].append(d)
            n_types = len(type2items)
            per_type = max(1, max_instances // n_types)
            eval_data = []
            for qt in sorted(type2items.keys()):
                eval_data.extend(type2items[qt][:per_type])
            print(f"📂 Stratified sampling: {per_type} per type from {n_types} types")
        elif max_instances:
            eval_data = non_abs_data[:max_instances]
        else:
            eval_data = non_abs_data

        type_counts = defaultdict(int)
        for d in eval_data:
            type_counts[d['question_type']] += 1

        print(f"📂 Loaded {len(data)} instances ({len(non_abs_data)} non-abstention, {len(abs_data)} abstention)")
        print(f"📊 Evaluating on {len(eval_data)} non-abstention instances")
        print(f"📊 Type distribution: {dict(type_counts)}")

        all_results = {}

        for method in methods:
            print(f"\n{'#'*60}")
            print(f"🔬 Method: {method}")
            print(f"{'#'*60}")

            retrieval_result = await self.step1_retrieval_eval(
                eval_data, method=method, granularity=granularity, top_k=top_k_retrieval
            )

            if method in ("bm25_only", "vector_only", "bm25_vector_rrf"):
                hypotheses = await self.step2_generation_eval(
                    eval_data, retrieval_result['per_instance'], granularity=granularity, top_k=top_k_generation
                )
            else:
                search_method = "hybrid_vaf" if method == "our_system" else method
                our_top_k = 3 if method == "our_system" else top_k_generation
                search_method = method if method in ("keyword_only", "hybrid_vaf", "hybrid_rrf", "agentic") else search_method
                hypotheses = await self.step2_generation_with_retrieval(
                    eval_data, method=search_method, top_k=our_top_k
                )

            qa_result = await self.step3_qa_eval(eval_data, hypotheses)

            all_results[method] = {
                'retrieval': {
                    'averaged': retrieval_result['averaged'],
                    'per_type': retrieval_result['per_type'],
                },
                'qa': {
                    'overall_accuracy': qa_result['overall_accuracy'],
                    'task_averaged_accuracy': qa_result['task_averaged_accuracy'],
                    'abstention_accuracy': qa_result['abstention_accuracy'],
                    'per_type_accuracy': qa_result['per_type_accuracy'],
                    'per_type_count': qa_result['per_type_count'],
                },
            }

        output_path = os.path.join(os.path.dirname(DATA_PATH), 'official_eval_results.json')
        with open(output_path, 'w') as f:
            json.dump(all_results, f, indent=2, ensure_ascii=False)
        print(f"\n💾 Results saved to {output_path}")

        return all_results


async def main():
    import argparse
    parser = argparse.ArgumentParser(description="LongMemEval Official Evaluation")
    parser.add_argument("--max-instances", type=int, default=50,
                       help="Max instances to evaluate (default: 50)")
    parser.add_argument("--methods", nargs="+", default=["bm25_only"],
                       help="Retrieval methods: bm25_only, our_system")
    parser.add_argument("--granularity", type=str, default="session",
                       choices=["session", "turn"],
                       help="Retrieval granularity (default: session)")
    parser.add_argument("--top-k-retrieval", type=int, default=10,
                       help="Top-K for retrieval metrics (default: 10)")
    parser.add_argument("--top-k-generation", type=int, default=5,
                       help="Top-K context for generation (default: 5)")
    parser.add_argument("--step", type=str, default="all",
                       choices=["retrieval", "generation", "qa", "all"],
                       help="Which step to run (default: all)")
    args = parser.parse_args()

    evaluator = LongMemEvalOfficial()

    results = await evaluator.run_full_eval(
        max_instances=args.max_instances,
        methods=args.methods,
        granularity=args.granularity,
        top_k_retrieval=args.top_k_retrieval,
        top_k_generation=args.top_k_generation,
    )

    print(f"\n{'='*60}")
    print(f"📊 FINAL SUMMARY")
    print(f"{'='*60}")
    for method, result in results.items():
        print(f"\n  Method: {method}")
        qa = result['qa']
        print(f"    Overall Accuracy: {qa['overall_accuracy']}")
        print(f"    Task-averaged Accuracy: {qa['task_averaged_accuracy']}")
        ret = result['retrieval']['averaged']
        for granularity in ['session', 'turn']:
            if ret[granularity]:
                print(f"    {granularity}-level retrieval:")
                for mk, mv in sorted(ret[granularity].items()):
                    print(f"      {mk} = {mv}")


if __name__ == "__main__":
    asyncio.run(main())
