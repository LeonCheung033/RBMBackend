# Prototype and Testing Plan: Adaptive Multimodal Memory Framework (AMMF)

**Student**: Liang ZHANG (50040696)  
**Module**: UCMP 6050A Module 2 (2025–26 Spring)  
**Group**: Humanizing LLM-driven AI Agent through Embodied 3D Avatar Motion and Memory (Group 20250171)  
**Individual Focus**: C2 — Long-term Memory Module  

---

## Part I — Background and Prototype Planning

### 1.1 RBM Group Project Alignment

Our group project constructs a lifelong AI companion that closes the perception–cognition–action loop: multimodal cue → memory-augmented proactivity → embodied response. The system comprises six tightly coupled MPhil theses: C1 (System Integration), C2 (Long-term Memory), C3 (Proactive Reasoning), C4/C5 (Embodied Expression), and C6 (Edge Runtime). My individual research implements C2 — the Adaptive Multimodal Memory Framework (AMMF) — which serves as the *cognitive anchor* of the entire architecture. AMMF supplies C3 with consolidated semantic and episodic memories to ground proactive planning, provides C4/C5 with stable personality traits and relational history to ensure emotionally consistent avatar expressions, and co-designs retrieval latency and storage footprint with C6 to meet real-time edge constraints. Without AMMF, C3's proactivity degrades to random notifications, and C4/C5's expressions become inconsistent across sessions.

### 1.2 Individual Research Question

**Key uncertainty**: *Can a lifelong AI companion maintain relational continuity — consistent identity, emotionally coherent recall, and contextually grounded proactivity — across weeks of daily interaction, when equipped with a hierarchical long-term memory architecture that automates consolidation, adaptive forgetting, and context-aware retrieval?*

Three sub-uncertainties drive the prototype design:

1. **Retrieval adequacy**: Whether a structured, multi-layer memory system can retrieve the right context at the right time significantly better than flat vector-store approaches, particularly for tasks requiring temporal reasoning, preference updates, and cross-session association.
2. **Forgetting viability**: Whether automated, importance-weighted memory decay can prevent unbounded memory growth while preserving critical long-term information — a prerequisite for any system expected to run for months.
3. **Proactivity grounding**: Whether a companion can exhibit bounded, memory-grounded initiative (e.g., follow-up on past commitments, detect emotional drift) rather than rule-based or random notifications, which is essential for perceived relational authenticity.

These uncertainties are fundamental: if any one fails, the companion cannot sustain long-term human-AI bonding — the central claim of both my thesis and the group project.

### 1.3 Prototype Planning

**Type**: High-fidelity functional prototype — a fully operational backend (Python/FastAPI) with 59 REST API endpoints, processing real conversational data end-to-end.

**Scope**: The prototype covers the complete memory lifecycle: (1) *Ingestion* — LLM-driven extraction of typed memories (8 types: episodic, semantic, kv, atomic_fact, summary, foresight, profile, skill) via a unified pipeline; (2) *Storage* — relational database for CRUD + knowledge graph for entity-relation construction + in-memory hierarchical graph with community detection; (3) *Retrieval* — multi-signal hybrid pipeline (lexical → semantic → graph → knowledge-graph-anchored → agentic) fused via rank fusion with optional saturation-weighted variant, followed by cross-encoder re-ranking; (4) *Forgetting* — multiple decay curves with LLM-scored importance, periodic pruning that degrades episodic memories into summaries; (5) *Context Management* — Stack/Heap architecture with token-budgeted system prompt construction; (6) *Proactivity* — cron-based scheduler with LLM-driven decision engine replacing hardcoded rules; (7) *Skill System* — declarative skill definition format with loader/executor and sandboxed code execution; (8) *Tool Use* — dynamic tool registry with availability checks and 5 registered tools. Explicitly excluded: multimodal encoding (visual/auditory), RL-based policy optimization, and production deployment — these are deferred to Cycles 3–4 per my thesis execution plan.

**Fidelity**: High — all components run with real LLM and embedding model calls end-to-end. The hierarchical graph uses real community detection and structured search. The only simplification is the frontend (single-page HTML), which is outside AMMF's scope.

**Uncertainty addressed**: Whether the three sub-uncertainties (retrieval adequacy, forgetting viability, proactivity grounding) can be simultaneously satisfied by a single integrated architecture — or whether inherent trade-offs (e.g., forgetting vs. retention, retrieval depth vs. latency) make it infeasible to achieve all three within real-time interaction constraints.

**Development timeframe**: Cycle 1–2 of my thesis plan (Nov 2025 – Jun 2026), currently in progress. Key constraints: (1) external knowledge graph service instability required defensive fallback paths; (2) Chinese tokenization ambiguity caused entity fragmentation, requiring custom normalization with LLM-driven deduplication; (3) the core engine initially grew as a monolithic class, requiring refactoring into a modular Service layer to maintain testability.

---

## Part II — Testing Plan and Success Criteria

### 2.1 Testing Method and Plan

**Method**: Three-pronged evaluation — (1) standardized benchmark (LongMemEval), (2) component-level ablation study, (3) forgetting curve simulation.

**Test setup**:
- **Benchmark**: LongMemEval (30 instances across 6 task types: Single-Session User/Assist/Preference, Knowledge Update, Temporal Reasoning, Multi-Session). The evaluation pipeline is already implemented as 4 dedicated API endpoints (`/api/eval/retrieval`, `/api/eval/forgetting`, `/api/eval/inhibition`, `/api/eval/longmemeval`).
- **External system baselines**: (1) **Mem0** — a production-grade open-source memory layer with automated extraction and vector-based retrieval; (2) **MemGPT/Letta** — a hierarchical memory architecture with core/archival/recall tiers and LLM-managed context windows; (3) **Zep** — an open-source memory server with structured knowledge graph and temporal awareness. All baselines will be configured with the same LLM backend and evaluated on identical LongMemEval instances to ensure fair comparison.
- **Internal signal ablations**: (1) BM25-only, (2) Vector-only, (3) BM25+Vector rank fusion without graph or agentic signals — to quantify the contribution of each additional retrieval signal.
- **Ablation variants**: Full AMMF with each retrieval signal removed individually (−Graph, −Knowledge-Graph, −Agentic, −Reranker) to quantify per-signal contribution.
- **Forgetting validation**: 180-day simulated decay across 4 curves with periodic retrieval reinforcement, measuring retention at 30/90/180-day checkpoints.

**Test procedure**:
1. Load LongMemEval conversations via `/api/memory/add` into the memory engine
2. For each test question, execute the full 5-signal retrieval pipeline and generate an answer via LLM
3. Score answers against ground truth using the official LongMemEval evaluation script
4. Record per-type accuracy, overall accuracy, and per-query latency
5. For ablation: disable individual signals via configuration flags and re-run
6. For forgetting: inject synthetic timestamps, run `/api/admin/forgetting/prune/{user_id}`, measure retention rates

**Data collected**:
- Overall and per-type accuracy on LongMemEval (primary metric)
- Retrieval latency per query (p50, p95, p99)
- Forgetting retention rates by memory type and decay curve
- CAM graph quality metrics (node count, community count, entity fragmentation ratio after normalization)
- Ablation delta: accuracy drop when each signal is removed

**Test limitations**:
- LongMemEval is text-only; multimodal retrieval (visual/auditory) is not yet testable
- 30-instance sample provides directional but not statistically robust conclusions
- Forgetting simulation uses synthetic timestamps, not real longitudinal data
- No human-subject evaluation of companion quality (planned for Cycle 4, M14–M18)

**Timeline**: Benchmark evaluation targets completion by Jun 2026 (end of Cycle 2, aligned with group M8 milestone). Extended evaluation (100+ instances) and ablation study planned for Jul–Nov 2026 (Cycle 3, M9–M13). Human-subject study deferred to Cycle 4 (Dec 2026 – Mar 2027).

### 2.2 Success Criteria and Rationale

| Criterion | Threshold | Rationale |
|-----------|-----------|-----------|
| **Retrieval accuracy** (LongMemEval overall) | ≥ 0.85, and outperform all external baselines | Must exceed the best external system (expected: Mem0 or MemGPT) to demonstrate that the hierarchical architecture provides genuine gains over existing production systems |
| **Knowledge Update accuracy** | = 1.0 | Resolving conflicting memories when users change preferences is the most critical capability for long-term trust — failure here causes identity drift |
| **Retrieval latency** (p95) | < 500ms | Must fit within C6's edge runtime budget for real-time chat; current p95 is ~350ms |
| **Forgetting retention** (90-day, retrieval-reinforced curve) | ≥ 15% | Periodically retrieved memories must retain significantly better than time-only decay (0%), validating the retrieval-reinforcement mechanism |
| **Entity normalization** (fragmentation ratio) | < 0.3 | Custom normalization must reduce noisy/duplicate entity nodes below 30% for community detection to produce meaningful clusters |

**Rationale for prototype design**: The multi-signal retrieval is necessary because each signal has *complementary* coverage — lexical matching catches exact keyword hits (critical for names/dates), semantic vectors capture paraphrased intent, graph traversal enables multi-hop reasoning via entity relations (critical for "who likes what" queries), knowledge-graph-anchored search provides structured semantic associations, and agentic retrieval handles complex multi-step queries. No single signal covers all LongMemEval task types.

**Rationale for testing method**: LongMemEval is the only standardized benchmark for long-term conversational memory. Comparing against established open-source systems (Mem0, MemGPT, Zep) is essential to demonstrate that AMMF's architectural choices — hierarchical storage, multi-signal fusion, and automated forgetting — yield measurable improvements over existing production systems, not just over internal ablations. Internal ablation testing further quantifies each signal's contribution to avoid a "kitchen sink" architecture. Forgetting simulation validates that LLM-scored consolidation + adaptive decay produces better retention than naive FIFO or time-only eviction used in most existing systems.

**Feasibility**: The prototype infrastructure is already operational (59 API endpoints, evaluation pipeline, LongMemEval loader). The benchmark can be executed immediately. Latency optimization and extended evaluation are the remaining work items for Cycle 3, well within the M9–M13 milestone window. The success criteria are grounded in preliminary results (0.867 overall accuracy already achieved in initial runs).
