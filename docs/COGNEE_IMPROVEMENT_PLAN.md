# Cognee 架构分析与陪伴型产品改进方案

## 一、Cognee 现有架构评估

### 1.1 核心模块结构

```
cognee/
├── api/v1/          # REST API 层 (add, cognify, search, recall, remember, forget)
├── modules/
│   ├── data/        # 数据摄入与存储
│   ├── ingestion/   # 数据分类与识别
│   ├── cognify/     # 知识图谱构建
│   ├── memify/      # 记忆生成 (session级)
│   ├── search/      # 搜索 (语义/关键词/混合/向量)
│   ├── retrieval/   # 检索引擎
│   ├── engine/      # 图引擎 (Entity, Triplet, Event, Timestamp, Interval)
│   ├── graph/       # 图操作 (Node, Edge)
│   ├── ontology/    # 本体定义
│   ├── agent_memory/# Agent 记忆 (短期/长期)
│   ├── users/       # 用户管理
│   ├── agents/      # 智能代理
│   ├── pipelines/   # 可插拔任务管道
│   ├── sync/        # 数据同步
│   ├── observability/# 可观测性
│   └── visualization/# 可视化
├── tasks/
│   ├── memify/      # cognify_session, extract_subgraph
│   ├── temporal_graph/ # 时间图模型
│   ├── chunking/    # 文本/CSV 分块
│   ├── graph/       # 图模型
│   ├── storage/     # 数据点索引
│   └── ingestion/   # 数据摄入任务
└── infrastructure/
    ├── databases/   # Kuzu(图) + LanceDB(向量) + SQLite(元数据)
    └── llm/         # LiteLLM 统一接口
```

### 1.2 数据流

```
add(text) → ingest_data → classify_documents → chunk_text
    → [存储到 LanceDB 向量库 + Kuzu 图数据库]

cognify() → extract_chunks → extract_graph_from_data (LLM抽取实体/关系)
    → build_communities (社区检测) → index_data_points → index_graph_edges

search(query) → vector_search(LanceDB) + graph_traversal(Kuzu)
    → merge_results → rank → return
```

### 1.3 现有能力 vs 陪伴型产品需求

| 能力维度 | Cognee 现状 | 陪伴型产品需求 | 差距 |
|---------|------------|--------------|------|
| 知识图谱构建 | ✅ 实体/关系抽取、社区检测 | 需要 | 基础满足 |
| 向量检索 | ✅ LanceDB + 多种 embedding | 需要 | 基础满足 |
| 时间感知 | ⚠️ 有 Timestamp/Interval 模型，但未在搜索中使用 | **关键需求** | **大** |
| 分层记忆 | ⚠️ agent_memory 模块存在但功能简单 | **关键需求** | **大** |
| 情感分析 | ❌ 完全没有 | **关键需求** | **极大** |
| 用户画像 | ⚠️ 有 User 模型但无画像构建 | 需要 | **大** |
| 主动交互 | ❌ 完全没有 | **关键需求** | **极大** |
| 多模态 | ⚠️ 有文件上传但无多模态理解 | 需要 | 中 |
| 知识更新 | ❌ 无冲突检测/更新机制 | 需要 | **大** |
| 遗忘机制 | ❌ 完全没有 | 需要 | 中 |
| 中文优化 | ❌ 无中文分词/理解优化 | 需要 | 中 |

---

## 二、具体改进方案

### 2.1 情感交互增强

#### 2.1.1 情感识别模块 (EmotionAnalyzer)

**现状**: Cognee 完全没有情感分析能力。

**改进方案**: 在 `cognify` pipeline 中增加情感标注步骤。

```python
# 新增: cognee/modules/emotion/analyzer.py
class EmotionAnalyzer:
    """基于 LLM 的情感分析器"""

    EMOTION_DIMENSIONS = [
        "valence",      # 效价: 积极/消极
        "arousal",      # 唤醒度: 平静/激动
        "dominance",    # 支配度: 被动/主动
    ]

    async def analyze(self, text: str) -> EmotionResult:
        # 方案1: LLM 零样本情感分析 (准确但慢)
        # 方案2: 本地情感模型 (快但需部署)
        # 推荐: 混合方案 - 本地快速初筛 + LLM 精细分析
        pass

    async def batch_analyze(self, texts: List[str]) -> List[EmotionResult]:
        # 批量情感分析，用于 cognify pipeline
        pass
```

**技术选型**:
- 快速路径: `bce-emotional-visibility` 或本地 sentiment model
- 精细路径: Ark API + prompt engineering
- 存储: 在 Event 模型中增加 `emotion` 字段

**预期效果**: 情感识别准确率 ≥85%，延迟 <200ms (快速路径)

#### 2.1.2 情感响应策略 (EmotionResponseStrategy)

**改进方案**: 基于情感状态动态调整 C3 (Proactivity) 的交互策略。

```python
# 新增: cognee/modules/emotion/response_strategy.py
class EmotionResponseStrategy:
    EMOTION_PROFILES = {
        "positive_high": {"tone": "energetic", "proactivity": 0.7},
        "positive_low":  {"tone": "warm", "proactivity": 0.5},
        "negative_high": {"tone": "comforting", "proactivity": 0.9},
        "negative_low":  {"tone": "gentle", "proactivity": 0.6},
        "neutral":       {"tone": "casual", "proactivity": 0.4},
    }
```

### 2.2 个性化陪伴功能

#### 2.2.1 用户画像系统 (UserProfileBuilder)

**现状**: Cognee 有 User 模型但只有 id/auth，没有画像。

**改进方案**: 基于记忆自动构建和更新用户画像。

```python
# 新增: cognee/modules/users/profile_builder.py
class UserProfileBuilder:
    """
    从记忆中持续学习用户画像
    画像维度:
    - 基础信息 (姓名/年龄/职业)
    - 兴趣偏好 (饮食/运动/娱乐)
    - 行为模式 (作息/活跃时段)
    - 情感模式 (情绪周期/触发因素)
    - 社交偏好 (独处/群聚)
    """

    async def build_profile(self, user_id: str) -> UserProfile:
        # 从所有 semantic 记忆中提取结构化画像
        pass

    async def update_profile(self, user_id: str, new_memory: MemoryItem):
        # 增量更新画像，检测知识冲突
        pass

    async def get_profile_diff(self, user_id: str) -> ProfileDiff:
        # 检测画像变化，用于主动关怀
        pass
```

#### 2.2.2 场景化陪伴逻辑 (CompanionScheduler)

**改进方案**: 基于用户画像和时间上下文触发主动交互。

```python
# 新增: backend/companion/scheduler.py
class CompanionScheduler:
    SCENARIOS = {
        "morning_greeting": {"time": "07:00-09:00", "check": "has_morning_routine"},
        "evening_companion": {"time": "21:00-23:00", "check": "has_stress_signal"},
        "study_reminder": {"time": "19:00-21:00", "check": "has_study_goal"},
        "exercise_check": {"time": "17:00-19:00", "check": "has_exercise_plan"},
    }

    async def should_interact(self, user_id: str) -> Optional[InteractionSuggestion]:
        # 基于时间 + 画像 + 近期情绪 → 决定是否主动交互
        pass
```

### 2.3 技术架构优化

#### 2.3.1 时间感知搜索增强 (TemporalSearchEnhancement)

**现状**: Cognee 有 TemporalGraph 模型但**未在搜索中使用**。

**改进方案**: 激活并增强 Cognee 的时间图能力。

**具体改动 (改 Cognee 源码)**:

1. **`cognee/tasks/memify/cognify_session.py`**:
   - 在 `process_dataset` 中增加时间戳提取
   - 在 `build_temporal_graph` 中实现实际的时间边构建

2. **`cognee/modules/search/methods/search.py`**:
   - 增加 `SearchType.TEMPORAL` 类型
   - 实现时间衰减排序: `score *= exp(-λ * age_days)`

3. **新增 `cognee/tasks/temporal_graph/time_decay.py`**:
   ```python
   def compute_decay(created_at: datetime, half_life_days: float = 30.0) -> float:
       age_days = (datetime.now() - created_at).total_seconds() / 86400
       return 2 ** (-age_days / half_life_days)
   ```

#### 2.3.2 分层记忆增强 (LayeredMemoryEnhancement)

**现状**: `agent_memory` 模块只有简单的 dict 存储。

**改进方案**: 实现真正的分层记忆架构。

```
┌─────────────────────────────────┐
│  Working Memory (当前对话上下文)    │ ← Redis/内存, TTL=1h
├─────────────────────────────────┤
│  Episodic Memory (事件记忆)       │ ← SQLite, 按时间衰减
├─────────────────────────────────┤
│  Semantic Memory (偏好/事实)      │ ← Cognee 图谱, 长期稳定
├─────────────────────────────────┤
│  Procedural Memory (交互模式)     │ ← 规则引擎, 学习用户习惯
└─────────────────────────────────┘
```

**具体改动**:

1. **`cognee/modules/agent_memory/`** 重写:
   - `WorkingMemory`: 当前对话上下文，自动过期
   - `EpisodicMemory`: 事件记忆，时间衰减
   - `SemanticMemory`: 偏好事实，稳定持久
   - `ProceduralMemory`: 交互模式，渐进学习

2. **记忆升级机制**: Episodic → Semantic 自动转换
   - 当同一 episodic 被检索 ≥3 次 → 升级为 semantic
   - 当 episodic 超过 30 天且未被检索 → 降权

#### 2.3.3 知识冲突检测 (ConflictDetection)

**现状**: 无冲突检测，新旧记忆并存。

**改进方案**: 在 cognify pipeline 中增加冲突检测步骤。

```python
# 修改: cognee/tasks/memify/cognify_session.py
async def detect_conflicts(self, new_events: List[Event]) -> List[Conflict]:
    conflicts = []
    for event in new_events:
        # 搜索与当前事件矛盾的已有知识
        existing = await self.graph.find_contradictions(event)
        if existing:
            conflicts.append(Conflict(new=event, old=existing))
    return conflicts

async def resolve_conflicts(self, conflicts: List[Conflict]):
    for conflict in conflicts:
        # LLM 判断哪个更准确
        resolution = await self.llm_resolve(conflict)
        if resolution.winner == "new":
            await self.graph.update_event(conflict.old, superseded_by=conflict.new)
```

#### 2.3.4 中文优化 (ChineseOptimization)

**现状**: 关键词提取用 `[\u4e00-\u9fff]+` 正则，整句匹配。

**改进方案**:

1. **分词**: 集成 jieba 或 pkuseg
2. **Embedding**: 使用 BGE-large-zh (已配置 SiliconFlow)
3. **实体抽取**: 在 cognify 的 LLM prompt 中增加中文实体类型指导
4. **停用词**: 完善中文停用词表

### 2.4 产品体验提升

#### 2.4.1 前端交互增强

- 情感状态可视化: 在图谱节点上显示情感色彩
- 记忆时间轴: 按时间展示记忆流
- 画像卡片: 展示用户画像摘要

#### 2.4.2 成长体系

- 记忆里程碑: "已记住你100个偏好"
- 陪伴天数计数器
- 情感理解准确率反馈

---

## 三、优先级排序与实施路线

### Phase 1 (M1, 2周) — 基础能力补全

| 任务 | 改动位置 | 预期效果 |
|------|---------|---------|
| 时间感知搜索 | 修改 Cognee search + 新增 time_decay | 搜索结果按时间相关性排序 |
| 中文分词优化 | 修改 memory_engine._extract_keywords | 搜索召回率提升 30%+ |
| 知识冲突检测 | 修改 cognify_session + 新增 conflict resolver | 避免矛盾记忆 |
| Embedding 配置 | 已完成 (SiliconFlow + BGE-large-zh) | 中文向量化质量提升 |

### Phase 2 (M2, 2周) — 个性化能力

| 任务 | 改动位置 | 预期效果 |
|------|---------|---------|
| 用户画像系统 | 新增 modules/users/profile_builder | 自动构建用户画像 |
| 分层记忆 | 重写 modules/agent_memory | 工作记忆/事件/语义/程序四层 |
| 情感分析 | 新增 modules/emotion | 情感识别 ≥85% |
| 记忆升级机制 | 修改 agent_memory | Episodic→Semantic 自动转换 |

### Phase 3 (M3, 2周) — 主动交互能力

| 任务 | 改动位置 | 预期效果 |
|------|---------|---------|
| 主动关怀调度 | 新增 companion/scheduler | 场景化主动交互 |
| 情感响应策略 | 新增 emotion/response_strategy | 根据情绪调整交互方式 |
| 前端画像展示 | 修改 frontend | 用户画像可视化 |
| LongMemEval 集成 | 修改 eval/benchmark | 5维能力量化评估 |

---

## 四、对 Cognee 源码的具体改动清单

### 4.1 必须改的 (Phase 1)

1. **`cognee/infrastructure/databases/vector/embeddings/config.py`**
   - 默认 embedding_model 改为支持中文的模型
   - 默认 dimensions 改为 1024

2. **`cognee/modules/search/methods/search.py`**
   - 增加 TEMPORAL 搜索类型
   - 搜索结果增加时间衰减排序

3. **`cognee/tasks/memify/cognify_session.py`**
   - 增加冲突检测步骤
   - 激活时间图构建逻辑

4. **`cognee/modules/agent_memory/`**
   - 重写为真正的分层记忆

### 4.2 建议改的 (Phase 2-3)

5. **新增 `cognee/modules/emotion/`** — 情感分析模块
6. **新增 `cognee/modules/users/profile_builder.py`** — 用户画像
7. **修改 `cognee/modules/engine/models/Event.py`** — 增加 emotion 字段
8. **新增 `cognee/tasks/emotion/analyze_emotion.py`** — 情感分析 pipeline task

---

## 五、预期效果评估

| 指标 | 当前基线 | Phase 1 后 | Phase 2 后 | Phase 3 后 |
|------|---------|-----------|-----------|-----------|
| 搜索召回率 | ~40% | ~70% | ~80% | ~85% |
| 情感识别准确率 | 0% | 0% | ~85% | ~90% |
| 知识冲突率 | ~15% | ~3% | ~1% | <1% |
| 主动交互准确率 | 0% | 0% | 0% | ~70% |
| LongMemEval 综合分 | ~0.3 | ~0.6 | ~0.75 | ~0.85 |
