import re
import hashlib
from typing import List, Dict, Optional


class TextTokenizer:
    STOPWORDS = {
        "the", "and", "for", "that", "this", "with", "from", "are", "was",
        "were", "been", "have", "has", "had", "will", "would", "could",
        "should", "shall", "may", "might", "must", "can", "need",
        "not", "but", "also", "just", "very", "really", "quite",
        "about", "into", "over", "after", "before", "between",
        "under", "above", "through", "during", "without", "within",
        "some", "any", "all", "each", "every", "both", "few",
        "more", "most", "other", "such", "only", "same", "than",
        "too", "then", "there", "here", "when", "where", "which",
        "what", "who", "how", "why", "because", "since", "while",
        "although", "however", "though", "even", "still",
        "going", "being", "doing", "having", "getting", "making",
        "thing", "things", "something", "anything", "nothing",
        "much", "many", "little", "lot", "kind",
        "yeah", "okay", "well", "like", "know", "think", "guess",
        "want", "tell", "said", "say", "let", "got", "get",
        "用户", "说", "我", "的", "了", "在", "是", "有", "和", "也",
        "什么", "怎么", "哪个", "哪里", "多少", "几", "吗", "呢", "啊",
        "他", "她", "它", "这", "那", "很", "都", "还", "就", "要",
        "会", "能", "可以", "喜欢", "最近", "今天", "昨天", "上周",
        "不过", "但是", "因为", "所以", "如果", "已经", "还是", "不是",
        "一个", "一些", "这种", "那种", "比较", "特别", "非常", "可能",
        "觉得", "感觉", "知道", "告诉", "时候", "地方", "东西", "方面",
        "问题", "现在", "然后", "以后", "之前", "起来", "出来", "下来",
        "一下", "一点", "这样", "那样", "自己", "他们", "我们", "你们",
        "没有", "应该", "需要", "必须", "虽然", "而且", "或者",
        "每天", "经常", "一直", "总是", "从来", "正在", "准备",
        "有点", "这些", "那些", "这么", "那么", "怎样",
        "其实", "确实", "真的", "大概", "一定",
    }

    EN_PHRASE_PATTERNS = [
        r'(?:iced|hot|black|green)\s+(?:americano|coffee|tea|latte|mocha|espresso)',
        r'(?:golden\s+retriever|labrador|poodle|husky|corgi|bulldog|beagle|terrier)',
        r'(?:backend|frontend|fullstack|software|senior|junior|lead|principal)\s+(?:developer|engineer|designer)',
        r'(?:project|product|program|engineering|tech)\s+(?:manager|director|lead)',
        r'(?:machine\s+learning|deep\s+learning|natural\s+language|computer\s+vision)',
        r'(?:new\s+york|san\s+francisco|los\s+angeles|hong\s+kong)',
    ]

    @classmethod
    def tokenize(cls, text: str, min_cn_len: int = 2, min_en_len: int = 3,
                 max_results: Optional[int] = None) -> List[str]:
        import jieba
        cn_words = [w for w in jieba.cut(text)
                    if re.match(r'[\u4e00-\u9fff]+', w) and len(w) >= min_cn_len]
        en_words = re.findall(r'[a-zA-Z]{3,}', text)

        en_phrases = []
        for pattern in cls.EN_PHRASE_PATTERNS:
            en_phrases.extend(re.findall(pattern, text, re.IGNORECASE))

        tokens = [w.lower() for w in (cn_words + en_phrases + en_words)
                  if w.lower() not in cls.STOPWORDS and len(w) >= 2]

        seen = set()
        filtered = []
        for w in tokens:
            if w in seen:
                continue
            seen.add(w)
            if len(w) == 2 and not re.match(r'[\u4e00-\u9fff]{2}', w):
                continue
            filtered.append(w)

        if max_results:
            filtered = filtered[:max_results]
        return filtered

    @classmethod
    def tokenize_for_bm25(cls, text: str, is_query: bool = False) -> List[str]:
        import jieba
        min_cn_len = 1 if is_query else 2
        cn_words = [w for w in jieba.cut(text)
                    if re.match(r'[\u4e00-\u9fff]+', w) and len(w) >= min_cn_len]
        en_words = re.findall(r'[a-zA-Z]{3,}', text) if not is_query else re.findall(r'[a-zA-Z]{2,}', text)
        bm25_stopwords = {"用户", "说", "我", "的", "了", "在", "是", "有", "和", "也",
                          "什么", "怎么", "他", "她", "这", "那", "很", "都", "还", "就",
                          "不", "没", "会", "能", "要", "去", "来", "到", "上", "下"}
        return [w.lower() for w in (cn_words + en_words)
                if w.lower() not in bm25_stopwords and len(w) >= min_cn_len]


class EntityNormalizer:
    ENTITY_ALIASES = {
        "iced americano": "iced Americano", "americano": "Americano",
        "iced american": "iced Americano", "coffee": "coffee",
        "iced coffee": "iced coffee", "black coffee": "black coffee",
        "latte": "latte", "cappuccino": "cappuccino", "espresso": "espresso",
        "python": "Python", "go": "Go", "golang": "Go",
        "backend developer": "backend developer", "backend": "backend developer",
        "software engineer": "software engineer", "developer": "developer",
        "golden retriever": "golden retriever", "retriever": "golden retriever",
        "guitar": "guitar", "learning guitar": "guitar",
        "shenzhen": "Shenzhen", "beijing": "Beijing",
        "allergic": "allergy", "seafood": "seafood allergy",
        "shrimp": "shrimp allergy",
        "冰美式": "iced Americano", "美式": "Americano", "美式咖啡": "Americano",
        "冰美式咖啡": "iced Americano", "拿铁": "latte", "卡布": "cappuccino",
        "后端开发": "backend developer", "后端": "backend developer",
        "跑步": "running", "跑5公里": "running", "跑步减肥": "running",
        "吉他": "guitar", "练吉他": "guitar", "学吉他": "guitar",
        "星际穿越": "Interstellar", "科幻电影": "sci-fi movies",
        "小橘": "cat (Xiaoju)", "橘猫": "cat", "猫": "cat",
        "京都": "Kyoto", "日本": "Japan", "日本京都": "Kyoto",
    }

    ENTITY_MERGE_GROUPS = [
        {"iced Americano", "Americano", "iced american", "iced coffee", "coffee", "冰美式咖啡", "冰美式", "美式", "美式咖啡"},
        {"Python", "Go", "backend developer", "backend", "后端开发", "后端"},
        {"running", "跑5公里", "跑步减肥", "运动", "跑步"},
        {"guitar", "练吉他", "学吉他", "吉他"},
        {"Interstellar", "sci-fi movies", "星际穿越", "科幻电影"},
        {"cat (Xiaoju)", "橘猫", "猫", "golden retriever"},
        {"Kyoto", "Japan", "日本京都", "京都", "Shenzhen", "Beijing"},
        {"seafood allergy", "shrimp allergy", "allergic", "seafood", "shrimp"},
    ]

    NOISE_WORDS = {
        "the", "and", "for", "that", "this", "with", "from", "are", "was",
        "were", "been", "have", "has", "had", "will", "would", "could",
        "should", "may", "might", "can", "not", "but", "also", "just",
        "very", "really", "about", "into", "over", "after", "before",
        "some", "any", "all", "each", "every", "both", "few", "more",
        "most", "other", "such", "only", "same", "than", "too", "then",
        "there", "here", "when", "where", "which", "what", "who", "how",
        "why", "because", "while", "though", "even", "still", "going",
        "being", "doing", "having", "getting", "making", "thing", "things",
        "something", "anything", "nothing", "much", "many", "little", "lot",
        "kind", "yeah", "okay", "well", "like", "know", "think", "guess",
        "want", "tell", "said", "say", "let", "got", "get",
        "works", "work", "works as", "works at", "lives", "lives in",
        "named", "called", "has", "owns", "learning", "studying",
        "practicing", "feels", "plans", "going", "intends", "decided",
        "user", "mentioned", "shared", "posted", "said", "told",
        "today", "yesterday", "recently", "every", "always", "never",
        "sometimes", "often", "usually", "already", "still", "yet",
        "able", "trying", "started", "wants", "needs", "keeps",
        "morning", "evening", "night", "day", "week", "month", "year",
        "time", "times", "lot", "bit", "way", "part", "kind",
        "photo", "picture", "image", "video",
    }

    @classmethod
    def normalize(cls, entity: str) -> str:
        return cls.ENTITY_ALIASES.get(entity, cls.ENTITY_ALIASES.get(entity.lower(), entity))

    @classmethod
    def get_canonical_id(cls, entity: str) -> str:
        canonical = cls.normalize(entity)
        for group in cls.ENTITY_MERGE_GROUPS:
            if canonical in group:
                representative = sorted(group)[0]
                return f"entity_{hashlib.md5(representative.encode()).hexdigest()[:8]}"
        return f"entity_{hashlib.md5(canonical.encode()).hexdigest()[:8]}"

    @classmethod
    def are_same_entity(cls, e1: str, e2: str) -> bool:
        if cls.normalize(e1) == cls.normalize(e2):
            return True
        n1, n2 = cls.normalize(e1), cls.normalize(e2)
        for group in cls.ENTITY_MERGE_GROUPS:
            if n1 in group and n2 in group:
                return True
        return False

    @classmethod
    def deduplicate_entities(cls, entities: List[str]) -> List[str]:
        seen_canonical = {}
        result = []
        for e in entities:
            canonical = cls.normalize(e)
            if canonical not in seen_canonical:
                seen_canonical[canonical] = e
                result.append(e)
        return result

    @classmethod
    def is_noisy_entity(cls, entity: str) -> bool:
        e_lower = entity.lower().strip()
        if "=" in e_lower:
            parts = e_lower.split("=", 1)
            if len(parts) == 2 and parts[1].strip():
                return cls.is_noisy_entity(parts[1].strip())
        if e_lower in cls.NOISE_WORDS:
            return True
        if len(e_lower) <= 2:
            return True
        words = e_lower.split()
        if all(w in cls.NOISE_WORDS for w in words):
            return True
        return False

    @classmethod
    def clean_entity(cls, entity: str) -> str:
        e = entity.strip()
        if "=" in e:
            parts = e.split("=", 1)
            if len(parts) == 2 and parts[1].strip():
                return parts[1].strip()
        return e

    @classmethod
    async def llm_normalize_entities(
        cls, entities: List[str], client=None, model: str = ""
    ) -> Dict[str, str]:
        if not client or len(entities) <= 1:
            return {}

        filtered = [e for e in entities if not cls.is_noisy_entity(e)]
        if len(filtered) <= 1:
            return {}

        try:
            entity_list = "\n".join(f"{i+1}. {e}" for i, e in enumerate(filtered))
            resp = client.chat.completions.create(
                model=model,
                messages=[
                    {"role": "system", "content": (
                        "You are an entity normalization assistant. Given a list of entities extracted from user memories, "
                        "identify entities that refer to the SAME real-world concept and merge them.\n\n"
                        "Merge rules:\n"
                        "- Merge different descriptions of the same thing: 'backend developer' + 'works as a backend developer' → 'backend developer'\n"
                        "- Merge partial and full descriptions: 'iced Americano' + 'sugar-free iced Americano' + 'unsweetened iced Americano' → 'iced Americano (no sugar)'\n"
                        "- Merge entity with its attributes: 'cat' + 'orange tabby' + 'Xiaoju' → 'Xiaoju (orange tabby cat)'\n"
                        "- Merge related programming terms about the same role: 'backend developer' + 'Python backend development' + 'Go server-side programming' → 'backend developer (Python/Go)'\n"
                        "- Do NOT merge truly distinct entities: 'guitar' and 'running' are different hobbies\n\n"
                        "Output format: ONLY output merge lines as 'SOURCE -> TARGET', one per line. "
                        "TARGET should be the best consolidated label. "
                        "If no merges needed, output nothing. Do not explain."
                    )},
                    {"role": "user", "content": f"Entities:\n{entity_list}"},
                ],
                max_tokens=400,
                temperature=0,
            )
            text = resp.choices[0].message.content.strip()
            if not text:
                return {}

            filtered_lower_map = {e.lower(): e for e in filtered}
            merge_map = {}
            for line in text.split("\n"):
                line = line.strip()
                if " -> " not in line and " → " not in line:
                    continue
                sep = " -> " if " -> " in line else " → "
                parts = line.split(sep)
                if len(parts) != 2:
                    continue
                source_raw = parts[0].strip()
                target = parts[1].strip()
                source = None
                try:
                    idx = int(source_raw) - 1
                    if 0 <= idx < len(filtered):
                        source = filtered[idx]
                except ValueError:
                    candidate = source_raw.lstrip("0123456789. ")
                    if candidate in filtered:
                        source = candidate
                    elif candidate.lower() in filtered_lower_map:
                        source = filtered_lower_map[candidate.lower()]
                    elif source_raw in filtered:
                        source = source_raw
                    elif source_raw.lower() in filtered_lower_map:
                        source = filtered_lower_map[source_raw.lower()]
                if source and target:
                    merge_map[source] = target
            return merge_map
        except Exception as e:
            print(f"⚠️ LLM entity normalize failed: {e}")
            return {}


class EdgeLabelInferencer:
    PATTERNS = [
        (r'(?:likes|loves|prefers|enjoys|favorite|favourite|喜欢|爱|偏好|最爱)', "likes"),
        (r'(?:dislikes|hates|can\'t stand|讨厌|不喜欢|恨|厌)', "dislikes"),
        (r'(?:works as|job|profession|occupation|工作|职业|上班|公司)', "works_as"),
        (r'(?:lives in|from|hometown|lives|住在|家在|来自)', "lives_in"),
        (r'(?:learning|studying|practicing|学习|学|在学)', "learns"),
        (r'(?:friend|colleague|knows|朋友|同事|认识)', "knows"),
        (r'(?:allergic|cannot eat|allergy|过敏|不能吃|禁忌)', "allergic_to"),
        (r'(?:plans|going to|intends|decided|计划|打算|准备)', "plans_to"),
        (r'(?:has|owns|got|拥有|养了|有只)', "owns"),
        (r'(?:named|called|名字|叫)', "named"),
        (r'(?:moving|relocat|搬|移)', "moving_to"),
        (r'(?:feels?|stress|emotion|心情|感觉|压力)', "feels"),
    ]

    @classmethod
    def infer(cls, content: str, entity: str) -> str:
        content_lower = content.lower()
        for pattern, label in cls.PATTERNS:
            if re.search(pattern, content_lower):
                return label
        return "mentions"
