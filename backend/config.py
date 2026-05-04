import os
from dotenv import load_dotenv

load_dotenv()

_raw_model = os.getenv("LLM_MODEL", "your-model-endpoint-id")


class Config:
    LLM_PROVIDER = os.getenv("LLM_PROVIDER", "openai")
    OPENAI_API_KEY = os.getenv("OPENAI_API_KEY", "")
    OPENAI_BASE_URL = os.getenv("OPENAI_BASE_URL", "https://ark-cn-beijing.bytedance.net/api/v3")
    LLM_MODEL = _raw_model
    COGNEE_LLM_MODEL = f"openai/{_raw_model}"

    EMBEDDING_PROVIDER = os.getenv("EMBEDDING_PROVIDER", "openai_compatible")
    EMBEDDING_MODEL = os.getenv("EMBEDDING_MODEL", "Pro/BAAI/bge-m3")
    EMBEDDING_ENDPOINT = os.getenv("EMBEDDING_ENDPOINT", "https://api.siliconflow.cn/v1")
    EMBEDDING_API_KEY = os.getenv("EMBEDDING_API_KEY", "")
    EMBEDDING_DIMENSIONS = int(os.getenv("EMBEDDING_DIMENSIONS", "1024"))

    RERANKER_MODEL = os.getenv("RERANKER_MODEL", "BAAI/bge-reranker-v2-m3")
    RERANKER_ENDPOINT = os.getenv("RERANKER_ENDPOINT", "https://api.siliconflow.cn/v1")
    RERANKER_API_KEY = os.getenv("RERANKER_API_KEY", "")

    DATA_DIR = os.path.abspath(os.getenv("DATA_DIR", os.path.join(os.path.dirname(__file__), "..", "data")))
    SQLITE_PATH = os.path.join(DATA_DIR, "memory.db")

    COGNEE_DATA_DIR = os.path.join(DATA_DIR, "cognee_data")
    COGNEE_SYSTEM_DIR = os.path.join(DATA_DIR, "cognee_system")

    MAX_MEMORIES_PER_USER = int(os.getenv("MAX_MEMORIES_PER_USER", "200"))
    MAX_CONTEXT_TOKENS = int(os.getenv("MAX_CONTEXT_TOKENS", "16000"))
    MIN_RECENT_MESSAGES = int(os.getenv("MIN_RECENT_MESSAGES", "10"))

    EXTRACTION_MIN_TURNS = int(os.getenv("EXTRACTION_MIN_TURNS", "4"))
    EXTRACTION_MAX_TURNS = int(os.getenv("EXTRACTION_MAX_TURNS", "12"))

    BM25_K1 = float(os.getenv("BM25_K1", "1.5"))
    BM25_B = float(os.getenv("BM25_B", "0.75"))
    RRF_K = int(os.getenv("RRF_K", "60"))
    VAF_ALPHA = float(os.getenv("VAF_ALPHA", "0.7"))
    VAF_SATURATION_K = float(os.getenv("VAF_SATURATION_K", "50"))

    DEFAULT_FORGETTING_MODE = os.getenv("DEFAULT_FORGETTING_MODE", "exp_add")
    PROFILE_MAX_ITEMS = int(os.getenv("PROFILE_MAX_ITEMS", "30"))
    SKILL_MIN_QUALITY_SCORE = float(os.getenv("SKILL_MIN_QUALITY_SCORE", "0.7"))

    MEMORY_CHAR_LIMIT = int(os.getenv("MEMORY_CHAR_LIMIT", "2200"))

    SANDBOX_ENABLED = os.getenv("SANDBOX_ENABLED", "false").lower() == "true"
    SANDBOX_ENDPOINT = os.getenv("SANDBOX_ENDPOINT", "http://localhost:8080")
    SANDBOX_TIMEOUT = int(os.getenv("SANDBOX_TIMEOUT", "30"))
    SANDBOX_MAX_CODE_LENGTH = int(os.getenv("SANDBOX_MAX_CODE_LENGTH", "10000"))
    SANDBOX_ALLOWED_LANGUAGES = os.getenv(
        "SANDBOX_ALLOWED_LANGUAGES", "python,bash,javascript"
    ).split(",")

    HOST = os.getenv("HOST", "0.0.0.0")
    PORT = int(os.getenv("PORT", "8000"))

    def __init__(self):
        os.environ.setdefault("DATA_ROOT_DIRECTORY", self.COGNEE_DATA_DIR)
        os.environ.setdefault("SYSTEM_ROOT_DIRECTORY", self.COGNEE_SYSTEM_DIR)
        os.environ.setdefault("COGNEE_SKIP_CONNECTION_TEST", "true")

        if self.EMBEDDING_PROVIDER:
            os.environ.setdefault("COGNEE_EMBEDDING_PROVIDER", self.EMBEDDING_PROVIDER)
        if self.EMBEDDING_MODEL:
            os.environ.setdefault("COGNEE_EMBEDDING_MODEL", self.EMBEDDING_MODEL)
        if self.EMBEDDING_ENDPOINT:
            os.environ.setdefault("COGNEE_EMBEDDING_ENDPOINT", self.EMBEDDING_ENDPOINT)
        if self.EMBEDDING_API_KEY:
            os.environ.setdefault("COGNEE_EMBEDDING_API_KEY", self.EMBEDDING_API_KEY)
        if self.EMBEDDING_DIMENSIONS:
            os.environ.setdefault("COGNEE_EMBEDDING_DIMENSIONS", str(self.EMBEDDING_DIMENSIONS))


config = Config()
