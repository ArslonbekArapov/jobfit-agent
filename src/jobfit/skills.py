"""Skill taxonomy and skill extraction.

The taxonomy maps a *canonical* skill name to a category and a list of aliases
(other ways people write the same skill). Extraction is deliberately simple and
explainable: we look for each alias as a whole word/phrase in the text.

Why not a neural NER model? For a portfolio project the rule-based extractor is
fast, free, deterministic and easy to test. Its limits (unknown skills are
missed) are measured in ``eval/evaluate.py`` and listed in the README.
"""

from __future__ import annotations

import re
from functools import lru_cache

# canonical name -> (category, aliases)
SKILL_TAXONOMY: dict[str, tuple[str, list[str]]] = {
    # Programming languages
    "python": ("language", ["python", "python3"]),
    "java": ("language", ["java"]),
    "javascript": ("language", ["javascript", "js", "ecmascript"]),
    "typescript": ("language", ["typescript", "ts"]),
    "c++": ("language", ["c++", "cpp"]),
    "c#": ("language", ["c#", "csharp"]),
    "go": ("language", ["golang", "go lang"]),
    "rust": ("language", ["rust"]),
    "kotlin": ("language", ["kotlin"]),
    "swift": ("language", ["swift"]),
    "sql": ("language", ["sql", "postgresql", "postgres", "mysql", "sqlite", "t-sql"]),
    "r": ("language", ["r language", "r programming", "rstudio"]),
    "bash": ("language", ["bash", "shell scripting", "shell script"]),
    # ML / DL frameworks
    "pytorch": ("ml_framework", ["pytorch", "torch"]),
    "tensorflow": ("ml_framework", ["tensorflow", "tf2", "keras"]),
    "scikit-learn": ("ml_framework", ["scikit-learn", "sklearn", "scikit learn"]),
    "xgboost": ("ml_framework", ["xgboost", "lightgbm", "catboost", "gradient boosting"]),
    "hugging face": ("ml_framework", ["hugging face", "huggingface", "transformers library", "hf transformers"]),
    "jax": ("ml_framework", ["jax"]),
    "opencv": ("ml_framework", ["opencv", "cv2"]),
    "onnx": ("ml_framework", ["onnx", "onnx runtime", "tensorrt"]),
    # ML concepts
    "machine learning": ("ml_concept", ["machine learning", "ml models", "ml model"]),
    "deep learning": ("ml_concept", ["deep learning", "neural networks", "neural network"]),
    "nlp": (
        "ml_concept",
        [
            "nlp",
            "natural language processing",
            "text classification",
            "text classifier",
            "named entity recognition",
            "ner",
        ],
    ),
    "computer vision": (
        "ml_concept",
        ["computer vision", "image classification", "object detection", "image segmentation"],
    ),
    "llm": (
        "ml_concept",
        ["llm", "llms", "large language model", "large language models", "gpt", "claude api", "openai api"],
    ),
    "rag": ("ml_concept", ["rag", "retrieval-augmented generation", "retrieval augmented generation"]),
    "ai agents": ("ml_concept", ["ai agents", "ai agent", "llm agents", "agentic", "tool use", "function calling"]),
    "prompt engineering": ("ml_concept", ["prompt engineering", "prompting"]),
    "fine-tuning": ("ml_concept", ["fine-tuning", "fine tuning", "finetuning", "lora", "peft"]),
    "embeddings": ("ml_concept", ["embeddings", "embedding models", "sentence-transformers", "sentence transformers"]),
    "vector databases": (
        "ml_concept",
        [
            "vector database",
            "vector databases",
            "faiss",
            "pinecone",
            "chroma",
            "chromadb",
            "qdrant",
            "weaviate",
            "pgvector",
        ],
    ),
    "transformers": ("ml_concept", ["transformer models", "transformer architecture", "bert", "attention mechanism"]),
    "statistics": (
        "ml_concept",
        ["statistics", "statistical analysis", "hypothesis testing", "a/b testing", "ab testing"],
    ),
    "recommender systems": ("ml_concept", ["recommender systems", "recommendation systems", "recommender system"]),
    "time series": ("ml_concept", ["time series", "forecasting"]),
    "reinforcement learning": ("ml_concept", ["reinforcement learning"]),
    "model evaluation": (
        "ml_concept",
        ["model evaluation", "evaluation metrics", "cross-validation", "cross validation"],
    ),
    # Data
    "pandas": ("data", ["pandas"]),
    "numpy": ("data", ["numpy"]),
    "spark": ("data", ["spark", "pyspark", "apache spark"]),
    "airflow": ("data", ["airflow", "apache airflow"]),
    "dbt": ("data", ["dbt"]),
    "data visualization": ("data", ["data visualization", "matplotlib", "seaborn", "plotly"]),
    "tableau": ("data", ["tableau", "power bi", "looker"]),
    "excel": ("data", ["excel", "spreadsheets"]),
    "etl": ("data", ["etl", "data pipelines", "data pipeline", "elt"]),
    "data warehousing": ("data", ["data warehouse", "data warehousing", "snowflake", "bigquery", "redshift"]),
    # MLOps / infra
    "docker": ("mlops", ["docker", "dockerfile", "containers", "containerization"]),
    "kubernetes": ("mlops", ["kubernetes", "k8s", "helm"]),
    "mlflow": ("mlops", ["mlflow"]),
    "ci/cd": ("mlops", ["ci/cd", "github actions", "gitlab ci", "jenkins", "continuous integration"]),
    "aws": ("cloud", ["aws", "amazon web services", "sagemaker", "ec2", "s3", "lambda"]),
    "gcp": ("cloud", ["gcp", "google cloud", "vertex ai"]),
    "azure": ("cloud", ["azure"]),
    "terraform": ("mlops", ["terraform", "infrastructure as code"]),
    "linux": ("mlops", ["linux", "unix"]),
    "monitoring": ("mlops", ["monitoring", "prometheus", "grafana", "observability"]),
    "model deployment": (
        "mlops",
        ["model deployment", "model serving", "deploying models", "deploy models", "inference service"],
    ),
    # Backend / web
    "fastapi": ("backend", ["fastapi"]),
    "flask": ("backend", ["flask"]),
    "django": ("backend", ["django"]),
    "spring": ("backend", ["spring", "spring boot"]),
    "node.js": ("backend", ["node.js", "nodejs", "node", "express.js", "express"]),
    "rest api": ("backend", ["rest api", "rest apis", "restful", "rest"]),
    "graphql": ("backend", ["graphql"]),
    "microservices": ("backend", ["microservices", "microservice"]),
    "redis": ("backend", ["redis"]),
    "kafka": ("backend", ["kafka", "rabbitmq", "message queues"]),
    "mongodb": ("backend", ["mongodb", "nosql", "dynamodb"]),
    # Frontend / mobile
    "react": ("frontend", ["react", "react.js", "reactjs", "next.js", "nextjs"]),
    "vue": ("frontend", ["vue", "vue.js", "nuxt"]),
    "angular": ("frontend", ["angular"]),
    "html/css": ("frontend", ["html", "css", "tailwind", "sass"]),
    "ios": ("mobile", ["ios", "swiftui", "uikit", "xcode"]),
    "android": ("mobile", ["android", "jetpack compose"]),
    "flutter": ("mobile", ["flutter", "dart"]),
    "react native": ("mobile", ["react native"]),
    # Engineering practice
    "git": ("practice", ["git", "github", "gitlab", "version control"]),
    "testing": (
        "practice",
        ["unit testing", "unit tests", "pytest", "junit", "jest", "test-driven", "tdd", "automated testing"],
    ),
    "agile": ("practice", ["agile", "scrum", "kanban"]),
    "system design": ("practice", ["system design", "distributed systems", "scalability"]),
    "communication": (
        "soft",
        ["communication skills", "written communication", "english communication", "fluent english"],
    ),
}

# Skills that are close substitutes. A candidate with one gets partial credit
# for the other (e.g. a PyTorch user can learn TensorFlow quickly).
RELATED_GROUPS: list[set[str]] = [
    {"pytorch", "tensorflow", "jax"},
    {"aws", "gcp", "azure"},
    {"fastapi", "flask", "django"},
    {"react", "vue", "angular"},
    {"java", "kotlin", "c#"},
    {"spark", "airflow", "etl", "dbt"},
    {"tableau", "data visualization"},
    {"ios", "android", "flutter", "react native"},
    {"kubernetes", "docker"},
    {"vector databases", "embeddings", "rag"},
    {"llm", "transformers", "hugging face"},
    {"mongodb", "redis"},
]

# Using one skill shows you have used another (FastAPI services *are* REST APIs).
IMPLIES: dict[str, set[str]] = {
    "fastapi": {"rest api", "python"},
    "flask": {"rest api", "python"},
    "django": {"rest api", "python"},
    "spring": {"rest api", "java"},
    "pytorch": {"deep learning", "python"},
    "tensorflow": {"deep learning"},
    "rag": {"llm"},
    "fine-tuning": {"machine learning"},
    "scikit-learn": {"machine learning", "python"},
    "kubernetes": {"docker"},
}

# Order used when we list a candidate's strengths: core technical skills first.
CATEGORY_PRIORITY = [
    "ml_concept",
    "ml_framework",
    "language",
    "mlops",
    "backend",
    "data",
    "cloud",
    "frontend",
    "mobile",
    "practice",
    "soft",
    "other",
]

_RELATED_INDEX: dict[str, set[str]] = {}
for _group in RELATED_GROUPS:
    for _skill in _group:
        _RELATED_INDEX.setdefault(_skill, set()).update(_group - {_skill})


def related_skills(skill: str) -> set[str]:
    """Return skills that are close substitutes for ``skill``."""
    return _RELATED_INDEX.get(skill, set())


def skill_category(skill: str) -> str:
    return SKILL_TAXONOMY.get(skill, ("other", []))[0]


@lru_cache(maxsize=1)
def _compiled_patterns() -> list[tuple[str, re.Pattern[str]]]:
    """Compile one regex per canonical skill (all aliases OR-ed together).

    We cannot use ``\\b`` for aliases such as ``c++`` or ``.net`` because ``+``
    is not a word character, so we use explicit look-arounds instead: the
    alias must not be preceded or followed by a letter/digit.
    """
    patterns = []
    for canonical, (_, aliases) in SKILL_TAXONOMY.items():
        alts = sorted({a.lower() for a in aliases}, key=len, reverse=True)
        body = "|".join(re.escape(a) for a in alts)
        pattern = re.compile(rf"(?<![a-z0-9])(?:{body})(?![a-z0-9+#])")
        patterns.append((canonical, pattern))
    return patterns


# Short aliases that are also ordinary English words; we only trust them when
# written with their usual capitalisation in the original text.
_CASE_SENSITIVE_ALIASES = {
    "go": "Go",
    "rest": "REST",
    "ts": "TS",
    "r": "R",
    "node": "Node",
    "express": "Express",
    "spring": "Spring",
    "swift": "Swift",
    "rust": "Rust",
    "agile": "Agile",
    "s3": "S3",
    "lambda": "Lambda",
    "ner": "NER",
    "monitoring": None,
}


def extract_skills(text: str) -> set[str]:
    """Extract canonical skill names mentioned in ``text``.

    >>> sorted(extract_skills("We use Docker, C++ and SQL; the rest is up to you."))
    ['c++', 'docker', 'sql']
    """
    if not text:
        return set()
    lowered = text.lower()
    found: set[str] = set()
    for canonical, pattern in _compiled_patterns():
        for match in pattern.finditer(lowered):
            alias = match.group(0)
            if alias in _CASE_SENSITIVE_ALIASES:
                original = text[match.start() : match.end()]
                wanted = _CASE_SENSITIVE_ALIASES[alias]
                # "monitoring" on its own is too generic to count as a skill.
                if wanted is None or original != wanted:
                    continue
            found.add(canonical)
            break
    for skill in list(found):
        found |= IMPLIES.get(skill, set())
    return found


def priority(skill: str) -> int:
    """Lower is more important when listing strengths."""
    return CATEGORY_PRIORITY.index(skill_category(skill))
