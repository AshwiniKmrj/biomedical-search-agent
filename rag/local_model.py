"""The embedding model loaded in this process: embeddings and the topics read from them."""

import csv

import numpy as np
import numpy.typing as npt

from rag.config import Settings

Vector = npt.NDArray[np.float32]


def with_title(title: str, abstract: str) -> str:
    """The text that gets embedded for a paper: the title in front of the abstract."""
    return f"{title}. {abstract}"


def load_topic_labels(path: str) -> dict[int, str]:
    """Read the topic file: which embedding dimension stands for which topic name."""
    with open(path, encoding="utf-8", newline="") as f:
        reader = csv.DictReader(f)
        if "metalabel" not in (reader.fieldnames or []):
            raise ValueError(f"{path}: no metalabel column (found {reader.fieldnames})")
        return {int(row["dimension"]): row["metalabel"].strip() for row in reader}


def load_topic_shorts(path: str) -> dict[int, str]:
    """Read the topic file's one-sentence descriptions by dimension (empty if the file has no short column)."""
    with open(path, encoding="utf-8", newline="") as f:
        return {int(row["dimension"]): (row.get("short") or "").strip() for row in csv.DictReader(f)}


class LocalModel:
    def __init__(self, settings: Settings) -> None:
        # Imported here, not at the top: it takes about a minute, and code that only needs topic_levels skips it.
        from sentence_transformers import SentenceTransformer

        self.settings = settings
        revision = settings.model_code_revision  # optional
        self.model = SentenceTransformer(
            settings.model_path,
            trust_remote_code=bool(revision),
            device="cpu",
            model_kwargs={"code_revision": revision} if revision else None,
        )
        self.labels = load_topic_labels(settings.topics_path)

    def embed_texts(self, texts: list[str], batch_size: int = 8) -> Vector:
        """Embed texts (papers as with_title(...), requests) into an array of shape (len(texts), dim).
        Texts longer than EMBED_MAX_TOKENS are cut."""
        self.model.max_seq_length = self.settings.embed_max_tokens
        return self.model.encode(texts, batch_size=batch_size, convert_to_numpy=True).astype(np.float32)


def topic_levels(vector: Vector, labels: dict[int, str], strong: float, soft: float) -> tuple[list[str], list[str]]:
    """Strong and soft topic names of one embedding, strongest first. A label on several dimensions appears once."""
    kept = sorted(((float(vector[d]), name) for d, name in labels.items() if vector[d] >= soft), reverse=True)
    strong_names = list(dict.fromkeys(n for v, n in kept if v >= strong))  # dict.fromkeys drops repeated names
    soft_names = [n for n in dict.fromkeys(n for v, n in kept if v < strong) if n not in strong_names]
    return strong_names, soft_names
