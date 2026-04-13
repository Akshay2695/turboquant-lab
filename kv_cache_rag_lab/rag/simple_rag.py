import math
import os
import re
from dataclasses import dataclass
from collections import Counter


_WORD_RE = re.compile(r"[A-Za-z0-9_]+")


def _tokenize(text: str) -> list[str]:
    return [w.lower() for w in _WORD_RE.findall(text)]


def load_text_files(folder: str) -> list[tuple[str, str]]:
    items: list[tuple[str, str]] = []
    for root, _, files in os.walk(folder):
        for f in files:
            if f.lower().endswith(".txt"):
                path = os.path.join(root, f)
                with open(path, "r", encoding="utf-8", errors="ignore") as fh:
                    items.append((path, fh.read()))
    return items


def _chunk(text: str, *, max_chars: int = 1200, overlap: int = 200) -> list[str]:
    chunks: list[str] = []
    i = 0
    while i < len(text):
        j = min(len(text), i + max_chars)
        chunks.append(text[i:j])
        if j == len(text):
            break
        i = max(0, j - overlap)
    return chunks


@dataclass
class RagIndex:
    chunks: list[str]
    sources: list[str]
    doc_freq: dict[str, int]
    idf: dict[str, float]
    chunk_tf: list[Counter]
    chunk_norm: list[float]


def build_index(files: list[tuple[str, str]]) -> RagIndex:
    chunks: list[str] = []
    sources: list[str] = []

    for path, text in files:
        for c in _chunk(text):
            chunks.append(c)
            sources.append(path)

    chunk_tf: list[Counter] = []
    doc_freq: dict[str, int] = {}

    for c in chunks:
        tf = Counter(_tokenize(c))
        chunk_tf.append(tf)
        for term in tf.keys():
            doc_freq[term] = doc_freq.get(term, 0) + 1

    N = max(len(chunks), 1)
    idf = {t: math.log((N + 1) / (df + 1)) + 1.0 for t, df in doc_freq.items()}

    chunk_norm: list[float] = []
    for tf in chunk_tf:
        s = 0.0
        for t, c in tf.items():
            w = (1.0 + math.log(c)) * idf.get(t, 0.0)
            s += w * w
        chunk_norm.append(math.sqrt(s) + 1e-8)

    return RagIndex(
        chunks=chunks,
        sources=sources,
        doc_freq=doc_freq,
        idf=idf,
        chunk_tf=chunk_tf,
        chunk_norm=chunk_norm,
    )


def retrieve(index: RagIndex, query: str, *, k: int = 4) -> list[tuple[float, str, str]]:
    q_tf = Counter(_tokenize(query))
    q_w: dict[str, float] = {}
    q_norm = 0.0
    for t, c in q_tf.items():
        w = (1.0 + math.log(c)) * index.idf.get(t, 0.0)
        q_w[t] = w
        q_norm += w * w
    q_norm = math.sqrt(q_norm) + 1e-8

    scored: list[tuple[float, int]] = []
    for i, tf in enumerate(index.chunk_tf):
        dot = 0.0
        for t, qw in q_w.items():
            if t in tf:
                dw = (1.0 + math.log(tf[t])) * index.idf.get(t, 0.0)
                dot += qw * dw
        score = dot / (q_norm * index.chunk_norm[i])
        scored.append((score, i))

    scored.sort(reverse=True, key=lambda x: x[0])
    out: list[tuple[float, str, str]] = []
    for score, i in scored[:k]:
        out.append((score, index.sources[i], index.chunks[i]))
    return out
