import math
import re
from collections import Counter, defaultdict

_DIACRITICS = re.compile(r"[\u064b-\u0652\u0640]")
_TOKEN = re.compile(r"[^\W_]+", re.UNICODE)

STOPWORDS = {
    "في", "من", "إلى", "الى", "على", "عن", "أن", "ان", "إن", "ما", "لا", "هو", "هي",
    "هذا", "هذه", "ذلك", "التي", "الذي", "مع", "أو", "او", "ثم", "قد", "لقد", "كان",
    "يكون", "بين", "عند", "لدى", "غير", "كل", "أي", "اي", "بعد", "قبل", "حتى", "إذا",
    "the", "a", "an", "is", "are", "of", "to", "in", "and", "or", "for", "with",
    "on", "at", "by", "this", "that", "it", "as", "be", "was", "were",
}


def normalize(text: str) -> str:
    text = _DIACRITICS.sub("", text.lower())
    text = text.replace("إ", "ا").replace("أ", "ا").replace("آ", "ا")
    text = text.replace("ى", "ي").replace("ة", "ه").replace("ؤ", "و").replace("ئ", "ي")
    return text


def tokens(text: str) -> list[str]:
    return [t for t in _TOKEN.findall(normalize(text)) if len(t) > 1 and t not in STOPWORDS]


def retrieve(chunks: list[dict], query: str, k: int = 8) -> list[dict]:
    """Keyword retrieval (TF-IDF style) over the selected files' chunks."""
    q_tokens = tokens(query)
    if not q_tokens or not chunks:
        return chunks[:k]

    chunk_tokens = [tokens(c["text"]) for c in chunks]
    doc_freq: Counter = Counter()
    for toks in chunk_tokens:
        doc_freq.update(set(toks))
    n = len(chunks)

    scored = []
    q_set = set(q_tokens)
    normalized_query = normalize(query).strip()
    for chunk, toks in zip(chunks, chunk_tokens):
        counts = Counter(toks)
        score = 0.0
        for tok in q_set:
            if tok in counts:
                idf = math.log(1 + n / (1 + doc_freq[tok]))
                score += (1 + math.log(counts[tok])) * idf
        if normalized_query and len(normalized_query) > 8 and normalized_query in normalize(chunk["text"]):
            score += 5.0
        scored.append((score, chunk))

    scored.sort(key=lambda pair: pair[0], reverse=True)
    best = [c for score, c in scored[:k] if score > 0]
    return best if best else [c for _, c in scored[:k]]


def sample_coverage(chunks: list[dict], max_n: int) -> list[dict]:
    """Pick chunks spread evenly across every selected file, so a quiz covers
    the whole material instead of only its beginning."""
    if len(chunks) <= max_n:
        return list(chunks)

    by_file: dict[int, list[dict]] = defaultdict(list)
    for chunk in chunks:
        by_file[chunk["file_id"]].append(chunk)

    total = len(chunks)
    picked: list[dict] = []
    for file_chunks in by_file.values():
        share = max(1, round(max_n * len(file_chunks) / total))
        share = min(share, len(file_chunks))
        step = len(file_chunks) / share
        for i in range(share):
            picked.append(file_chunks[int(i * step)])

    if len(picked) > max_n:
        step = len(picked) / max_n
        picked = [picked[int(i * step)] for i in range(max_n)]
    return picked
