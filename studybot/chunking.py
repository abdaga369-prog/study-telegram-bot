import re


def _hard_split(text: str, max_chars: int) -> list[str]:
    parts = []
    while len(text) > max_chars:
        cut = text.rfind(" ", 0, max_chars)
        if cut < max_chars // 2:
            cut = max_chars
        parts.append(text[:cut].strip())
        text = text[cut:].strip()
    if text:
        parts.append(text)
    return parts


def split_text(text: str, max_chars: int = 1400, overlap: int = 180) -> list[str]:
    """Split text into chunks on paragraph/sentence boundaries where possible."""
    text = re.sub(r"\n{3,}", "\n\n", text.strip())
    if not text:
        return []

    units: list[str] = []
    for para in text.split("\n\n"):
        para = para.strip()
        if not para:
            continue
        if len(para) <= max_chars:
            units.append(para)
        else:
            sentences = re.split(r"(?<=[.!؟?؛])\s+", para)
            for sentence in sentences:
                if len(sentence) <= max_chars:
                    if sentence.strip():
                        units.append(sentence.strip())
                else:
                    units.extend(_hard_split(sentence, max_chars))

    chunks: list[str] = []
    current = ""
    for unit in units:
        if not current:
            current = unit
        elif len(current) + 2 + len(unit) <= max_chars:
            current = current + "\n\n" + unit
        else:
            chunks.append(current)
            tail = current[-overlap:] if overlap else ""
            current = (tail + "\n\n" + unit).strip() if tail else unit
            if len(current) > max_chars:
                pieces = _hard_split(current, max_chars)
                chunks.extend(pieces[:-1])
                current = pieces[-1]
    if current:
        chunks.append(current)
    return [c for c in chunks if c.strip()]


def chunk_sections(sections: list[tuple[int | None, str]]) -> list[tuple[int | None, str]]:
    """sections: list of (page_number_or_None, text). Returns (page, chunk) pairs."""
    out: list[tuple[int | None, str]] = []
    for page, text in sections:
        for chunk in split_text(text):
            out.append((page, chunk))
    return out
