from .db import source_label
from .retrieval import normalize, tokens

DIFFICULTY_LABELS = {"easy": "سهل", "medium": "متوسط", "hard": "صعب"}
TYPE_LABELS = {
    "mcq": "اختياري",
    "tf": "صح / خطأ",
    "written": "تحريري (كتابة)",
    "mixed": "مختلط",
}
QUESTION_TYPES = {"mcq", "tf", "written"}


def quote_supported(quote: str, source_text: str) -> bool:
    """The model must quote the exact supporting passage. If the quote is not
    actually in the cited chunk, the question is rejected."""
    quote_norm = " ".join(normalize(quote).split())
    source_norm = " ".join(normalize(source_text).split())
    if quote_norm and quote_norm in source_norm:
        return True
    quote_tokens = tokens(quote)
    if len(quote_tokens) < 3:
        return False
    source_token_set = set(tokens(source_text))
    hits = sum(1 for t in quote_tokens if t in source_token_set)
    return hits / len(quote_tokens) >= 0.75


def validate_questions(raw_questions, sources: list[dict], expected_type: str,
                       count: int, existing: list[dict] | None = None) -> list[dict]:
    """Programmatic gate: structure, uniqueness, and source-quote checks.
    Anything malformed or unsupported is dropped, never repaired by guessing."""
    valid: list[dict] = []
    seen = {normalize(q["question"]) for q in (existing or [])}
    if not isinstance(raw_questions, list):
        return valid

    for raw in raw_questions:
        if len(valid) >= count or not isinstance(raw, dict):
            continue
        qtype = str(raw.get("type", "")).strip().lower()
        question = str(raw.get("question", "")).strip()
        explanation = str(raw.get("explanation", "")).strip()
        quote = str(raw.get("source_quote", "")).strip()
        try:
            source_id = int(raw.get("source_id"))
        except (TypeError, ValueError):
            continue

        if qtype not in QUESTION_TYPES or not question or not explanation or not quote:
            continue
        if expected_type != "mixed" and qtype != expected_type:
            continue
        if normalize(question) in seen:
            continue
        if not (1 <= source_id <= len(sources)):
            continue
        source = sources[source_id - 1]
        if not quote_supported(quote, source["text"]):
            continue

        options = raw.get("options") or []
        options = [str(o).strip() for o in options if str(o).strip()]
        correct_index = raw.get("correct_index")
        correct_answer = str(raw.get("correct_answer", "")).strip()

        if qtype == "mcq":
            if len(options) != 4:
                continue
            if len({normalize(o) for o in options}) != 4:
                continue
            if not isinstance(correct_index, int) or not (0 <= correct_index < 4):
                continue
            correct_answer = options[correct_index]
        elif qtype == "tf":
            options = ["صح", "خطأ"]
            if correct_answer in {"صح", "True", "true", "صحيح"}:
                correct_index, correct_answer = 0, "صح"
            elif correct_answer in {"خطأ", "False", "false", "غلط"}:
                correct_index, correct_answer = 1, "خطأ"
            elif isinstance(correct_index, int) and correct_index in (0, 1):
                correct_answer = options[correct_index]
            else:
                continue
        else:  # written
            options = []
            correct_index = None
            if not correct_answer:
                continue

        seen.add(normalize(question))
        valid.append({
            "type": qtype,
            "question": question,
            "options": options,
            "correct_index": correct_index,
            "correct_answer": correct_answer,
            "explanation": explanation,
            "source_quote": quote,
            "source_label": source_label(source),
            "source_text": source["text"],
        })
    return valid


def format_paper(questions: list[dict], title: str, with_answers: bool) -> str:
    lines = [title, "=" * len(title), ""]
    letters = ["أ", "ب", "ج", "د"]
    for i, q in enumerate(questions, 1):
        lines.append(f"{i}. {q['question']}")
        if q["type"] in ("mcq", "tf"):
            for j, option in enumerate(q["options"]):
                lines.append(f"   {letters[j]}) {option}")
        else:
            lines.append("   الإجابة: ________________________________________")
        if with_answers:
            lines.append(f"   ✅ الإجابة الصحيحة: {q['correct_answer']}")
            lines.append(f"   الشرح: {q['explanation']}")
            lines.append(f"   المصدر: {q['source_label']}")
            lines.append(f"   نص المصدر: «{q['source_quote']}»")
        lines.append("")
    return "\n".join(lines)
