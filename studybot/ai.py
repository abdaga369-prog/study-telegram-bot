import json
import re

from .db import source_label
from .quiz import DIFFICULTY_LABELS, TYPE_LABELS, validate_questions
from .retrieval import sample_coverage

GROUNDING_RULES = """أنت مساعد دراسة دقيق جدًا يعمل للتدريس. قواعد صارمة لا تُكسر أبدًا:
1. استخدم فقط المعلومات الموجودة في المصادر المرقّمة [S1]، [S2]... المرفقة. ممنوع استخدام أي معرفة خارجية حتى لو كنت متأكدًا منها.
2. إذا كانت المعلومة غير موجودة في المصادر، قل صراحة إنها غير موجودة في الملفات المختارة، ولا تخمّن ولا تكمل من عندك.
3. كل معلومة تذكرها يجب أن تحمل مرجع مصدرها مثل [S2].
4. لا تغيّر الأرقام أو الأسماء أو التعريفات الواردة في المصدر.
5. أجب بلغة السؤال نفسه (عربي أو إنجليزي)، وبأسلوب واضح مناسب للطالب."""

NOT_FOUND = "هذه المعلومة غير موجودة في الملفات المختارة."


def format_sources(chunks: list[dict], start: int = 1, max_chars_each: int = 1600) -> str:
    blocks = []
    for i, chunk in enumerate(chunks):
        blocks.append(
            f"[S{start + i}] ({source_label(chunk)})\n{chunk['text'][:max_chars_each]}"
        )
    return "\n\n---\n\n".join(blocks)


def _parse_json(text: str):
    text = text.strip()
    text = re.sub(r"^```(?:json)?\s*|\s*```$", "", text)
    start = min([i for i in (text.find("{"), text.find("[")) if i != -1], default=-1)
    if start > 0:
        text = text[start:]
    return json.loads(text)


class StudyAI:
    def __init__(self, api_key: str, model: str, base_url: str | None = None):
        from openai import AsyncOpenAI

        self.client = AsyncOpenAI(api_key=api_key, base_url=base_url)
        self.model = model

    async def _chat(self, system: str, user: str, temperature: float = 0.1,
                    json_mode: bool = False) -> str:
        kwargs = {}
        if json_mode:
            kwargs["response_format"] = {"type": "json_object"}
        response = await self.client.chat.completions.create(
            model=self.model,
            temperature=temperature,
            messages=[
                {"role": "system", "content": system},
                {"role": "user", "content": user},
            ],
            **kwargs,
        )
        return response.choices[0].message.content or ""

    async def answer_question(self, question: str, chunks: list[dict]) -> str:
        user = (
            f"المصادر:\n\n{format_sources(chunks)}\n\n"
            f"سؤال الطالب: {question}\n\n"
            f"أجب فقط من المصادر أعلاه مع ذكر مرجع [S#] بعد كل معلومة. "
            f"إذا لم تجد الإجابة في المصادر فقل حرفيًا: {NOT_FOUND}"
        )
        return (await self._chat(GROUNDING_RULES, user, temperature=0.0)).strip()

    async def summarize(self, chunks: list[dict], detailed: bool) -> str:
        """Map-reduce: summarize every part of the selected files (nothing is
        skipped), then combine. Source numbers stay global so citations in
        the final summary still point at the right file/page."""
        batches: list[list[tuple[int, dict]]] = []
        current: list[tuple[int, dict]] = []
        current_chars = 0
        for i, chunk in enumerate(chunks):
            if current and current_chars + len(chunk["text"]) > 14000:
                batches.append(current)
                current, current_chars = [], 0
            current.append((i + 1, chunk))
            current_chars += len(chunk["text"])
        if current:
            batches.append(current)

        style = (
            "ملخص مفصّل: اشرح كل فكرة رئيسية وفرعية، مع التعريفات والأمثلة المهمة كما وردت."
            if detailed else
            "ملخص مختصر ومركّز: الأفكار الرئيسية فقط، بنقاط واضحة."
        )

        partials = []
        for batch in batches:
            sources_text = "\n\n---\n\n".join(
                f"[S{num}] ({source_label(chunk)})\n{chunk['text']}"
                for num, chunk in batch
            )
            user = (
                f"المصادر:\n\n{sources_text}\n\n"
                f"اكتب {style}\n"
                "رتّب الملخص بعناوين ونقاط، وحافظ على مرجع [S#] بعد كل معلومة. "
                "لا تضف أي معلومة من خارج المصادر."
            )
            partials.append((await self._chat(GROUNDING_RULES, user, temperature=0.1)).strip())

        if len(partials) == 1:
            return partials[0]

        joined = "\n\n".join(f"--- جزء {i + 1} ---\n{p}" for i, p in enumerate(partials))
        user = (
            f"هذه ملخصات أجزاء متتالية من نفس المادة:\n\n{joined}\n\n"
            f"ادمجها في ملخص واحد متماسك ومرتّب بعناوين ونقاط ({style}). "
            "حافظ على مراجع [S#] كما هي بعد كل معلومة، واحذف التكرار فقط، "
            "ولا تضف أي معلومة جديدة."
        )
        return (await self._chat(GROUNDING_RULES, user, temperature=0.1)).strip()

    async def _generate_batch(self, sources: list[dict], count: int, difficulty: str,
                              qtype: str, avoid: list[str]) -> list[dict]:
        type_instruction = {
            "mcq": "كل الأسئلة اختياري (mcq) بأربعة خيارات، خيار واحد صحيح فقط والباقي خاطئ بوضوح لكنه معقول.",
            "tf": "كل الأسئلة صح/خطأ (tf). اجعل العبارة واضحة تمامًا، صحيحة كليًا أو خاطئة كليًا، بلا غموض.",
            "written": "كل الأسئلة تحريرية (written) تحتاج كتابة إجابة قصيرة، مع إجابة نموذجية كاملة في correct_answer.",
            "mixed": "أسئلة مختلطة: وزّعها تقريبًا بالتساوي بين اختياري (mcq) وصح/خطأ (tf) وتحريري (written).",
        }[qtype]
        difficulty_instruction = {
            "easy": "مستوى سهل: تذكّر مباشر للتعريفات والحقائق الصريحة في النص.",
            "medium": "مستوى متوسط: فهم وتطبيق وربط بين فكرتين من النص.",
            "hard": "مستوى صعب: تحليل واستنتاج ومقارنة وتمييز بين مفاهيم متشابهة، لكن الإجابة يجب أن تُستنتج من النص وحده.",
        }[difficulty]
        avoid_text = ""
        if avoid:
            avoid_text = "\nأسئلة موجودة مسبقًا، لا تكررها ولا تصغها من جديد:\n" + "\n".join(
                f"- {q}" for q in avoid
            )

        user = f"""المصادر:

{format_sources(sources, max_chars_each=1100)}

أنشئ {count} سؤالًا بالضبط من هذه المصادر فقط.
{type_instruction}
{difficulty_instruction}
وزّع الأسئلة على المصادر المختلفة ولا تركّزها في مصدر واحد.{avoid_text}

قواعد الدقة (إلزامية):
- كل سؤال وإجابته الصحيحة يجب أن يكونا مدعومين مباشرة بنص أحد المصادر.
- source_id هو رقم المصدر الداعم، وsource_quote اقتباس حرفي قصير من ذلك المصدر يثبت الإجابة (انسخه كما هو تمامًا).
- explanation شرح قصير لماذا الإجابة صحيحة، مستندًا إلى المصدر فقط.
- لا تسأل عن شيء غير مذكور في المصادر، ولا تستخدم معرفة خارجية.
- لغة الأسئلة هي لغة المصادر نفسها.

أعد JSON فقط بهذا الشكل:
{{"questions": [{{"type": "mcq|tf|written", "question": "...", "options": ["...", "...", "...", "..."], "correct_index": 0, "correct_answer": "...", "explanation": "...", "source_id": 1, "source_quote": "..."}}]}}
لأسئلة tf اجعل options هي ["صح", "خطأ"]، وللتحريري اجعل options قائمة فارغة وcorrect_index قيمة null."""
        raw = await self._chat(GROUNDING_RULES, user, temperature=0.3, json_mode=True)
        data = _parse_json(raw)
        return data.get("questions", []) if isinstance(data, dict) else []

    async def _verify(self, questions: list[dict]) -> tuple[list[dict], bool]:
        """Second, independent pass: re-check every question against its own
        source. Returns (kept_questions, verification_completed)."""
        if not questions:
            return [], True
        items = []
        for i, q in enumerate(questions):
            items.append(
                f"[{i}] السؤال: {q['question']}\n"
                f"الخيارات: {q['options']}\n"
                f"الإجابة المعلنة صحيحة: {q['correct_answer']}\n"
                f"نص المصدر: {q['source_text'][:1400]}"
            )
        user = (
            "تحقق من كل سؤال بدقة شديدة اعتمادًا على نص مصدره فقط:\n"
            "- supported: هل السؤال وإجابته مدعومان فعلًا بالنص؟\n"
            "- answer_correct: هل الإجابة المعلنة صحيحة فعلًا؟\n"
            "- single_correct: هل يوجد خيار صحيح واحد فقط (لأسئلة الخيارات)؟\n"
            "كن صارمًا: عند أي شك اجعل القيمة false.\n\n"
            + "\n\n---\n\n".join(items)
            + '\n\nأعد JSON فقط: {"results": [{"index": 0, "supported": true, '
              '"answer_correct": true, "single_correct": true}]}'
        )
        try:
            raw = await self._chat(GROUNDING_RULES, user, temperature=0.0, json_mode=True)
            results = _parse_json(raw).get("results", [])
        except Exception:
            return questions, False

        verdicts = {r.get("index"): r for r in results if isinstance(r, dict)}
        kept = []
        for i, q in enumerate(questions):
            v = verdicts.get(i)
            if v and v.get("supported") and v.get("answer_correct") and v.get("single_correct", True):
                kept.append(q)
        return kept, True

    async def generate_quiz(self, chunks: list[dict], count: int, difficulty: str,
                            qtype: str) -> tuple[list[dict], bool]:
        """Returns (questions, verification_completed). May return fewer than
        `count` questions rather than padding with unsupported ones."""
        sources = sample_coverage(chunks, min(len(chunks), max(count * 2, 12), 36))
        questions: list[dict] = []
        verified = True

        for _attempt in range(2):
            missing = count - len(questions)
            if missing <= 0:
                break
            raw = await self._generate_batch(
                sources, missing, difficulty, qtype,
                avoid=[q["question"] for q in questions],
            )
            valid = validate_questions(raw, sources, qtype, missing, existing=questions)
            kept, ok = await self._verify(valid)
            verified = verified and ok
            questions.extend(kept)

        return questions[:count], verified

    async def grade_written(self, question: dict, student_answer: str) -> dict:
        user = f"""السؤال: {question['question']}
الإجابة النموذجية: {question['correct_answer']}
نص المصدر: {question['source_text'][:1400]}
إجابة الطالب: {student_answer}

صحّح إجابة الطالب اعتمادًا على الإجابة النموذجية والمصدر فقط. كن عادلًا: الصياغة المختلفة مقبولة إذا كان المعنى صحيحًا، وأي معلومة مخالفة للمصدر تُحسب خطأ.
أعد JSON فقط:
{{"score": 0.0, "feedback": "تعليق قصير للطالب", "missing": "النقاط الناقصة أو فارغ"}}
score بين 0 و1 (1 = كاملة صحيحة)."""
        raw = await self._chat(GROUNDING_RULES, user, temperature=0.0, json_mode=True)
        data = _parse_json(raw)
        score = float(data.get("score", 0))
        return {
            "score": max(0.0, min(1.0, score)),
            "feedback": str(data.get("feedback", "")).strip(),
            "missing": str(data.get("missing", "")).strip(),
        }
