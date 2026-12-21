import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from studybot import db
from studybot.chunking import chunk_sections, split_text
from studybot.extract import extract_sections
from studybot.quiz import format_paper, quote_supported, validate_questions
from studybot.retrieval import retrieve, sample_coverage

SOURCE = {
    "file_id": 1,
    "file_name": "درس.pdf",
    "page": 3,
    "text": "التمثيل الضوئي هو عملية تصنع فيها النباتات غذاءها باستخدام ضوء الشمس والماء وثاني أكسيد الكربون.",
}


class ChunkingTest(unittest.TestCase):
    def test_long_text_is_split(self):
        chunks = split_text("جملة قصيرة. " * 400, max_chars=500)
        self.assertGreater(len(chunks), 1)
        self.assertTrue(all(len(c) <= 700 for c in chunks))

    def test_pages_are_kept(self):
        chunks = chunk_sections([(1, "نص الصفحة الأولى"), (2, "نص الصفحة الثانية")])
        self.assertEqual([page for page, _ in chunks], [1, 2])


class RetrievalTest(unittest.TestCase):
    def test_finds_relevant_chunk(self):
        chunks = [
            {"file_id": 1, "file_name": "a", "page": 1, "text": "الحرب العالمية الثانية بدأت عام 1939"},
            {"file_id": 1, "file_name": "a", "page": 2, "text": "التمثيل الضوئي يحدث في أوراق النباتات الخضراء"},
        ]
        result = retrieve(chunks, "أين يحدث التمثيل الضوئي؟", k=1)
        self.assertEqual(result[0]["page"], 2)

    def test_coverage_samples_all_files(self):
        chunks = (
            [{"file_id": 1, "file_name": "a", "page": i, "text": "x"} for i in range(50)]
            + [{"file_id": 2, "file_name": "b", "page": i, "text": "y"} for i in range(50)]
        )
        picked = sample_coverage(chunks, 10)
        self.assertEqual({c["file_id"] for c in picked}, {1, 2})


class QuizValidationTest(unittest.TestCase):
    def raw_mcq(self, **overrides):
        raw = {
            "type": "mcq",
            "question": "ماذا تستخدم النباتات في التمثيل الضوئي؟",
            "options": ["ضوء الشمس والماء", "التربة فقط", "الرياح", "الظلام"],
            "correct_index": 0,
            "correct_answer": "ضوء الشمس والماء",
            "explanation": "كما ورد في النص.",
            "source_id": 1,
            "source_quote": "تصنع فيها النباتات غذاءها باستخدام ضوء الشمس والماء",
        }
        raw.update(overrides)
        return raw

    def test_valid_question_passes(self):
        valid = validate_questions([self.raw_mcq()], [SOURCE], "mcq", 5)
        self.assertEqual(len(valid), 1)
        self.assertEqual(valid[0]["source_label"], "درس.pdf، ص.3")

    def test_fabricated_quote_is_rejected(self):
        raw = self.raw_mcq(source_quote="النباتات تأكل الحشرات ليلًا في الغابات المطيرة البعيدة")
        self.assertEqual(validate_questions([raw], [SOURCE], "mcq", 5), [])

    def test_duplicate_options_rejected(self):
        raw = self.raw_mcq(options=["أ", "أ", "ب", "ج"])
        self.assertEqual(validate_questions([raw], [SOURCE], "mcq", 5), [])

    def test_wrong_type_rejected(self):
        self.assertEqual(validate_questions([self.raw_mcq()], [SOURCE], "tf", 5), [])

    def test_quote_support(self):
        self.assertTrue(quote_supported("باستخدام ضوء الشمس والماء", SOURCE["text"]))
        self.assertFalse(quote_supported("باستخدام الكهرباء والبنزين", SOURCE["text"]))

    def test_paper_hides_answers(self):
        questions = validate_questions([self.raw_mcq()], [SOURCE], "mcq", 5)
        paper = format_paper(questions, "اختبار", with_answers=False)
        key = format_paper(questions, "اختبار", with_answers=True)
        self.assertNotIn("الإجابة الصحيحة", paper)
        self.assertIn("الإجابة الصحيحة", key)


class StorageAndExtractTest(unittest.TestCase):
    def test_txt_extract_and_db_roundtrip(self):
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            txt = tmp_path / "notes.txt"
            txt.write_text("محتوى الدرس الأول\n\nمحتوى الدرس الثاني", encoding="utf-8")
            sections = extract_sections(txt, "notes.txt")
            chunks = chunk_sections(sections)
            db_path = tmp_path / "bot.db"
            db.init_db(db_path)
            file_id = db.add_file(db_path, 42, "notes.txt", str(txt), chunks)
            self.assertEqual(len(db.list_files(db_path, 42)), 1)
            self.assertTrue(db.get_chunks(db_path, 42, [file_id]))
            self.assertEqual(db.get_chunks(db_path, 99, [file_id]), [])
            self.assertEqual(db.delete_file(db_path, 42, file_id), str(txt))


if __name__ == "__main__":
    unittest.main()
