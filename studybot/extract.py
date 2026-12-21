from pathlib import Path

SUPPORTED_EXTENSIONS = {".pdf", ".docx", ".pptx", ".txt", ".md"}


def extract_sections(path: Path, filename: str) -> list[tuple[int | None, str]]:
    """Return [(page_or_slide_number, text), ...]. Page is None when the
    format has no pages (docx/txt), so citations then name the file only."""
    ext = Path(filename).suffix.lower()
    if ext == ".pdf":
        sections = _extract_pdf(path)
    elif ext == ".docx":
        sections = _extract_docx(path)
    elif ext == ".pptx":
        sections = _extract_pptx(path)
    elif ext in {".txt", ".md"}:
        sections = [(None, path.read_text(encoding="utf-8", errors="replace"))]
    else:
        raise ValueError(
            "صيغة الملف غير مدعومة. الصيغ المدعومة: PDF, DOCX, PPTX, TXT, MD"
        )

    sections = [(page, text.strip()) for page, text in sections if text and text.strip()]
    if not sections:
        raise ValueError(
            "ما قدرت اقرأ نص من هالملف. إذا كان PDF مصوّر (صور) فهو يحتاج OCR أولًا، "
            "لأن البوت يقرأ النص المضمّن فقط."
        )
    return sections


def _extract_pdf(path: Path) -> list[tuple[int | None, str]]:
    from pypdf import PdfReader

    reader = PdfReader(str(path))
    return [(i + 1, page.extract_text() or "") for i, page in enumerate(reader.pages)]


def _extract_docx(path: Path) -> list[tuple[int | None, str]]:
    from docx import Document

    doc = Document(str(path))
    parts = [p.text for p in doc.paragraphs]
    for table in doc.tables:
        for row in table.rows:
            parts.append(" | ".join(cell.text for cell in row.cells))
    return [(None, "\n\n".join(parts))]


def _extract_pptx(path: Path) -> list[tuple[int | None, str]]:
    from pptx import Presentation

    prs = Presentation(str(path))
    sections = []
    for i, slide in enumerate(prs.slides):
        texts = []
        for shape in slide.shapes:
            if shape.has_text_frame:
                texts.append(shape.text)
            if shape.has_table:
                for row in shape.table.rows:
                    texts.append(" | ".join(cell.text for cell in row.cells))
        sections.append((i + 1, "\n".join(texts)))
    return sections
