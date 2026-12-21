"""Telegram study bot: upload study files, then get summaries, Q&A and
configurable quizzes whose answers come only from those files."""
import asyncio
import logging
import re
import uuid
from pathlib import Path

from telegram import (
    InlineKeyboardButton,
    InlineKeyboardMarkup,
    KeyboardButton,
    ReplyKeyboardMarkup,
    Update,
)
from telegram.ext import (
    Application,
    CallbackQueryHandler,
    CommandHandler,
    ContextTypes,
    MessageHandler,
    filters,
)

from studybot import db
from studybot.ai import StudyAI
from studybot.chunking import chunk_sections
from studybot.config import Settings
from studybot.extract import SUPPORTED_EXTENSIONS, extract_sections
from studybot.quiz import DIFFICULTY_LABELS, TYPE_LABELS, format_paper
from studybot.retrieval import retrieve

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
logger = logging.getLogger("study-bot")

SETTINGS: Settings
AI: StudyAI

MENU_FILES = "📚 ملفاتي"
MENU_SUMMARY = "📝 ملخص"
MENU_QA = "❓ سؤال وجواب"
MENU_QUIZ = "🧪 اختبار"
MENU_HELP = "ℹ️ مساعدة"
MENU_HOME = "🏠 القائمة الرئيسية"

MAIN_KEYBOARD = ReplyKeyboardMarkup(
    [
        [KeyboardButton(MENU_SUMMARY), KeyboardButton(MENU_QA)],
        [KeyboardButton(MENU_QUIZ), KeyboardButton(MENU_FILES)],
        [KeyboardButton(MENU_HELP)],
    ],
    resize_keyboard=True,
)

WELCOME = (
    "أهلًا فيك 👋\n"
    "أنا بوت دراسة: ابعتلي ملفاتك (PDF / DOCX / PPTX / TXT)، وبعدين بقدر أعملك منها:\n"
    "• 📝 ملخصات\n"
    "• ❓ إجابات على أسئلتك\n"
    "• 🧪 اختبارات بالمستوى والعدد والنوع اللي بتحددن\n\n"
    "كل الإجابات حصريًا من ملفاتك، مع ذكر المصدر ورقم الصفحة.\n"
    "ابعت أول ملف لتبدأ."
)

HELP = (
    "طريقة الاستخدام:\n"
    "1. ابعت ملفات الدراسة مباشرة هون (PDF / DOCX / PPTX / TXT / MD).\n"
    "2. اختار من القائمة: ملخص، سؤال وجواب، أو اختبار.\n"
    "3. حدّد الملفات اللي بدك تشتغل عليها (فينك تختار أكثر من ملف).\n"
    "4. للاختبار: حدّد مستوى الصعوبة، عدد الأسئلة، ونمطها "
    "(اختياري / صح وخطأ / تحريري / مختلط)، وبعدين اختار اختبار تفاعلي "
    "هون بالبوت أو ورقة أسئلة مع مفتاح إجابة منفصل.\n\n"
    "كل الإجابات من ملفاتك فقط، وكل سؤال بيمر بفحص مصدر وتحقق ثانٍ قبل ما يوصلك.\n"
    "الأوامر: /start /files /cancel"
)


def authorized(update: Update) -> bool:
    if not SETTINGS.allowed_user_ids:
        return True
    user = update.effective_user
    return bool(user and user.id in SETTINGS.allowed_user_ids)


async def guard(update: Update) -> bool:
    if authorized(update):
        return True
    if update.callback_query:
        await update.callback_query.answer("هذا البوت خاص.", show_alert=True)
    elif update.effective_message:
        await update.effective_message.reply_text("هذا البوت خاص، وما عندك صلاحية تستخدمه.")
    return False


async def charge_ai(message, user_id: int, units: int) -> bool:
    """Per-user daily AI budget (admins exempt), so one heavy user cannot
    burn the owner's whole free AI quota when the bot is public."""
    if user_id in SETTINGS.admin_user_ids:
        return True
    allowed, _used = db.consume_usage(
        SETTINGS.db_path, user_id, units, SETTINGS.daily_ai_limit
    )
    if not allowed:
        await message.reply_text(
            "وصلت لحد الاستخدام اليومي للذكاء الاصطناعي. جرّب بكرا، "
            "أو احذف ملفات قديمة إذا بدك ترفع ملفات جديدة."
        )
    return allowed


def reset_state(context: ContextTypes.DEFAULT_TYPE) -> None:
    for key in ("mode", "purpose", "selected", "quiz_config", "quiz_session"):
        context.user_data.pop(key, None)


async def send_long(message, text: str) -> None:
    for i in range(0, len(text), 3800):
        await message.reply_text(text[i:i + 3800])


def append_sources(text: str, chunks: list[dict]) -> str:
    cited = sorted({int(n) for n in re.findall(r"\[S(\d+)\]", text)})
    lines = [
        f"[S{n}] {db.source_label(chunks[n - 1])}"
        for n in cited if 1 <= n <= len(chunks)
    ]
    if lines:
        text += "\n\n📚 المصادر:\n" + "\n".join(lines)
    return text


# ---------- commands ----------

async def start(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    if not await guard(update):
        return
    reset_state(context)
    await update.message.reply_text(WELCOME, reply_markup=MAIN_KEYBOARD)


async def help_cmd(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    if not await guard(update):
        return
    await update.message.reply_text(HELP, reply_markup=MAIN_KEYBOARD)


async def cancel(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    if not await guard(update):
        return
    reset_state(context)
    await update.message.reply_text("تم الإلغاء. اختار من القائمة.", reply_markup=MAIN_KEYBOARD)


async def files_cmd(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    if not await guard(update):
        return
    await show_files(update.message, update.effective_user.id)


async def show_files(message, user_id: int) -> None:
    files = db.list_files(SETTINGS.db_path, user_id)
    if not files:
        await message.reply_text("ما عندك ملفات بعد. ابعت ملف دراسة لأبدأ.", reply_markup=MAIN_KEYBOARD)
        return
    lines = ["📚 ملفاتك:"]
    buttons = []
    for f in files:
        pages = f"، {f['max_page']} صفحة/شريحة" if f["max_page"] else ""
        lines.append(f"• {f['name']} ({f['char_count']:,} حرف{pages})")
        buttons.append([InlineKeyboardButton(f"🗑 حذف: {f['name'][:40]}", callback_data=f"del:{f['id']}")])
    await message.reply_text("\n".join(lines), reply_markup=InlineKeyboardMarkup(buttons))


# ---------- upload ----------

async def on_document(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    if not await guard(update):
        return
    document = update.message.document
    filename = document.file_name or "file"
    ext = Path(filename).suffix.lower()
    if ext not in SUPPORTED_EXTENSIONS:
        await update.message.reply_text(
            "هالصيغة غير مدعومة. ابعت PDF أو DOCX أو PPTX أو TXT أو MD."
        )
        return
    if document.file_size and document.file_size > SETTINGS.max_file_mb * 1024 * 1024:
        await update.message.reply_text(f"الملف أكبر من {SETTINGS.max_file_mb}MB، وهو حد تيليغرام للبوتات.")
        return
    if update.effective_user.id not in SETTINGS.admin_user_ids:
        existing = db.list_files(SETTINGS.db_path, update.effective_user.id)
        if len(existing) >= SETTINGS.max_files_per_user:
            await update.message.reply_text(
                f"وصلت لحد {SETTINGS.max_files_per_user} ملفات. احذف ملف قديم من «📚 ملفاتي» أولًا."
            )
            return

    status = await update.message.reply_text(f"عم استلم «{filename}» واقرأه...")
    user_dir = SETTINGS.data_dir / "uploads" / str(update.effective_user.id)
    user_dir.mkdir(parents=True, exist_ok=True)
    stored = user_dir / f"{uuid.uuid4().hex}{ext}"
    try:
        tg_file = await document.get_file()
        await tg_file.download_to_drive(str(stored))
        sections = await asyncio.to_thread(extract_sections, stored, filename)
        chunks = chunk_sections(sections)
        if not chunks:
            raise ValueError("الملف ما فيه نص قابل للقراءة.")
        db.add_file(SETTINGS.db_path, update.effective_user.id, filename, str(stored), chunks)
    except ValueError as exc:
        stored.unlink(missing_ok=True)
        await status.edit_text(f"⚠️ {exc}")
        return
    except Exception:
        logger.exception("upload failed")
        stored.unlink(missing_ok=True)
        await status.edit_text("⚠️ صار خطأ أثناء قراءة الملف. جرّب مرة ثانية.")
        return

    chars = sum(len(text) for _, text in chunks)
    await status.edit_text(
        f"✅ تم حفظ «{filename}» ({chars:,} حرف، {len(chunks)} مقطع).\n"
        "ابعت ملفات ثانية، أو اختار من القائمة شو بدك أعمل."
    )
    await update.message.reply_text("شو الخطوة الجاية؟", reply_markup=MAIN_KEYBOARD)


# ---------- file selection ----------

async def start_purpose(update: Update, context: ContextTypes.DEFAULT_TYPE, purpose: str) -> None:
    files = db.list_files(SETTINGS.db_path, update.effective_user.id)
    if not files:
        await update.message.reply_text("ما عندك ملفات بعد. ابعت ملف دراسة أولًا.", reply_markup=MAIN_KEYBOARD)
        return
    reset_state(context)
    context.user_data["purpose"] = purpose
    context.user_data["selected"] = {files[-1]["id"]} if len(files) == 1 else set()
    title = {"summary": "📝 ملخص", "qa": "❓ سؤال وجواب", "quiz": "🧪 اختبار"}[purpose]
    await update.message.reply_text(
        f"{title}\nاختار الملف أو الملفات اللي بدك أشتغل عليها، وبعدين اضغط «تم الاختيار»:",
        reply_markup=selection_keyboard(files, context.user_data["selected"]),
    )


def selection_keyboard(files: list[dict], selected: set[int]) -> InlineKeyboardMarkup:
    rows = []
    for f in files:
        mark = "✅" if f["id"] in selected else "⬜"
        rows.append([InlineKeyboardButton(f"{mark} {f['name'][:45]}", callback_data=f"sel:{f['id']}")])
    rows.append([
        InlineKeyboardButton("اختيار الكل", callback_data="selall"),
        InlineKeyboardButton("إلغاء الكل", callback_data="selnone"),
    ])
    rows.append([InlineKeyboardButton("✔️ تم الاختيار", callback_data="seldone")])
    return InlineKeyboardMarkup(rows)


async def refresh_selection(query, context, user_id: int) -> None:
    files = db.list_files(SETTINGS.db_path, user_id)
    await query.edit_message_reply_markup(
        reply_markup=selection_keyboard(files, context.user_data.get("selected", set()))
    )


def selected_chunks(context, user_id: int) -> list[dict]:
    selected = sorted(context.user_data.get("selected", set()))
    return db.get_chunks(SETTINGS.db_path, user_id, selected)


# ---------- callbacks ----------

async def on_callback(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    if not await guard(update):
        return
    query = update.callback_query
    await query.answer()
    data = query.data or ""
    user_id = update.effective_user.id
    message = query.message

    if data.startswith("del:"):
        stored = db.delete_file(SETTINGS.db_path, user_id, int(data[4:]))
        if stored:
            Path(stored).unlink(missing_ok=True)
        await query.edit_message_text("🗑 تم حذف الملف.")
        await show_files(message, user_id)
        return

    if data.startswith("sel:"):
        selected = context.user_data.setdefault("selected", set())
        file_id = int(data[4:])
        selected.symmetric_difference_update({file_id})
        await refresh_selection(query, context, user_id)
        return
    if data in ("selall", "selnone"):
        files = db.list_files(SETTINGS.db_path, user_id)
        context.user_data["selected"] = {f["id"] for f in files} if data == "selall" else set()
        await refresh_selection(query, context, user_id)
        return
    if data == "seldone":
        if not context.user_data.get("selected"):
            await message.reply_text("اختار ملف واحد على الأقل أولًا.")
            return
        purpose = context.user_data.get("purpose")
        if purpose == "summary":
            await message.reply_text(
                "بدك الملخص مختصر ولا مفصّل؟",
                reply_markup=InlineKeyboardMarkup([[
                    InlineKeyboardButton("مختصر", callback_data="sumlen:brief"),
                    InlineKeyboardButton("مفصّل", callback_data="sumlen:detailed"),
                ]]),
            )
        elif purpose == "qa":
            context.user_data["mode"] = "qa"
            await message.reply_text(
                "تمام. اسألني أي سؤال، وبجاوبك حصريًا من الملفات المختارة مع المصدر.\n"
                "لما تخلص اضغط «🏠 القائمة الرئيسية» أو ابعت /cancel.",
                reply_markup=ReplyKeyboardMarkup([[KeyboardButton(MENU_HOME)]], resize_keyboard=True),
            )
        elif purpose == "quiz":
            context.user_data["quiz_config"] = {}
            await message.reply_text(
                "🧪 إعداد الاختبار\nأولًا: مستوى الصعوبة؟",
                reply_markup=InlineKeyboardMarkup([[
                    InlineKeyboardButton(label, callback_data=f"diff:{key}")
                    for key, label in DIFFICULTY_LABELS.items()
                ]]),
            )
        return

    if data.startswith("sumlen:"):
        await do_summary(message, context, user_id, detailed=data.endswith("detailed"))
        return

    if data.startswith("diff:"):
        context.user_data.setdefault("quiz_config", {})["difficulty"] = data[5:]
        await message.reply_text(
            "عدد الأسئلة؟",
            reply_markup=InlineKeyboardMarkup([[
                InlineKeyboardButton(str(n), callback_data=f"count:{n}")
                for n in (5, 10, 15, 20, 30)
            ]]),
        )
        return
    if data.startswith("count:"):
        context.user_data.setdefault("quiz_config", {})["count"] = int(data[6:])
        await message.reply_text(
            "نمط الأسئلة؟",
            reply_markup=InlineKeyboardMarkup([
                [InlineKeyboardButton(label, callback_data=f"qtype:{key}")]
                for key, label in TYPE_LABELS.items()
            ]),
        )
        return
    if data.startswith("qtype:"):
        context.user_data.setdefault("quiz_config", {})["qtype"] = data[6:]
        await message.reply_text(
            "كيف بدك الاختبار؟",
            reply_markup=InlineKeyboardMarkup([
                [InlineKeyboardButton("🎮 تفاعلي هون بالبوت (مع تصحيح فوري)", callback_data="qmode:interactive")],
                [InlineKeyboardButton("📄 ورقة أسئلة + مفتاح إجابة منفصل", callback_data="qmode:paper")],
            ]),
        )
        return
    if data.startswith("qmode:"):
        await do_quiz(message, context, user_id, interactive=data.endswith("interactive"))
        return

    if data.startswith("ans:"):
        await answer_choice(message, context, int(data[4:]))
        return
    if data == "nextq":
        await next_question(message, context)
        return


# ---------- summary / qa ----------

async def do_summary(message, context, user_id: int, detailed: bool) -> None:
    chunks = selected_chunks(context, user_id)
    if not chunks:
        await message.reply_text("ما لقيت محتوى بالملفات المختارة.")
        return
    if not await charge_ai(message, user_id, 3):
        return
    status = await message.reply_text("📝 عم جهّز الملخص من كل أجزاء الملفات المختارة...")
    try:
        summary = await AI.summarize(chunks, detailed)
    except Exception:
        logger.exception("summary failed")
        await status.edit_text("⚠️ صار خطأ أثناء تجهيز الملخص. تأكد من مفتاح الـ API وجرّب مرة ثانية.")
        return
    await status.delete()
    await send_long(message, append_sources(summary, chunks))
    reset_state(context)
    await message.reply_text("خلص الملخص ✅", reply_markup=MAIN_KEYBOARD)


async def do_qa(message, context, user_id: int, question: str) -> None:
    chunks = selected_chunks(context, user_id)
    if not chunks:
        reset_state(context)
        await message.reply_text("الملفات المختارة ما عادت موجودة. اختار من جديد من القائمة.", reply_markup=MAIN_KEYBOARD)
        return
    relevant = retrieve(chunks, question, k=8)
    if not await charge_ai(message, user_id, 1):
        return
    status = await message.reply_text("🔎 عم دوّر بالملفات المختارة...")
    try:
        answer = await AI.answer_question(question, relevant)
    except Exception:
        logger.exception("qa failed")
        await status.edit_text("⚠️ صار خطأ أثناء الإجابة. جرّب مرة ثانية.")
        return
    await status.delete()
    await send_long(message, append_sources(answer, relevant))


# ---------- quiz ----------

async def do_quiz(message, context, user_id: int, interactive: bool) -> None:
    config = context.user_data.get("quiz_config", {})
    if not all(key in config for key in ("difficulty", "count", "qtype")):
        await message.reply_text("إعدادات الاختبار ناقصة. ابدأ من القائمة: 🧪 اختبار.", reply_markup=MAIN_KEYBOARD)
        return
    chunks = selected_chunks(context, user_id)
    if not chunks:
        await message.reply_text("ما لقيت محتوى بالملفات المختارة.")
        return
    count = config.get("count", 10)
    if not await charge_ai(message, user_id, 3):
        return
    status = await message.reply_text(
        f"🧪 عم جهّز {count} سؤال ({DIFFICULTY_LABELS[config['difficulty']]}، "
        f"{TYPE_LABELS[config['qtype']]}) من الملفات المختارة فقط، "
        "وبعدين بتحقق من كل سؤال مقابل مصدره. هاد بياخد شوي..."
    )
    try:
        questions, verified = await AI.generate_quiz(
            chunks, count, config["difficulty"], config["qtype"]
        )
    except Exception:
        logger.exception("quiz generation failed")
        await status.edit_text("⚠️ صار خطأ أثناء تجهيز الاختبار. جرّب مرة ثانية أو قلّل عدد الأسئلة.")
        return

    if not questions:
        await status.edit_text(
            "⚠️ ما قدرت أطلع أسئلة موثوقة من هالمحتوى. جرّب ملفات فيها نص أكثر أو عدد أسئلة أقل."
        )
        return

    notes = []
    if len(questions) < count:
        notes.append(
            f"جهّزت {len(questions)} سؤال موثوق من أصل {count} طلبتن؛ "
            "الباقي انحذف بالتحقق بدل ما يوصلك سؤال مشكوك فيه."
        )
    if not verified:
        notes.append("تنبيه: تعذّر إتمام التحقق الثاني هالمرة، راجع الأسئلة قبل اعتمادها.")
    await status.edit_text("✅ جهز الاختبار." + ("\n" + "\n".join(notes) if notes else ""))

    title = (
        f"اختبار ({DIFFICULTY_LABELS[config['difficulty']]}) — "
        f"{TYPE_LABELS[config['qtype']]} — {len(questions)} سؤال"
    )
    if interactive:
        context.user_data["quiz_session"] = {
            "questions": questions, "idx": 0, "score": 0.0,
        }
        await send_question(message, context)
    else:
        export_dir = SETTINGS.data_dir / "exports"
        export_dir.mkdir(parents=True, exist_ok=True)
        stamp = uuid.uuid4().hex[:8]
        paper = export_dir / f"quiz-questions-{stamp}.txt"
        key = export_dir / f"quiz-answer-key-{stamp}.txt"
        paper.write_text(format_paper(questions, title, with_answers=False), encoding="utf-8")
        key.write_text(format_paper(questions, title + " — مفتاح الإجابة", with_answers=True), encoding="utf-8")
        with paper.open("rb") as fh:
            await message.reply_document(fh, filename="ورقة-الأسئلة.txt", caption="📄 ورقة الأسئلة")
        with key.open("rb") as fh:
            await message.reply_document(fh, filename="مفتاح-الإجابة.txt", caption="🔑 مفتاح الإجابة مع المصادر")
        reset_state(context)
        await message.reply_text("خلص الاختبار ✅", reply_markup=MAIN_KEYBOARD)


async def send_question(message, context) -> None:
    session = context.user_data["quiz_session"]
    session["awaiting_next"] = False
    idx = session["idx"]
    question = session["questions"][idx]
    header = f"السؤال {idx + 1} من {len(session['questions'])}"
    if question["type"] in ("mcq", "tf"):
        context.user_data["mode"] = None
        letters = ["أ", "ب", "ج", "د"]
        rows = [
            [InlineKeyboardButton(f"{letters[i]}) {option[:55]}", callback_data=f"ans:{i}")]
            for i, option in enumerate(question["options"])
        ]
        await message.reply_text(
            f"{header}\n\n{question['question']}",
            reply_markup=InlineKeyboardMarkup(rows),
        )
    else:
        context.user_data["mode"] = "quiz_written"
        await message.reply_text(f"{header} (تحريري)\n\n{question['question']}\n\n✍️ اكتب إجابتك:")


async def feedback_and_next(message, context, headline: str, question: dict) -> None:
    await message.reply_text(
        f"{headline}\n\n"
        f"✅ الإجابة الصحيحة: {question['correct_answer']}\n"
        f"الشرح: {question['explanation']}\n"
        f"📚 المصدر: {question['source_label']}\n"
        f"نص المصدر: «{question['source_quote']}»",
        reply_markup=InlineKeyboardMarkup(
            [[InlineKeyboardButton("السؤال التالي ▶️", callback_data="nextq")]]
        ),
    )


async def answer_choice(message, context, choice: int) -> None:
    session = context.user_data.get("quiz_session")
    if not session:
        await message.reply_text("ما في اختبار شغّال. ابدأ اختبار جديد من القائمة.", reply_markup=MAIN_KEYBOARD)
        return
    if session.get("awaiting_next"):
        await message.reply_text("جاوبت على هالسؤال من قبل. اضغط «السؤال التالي».")
        return
    session["awaiting_next"] = True
    question = session["questions"][session["idx"]]
    if choice == question["correct_index"]:
        session["score"] += 1
        headline = "🎉 صح!"
    else:
        headline = f"❌ خطأ. اخترت: {question['options'][choice]}"
    await feedback_and_next(message, context, headline, question)


async def answer_written(message, context, text: str) -> None:
    session = context.user_data.get("quiz_session")
    if not session:
        reset_state(context)
        await message.reply_text("ما في اختبار شغّال.", reply_markup=MAIN_KEYBOARD)
        return
    question = session["questions"][session["idx"]]
    status = await message.reply_text("عم صحّح إجابتك مقابل المصدر...")
    try:
        result = await AI.grade_written(question, text)
    except Exception:
        logger.exception("grading failed")
        await status.edit_text("⚠️ صار خطأ بالتصحيح، بس هي الإجابة النموذجية:")
        result = {"score": 0.0, "feedback": "", "missing": ""}
    else:
        await status.delete()
    session["score"] += result["score"]
    headline = f"علامتك على هالسؤال: {result['score']:.0%}"
    if result["feedback"]:
        headline += f"\n{result['feedback']}"
    if result["missing"]:
        headline += f"\nالناقص: {result['missing']}"
    context.user_data["mode"] = None
    await feedback_and_next(message, context, headline, question)


async def next_question(message, context) -> None:
    session = context.user_data.get("quiz_session")
    if not session:
        await message.reply_text("ما في اختبار شغّال.", reply_markup=MAIN_KEYBOARD)
        return
    session["idx"] += 1
    if session["idx"] >= len(session["questions"]):
        total = len(session["questions"])
        score = session["score"]
        reset_state(context)
        await message.reply_text(
            f"🏁 خلص الاختبار!\nنتيجتك: {score:g} من {total} ({score / total:.0%})",
            reply_markup=MAIN_KEYBOARD,
        )
        return
    await send_question(message, context)


# ---------- plain text ----------

async def on_text(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    if not await guard(update):
        return
    text = (update.message.text or "").strip()
    mode = context.user_data.get("mode")

    if text == MENU_HOME:
        reset_state(context)
        await update.message.reply_text("رجعنا للقائمة الرئيسية.", reply_markup=MAIN_KEYBOARD)
        return
    if mode == "quiz_written":
        await answer_written(update.message, context, text)
        return
    if text == MENU_FILES:
        await show_files(update.message, update.effective_user.id)
    elif text == MENU_SUMMARY:
        await start_purpose(update, context, "summary")
    elif text == MENU_QA:
        await start_purpose(update, context, "qa")
    elif text == MENU_QUIZ:
        await start_purpose(update, context, "quiz")
    elif text == MENU_HELP:
        await update.message.reply_text(HELP, reply_markup=MAIN_KEYBOARD)
    elif mode == "qa":
        await do_qa(update.message, context, update.effective_user.id, text)
    else:
        await update.message.reply_text(
            "ابعتلي ملف دراسة، أو اختار من القائمة شو بدك أعمل.",
            reply_markup=MAIN_KEYBOARD,
        )


async def on_error(update: object, context: ContextTypes.DEFAULT_TYPE) -> None:
    logger.exception("unhandled error", exc_info=context.error)


def main() -> None:
    global SETTINGS, AI
    SETTINGS = Settings.from_env()
    SETTINGS.data_dir.mkdir(parents=True, exist_ok=True)
    db.init_db(SETTINGS.db_path)
    AI = StudyAI(SETTINGS.ai_api_key, SETTINGS.ai_model, SETTINGS.ai_base_url)
    if not SETTINGS.allowed_user_ids:
        logger.warning(
            "ALLOWED_USER_IDS is empty: anyone who finds this bot can use your AI key. "
            "Set it to your own Telegram user id."
        )

    app = Application.builder().token(SETTINGS.telegram_token).build()
    app.add_handler(CommandHandler("start", start))
    app.add_handler(CommandHandler("help", help_cmd))
    app.add_handler(CommandHandler("files", files_cmd))
    app.add_handler(CommandHandler("cancel", cancel))
    app.add_handler(MessageHandler(filters.Document.ALL, on_document))
    app.add_handler(CallbackQueryHandler(on_callback))
    app.add_handler(MessageHandler(filters.TEXT & ~filters.COMMAND, on_text))
    app.add_error_handler(on_error)
    logger.info("Study bot is running (polling).")
    app.run_polling()


if __name__ == "__main__":
    main()
