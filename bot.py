"""
Telegram entrypoint. Deliberately thin — this file's only job is:
  1. Receive a message (text/voice/photo/document)
  2. Get it into plain text form
  3. Hand it to ai_engine.get_response()
  4. Send the reply back

No slash commands are registered anywhere on purpose (see the brief).
"""

import os
import logging
import tempfile
from dotenv import load_dotenv

load_dotenv()  # must run BEFORE importing ai_engine, which reads env vars at import time

from telegram import Update
from telegram.ext import ApplicationBuilder, MessageHandler, ContextTypes, filters

import memory
import ai_engine
import tools

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

memory.init_db()


def build_user_context(telegram_id: int) -> dict:
    """Gathers what we know about this user so ai_engine can personalize."""
    with memory.get_db() as conn:
        user = conn.execute(
            "SELECT * FROM users WHERE telegram_id = ?", (telegram_id,)
        ).fetchone()
    return {
        "role": user["role"] if user else None,
        "watchlist": memory.get_watchlist(telegram_id),
        "facts": memory.get_facts(telegram_id),
    }


async def handle_text(update: Update, context: ContextTypes.DEFAULT_TYPE):
    telegram_id = update.effective_user.id
    user = memory.get_or_create_user(telegram_id, name=update.effective_user.first_name)
    text = update.message.text

    # First-ever message: kick off natural onboarding instead of a form.
    # We do this by just letting the AI see it's a new user (onboarded=0)
    # and steer the conversation — no separate onboarding code path needed.
    if not user["onboarded"]:
        # Mark as "in progress" — a real implementation would track onboarding
        # step-by-step; for MVP, flip to onboarded after first exchange and
        # let the system prompt context (role=None) keep nudging naturally
        # via a few turns. Simplest correct version: ask the AI to onboard,
        # then flip the flag once role gets filled in by a later step.
        pass

    context_data = build_user_context(telegram_id)
    reply = ai_engine.get_response(telegram_id, text, context_data)

    await update.message.reply_text(reply)


async def handle_voice(update: Update, context: ContextTypes.DEFAULT_TYPE):
    """
    Downloads the voice message, transcribes it via Groq Whisper, then runs
    the transcribed text through the exact same pipeline as a text message —
    so voice and text get identical AI handling, memory, and tool access.
    """
    telegram_id = update.effective_user.id
    memory.get_or_create_user(telegram_id, name=update.effective_user.first_name)

    voice_file = await update.message.voice.get_file()

    # Use a temp file per-user so concurrent users don't collide
    with tempfile.NamedTemporaryFile(suffix=".ogg", delete=False) as tmp:
        tmp_path = tmp.name

    try:
        await voice_file.download_to_drive(tmp_path)
        transcribed_text = tools.transcribe_voice(tmp_path, ai_engine.client)
    finally:
        if os.path.exists(tmp_path):
            os.remove(tmp_path)

    if transcribed_text.startswith("[Error"):
        await update.message.reply_text(
            "Sorry, I couldn't understand that voice message — could you try again or type it out?"
        )
        return

    context_data = build_user_context(telegram_id)
    reply = ai_engine.get_response(telegram_id, transcribed_text, context_data)
    await update.message.reply_text(reply)


async def handle_document(update: Update, context: ContextTypes.DEFAULT_TYPE):
    """
    STUB — next step for you to wire up:
    1. Download the document: await update.message.document.get_file()
    2. Pass the path to tools.extract_pdf_text()
    3. Include the extracted text in the message to ai_engine (e.g. as a
       prefixed context block) so the user can ask questions about it
    """
    await update.message.reply_text(
        "Document analysis isn't wired up yet — see the STUB in bot.py::handle_document"
    )


def main():
    token = os.environ["TELEGRAM_BOT_TOKEN"]
    app = ApplicationBuilder().token(token).build()

    app.add_handler(MessageHandler(filters.TEXT & ~filters.COMMAND, handle_text))
    app.add_handler(MessageHandler(filters.VOICE, handle_voice))
    app.add_handler(MessageHandler(filters.Document.PDF, handle_document))

    logger.info("Bot starting...")
    app.run_polling()


if __name__ == "__main__":
    main()
