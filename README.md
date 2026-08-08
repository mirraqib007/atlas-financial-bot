# Finance Assistant — Telegram AI Financial Assistant

A conversational financial assistant on Telegram. No slash commands, no buttons —
just natural language, like texting an analyst who remembers you.

## Why it's built this way

The brief penalizes command-based bots and feature-count chasing. So the
architecture is built around ONE core idea:

> Every message goes to the AI. The AI decides what to do (look up a stock,
> search news, answer from memory, ask a clarifying question) using tools.
> There is no `/price` or `/news` command anywhere.

This is called "tool calling" / "function calling" — you give the LLM a list of
Python functions it's allowed to call, describe what each does, and it decides
when to call them based on the conversation. This is the single most important
architectural piece to understand before you touch anything else.

## Project structure

```
atlas-bot/
├── bot.py            # Telegram entrypoint — routes text/voice/photo messages
├── ai_engine.py       # Talks to Groq, owns the system prompt + tool-calling loop
├── tools.py           # The actual functions the AI can call (stock price, news, etc.)
├── memory.py          # SQLite: user profiles, conversation history, watchlists
├── scheduler.py        # Daily proactive briefing (APScheduler)
├── requirements.txt
├── .env.example        # Copy to .env and fill in your keys
└── finance_assistant.db  # Created automatically on first run
```

## Setup (do this first)

1. Get a Telegram bot token from **@BotFather** on Telegram (`/newbot`)
2. Get a free Groq API key at https://console.groq.com
3. `cp .env.example .env` and paste both keys in
4. `pip install -r requirements.txt`
5. `python bot.py`

Message your bot on Telegram. It should greet you and start onboarding
conversationally — no forms.

## What's implemented in this scaffold

- ✅ Text message handling, routed entirely through the AI (no commands)
- ✅ Tool calling: stock price lookup (yfinance), news search (Google News RSS)
- ✅ Meeting-prep briefing: combines price + company overview + news into one
  proactive-feeling response when a user mentions an upcoming meeting/call
- ✅ Technical analysis: support/resistance and trend bias (50-day MA, RSI)
  from price history — always framed as a technical read, not a signal/advice
- ✅ SQLite memory: user profile, full conversation history, watchlist
- 🔲 Conversational onboarding — stubbed in bot.py, not wired up yet
- 🔲 Voice message transcription (Groq Whisper) — stub included, wire up next
- 🔲 PDF document upload + Q&A — stub included, wire up next
- 🔲 Daily scheduled briefing — not yet built (scheduler.py not created)
- 🔲 Google integrations (Gmail/Calendar) — not started, optional per brief

## Next steps (in order of priority per the eval criteria)

1. Wire up onboarding in `bot.py::handle_text` (currently a stub) — this is
   graded under personalization/product thinking.
2. Add voice message support (`bot.py` has a stub handler — Whisper
   transcription is ~10 lines via Groq, using `tools.transcribe_voice`).
3. Add PDF upload handling (`bot.py` has a stub — `tools.extract_pdf_text`
   already exists, just needs wiring into the handler).
4. Build `scheduler.py` for the daily briefing — only send it when there's
   something genuinely worth surfacing, per the brief.
5. Personalization: periodically extract facts worth remembering from
   conversations and save via `memory.save_fact()`.

Don't build all of these before testing anything — get onboarding + text
chat solid first, talk to your bot for real, then layer on.

