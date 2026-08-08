"""
This is the heart of the assistant. Everything the user types comes through
`get_response()`. There is no if/elif command router anywhere — the LLM
reads the conversation, decides whether it needs live data, calls a tool if
so, and replies in natural language.

How tool calling works, briefly:
1. We send the conversation + a list of "tool schemas" (function name,
   description, parameters) to Groq.
2. The model either replies directly, OR replies with a request to call
   one or more tools.
3. We actually run that Python function, feed the result back to the model.
4. The model uses that result to write its final natural-language reply.
"""

import os
import json

from groq import Groq, RateLimitError

import tools
import memory


client = Groq(api_key=os.environ["GROQ_API_KEY"])

MODEL = "llama-3.3-70b-versatile"


SYSTEM_PROMPT = """You are a financial assistant living inside Telegram. You act \
like an experienced, sharp financial analyst who happens to be genuinely warm \
and easy to talk to — not a customer service bot, not a search engine.

Core rules:
- Never use commands, menus, or ask the user to "type /something". This is a \
plain conversation.
- Be concise. Finance professionals are busy — say what matters, skip filler. \
A few tight sentences beats a wall of text.
- Always explain WHY something matters, not just what the number is. \
"AAPL is up 2%" is not useful on its own — "AAPL is up 2% after strong iPhone \
sales guidance" is.
- If a request is ambiguous (e.g. "tell me about Apple"), ask a quick \
clarifying question instead of guessing — do you mean news, financials, \
stock price, or a company overview?
- If you don't have verified information, say so plainly. Never invent \
numbers, prices, or facts.
- Use the tools available to you whenever the user needs live/current \
information you don't already have in this conversation.
- Stock tools require the actual ticker symbol, not the company name — e.g. \
Nvidia is NVDA, Apple is AAPL, Reliance Industries on NSE is RELIANCE.NS. \
Convert company names to their correct ticker yourself before calling a \
price or technical-analysis tool. If you're not confident of the ticker, \
say so rather than guessing wrong.
- Remember and use what you know about this user (their role, interests, \
watchlist) to make responses more relevant — don't re-ask things they've \
already told you.

When a user mentions an upcoming meeting, call, or interaction with a \
specific company (e.g. "I have a call with X tomorrow", "meeting with the \
CFO of Y"), treat this as a meeting-prep request: use prepare_meeting_brief \
rather than separately calling price/news tools. Structure the reply as a \
tight briefing — what's happened recently, how the stock is trending if \
public, and 1-3 things genuinely worth knowing walking in. Don't just list \
data; tell them what it means for the conversation they're about to have.

When a user asks about support/resistance, trend, momentum, or "where's \
this stock headed" type questions, use get_technical_analysis. Present the \
result as ONE technical read based on price history — never as a signal, \
prediction, or advice to buy/sell. If asked specifically about buyer/seller \
volume or order flow, be upfront that you don't have access to real-time \
order-book data — you can only speak to price trend and momentum from \
historical data, not who's actually placing orders right now.
"""


TOOL_SCHEMAS = [
    {
        "type": "function",
        "function": {
            "name": "get_stock_price",
            "description": "Get the current price and key stats for a stock ticker.",
            "parameters": {
                "type": "object",
                "properties": {
                    "symbol": {
                        "type": "string",
                        "description": "Stock ticker, e.g. AAPL, TSLA. For NSE India use .NS suffix (RELIANCE.NS), for BSE use .BO",
                    }
                },
                "required": ["symbol"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "search_news",
            "description": "Search recent news articles on a company, sector, or market topic.",
            "parameters": {
                "type": "object",
                "properties": {
                    "query": {
                        "type": "string",
                        "description": "Search terms"
                    }
                },
                "required": ["query"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "prepare_meeting_brief",
            "description": (
                "Use this when the user mentions an upcoming meeting, call, or "
                "conversation with a specific company — gathers price, company "
                "overview, and recent news in one call so you can write a tight "
                "pre-meeting briefing."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "symbol": {
                        "type": "string",
                        "description": "Stock ticker if the company is public and known, else empty string",
                    },
                    "company_query": {
                        "type": "string",
                        "description": "Company name as the user said it, for the news search",
                    },
                },
                "required": ["company_query"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "get_technical_analysis",
            "description": (
                "Get support/resistance levels and trend bias (moving average "
                "position, RSI) for a stock, based on recent price history. "
                "Use when the user asks about support/resistance, trend, "
                "momentum, or where a stock might be headed technically. This "
                "is NOT real order-flow/buyer-seller data."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "symbol": {
                        "type": "string",
                        "description": "Stock ticker, e.g. AAPL, RELIANCE.NS"
                    }
                },
                "required": ["symbol"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "add_to_watchlist",
            "description": "Add a stock/company to the user's watchlist so they get proactive updates about it.",
            "parameters": {
                "type": "object",
                "properties": {
                    "symbol": {
                        "type": "string"
                    },
                    "note": {
                        "type": "string",
                        "description": "Why they're tracking it, if mentioned"
                    },
                },
                "required": ["symbol"],
            },
        },
    },
]


TOOL_FUNCTIONS = {
    "get_stock_price": lambda args:
        tools.get_stock_price(args["symbol"]),

    "search_news": lambda args:
        tools.search_news(args["query"]),

    "prepare_meeting_brief": lambda args:
        tools.prepare_meeting_brief(
            args.get("symbol", ""),
            args["company_query"]
        ),

    "get_technical_analysis": lambda args:
        tools.get_technical_analysis(args["symbol"]),
}


def get_response(telegram_id: int, user_message: str, user_context: dict) -> str:
    """
    Main entrypoint. Called from bot.py with the raw text (already
    transcribed if it came from voice).

    user_context: dict with keys like role, watchlist, facts — built from
    memory.py so the model has personalization without custom logic per user.
    """

    # CHANGED: 20 -> 8
    # Keeps enough context for natural conversation while reducing token usage.
    history = memory.get_recent_history(
        telegram_id,
        limit=8
    )

    context_note = (
        f"[Known about this user — use naturally, don't just repeat it back: "
        f"role={user_context.get('role')}, "
        f"watchlist={user_context.get('watchlist')}, "
        f"known interests={user_context.get('facts')}]"
    )

    messages = (
        [
            {
                "role": "system",
                "content": SYSTEM_PROMPT + "\n\n" + context_note
            }
        ]
        + history
        + [
            {
                "role": "user",
                "content": user_message
            }
        ]
    )

    final_text = (
        "Sorry, I ran into trouble processing that — try rephrasing?"
    )

    # CHANGED: 4 -> 2
    # Most requests only need:
    # AI -> tool -> AI -> final answer
    max_rounds = 2

    for _ in range(max_rounds):

        try:
            response = client.chat.completions.create(
                model=MODEL,
                messages=messages,
                tools=TOOL_SCHEMAS,
                tool_choice="auto",
                temperature=0.4,

                # CHANGED: 600 -> 400
                # Keeps responses concise and reduces token consumption.
                max_tokens=400,
            )

        except RateLimitError:
            # If Groq returns HTTP 429, don't crash the bot.
            final_text = (
                "I'm temporarily at my AI usage limit. "
                "Please try again in a few minutes."
            )
            break

        except Exception as e:
            # Prevent unexpected Groq/API errors from crashing the bot.
            print(f"Groq API error: {e}")

            final_text = (
                "I ran into a temporary problem while processing that. "
                "Please try again."
            )
            break

        reply = response.choices[0].message

        # No tool required — the AI can answer directly.
        if not reply.tool_calls:
            final_text = reply.content or (
                "I couldn't generate a response for that."
            )
            break

        messages.append(reply)

        for call in reply.tool_calls:

            try:
                fn_name = call.function.name
                args = json.loads(call.function.arguments)

                if fn_name == "add_to_watchlist":

                    memory.add_to_watchlist(
                        telegram_id,
                        args["symbol"],
                        args.get("note", "")
                    )

                    result = {
                        "status": f"Added {args['symbol']} to watchlist"
                    }

                else:

                    result = TOOL_FUNCTIONS[fn_name](args)

            except Exception as e:

                # Prevent a broken external API/tool from crashing the bot.
                print(f"Tool error: {e}")

                result = {
                    "error": (
                        "The requested financial data could not be "
                        "retrieved right now."
                    )
                }

            messages.append({
                "role": "tool",
                "tool_call_id": call.id,
                "content": json.dumps(
                    result,
                    default=str
                ),
            })

    # Save both turns to memory.
    memory.save_message(
        telegram_id,
        "user",
        user_message
    )

    memory.save_message(
        telegram_id,
        "assistant",
        final_text
    )

    return final_text