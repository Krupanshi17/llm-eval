# eval_io.py
# Just some helpers to read the chat + context files.

import json


def load_json(path):
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def parse_inputs(chat_path, ctx_path):
    chat = load_json(chat_path)
    ctx = load_json(ctx_path)

    turns = chat.get("conversation_turns", [])

    # find last user + last bot msg
    user_msg = ""
    user_ts = None
    bot_msg = ""
    bot_ts = None

    for t in reversed(turns):
        if not user_msg and t.get("role") == "User":
            user_msg = t.get("message", "")
            user_ts = t.get("created_at")
        if not bot_msg and t.get("role") == "AI/Chatbot":
            bot_msg = t.get("message", "")
            bot_ts = t.get("created_at")
        if user_msg and bot_msg:
            break

    # collect context chunks (text only)
    chunks_raw = ctx.get("data", {}).get("vector_data", [])
    chunks = []
    for c in chunks_raw:
        chunks.append({
            "id": c.get("id"),
            "text": c.get("text", "")
        })

    out = {
        "chat_id": chat.get("chat_id"),
        "user_text": user_msg,
        "assistant_text": bot_msg,
        "user_timestamp": user_ts,
        "assistant_timestamp": bot_ts
    }

    return out, chunks
