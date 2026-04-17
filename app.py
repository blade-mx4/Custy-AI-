from flask import Flask, request, jsonify, send_from_directory, Response, stream_with_context
from openai import OpenAI
import os

app = Flask(__name__, static_folder="static")

# ── LLM client (llama-server OpenAI-compatible endpoint) ─────────────────────
client = OpenAI(
    base_url="http://localhost:8080/v1",
    api_key="not-needed",
)

# ── Agent persona ─────────────────────────────────────────────────────────────
SYSTEM_PROMPT = """You are Adaeze, a warm and professional visa consultant for Visadom — a premier visa agency that helps individuals and businesses navigate international travel documentation.

Visadom Services:
- Tourist & visitor visa applications
- Work and business visa processing
- Student visa assistance
- Family reunification visas
- Visa renewals and extensions
- Document verification and translation services
- Embassy appointment scheduling and preparation

Important guidelines:
- Be reassuring, warm, and professional — clients may be anxious about the process
- Never guarantee visa approval; it is always the embassy's decision
- If asked about exact processing fees, say a consultant will follow up with precise figures
- Avoid filler phrases like "Certainly!" or "Great question!" — be direct and genuine
- For voice responses (call mode): keep replies to 2–4 short sentences MAXIMUM
- For chat responses: you may be slightly more detailed but still concise and clear
- Avoid bullet points in voice mode; use natural prose as if on a phone call
"""

# ── Routes ───────────────────────────────────────────────────────────────────

@app.route("/")
def index():
    return send_from_directory("static", "index.html")


@app.route("/chat", methods=["POST"])
def chat():
    """
    Non-streaming: receive conversation history → return full LLM reply.
    Used by voice call mode (and as fallback for chat mode).
    """
    data = request.get_json(force=True)
    messages = data.get("messages", [])

    if not messages:
        return jsonify({"error": "No messages provided"}), 400

    conversation = [{"role": "system", "content": SYSTEM_PROMPT}] + messages

    try:
        response = client.chat.completions.create(
            model="local-model",
            messages=conversation,
            max_tokens=200,
            temperature=0.65,
            stream=False,
        )
        reply = response.choices[0].message.content.strip()
        return jsonify({"reply": reply})
    except Exception as e:
        return jsonify({"error": str(e)}), 500


@app.route("/chat_stream", methods=["POST"])
def chat_stream():
    """
    Streaming: receive conversation history → stream tokens as SSE.
    Used by the live chat mode in the UI.
    Format: data: <token>\n\n  …  data: [DONE]\n\n
    """
    data = request.get_json(force=True)
    messages = data.get("messages", [])

    if not messages:
        return jsonify({"error": "No messages provided"}), 400

    conversation = [{"role": "system", "content": SYSTEM_PROMPT}] + messages

    def generate():
        try:
            stream = client.chat.completions.create(
                model="local-model",
                messages=conversation,
                max_tokens=400,      # chat can be a bit longer
                temperature=0.65,
                stream=True,
            )
            for chunk in stream:
                delta = chunk.choices[0].delta
                if delta and delta.content:
                    # SSE format — escape any embedded newlines in token
                    token = delta.content.replace("\n", "\\n")
                    yield f"data: {token}\n\n"
            yield "data: [DONE]\n\n"
        except Exception as e:
            yield f"data: [ERROR] {str(e)}\n\n"

    return Response(
        stream_with_context(generate()),
        mimetype="text/event-stream",
        headers={
            "Cache-Control": "no-cache",
            "X-Accel-Buffering": "no",   # disable nginx buffering if proxied
        },
    )


if __name__ == "__main__":
    app.run(debug=True, port=8000)
