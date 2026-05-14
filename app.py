"""
ai-testgen — End-to-end AI app: user stories → test cases & test descriptions
via fine-tuned T5 and Qwen, integrated in Flask with real-time inference.
"""

from __future__ import annotations

import os
import sys
from pathlib import Path

from dotenv import load_dotenv

ROOT = Path(__file__).resolve().parent
# Default: do not override variables already set in the shell (e.g. PORT=5001 python app.py).
load_dotenv(ROOT / ".env", override=False)
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from flask import Flask, jsonify, render_template, request


def create_app() -> Flask:
    app = Flask(__name__)
    secret = (
        os.getenv("FLASK_SECRET_KEY")
        or os.getenv("SECRET_KEY")
        or "change-me-ai-testgen"
    )
    app.secret_key = secret

    @app.route("/")
    def index():
        return render_template("index.html")

    @app.post("/api/generate")
    def api_generate():
        # Import here so the web UI /health and "/" load fast; PyTorch + transformers
        # first import can take 30–120s on cold start.
        from services.runner import run

        data = request.get_json(silent=True) or {}
        story = str(data.get("story", "") or "")
        engine = str(data.get("engine", "t5") or "t5")
        try:
            result = run(story=story, engine=engine)
        except ValueError as exc:
            return jsonify({"error": str(exc)}), 400
        except Exception as exc:  # noqa: BLE001
            return jsonify({"error": f"generation failed: {exc!s}"}), 502
        return jsonify(result)

    @app.get("/health")
    def health():
        return jsonify({"status": "ok"})

    return app


app = create_app()

if __name__ == "__main__":
    debug = os.getenv("FLASK_DEBUG", "1").strip() == "1"
    port = int(os.getenv("PORT", "5000"))
    # Helpful when Flask runs in WSL but the browser is on Windows — if localhost
    # does not load, open http://<WSL_IP>:PORT (run `hostname -I` in WSL).
    print(f"\nai-testgen → http://127.0.0.1:{port}/  (health: /health)\n")
    app.run(
        host="0.0.0.0",
        port=port,
        debug=debug,
        threaded=True,
        use_reloader=debug,
    )
