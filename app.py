"""Loopback-only web interface for Chart to Text."""

import argparse
import csv
import json
from base64 import b64encode
from functools import lru_cache
from io import BytesIO, StringIO
from pathlib import Path
import re
from threading import Lock
from urllib.parse import urlsplit
from urllib.request import Request, urlopen

from flask import Flask, jsonify, render_template, request

from chart_pipeline import (
    DEFAULT_MODEL_ID,
    chart_families,
    decode_screenshot,
    describe_chart,
    error_detail,
    load_qwen,
    run_extraction,
    table_columns,
    table_records,
)

EXAMPLE_PATH = Path(__file__).parent / "static" / "example-orders.png"


def llama_reader(address):
    """Adapt a local llama.cpp vision server to the notebook reader interface."""
    parsed = urlsplit(address)
    if (parsed.scheme != "http" or parsed.hostname not in {"127.0.0.1", "localhost", "::1"}
            or parsed.path not in ("", "/") or parsed.username or parsed.query or parsed.fragment):
        raise ValueError("Use a local server address such as http://127.0.0.1:8080.")
    endpoint = address.rstrip("/") + "/v1/chat/completions"

    def ask(image, prompt):
        buffer = BytesIO()
        image.save(buffer, format="PNG")
        encoded = b64encode(buffer.getvalue()).decode("ascii")
        body = {
            "temperature": 0,
            "max_tokens": 1800,
            "messages": [{"role": "user", "content": [
                {"type": "image_url", "image_url": {"url": f"data:image/png;base64,{encoded}"}},
                {"type": "text", "text": prompt},
            ]}],
        }
        call = Request(endpoint, json.dumps(body).encode("utf-8"),
                       headers={"Content-Type": "application/json"})
        with urlopen(call, timeout=360) as response:
            return json.load(response)["choices"][0]["message"]["content"]

    return ask


def create_app(model_id=DEFAULT_MODEL_ID, load_in_4bit=False, reader=None):
    app = Flask(__name__)
    app.config["MAX_CONTENT_LENGTH"] = 20 * 1024 * 1024
    inference_lock = Lock()

    @lru_cache(maxsize=1)
    def get_reader():
        if reader is not None:
            return reader, None
        try:
            return load_qwen(model_id, load_in_4bit), None
        except ModuleNotFoundError as error:
            detail = f"Python module {error.name!r} is missing."
        except Exception as error:
            detail = error_detail(error)
        return None, f"Could not load {model_id}. {detail}"

    @app.get("/")
    def index():
        return render_template("index.html")

    @app.errorhandler(413)
    def too_large(_error):
        return jsonify(error="This upload exceeds 20 MB. Choose a smaller PNG or JPEG."), 413

    @app.post("/analyze")
    def analyze():
        family = request.form.get("chart_type")
        if family not in chart_families.values():
            return jsonify(error="Choose Bar/column or Line."), 400
        files = request.files.getlist("chart")
        is_example = request.form.get("example") == "1"
        if (is_example and files) or (not is_example and len(files) != 1):
            return jsonify(error="Choose exactly one PNG or JPEG screenshot."), 400
        if is_example and family != "Bar/column":
            return jsonify(error="The fictional example is a column chart. Choose Bar/column."), 400
        try:
            image = decode_screenshot(EXAMPLE_PATH.read_bytes() if is_example else files[0].read())
        except ValueError as error:
            return jsonify(error=str(error)), 400

        model_notes = []

        def ask_model(image, prompt):
            active_reader, unavailable = get_reader()
            if unavailable:
                model_notes.append(unavailable)
                raise RuntimeError(unavailable)
            try:
                return active_reader(image, prompt)
            except Exception as error:
                model_notes.append(f"Qwen could not finish this reading. {error_detail(error)}")
                raise

        # OCR and inference are shared by all requests in this local process.
        with inference_lock:
            chart, message = run_extraction(
                image, family, chart_reader=ask_model, model_message="Qwen is unavailable.",
            )
        if message or chart["read_status"] != "ok":
            reason = message or " ".join(chart["warnings"])
            return jsonify(error=model_notes[0] if model_notes else reason), 422

        intro, takeaway = describe_chart(chart)
        rows = table_records(chart)
        columns = table_columns
        if chart["unit"]:
            columns += ("Unit",)
            rows = [{**row, "Unit": chart["unit"]} for row in rows]
        csv_buffer = StringIO(newline="")
        writer = csv.DictWriter(csv_buffer, fieldnames=columns)
        writer.writeheader()
        writer.writerows(rows)

        blanks = sum(row["value"] is None for row in chart["rows"])
        observation = ""
        uncertainty = ""
        if blanks:
            observation = next((line for line in chart["visual_observations"]
                                if not re.search(r"\d|[%$€£¥]", line)), "")
            uncertainty = ("One value could not be read or estimated. Its cell is blank." if blanks == 1
                           else f"{blanks} values could not be read or estimated. Their cells are blank.")
        return jsonify(
            description=intro, takeaway=takeaway, uncertainty=uncertainty,
            observation=observation, notes=chart["warnings"], model_note=" ".join(model_notes),
            columns=columns, rows=rows, csv=csv_buffer.getvalue(), example=is_example,
        )

    return app


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--port", type=int, default=7860)
    parser.add_argument("--model-id", default=DEFAULT_MODEL_ID)
    parser.add_argument("--load-in-4bit", action="store_true")
    parser.add_argument("--llama-url", help="Optional locally running Qwen GGUF server")
    args = parser.parse_args()
    try:
        reader = llama_reader(args.llama_url) if args.llama_url else None
    except ValueError as error:
        parser.error(str(error))
    app = create_app(args.model_id, args.load_in_4bit, reader)
    app.run(host="127.0.0.1", port=args.port, debug=False, use_reloader=False)


if __name__ == "__main__":
    main()
