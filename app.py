
import os
import uuid
from modules.eda_engine import EDAEngine
from modules.llm_service import LLMService

from flask import (
    Flask,
    jsonify,
    render_template,
    request,
    redirect,
    url_for,
    flash,
    session
)

from werkzeug.utils import secure_filename
from werkzeug.exceptions import RequestEntityTooLarge

from config import Config

from modules.data_loader import DataLoader
from modules.profiling import DataProfiler
from modules.preprocessing import DataPreprocessor


app = Flask(__name__)
app.config.from_object(Config)

os.makedirs(app.config["UPLOAD_FOLDER"], exist_ok=True)


def get_current_dataset():

    filename = session.get("dataset_filename")

    if not filename:
        return None, None

    # Only accept generated UUID filenames
    try:
        file_id, extension = filename.rsplit(".", 1)

        uuid.UUID(hex=file_id)

        if extension.lower() not in Config.ALLOWED_EXTENSIONS:
            return None, None

    except (ValueError, AttributeError):
        return None, None

    file_path = os.path.join(
        app.config["UPLOAD_FOLDER"],
        filename
    )

    if not os.path.isfile(file_path):
        return None, None

    return filename, file_path


@app.route("/")
def home():

    return render_template("index.html")


@app.route("/dashboard")
def dashboard():

    filename, file_path = get_current_dataset()

    if not file_path:

        return render_template(
            "dashboard.html",
            profile=None
        )

    try:

        df = DataLoader.load_dataset(file_path)

        profile = DataProfiler.generate_profile(df)

        return render_template(
            "dashboard.html",
            profile=profile,
            original_filename=session.get(
                "original_filename",
                "Dataset"
            )
        )

    except Exception as error:

        app.logger.exception("Dataset profiling failed")

        flash(str(error), "danger")

        return render_template(
            "dashboard.html",
            profile=None
        )


@app.route("/upload", methods=["POST"])
def upload_file():

    if "dataset" not in request.files:

        flash("Please select a dataset.", "danger")

        return redirect(url_for("home"))

    file = request.files["dataset"]

    if not file.filename:

        flash("No file selected.", "warning")

        return redirect(url_for("home"))

    original_filename = secure_filename(file.filename)

    if not original_filename or "." not in original_filename:

        flash("Invalid filename.", "danger")

        return redirect(url_for("home"))

    extension = original_filename.rsplit(".", 1)[1].lower()

    if extension not in Config.ALLOWED_EXTENSIONS:

        flash(
            "Upload only CSV, XLSX or XLS files.",
            "danger"
        )

        return redirect(url_for("home"))

    unique_filename = f"{uuid.uuid4().hex}.{extension}"

    file_path = os.path.join(
        app.config["UPLOAD_FOLDER"],
        unique_filename
    )

    try:

        file.save(file_path)

        # Validate actual contents before accepting upload
        df = DataLoader.load_dataset(file_path)

        # Apply non-destructive normalization for profiling
        df = DataPreprocessor.clean_column_names(df)

        session["dataset_filename"] = unique_filename

        session["original_filename"] = original_filename

        flash(
            f"Dataset uploaded successfully! "
            f"{len(df)} rows and {len(df.columns)} columns detected.",
            "success"
        )

        return redirect(url_for("dashboard"))

    except Exception as error:

        # Remove invalid or unreadable uploaded files
        if os.path.exists(file_path):
            os.remove(file_path)

        app.logger.exception("Upload validation failed")

        flash(
            f"Unable to process this dataset: {str(error)}",
            "danger"
        )

        return redirect(url_for("home"))


@app.route("/data-explorer")
def data_explorer():

    filename, file_path = get_current_dataset()

    if not file_path:

        flash("Upload a dataset first.", "warning")

        return redirect(url_for("home"))

    try:

        df = DataLoader.load_dataset(file_path)

        df = DataPreprocessor.clean_column_names(df)

        preview = df.head(50).copy()

        preview = preview.astype(object).where(
            preview.notna(),
            None
        )

        return render_template(
            "data_explorer.html",
            columns=list(df.columns),
            records=preview.to_dict(orient="records"),
            total_rows=len(df)
        )

    except Exception:

        app.logger.exception("Data explorer failed")

        flash("Unable to display dataset.", "danger")

        return redirect(url_for("dashboard"))


@app.route("/clear-dataset", methods=["POST"])
def clear_dataset():

    filename, file_path = get_current_dataset()

    if file_path and os.path.exists(file_path):

        os.remove(file_path)

    session.pop("dataset_filename", None)

    session.pop("original_filename", None)

    flash("Dataset removed successfully.", "success")

    return redirect(url_for("home"))


@app.errorhandler(RequestEntityTooLarge)
def handle_large_file(error):

    flash(
        "File size exceeds the maximum limit of 20 MB.",
        "danger"
    )

    return redirect(url_for("home"))


@app.errorhandler(404)
def page_not_found(error):

    return render_template("index.html"), 404

@app.route("/eda")
def eda_page():

    filename, file_path = get_current_dataset()

    if not file_path:

        flash("Please upload a dataset first.", "warning")

        return redirect(url_for("home"))

    return render_template("eda.html")

@app.route("/api/eda", methods=["GET"])
def api_eda():

    filename, file_path = get_current_dataset()

    if not file_path:

        return {
            "success": False,
            "error": "No dataset uploaded."
        }, 400

    try:

        # Load dataset
        df = DataLoader.load_dataset(file_path)

        # Normalize column names
        df = DataPreprocessor.clean_column_names(df)

        # Execute EDA engine
        results = EDAEngine.analyze(df)

        return {
            "success": True,
            "data": results
        }

    except Exception:

        app.logger.exception("EDA analysis failed")

        return {
            "success": False,
            "error": "Unable to perform EDA. Check the dataset and server logs."
        }, 500


# ==========================================
# PHASE 4: AI ANALYST ROUTES
# ==========================================

@app.route("/ai-analyst")
def ai_analyst_page():

    filename, file_path = get_current_dataset()

    if not file_path:

        flash("Please upload a dataset first.", "warning")

        return redirect("/")

    return render_template(
        "ai_analyst.html",
        filename=filename
    )


@app.route("/api/chat", methods=["POST"])
def ai_analyst_chat():

    filename, file_path = get_current_dataset()

    if not file_path:

        return jsonify({
            "success": False,
            "error": "Please upload a dataset first."
        }), 400

    data = request.get_json(silent=True) or {}

    question = data.get("question", "")

    history = data.get("history", [])

    if not isinstance(question, str) or not question.strip():

        return jsonify({
            "success": False,
            "error": "Please enter a question."
        }), 400

    if len(question) > 2000:

        return jsonify({
            "success": False,
            "error": "Question is too long. Maximum 2000 characters."
        }), 400

    if not isinstance(history, list):

        history = []

    try:

        # Load the current uploaded dataset
        df = DataLoader.load_dataset(file_path)

        # Standardize column names
        df = DataPreprocessor.clean_column_names(df)

        # Keep tool outputs separate for this request
        output_store = {}

        # Execute the LangChain agent
        result = LLMService.ask_question(
            df=df,
            question=question.strip(),
            history=history,
            output_store=output_store
        )

        return jsonify({
            "success": True,
            "answer": result["answer"],
            "chart": result["chart"],
            "table": result["table"]
        })

    except Exception:

        app.logger.exception(
            "AI Analyst request failed"
        )

        return jsonify({
            "success": False,
            "error": (
                "The AI analysis could not be completed. "
                "Check your API key, model configuration "
                "and server logs."
            )
        }), 500




@app.route("/api/report/download")
def download_analysis_report():
    filename, file_path = get_current_dataset()
    if not file_path:
        return jsonify({"success": False, "error": "Upload a dataset first."}), 400
    try:
        import io
        import json
        from datetime import datetime, timezone
        df = DataLoader.load_dataset(file_path)
        df = DataPreprocessor.clean_column_names(df)
        report = {
            "generated_at_utc": datetime.now(timezone.utc).isoformat(),
            "source_file": session.get("original_filename", filename),
            "profile": DataProfiler.generate_profile(df),
            "eda": EDAEngine.analyze(df),
        }
        buffer = io.BytesIO(json.dumps(report, indent=2, default=str).encode("utf-8"))
        from flask import send_file
        return send_file(
            buffer,
            mimetype="application/json",
            as_attachment=True,
            download_name="ai_analyst_report.json",
        )
    except Exception:
        app.logger.exception("Report generation failed")
        return jsonify({"success": False, "error": "Could not generate report."}), 500


# ==========================================
# MACHINE LEARNING LAB
# ==========================================

@app.route("/ml-lab")
def ml_lab_page():
    filename, file_path = get_current_dataset()
    if not file_path:
        flash("Upload a dataset first.", "warning")
        return redirect(url_for("home"))
    df = DataLoader.load_dataset(file_path)
    df = DataPreprocessor.clean_column_names(df)
    return render_template(
        "ml_lab.html",
        columns=list(df.columns),
        filename=session.get("original_filename", filename),
    )


@app.route("/api/ml/train", methods=["POST"])
def api_ml_train():
    filename, file_path = get_current_dataset()
    if not file_path:
        return jsonify({"success": False, "error": "Upload a dataset first."}), 400

    payload = request.get_json(silent=True) or {}
    target = payload.get("target")
    features = payload.get("features")
    task = payload.get("task", "classification")
    model_name = payload.get("model", "random_forest")
    test_size = payload.get("test_size", 0.2)

    if not isinstance(target, str) or not target:
        return jsonify({"success": False, "error": "Select a target column."}), 400
    if not isinstance(features, list) or not features:
        return jsonify({"success": False, "error": "Select at least one feature column."}), 400
    if len(features) > 30:
        return jsonify({"success": False, "error": "Select no more than 30 feature columns."}), 400

    try:
        df = DataLoader.load_dataset(file_path)
        df = DataPreprocessor.clean_column_names(df)
        from modules.ml_engine import MLEngine
        result = MLEngine.train(
            df=df,
            target=target,
            features=features,
            task=task,
            model_name=model_name,
            test_size=test_size,
        )
        return jsonify({"success": True, "result": result})
    except ValueError as error:
        return jsonify({"success": False, "error": str(error)}), 400
    except Exception:
        app.logger.exception("ML training failed")
        return jsonify({
            "success": False,
            "error": "Model training failed. Check the server logs and selected columns."
        }), 500


if __name__ == "__main__":

    app.run(
        host="127.0.0.1",
        port=5000,
        debug=True
    )
