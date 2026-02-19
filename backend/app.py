from flask import Flask, request, jsonify, send_from_directory
from flask_cors import CORS
import joblib
import os

# 🔹 IMPORTANT: absolute import (utils is inside backend/)
from backend.utils import validate_input, rank_exoplanets

# 🔹 NEW: dynamic model loading
from huggingface_hub import hf_hub_download

app = Flask(__name__)
CORS(app)

# ===============================
# MODEL LOADING (DYNAMIC)
# ===============================

MODEL_PATH = hf_hub_download(
    repo_id="Janhvi01/exohabit-model",   # 👈 your HF model repo
    filename="best_exohabit_model.pkl"
)

model = joblib.load(MODEL_PATH)

# ===============================
# ROUTES (UNCHANGED LOGIC)
# ===============================

@app.route("/", methods=["GET"])
def home():
    return jsonify({
        "status": "success",
        "message": "ExoHabitAI Backend API is running"
    })

@app.route("/ui")
def serve_frontend():
    return send_from_directory("../frontend", "index.html")

@app.route("/predict", methods=["POST"])
def predict():
    data = request.get_json()

    valid, df = validate_input(data)
    if not valid:
        return jsonify({"status": "error", "message": df}), 400

    prediction = model.predict(df)[0]
    probability = model.predict_proba(df)[0][1]

    return jsonify({
        "status": "success",
        "prediction": "Habitable" if prediction == 1 else "Not Habitable",
        "confidence_score": round(float(probability), 4)
    })

@app.route("/rank", methods=["POST"])
def rank():
    data = request.get_json()

    if "planets" not in data:
        return jsonify({"status": "error", "message": "Missing planets list"}), 400

    ranked = rank_exoplanets(data["planets"], model)
    return jsonify({
        "status": "success",
        "ranked_exoplanets": ranked
    })

@app.route("/<path:path>")
def serve_static(path):
    return send_from_directory("../frontend", path)

if __name__ == "__main__":
    app.run(debug=False)
