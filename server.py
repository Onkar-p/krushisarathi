"""
KrushiSarathi Flask backend.
Disease detection uses MobileNetV2 PyTorch checkpoint.
Yield prediction continues to use the existing joblib models.
"""

import os
import logging
from pathlib import Path

import joblib
import numpy as np
import torch
import torch.nn as nn
from PIL import Image
from flask import Flask, request, jsonify, render_template
from flask_cors import CORS
from torchvision import models, transforms

from government_schemes import GOVERNMENT_SCHEMES

try:
    from disease_info import DISEASE_INFO
except ImportError:
    DISEASE_INFO = {}

BASE_DIR = Path(__file__).resolve().parent
MODEL_DIR = Path(os.getenv("MODEL_DIR", str(BASE_DIR / "models")))

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

app = Flask(__name__, static_folder="static", template_folder="templates")
CORS(app, resources={r"/api/*": {"origins": "*"}})
app.logger.setLevel(logging.INFO)

# ---------------- DISEASE MODEL ----------------
disease_model = None
class_names = []
disease_transform = None
disease_model_error = None


def load_disease_model():
    global disease_model, class_names, disease_transform, disease_model_error

    checkpoint_path = MODEL_DIR / "disease_model_pytorch.pth"
    if not checkpoint_path.exists():
        disease_model_error = f"Model file not found: {checkpoint_path}"
        app.logger.warning(disease_model_error)
        return

    try:
        # Checkpoint contains tensors and simple Python values only.
        checkpoint = torch.load(
            checkpoint_path, map_location=DEVICE, weights_only=True
        )
        class_names = checkpoint["class_names"]
        img_size = int(checkpoint.get("img_size", 224))
        mean = checkpoint.get("mean", [0.485, 0.456, 0.406])
        std = checkpoint.get("std", [0.229, 0.224, 0.225])

        model = models.mobilenet_v2(weights=None)
        model.classifier = nn.Sequential(
            nn.Dropout(p=0.35),
            nn.Linear(model.last_channel, len(class_names))
        )
        model.load_state_dict(checkpoint["model_state_dict"])
        model.to(DEVICE)
        model.eval()

        disease_transform = transforms.Compose([
            transforms.Resize((img_size, img_size)),
            transforms.ToTensor(),
            transforms.Normalize(mean, std),
        ])

        disease_model = model
        disease_model_error = None
        app.logger.info("MobileNetV2 disease model loaded (%d classes).", len(class_names))

    except Exception as exc:
        disease_model = None
        disease_model_error = str(exc)
        app.logger.exception("Could not load disease model")


load_disease_model()


# ---------------- YIELD MODELS ----------------
def load_yield_models():
    names = {
        "model": "yield_model.joblib",
        "crop_encoder": "yield_crop_encoder.joblib",
        "soil_encoder": "yield_soil_encoder.joblib",
        "meta": "yield_meta.joblib",
    }
    paths = {key: MODEL_DIR / filename for key, filename in names.items()}
    if not all(path.exists() for path in paths.values()):
        app.logger.warning("One or more yield model files are missing.")
        return None, None, None, None

    try:
        return (
            joblib.load(paths["model"]),
            joblib.load(paths["crop_encoder"]),
            joblib.load(paths["soil_encoder"]),
            joblib.load(paths["meta"]),
        )
    except Exception:
        app.logger.exception("Could not load yield model files")
        return None, None, None, None


yield_model, crop_encoder, soil_encoder, yield_meta = load_yield_models()


@app.route("/")
def index():
    return render_template("index.html")


@app.route("/api/health", methods=["GET"])
def health():
    return jsonify({
        "status": "ok",
        "disease_model_loaded": disease_model is not None,
        "disease_model_error": disease_model_error,
        "yield_model_loaded": yield_model is not None,
        "device": str(DEVICE),
    }), 200


# ---------------- DISEASE DETECTION ----------------
@app.route("/api/detect-disease", methods=["POST"])
def detect_disease():
    if disease_model is None:
        return jsonify({
            "error": "MobileNetV2 disease model is not loaded.",
            "details": disease_model_error,
            "hint": "Train the model and place disease_model_pytorch.pth inside the models folder."
        }), 503

    if "image" not in request.files:
        return jsonify({"error": "Upload an image using the 'image' field."}), 400

    uploaded = request.files["image"]
    if not uploaded.filename:
        return jsonify({"error": "No image selected."}), 400

    try:
        image = Image.open(uploaded.stream).convert("RGB")
        tensor = disease_transform(image).unsqueeze(0).to(DEVICE)

        with torch.inference_mode():
            logits = disease_model(tensor)
            probabilities = torch.softmax(logits, dim=1)[0]
            top_count = min(5, len(class_names))
            top_probs, top_indices = torch.topk(probabilities, top_count)

        best_idx = int(top_indices[0].item())
        predicted_class = class_names[best_idx]
        confidence = float(top_probs[0].item() * 100)

        top5 = []
        for prob, idx in zip(top_probs, top_indices):
            label = class_names[int(idx.item())]
            top5.append({
                "class": label,
                "display_name": label.replace("___", " — ").replace("__", " — ").replace("_", " "),
                "confidence": round(float(prob.item() * 100), 2)
            })

        info = DISEASE_INFO.get(predicted_class, {})
        return jsonify({
            "prediction": predicted_class,
            "display_name": predicted_class.replace("___", " — ").replace("__", " — ").replace("_", " "),
            "confidence": round(confidence, 2),
            "top5": top5,
            "disease_info": info,
            "note": "Model prediction is an aid, not a confirmed diagnosis. Verify with an agricultural expert."
        }), 200

    except Exception as exc:
        app.logger.exception("Disease prediction failed")
        return jsonify({"error": str(exc)}), 500


# ---------------- GOVERNMENT SCHEMES ----------------
@app.route("/api/schemes", methods=["GET"])
def get_schemes():
    category = request.args.get("category", "")
    search = request.args.get("search", "").strip().lower()
    schemes = GOVERNMENT_SCHEMES

    if category:
        schemes = [s for s in schemes if s.get("category") == category]

    if search:
        schemes = [
            s for s in schemes
            if search in s.get("name", "").lower()
            or search in s.get("description", "").lower()
            or search in s.get("category", "").lower()
        ]

    categories = sorted({s.get("category", "") for s in GOVERNMENT_SCHEMES})
    return jsonify({"schemes": schemes, "categories": categories}), 200


# ---------------- YIELD METADATA ----------------
@app.route("/api/yield-meta", methods=["GET"])
def get_yield_meta():
    if yield_meta is None:
        return jsonify({"error": "Yield model metadata not loaded."}), 503
    return jsonify({
        "crops": yield_meta.get("crops", []),
        "soils": yield_meta.get("soils", [])
    }), 200


# ---------------- CROP YIELD PREDICTION ----------------
@app.route("/api/predict-yield", methods=["POST"])
def predict_yield():
    if yield_model is None:
        return jsonify({"error": "Yield model is not loaded."}), 503

    data = request.get_json(silent=True)
    if not isinstance(data, dict):
        return jsonify({"error": "Send a JSON request body."}), 400

    fields = [
        "crop", "soil", "temperature", "rainfall", "humidity",
        "ph", "nitrogen", "phosphorus", "potassium"
    ]
    missing = [field for field in fields if field not in data or data[field] is None]
    if missing:
        return jsonify({"error": "Missing required fields.", "missing_fields": missing}), 400

    try:
        crop = str(data["crop"]).strip()
        soil = str(data["soil"]).strip()

        if crop not in yield_meta["crops"]:
            return jsonify({"error": "Invalid crop.", "available_crops": yield_meta["crops"]}), 400
        if soil not in yield_meta["soils"]:
            return jsonify({"error": "Invalid soil.", "available_soils": yield_meta["soils"]}), 400

        values = [
            float(data["temperature"]), float(data["rainfall"]),
            float(data["humidity"]), float(data["ph"]),
            float(data["nitrogen"]), float(data["phosphorus"]),
            float(data["potassium"])
        ]
        if not np.isfinite(values).all():
            return jsonify({"error": "Numeric inputs must be finite."}), 400

        crop_encoded = crop_encoder.transform([crop])[0]
        soil_encoded = soil_encoder.transform([soil])[0]
        features = np.array([[crop_encoded, soil_encoded, *values]], dtype=float)
        predicted = max(0.0, float(yield_model.predict(features)[0]))

        importances = []
        if hasattr(yield_model, "feature_importances_"):
            names = yield_meta.get("feature_names", [
                "Crop", "Soil", "Temperature", "Rainfall", "Humidity",
                "pH", "Nitrogen", "Phosphorus", "Potassium"
            ])
            importances = [
                {"feature": name, "importance": round(float(score), 4)}
                for name, score in zip(names, yield_model.feature_importances_)
            ]
            importances.sort(key=lambda item: item["importance"], reverse=True)

        recommendations = []
        ph, nitrogen, phosphorus, potassium = values[3], values[4], values[5], values[6]
        rainfall, temperature = values[1], values[0]

        if ph < 5.5:
            recommendations.append({"type": "warning", "text": "Soil pH is acidic. Consider soil testing and locally recommended lime application."})
        elif ph > 8.0:
            recommendations.append({"type": "warning", "text": "Soil pH is alkaline. Get a soil test before selecting an amendment."})
        if nitrogen < 40:
            recommendations.append({"type": "info", "text": "Nitrogen is low relative to this application's simple threshold; confirm with a soil test."})
        if phosphorus < 20:
            recommendations.append({"type": "info", "text": "Phosphorus is low relative to this application's simple threshold; confirm with a soil test."})
        if potassium < 20:
            recommendations.append({"type": "info", "text": "Potassium is low relative to this application's simple threshold; confirm with a soil test."})
        if rainfall < 400:
            recommendations.append({"type": "warning", "text": "Rainfall is low; assess irrigation needs."})
        if temperature > 38:
            recommendations.append({"type": "warning", "text": "Temperature is high; consider locally suitable heat-tolerant varieties."})

        return jsonify({
            "status": "success",
            "predicted_yield": round(predicted, 2),
            "crop": crop,
            "soil": soil,
            "importances": importances,
            "recommendations": recommendations
        }), 200

    except (TypeError, ValueError) as exc:
        return jsonify({"error": f"Invalid input: {exc}"}), 400
    except Exception as exc:
        app.logger.exception("Yield prediction failed")
        return jsonify({"error": str(exc)}), 500


# ---------------- SOIL COMPARISON ----------------
@app.route("/api/compare-soils", methods=["POST"])
def compare_soils():
    if yield_model is None:
        return jsonify({"error": "Yield model is not loaded."}), 503

    data = request.get_json(silent=True) or {}
    crop = str(data.get("crop", "Rice")).strip()

    if crop not in yield_meta["crops"]:
        return jsonify({"error": "Invalid crop.", "available_crops": yield_meta["crops"]}), 400

    try:
        crop_encoded = crop_encoder.transform([crop])[0]
        results = []

        for soil in yield_meta["soils"]:
            soil_encoded = soil_encoder.transform([soil])[0]
            features = np.array([[
                crop_encoded, soil_encoded, 25.0, 800.0, 65.0,
                6.5, 60.0, 35.0, 35.0
            ]], dtype=float)
            value = max(0.0, float(yield_model.predict(features)[0]))
            results.append({"soil": soil, "yield": round(value, 2)})

        results.sort(key=lambda item: item["yield"], reverse=True)
        return jsonify({"status": "success", "crop": crop, "results": results}), 200

    except Exception as exc:
        app.logger.exception("Soil comparison failed")
        return jsonify({"error": str(exc)}), 500


if __name__ == "__main__":
    port = int(os.environ.get("PORT", 5000))
    print(f"KrushiSarathi backend starting on {DEVICE}; models: {MODEL_DIR}")
    app.run(host="0.0.0.0", port=port, debug=False)
