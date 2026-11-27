"""Load the local course baselines and score a selected respiratory cycle."""

from pathlib import Path

import joblib
import numpy as np
import torch

from respiratory import LABELS, MODEL_VERSION
from respiratory.features import cnn_features, logmel_db, mfcc_features, prepare_audio
from respiratory.models import RespiratoryCNN, cnn_logits
from respiratory.quality import screen_input
from respiratory.review import REVIEW_VERSION, rank_score, risk_features

SVM_FILENAME = "mfcc_svm.joblib"
CNN_FILENAME = "logmel_cnn.pt"


def load_models(model_dir: Path) -> dict:
    model_dir = Path(model_dir)
    svm = joblib.load(model_dir / SVM_FILENAME)
    checkpoint = torch.load(model_dir / CNN_FILENAME, map_location="cpu", weights_only=True)
    if checkpoint["model_version"] != MODEL_VERSION or tuple(checkpoint["labels"]) != LABELS:
        raise ValueError("CNN 模型版本或类别顺序与程序不一致。")
    cnn = RespiratoryCNN()
    cnn.load_state_dict(checkpoint["weights"])
    return {"SVM": svm, "CNN": cnn.eval()}


def predict_features(logmel: np.ndarray, model_name: str, model) -> dict:
    if model_name == "SVM":
        x = mfcc_features(logmel)[None]
        decision = model.decision_function(x)[0]
        scores = {LABELS[i]: float(score) for i, score in zip(model.classes_, decision)}
        label = LABELS[model.predict(x)[0]]
        score_type = "decision_margin"
    elif model_name == "CNN":
        x = cnn_features(logmel)[None]
        probabilities = cnn_logits(model, x)[0].softmax(0).numpy()
        scores = dict(zip(LABELS, probabilities.tolist()))
        label = LABELS[probabilities.argmax()]
        score_type = "softmax"
    else:
        raise ValueError(f"Unsupported model: {model_name}")
    return {"label": label, "scores": scores, "score_type": score_type}


def predict(samples: np.ndarray, sample_rate: int, models: dict) -> dict:
    logmel = logmel_db(prepare_audio(samples, sample_rate))
    return {name: predict_features(logmel, name, model) for name, model in models.items()}


def analyze(samples: np.ndarray, sample_rate: int, models: dict, review: dict | None = None) -> dict:
    """Screen the effective input and, when configured, use a frozen review rule."""
    raw = np.asarray(samples, dtype=np.float32)
    prepared = prepare_audio(raw, sample_rate)
    quality = screen_input(raw, prepared, sample_rate)
    decision = {"state": quality["state"], "reason": quality["reason"],
                "score": None, "threshold": None, "policy": None}
    prediction = None
    if quality["state"] == "valid":
        logmel = logmel_db(prepared)
        prediction = {name: predict_features(logmel, name, model) for name, model in models.items()}
        decision["state"] = "classified"
        if review is not None:
            if review["version"] != REVIEW_VERSION:
                raise ValueError("Review policy version is incompatible.")
            decision["policy"] = review["version"]
            cnn, svm = prediction["CNN"], prediction["SVM"]
            if cnn["label"] == "Normal":
                p = np.asarray([[cnn["scores"][label] for label in LABELS]], dtype=np.float32)
                margins = np.array([[svm["scores"][label] for label in LABELS]])
                evidence = risk_features(p, margins, np.array([LABELS.index(svm["label"])]))
                score = float(rank_score(review["ranker"], evidence)[0])
                decision.update(score=score, threshold=review["threshold"])
                if score >= review["threshold"]:
                    decision.update(state="review", reason="normal_review_score")
    return {"quality": quality, "decision": decision, "prediction": prediction}
