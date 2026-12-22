"""Model loading and an explainable simulator-only driving policy."""

from pathlib import Path
import json

import joblib
import numpy as np

from features import FEATURE_NAMES, FREQUENCIES, features_from_telemetry


ROOT = Path(__file__).resolve().parents[1]


class ModelStore:
    def __init__(self):
        self.manifest = json.loads((ROOT / "results" / "model_manifest.json").read_text(encoding="utf-8"))
        self.metrics = json.loads((ROOT / "results" / "model_metrics.json").read_text(encoding="utf-8"))
        self.models = {}
        if self.manifest["feature_names"] != FEATURE_NAMES:
            raise ValueError("Training and runtime feature definitions differ.")

    def predict(self, task, history, frequency, algorithm="best"):
        vector = features_from_telemetry(history, frequency)
        if vector is None:
            return None
        entry = self.manifest["tasks"][task]["frequencies"][str(frequency)]
        selected = "linear" if task == "speed" else (entry["best"] if algorithm == "best" else algorithm)
        if selected not in entry["models"]:
            selected = entry["best"]
        filename = entry["models"][selected]
        if filename not in self.models:
            self.models[filename] = joblib.load(ROOT / "models" / filename)
        model = self.models[filename]
        vector = vector.reshape(1, -1)
        if task == "speed":
            estimate = max(0.0, float(model.predict(vector)[0]))
            return {"task": task, "algorithm": selected, "frequency": frequency, "speed_kmh": round(estimate * 3.6, 2)}

        probabilities = model.predict_proba(vector)[0]
        labels = self.manifest["tasks"][task]["label_names"]
        values = [{"id": int(cls), "label": labels[str(int(cls))], "probability": round(float(prob), 5)}
                  for cls, prob in zip(model.classes_, probabilities)]
        winner = max(values, key=lambda item: item["probability"])
        return {"task": task, "algorithm": selected, "frequency": frequency,
                "label": winner["label"], "class_id": winner["id"], "confidence": winner["probability"], "probabilities": values}

    def predict_all(self, history, scenario, frequency, algorithm):
        maneuver_task = "turn" if scenario == "urban" else "lane"
        return {"maneuver": self.predict(maneuver_task, history, frequency, algorithm),
                "stop": self.predict("stop", history, frequency, algorithm),
                "speed": self.predict("speed", history, frequency, algorithm)}


def class_probability(prediction, class_id):
    if prediction is None:
        return 0.0
    return next((row["probability"] for row in prediction.get("probabilities", []) if row["id"] == class_id), 0.0)


def driving_decision(*, ego_speed, target_speed_kmh, signal, signal_distance, leader_gap, leader_speed,
                     target_lateral, target_forward, predictions, weather):
    """Choose a speed advisory in the simulator; CARLA maintains its own steering/control."""
    desired = max(0.0, float(target_speed_kmh)) / 3.6
    signal_hazard = signal in {"Red", "Yellow"} and signal_distance is not None and 0 <= signal_distance <= 35
    safe_gap = max(5.0, ego_speed * 1.7)
    gap_hazard = leader_gap is not None and leader_gap < safe_gap

    maneuver = predictions.get("maneuver")
    toward_class = 1 if target_lateral is not None and target_lateral > 1.2 else 2 if target_lateral is not None and target_lateral < -1.2 else 0
    lane_probability = class_probability(maneuver, toward_class) if maneuver and maneuver["task"] == "lane" and toward_class else 0.0
    cut_in = target_forward is not None and -4 <= target_forward <= 40 and lane_probability >= 0.60
    stop_probability = class_probability(predictions.get("stop"), 1)
    stop_risk = target_forward is not None and 0 < target_forward <= 35 and target_lateral is not None and abs(target_lateral) < 2.0 and stop_probability >= 0.65
    weather_factor = {"clear": 1.0, "rain": 0.75, "fog": 0.65, "night": 0.80}.get(weather, 1.0)
    weather_risk = weather_factor < 1.0

    rules = [
        {"name": "Trafik sinyali", "active": signal_hazard, "detail": f"{signal} · {signal_distance:.1f} m" if signal_distance is not None else "Aktif sinyal yok"},
        {"name": "Takip mesafesi", "active": gap_hazard, "detail": f"{leader_gap:.1f} m / hedef {safe_gap:.1f} m" if leader_gap is not None else "Önde araç yok"},
        {"name": "Şerit değiştirme riski", "active": cut_in, "detail": f"Ego şeridine doğru tahmin: %{lane_probability*100:.1f}"},
        {"name": "Durma tahmini", "active": stop_risk, "detail": f"Durma olasılığı: %{stop_probability*100:.1f}"},
        {"name": "Hava koşulu", "active": weather_risk, "detail": f"Test hız katsayısı: {weather_factor:.2f}"},
    ]

    if signal_hazard:
        action, reason, target = "DUR", "Kırmızı veya sarı trafik sinyali yaklaşımda etkin.", 0.0
    elif gap_hazard:
        action, reason = "TAKİP ET", "Öndeki araçla ölçülen mesafe takip eşiğinin altında."
        target = max(0.0, min(desired, float(leader_speed or 0), ego_speed - 0.8))
    elif cut_in:
        action, reason = "YAVAŞLA", "Yan araç için ego şeridine geçiş olasılığı eşik üzerinde."
        target = max(0.0, min(desired, ego_speed - 1.5))
    elif stop_risk:
        action, reason = "YAVAŞLA", "Öndeki takip edilen araç için bir saniye içinde durma olasılığı yüksek."
        target = max(0.0, min(desired, ego_speed - 1.5))
    elif weather_risk:
        action, reason, target = "TEMKİNLİ İLERLE", "Seçilen hava koşulu için test hız katsayısı uygulandı.", desired * weather_factor
    else:
        action, reason, target = "ROTA TAKİBİ", "Trafik sinyali, takip mesafesi ve tahmin kuralları normal.", desired

    target = min(target, desired * weather_factor)
    return {"action": action, "reason": reason, "target_speed_mps": round(target, 3),
            "target_speed_kmh": round(target * 3.6, 2), "rules": rules}
