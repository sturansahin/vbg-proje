"""Exercise real-model inference, recorded scenarios, simulated rules and CARLA capability."""

import json
from pathlib import Path

import joblib
import numpy as np

from dashboard import DEFAULT_CONFIG
from runtime import ModelStore
from simulators import ReplayEngine, ScenarioEngine, CarlaEngine


ROOT = Path(__file__).resolve().parents[1]
store = ModelStore()
for task in ("lane", "turn", "stop", "speed"):
    with np.load(ROOT / "data" / "cache" / "learning" / f"{task}.npz", allow_pickle=False) as examples:
        for frequency in (10, 5, 2):
            manifest = store.manifest["tasks"][task]["frequencies"][str(frequency)]
            model = joblib.load(ROOT / "models" / manifest["models"][manifest["best"]])
            result = model.predict(examples[f"X_{frequency}"][:5])
            assert len(result) == 5 and np.isfinite(result).all()
print("12 trained task/frequency model combinations load and predict.", flush=True)

replay = ReplayEngine(store)
for scenario in replay.scenarios:
    for frequency in (10, 5, 2):
        configuration = {**DEFAULT_CONFIG, "frequency": frequency, "replay_id": scenario["id"]}
        replay.reset(configuration)
        state = replay.state(configuration)
        assert state["predictions"]["maneuver"] is not None
        assert state["predictions"]["stop"] is not None
        assert state["predictions"]["speed"] is not None
print(f"{len(replay.scenarios)} real NGSIM recordings replay at all three frequencies.", flush=True)

configuration = {**DEFAULT_CONFIG, "frequency": 2, "density": 3}
scenario = ScenarioEngine(store, configuration)
for _ in range(32):
    state = scenario.step(configuration)
assert state["predictions"]["maneuver"] is not None
initial_x = scenario.target["x"]
scenario.trigger_maneuver("left")
for _ in range(32):
    state = scenario.step(configuration)
assert scenario.target["x"] < initial_x - 3.0
assert state["telemetry"]["history"] == 31
print("Interactive highway: target vehicle changes lanes and live inference remains available.", flush=True)

urban = {**configuration, "scenario": "urban", "signal": "red", "target_speed_kmh": 30, "density": 0}
scenario.reset(urban)
decisions = []
for _ in range(95):
    state = scenario.step(urban)
    decisions.append(state["decision"]["action"])
assert "DUR" in decisions
assert scenario.ego["y"] < scenario.intersection_y
green = {**urban, "signal": "green"}
before = scenario.ego["y"]
for _ in range(60):
    state = scenario.step(green)
assert scenario.ego["y"] > before
print("Interactive intersection: red signal stops the ego; green allows it to move again.", flush=True)

import carla
assert hasattr(carla.Client, "get_trafficmanager") and hasattr(carla.TrafficManager, "set_desired_speed")
assert hasattr(carla.TrafficManager, "set_route") and hasattr(carla.TrafficManager, "force_lane_change")
assert hasattr(carla.Vehicle, "get_traffic_light") and hasattr(carla.World, "tick")
engine = CarlaEngine(store)
assert hasattr(carla.World, "get_spectator") and hasattr(carla.Actor, "set_transform")
print("Native CARLA spectator control API is available.", flush=True)
carla_status = {"client": "0.9.16 imported", "api_methods": "available", "server_connected": False}
try:
    version = engine.connect("127.0.0.1", 2000)
    carla_status.update(server_connected=True, version=version)
except (RuntimeError, OSError) as error:
    carla_status["connection_error"] = str(error)
finally:
    engine.close()

(ROOT / "results" / "runtime_verification.json").write_text(json.dumps({"model_combinations": 12, "real_replay_scenarios": len(replay.scenarios),
    "interactive_lane_change": True, "red_green_policy_test": True, "spectator_api_available": True, "carla": carla_status}, ensure_ascii=False, indent=2), encoding="utf-8")
print("CARLA client API:", carla_status, flush=True)
