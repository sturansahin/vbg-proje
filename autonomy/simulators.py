"""Real NGSIM playback, interactive 2D policy test, and CARLA 0.9.16 adapter."""

from collections import deque
import json
import math
from pathlib import Path
import random
import socket

import numpy as np

from runtime import driving_decision


ROOT = Path(__file__).resolve().parents[1]
DT = 0.1
OWNED_PREFIX = "vbg_ngsim_"


def vehicle(role, identifier, x, y, speed, heading=0.0):
    return {"role": role, "id": identifier, "x": float(x), "y": float(y), "speed": float(speed),
            "heading": float(heading), "acceleration": 0.0, "length": 4.6, "width": 1.85}


def relative_position(origin, other):
    dx, dy = other["x"] - origin["x"], other["y"] - origin["y"]
    angle = origin["heading"]
    return dx * math.cos(angle) - dy * math.sin(angle), dx * math.sin(angle) + dy * math.cos(angle)


def nearest_leader(ego, others):
    choices = []
    for other in others:
        if other["id"] == ego["id"]:
            continue
        lateral, forward = relative_position(ego, other)
        if abs(lateral) < 1.8 and forward > 0.0 and forward < 150:
            choices.append((forward, other["speed"]))
    return min(choices) if choices else (None, None)


def history_row(actor, others):
    gap, _ = nearest_leader(actor, others)
    return {**{name: actor[name] for name in ("x", "y", "speed", "acceleration", "length", "width")},
            "gap": gap, "has_leader": gap is not None}


def advance(actor, desired_speed):
    previous = actor["speed"]
    actor["speed"] = max(0.0, previous + float(np.clip(desired_speed - previous, -4.0 * DT, 2.0 * DT)))
    actor["acceleration"] = (actor["speed"] - previous) / DT
    distance = actor["speed"] * DT
    actor["x"] += math.sin(actor["heading"]) * distance
    actor["y"] += math.cos(actor["heading"]) * distance


def display_actor(actor):
    return {name: actor[name] for name in ("role", "id", "x", "y", "speed", "heading", "length", "width")}


class ReplayEngine:
    def __init__(self, store):
        self.store = store
        self.scenarios = json.loads((ROOT / "results" / "replay_scenarios.json").read_text(encoding="utf-8"))
        self.reset({"replay_id": self.scenarios[0]["id"]})

    def reset(self, config):
        self.scenario = next((item for item in self.scenarios if item["id"] == config.get("replay_id")), self.scenarios[0])
        self.index = self.scenario["anchor"]
        self.finished = False

    def step(self, config):
        if self.index + 1 < len(self.scenario["records"]):
            self.index += 1
        else:
            self.finished = True
        return self.state(config)

    def state(self, config):
        records = self.scenario["records"]
        sample = records[self.index]
        history = records[max(0, self.index - 30): self.index + 1]
        road = "urban" if self.scenario["location"] in ("lankershim", "peachtree") else "highway"
        predictions = self.store.predict_all(history, road, config["frequency"], config["algorithm"])
        previous = records[max(0, self.index - 1)]
        heading = math.atan2(sample["x"] - previous["x"], sample["y"] - previous["y"])
        target = {"role": "target", "id": self.scenario["track"], "heading": heading, **sample}
        return {
            "source": "NGSIM GERÇEK KAYIT", "connection": "Kayıt tekrar oynatımı", "time_s": round(self.index * DT, 1),
            "scene": {"kind": "replay", "road": road, "vehicles": [display_actor(target)],
                      "path": [[row["x"], row["y"]] for row in records], "weather": "clear", "signal": "Unknown",
                      "anchor": self.scenario["anchor"], "frame": self.index, "total_frames": len(records)},
            "telemetry": {"ego_speed_kmh": None, "target_speed_kmh": round(sample["speed"] * 3.6, 2),
                          "gap_m": sample["gap"], "signal": "Unknown", "history": len(history),
                          "actual_label": self.scenario["actual"], "actual_task": self.scenario["task"],
                          "track": self.scenario["track"], "location": self.scenario["location"],
                          "anchor_active": self.index == self.scenario["anchor"]},
            "predictions": predictions,
            "decision": {"action": "KAYIT İZLEME", "reason": "Gerçek NGSIM hareketi tekrar oynatılıyor. Gerçek etiket 3 saniyelik ilk pencerenin sonundaki tahmin içindir.",
                         "target_speed_kmh": None, "rules": []},
        }

    def close(self):
        pass


class ScenarioEngine:
    """A clearly labelled 2D rule test; these trajectories are never training data."""

    def __init__(self, store, config):
        self.store = store
        self.reset(config)

    def reset(self, config):
        self.road = config["scenario"]
        self.ego = vehicle("ego", "EGO", 0, 0, 8.0)
        self.target = vehicle("target", "HEDEF", 3.6 if self.road == "highway" else 0, 20, 8.6)
        self.context = []
        self.history = deque(maxlen=31)
        self.predictions = {"maneuver": None, "stop": None, "speed": None}
        self.time = 0.0
        self.signal = "None"
        self.intersection_y = 55.0
        self.target_braking = False
        self.maneuver = None
        self.ego_turn = None
        self.finished = False
        self.decision = {"action": "HAZIR", "reason": "Senaryoyu başlatın. Model için 31 geçmiş ölçüm toplanacaktır.",
                         "target_speed_kmh": config["target_speed_kmh"], "rules": []}
        self.set_density(config["density"])

    def set_density(self, density):
        count = int(density)
        if len(self.context) == count:
            return
        lanes = [-3.6, 3.6, 0.0, 7.2] if self.road == "highway" else [-3.6, 3.6]
        self.context = [vehicle("traffic", f"A{i+1}", lanes[i % len(lanes)], self.ego["y"] + 32 + (i // len(lanes)) * 25, 7.0 + i % 4) for i in range(count)]

    def trigger_maneuver(self, direction):
        if self.maneuver is None:
            delta = -1 if direction == "left" else 1
            self.maneuver = {"elapsed": 0.0, "start_x": self.target["x"], "start_heading": self.target["heading"], "delta": delta}

    def toggle_brake(self):
        self.target_braking = not self.target_braking

    def actual_signal(self, config):
        if self.road != "urban":
            return "None"
        if config["signal"] != "auto":
            return config["signal"].capitalize()
        cycle = self.time % 18.0
        return "Green" if cycle < 8 else "Yellow" if cycle < 10 else "Red"

    def step(self, config):
        self.set_density(config["density"])
        self.time += DT
        self.signal = self.actual_signal(config)
        desired_target = 0.0 if self.target_braking else (8.6 if self.road == "highway" else 7.0)
        if self.road == "urban" and self.signal in ("Red", "Yellow") and 0 < self.intersection_y - self.target["y"] < 22:
            desired_target = 0.0

        advance(self.target, desired_target)
        if self.maneuver:
            self.maneuver["elapsed"] += DT
            progress = min(1.0, self.maneuver["elapsed"] / 3.0)
            smooth = progress * progress * (3 - 2 * progress)
            delta = self.maneuver["delta"]
            if self.road == "highway":
                destination = float(np.clip(self.maneuver["start_x"] + delta * 3.6, -3.6, 7.2))
                self.target["x"] = self.maneuver["start_x"] + smooth * (destination - self.maneuver["start_x"])
            else:
                self.target["heading"] = self.maneuver["start_heading"] + delta * smooth * math.pi / 2
            if progress >= 1:
                self.maneuver = None
        for other in self.context:
            advance(other, other["speed"])
            if other["y"] - self.ego["y"] > 150:
                other["y"] = self.ego["y"] - 20

        others = [self.ego, self.target, *self.context]
        self.history.append(history_row(self.target, others))
        self.predictions = self.store.predict_all(self.history, self.road, config["frequency"], config["algorithm"])
        gap, leader_speed = nearest_leader(self.ego, others)
        lateral, forward = relative_position(self.ego, self.target)
        signal_distance = self.intersection_y - self.ego["y"] if self.road == "urban" and self.ego["y"] <= self.intersection_y and abs(self.ego["heading"]) < 0.5 else None
        self.decision = driving_decision(ego_speed=self.ego["speed"], target_speed_kmh=config["target_speed_kmh"], signal=self.signal,
                                         signal_distance=signal_distance, leader_gap=gap, leader_speed=leader_speed,
                                         target_lateral=lateral, target_forward=forward, predictions=self.predictions, weather=config["weather"])
        if self.road == "urban" and self.ego_turn is None and self.ego["y"] >= self.intersection_y and config["ego_route"] != "straight":
            self.ego_turn = {"elapsed": 0.0, "delta": -1 if config["ego_route"] == "left" else 1}
        if self.ego_turn:
            self.ego_turn["elapsed"] += DT
            self.ego["heading"] = self.ego_turn["delta"] * min(1.0, self.ego_turn["elapsed"] / 3) * math.pi / 2
        advance(self.ego, self.decision["target_speed_mps"])
        if signal_distance is not None and self.signal in ("Red", "Yellow") and self.ego["y"] > self.intersection_y - 2:
            self.ego["y"] = min(self.ego["y"], self.intersection_y - 2)
            self.ego["speed"] = 0.0
        return self.state(config)

    def state(self, config):
        others = [self.ego, self.target, *self.context]
        gap, _ = nearest_leader(self.ego, others)
        return {"source": "2D KURAL TESTİ", "connection": "Yerel sentetik senaryo", "time_s": round(self.time, 1),
                "scene": {"kind": "scenario", "road": self.road, "vehicles": [display_actor(actor) for actor in others],
                          "intersection_y": self.intersection_y, "signal": self.signal, "weather": config["weather"]},
                "telemetry": {"ego_speed_kmh": round(self.ego["speed"] * 3.6, 2), "target_speed_kmh": round(self.target["speed"] * 3.6, 2),
                              "gap_m": round(gap, 2) if gap is not None else None, "signal": self.signal,
                              "history": len(self.history), "actual_label": None, "location": "Sentetik 2D test"},
                "predictions": self.predictions, "decision": self.decision}

    def close(self):
        pass


class CarlaEngine:
    """Connect a dedicated CARLA 0.9.16 server and track live actor telemetry."""

    def __init__(self, store):
        self.store = store
        self.client = self.world = self.tm = self.ego = self.target = None
        self.original_settings = None
        self.actors = []
        self.history = deque(maxlen=31)
        self.predictions = {"maneuver": None, "stop": None, "speed": None}
        self.touched_lights = {}
        self.time = 0.0
        self.finished = False
        self.target_braking = False
        self.applied_weather = None
        self.applied_route = None
        self.signal = "None"
        self.decision = {"action": "BAĞLANTI BEKLENİYOR", "reason": "CARLA 0.9.16 sunucusunu başlatın ve bağlanın.", "target_speed_kmh": None, "rules": []}

    def connect(self, host, port):
        import carla
        self.carla = carla
        client = carla.Client(host, int(port))
        client.set_timeout(4.0)
        version = client.get_server_version()
        if version.split("-")[0] != "0.9.16":
            raise RuntimeError(f"CARLA sunucusu {version}; bu istemci 0.9.16 için hazırlanmıştır.")
        world = client.get_world()
        self.client, self.world, self.version = client, world, version
        self.decision = {"action": "HAZIR", "reason": "CARLA bağlı. Test senaryosunu başlatabilirsiniz.",
                         "target_speed_kmh": None, "rules": []}
        return self.version

    def _set_weather(self, weather):
        if weather == self.applied_weather:
            return
        parameters = {
            "clear": self.carla.WeatherParameters.ClearNoon,
            "rain": self.carla.WeatherParameters.HardRainNoon,
            "night": self.carla.WeatherParameters(sun_altitude_angle=-35, cloudiness=10),
            "fog": self.carla.WeatherParameters(fog_density=65, fog_distance=8, cloudiness=70),
        }
        self.world.set_weather(parameters[weather])
        self.applied_weather = weather

    def _desired_speed(self, actor, kmh):
        if hasattr(self.tm, "set_desired_speed"):
            self.tm.set_desired_speed(actor, max(0.0, float(kmh)))
        else:
            limit = max(float(actor.get_speed_limit()), 1.0)
            self.tm.vehicle_percentage_speed_difference(actor, 100 * (1 - float(kmh) / limit))

    def _lane(self, actor):
        return self.map.get_waypoint(actor.get_location(), project_to_road=True, lane_type=self.carla.LaneType.Driving)

    def _adjacent(self, waypoint, direction):
        adjacent = waypoint.get_left_lane() if direction == "left" else waypoint.get_right_lane()
        if adjacent is None or adjacent.lane_type != self.carla.LaneType.Driving or adjacent.lane_id * waypoint.lane_id <= 0:
            return None
        return adjacent

    def _spawn(self, role, transform, blueprint):
        if blueprint.has_attribute("role_name"):
            blueprint.set_attribute("role_name", OWNED_PREFIX + role)
        actor = self.world.try_spawn_actor(blueprint, transform)
        if actor is not None:
            self.actors.append(actor)
            actor.set_autopilot(True, self.tm.get_port())
        return actor

    def _update_spectator(self, config):
        """Move CARLA's own spectator viewport instead of streaming a second camera."""
        if self.ego is None or not self.ego.is_alive:
            return
        transform = self.ego.get_transform()
        location = transform.location
        forward = transform.get_forward_vector()
        view = config.get("camera_view", "chase")
        if view == "hood":
            distance, height, pitch = 1.1, 1.55, -2.0
        elif view == "overhead":
            distance, height, pitch = 0.0, 24.0, -90.0
        else:
            distance, height, pitch = -8.0, 4.2, -17.0
        camera_location = self.carla.Location(
            x=location.x + distance * forward.x,
            y=location.y + distance * forward.y,
            z=location.z + height,
        )
        camera_rotation = self.carla.Rotation(pitch=pitch, yaw=transform.rotation.yaw)
        self.world.get_spectator().set_transform(self.carla.Transform(camera_location, camera_rotation))

    def _clear_stale_actors(self):
        stale = [actor for actor in self.world.get_actors()
                 if actor.attributes.get("role_name", "").startswith(OWNED_PREFIX)]
        for actor in stale:
            if actor.is_alive:
                actor.destroy()
        if stale:
            settings = self.world.get_settings()
            settings.synchronous_mode = False
            settings.fixed_delta_seconds = None
            self.world.apply_settings(settings)

    def reset(self, config):
        if self.client is None or self.world is None:
            raise RuntimeError("Önce CARLA sunucusuna bağlanın.")
        self._cleanup_scene()
        self.road = config["scenario"]
        desired_maps = ("Town04_Opt", "Town04", "Town05_Opt", "Town05") if self.road == "highway" else ("Town03_Opt", "Town03", "Town05_Opt", "Town05")
        map_choices = self.client.get_available_maps()
        candidate_map = next((name for desired in desired_maps for name in map_choices if name.rsplit("/", 1)[-1] == desired), None)
        if candidate_map is not None and self.world.get_map().name.rsplit("/", 1)[-1] != candidate_map.rsplit("/", 1)[-1]:
            self.client.set_timeout(90.0)
            self.world = self.client.load_world(candidate_map)
            self.client.set_timeout(8.0)
        self.map = self.world.get_map()
        self._clear_stale_actors()
        self.original_settings = self.world.get_settings()
        settings = self.world.get_settings()
        settings.synchronous_mode = True
        settings.fixed_delta_seconds = DT
        settings.no_rendering_mode = False
        self.world.apply_settings(settings)
        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as port_probe:
            port_probe.bind(("0.0.0.0", 0))
            traffic_port = port_probe.getsockname()[1]
        self.tm = self.client.get_trafficmanager(traffic_port)
        self.tm.set_synchronous_mode(True)
        self.tm.set_random_device_seed(42)
        self.applied_weather = None
        self.applied_route = None
        self._set_weather(config["weather"])
        spawn_points = list(self.map.get_spawn_points())
        if not spawn_points:
            raise RuntimeError("Haritada araç başlangıç noktası bulunamadı.")

        def suitability(transform):
            wp = self.map.get_waypoint(transform.location)
            if wp is None:
                return (False, False, 0.0)
            adjacent = self._adjacent(wp, "right") or self._adjacent(wp, "left")
            if self.road == "highway":
                return (not wp.is_junction, adjacent is not None, float(wp.lane_width))
            return (not wp.is_junction, any(n.is_junction for n in wp.next(15)), adjacent is not None)

        spawn_points.sort(key=suitability, reverse=True)
        library = self.world.get_blueprint_library()
        blueprints = [bp for bp in library.filter("vehicle.*") if bp.has_attribute("number_of_wheels") and int(bp.get_attribute("number_of_wheels")) == 4]
        if not blueprints:
            raise RuntimeError("CARLA haritasında otomobil blueprint'i bulunamadı.")
        preferred = next((bp for bp in blueprints if bp.id == "vehicle.tesla.model3"), blueprints[0])
        ego_spawn = None
        for transform in spawn_points:
            self.ego = self._spawn("ego", transform, preferred)
            if self.ego is not None:
                ego_spawn = transform
                break
        if self.ego is None:
            raise RuntimeError("Ego araç oluşturulamadı; CARLA haritasında uygun boş alan yok.")

        # Actor getters are client-side snapshots taken on a simulation tick.
        # Use the confirmed spawn location rather than an uninitialised snapshot.
        self.world.tick(8.0)
        waypoint = self.map.get_waypoint(ego_spawn.location, project_to_road=True, lane_type=self.carla.LaneType.Driving)
        if waypoint is None:
            waypoint = self._lane(self.ego)
        if waypoint is None:
            raise RuntimeError("Ego başlangıç konumunun yol şeridi belirlenemedi.")
        target_lane = self._adjacent(waypoint, "right") or self._adjacent(waypoint, "left") or waypoint
        target_points = target_lane.next(20)
        if target_points:
            pose = target_points[0].transform
            pose.location.z += 0.5
            self.target = self._spawn("prediction-target", pose, blueprints[-1])
        if self.target is not None:
            self.tm.auto_lane_change(self.target, False)
            self._desired_speed(self.target, max(18, config["target_speed_kmh"] * 0.85))
        self.world.tick(8.0)
        if self.target is not None and self.target.get_location().distance(self.ego.get_location()) > 85:
            self.target.destroy()
            self.actors.remove(self.target)
            self.target = None
        if self.target is None:
            actual = self._lane(self.ego)
            if actual is not None:
                for lane in [self._adjacent(actual, "right"), self._adjacent(actual, "left"), actual]:
                    if lane is None:
                        continue
                    candidates = lane.next(25)
                    if not candidates:
                        continue
                    pose = candidates[0].transform
                    pose.location.z += 0.5
                    self.target = self._spawn("prediction-target", pose, blueprints[-1])
                    if self.target is not None:
                        self.tm.auto_lane_change(self.target, False)
                        self._desired_speed(self.target, max(18, config["target_speed_kmh"] * 0.85))
                        break
                self.world.tick(8.0)

        rng = random.Random(42)
        traffic_goal = int(config["density"])
        nearby_lanes = [waypoint]
        for direction in ("left", "right"):
            adjacent = self._adjacent(waypoint, direction)
            if adjacent is not None:
                nearby_lanes.append(adjacent)
        for lane in nearby_lanes:
            for distance in (40, -22, 65, -45):
                if len(self.actors) - (2 if self.target is not None else 1) >= traffic_goal:
                    break
                points = lane.next(distance) if distance > 0 else lane.previous(-distance)
                if not points or points[0].is_junction:
                    continue
                pose = points[0].transform
                pose.location.z += 0.5
                actor = self._spawn("traffic", pose, rng.choice(blueprints))
                if actor is not None:
                    self.tm.auto_lane_change(actor, True)
        shuffled = list(spawn_points)
        rng.shuffle(shuffled)
        for transform in shuffled:
            if len(self.actors) - (2 if self.target is not None else 1) >= config["density"]:
                break
            actor = self._spawn("traffic", transform, rng.choice(blueprints))
            if actor is not None:
                self.tm.auto_lane_change(actor, True)
        self.tm.distance_to_leading_vehicle(self.ego, 3.0)
        self.tm.ignore_lights_percentage(self.ego, 0.0)
        self._apply_route(config)
        self.history.clear()
        self.time = 0.0
        self.target_braking = False
        self.predictions = {"maneuver": None, "stop": None, "speed": None}
        self.decision = {"action": "ROTA HAZIR", "reason": "CARLA aktörleri oluşturuldu; 10 Hz geçmiş ölçümleri toplanıyor.",
                         "target_speed_kmh": config["target_speed_kmh"], "rules": []}
        self._update_spectator(config)

    def stop_scene(self, config):
        self._cleanup_scene()
        self.time = 0.0
        self.predictions = {"maneuver": None, "stop": None, "speed": None}
        self.decision = {"action": "SENARYO DURDU", "reason": "Araçlar temizlendi. CARLA ve panel bağlantısı yeni bir senaryo için hazır.",
                         "target_speed_kmh": None, "rules": []}
        return self.state(config)

    def refresh_view_and_model(self, config):
        self._update_spectator(config)
        if self.ego is not None and hasattr(self, "last_state"):
            self.predictions = self.store.predict_all(self.history, self.road, config["frequency"], config["algorithm"])
            self.last_state["predictions"] = self.predictions
            self.last_state["scene"]["spectator_view"] = config.get("camera_view", "chase")
        return self.state(config)

    def _apply_route(self, config):
        route = config["ego_route"]
        if route != self.applied_route and self.road == "urban" and hasattr(self.tm, "set_route"):
            self.tm.set_route(self.ego, [{"left": "Left", "right": "Right", "straight": "Straight"}[route]])
        self.applied_route = route

    def _actor_record(self, actor, role):
        transform = actor.get_transform()
        location = transform.location
        fwd = transform.get_forward_vector()
        velocity = actor.get_velocity()
        acceleration = actor.get_acceleration()
        extent = actor.bounding_box.extent
        result = {"role": role, "id": actor.id, "x": float(location.x), "y": float(-location.y),
                "speed": math.sqrt(velocity.x**2 + velocity.y**2 + velocity.z**2),
                "acceleration": acceleration.x * fwd.x + acceleration.y * fwd.y + acceleration.z * fwd.z,
                "heading": math.atan2(fwd.x, -fwd.y), "length": extent.x * 2, "width": extent.y * 2}
        if not all(math.isfinite(result[key]) for key in ("x", "y", "speed", "heading", "length", "width")):
            return None
        if not math.isfinite(result["acceleration"]):
            result["acceleration"] = np.nan
        return result

    def _restore_lights(self):
        for light, original, frozen in self.touched_lights.values():
            if light.is_alive:
                light.set_state(original)
                light.freeze(frozen)
        self.touched_lights.clear()

    def _traffic_signal(self, config):
        if config["signal"] == "auto":
            self._restore_lights()
        light = self.ego.get_traffic_light()
        if light is not None and config["signal"] != "auto":
            if light.id not in self.touched_lights:
                frozen = light.is_frozen() if hasattr(light, "is_frozen") else False
                self.touched_lights[light.id] = (light, light.get_state(), frozen)
            state = self.carla.TrafficLightState.Red if config["signal"] == "red" else self.carla.TrafficLightState.Green
            light.set_state(state)
            light.freeze(True)
        if light is not None and self.ego.is_at_traffic_light():
            return str(light.get_state()), 0.0
        return "None", None

    def trigger_maneuver(self, direction):
        if self.target is None or not self.target.is_alive:
            raise RuntimeError("Şu anda izlenebilir bir hedef araç yok.")
        if self.road == "urban" and hasattr(self.tm, "set_route"):
            self.tm.set_route(self.target, ["Left" if direction == "left" else "Right"])
        else:
            waypoint = self._lane(self.target)
            if self._adjacent(waypoint, direction) is not None and not waypoint.is_junction:
                self.tm.force_lane_change(self.target, direction == "right")
            else:
                raise RuntimeError("Hedef aracın seçilen yönde uygun bir komşu şeridi bulunmuyor.")

    def toggle_brake(self):
        if self.target is not None and self.target.is_alive:
            self.target_braking = not self.target_braking
            self._desired_speed(self.target, 0.0 if self.target_braking else 30.0)

    def step(self, config):
        if self.ego is None:
            return self.state(config)
        self._set_weather(config["weather"])
        self._apply_route(config)
        self.world.tick(8.0)
        self.time += DT
        self._update_spectator(config)
        ego = self._actor_record(self.ego, "ego")
        if ego is None:
            raise RuntimeError("CARLA ego aracından geçerli konum/hız ölçümü alınamadı. Senaryoyu yeniden başlatın.")
        last_target_id = self.target.id if self.target is not None else None
        target_distance = self.target.get_location().distance(self.ego.get_location()) if self.target is not None and self.target.is_alive else math.inf
        if not math.isfinite(target_distance) or target_distance > 105:
            candidates = [actor for actor in self.actors if actor.id != self.ego.id and actor.is_alive and
                          actor.get_location().distance(self.ego.get_location()) < 105]
            if candidates:
                self.target = min(candidates, key=lambda actor: actor.get_location().distance(self.ego.get_location()))
            else:
                self.target = None
            if last_target_id != (self.target.id if self.target is not None else None):
                self.history.clear()
        records = [ego]
        for actor in self.actors:
            if actor.id != self.ego.id and actor.is_alive:
                record = self._actor_record(actor, "target" if self.target is not None and actor.id == self.target.id else "traffic")
                if record is not None and math.hypot(record["x"] - ego["x"], record["y"] - ego["y"]) < 170:
                    records.append(record)
        target = next((row for row in records if row["role"] == "target"), None)
        if target is not None:
            self.history.append(history_row(target, records))
            self.predictions = self.store.predict_all(self.history, self.road, config["frequency"], config["algorithm"])
            lateral, forward = relative_position(ego, target)
        else:
            lateral, forward = None, None
            self.history.clear()
            self.predictions = {"maneuver": None, "stop": None, "speed": None}

        gap, leader_speed = nearest_leader(ego, records)
        signal, signal_distance = self._traffic_signal(config)
        self.signal = signal
        self.decision = driving_decision(ego_speed=ego["speed"], target_speed_kmh=config["target_speed_kmh"], signal=signal,
                                         signal_distance=signal_distance, leader_gap=gap, leader_speed=leader_speed,
                                         target_lateral=lateral, target_forward=forward, predictions=self.predictions, weather=config["weather"])
        self._desired_speed(self.ego, self.decision["target_speed_kmh"])

        scene_vehicles = []
        for row in records:
            x, y = relative_position(ego, row)
            scene_vehicles.append({**display_actor(row), "x": x, "y": y, "heading": row["heading"] - ego["heading"]})
        waypoints = []
        wp = self._lane(self.ego)
        if wp is not None:
            for _ in range(20):
                loc = wp.transform.location
                dummy = {"x": loc.x, "y": -loc.y}
                if math.isfinite(dummy["x"]) and math.isfinite(dummy["y"]):
                    waypoints.append(relative_position(ego, dummy))
                following = wp.next(5)
                if not following:
                    break
                wp = following[0]
        control = self.ego.get_control()
        ego_waypoint = self._lane(self.ego)
        target_waypoint = self._lane(self.target) if self.target is not None and self.target.is_alive else None
        self.last_state = {"source": "CARLA CANLI", "connection": f"CARLA {self.version}", "time_s": round(self.time, 1),
                           "scene": {"kind": "carla", "road": self.road, "vehicles": scene_vehicles, "path": waypoints,
                                     "weather": config["weather"], "signal": signal, "spectator_view": config.get("camera_view", "chase")},
                           "telemetry": {"ego_speed_kmh": round(ego["speed"] * 3.6, 2), "target_speed_kmh": round(target["speed"] * 3.6, 2) if target else None,
                                         "gap_m": round(gap, 2) if gap is not None else None, "signal": signal, "history": len(self.history),
                                         "actual_label": None, "location": self.map.name.rsplit("/", 1)[-1],
                                         "ego_lane": ego_waypoint.lane_id if ego_waypoint is not None else None,
                                         "target_lane": target_waypoint.lane_id if target_waypoint is not None else None,
                                         "actuators": {"throttle": float(control.throttle), "brake": float(control.brake),
                                                       "steer": float(control.steer)}},
                           "predictions": self.predictions, "decision": self.decision}
        return self.last_state

    def state(self, config):
        if self.ego is not None and hasattr(self, "last_state"):
            return self.last_state
        return {"source": "CARLA", "connection": f"CARLA {self.version} bağlı" if self.world is not None else "Sunucu bağlı değil", "time_s": 0.0,
                "scene": {"kind": "carla", "road": config["scenario"], "vehicles": [], "path": [], "weather": config["weather"], "signal": "None",
                          "spectator_view": config.get("camera_view", "chase")},
                "telemetry": {"ego_speed_kmh": None, "target_speed_kmh": None, "gap_m": None, "signal": "None", "history": 0, "location": "CARLA"},
                "predictions": self.predictions, "decision": self.decision}

    def _cleanup_scene(self):
        if self.world is not None:
            self._restore_lights()
            for actor in self.actors:
                if actor.is_alive:
                    actor.destroy()
            if self.tm is not None:
                self.tm.set_synchronous_mode(False)
            if self.original_settings is not None:
                self.world.apply_settings(self.original_settings)
        self.actors = []
        self.ego = self.target = None
        self.tm = None
        self.original_settings = None
        self.history.clear()
        if hasattr(self, "last_state"):
            del self.last_state

    def close(self):
        try:
            self._cleanup_scene()
        finally:
            self.client = self.world = None
