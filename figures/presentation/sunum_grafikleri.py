"""Produce the additional presentation charts from saved NGSIM data and fitted models."""

from pathlib import Path
import csv
import json
import sys

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch
import numpy as np


PROJECT = Path(__file__).resolve().parents[2]
OUTPUT = Path(__file__).resolve().parent
CACHE = PROJECT / "data" / "cache" / "learning"
MODELS = PROJECT / "models"
RESULTS = PROJECT / "results"
sys.path.insert(0, str(PROJECT / "autonomy"))
from features import features_from_telemetry

BLUE = "#356C91"
TEAL = "#267E85"
ORANGE = "#DA803E"
RED = "#a62e26"
INK = "#202526"
MUTED = "#4c5758"
plt.style.use("seaborn-v0_8-whitegrid")
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 12, "axes.titlesize": 14,
                     "axes.labelsize": 12, "text.color": INK, "axes.labelcolor": INK,
                     "axes.spines.top": False, "axes.spines.right": False})


def save(fig, name):
    fig.savefig(OUTPUT / name, dpi=170, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def regions_plot():
    """Raw record counts directly from the full-data cleaning report."""
    with (RESULTS / "data_summary.csv").open(encoding="utf-8-sig", newline="") as file:
        rows = list(csv.DictReader(file))
    labels = [row["location"].upper() for row in rows]
    counts = np.array([int(row["raw_rows"]) for row in rows])
    colors = [BLUE if row["road_type"] == "highway" else TEAL for row in rows]
    fig, ax = plt.subplots(figsize=(8.2, 4.8), constrained_layout=True)
    bars = ax.bar(labels, counts / 1e6, color=colors, width=.62)
    ax.set(title="Dört bölgede ham kayıt sayısı", ylabel="Ham ölçüm (milyon)")
    ax.set_ylim(0, max(counts / 1e6) * 1.24)
    ax.bar_label(bars, [f"{count:,}".replace(",", ".") for count in counts],
                 padding=5, fontsize=12)
    from matplotlib.patches import Patch
    ax.legend(handles=[Patch(color=BLUE, label="Otoyol"), Patch(color=TEAL, label="Şehir içi")],
              loc="upper right", fontsize=10)
    ax.grid(axis="x", visible=False)
    save(fig, "ham_kayit_4_bolge.png")


def sample_plots():
    scenarios = json.loads((RESULTS / "replay_scenarios.json").read_text(encoding="utf-8"))
    example = next(s for s in scenarios if s["id"] == "i-80-lane-1")
    anchor = example["anchor"]
    records = example["records"][anchor - 30:anchor + 11]
    speed = np.array([r["speed"] for r in records]) * 3.6
    times = (np.arange(len(records)) - 30) / 10
    fig, axes = plt.subplots(3, 1, figsize=(9, 5.1), sharex=True, sharey=True, constrained_layout=True)
    for ax, frequency, color in zip(axes, (10, 5, 2), (BLUE, TEAL, ORANGE)):
        stride = 10 // frequency
        indices = np.arange(0, 31, stride)
        ax.plot(times[:31], speed[:31], color="#b8c2c1", linewidth=1.3)
        ax.plot(times[indices], speed[indices], "o-", color=color, ms=4.5, lw=1.5)
        ax.plot(times[30:], speed[30:], color=RED, ls="--", lw=1.4)
        ax.axvspan(0, 1, color="#f4e4e1", alpha=.65)
        ax.axvline(0, color=INK, linewidth=1)
        ax.text(.025, .82, f"{frequency} Hz  ·  {len(indices)} gözlem", transform=ax.transAxes,
                weight="bold", color=color, fontsize=12)
        ax.set_ylabel("km/sa")
        ax.set_xlim(-3.05, 1.05)
    axes[0].set_title("Gerçek I-80 test yörüngesi: aynı hız geçmişi")
    axes[-1].set_xlabel("Tahmin anına göre zaman (s)  ·  kırmızı: gelecek ölçümleri")
    save(fig, "ornekleme_gercek_yorunge.png")

    history = records[:31]
    positions = np.array([[r["x"], r["y"]] for r in history])
    displacement = positions - positions[0]
    forward_vec = displacement[10] / np.linalg.norm(displacement[10])
    right_vec = np.array([forward_vec[1], -forward_vec[0]])
    forward = displacement @ forward_vec
    right = displacement @ right_vec
    vector = features_from_telemetry(history, 10)
    fig, (ax, bx) = plt.subplots(1, 2, figsize=(9, 3.8), constrained_layout=True)
    ax.plot(forward, right, "-o", color=BLUE, markersize=3)
    ax.scatter(forward[[0, -1]], right[[0, -1]], c=[TEAL, RED], s=65, zorder=3)
    ax.set(title="Yörünge · ölçülen 31 konum", xlabel="İleri hareket (m)", ylabel="Sağ yön hareketi (m)")
    ax.text(.03, .08, f"Yanal aralık: {vector[10]:.2f} m", transform=ax.transAxes, va="bottom", color=INK)
    bx.plot(times[:31], speed[:31], "-o", color=TEAL, ms=3)
    bx.axhline(vector[1] * 3.6, color=ORANGE, linestyle="--",
              label=f"Ortalama: {vector[1] * 3.6:.2f} km/sa")
    bx.set(title="Hız · 3 saniye", xlabel="Zaman (s)", ylabel="Hız (km/sa)")
    bx.legend(fontsize=9, loc="best")
    save(fig, "oznitelik_gercek_yorunge.png")


def split_plot():
    tasks = json.loads((RESULTS / "learning_summary.json").read_text(encoding="utf-8"))["tasks"]
    task_keys = ["lane", "turn", "stop", "speed"]
    labels = ["Şerit", "Kavşak", "Durma", "Hız"]
    widths = np.array([[tasks[k]["split_counts"][split] for split in ("train", "validation", "test")] for k in task_keys])
    fig, ax = plt.subplots(figsize=(8.8, 3.8), constrained_layout=True)
    left = np.zeros(len(labels))
    for i, (label, color) in enumerate(zip(("Eğitim", "Doğrulama", "Test"), (BLUE, TEAL, ORANGE))):
        bars = ax.barh(labels, widths[:, i], left=left, color=color, height=.54, label=label)
        for bar, width in zip(bars, widths[:, i]):
            ax.text(bar.get_x() + width / 2, bar.get_y() + bar.get_height()/2,
                    f"{width:,}".replace(",", "."), va="center", ha="center", fontsize=7.5 if width < 2000 else 10, color="white", weight="bold")
        left += widths[:, i]
    ax.invert_yaxis()
    ax.set(xlabel="Seçilen geçmiş penceresi sayısı", title="Dört tahmin görevinde gerçek örnek ayrımı")
    ax.legend(loc="upper center", bbox_to_anchor=(.5, -.22), ncol=3, fontsize=10, frameon=False)
    ax.grid(axis="y", visible=False)
    save(fig, "egitim_test_ornekleri.png")


def knn_plot():
    data = np.load(CACHE / "lane.npz")
    model = joblib.load(MODELS / "lane_10_knn.joblib")
    X = data["X_10"]
    y = data["y"]
    test = np.flatnonzero((data["split"] == 2) & (y == 1))
    probs = model.predict_proba(X[test])
    class_index = list(model.classes_).index(1)
    good = np.flatnonzero(np.argmax(probs, axis=1) == class_index)
    chosen = test[good[np.argmin(np.abs(probs[good, class_index] - .73))]]
    vector = model[:-1].transform(X[chosen:chosen+1])
    distances, indices = model["model"].kneighbors(vector, n_neighbors=11)
    train_labels = y[data["split"] == 0][indices[0]]
    class_names = {0: "Şeridi koru", 1: "Sola geç", 2: "Sağa geç"}
    colors = {0: BLUE, 1: TEAL, 2: ORANGE}
    pred = model.predict_proba(X[chosen:chosen+1])[0]
    fig, ax = plt.subplots(figsize=(5.6, 3.8), constrained_layout=True)
    order = np.arange(1, 12)
    ax.barh(order, distances[0], color=[colors[int(x)] for x in train_labels], height=.68)
    ax.invert_yaxis()
    ax.set_yticks(order)
    ax.set(xlabel="Ölçeklenmiş uzaydaki uzaklık", ylabel="Komşu sırası",
           title=f"11 gerçek komşu · P(sol) = %{pred[class_index]*100:.1f}")
    from matplotlib.patches import Patch
    ax.legend(handles=[Patch(color=colors[int(k)], label=class_names[int(k)]) for k in sorted(set(train_labels))],
              fontsize=9, loc="upper center", bbox_to_anchor=(.5, -.22), ncol=2, frameon=False)
    save(fig, "knn_gercek_komsular.png")


def tree_plot():
    model = joblib.load(MODELS / "stop_10_tree.joblib")
    data = np.load(CACHE / "stop.npz")
    names = [str(n) for n in data["features"]]
    short = {
        "speed_last_mps": "Son hız (m/s)", "speed_mean_mps": "Ort. hız", "speed_std_mps": "Hız sapması",
        "speed_change_mps": "Hız değişimi", "acceleration_last_mps2": "Son ivme",
        "acceleration_mean_mps2": "Ort. ivme (m/s²)", "acceleration_min_mps2": "Min. ivme",
        "acceleration_max_mps2": "Maks. ivme", "forward_displacement_m": "İleri hareket",
        "right_displacement_m": "Sağ hareket", "lateral_range_m": "Yanal aralık",
        "path_length_m": "Yol uzunluğu", "heading_change_right_deg": "Yön değişimi",
        "lateral_velocity_mps": "Yanal hız", "stopped_fraction": "Durma oranı",
        "leader_present_fraction": "Ön araç oranı", "leader_gap_last_m": "Son mesafe (m)",
        "leader_gap_mean_m": "Ort. mesafe", "vehicle_length_m": "Araç uzunluğu", "vehicle_width_m": "Araç genişliği",
    }
    tree = model["model"].tree_
    root = 0
    left, right = tree.children_left[root], tree.children_right[root]
    fig, ax = plt.subplots(figsize=(5.6, 3.8), constrained_layout=True)
    ax.set(xlim=(0, 10), ylim=(0, 10), title="Eğitilmiş ağacın ilk iki düzeyi")
    ax.axis("off")
    for x, node in [(2.5, left), (7.5, right)]:
        ax.annotate("", xy=(x, 4.65), xytext=(5, 7.4), arrowprops={"arrowstyle": "->", "color": MUTED, "lw": 1.7})
    ax.text(3.25, 5.75, "Evet", fontsize=10, ha="right")
    ax.text(6.75, 5.75, "Hayır", fontsize=10)
    def get_label(node):
        if tree.feature[node] < 0:
            return f"Yaprak\nn = {tree.n_node_samples[node]:,}"
        feature = short.get(names[tree.feature[node]], names[tree.feature[node]])
        return f"{feature} ≤ {tree.threshold[node]:.3f}\nn = {tree.n_node_samples[node]:,}"
    for node, x, ypos, width, color in [
        (root, 5, 8.35, 4.65, "#dae8e8"), (left, 2.5, 3.75, 4.3, "#dce8ef"), (right, 7.5, 3.75, 4.3, "#f2e5d5")
    ]:
        shape = FancyBboxPatch((x-width/2, ypos-.96), width, 1.92, boxstyle="round,pad=.16,rounding_size=.13",
                               facecolor=color, edgecolor="#91a0a0", linewidth=1.1)
        ax.add_patch(shape)
        ax.text(x, ypos, get_label(node), va="center", ha="center", fontsize=10.5, weight="bold")
    ax.text(5, .8, "Model: maksimum derinlik 10 · yalnız üst düzeyler", ha="center", fontsize=10, color=MUTED)
    save(fig, "karar_agaci_gercek_dugumler.png")


def speed_plot():
    data = np.load(CACHE / "speed.npz")
    model = joblib.load(MODELS / "speed_10_linear.joblib")
    mask = data["split"] == 2
    actual = data["y"][mask] * 3.6
    predicted = np.maximum(0, model.predict(data["X_10"][mask])) * 3.6
    indices = np.random.default_rng(42).choice(len(actual), size=500, replace=False)
    limit = max(actual.max(), predicted.max())
    fig, ax = plt.subplots(figsize=(5.6, 3.8), constrained_layout=True)
    ax.scatter(actual[indices], predicted[indices], s=8, alpha=.47, color=TEAL, rasterized=True)
    ax.plot([0, limit], [0, limit], color=RED, ls="--", lw=1.5, label="İdeal tahmin")
    ax.set(xlabel="Gerçek hız (km/sa)", ylabel="Tahmin (km/sa)", title="500 gerçek test örneği · 10 Hz")
    ax.legend(fontsize=10, loc="lower right")
    save(fig, "regresyon_gercek_tahmin.png")


if __name__ == "__main__":
    regions_plot()
    sample_plots()
    split_plot()
    knn_plot()
    tree_plot()
    speed_plot()
    print(f"Saved 7 charts in {OUTPUT}")
