"""Train and evaluate matched-frequency classifiers and a speed regressor."""

import json
from pathlib import Path

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.decomposition import PCA
from sklearn.feature_selection import SelectKBest, f_classif
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LinearRegression
from sklearn.metrics import (accuracy_score, balanced_accuracy_score, classification_report, confusion_matrix,
                             f1_score, mean_absolute_error, mean_squared_error, r2_score)
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.tree import DecisionTreeClassifier

from build_datasets import CACHE, LABEL_NAMES, TASKS, run as prepare_examples
from features import FEATURE_NAMES, FREQUENCIES


ROOT = Path(__file__).resolve().parents[1]
MODELS = ROOT / "models"
RESULTS = ROOT / "results"
FIGURES = ROOT / "figures" / "full"


def make_estimator(algorithm):
    steps = [("impute", SimpleImputer(strategy="median", keep_empty_features=True))]
    if algorithm.startswith("knn"):
        steps.append(("scale", StandardScaler()))
        if algorithm == "knn_select":
            steps.append(("select", SelectKBest(f_classif, k=10)))
        if algorithm == "knn_pca":
            steps.append(("pca", PCA(n_components=8, random_state=42)))
        steps.append(("model", KNeighborsClassifier(n_neighbors=11, weights="distance", n_jobs=4)))
    elif algorithm == "tree":
        steps.append(("model", DecisionTreeClassifier(max_depth=10, min_samples_leaf=20, class_weight="balanced", random_state=42)))
    elif algorithm == "linear":
        steps.extend([("scale", StandardScaler()), ("model", LinearRegression())])
    else:
        raise ValueError(f"Unknown algorithm: {algorithm}")
    return Pipeline(steps)


def evaluate_classification(y, predicted, labels):
    return {
        "accuracy": float(accuracy_score(y, predicted)),
        "balanced_accuracy": float(balanced_accuracy_score(y, predicted)),
        "macro_f1": float(f1_score(y, predicted, average="macro", labels=labels, zero_division=0)),
        "confusion": confusion_matrix(y, predicted, labels=labels).tolist(),
        "report": classification_report(y, predicted, labels=labels, output_dict=True, zero_division=0),
    }


def evaluate_regression(y, estimated):
    return {"mae_mps": float(mean_absolute_error(y, estimated)), "rmse_mps": float(np.sqrt(mean_squared_error(y, estimated))),
            "r2": float(r2_score(y, estimated))}


def plot_results(metrics, manifest, variants):
    sns.set_theme(style="whitegrid", font="DejaVu Sans")
    fig, axes = plt.subplots(1, 3, figsize=(13, 4.4), constrained_layout=True)
    for ax, task, title in zip(axes, ("lane", "turn", "stop"), ("Şerit geçişi", "Kavşak manevrası", "Durma tahmini")):
        subset = [row for row in metrics if row["task"] == task and row["algorithm"] in ("knn", "tree")]
        for algorithm, color, name in [("knn", "#267E85", "KNN"), ("tree", "#D47D38", "Karar ağacı")]:
            values = sorted((row for row in subset if row["algorithm"] == algorithm), key=lambda row: row["frequency"])
            ax.plot([row["frequency"] for row in values], [row["test"]["macro_f1"] for row in values], marker="o", linewidth=2, color=color, label=name)
        ax.set(title=title, xlabel="Örnekleme (Hz)", ylabel="Test makro F1", xticks=[2, 5, 10], ylim=(0, 1))
        ax.legend(fontsize=9)
    fig.savefig(FIGURES / "04_frekans_model_karsilastirma.png", dpi=170, bbox_inches="tight")
    plt.close(fig)

    fig, axes = plt.subplots(1, 3, figsize=(13, 4.6), constrained_layout=True)
    for ax, task, title in zip(axes, ("lane", "turn", "stop"), ("Şerit geçişi", "Kavşak manevrası", "Durma tahmini")):
        best = manifest["tasks"][task]["frequencies"]["10"]["best"]
        row = next(r for r in metrics if r["task"] == task and r["frequency"] == 10 and r["algorithm"] == best)
        ticks = list(LABEL_NAMES[task].values())
        sns.heatmap(np.array(row["test"]["confusion"]), annot=True, fmt="d", cmap="crest", square=True, cbar=False,
                    xticklabels=ticks, yticklabels=ticks, ax=ax)
        ax.set(title=f"{title} · 10 Hz", xlabel="Tahmin", ylabel="Gerçek")
        ax.tick_params(axis="x", labelrotation=25, labelsize=8)
        ax.tick_params(axis="y", labelrotation=0, labelsize=8)
    fig.savefig(FIGURES / "05_karisiklik_matrisleri.png", dpi=170, bbox_inches="tight")
    plt.close(fig)

    regression = sorted((row for row in metrics if row["task"] == "speed"), key=lambda row: row["frequency"])
    fig, ax = plt.subplots(figsize=(8, 4.6), constrained_layout=True)
    bars = ax.bar([f"{r['frequency']} Hz" for r in regression], [r["test"]["mae_mps"] * 3.6 for r in regression], color="#356C91")
    ax.bar_label(bars, fmt="%.2f", padding=3)
    ax.set(title="1 saniye sonraki hız tahmini · Doğrusal regresyon", ylabel="Test MAE (km/saat)")
    ax.set_ylim(0, max(r["test"]["mae_mps"] * 3.6 for r in regression) * 1.22)
    fig.savefig(FIGURES / "06_hiz_regresyonu.png", dpi=170, bbox_inches="tight")
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(10, 4.8), constrained_layout=True)
    table = pd.DataFrame(variants)
    sns.barplot(data=table, x="task", y="test_macro_f1", hue="representation", ax=ax, palette=["#356C91", "#267E85", "#DA803E"])
    ax.set(title="10 Hz · KNN öznitelik seçimi ve PCA karşılaştırması", xlabel="Tahmin problemi", ylabel="Test makro F1", ylim=(0, 1))
    ax.legend(title="Öznitelikler")
    fig.savefig(FIGURES / "07_oznitelik_pca.png", dpi=170, bbox_inches="tight")
    plt.close(fig)


def run(force=False):
    prepare_examples()
    MODELS.mkdir(exist_ok=True)
    RESULTS.mkdir(exist_ok=True)
    FIGURES.mkdir(parents=True, exist_ok=True)
    manifest_path = RESULTS / "model_manifest.json"
    metrics_path = RESULTS / "model_metrics.json"
    if not force and manifest_path.is_file() and metrics_path.is_file():
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        if all((MODELS / filename).is_file() for entry in manifest["tasks"].values()
               for frequency in entry["frequencies"].values() for filename in frequency["models"].values()):
            return manifest

    metrics, feature_importance, variants = [], [], []
    manifest = {"feature_names": FEATURE_NAMES, "frequency_hz": list(FREQUENCIES), "history_seconds": 3, "horizon_seconds": 1, "tasks": {}}

    for task in TASKS:
        with np.load(CACHE / f"{task}.npz", allow_pickle=False) as data:
            y = data["y"]
            split = data["split"]
            tracks = data["track"]
            for first, second in ((0, 1), (0, 2), (1, 2)):
                assert not np.intersect1d(tracks[split == first], tracks[split == second]).size
            if task == "speed":
                labels = []
            else:
                labels = list(LABEL_NAMES[task])
            task_manifest = {"label_names": LABEL_NAMES.get(task, {}), "frequencies": {}}
            for frequency in FREQUENCIES:
                X = data[f"X_{frequency}"]
                assert X.shape == (len(y), len(FEATURE_NAMES))
                X_train, X_val, X_test = X[split == 0], X[split == 1], X[split == 2]
                y_train, y_val, y_test = y[split == 0], y[split == 1], y[split == 2]
                algorithms = ["linear"] if task == "speed" else ["knn", "tree"]
                if frequency == 10 and task != "speed":
                    algorithms += ["knn_select", "knn_pca"]
                frequency_manifest = {"models": {}, "best": None}
                best_score = -np.inf

                for algorithm in algorithms:
                    estimator = make_estimator(algorithm)
                    estimator.fit(X_train, y_train)
                    validation_prediction = estimator.predict(X_val)
                    test_prediction = estimator.predict(X_test)
                    if task == "speed":
                        # Speed is physically nonnegative, including for linear regression.
                        validation = evaluate_regression(y_val, np.clip(validation_prediction, 0, None))
                        test = evaluate_regression(y_test, np.clip(test_prediction, 0, None))
                        score = -validation["mae_mps"]
                    else:
                        validation = evaluate_classification(y_val, validation_prediction, labels)
                        test = evaluate_classification(y_test, test_prediction, labels)
                        score = validation["macro_f1"]

                    row = {"task": task, "frequency": frequency, "algorithm": algorithm,
                           "train_count": len(y_train), "validation_count": len(y_val), "test_count": len(y_test),
                           "validation": validation, "test": test}
                    metrics.append(row)
                    filename = f"{task}_{frequency}_{algorithm}.joblib"
                    joblib.dump(estimator, MODELS / filename, compress=2)
                    frequency_manifest["models"][algorithm] = filename
                    # KNN and decision tree form the matched 2/5/10 Hz experiment.
                    if algorithm in ("linear", "knn", "tree") and score > best_score:
                        best_score = score
                        frequency_manifest["best"] = algorithm

                    if task != "speed" and frequency == 10 and algorithm in ("knn", "knn_select", "knn_pca"):
                        representation = {"knn": "Tüm özellikler", "knn_select": "Seçilen 10", "knn_pca": "PCA 8"}[algorithm]
                        item = {"task": task, "representation": representation, "test_macro_f1": test["macro_f1"]}
                        if algorithm == "knn_select":
                            item["selected_features"] = [name for name, selected in zip(FEATURE_NAMES, estimator.named_steps["select"].get_support()) if selected]
                        elif algorithm == "knn_pca":
                            item["explained_variance"] = float(estimator.named_steps["pca"].explained_variance_ratio_.sum())
                        variants.append(item)
                    if algorithm == "tree" and frequency == 10:
                        for name, importance in zip(FEATURE_NAMES, estimator.named_steps["model"].feature_importances_):
                            feature_importance.append({"task": task, "feature": name, "importance": float(importance)})

                    value = test.get("macro_f1", test.get("mae_mps"))
                    print(f"{task:5} {frequency:2} Hz {algorithm:10} test {'MAE' if task == 'speed' else 'F1'} = {value:.4f}", flush=True)
                task_manifest["frequencies"][str(frequency)] = frequency_manifest
            manifest["tasks"][task] = task_manifest

    metrics_path.write_text(json.dumps(metrics, ensure_ascii=False, indent=2), encoding="utf-8")
    manifest_path.write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
    (RESULTS / "feature_variants.json").write_text(json.dumps(variants, ensure_ascii=False, indent=2), encoding="utf-8")
    pd.DataFrame(feature_importance).to_csv(RESULTS / "feature_importance.csv", index=False, encoding="utf-8-sig")
    flat = []
    for row in metrics:
        fields = {k: v for k, v in row.items() if k not in ("validation", "test")}
        fields.update({f"validation_{key}": value for key, value in row["validation"].items() if isinstance(value, float)})
        fields.update({f"test_{key}": value for key, value in row["test"].items() if isinstance(value, float)})
        flat.append(fields)
    pd.DataFrame(flat).to_csv(RESULTS / "model_comparison.csv", index=False, encoding="utf-8-sig")
    plot_results(metrics, manifest, variants)
    print("Model training and evaluation complete.", flush=True)
    return manifest


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args()
    run(force=args.force)
