from __future__ import annotations

import json
import os
import random
import re
import time
import warnings
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any
from urllib.request import urlretrieve

import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from sklearn.base import clone
from sklearn.decomposition import LatentDirichletAllocation
from sklearn.exceptions import ConvergenceWarning
from sklearn.feature_extraction.text import CountVectorizer, TfidfVectorizer
from sklearn.linear_model import LogisticRegression, SGDClassifier
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, f1_score
from sklearn.model_selection import GridSearchCV, StratifiedKFold, train_test_split
from sklearn.naive_bayes import ComplementNB, MultinomialNB
from sklearn.pipeline import FeatureUnion, Pipeline
from sklearn.preprocessing import LabelEncoder
from sklearn.svm import LinearSVC
from torch.utils.data import DataLoader, TensorDataset

warnings.filterwarnings("ignore", category=ConvergenceWarning)

DATA_URL = "https://github.com/mhjabreel/CharCnn_Keras/raw/master/data/ag_news_csv/train.csv"
DATA_PATH = Path("ag-news-25k.csv")

OUTPUT_DIR = Path("nlp_lab_output")
PLOTS_DIR = OUTPUT_DIR / "plots"
MODELS_DIR = OUTPUT_DIR / "models"
REPORTS_DIR = OUTPUT_DIR / "reports"

RESULTS_JSON = OUTPUT_DIR / "results_summary.json"
RESULTS_CSV = OUTPUT_DIR / "model_metrics.csv"
ERRORS_JSON = REPORTS_DIR / "error_analysis.json"
TOP_TERMS_JSON = REPORTS_DIR / "top_terms_by_class.json"
LDA_TOPICS_JSON = REPORTS_DIR / "lda_topics.json"
LDA_HEATMAP_PLOT = PLOTS_DIR / "lda_doc_topic_heatmap.png"
MULTILABEL_SWEEP_JSON = REPORTS_DIR / "multilabel_threshold_sweep.json"
MULTILABEL_AMBIGUOUS_JSON = REPORTS_DIR / "multilabel_ambiguous_docs.json"
MULTILABEL_OVERLAP_PLOT = PLOTS_DIR / "multilabel_overlap_matrix.png"

SEED = 42
TEST_SIZE = 0.2
VALIDATION_SIZE_FROM_TRAIN = 0.15
CV_SPLITS = 3
TOP_ERROR_SAMPLES_PER_MODEL = 15
TOP_TERMS_PER_CLASS = 15
LDA_N_COMPONENTS_FIXED = 50
LDA_CV_SPLITS = 3
LDA_MAX_ITER = 10
LDA_MAX_FEATURES = 5000
LDA_TFIDF_MAX_FEATURES = 10000
LDA_TOP_WORDS_PER_TOPIC = 15
LDA_HEATMAP_SAMPLE_SIZE = 30
LDA_FIT_VERBOSE = 1
LDA_BATCH_SIZE = 512
MULTILABEL_THRESHOLDS = [0.10, 0.15, 0.20, 0.25, 0.30, 0.35, 0.40]
MULTILABEL_TOP_AMBIGUOUS = 40
MULTILABEL_TOP_OVERLAP_PAIRS = 5
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"


@dataclass
class ModelRunResult:
    model_name: str
    best_params: dict[str, Any]
    test_accuracy: float
    test_macro_f1: float
    test_weighted_f1: float
    cv_accuracy_mean: float | None
    cv_accuracy_std: float | None
    cv_macro_f1_mean: float | None
    cv_macro_f1_std: float | None
    train_seconds: float
    confusion_matrix: list[list[int]]
    per_class_f1: dict[str, float]
    classification_report: dict[str, Any]
    artifact_path: str


class DeepTextClassifier(nn.Module):
    def __init__(self, input_dim: int, output_dim: int, hidden_dims: tuple[int, int] = (256, 128), dropout: float = 0.35) -> None:
        super().__init__()
        self.network = nn.Sequential(
            nn.Linear(input_dim, hidden_dims[0]),
            nn.BatchNorm1d(hidden_dims[0]),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dims[0], hidden_dims[1]),
            nn.BatchNorm1d(hidden_dims[1]),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dims[1], output_dim),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.network(x)


def ensure_directories() -> None:
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    PLOTS_DIR.mkdir(parents=True, exist_ok=True)
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)


def set_global_seed(seed: int) -> None:
    os.environ["PYTHONHASHSEED"] = str(seed)
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def ensure_dataset(path: Path) -> Path:
    if path.exists():
        print(f"Датасет знайдено: {path.resolve()}")
        return path

    raise FileNotFoundError(
        f"Не знайдено файл {path.resolve()}. "
        f"Поклади поряд зі скриптом файл ag-news-25k.csv "
        f"(колонки: category, text) і перезапусти."
    )


def clean_text(text: str) -> str:
    text = str(text).lower()
    text = re.sub(r"<[^>]+>", " ", text)
    text = re.sub(r"http\S+|www\.\S+", " ", text)
    text = re.sub(r"[^a-z\s]", " ", text)
    text = re.sub(r"\b[a-z]\b", " ", text)
    text = re.sub(r"\s+", " ", text).strip()
    return text


def token_count(text: str) -> int:
    return len(text.split())


def save_plot(path: Path) -> None:
    plt.tight_layout()
    plt.savefig(path, dpi=160, bbox_inches="tight")


def plot_class_distribution(df: pd.DataFrame) -> None:
    counts = df["category"].value_counts().sort_index()
    plt.figure(figsize=(10, 6))
    plt.bar(counts.index, counts.values)
    plt.title("Розподіл документів за категоріями")
    plt.xlabel("Категорія")
    plt.ylabel("Кількість текстів")
    plt.xticks(rotation=20)
    save_plot(PLOTS_DIR / "class_distribution.png")


def plot_text_length_distribution(df: pd.DataFrame) -> None:
    plt.figure(figsize=(10, 6))
    plt.hist(df["token_count"], bins=30)
    plt.title("Розподіл довжини текстів")
    plt.xlabel("Кількість токенів")
    plt.ylabel("Кількість документів")
    save_plot(PLOTS_DIR / "text_length_distribution.png")


def plot_per_class_average_length(df: pd.DataFrame) -> None:
    mean_lengths = df.groupby("category")["token_count"].mean().sort_index()
    plt.figure(figsize=(10, 6))
    plt.bar(mean_lengths.index, mean_lengths.values)
    plt.title("Середня довжина текстів за класами")
    plt.xlabel("Категорія")
    plt.ylabel("Середня кількість токенів")
    plt.xticks(rotation=20)
    save_plot(PLOTS_DIR / "avg_length_per_class.png")


def plot_confusion_matrix(cm: np.ndarray, labels: list[str], title: str, output_path: Path) -> None:
    plt.figure(figsize=(8, 6))
    plt.imshow(cm, interpolation="nearest")
    plt.title(title)
    plt.colorbar()

    ticks = np.arange(len(labels))
    plt.xticks(ticks, labels, rotation=25)
    plt.yticks(ticks, labels)
    plt.xlabel("Передбачений клас")
    plt.ylabel("Справжній клас")

    threshold = cm.max() / 2 if cm.size else 0
    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            plt.text(
                j,
                i,
                str(cm[i, j]),
                ha="center",
                va="center",
                color="white" if cm[i, j] > threshold else "black",
            )

    save_plot(output_path)


def plot_model_comparison(results: list[ModelRunResult]) -> None:
    df = pd.DataFrame(
        [
            {
                "model_name": item.model_name,
                "test_accuracy": item.test_accuracy,
                "test_macro_f1": item.test_macro_f1,
                "test_weighted_f1": item.test_weighted_f1,
            }
            for item in results
        ]
    ).sort_values("test_macro_f1", ascending=False)

    for metric in ["test_accuracy", "test_macro_f1", "test_weighted_f1"]:
        plt.figure(figsize=(10, 6))
        plt.bar(df["model_name"], df[metric])
        plt.title(f"Порівняння моделей за метрикою {metric}")
        plt.xlabel("Модель")
        plt.ylabel(metric)
        plt.xticks(rotation=20)
        save_plot(PLOTS_DIR / f"comparison_{metric}.png")


def plot_training_history(history: dict[str, list[float]]) -> None:
    epochs = list(range(1, len(history["train_loss"]) + 1))

    plt.figure(figsize=(10, 6))
    plt.plot(epochs, history["train_loss"], label="Train loss")
    plt.plot(epochs, history["val_loss"], label="Validation loss")
    plt.title("Динаміка loss для нейромережі")
    plt.xlabel("Епоха")
    plt.ylabel("Loss")
    plt.legend()
    save_plot(PLOTS_DIR / "neural_loss_curve.png")

    plt.figure(figsize=(10, 6))
    plt.plot(epochs, history["train_accuracy"], label="Train accuracy")
    plt.plot(epochs, history["val_accuracy"], label="Validation accuracy")
    plt.title("Динаміка accuracy для нейромережі")
    plt.xlabel("Епоха")
    plt.ylabel("Accuracy")
    plt.legend()
    save_plot(PLOTS_DIR / "neural_accuracy_curve.png")


def build_dataset_summary(df: pd.DataFrame) -> dict[str, Any]:
    return {
        "rows": int(df.shape[0]),
        "classes": sorted(df["category"].unique().tolist()),
        "class_counts": {k: int(v) for k, v in df["category"].value_counts().sort_index().to_dict().items()},
        "text_length_stats": {
            "mean": float(df["token_count"].mean()),
            "median": float(df["token_count"].median()),
            "std": float(df["token_count"].std()),
            "min": int(df["token_count"].min()),
            "max": int(df["token_count"].max()),
        },
        "empty_clean_text_rows": int((df["clean_text"].str.len() == 0).sum()),
    }


def extract_top_terms_by_class(texts: pd.Series, labels: pd.Series, top_k: int = TOP_TERMS_PER_CLASS) -> dict[str, list[str]]:
    vectorizer = TfidfVectorizer(
        stop_words="english",
        max_features=15000,
        ngram_range=(1, 2),
        min_df=2,
        sublinear_tf=True,
    )
    matrix = vectorizer.fit_transform(texts)
    feature_names = np.array(vectorizer.get_feature_names_out())

    top_terms: dict[str, list[str]] = {}
    for label in sorted(labels.unique()):
        class_mask = (labels == label).to_numpy()
        mean_vector = np.asarray(matrix[class_mask].mean(axis=0)).ravel()
        indices = mean_vector.argsort()[::-1][:top_k]
        top_terms[label] = feature_names[indices].tolist()

    return top_terms


def evaluate_predictions(y_true: pd.Series, y_pred: np.ndarray, labels: list[str]) -> dict[str, Any]:
    report = classification_report(y_true, y_pred, output_dict=True, zero_division=0)
    return {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "macro_f1": float(f1_score(y_true, y_pred, average="macro")),
        "weighted_f1": float(f1_score(y_true, y_pred, average="weighted")),
        "per_class_f1": {label: float(report[label]["f1-score"]) for label in labels},
        "classification_report": report,
        "confusion_matrix": confusion_matrix(y_true, y_pred, labels=labels).tolist(),
    }


def build_classic_model_registry() -> dict[str, tuple[Pipeline, dict[str, list[Any]]]]:
    base_tfidf = dict(
        stop_words="english",
        sublinear_tf=True,
        max_features=12000,
        ngram_range=(1, 2),
        min_df=2,
    )
    return {
        "MultinomialNB": (
            Pipeline(
                steps=[
                    ("tfidf", TfidfVectorizer(**base_tfidf)),
                    ("clf", MultinomialNB()),
                ]
            ),
            {"clf__alpha": [0.1, 0.3, 1.0]},
        ),
        "ComplementNB": (
            Pipeline(
                steps=[
                    ("tfidf", TfidfVectorizer(**base_tfidf)),
                    ("clf", ComplementNB()),
                ]
            ),
            {"clf__alpha": [0.1, 0.3, 1.0]},
        ),
        "LogisticRegression": (
            Pipeline(
                steps=[
                    ("tfidf", TfidfVectorizer(**base_tfidf)),
                    ("clf", LogisticRegression(max_iter=4000, solver="lbfgs", random_state=SEED)),
                ]
            ),
            {"clf__C": [0.5, 1.0, 2.0]},
        ),
        "LinearSVC": (
            Pipeline(
                steps=[
                    ("tfidf", TfidfVectorizer(**base_tfidf)),
                    ("clf", LinearSVC(random_state=SEED)),
                ]
            ),
            {"clf__C": [0.5, 1.0, 2.0]},
        ),
        "SGDClassifier": (
            Pipeline(
                steps=[
                    ("tfidf", TfidfVectorizer(**base_tfidf)),
                    (
                        "clf",
                        SGDClassifier(
                            loss="hinge",
                            penalty="l2",
                            max_iter=2500,
                            tol=1e-3,
                            random_state=SEED,
                        ),
                    ),
                ]
            ),
            {"clf__alpha": [1e-4, 5e-4, 1e-3]},
        ),
    }


def cross_validate_estimator(estimator: Pipeline, X: pd.Series, y: pd.Series, cv: StratifiedKFold) -> dict[str, float]:
    accuracy_scores: list[float] = []
    macro_f1_scores: list[float] = []

    for train_idx, val_idx in cv.split(X, y):
        fold_model = clone(estimator)
        X_train_fold = X.iloc[train_idx]
        X_val_fold = X.iloc[val_idx]
        y_train_fold = y.iloc[train_idx]
        y_val_fold = y.iloc[val_idx]

        fold_model.fit(X_train_fold, y_train_fold)
        fold_predictions = fold_model.predict(X_val_fold)

        accuracy_scores.append(accuracy_score(y_val_fold, fold_predictions))
        macro_f1_scores.append(f1_score(y_val_fold, fold_predictions, average="macro"))

    return {
        "cv_accuracy_mean": float(np.mean(accuracy_scores)),
        "cv_accuracy_std": float(np.std(accuracy_scores)),
        "cv_macro_f1_mean": float(np.mean(macro_f1_scores)),
        "cv_macro_f1_std": float(np.std(macro_f1_scores)),
    }


def run_grid_search(
    model_name: str,
    pipeline: Pipeline,
    param_grid: dict[str, list[Any]],
    X_train: pd.Series,
    y_train: pd.Series,
    cv: StratifiedKFold,
    verbose: int = 0,
    n_jobs: int = -1,
    scoring: Any = None,
    refit: Any = "f1_macro",
) -> GridSearchCV:
    if scoring is None:
        scoring = {"f1_macro": "f1_macro", "accuracy": "accuracy"}
    n_candidates = int(np.prod([len(values) for values in param_grid.values()])) if param_grid else 1
    n_fits = n_candidates * cv.get_n_splits()
    print(f"\nПідбір гіперпараметрів для моделі: {model_name}")
    print(
        f"  кандидатів={n_candidates}, фолдів={cv.get_n_splits()}, "
        f"всього fit-ів={n_fits}, n_jobs={n_jobs}, verbose={verbose}"
    )
    started_at = time.perf_counter()
    search = GridSearchCV(
        estimator=pipeline,
        param_grid=param_grid,
        scoring=scoring,
        cv=cv,
        n_jobs=n_jobs,
        verbose=verbose,
        refit=refit,
    )
    search.fit(X_train, y_train)
    elapsed = time.perf_counter() - started_at
    print(f"Найкращі параметри {model_name}: {search.best_params_}")
    print(f"Найкращий CV macro F1: {search.best_score_:.4f}")
    print(f"Час підбору {model_name}: {elapsed:.1f} с")
    return search


def cv_stats_from_grid_search(search: GridSearchCV) -> dict[str, float | None]:
    cv_results = search.cv_results_
    best_index = int(search.best_index_)

    if "mean_test_f1_macro" in cv_results:
        return {
            "cv_accuracy_mean": float(cv_results["mean_test_accuracy"][best_index]),
            "cv_accuracy_std": float(cv_results["std_test_accuracy"][best_index]),
            "cv_macro_f1_mean": float(cv_results["mean_test_f1_macro"][best_index]),
            "cv_macro_f1_std": float(cv_results["std_test_f1_macro"][best_index]),
        }

    return {
        "cv_accuracy_mean": None,
        "cv_accuracy_std": None,
        "cv_macro_f1_mean": float(cv_results["mean_test_score"][best_index]),
        "cv_macro_f1_std": float(cv_results["std_test_score"][best_index]),
    }


def run_classic_models(X_train: pd.Series, X_test: pd.Series, y_train: pd.Series, y_test: pd.Series, labels: list[str]) -> tuple[list[ModelRunResult], dict[str, np.ndarray]]:
    registry = build_classic_model_registry()
    cv = StratifiedKFold(n_splits=CV_SPLITS, shuffle=True, random_state=SEED)

    results: list[ModelRunResult] = []
    predictions_by_model: dict[str, np.ndarray] = {}

    for model_name, (pipeline, param_grid) in registry.items():
        started_at = time.perf_counter()
        search = run_grid_search(model_name, pipeline, param_grid, X_train, y_train, cv)
        best_model = search.best_estimator_
        cv_stats = cv_stats_from_grid_search(search)

        predictions = best_model.predict(X_test)
        metrics = evaluate_predictions(y_test, predictions, labels)
        predictions_by_model[model_name] = predictions

        artifact_path = MODELS_DIR / f"{model_name}.joblib"
        joblib.dump(best_model, artifact_path)

        cm = np.array(metrics["confusion_matrix"])
        plot_confusion_matrix(
            cm=cm,
            labels=labels,
            title=f"Confusion Matrix — {model_name}",
            output_path=PLOTS_DIR / f"confusion_matrix_{model_name}.png",
        )

        elapsed = time.perf_counter() - started_at

        result = ModelRunResult(
            model_name=model_name,
            best_params=search.best_params_,
            test_accuracy=metrics["accuracy"],
            test_macro_f1=metrics["macro_f1"],
            test_weighted_f1=metrics["weighted_f1"],
            cv_accuracy_mean=cv_stats["cv_accuracy_mean"],
            cv_accuracy_std=cv_stats["cv_accuracy_std"],
            cv_macro_f1_mean=cv_stats["cv_macro_f1_mean"],
            cv_macro_f1_std=cv_stats["cv_macro_f1_std"],
            train_seconds=float(elapsed),
            confusion_matrix=metrics["confusion_matrix"],
            per_class_f1=metrics["per_class_f1"],
            classification_report=metrics["classification_report"],
            artifact_path=str(artifact_path.resolve()),
        )
        results.append(result)

        print(
            f"{model_name}: "
            f"test_accuracy={result.test_accuracy:.4f}, "
            f"test_macro_f1={result.test_macro_f1:.4f}, "
            f"cv_macro_f1_mean={result.cv_macro_f1_mean:.4f}"
        )

    return results, predictions_by_model


def build_lda_only_pipeline() -> Pipeline:
    return Pipeline(
        steps=[
            (
                "count",
                CountVectorizer(
                    stop_words="english",
                    max_features=LDA_MAX_FEATURES,
                    min_df=2,
                ),
            ),
            (
                "lda",
                LatentDirichletAllocation(
                    n_components=LDA_N_COMPONENTS_FIXED,
                    learning_method="online",
                    max_iter=LDA_MAX_ITER,
                    batch_size=LDA_BATCH_SIZE,
                    random_state=SEED,
                    evaluate_every=0,
                    n_jobs=-1,
                    verbose=LDA_FIT_VERBOSE,
                ),
            ),
            (
                "clf",
                LogisticRegression(max_iter=4000, C=2.0, solver="lbfgs", random_state=SEED),
            ),
        ]
    )


def build_lda_tfidf_pipeline() -> Pipeline:
    lda_branch = Pipeline(
        steps=[
            (
                "count",
                CountVectorizer(
                    stop_words="english",
                    max_features=LDA_MAX_FEATURES,
                    min_df=2,
                ),
            ),
            (
                "lda",
                LatentDirichletAllocation(
                    n_components=LDA_N_COMPONENTS_FIXED,
                    learning_method="online",
                    max_iter=LDA_MAX_ITER,
                    batch_size=LDA_BATCH_SIZE,
                    random_state=SEED,
                    evaluate_every=0,
                    n_jobs=-1,
                    verbose=LDA_FIT_VERBOSE,
                ),
            ),
        ]
    )
    features = FeatureUnion(
        transformer_list=[
            (
                "tfidf",
                TfidfVectorizer(
                    stop_words="english",
                    max_features=LDA_TFIDF_MAX_FEATURES,
                    ngram_range=(1, 2),
                    min_df=2,
                    sublinear_tf=True,
                ),
            ),
            ("lda_topics", lda_branch),
        ]
    )
    return Pipeline(
        steps=[
            ("features", features),
            (
                "clf",
                LogisticRegression(max_iter=4000, C=2.0, solver="lbfgs", random_state=SEED),
            ),
        ]
    )


def extract_lda_components(best_model: Pipeline, model_name: str) -> tuple[CountVectorizer, LatentDirichletAllocation]:
    if model_name == "LDA_only":
        return best_model.named_steps["count"], best_model.named_steps["lda"]
    lda_branch = best_model.named_steps["features"].transformer_list[1][1]
    return lda_branch.named_steps["count"], lda_branch.named_steps["lda"]


def extract_top_words_per_topic(
    count_vectorizer: CountVectorizer,
    lda: LatentDirichletAllocation,
    top_n: int = LDA_TOP_WORDS_PER_TOPIC,
) -> dict[str, list[str]]:
    feature_names = np.array(count_vectorizer.get_feature_names_out())
    topics: dict[str, list[str]] = {}
    for topic_idx, topic_weights in enumerate(lda.components_):
        top_word_indices = topic_weights.argsort()[::-1][:top_n]
        topics[f"topic_{topic_idx:02d}"] = feature_names[top_word_indices].tolist()
    return topics


def plot_lda_doc_topic_heatmap(
    count_vectorizer: CountVectorizer,
    lda: LatentDirichletAllocation,
    X_test: pd.Series,
    sample_size: int = LDA_HEATMAP_SAMPLE_SIZE,
) -> None:
    rng = np.random.default_rng(SEED)
    n_docs = len(X_test)
    take = min(sample_size, n_docs)
    sampled_positions = rng.choice(n_docs, size=take, replace=False)
    sampled_texts = X_test.iloc[sampled_positions]

    counts = count_vectorizer.transform(sampled_texts)
    topic_distribution = lda.transform(counts)

    plt.figure(figsize=(14, 7))
    plt.imshow(topic_distribution, aspect="auto", cmap="viridis")
    plt.colorbar(label="Вага теми")
    plt.title(f"Розподіл тем по документах (n_topics={lda.n_components})")
    plt.xlabel("Тема")
    plt.ylabel("Документ (випадкова вибірка з тесту)")
    save_plot(LDA_HEATMAP_PLOT)


def run_lda_models(
    X_train: pd.Series,
    X_test: pd.Series,
    y_train: pd.Series,
    y_test: pd.Series,
    labels: list[str],
) -> tuple[list[ModelRunResult], dict[str, np.ndarray]]:
    cv = StratifiedKFold(n_splits=LDA_CV_SPLITS, shuffle=True, random_state=SEED)

    configs: list[tuple[str, Pipeline]] = [
        ("LDA_only", build_lda_only_pipeline()),
        ("LDA+TFIDF", build_lda_tfidf_pipeline()),
    ]

    results: list[ModelRunResult] = []
    predictions_by_model: dict[str, np.ndarray] = {}
    all_topics: dict[str, dict[str, Any]] = {}

    print("\n=== LDA етап стартує ===")
    print(
        f"Фіксований n_components={LDA_N_COMPONENTS_FIXED}, max_iter={LDA_MAX_ITER}, "
        f"learning_method=online, CV={LDA_CV_SPLITS}-fold (швидкий режим)"
    )

    for model_name, pipeline in configs:
        print(f"\n--- {model_name}: fit (без GridSearch) ---")
        started_at = time.perf_counter()

        cv_stats = cross_validate_estimator(pipeline, X_train, y_train, cv)
        print(
            f"{model_name} CV stats: "
            f"acc={cv_stats['cv_accuracy_mean']:.4f}±{cv_stats['cv_accuracy_std']:.4f}, "
            f"macro_f1={cv_stats['cv_macro_f1_mean']:.4f}±{cv_stats['cv_macro_f1_std']:.4f}"
        )

        pipeline.fit(X_train, y_train)
        predictions = pipeline.predict(X_test)
        metrics = evaluate_predictions(y_test, predictions, labels)
        predictions_by_model[model_name] = predictions

        artifact_name = model_name.replace("+", "_plus_")
        artifact_path = MODELS_DIR / f"{artifact_name}.joblib"
        joblib.dump(pipeline, artifact_path)

        cm = np.array(metrics["confusion_matrix"])
        plot_confusion_matrix(
            cm=cm,
            labels=labels,
            title=f"Confusion Matrix — {model_name}",
            output_path=PLOTS_DIR / f"confusion_matrix_{artifact_name}.png",
        )

        count_vectorizer, lda = extract_lda_components(pipeline, model_name)
        topics = extract_top_words_per_topic(count_vectorizer, lda)
        all_topics[model_name] = {
            "n_components": int(lda.n_components),
            "best_params": {"n_components": LDA_N_COMPONENTS_FIXED},
            "topics": topics,
        }

        if model_name == "LDA_only":
            plot_lda_doc_topic_heatmap(count_vectorizer, lda, X_test)

        elapsed = time.perf_counter() - started_at

        result = ModelRunResult(
            model_name=model_name,
            best_params={"n_components": LDA_N_COMPONENTS_FIXED},
            test_accuracy=metrics["accuracy"],
            test_macro_f1=metrics["macro_f1"],
            test_weighted_f1=metrics["weighted_f1"],
            cv_accuracy_mean=cv_stats["cv_accuracy_mean"],
            cv_accuracy_std=cv_stats["cv_accuracy_std"],
            cv_macro_f1_mean=cv_stats["cv_macro_f1_mean"],
            cv_macro_f1_std=cv_stats["cv_macro_f1_std"],
            train_seconds=float(elapsed),
            confusion_matrix=metrics["confusion_matrix"],
            per_class_f1=metrics["per_class_f1"],
            classification_report=metrics["classification_report"],
            artifact_path=str(artifact_path.resolve()),
        )
        results.append(result)

        print(
            f"{model_name}: "
            f"test_accuracy={result.test_accuracy:.4f}, "
            f"test_macro_f1={result.test_macro_f1:.4f}, "
            f"time={elapsed:.0f}s"
        )

    LDA_TOPICS_JSON.write_text(json.dumps(all_topics, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"Топові слова за темами LDA збережено: {LDA_TOPICS_JSON.resolve()}")
    print(f"Heatmap розподілу тем збережено: {LDA_HEATMAP_PLOT.resolve()}")

    return results, predictions_by_model


def vectorize_for_neural_network(X_train: pd.Series, X_val: pd.Series, X_test: pd.Series) -> tuple[TfidfVectorizer, np.ndarray, np.ndarray, np.ndarray]:
    vectorizer = TfidfVectorizer(
        stop_words="english",
        max_features=20000,
        ngram_range=(1, 2),
        min_df=2,
        sublinear_tf=True,
    )
    X_train_vec = vectorizer.fit_transform(X_train).astype(np.float32).toarray()
    X_val_vec = vectorizer.transform(X_val).astype(np.float32).toarray()
    X_test_vec = vectorizer.transform(X_test).astype(np.float32).toarray()
    return vectorizer, X_train_vec, X_val_vec, X_test_vec


def build_data_loader(features: np.ndarray, targets: np.ndarray, batch_size: int, shuffle: bool) -> DataLoader:
    dataset = TensorDataset(
        torch.tensor(features, dtype=torch.float32),
        torch.tensor(targets, dtype=torch.long),
    )
    return DataLoader(dataset, batch_size=batch_size, shuffle=shuffle)


def train_one_epoch(model: nn.Module, loader: DataLoader, optimizer: torch.optim.Optimizer, loss_fn: nn.Module) -> tuple[float, float]:
    model.train()
    total_loss = 0.0
    total_correct = 0
    total_items = 0

    for batch_x, batch_y in loader:
        batch_x = batch_x.to(DEVICE)
        batch_y = batch_y.to(DEVICE)

        optimizer.zero_grad()
        logits = model(batch_x)
        loss = loss_fn(logits, batch_y)
        loss.backward()
        optimizer.step()

        total_loss += loss.item() * batch_x.size(0)
        total_correct += (logits.argmax(dim=1) == batch_y).sum().item()
        total_items += batch_y.size(0)

    return total_loss / total_items, total_correct / total_items


def evaluate_one_epoch(model: nn.Module, loader: DataLoader, loss_fn: nn.Module) -> tuple[float, float]:
    model.eval()
    total_loss = 0.0
    total_correct = 0
    total_items = 0

    with torch.no_grad():
        for batch_x, batch_y in loader:
            batch_x = batch_x.to(DEVICE)
            batch_y = batch_y.to(DEVICE)

            logits = model(batch_x)
            loss = loss_fn(logits, batch_y)

            total_loss += loss.item() * batch_x.size(0)
            total_correct += (logits.argmax(dim=1) == batch_y).sum().item()
            total_items += batch_y.size(0)

    return total_loss / total_items, total_correct / total_items


def run_pytorch_model(X_train_full: pd.Series, X_test: pd.Series, y_train_full: pd.Series, y_test: pd.Series, labels: list[str]) -> tuple[ModelRunResult, np.ndarray]:
    print("\nНавчання моделі: DeepPyTorchMLP")

    X_train, X_val, y_train, y_val = train_test_split(
        X_train_full,
        y_train_full,
        test_size=VALIDATION_SIZE_FROM_TRAIN,
        random_state=SEED,
        stratify=y_train_full,
    )

    vectorizer, X_train_vec, X_val_vec, X_test_vec = vectorize_for_neural_network(X_train, X_val, X_test)

    label_encoder = LabelEncoder()
    y_train_idx = label_encoder.fit_transform(y_train)
    y_val_idx = label_encoder.transform(y_val)
    y_test_idx = label_encoder.transform(y_test)

    train_loader = build_data_loader(X_train_vec, y_train_idx, batch_size=64, shuffle=True)
    val_loader = build_data_loader(X_val_vec, y_val_idx, batch_size=256, shuffle=False)
    test_loader = build_data_loader(X_test_vec, y_test_idx, batch_size=256, shuffle=False)

    model = DeepTextClassifier(
        input_dim=X_train_vec.shape[1],
        output_dim=len(label_encoder.classes_),
        hidden_dims=(256, 128),
        dropout=0.35,
    ).to(DEVICE)

    optimizer = torch.optim.AdamW(model.parameters(), lr=0.0015, weight_decay=1e-4)
    loss_fn = nn.CrossEntropyLoss()

    started_at = time.perf_counter()
    max_epochs = 20
    patience = 4
    best_val_loss = float("inf")
    best_state: dict[str, torch.Tensor] | None = None
    patience_counter = 0

    history = {
        "train_loss": [],
        "val_loss": [],
        "train_accuracy": [],
        "val_accuracy": [],
    }

    for epoch in range(1, max_epochs + 1):
        train_loss, train_acc = train_one_epoch(model, train_loader, optimizer, loss_fn)
        val_loss, val_acc = evaluate_one_epoch(model, val_loader, loss_fn)

        history["train_loss"].append(train_loss)
        history["val_loss"].append(val_loss)
        history["train_accuracy"].append(train_acc)
        history["val_accuracy"].append(val_acc)

        print(
            f"Epoch {epoch:02d} | "
            f"train_loss={train_loss:.4f} | train_acc={train_acc:.4f} | "
            f"val_loss={val_loss:.4f} | val_acc={val_acc:.4f}"
        )

        if val_loss < best_val_loss:
            best_val_loss = val_loss
            best_state = {key: value.detach().cpu().clone() for key, value in model.state_dict().items()}
            patience_counter = 0
        else:
            patience_counter += 1
            if patience_counter >= patience:
                print("Рання зупинка навчання активована.")
                break

    if best_state is not None:
        model.load_state_dict(best_state)

    elapsed = time.perf_counter() - started_at

    model.eval()
    predicted_idx: list[int] = []
    with torch.no_grad():
        for batch_x, _ in test_loader:
            batch_x = batch_x.to(DEVICE)
            logits = model(batch_x)
            predicted_idx.extend(logits.argmax(dim=1).cpu().numpy().tolist())

    predictions = label_encoder.inverse_transform(np.array(predicted_idx))
    metrics = evaluate_predictions(y_test, predictions, labels)

    plot_training_history(history)
    plot_confusion_matrix(
        cm=np.array(metrics["confusion_matrix"]),
        labels=labels,
        title="Confusion Matrix — DeepPyTorchMLP",
        output_path=PLOTS_DIR / "confusion_matrix_DeepPyTorchMLP.png",
    )

    vectorizer_path = MODELS_DIR / "DeepPyTorchMLP_vectorizer.joblib"
    encoder_path = MODELS_DIR / "DeepPyTorchMLP_label_encoder.joblib"
    model_path = MODELS_DIR / "DeepPyTorchMLP.pt"

    joblib.dump(vectorizer, vectorizer_path)
    joblib.dump(label_encoder, encoder_path)
    torch.save(
        {
            "model_state_dict": model.state_dict(),
            "input_dim": X_train_vec.shape[1],
            "output_dim": len(label_encoder.classes_),
            "hidden_dims": (256, 128),
            "dropout": 0.35,
            "device": DEVICE,
        },
        model_path,
    )

    result = ModelRunResult(
        model_name="DeepPyTorchMLP",
        best_params={
            "hidden_dims": [256, 128],
            "dropout": 0.35,
            "optimizer": "AdamW",
            "learning_rate": 0.0015,
            "batch_size": 64,
            "max_epochs": max_epochs,
            "early_stopping_patience": patience,
            "vectorizer_max_features": 20000,
            "vectorizer_ngram_range": [1, 2],
        },
        test_accuracy=metrics["accuracy"],
        test_macro_f1=metrics["macro_f1"],
        test_weighted_f1=metrics["weighted_f1"],
        cv_accuracy_mean=None,
        cv_accuracy_std=None,
        cv_macro_f1_mean=None,
        cv_macro_f1_std=None,
        train_seconds=float(elapsed),
        confusion_matrix=metrics["confusion_matrix"],
        per_class_f1=metrics["per_class_f1"],
        classification_report=metrics["classification_report"],
        artifact_path=str(model_path.resolve()),
    )

    return result, predictions


def build_error_analysis(texts: pd.Series, y_true: pd.Series, predictions_by_model: dict[str, np.ndarray]) -> dict[str, Any]:
    output: dict[str, Any] = {}

    for model_name, preds in predictions_by_model.items():
        sample_errors = []
        for text, real, pred in zip(texts, y_true, preds):
            if real != pred:
                sample_errors.append(
                    {
                        "real_class": real,
                        "predicted_class": pred,
                        "text_length_tokens": token_count(text),
                        "text_preview": text[:260] + ("..." if len(text) > 260 else ""),
                    }
                )

        output[model_name] = {
            "total_errors": int((preds != y_true.to_numpy()).sum()),
            "sample_errors": sample_errors[:TOP_ERROR_SAMPLES_PER_MODEL],
        }

    return output


def select_probabilistic_model(
    all_results: list[ModelRunResult],
    X_train: pd.Series,
    y_train: pd.Series,
) -> tuple[str, Any]:
    ranking = sorted(all_results, key=lambda item: item.test_macro_f1, reverse=True)

    for result in ranking:
        if result.model_name == "DeepPyTorchMLP":
            continue
        artifact_path = Path(result.artifact_path)
        if artifact_path.suffix != ".joblib" or not artifact_path.exists():
            continue
        model = joblib.load(artifact_path)
        if hasattr(model, "predict_proba"):
            print(f"Найкраща ймовірнісна модель для multi-label аналізу: {result.model_name}")
            return result.model_name, model

    print("Жодна збережена модель не підтримує predict_proba — навчаю fallback LogisticRegression.")
    fallback = Pipeline(
        steps=[
            (
                "tfidf",
                TfidfVectorizer(
                    stop_words="english",
                    max_features=15000,
                    ngram_range=(1, 2),
                    min_df=2,
                    sublinear_tf=True,
                ),
            ),
            (
                "clf",
                LogisticRegression(max_iter=4000, C=2.0, solver="lbfgs", random_state=SEED),
            ),
        ]
    )
    fallback.fit(X_train, y_train)
    return "LogisticRegression_fallback", fallback


def apply_threshold_with_floor(probabilities: np.ndarray, threshold: float) -> np.ndarray:
    pred_mask = probabilities > threshold
    no_label_rows = pred_mask.sum(axis=1) == 0
    if no_label_rows.any():
        top_indices = probabilities[no_label_rows].argmax(axis=1)
        pred_mask[no_label_rows, top_indices] = True
    return pred_mask


def compute_multilabel_macro_f1(
    pred_mask: np.ndarray,
    y_true_idx: np.ndarray,
    n_classes: int,
) -> float:
    per_class_scores: list[float] = []
    true_mask = np.zeros_like(pred_mask, dtype=bool)
    true_mask[np.arange(len(y_true_idx)), y_true_idx] = True

    for class_idx in range(n_classes):
        tp = int(np.logical_and(true_mask[:, class_idx], pred_mask[:, class_idx]).sum())
        fp = int(np.logical_and(~true_mask[:, class_idx], pred_mask[:, class_idx]).sum())
        fn = int(np.logical_and(true_mask[:, class_idx], ~pred_mask[:, class_idx]).sum())
        if tp == 0:
            per_class_scores.append(0.0)
            continue
        precision = tp / (tp + fp)
        recall = tp / (tp + fn)
        per_class_scores.append(2.0 * precision * recall / (precision + recall))

    return float(np.mean(per_class_scores))


def run_multilabel_threshold_sweep(
    probabilities: np.ndarray,
    y_true_idx: np.ndarray,
    n_classes: int,
    thresholds: list[float] = MULTILABEL_THRESHOLDS,
) -> list[dict[str, float]]:
    sweep: list[dict[str, float]] = []
    for threshold in thresholds:
        pred_mask = apply_threshold_with_floor(probabilities, threshold)
        avg_labels = float(pred_mask.sum(axis=1).mean())
        frac_multi = float((pred_mask.sum(axis=1) >= 2).mean())
        macro_f1 = compute_multilabel_macro_f1(pred_mask, y_true_idx, n_classes)
        sweep.append(
            {
                "threshold": float(threshold),
                "avg_labels_per_doc": avg_labels,
                "fraction_multi_label": frac_multi,
                "macro_f1": macro_f1,
            }
        )
    return sweep


def find_ambiguous_documents(
    probabilities: np.ndarray,
    classes_arr: np.ndarray,
    y_true: pd.Series,
    texts: pd.Series,
    threshold: float,
    top_n: int = MULTILABEL_TOP_AMBIGUOUS,
) -> list[dict[str, Any]]:
    pred_mask = apply_threshold_with_floor(probabilities, threshold)
    multi_label_mask = pred_mask.sum(axis=1) >= 2
    if not multi_label_mask.any():
        return []

    eps = 1e-12
    entropies = -np.sum(probabilities * np.log(probabilities + eps), axis=1)

    multi_indices = np.where(multi_label_mask)[0]
    ordered = multi_indices[np.argsort(-entropies[multi_indices])][:top_n]

    docs: list[dict[str, Any]] = []
    for position in ordered:
        predicted_labels = []
        for class_idx in range(len(classes_arr)):
            if pred_mask[position, class_idx]:
                predicted_labels.append(
                    {
                        "label": str(classes_arr[class_idx]),
                        "probability": float(probabilities[position, class_idx]),
                    }
                )
        predicted_labels.sort(key=lambda item: -item["probability"])

        text = str(texts.iloc[position])
        docs.append(
            {
                "true_label": str(y_true.iloc[position]),
                "predicted_labels": predicted_labels,
                "entropy": float(entropies[position]),
                "n_predicted_labels": int(pred_mask[position].sum()),
                "text_preview": text[:260] + ("..." if len(text) > 260 else ""),
            }
        )
    return docs


def compute_class_overlap_matrix(
    pred_mask: np.ndarray,
    y_true_idx: np.ndarray,
    classes_arr: np.ndarray,
) -> np.ndarray:
    n_classes = len(classes_arr)
    overlap = np.zeros((n_classes, n_classes), dtype=float)

    for true_class_idx in range(n_classes):
        class_rows = y_true_idx == true_class_idx
        class_size = int(class_rows.sum())
        if class_size == 0:
            continue
        for other_class_idx in range(n_classes):
            if other_class_idx == true_class_idx:
                continue
            secondary_count = int(pred_mask[class_rows, other_class_idx].sum())
            overlap[true_class_idx, other_class_idx] = secondary_count / class_size
    return overlap


def plot_multilabel_overlap(overlap: np.ndarray, classes_arr: np.ndarray) -> None:
    n_classes = len(classes_arr)
    colors = plt.cm.tab20(np.linspace(0, 1, n_classes))
    bottom = np.zeros(n_classes)

    plt.figure(figsize=(11, 7))
    for other_class_idx in range(n_classes):
        plt.bar(
            classes_arr,
            overlap[:, other_class_idx],
            bottom=bottom,
            label=str(classes_arr[other_class_idx]),
            color=colors[other_class_idx],
        )
        bottom += overlap[:, other_class_idx]

    plt.title("Частка вторинних міток за справжнім класом (multi-label overlap)")
    plt.xlabel("Справжній клас")
    plt.ylabel("Сумарна частка документів з вторинною міткою")
    plt.xticks(rotation=20)
    plt.legend(title="Вторинна мітка", loc="upper right", fontsize=9, ncol=1)
    save_plot(MULTILABEL_OVERLAP_PLOT)


def run_multilabel_analysis(
    all_results: list[ModelRunResult],
    X_train: pd.Series,
    X_test: pd.Series,
    y_train: pd.Series,
    y_test: pd.Series,
    labels: list[str],
) -> dict[str, Any]:
    print("\nMulti-label аналіз: пошук документів з кількома вірогідними темами")

    chosen_name, chosen_model = select_probabilistic_model(all_results, X_train, y_train)
    probabilities = chosen_model.predict_proba(X_test)
    classes_arr = np.asarray(chosen_model.classes_)

    y_test_reset = y_test.reset_index(drop=True)
    X_test_reset = X_test.reset_index(drop=True)
    y_true_idx = np.array(
        [int(np.where(classes_arr == value)[0][0]) for value in y_test_reset.to_numpy()]
    )
    n_classes = len(classes_arr)

    sweep = run_multilabel_threshold_sweep(probabilities, y_true_idx, n_classes)
    best_entry = max(sweep, key=lambda item: item["macro_f1"])
    best_threshold = float(best_entry["threshold"])

    sweep_payload = {
        "source_model": chosen_name,
        "n_test_documents": int(len(X_test_reset)),
        "thresholds": sweep,
        "best_threshold": best_threshold,
        "best_macro_f1": best_entry["macro_f1"],
    }
    MULTILABEL_SWEEP_JSON.write_text(
        json.dumps(sweep_payload, ensure_ascii=False, indent=2), encoding="utf-8"
    )

    final_pred_mask = apply_threshold_with_floor(probabilities, best_threshold)
    multi_label_count = int((final_pred_mask.sum(axis=1) >= 2).sum())

    ambiguous_docs = find_ambiguous_documents(
        probabilities=probabilities,
        classes_arr=classes_arr,
        y_true=y_test_reset,
        texts=X_test_reset,
        threshold=best_threshold,
    )
    ambiguous_payload = {
        "source_model": chosen_name,
        "threshold": best_threshold,
        "n_multi_label_documents": multi_label_count,
        "documents": ambiguous_docs,
    }
    MULTILABEL_AMBIGUOUS_JSON.write_text(
        json.dumps(ambiguous_payload, ensure_ascii=False, indent=2), encoding="utf-8"
    )

    overlap = compute_class_overlap_matrix(final_pred_mask, y_true_idx, classes_arr)
    plot_multilabel_overlap(overlap, classes_arr)

    overlap_pairs: list[tuple[str, str, float]] = []
    for i in range(n_classes):
        for j in range(n_classes):
            if i == j:
                continue
            overlap_pairs.append((str(classes_arr[i]), str(classes_arr[j]), float(overlap[i, j])))
    overlap_pairs.sort(key=lambda item: -item[2])
    top_pairs = overlap_pairs[:MULTILABEL_TOP_OVERLAP_PAIRS]

    print("\nMulti-label підсумок")
    print("-" * 80)
    print(f"Базова модель для predict_proba: {chosen_name}")
    print(f"Оптимальний поріг (за macro F1): {best_threshold:.2f}")
    print(f"Multi-topic документів на тесті: {multi_label_count} з {len(X_test_reset)}")
    print(f"Найкращий multi-label macro F1: {best_entry['macro_f1']:.4f}")
    print(f"Середня кількість міток на документ: {best_entry['avg_labels_per_doc']:.3f}")
    print("Топ перекриттів класів (справжній -> вторинний, частка документів):")
    for primary, secondary, fraction in top_pairs:
        print(f"  {primary:12s} -> {secondary:12s}: {fraction:.3f}")
    print("-" * 80)

    return {
        "source_model": chosen_name,
        "best_threshold": best_threshold,
        "best_macro_f1": best_entry["macro_f1"],
        "multi_label_count": multi_label_count,
        "top_overlap_pairs": [
            {"primary": pair[0], "secondary": pair[1], "fraction": pair[2]} for pair in top_pairs
        ],
        "sweep": sweep,
    }


def save_metrics_table(results: list[ModelRunResult]) -> None:
    df = pd.DataFrame(
        [
            {
                "model_name": item.model_name,
                "test_accuracy": item.test_accuracy,
                "test_macro_f1": item.test_macro_f1,
                "test_weighted_f1": item.test_weighted_f1,
                "cv_accuracy_mean": item.cv_accuracy_mean,
                "cv_accuracy_std": item.cv_accuracy_std,
                "cv_macro_f1_mean": item.cv_macro_f1_mean,
                "cv_macro_f1_std": item.cv_macro_f1_std,
                "train_seconds": item.train_seconds,
                "artifact_path": item.artifact_path,
            }
            for item in results
        ]
    ).sort_values(["test_macro_f1", "test_accuracy"], ascending=False)

    df.to_csv(RESULTS_CSV, index=False, encoding="utf-8-sig")


def save_summary_json(dataset_summary: dict[str, Any], split_summary: dict[str, Any], top_terms_by_class: dict[str, list[str]], results: list[ModelRunResult], error_analysis: dict[str, Any]) -> None:
    payload = {
        "dataset_summary": dataset_summary,
        "split_summary": split_summary,
        "top_terms_by_class": top_terms_by_class,
        "models": [asdict(item) for item in results],
        "best_model": max(results, key=lambda item: item.test_macro_f1).model_name,
        "device": DEVICE,
        "seed": SEED,
    }

    RESULTS_JSON.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    ERRORS_JSON.write_text(json.dumps(error_analysis, ensure_ascii=False, indent=2), encoding="utf-8")
    TOP_TERMS_JSON.write_text(json.dumps(top_terms_by_class, ensure_ascii=False, indent=2), encoding="utf-8")


def print_final_leaderboard(results: list[ModelRunResult]) -> None:
    ranking = sorted(results, key=lambda item: (item.test_macro_f1, item.test_accuracy), reverse=True)

    print("\nПІДСУМКОВИЙ РЕЙТИНГ МОДЕЛЕЙ")
    print("-" * 80)
    for index, result in enumerate(ranking, start=1):
        cv_part = f"{result.cv_macro_f1_mean:.4f}" if result.cv_macro_f1_mean is not None else "N/A"
        print(
            f"{index}. {result.model_name:18s} | "
            f"test_accuracy={result.test_accuracy:.4f} | "
            f"test_macro_f1={result.test_macro_f1:.4f} | "
            f"cv_macro_f1_mean={cv_part}"
        )
    print("-" * 80)
    print(f"Найкраща модель: {ranking[0].model_name}")


def main() -> None:
    ensure_directories()
    set_global_seed(SEED)

    dataset_file = ensure_dataset(DATA_PATH)
    df = pd.read_csv(dataset_file)

    if not {"category", "text"}.issubset(df.columns):
        raise ValueError("CSV-файл повинен містити колонки 'category' та 'text'.")

    df["clean_text"] = df["text"].astype(str).apply(clean_text)
    df = df[df["clean_text"].str.len() > 0].copy()
    df["token_count"] = df["clean_text"].apply(token_count)

    dataset_summary = build_dataset_summary(df)
    top_terms_by_class = extract_top_terms_by_class(df["clean_text"], df["category"])

    plot_class_distribution(df)
    plot_text_length_distribution(df)
    plot_per_class_average_length(df)

    X_train, X_test, y_train, y_test = train_test_split(
        df["clean_text"],
        df["category"],
        test_size=TEST_SIZE,
        random_state=SEED,
        stratify=df["category"],
    )

    split_summary = {
        "train_size": int(len(X_train)),
        "test_size": int(len(X_test)),
        "test_size_ratio": TEST_SIZE,
        "validation_from_train_ratio_for_neural_model": VALIDATION_SIZE_FROM_TRAIN,
        "random_state": SEED,
        "cv_splits": CV_SPLITS,
    }

    labels = sorted(df["category"].unique().tolist())

    classic_results, classic_predictions = run_classic_models(
        X_train=X_train,
        X_test=X_test,
        y_train=y_train,
        y_test=y_test,
        labels=labels,
    )

    lda_results, lda_predictions = run_lda_models(
        X_train=X_train,
        X_test=X_test,
        y_train=y_train,
        y_test=y_test,
        labels=labels,
    )

    neural_result, neural_predictions = run_pytorch_model(
        X_train_full=X_train,
        X_test=X_test,
        y_train_full=y_train,
        y_test=y_test,
        labels=labels,
    )

    all_results = classic_results + lda_results + [neural_result]
    all_predictions = {
        **classic_predictions,
        **lda_predictions,
        "DeepPyTorchMLP": neural_predictions,
    }

    error_analysis = build_error_analysis(
        texts=X_test.reset_index(drop=True),
        y_true=y_test.reset_index(drop=True),
        predictions_by_model={key: np.array(value) for key, value in all_predictions.items()},
    )

    plot_model_comparison(all_results)
    save_metrics_table(all_results)
    save_summary_json(
        dataset_summary=dataset_summary,
        split_summary=split_summary,
        top_terms_by_class=top_terms_by_class,
        results=all_results,
        error_analysis=error_analysis,
    )
    print_final_leaderboard(all_results)

    run_multilabel_analysis(
        all_results=all_results,
        X_train=X_train,
        X_test=X_test,
        y_train=y_train,
        y_test=y_test,
        labels=labels,
    )

    print("\nАртефакти збережено в директорію:")
    print(OUTPUT_DIR.resolve())
    print("Основні файли:")
    print(f" - {RESULTS_JSON.resolve()}")
    print(f" - {RESULTS_CSV.resolve()}")
    print(f" - {ERRORS_JSON.resolve()}")
    print(f" - {TOP_TERMS_JSON.resolve()}")
    print(f" - {LDA_TOPICS_JSON.resolve()}")
    print(f" - {LDA_HEATMAP_PLOT.resolve()}")
    print(f" - {MULTILABEL_SWEEP_JSON.resolve()}")
    print(f" - {MULTILABEL_AMBIGUOUS_JSON.resolve()}")
    print(f" - {MULTILABEL_OVERLAP_PLOT.resolve()}")


if __name__ == "__main__":
    main()