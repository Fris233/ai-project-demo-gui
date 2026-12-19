import base64
import io
import math
import sys
import time
import uuid
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.ticker import MaxNLocator, StrMethodFormatter
import numpy as np
import pandas as pd
import scipy.sparse as sp
import seaborn as sns
from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import Response
from pydantic import BaseModel
from sklearn.compose import ColumnTransformer
from sklearn.decomposition import PCA
from sklearn.metrics import (
    accuracy_score,
    adjusted_rand_score,
    average_precision_score,
    balanced_accuracy_score,
    calinski_harabasz_score,
    confusion_matrix,
    davies_bouldin_score,
    f1_score,
    log_loss,
    mean_absolute_error,
    mean_squared_error,
    median_absolute_error,
    normalized_mutual_info_score,
    precision_recall_curve,
    precision_score,
    r2_score,
    recall_score,
    roc_auc_score,
    roc_curve,
    silhouette_score,
)
from sklearn.metrics.pairwise import euclidean_distances
from sklearn.pipeline import Pipeline
from sklearn.neighbors import NearestNeighbors

# ---------------------------------------------------------------------------
# Import paths so joblib can unpickle custom wrappers (e.g. Torch MLP, CX9)
# ---------------------------------------------------------------------------
BACKEND_DIR = Path(__file__).parent
PYCHARM_PROJECT_ROOT = BACKEND_DIR.parent.parent / "ML-Project"
#PYCHARM_PROJECT_ROOT = Path("/home/fris/PycharmProjects/ML-Project")
HAKIM_DIR = PYCHARM_PROJECT_ROOT / "Hakim_Classification"
HAKIM_MODELS_DIR = HAKIM_DIR / "Models"

for _p in (
        BACKEND_DIR,
        BACKEND_DIR / "Regression",
        BACKEND_DIR / "Clustering",
        PYCHARM_PROJECT_ROOT,
        HAKIM_DIR,
        HAKIM_MODELS_DIR,
):
    _ps = str(_p)
    if _p.exists() and _ps not in sys.path:
        sys.path.insert(0, _ps)

MODEL_FALLBACK_DIRS = [
    BACKEND_DIR / "models",
    HAKIM_MODELS_DIR,
    ]

# ---------------------------------------------------------------------------
# App & dataset setup
# ---------------------------------------------------------------------------
app = FastAPI()

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

DATA_PATH = BACKEND_DIR / "H2.csv"
df = pd.read_csv(DATA_PATH)

BG_COLOR = "#0b100c"
plt.rcParams["axes.titlepad"] = 12
TEXT_COLOR = "#e2ebd8"
MUTED_TEXT = "#9fb095"
GRID_COLOR = "#2d3b2d"
ACCENT = "#a6d36a"
ACCENT_DARK = "#5f8c3d"
METAL = "#b9beb5"
CORAL = "#e07a5f"
ID_LIKE_COLS = {"agent", "company"}

DOOM_HEATMAP_CMAP = LinearSegmentedColormap.from_list(
    "doom_diverging",
    ["#355c69", "#151f18", "#4e7535", "#a6d36a"],
)

DOOM_COUNT_CMAP = LinearSegmentedColormap.from_list(
    "doom_counts",
    ["#0e1510", "#213622", "#4e7535", "#a6d36a"],
)

DOOM_CLUSTER_COLORS = [
    "#a6d36a", "#5ea8c9", "#e07a5f", "#d9a959", "#b28cd9",
    "#6cd4b0", "#e691b8", "#9eb4cb", "#dce374", "#f0995b",
    "#7ca2f2", "#d97575",
]

# ---------------------------------------------------------------------------
# Default feature schemas & model registry
# ---------------------------------------------------------------------------
CLASSIFICATION_NUM_COLS = [
    "LeadTime", "ArrivalDateYear", "ArrivalDateWeekNumber", "ArrivalDateDayOfMonth",
    "StaysInWeekendNights", "StaysInWeekNights", "Adults", "Children", "Babies",
    "IsRepeatedGuest", "PreviousCancellations", "PreviousBookingsNotCanceled",
    "BookingChanges", "DaysInWaitingList", "ADR", "RequiredCarParkingSpaces",
    "TotalOfSpecialRequests",
]

CLASSIFICATION_CAT_COLS = [
    "ArrivalDateMonth", "Meal", "Country", "MarketSegment", "DistributionChannel",
    "ReservedRoomType", "AssignedRoomType", "DepositType", "Agent", "CustomerType",
]

REGRESSION_NUM_COLS = [c for c in CLASSIFICATION_NUM_COLS if c != "ADR"]
REGRESSION_CAT_COLS = list(CLASSIFICATION_CAT_COLS)

CLUSTERING_NUM_COLS = [
    "LeadTime", "StaysInWeekendNights", "StaysInWeekNights",
    "Adults", "Children", "Babies", "TotalOfSpecialRequests", "ADR",
]
CLUSTERING_CAT_COLS = ["MarketSegment", "CustomerType"]

LEGACY_COLUMN_ALIASES = {
    "RequiredCardParkingSpaces": "RequiredCarParkingSpaces",
}


def _cls_spec(
        display_name: str,
        left_file: str,
        right_file: str,
        left_label: str = "Baseline",
        right_label: str = "Tuned",
) -> Dict[str, Any]:
    return {
        "display_name": display_name,
        "left_label": left_label,
        "right_label": right_label,
        "baseline_file": left_file,
        "tuned_file": right_file,
        "num_cols": CLASSIFICATION_NUM_COLS,
        "cat_cols": CLASSIFICATION_CAT_COLS,
        "target_col": "IsCanceled",
        "positive_label": "Canceled",
        "negative_label": "Not Canceled",
    }


def _reg_spec(
        display_name: str,
        left_file: str,
        right_file: str,
        left_label: str = "Baseline",
        right_label: str = "Tuned",
        target_col: str = "ADR",
) -> Dict[str, Any]:
    return {
        "display_name": display_name,
        "left_label": left_label,
        "right_label": right_label,
        "baseline_file": left_file,
        "tuned_file": right_file,
        "num_cols": REGRESSION_NUM_COLS,
        "cat_cols": REGRESSION_CAT_COLS,
        "target_col": target_col,
    }


def _clu_spec(
        display_name: str,
        left_file: str,
        right_file: str,
        left_label: str = "Deduplicated",
        right_label: str = "With Duplicates",
) -> Dict[str, Any]:
    return {
        "display_name": display_name,
        "left_label": left_label,
        "right_label": right_label,
        "baseline_file": left_file,
        "tuned_file": right_file,
        "num_cols": list(CLUSTERING_NUM_COLS),
        "cat_cols": CLUSTERING_CAT_COLS,
        "target_col": None,
    }


MODEL_SPECS: Dict[str, Dict[str, Dict[str, Any]]] = {
    "classification": {
        "neural_network_CX9": _cls_spec(
            "Neural Network (CX9)",
            "Classification/Neural_Network/baseline_neural_network_CX9.joblib",
            "Classification/Neural_Network/tuned_neural_network_CX9.joblib",
        ),
        "random_forest_final": _cls_spec(
            "Random Forest (Final)",
            "Classification/Random_Forest/Random_Forest_Final.joblib",
            "Classification/Random_Forest/Random_Forest_Final_Tuned.joblib",
        ),
        "logistic_regression_final": _cls_spec(
            "Logistic Regression (Final)",
            "Classification/Logestic_Regression/Logistic_Regression_Final.joblib",
            "Classification/Logestic_Regression/Logistic_Regression_Final_Tuned.joblib",
        ),
        "logistic_regression_none": _cls_spec(
            "Logistic Regression — NONE",
            "Classification/Logestic_Regression/Logistic_Regression_Scaling_False_NONE.joblib",
            "Classification/Logestic_Regression/Logistic_Regression_Scaling_True_NONE.joblib",
            left_label="Unscaled",
            right_label="Scaled",
        ),
        "logistic_regression_pca": _cls_spec(
            "Logistic Regression — PCA",
            "Classification/Logestic_Regression/Logistic_Regression_Scaling_False_PCA.joblib",
            "Classification/Logestic_Regression/Logistic_Regression_Scaling_True_PCA.joblib",
            left_label="Unscaled",
            right_label="Scaled",
        ),
        "logistic_regression_lda": _cls_spec(
            "Logistic Regression — LDA",
            "Classification/Logestic_Regression/Logistic_Regression_Scaling_False_LDA.joblib",
            "Classification/Logestic_Regression/Logistic_Regression_Scaling_True_LDA.joblib",
            left_label="Unscaled",
            right_label="Scaled",
        ),
        "lr_vs_nn_base_no_pca": _cls_spec(
            "Baseline — No PCA",
            "Classification/Logestic_Regression/Logistic_Regression_Scaling_True_NONE.joblib",
            "Classification/Neural_Network/baseline_neural_network_CX9.joblib",
            left_label="LR Scaled NONE",
            right_label="NN CX9",
        ),
        "lr_vs_nn_base_pca": _cls_spec(
            "Baseline — PCA",
            "Classification/Logestic_Regression/Logistic_Regression_Scaling_True_PCA.joblib",
            "Classification/Neural_Network/baseline_neural_network_CX9_PCA.joblib",
            left_label="LR Scaled PCA",
            right_label="NN CX9 PCA",
        ),
    },
    "regression": {
        "nn_regression": _reg_spec(
            "Neural Network Regression",
            "Regression/nnregresbaseline.joblib",
            "Regression/nnregrestuned.joblib",
        ),
        "svr_regression": _reg_spec(
            "SVR",
            "Regression/svrbaseline.joblib",
            "Regression/svrtuned.joblib",
        ),
        "xgboost_regression": _reg_spec(
            "XGBoost",
            "Regression/xgboostbaseline.joblib",
            "Regression/xgboosttuned.joblib",
        ),
    },
    "clustering": {
        "kmeans_baseline": _clu_spec(
            "K-Means — Baseline",
            "Clustering/baseline_kmeans_deduplicated.joblib",
            "Clustering/baseline_kmeans_with_duplicates.joblib",
        ),
        "kmeans_dedup_vs_dup": _clu_spec(
            "K-Means — Tuned",
            "Clustering/tuned_kmeans_deduplicated.joblib",
            "Clustering/tuned_kmeans_with_duplicates.joblib",
        ),
        "agglomerative_baseline": _clu_spec(
            "Agglomerative — Baseline",
            "Clustering/baseline_agglomerative_deduplicated.joblib",
            "Clustering/baseline_agglomerative_with_duplicates.joblib",
        ),
        "agglomerative_tuned": _clu_spec(
            "Agglomerative — Tuned",
            "Clustering/tuned_agglomerative_deduplicated.joblib",
            "Clustering/tuned_agglomerative_with_duplicates.joblib",
        ),
        "dbscan_baseline": _clu_spec(
            "DBSCAN — Baseline",
            "Clustering/baseline_dbscan_deduplicated.joblib",
            "Clustering/baseline_dbscan_with_duplicates.joblib",
        ),
        "dbscan_tuned": _clu_spec(
            "DBSCAN — Tuned",
            "Clustering/tuned_dbscan_deduplicated.joblib",
            "Clustering/tuned_dbscan_with_duplicates.joblib",
        ),
    },
}

LOADED_MODELS: Dict[str, Dict[str, Dict[str, Any]]] = {
    "classification": {},
    "regression": {},
    "clustering": {},
}

CSV_DOWNLOAD_CACHE: Dict[str, Tuple[str, bytes]] = {}
MAX_CACHE_ITEMS = 3


# ---------------------------------------------------------------------------
# Recursive pipeline inspection & safe model loading
# ---------------------------------------------------------------------------
def _find_column_transformer(obj: Any) -> Optional[ColumnTransformer]:
    if isinstance(obj, ColumnTransformer):
        return obj
    if isinstance(obj, Pipeline):
        for _, step in obj.steps:
            found = _find_column_transformer(step)
            if found is not None:
                return found
    return None


def _extract_threshold(obj: Any, extra_threshold: Optional[float] = None) -> Optional[float]:
    if extra_threshold is not None:
        return float(extra_threshold)
    if hasattr(obj, "best_threshold_"):
        return float(obj.best_threshold_)
    if hasattr(obj, "threshold"):
        return float(obj.threshold)
    if isinstance(obj, Pipeline):
        for _, step in reversed(obj.steps):
            if hasattr(step, "best_threshold_"):
                return float(step.best_threshold_)
            if hasattr(step, "threshold"):
                return float(step.threshold)
    return None


def _extract_cluster_estimator(pipe: Any) -> Optional[Any]:
    est = pipe.steps[-1][1] if isinstance(pipe, Pipeline) and pipe.steps else pipe
    if hasattr(est, "cluster_centers_") or hasattr(est, "n_clusters"):
        return est
    return None


def _unwrap_loaded_artifact(loaded: Any) -> Tuple[Any, Optional[float], List[Any], Dict[str, Any]]:
    """Support plain estimators, sklearn Pipelines, and dict bundles."""
    extra_threshold = None
    preprocessors: List[Any] = []
    meta: Dict[str, Any] = {}
    pipe = loaded

    if not hasattr(loaded, "predict") and isinstance(loaded, dict):
        extra_threshold = loaded.get("threshold")
        for tk in ("target_col", "target", "y_col", "target_name"):
            if isinstance(loaded.get(tk), str) and loaded[tk].strip():
                meta["target_col"] = loaded[tk].strip()
                break
        for fk in ("feature_names", "features", "feature_cols", "columns", "input_cols"):
            val = loaded.get(fk)
            if isinstance(val, (list, tuple, np.ndarray, pd.Index)) and len(val) > 0:
                meta["feature_names"] = [str(c) for c in val]
                break

        found_key = None
        for k in ("pipeline", "model", "estimator", "classifier", "regressor", "kmeans", "clusterer"):
            if k in loaded and hasattr(loaded[k], "predict"):
                pipe = loaded[k]
                found_key = k
                break

        # Collect standalone preprocessors only when the chosen model is not already a full Pipeline
        if not isinstance(pipe, Pipeline):
            for pk in ("preprocessor", "transformer", "imputer", "encoder", "scaler", "normalizer", "pca", "reducer"):
                step = loaded.get(pk)
                if pk != found_key and step is not None and hasattr(step, "transform"):
                    preprocessors.append(step)

    return pipe, extra_threshold, preprocessors, meta


def _infer_target_col(
        task: str,
        meta: Dict[str, Any],
        default_target: Optional[str],
        expected_cols: List[str],
) -> Optional[str]:
    if task != "regression":
        return default_target
    if meta.get("target_col"):
        return meta["target_col"]
    exp_set = set(expected_cols)
    if default_target and default_target not in exp_set and default_target in df.columns:
        return default_target
    for candidate in ("ADR", "LeadTime", "StaysInWeekNights", "TotalOfSpecialRequests"):
        if candidate in df.columns and candidate not in exp_set:
            return candidate
    return default_target


def _inspect_variant_schema(
        pipe: Any,
        preprocessors: List[Any],
        meta: Dict[str, Any],
        fallback_num: List[str],
        fallback_cat: List[str],
) -> Tuple[List[str], List[str]]:
    expected: Optional[List[str]] = meta.get("feature_names")

    if not expected:
        if hasattr(pipe, "feature_names_in_"):
            expected = [str(c) for c in pipe.feature_names_in_]
        elif isinstance(pipe, Pipeline) and pipe.steps and hasattr(pipe.steps[0][1], "feature_names_in_"):
            expected = [str(c) for c in pipe.steps[0][1].feature_names_in_]
        else:
            for p in preprocessors:
                if hasattr(p, "feature_names_in_"):
                    expected = [str(c) for c in p.feature_names_in_]
                    break

    ct_num_set = set()
    ct_cat_set = set()
    ct = _find_column_transformer(pipe)
    if ct is None:
        for p in preprocessors:
            ct = _find_column_transformer(p)
            if ct is not None:
                break

    if ct is not None and hasattr(ct, "transformers_"):
        for name, _, cols in ct.transformers_:
            if not isinstance(cols, (list, tuple, np.ndarray, pd.Index)):
                continue
            lname = str(name).lower()
            col_list = [str(c) for c in cols]
            if "num" in lname:
                ct_num_set.update(col_list)
            elif "cat" in lname:
                ct_cat_set.update(col_list)

    if not expected:
        return list(fallback_num), list(fallback_cat)

    fb_num_set = set(fallback_num)
    fb_cat_set = set(fallback_cat)
    num_cols: List[str] = []
    cat_cols: List[str] = []

    for c in expected:
        if c in ct_num_set or (c in fb_num_set and c not in ct_cat_set):
            num_cols.append(c)
        elif c in ct_cat_set or c in fb_cat_set:
            cat_cols.append(c)
        elif c in df.columns and is_numeric_feature(c):
            num_cols.append(c)
        else:
            cat_cols.append(c)

    return num_cols, cat_cols


def _merge_unique(a: List[str], b: List[str]) -> List[str]:
    seen = set()
    out: List[str] = []
    for c in a + b:
        if c not in seen:
            seen.add(c)
            out.append(c)
    return out


def resolve_model_path(rel_path: str) -> Optional[Path]:
    direct = BACKEND_DIR / rel_path
    if direct.is_file():
        return direct
    basename = Path(rel_path).name
    for base in MODEL_FALLBACK_DIRS:
        candidate = base / basename
        if candidate.is_file():
            return candidate
    return None


def _load_clustering_artifact(loaded: Any, path: Path):
    """Load the fitted model, fitted preprocessor and optional assigner.

    Do not refit any preprocessing or clustering model at inference time.
    """
    filename = path.stem.lower()
    algorithm = (
        "agglomerative" if "agglomerative" in filename else
        "dbscan" if "dbscan" in filename else "kmeans"
    )
    bundle = dict(loaded) if isinstance(loaded, dict) else {"model": loaded}

    model = bundle.get("model")
    if model is None:
        for key in (algorithm, "estimator", "clusterer", "pipeline"):
            if bundle.get(key) is not None:
                model = bundle[key]
                break
    if model is None:
        raise ValueError("Clustering artifact does not contain a model.")

    prep = bundle.get("preprocessor")
    if prep is None and isinstance(model, Pipeline) and len(model.steps) > 1:
        prep, model = model[:-1], model.steps[-1][1]

    if prep is None:
        dataset = "with_duplicates" if "with_duplicates" in filename else "deduplicated"
        prep_name = f"{algorithm}_preprocessor_{dataset}.joblib"
        # Prefer the preprocessor copied into the GUI folder. Also allow the
        # exact corresponding original training notebook's saved preprocessor.
        candidates = [
            path.parent / prep_name,
            BACKEND_DIR / "Clustering" / prep_name,
            PYCHARM_PROJECT_ROOT / "notebooks" / "models" / "clustering" /
            algorithm / "saved_pipelines" / f"preprocessor_{dataset}.joblib",
        ]
        prep_path = next((p for p in candidates if p.is_file()), None)
        if prep_path is None:
            raise FileNotFoundError(
                f"Missing fitted preprocessor: {prep_name}. "
                "Copy it from the matching clustering notebook's saved_pipelines folder."
            )
        prep = joblib.load(prep_path)

    if not hasattr(prep, "transform"):
        raise TypeError("Clustering preprocessor must be a fitted transformer.")

    if algorithm == "agglomerative":
        if not hasattr(bundle.get("assigner"), "predict"):
            raise ValueError("Agglomerative bundle must contain the fitted NearestCentroid assigner.")
    elif algorithm == "dbscan":
        if not all(hasattr(model, key) for key in ("components_", "core_sample_indices_", "labels_", "eps")):
            raise ValueError("DBSCAN artifact must contain a fitted DBSCAN estimator.")
        # Fit a search index on existing fitted core points, not a new DBSCAN.
        if len(model.components_) > 0:
            params = dict(getattr(model, "metric_params", None) or {})
            nn = NearestNeighbors(
                n_neighbors=1, metric=model.metric,
                p=getattr(model, "p", None) or 2,
                metric_params=params or None, n_jobs=-1,
            )
            nn.fit(model.components_)
            bundle["core_search"] = nn
    elif not hasattr(model, "predict"):
        raise TypeError("K-Means estimator must support predict().")

    selected = getattr(prep, "feature_names_in_", None)
    if selected is None:
        selected = bundle.get("selected_features")
    if selected is None:
        raise ValueError("Cannot determine fitted clustering preprocessor input columns.")
    bundle.update(model=model, preprocessor=prep, algorithm=algorithm,
                  selected_features=list(selected))
    return model, prep, bundle


def load_variant(task: str, rel_path: str, spec: Dict[str, Any]) -> Dict[str, Any]:
    display_file = Path(rel_path).name
    path = resolve_model_path(rel_path)
    if path is None:
        searched = ", ".join([str(BACKEND_DIR / rel_path)] + [str(d / display_file) for d in MODEL_FALLBACK_DIRS])
        print(f"  [MISSING] {display_file}")
        return {
            "available": False,
            "file": display_file,
            "path": None,
            "pipe": None,
            "preprocessors": [],
            "threshold": None,
            "target_col": spec.get("target_col"),
            "n_clusters": None,
            "train_inertia": None,
            "num_cols": list(spec["num_cols"]),
            "cat_cols": list(spec["cat_cols"]),
            "error": f"File '{display_file}' not found. Searched: {searched}",
        }
    try:
        loaded = joblib.load(path)
        clustering_bundle = None
        if task == "clustering":
            pipe, prep, clustering_bundle = _load_clustering_artifact(loaded, path)
            preprocessors = [prep]
            extra_threshold, meta = None, {}
        else:
            pipe, extra_threshold, preprocessors, meta = _unwrap_loaded_artifact(loaded)
        threshold = _extract_threshold(pipe, extra_threshold) if task == "classification" else None
        if task == "regression":

            config = loaded["preprocessing_objects"]["feature_config"]

            num_cols = [
                "LeadTime",
                "ArrivalDateYear",
                "ArrivalDateWeekNumber",
                "ArrivalDateDayOfMonth",
                "StaysInWeekendNights",
                "StaysInWeekNights",
                "Adults",
                "Children",
                "IsRepeatedGuest"
            ]

            cat_cols = [
                "ArrivalDateMonth",
                "Meal",
                "Country",
                "MarketSegment",
                "ReservedRoomType",
                "DepositType",
                "Agent",
                "CustomerType"
            ]

            if config["keep_company"]:
                cat_cols.append("Company")

            if config["keep_distribution_channel"]:
                cat_cols.append("DistributionChannel")

            if config["history_strategy"] == "with_history":
                num_cols.append("PreviousBookingsNotCanceled")

            if config["waiting_list_strategy"] != "drop":
                num_cols.append("DaysInWaitingList")

            if config["parking_strategy"] != "drop":
                num_cols.append("RequiredCarParkingSpaces")

        elif task == "clustering":
            num_cols, cat_cols = [], []
            for col in clustering_bundle["selected_features"]:
                if col == "TotalGuests":
                    num_cols.extend(["Adults", "Children", "Babies"])
                elif col in CLUSTERING_CAT_COLS:
                    cat_cols.append(col)
                else:
                    num_cols.append(col)
        else:
            num_cols, cat_cols = _inspect_variant_schema(
                pipe, preprocessors, meta,
                spec["num_cols"], spec["cat_cols"]
            )
        expected_cols = _merge_unique(num_cols, cat_cols)
        target_col = _infer_target_col(task, meta, spec.get("target_col"), expected_cols)

        n_clusters = None
        train_inertia = None
        if task == "clustering":
            if clustering_bundle["algorithm"] == "dbscan":
                n_clusters = int(len(set(map(int, pipe.labels_)) - {-1}))
            c_est = _extract_cluster_estimator(pipe)
            if c_est is not None:
                if hasattr(c_est, "n_clusters"):
                    n_clusters = int(c_est.n_clusters)
                elif hasattr(c_est, "cluster_centers_"):
                    n_clusters = int(c_est.cluster_centers_.shape[0])
                if hasattr(c_est, "inertia_") and c_est.inertia_ is not None:
                    train_inertia = clean_float(c_est.inertia_)

        size_mb = path.stat().st_size / (1024 * 1024)
        extra_info = ""
        if task == "classification":
            extra_info = f"thr={threshold:.2f}" if threshold is not None else "thr=default"
        elif task == "regression":
            extra_info = f"target={target_col or '?'}"
        elif task == "clustering":
            extra_info = f"K={n_clusters if n_clusters is not None else '?'}"

        print(f"  [OK] [{task}] {display_file} ({size_mb:.2f} MB | {len(expected_cols)} cols | {extra_info})")

        return {
            "available": True,
            "regression_bundle": loaded if task == "regression" else None,
            "clustering_bundle": clustering_bundle,
            "file": display_file,
            "path": str(path),
            "pipe": pipe,
            "preprocessors": preprocessors,
            "threshold": threshold,
            "target_col": target_col,
            "n_clusters": n_clusters,
            "train_inertia": train_inertia,
            "num_cols": num_cols,
            "cat_cols": cat_cols,
            "error": None,
        }
    except Exception as e:
        print(f"  [ERR] [{task}] {display_file}: {type(e).__name__}: {e}")
        return {
            "available": False,
            "file": display_file,
            "path": str(path),
            "pipe": None,
            "preprocessors": [],
            "threshold": None,
            "target_col": spec.get("target_col"),
            "n_clusters": None,
            "train_inertia": None,
            "num_cols": list(spec["num_cols"]),
            "cat_cols": list(spec["cat_cols"]),
            "error": f"{type(e).__name__}: {e}",
        }


def clean_float(val: Any) -> Optional[float]:
    if val is None:
        return None
    try:
        f = float(val)
    except (TypeError, ValueError):
        return None
    if math.isnan(f) or math.isinf(f):
        return None
    return f


def load_all_models() -> None:
    print("\nLoading saved models...")
    for task, models in MODEL_SPECS.items():
        LOADED_MODELS[task] = {}
        for model_key, spec in models.items():
            base_entry = load_variant(task, spec["baseline_file"], spec)
            tuned_entry = load_variant(task, spec["tuned_file"], spec)
            union_num = _merge_unique(base_entry["num_cols"], tuned_entry["num_cols"])
            union_cat = _merge_unique(base_entry["cat_cols"], tuned_entry["cat_cols"])
            resolved_target = (
                    base_entry.get("target_col")
                    or tuned_entry.get("target_col")
                    or spec.get("target_col")
            )
            LOADED_MODELS[task][model_key] = {
                "spec": spec,
                "baseline": base_entry,
                "tuned": tuned_entry,
                "num_cols": union_num,
                "cat_cols": union_cat,
                "target_col": resolved_target,
            }
    print("Model load pass complete.\n")


# ---------------------------------------------------------------------------
# DataFrame & dtype alignment helpers
# ---------------------------------------------------------------------------
def is_numeric_feature(col: str) -> bool:
    series = df[col]
    return (
            pd.api.types.is_numeric_dtype(series)
            and not pd.api.types.is_bool_dtype(series)
            and col.lower() not in ID_LIKE_COLS
    )


def read_uploaded_csv(raw_bytes: bytes) -> pd.DataFrame:
    try:
        return pd.read_csv(io.BytesIO(raw_bytes), encoding="utf-8-sig")
    except UnicodeDecodeError:
        return pd.read_csv(io.BytesIO(raw_bytes), encoding="latin-1")


def prepare_dataframe(
        raw_df: pd.DataFrame,
        num_cols: List[str],
        cat_cols: List[str],
        target_col: Optional[str] = None,
) -> Tuple[pd.DataFrame, Dict[str, Any], Optional[pd.Series]]:
    work = raw_df.copy()
    work.columns = [str(c).strip() for c in work.columns]

    applied_aliases = []
    for wrong, right in LEGACY_COLUMN_ALIASES.items():
        if wrong in work.columns and right not in work.columns:
            work = work.rename(columns={wrong: right})
            applied_aliases.append(f"{wrong} -> {right}")

    y_true = None
    if target_col and target_col in work.columns:
        y_true = pd.to_numeric(work[target_col], errors="coerce")

    expected_cols = _merge_unique(num_cols, cat_cols)
    missing = [c for c in expected_cols if c not in work.columns]
    if missing:
        raise HTTPException(
            status_code=400,
            detail=f"Missing required columns ({len(missing)}): {', '.join(missing)}",
        )

    ignored_cols = [c for c in work.columns if c not in expected_cols]
    X = work[expected_cols].copy()

    coerced_null_counts: Dict[str, int] = {}
    for c in num_cols:
        before_na = int(X[c].isna().sum())
        X[c] = pd.to_numeric(X[c], errors="coerce")
        after_na = int(X[c].isna().sum())
        if after_na > before_na:
            coerced_null_counts[c] = after_na - before_na

    for c in cat_cols:
        X[c] = X[c].apply(
            lambda v: np.nan
            if (
                    v is None
                    or (isinstance(v, float) and math.isnan(v))
                    or str(v).strip() == ""
                    or str(v).strip().upper() in ("NULL", "NONE", "NAN")
            )
            else v
        )

    summary = {
        "rows": int(len(X)),
        "used_columns": len(expected_cols),
        "ignored_columns": ignored_cols,
        "applied_aliases": applied_aliases,
        "coerced_nulls": coerced_null_counts,
    }
    return X, summary, y_true


def align_categorical_dtypes(X: pd.DataFrame, pipe: Any, preprocessors: List[Any]) -> pd.DataFrame:
    """Match fitted OneHotEncoder categories (e.g. '9' vs '9.0' vs numeric) at any nesting depth."""
    out = X.copy()
    try:
        ct = _find_column_transformer(pipe)
        if ct is None:
            for p in preprocessors:
                ct = _find_column_transformer(p)
                if ct is not None:
                    break
        if ct is None or not hasattr(ct, "named_transformers_"):
            return out

        cat_step = None
        fitted_cat_cols = None
        for name, _, cols in ct.transformers_:
            if "cat" in str(name).lower() and name in ct.named_transformers_:
                cat_step = ct.named_transformers_[name]
                fitted_cat_cols = [str(c) for c in cols] if isinstance(cols, (list, tuple, np.ndarray, pd.Index)) else None
                break

        if cat_step is None or not fitted_cat_cols:
            return out

        encoder = None
        if hasattr(cat_step, "categories_"):
            encoder = cat_step
        elif isinstance(cat_step, Pipeline):
            for _, sub in reversed(cat_step.steps):
                if hasattr(sub, "categories_"):
                    encoder = sub
                    break

        if encoder is None:
            return out

        for col, cats in zip(fitted_cat_cols, encoder.categories_):
            if col not in out.columns:
                continue
            cats_str = [str(v) for v in cats]
            non_unknown = [v for v in cats if str(v) not in ("Unknown", "nan", "None")]
            if not non_unknown:
                continue

            uses_str = isinstance(non_unknown[0], (str, np.str_))
            if uses_str:
                missing_token = "nan" if ("nan" in cats_str and "Unknown" not in cats_str) else np.nan
                sample_strs = [str(v) for v in non_unknown[:100]]
                has_dot_zero = any(
                    v.endswith(".0") and v[:-2].lstrip("-").isdigit() for v in sample_strs
                )
                has_plain_int = any(v.lstrip("-").isdigit() for v in sample_strs)

                def _fmt(val):
                    if val is None or (isinstance(val, float) and math.isnan(val)):
                        return missing_token
                    s = str(val).strip()
                    if s == "" or s.upper() in ("NULL", "NONE", "NAN"):
                        return missing_token
                    if has_dot_zero and not has_plain_int:
                        try:
                            f = float(s)
                            if f.is_integer():
                                return f"{f:.1f}"
                        except ValueError:
                            pass
                    elif has_plain_int and not has_dot_zero:
                        try:
                            f = float(s)
                            if f.is_integer():
                                return str(int(f))
                        except ValueError:
                            pass
                    return s

                out[col] = out[col].map(_fmt).astype(object)
            else:
                out[col] = pd.to_numeric(out[col], errors="coerce")
    except Exception:
        pass
    return out


def _positive_class_index(pipe: Any) -> int:
    classes = getattr(pipe, "classes_", None)
    if classes is None and isinstance(pipe, Pipeline) and pipe.steps:
        classes = getattr(pipe.steps[-1][1], "classes_", None)
    if classes is not None:
        cls_list = list(classes)
        if 1 in cls_list:
            return cls_list.index(1)
        if len(cls_list) >= 2:
            return 1
    return 1


def _to_dense_array(mat: Any, dtype: Any = float) -> np.ndarray:
    if sp.issparse(mat):
        return mat.toarray().astype(dtype, copy=False)
    return np.asarray(mat, dtype=dtype)


def _apply_external_preprocessors(preprocessors: List[Any], X_aligned: pd.DataFrame) -> Any:
    cur: Any = X_aligned
    for p in preprocessors:
        cur = p.transform(cur)
    return cur


def _extract_feature_space(pipe: Any, preprocessors: List[Any], X_aligned: pd.DataFrame) -> Optional[Any]:
    try:
        if isinstance(pipe, Pipeline) and len(pipe.steps) > 1:
            return pipe[:-1].transform(X_aligned)
        if preprocessors:
            return _apply_external_preprocessors(preprocessors, X_aligned)
        return X_aligned.to_numpy(dtype=float)
    except Exception:
        return None


def _compute_centroid_distances(
        pipe: Any,
        Z: Optional[Any],
        X_model_input: Any,
) -> Tuple[Optional[np.ndarray], Optional[np.ndarray]]:
    """Return (distances matrix [n_samples, K], cluster_centers array [K, d])."""
    c_est = _extract_cluster_estimator(pipe)
    centers = None
    if c_est is not None and hasattr(c_est, "cluster_centers_"):
        centers = _to_dense_array(c_est.cluster_centers_, dtype=float)
        if Z is not None:
            try:
                if Z.shape[1] == centers.shape[1]:
                    if sp.issparse(Z):
                        return euclidean_distances(Z, centers), centers
                    return euclidean_distances(np.asarray(Z, dtype=float), centers), centers
            except Exception:
                pass
    try:
        if hasattr(pipe, "transform"):
            dists = _to_dense_array(pipe.transform(X_model_input), dtype=float)
            if dists.ndim == 2 and (centers is None or dists.shape[1] == centers.shape[0]):
                return dists, centers
    except Exception:
        pass
    return None, centers

def predict_regression(raw_df, bundle):

    df = raw_df.copy()

    objects = bundle["preprocessing_objects"]
    config = objects["feature_config"]

    # 1. Clean input values
    df.columns = df.columns.str.strip()

    for col in df.columns:
        df[col] = df[col].astype(str).str.strip()

    df["Children"] = df["Children"].replace(
        ["NA", "NULL", "nan", "None", ""], "0"
    ).fillna("0")

    for col, replacement in {
        "Country": "Other",
        "Agent": "Other",
        "Company": "NoCompany"
    }.items():
        df[col] = df[col].replace(
            ["NULL", "nan", "None", ""], replacement
        )

    df["Country"] = df["Country"].replace("CN", "CHN")

    # 2. Convert numerical columns
    numerical = [
        "LeadTime", "ArrivalDateYear",
        "ArrivalDateWeekNumber", "ArrivalDateDayOfMonth",
        "Adults", "Children", "StaysInWeekendNights",
        "StaysInWeekNights", "IsRepeatedGuest",
        "PreviousBookingsNotCanceled", "DaysInWaitingList",
        "RequiredCarParkingSpaces"
    ]

    for col in numerical:
        if col in df.columns:
            df[col] = pd.to_numeric(df[col]).astype(int)

    # 3. Cyclical date encoding
    months = {
        name: i for i, name in enumerate([
            "January", "February", "March", "April",
            "May", "June", "July", "August",
            "September", "October", "November", "December"
        ], start=1)
    }

    month = df["ArrivalDateMonth"].map(months).astype(int)
    week = df["ArrivalDateWeekNumber"]

    df["ArrivalMonthSin"] = np.sin(2 * np.pi * (month - 1) / 12)
    df["ArrivalMonthCos"] = np.cos(2 * np.pi * (month - 1) / 12)

    df["ArrivalWeekSin"] = np.sin(2 * np.pi * (week - 1) / 53)
    df["ArrivalWeekCos"] = np.cos(2 * np.pi * (week - 1) / 53)

    # 4. Feature engineering
    if config["guest_strategy"] == "combined":
        df["TotalGuests"] = df["Adults"] + df["Children"]

    if config["stay_strategy"] == "combined":
        df["TotalNights"] = (
            df["StaysInWeekendNights"] +
            df["StaysInWeekNights"]
        )

    df["IsNonRefundable"] = (
        df["DepositType"] == "Non Refund"
    ).astype(int)

    if config["parking_strategy"] == "binary":
        df["RequiresParking"] = (
            df["RequiredCarParkingSpaces"] > 0
        ).astype(int)

    # 5. Apply saved category grouping
    for col, categories in objects["grouping_rules"].items():
        df[col] = df[col].where(
            df[col].isin(categories), "Other"
        )

    # 6. Apply saved target encoding
    for col, info in objects["encoders"].items():
        df[col] = (
            df[col].astype(str)
            .map(info["mapping"])
            .fillna(info["prior"])
            .astype(float)
        )

    # 7. Apply saved scaler
    scaled_columns = objects["scaled_columns"]

    if scaled_columns:
        df[scaled_columns] = objects["scaler"].transform(
            df[scaled_columns]
        )

    # 8. Select features in their correct order
    X = df[bundle["feature_names"]]

    # 9. Predict
    predictions = bundle["model"].predict(X)

    # 10. Reverse target transformation (SVR)
    if bundle["target_transform"] == "log":
        predictions = np.expm1(predictions)

    return np.asarray(predictions, dtype=float).reshape(-1)

def run_variant_inference(
        task: str,
        entry: Dict[str, Any],
        X: pd.DataFrame,
) -> Dict[str, Any]:
    if not entry["available"] or entry["pipe"] is None:
        return {
            "available": False,
            "file": entry["file"],
            "error": entry["error"],
        }

    pipe = entry["pipe"]
    preprocessors = entry.get("preprocessors") or []
    variant_cols = _merge_unique(entry["num_cols"], entry["cat_cols"])
    X_slice = X[[c for c in variant_cols if c in X.columns]].copy()
    X_aligned = align_categorical_dtypes(X_slice, pipe, preprocessors)

    try:
        t0 = time.perf_counter()
        if task == "classification":
            threshold = entry["threshold"] if entry["threshold"] is not None else 0.5
            X_in = _apply_external_preprocessors(preprocessors, X_aligned) if preprocessors else X_aligned
            if hasattr(pipe, "predict_proba"):
                pos_idx = _positive_class_index(pipe)
                probs_pos = np.asarray(pipe.predict_proba(X_in)[:, pos_idx], dtype=float)
                preds = (probs_pos >= threshold).astype(int)
            else:
                preds = np.asarray(pipe.predict(X_in)).astype(int)
                probs_pos = None
            latency_ms = round((time.perf_counter() - t0) * 1000.0, 2)
            return {
                "available": True,
                "file": entry["file"],
                "threshold": threshold,
                "preds": preds,
                "probs": probs_pos,
                "latency_ms": latency_ms,
            }

        if task == "regression":
            preds = predict_regression(
                X_slice,
                entry["regression_bundle"]
            )
            latency_ms = round((time.perf_counter() - t0) * 1000.0, 2)
            return {
                "available": True,
                "file": entry["file"],
                "target_col": entry.get("target_col"),
                "preds": preds,
                "probs": None,
                "latency_ms": latency_ms,
            }

        # Clustering: use the exact feature engineering and fitted transformer.
        bundle = entry["clustering_bundle"]
        raw = X_aligned.copy()
        selected = bundle["selected_features"]
        if "TotalGuests" in selected:
            guest_cols = ["Adults", "Children", "Babies"]
            raw["TotalGuests"] = raw[guest_cols].apply(pd.to_numeric, errors="coerce").fillna(0).sum(axis=1)
            if (raw["TotalGuests"] <= 0).any():
                raise ValueError("Every booking must have at least one guest.")
        Z = _to_dense_array(bundle["preprocessor"].transform(raw[selected]), dtype=float)
        algorithm = bundle["algorithm"]
        dists, centers, assigned_dist = None, None, None
        nearest_core_dist = None

        if algorithm == "kmeans":
            preds = np.asarray(pipe.predict(Z), dtype=int)
            centers = np.asarray(pipe.cluster_centers_, dtype=float)
            dists = euclidean_distances(Z, centers)
            assigned_dist = dists[np.arange(len(preds)), preds]

        elif algorithm == "agglomerative":
            assigner = bundle["assigner"]
            preds = np.asarray(assigner.predict(Z), dtype=int)
            # Training notebook's nearest-centroid assignment.
            centers = np.asarray(assigner.centroids_, dtype=float)
            classes = np.asarray(assigner.classes_, dtype=int)
            distances = euclidean_distances(Z, centers)
            indices = np.searchsorted(classes, preds)
            assigned_dist = distances[np.arange(len(preds)), indices]
            # Existing GUI indexes centroid distances by cluster ID.
            if np.array_equal(classes, np.arange(len(classes))):
                dists = distances
            else:
                centers = None

        else:  # DBSCAN: nearest fitted core sample within eps, otherwise noise.
            preds = np.full(len(Z), -1, dtype=int)
            if bundle.get("core_search") is not None:
                distances, indices = bundle["core_search"].kneighbors(Z)
                nearest_core_dist = distances[:, 0]
                core_labels = pipe.labels_[pipe.core_sample_indices_]
                valid = nearest_core_dist <= pipe.eps
                preds[valid] = core_labels[indices[valid, 0]]
            # DBSCAN has no centroids. Do not present core distances as
            # centroid distances or calculate K-Means inertia from them.

        latency_ms = round((time.perf_counter() - t0) * 1000.0, 2)
        n_clusters = entry.get("n_clusters")
        if n_clusters is None:
            n_clusters = int(len(set(map(int, preds)) - {-1}))

        return {
            "available": True,
            "file": entry["file"],
            "algorithm": algorithm,
            "n_clusters": n_clusters,
            "train_inertia": entry.get("train_inertia"),
            "preds": preds,
            "probs": None,
            "Z": Z,
            "centers": centers,
            "dists": dists,
            "assigned_dist": assigned_dist,
            "nearest_core_dist": nearest_core_dist,
            "latency_ms": latency_ms,
        }
    except Exception as e:
        return {
            "available": False,
            "file": entry["file"],
            "error": f"{type(e).__name__}: {e}",
        }


# ---------------------------------------------------------------------------
# Metrics builders (Classification, Regression, Clustering)
# ---------------------------------------------------------------------------
def compute_classification_metrics(
        y_true: Optional[pd.Series],
        preds: np.ndarray,
        probs: Optional[np.ndarray],
) -> Optional[Dict[str, Any]]:
    if y_true is None:
        return None
    valid_mask = y_true.isin([0, 1]).to_numpy()
    if valid_mask.sum() == 0:
        return None

    yt = y_true.to_numpy()[valid_mask].astype(int)
    yp = preds[valid_mask].astype(int)
    tn, fp, fn, tp = [int(x) for x in confusion_matrix(yt, yp, labels=[0, 1]).ravel()]
    has_both_classes = len(np.unique(yt)) == 2

    metrics: Dict[str, Any] = {
        "evaluated_rows": int(valid_mask.sum()),
        "accuracy": round(float(accuracy_score(yt, yp)), 5),
        "balanced_accuracy": round(float(balanced_accuracy_score(yt, yp)), 5) if has_both_classes else None,
        "precision": round(float(precision_score(yt, yp, zero_division=0)), 5),
        "recall": round(float(recall_score(yt, yp, zero_division=0)), 5),
        "specificity": round(float(tn / (tn + fp)), 5) if (tn + fp) > 0 else 0.0,
        "f1": round(float(f1_score(yt, yp, zero_division=0)), 5),
        "roc_auc": None,
        "avg_precision": None,
        "log_loss": None,
        "confusion_matrix": {"tn": tn, "fp": fp, "fn": fn, "tp": tp},
    }

    if probs is not None:
        probs_v = probs[valid_mask]
        if np.isfinite(probs_v).all():
            clipped = np.clip(probs_v, 1e-7, 1.0 - 1e-7)
            metrics["log_loss"] = round(float(log_loss(yt, clipped, labels=[0, 1])), 5)
            if has_both_classes:
                metrics["roc_auc"] = round(float(roc_auc_score(yt, probs_v)), 5)
                metrics["avg_precision"] = round(float(average_precision_score(yt, probs_v)), 5)

    return metrics


def compute_regression_metrics(
        y_true: Optional[pd.Series],
        preds: np.ndarray,
) -> Optional[Dict[str, Any]]:
    if y_true is None:
        return None
    yt_raw = y_true.to_numpy(dtype=float)
    valid_mask = np.isfinite(yt_raw) & np.isfinite(preds)
    if valid_mask.sum() == 0:
        return None

    yt = yt_raw[valid_mask]
    yp = preds[valid_mask]
    errors = yp - yt
    mse = float(mean_squared_error(yt, yp))
    rmse = float(np.sqrt(mse))
    mae = float(mean_absolute_error(yt, yp))
    medae = float(median_absolute_error(yt, yp))
    max_err = float(np.max(np.abs(errors)))
    bias = float(np.mean(errors))

    r2 = None
    if len(yt) >= 2 and float(np.var(yt)) > 1e-12:
        r2 = round(float(r2_score(yt, yp)), 5)

    nonzero_mask = np.abs(yt) > 1e-6
    mape = None
    if nonzero_mask.sum() > 0:
        mape = round(float(np.mean(np.abs((yt[nonzero_mask] - yp[nonzero_mask]) / yt[nonzero_mask])) * 100.0), 3)

    return {
        "evaluated_rows": int(valid_mask.sum()),
        "mae": round(mae, 5),
        "rmse": round(rmse, 5),
        "mse": round(mse, 5),
        "r2": r2,
        "medae": round(medae, 5),
        "mape_pct": mape,
        "max_error": round(max_err, 5),
        "bias": round(bias, 5),
    }


def compute_clustering_quality(
        Z: Optional[Any],
        labels: np.ndarray,
) -> Dict[str, Any]:
    out: Dict[str, Any] = {
        "silhouette": None,
        "silhouette_sample_size": None,
        "davies_bouldin": None,
        "calinski_harabasz": None,
        "eval_sample_size": None,
    }
    if Z is None or len(labels) < 3:
        return out

    # DBSCAN noise is not a real cluster; exclude it from quality metrics.
    include = np.asarray(labels) != -1
    Z, labels = Z[include], np.asarray(labels)[include]
    if len(labels) < 3:
        return out

    n = len(labels)
    rng = np.random.default_rng(42)

    # Check finite rows only when dense
    if not sp.issparse(Z):
        Z_arr = np.asarray(Z, dtype=float)
        finite_mask = np.isfinite(Z_arr).all(axis=1)
        if finite_mask.sum() < 3:
            return out
        Z_arr = Z_arr[finite_mask]
        lbl_arr = labels[finite_mask]
        n = len(lbl_arr)
    else:
        Z_arr = Z
        lbl_arr = labels

    if len(np.unique(lbl_arr)) < 2:
        return out

    # Silhouette (O(n^2)) — cap at 5,000 rows for responsiveness
    sil_n = min(n, 5000)
    try:
        idx_sil = rng.choice(n, size=sil_n, replace=False) if n > sil_n else np.arange(n)
        lbl_sil = lbl_arr[idx_sil]
        if 2 <= len(np.unique(lbl_sil)) < len(lbl_sil):
            Z_sil = _to_dense_array(Z_arr[idx_sil], dtype=float)
            if np.isfinite(Z_sil).all():
                out["silhouette"] = round(float(silhouette_score(Z_sil, lbl_sil)), 5)
                out["silhouette_sample_size"] = int(len(lbl_sil))
    except Exception:
        pass

    # Davies-Bouldin & Calinski-Harabasz — cap dense conversion at 20,000 rows if sparse
    fast_n = min(n, 20000) if sp.issparse(Z_arr) else n
    try:
        idx_fast = rng.choice(n, size=fast_n, replace=False) if n > fast_n else np.arange(n)
        lbl_fast = lbl_arr[idx_fast]
        if 2 <= len(np.unique(lbl_fast)) < len(lbl_fast):
            Z_fast = _to_dense_array(Z_arr[idx_fast], dtype=float)
            if np.isfinite(Z_fast).all():
                out["davies_bouldin"] = round(float(davies_bouldin_score(Z_fast, lbl_fast)), 5)
                out["calinski_harabasz"] = round(float(calinski_harabasz_score(Z_fast, lbl_fast)), 2)
                out["eval_sample_size"] = int(len(lbl_fast))
    except Exception:
        pass

    return out


def build_cluster_profiles(
        raw_df: pd.DataFrame,
        labels: np.ndarray,
        assigned_dist: Optional[np.ndarray],
) -> Tuple[List[Dict[str, Any]], List[str]]:
    work = raw_df.copy()
    work.columns = [str(c).strip() for c in work.columns]
    total = len(labels)

    candidate_cols = [
        ("ADR", "ADR"),
        ("LeadTime", "LeadTime"),
        ("TotalOfSpecialRequests", "SpecReq"),
        ("IsCanceled", "Cancel%"),
    ]
    active_cols: List[Tuple[str, str]] = []
    num_series: Dict[str, np.ndarray] = {}
    for col, short in candidate_cols:
        if col in work.columns:
            arr = pd.to_numeric(work[col], errors="coerce").to_numpy(dtype=float)
            if np.isfinite(arr).any():
                active_cols.append((col, short))
                num_series[short] = arr

    profiles = []
    for cid in sorted(int(c) for c in np.unique(labels)):
        mask = labels == cid
        cnt = int(mask.sum())
        stats: Dict[str, Optional[float]] = {}
        for _, short in active_cols:
            vals = num_series[short][mask]
            vals = vals[np.isfinite(vals)]
            if len(vals) == 0:
                stats[short] = None
            elif short == "Cancel%":
                stats[short] = round(float(vals.mean() * 100.0), 2)
            else:
                stats[short] = round(float(vals.mean()), 2)

        mean_d = None
        if assigned_dist is not None:
            dv = assigned_dist[mask]
            dv = dv[np.isfinite(dv)]
            if len(dv) > 0:
                mean_d = round(float(dv.mean()), 4)

        profiles.append({
            "cluster": cid,
            "count": cnt,
            "share_pct": round((cnt / total) * 100.0, 2) if total else 0.0,
            "mean_dist": mean_d,
            "stats": stats,
        })

    return profiles, [short for _, short in active_cols]


# ---------------------------------------------------------------------------
# Plot renderers (Doom dark theme)
# ---------------------------------------------------------------------------
def apply_doom_axes_style(ax):
    ax.set_facecolor(BG_COLOR)
    ax.tick_params(colors=MUTED_TEXT, labelsize=9)
    ax.xaxis.label.set_color(TEXT_COLOR)
    ax.yaxis.label.set_color(TEXT_COLOR)
    ax.xaxis.label.set_size(10)
    ax.yaxis.label.set_size(10)
    ax.title.set_color(TEXT_COLOR)
    ax.title.set_fontsize(12)
    ax.title.set_fontweight("bold")
    sns.despine(ax=ax, top=True, right=True)
    ax.spines["left"].set_color(GRID_COLOR)
    ax.spines["bottom"].set_color(GRID_COLOR)
    ax.grid(True, linestyle="--", linewidth=0.6, color=GRID_COLOR, alpha=0.65)
    ax.set_axisbelow(True)


def _fig_to_b64(fig) -> str:
    buf = io.BytesIO()
    fig.savefig(buf, format="png", facecolor=BG_COLOR, dpi=130, bbox_inches="tight", pad_inches=0.2)
    buf.seek(0)
    return base64.b64encode(buf.read()).decode("utf-8")


def render_classification_eval_plot(
        y_true: Optional[pd.Series],
        base_res: Dict[str, Any],
        tuned_res: Dict[str, Any],
        left_label: str,
        right_label: str,
) -> Optional[str]:
    if y_true is None:
        return None
    valid_mask = y_true.isin([0, 1]).to_numpy()
    if valid_mask.sum() == 0:
        return None
    yt = y_true.to_numpy()[valid_mask].astype(int)
    if len(np.unique(yt)) < 2:
        return None

    curves = []
    for label, res, color, ls in (
            (left_label, base_res, METAL, "--"),
            (right_label, tuned_res, ACCENT, "-"),
    ):
        if res.get("available") and res.get("probs") is not None:
            pv = res["probs"][valid_mask]
            if np.isfinite(pv).all():
                curves.append((label, pv, color, ls))

    if not curves:
        return None

    fig = None
    try:
        fig, (ax_roc, ax_pr) = plt.subplots(1, 2, figsize=(11.2, 4.3), facecolor=BG_COLOR)
        apply_doom_axes_style(ax_roc)
        apply_doom_axes_style(ax_pr)

        for label, pv, color, ls in curves:
            fpr, tpr, _ = roc_curve(yt, pv)
            auc_val = roc_auc_score(yt, pv)
            ax_roc.plot(fpr, tpr, color=color, linestyle=ls, linewidth=2.1, label=f"{label} (AUC = {auc_val:.4f})")

            prec_arr, rec_arr, _ = precision_recall_curve(yt, pv)
            ap_val = average_precision_score(yt, pv)
            ax_pr.plot(rec_arr, prec_arr, color=color, linestyle=ls, linewidth=2.1, label=f"{label} (AP = {ap_val:.4f})")

        ax_roc.plot([0, 1], [0, 1], color="#516251", linestyle=":", linewidth=1.2, label="Random (0.5000)")
        ax_roc.set_title("ROC Curve (vs Actual IsCanceled)")
        ax_roc.set_xlabel("False Positive Rate")
        ax_roc.set_ylabel("True Positive Rate")
        ax_roc.set_xlim(-0.01, 1.01)
        ax_roc.set_ylim(-0.01, 1.02)
        ax_roc.legend(loc="lower right", facecolor="#101812", edgecolor=GRID_COLOR, labelcolor=TEXT_COLOR, fontsize=8.5)

        base_rate = float(yt.mean())
        ax_pr.axhline(base_rate, color="#516251", linestyle=":", linewidth=1.2, label=f"Base Rate ({base_rate:.4f})")
        ax_pr.set_title("Precision–Recall Curve (vs Actual IsCanceled)")
        ax_pr.set_xlabel("Recall")
        ax_pr.set_ylabel("Precision")
        ax_pr.set_xlim(-0.01, 1.01)
        ax_pr.set_ylim(-0.01, 1.03)
        ax_pr.legend(loc="best", facecolor="#101812", edgecolor=GRID_COLOR, labelcolor=TEXT_COLOR, fontsize=8.5)

        fig.tight_layout(pad=1.6)
        return _fig_to_b64(fig)
    except Exception as e:
        print(f"  [WARN] Classification plot failed: {type(e).__name__}: {e}")
        return None
    finally:
        if fig is not None:
            plt.close(fig)


def render_regression_eval_plot(
        y_true: Optional[pd.Series],
        base_res: Dict[str, Any],
        tuned_res: Dict[str, Any],
        left_label: str,
        right_label: str,
        target_col: str,
) -> Optional[str]:
    available = [
        (lbl, res, col)
        for lbl, res, col in ((left_label, base_res, METAL), (right_label, tuned_res, ACCENT))
        if res.get("available") and res.get("preds") is not None
    ]
    if not available:
        return None

    rng = np.random.default_rng(42)
    fig = None
    try:
        # Without ground truth, render prediction distributions overlaid
        if y_true is None or not np.isfinite(y_true.to_numpy(dtype=float)).any():
            fig, ax = plt.subplots(figsize=(10.4, 4.1), facecolor=BG_COLOR)
            apply_doom_axes_style(ax)
            for lbl, res, col in available:
                pv = res["preds"]
                pv = pv[np.isfinite(pv)]
                if len(pv) > 0:
                    ax.hist(pv, bins=40, alpha=0.45, color=col, edgecolor=BG_COLOR, density=True, label=f"{lbl} (mean={pv.mean():.2f})")
            ax.set_title(f"Predicted {target_col} Distribution")
            ax.set_xlabel(f"Predicted {target_col}")
            ax.set_ylabel("Density")
            ax.legend(loc="best", facecolor="#101812", edgecolor=GRID_COLOR, labelcolor=TEXT_COLOR, fontsize=9)
            fig.tight_layout(pad=1.4)
            return _fig_to_b64(fig)

        yt_all = y_true.to_numpy(dtype=float)
        fig, (ax_avp, ax_err) = plt.subplots(1, 2, figsize=(11.4, 4.4), facecolor=BG_COLOR)
        apply_doom_axes_style(ax_avp)
        apply_doom_axes_style(ax_err)

        lo_vals, hi_vals = [], []
        err_lists = []
        for lbl, res, col in available:
            yp_all = res["preds"]
            mask = np.isfinite(yt_all) & np.isfinite(yp_all)
            if mask.sum() == 0:
                continue
            yt_v = yt_all[mask]
            yp_v = yp_all[mask]
            n = len(yt_v)
            idx = rng.choice(n, size=min(n, 4500), replace=False) if n > 4500 else np.arange(n)

            r2_v = r2_score(yt_v, yp_v) if (n >= 2 and float(np.var(yt_v)) > 1e-12) else float("nan")
            lbl_full = f"{lbl} (R²={r2_v:.3f})" if np.isfinite(r2_v) else lbl
            ax_avp.scatter(yt_v[idx], yp_v[idx], s=10, alpha=0.35, color=col, edgecolors="none", label=lbl_full)

            lo_vals.append(float(np.percentile(np.concatenate([yt_v, yp_v]), 0.5)))
            hi_vals.append(float(np.percentile(np.concatenate([yt_v, yp_v]), 99.5)))
            err_lists.append((lbl, yp_v - yt_v, col))

        if not err_lists:
            return None

        lo, hi = min(lo_vals), max(hi_vals)
        pad = max((hi - lo) * 0.04, 1.0)
        ax_avp.plot([lo - pad, hi + pad], [lo - pad, hi + pad], color="#dce8cf", linestyle=":", linewidth=1.4, label="Perfect (y = x)")
        ax_avp.set_xlim(lo - pad, hi + pad)
        ax_avp.set_ylim(lo - pad, hi + pad)
        ax_avp.set_title(f"Actual vs Predicted {target_col}")
        ax_avp.set_xlabel(f"Actual {target_col}")
        ax_avp.set_ylabel(f"Predicted {target_col}")
        ax_avp.legend(loc="upper left", facecolor="#101812", edgecolor=GRID_COLOR, labelcolor=TEXT_COLOR, fontsize=8.5)

        all_errs = np.concatenate([e for _, e, _ in err_lists])
        e_lo, e_hi = np.percentile(all_errs, [1, 99])
        if e_hi <= e_lo:
            e_lo, e_hi = float(all_errs.min()) - 1.0, float(all_errs.max()) + 1.0
        bins = np.linspace(e_lo, e_hi, 48)
        for lbl, errs, col in err_lists:
            clipped = errs[(errs >= e_lo) & (errs <= e_hi)]
            mae_v = float(np.mean(np.abs(errs)))
            ax_err.hist(clipped, bins=bins, alpha=0.45, color=col, edgecolor=BG_COLOR, density=True, label=f"{lbl} (MAE={mae_v:.2f})")
        ax_err.axvline(0.0, color="#dce8cf", linestyle=":", linewidth=1.3, label="Zero Error")
        ax_err.set_title("Residual Distribution (Pred − Actual)")
        ax_err.set_xlabel(f"Error ({target_col})")
        ax_err.set_ylabel("Density")
        ax_err.legend(loc="best", facecolor="#101812", edgecolor=GRID_COLOR, labelcolor=TEXT_COLOR, fontsize=8.5)

        fig.tight_layout(pad=1.6)
        return _fig_to_b64(fig)
    except Exception as e:
        print(f"  [WARN] Regression plot failed: {type(e).__name__}: {e}")
        return None
    finally:
        if fig is not None:
            plt.close(fig)


def render_cluster_projection_plot(
        base_res: Dict[str, Any],
        tuned_res: Dict[str, Any],
        left_label: str,
        right_label: str,
) -> Optional[str]:
    """Side-by-side 2D PCA cluster scatter with projected centroids."""
    panels = []
    for lbl, res in ((left_label, base_res), (right_label, tuned_res)):
        if res.get("available") and res.get("Z") is not None and len(res.get("preds", [])) >= 3:
            panels.append((lbl, res))
    if not panels:
        return None

    rng = np.random.default_rng(42)
    fig = None
    try:
        fig, axes = plt.subplots(1, len(panels), figsize=(6.2 * len(panels), 4.7), facecolor=BG_COLOR, squeeze=False)
        for ax, (lbl, res) in zip(axes[0], panels):
            apply_doom_axes_style(ax)
            Z = res["Z"]
            preds = res["preds"]
            centers = res.get("centers")
            n = len(preds)

            idx = rng.choice(n, size=min(n, 4500), replace=False) if n > 4500 else np.arange(n)
            Z_samp = _to_dense_array(Z[idx], dtype=float)
            p_samp = preds[idx]
            finite = np.isfinite(Z_samp).all(axis=1)
            Z_samp = Z_samp[finite]
            p_samp = p_samp[finite]

            if len(Z_samp) < 3 or Z_samp.shape[1] < 2:
                ax.text(0.5, 0.5, "Insufficient dimensions for 2D projection", color=MUTED_TEXT, ha="center", va="center", transform=ax.transAxes)
                ax.set_title(lbl)
                continue

            if Z_samp.shape[1] == 2:
                pts_2d = Z_samp
                cen_2d = centers if (centers is not None and centers.shape[1] == 2) else None
                ax.set_xlabel("Component 1")
                ax.set_ylabel("Component 2")
            else:
                pca2 = PCA(n_components=2, random_state=42)
                pts_2d = pca2.fit_transform(Z_samp)
                var_pct = pca2.explained_variance_ratio_ * 100.0
                cen_2d = None
                if centers is not None and centers.shape[1] == Z_samp.shape[1]:
                    cen_2d = pca2.transform(centers)
                ax.set_xlabel(f"PC1 ({var_pct[0]:.1f}% var)")
                ax.set_ylabel(f"PC2 ({var_pct[1]:.1f}% var)")

            unique_c = sorted(int(c) for c in np.unique(p_samp))
            for cid in unique_c:
                m = p_samp == cid
                color = MUTED_TEXT if cid == -1 else DOOM_CLUSTER_COLORS[cid % len(DOOM_CLUSTER_COLORS)]
                share = (preds == cid).mean() * 100.0
                ax.scatter(
                    pts_2d[m, 0], pts_2d[m, 1],
                    s=10, alpha=0.42, color=color, edgecolors="none",
                    label=f"{'Noise' if cid == -1 else f'C{cid}'} ({share:.1f}%)",
                )

            if cen_2d is not None:
                for cid in range(cen_2d.shape[0]):
                    color = DOOM_CLUSTER_COLORS[cid % len(DOOM_CLUSTER_COLORS)]
                    ax.scatter(
                        cen_2d[cid, 0], cen_2d[cid, 1],
                        marker="X", s=165, color=color, edgecolors="#0b100c", linewidths=1.3, zorder=6,
                    )
                    ax.annotate(
                        f"C{cid}", (cen_2d[cid, 0], cen_2d[cid, 1]),
                        textcoords="offset points", xytext=(0, 8), ha="center",
                        color="#f2f7ec", fontsize=8.5, fontweight="bold", zorder=7,
                        bbox=dict(boxstyle="round,pad=0.16", fc="#0b100c", ec=color, alpha=0.85, lw=0.8),
                    )

            note_n = f"{len(Z_samp):,} pts" if len(Z_samp) == n else f"{len(Z_samp):,} of {n:,} pts"
            ax.set_title(f"{lbl} — 2D PCA Clusters ({note_n})")
            ax.legend(
                loc="best", facecolor="#101812", edgecolor=GRID_COLOR,
                labelcolor=TEXT_COLOR, fontsize=8, markerscale=1.8, ncol=2 if len(unique_c) > 5 else 1,
            )

        fig.tight_layout(pad=1.6)
        return _fig_to_b64(fig)
    except Exception as e:
        print(f"  [WARN] Cluster PCA plot failed: {type(e).__name__}: {e}")
        return None
    finally:
        if fig is not None:
            plt.close(fig)


def render_cluster_diag_plot(
        base_res: Dict[str, Any],
        tuned_res: Dict[str, Any],
        left_label: str,
        right_label: str,
) -> Optional[str]:
    """Cluster size share (%) bars + cross-tabulation overlap heatmap."""
    b_ok = base_res.get("available") and base_res.get("preds") is not None
    t_ok = tuned_res.get("available") and tuned_res.get("preds") is not None
    if not b_ok and not t_ok:
        return None

    fig = None
    try:
        if b_ok and t_ok:
            fig, (ax_bar, ax_hm) = plt.subplots(1, 2, figsize=(11.6, 4.3), facecolor=BG_COLOR)
        else:
            fig, ax_bar = plt.subplots(1, 1, figsize=(7.2, 4.1), facecolor=BG_COLOR)
            ax_hm = None

        apply_doom_axes_style(ax_bar)
        all_labels = []
        if b_ok:
            bp = base_res["preds"]
            all_labels.extend(int(c) for c in np.unique(bp))
        if t_ok:
            tp = tuned_res["preds"]
            all_labels.extend(int(c) for c in np.unique(tp))
        cids = sorted(set(all_labels))
        x = np.arange(len(cids))
        width = 0.37 if (b_ok and t_ok) else 0.56

        if b_ok:
            bp = base_res["preds"]
            b_pct = [(bp == c).mean() * 100.0 for c in cids]
            bars_b = ax_bar.bar(
                x - (width / 2 if t_ok else 0), b_pct, width=width,
                color=METAL, edgecolor="#162115", alpha=0.88, label=left_label,
                )
            ax_bar.bar_label(bars_b, fmt="%.1f%%", padding=3, color=MUTED_TEXT, fontsize=7.5)
        if t_ok:
            tp = tuned_res["preds"]
            t_pct = [(tp == c).mean() * 100.0 for c in cids]
            bars_t = ax_bar.bar(
                x + (width / 2 if b_ok else 0), t_pct, width=width,
                color=ACCENT, edgecolor="#162115", alpha=0.90, label=right_label,
                )
            ax_bar.bar_label(bars_t, fmt="%.1f%%", padding=3, color=MUTED_TEXT, fontsize=7.5)

        ax_bar.set_xticks(x)
        ax_bar.set_xticklabels(["Noise" if c == -1 else f"C{c}" for c in cids])
        ax_bar.set_ylabel("Share of Uploaded Rows (%)")
        ax_bar.set_title("Cluster Size Distribution (%)")
        ax_bar.grid(axis="x", visible=False)
        ax_bar.margins(y=0.16)
        ax_bar.legend(loc="best", facecolor="#101812", edgecolor=GRID_COLOR, labelcolor=TEXT_COLOR, fontsize=8.5)

        if ax_hm is not None and b_ok and t_ok:
            bp = base_res["preds"]
            tp = tuned_res["preds"]
            ct = pd.crosstab(
                pd.Series(bp, name=left_label),
                pd.Series(tp, name=right_label),
            )
            row_sums = ct.sum(axis=1).replace(0, 1)
            ct_pct = ct.div(row_sums, axis=0) * 100.0

            annot = ct.copy().astype(object)
            for r in ct.index:
                for c in ct.columns:
                    annot.loc[r, c] = f"{int(ct.loc[r, c]):,}\n({ct_pct.loc[r, c]:.0f}%)"

            sns.heatmap(
                ct_pct,
                cmap=DOOM_COUNT_CMAP,
                vmin=0, vmax=100,
                annot=annot, fmt="",
                annot_kws={"size": 7.5, "color": "#eef5e6"},
                linewidths=0.6, linecolor=BG_COLOR,
                cbar_kws={"label": "Row %", "shrink": 0.85},
                ax=ax_hm,
            )
            ax_hm.set_xticklabels([f"C{c}" for c in ct.columns], color=MUTED_TEXT, fontsize=9)
            ax_hm.set_yticklabels([f"C{r}" for r in ct.index], color=MUTED_TEXT, fontsize=9, rotation=0)
            ax_hm.set_xlabel(f"{right_label} Cluster", color=TEXT_COLOR, fontsize=10)
            ax_hm.set_ylabel(f"{left_label} Cluster", color=TEXT_COLOR, fontsize=10)
            ax_hm.set_title("Cluster Overlap (Row % & Count)", color=TEXT_COLOR, fontsize=12, fontweight="bold")
            cbar = ax_hm.collections[0].colorbar
            cbar.ax.tick_params(colors=MUTED_TEXT, labelsize=8)
            cbar.set_label("Row %", color=TEXT_COLOR, fontsize=9)

        fig.tight_layout(pad=1.6)
        return _fig_to_b64(fig)
    except Exception as e:
        print(f"  [WARN] Cluster diagnostic plot failed: {type(e).__name__}: {e}")
        return None
    finally:
        if fig is not None:
            plt.close(fig)


def get_model_bundle(task: str, model_key: str) -> Dict[str, Any]:
    if task not in LOADED_MODELS:
        raise HTTPException(status_code=404, detail=f"Unknown task: '{task}'")
    # Preserve old clients while using the current tuned DBSCAN artifacts.
    if task == "clustering" and model_key == "dbscan_best":
        model_key = "dbscan_tuned"
    if model_key not in LOADED_MODELS[task]:
        available_keys = list(LOADED_MODELS[task].keys())
        if not available_keys:
            raise HTTPException(
                status_code=503,
                detail=f"No models registered for '{task}' yet. Add entries to MODEL_SPECS in backend/main.py.",
            )
        raise HTTPException(
            status_code=404,
            detail=f"Model '{model_key}' not found in '{task}'. Available: {', '.join(available_keys)}",
        )
    return LOADED_MODELS[task][model_key]


def cache_csv_download(filename: str, csv_bytes: bytes) -> str:
    token = uuid.uuid4().hex
    CSV_DOWNLOAD_CACHE[token] = (filename, csv_bytes)
    while len(CSV_DOWNLOAD_CACHE) > MAX_CACHE_ITEMS:
        oldest_key = next(iter(CSV_DOWNLOAD_CACHE))
        CSV_DOWNLOAD_CACHE.pop(oldest_key, None)
    return token


def _slug(label: str) -> str:
    return "".join(ch if ch.isalnum() else "_" for ch in label.lower()).strip("_")


load_all_models()


# ---------------------------------------------------------------------------
# Prediction endpoints (Side-by-Side Comparison)
# ---------------------------------------------------------------------------
class PredictRequest(BaseModel):
    model: str
    features: Dict[str, Any]


@app.get("/models/{task}")
def list_models(task: str):
    if task not in LOADED_MODELS:
        raise HTTPException(status_code=404, detail=f"Unknown task: '{task}'")
    items = []
    for key, bundle in LOADED_MODELS[task].items():
        spec = bundle["spec"]
        left_label = spec.get("left_label", "Baseline")
        right_label = spec.get("right_label", "Tuned")
        items.append({
            "key": key,
            "display_name": spec["display_name"],
            "left_label": left_label,
            "right_label": right_label,
            "comparison_title": f"{left_label} vs {right_label}",
            "target_col": bundle.get("target_col"),
            "expected_cols": _merge_unique(bundle["num_cols"], bundle["cat_cols"]),
            "num_cols": bundle["num_cols"],
            "cat_cols": bundle["cat_cols"],
            "baseline": {
                "available": bundle["baseline"]["available"],
                "file": bundle["baseline"]["file"],
                "threshold": bundle["baseline"]["threshold"],
                "n_clusters": bundle["baseline"]["n_clusters"],
                "train_inertia": bundle["baseline"]["train_inertia"],
                "target_col": bundle["baseline"]["target_col"],
                "error": bundle["baseline"]["error"],
            },
            "tuned": {
                "available": bundle["tuned"]["available"],
                "file": bundle["tuned"]["file"],
                "threshold": bundle["tuned"]["threshold"],
                "n_clusters": bundle["tuned"]["n_clusters"],
                "train_inertia": bundle["tuned"]["train_inertia"],
                "target_col": bundle["tuned"]["target_col"],
                "error": bundle["tuned"]["error"],
            },
        })
    return {"task": task, "models": items}


@app.post("/predict/{task}")
def predict_single(task: str, req: PredictRequest):
    bundle = get_model_bundle(task, req.model)
    spec = bundle["spec"]
    left_label = spec.get("left_label", "Baseline")
    right_label = spec.get("right_label", "Tuned")
    target_col = bundle.get("target_col")

    raw_df = pd.DataFrame([req.features])
    X, input_summary, _ = prepare_dataframe(
        raw_df,
        num_cols=bundle["num_cols"],
        cat_cols=bundle["cat_cols"],
        target_col=target_col,
    )

    base_res = run_variant_inference(task, bundle["baseline"], X)
    tuned_res = run_variant_inference(task, bundle["tuned"], X)

    def _format_single(res: Dict[str, Any]) -> Dict[str, Any]:
        if not res["available"]:
            return res
        if task == "classification":
            pred_int = int(res["preds"][0])
            prob_pos = clean_float(res["probs"][0]) if res["probs"] is not None else None
            prob_neg = clean_float(1.0 - res["probs"][0]) if res["probs"] is not None else None
            return {
                "available": True,
                "file": res["file"],
                "prediction": pred_int,
                "label": spec["positive_label"] if pred_int == 1 else spec["negative_label"],
                "probability_cancel": round(prob_pos, 5) if prob_pos is not None else None,
                "probability_not_cancel": round(prob_neg, 5) if prob_neg is not None else None,
                "threshold": res["threshold"],
                "latency_ms": res["latency_ms"],
            }
        if task == "regression":
            pred_f = clean_float(res["preds"][0])
            return {
                "available": True,
                "file": res["file"],
                "target_col": target_col,
                "prediction": round(pred_f, 4) if pred_f is not None else None,
                "latency_ms": res["latency_ms"],
            }
        # Clustering
        cid = int(res["preds"][0])
        dists_row = res["dists"][0] if res.get("dists") is not None else None
        centroid_dists = None
        assigned_dist = None
        second_dist = None
        margin = None
        if dists_row is not None:
            centroid_dists = [round(float(d), 4) for d in dists_row]
            if 0 <= cid < len(dists_row):
                assigned_dist = round(float(dists_row[cid]), 4)
            sorted_d = np.sort(dists_row)
            if len(sorted_d) >= 2:
                second_dist = round(float(sorted_d[1]), 4)
                margin = round(float(sorted_d[1] - sorted_d[0]), 4)
        return {
            "available": True,
            "file": res["file"],
            "cluster": cid,
            "algorithm": res.get("algorithm"),
            "is_noise": cid == -1,
            "nearest_core_distance": clean_float(res["nearest_core_dist"][0]) if res.get("nearest_core_dist") is not None else None,
            "n_clusters": res.get("n_clusters"),
            "assigned_distance": clean_float(res["assigned_dist"][0]) if res.get("assigned_dist") is not None else assigned_dist,
            "second_distance": second_dist,
            "margin": margin,
            "centroid_distances": centroid_dists,
            "latency_ms": res["latency_ms"],
        }

    base_out = _format_single(base_res)
    tuned_out = _format_single(tuned_res)

    agreement = None
    delta_prob = None
    delta_pred = None
    delta_pred_pct = None
    if base_out["available"] and tuned_out["available"]:
        if task == "classification":
            agreement = base_out["prediction"] == tuned_out["prediction"]
            if base_out["probability_cancel"] is not None and tuned_out["probability_cancel"] is not None:
                delta_prob = round(tuned_out["probability_cancel"] - base_out["probability_cancel"], 5)
        elif task == "regression":
            if base_out["prediction"] is not None and tuned_out["prediction"] is not None:
                delta_pred = round(tuned_out["prediction"] - base_out["prediction"], 4)
                if abs(base_out["prediction"]) > 1e-9:
                    delta_pred_pct = round((delta_pred / abs(base_out["prediction"])) * 100.0, 2)

    return {
        "task": task,
        "model_key": req.model,
        "model_name": spec["display_name"],
        "target_col": target_col,
        "left_label": left_label,
        "right_label": right_label,
        "input_summary": input_summary,
        "baseline": base_out,
        "tuned": tuned_out,
        "agreement": agreement,
        "delta_probability": delta_prob,
        "delta_prediction": delta_pred,
        "delta_prediction_pct": delta_pred_pct,
    }


@app.post("/predict-csv/{task}")
async def predict_csv(
        task: str,
        model: str = Form(...),
        file: UploadFile = File(...),
):
    bundle = get_model_bundle(task, model)
    spec = bundle["spec"]
    left_label = spec.get("left_label", "Baseline")
    right_label = spec.get("right_label", "Tuned")
    left_slug = _slug(left_label)
    right_slug = _slug(right_label)
    target_col = bundle.get("target_col")

    raw_bytes = await file.read()
    if not raw_bytes:
        raise HTTPException(status_code=400, detail="Uploaded CSV file is empty.")
    try:
        raw_df = read_uploaded_csv(raw_bytes)
    except Exception as e:
        raise HTTPException(status_code=400, detail=f"Could not parse CSV: {e}")

    if len(raw_df) == 0:
        raise HTTPException(status_code=400, detail="Uploaded CSV has 0 data rows.")

    excluded_zero_guest_rows = 0
    if task == "clustering":
        raw_df.columns = [str(c).strip() for c in raw_df.columns]
        if task == "clustering":
            raw_df.columns = [str(c).strip() for c in raw_df.columns]

            # Remove negative ADR values
            raw_df["ADR"] = pd.to_numeric(raw_df["ADR"], errors="coerce")
            raw_df = raw_df[raw_df["ADR"] >= 0].copy()
            raw_df = raw_df.reset_index(drop=True)
        guest_cols = ["Adults", "Children", "Babies"]
        if all(c in raw_df.columns for c in guest_cols):
            guests = raw_df[guest_cols].apply(pd.to_numeric, errors="coerce").fillna(0).sum(axis=1)
            excluded_zero_guest_rows = int((guests <= 0).sum())
            raw_df = raw_df.loc[guests > 0].reset_index(drop=True)
            if raw_df.empty:
                raise HTTPException(status_code=400, detail="No bookings with at least one guest.")

    X, input_summary, y_true = prepare_dataframe(
        raw_df,
        num_cols=bundle["num_cols"],
        cat_cols=bundle["cat_cols"],
        target_col=target_col,
    )

    if task == "clustering":
        input_summary["excluded_zero_guest_rows"] = excluded_zero_guest_rows

    base_res = run_variant_inference(task, bundle["baseline"], X)
    tuned_res = run_variant_inference(task, bundle["tuned"], X)

    export_df = raw_df.copy()
    stem = Path(file.filename or "predictions").stem
    preview_limit = min(len(raw_df), 25)

    # ---- CLASSIFICATION ----
    if task == "classification":
        valid_gt_mask = (
            y_true.isin([0, 1]).to_numpy()
            if y_true is not None
            else np.zeros(len(raw_df), dtype=bool)
        )
        has_ground_truth = bool(valid_gt_mask.any())
        yt_arr = y_true.to_numpy() if y_true is not None else None

        actual_summary = None
        if has_ground_truth and yt_arr is not None:
            yt_valid = yt_arr[valid_gt_mask].astype(int)
            n_eval = int(len(yt_valid))
            n_pos = int((yt_valid == 1).sum())
            actual_summary = {
                "evaluated_rows": n_eval,
                "skipped_rows": int(len(raw_df) - n_eval),
                "actual_canceled": n_pos,
                "actual_not_canceled": n_eval - n_pos,
                "actual_canceled_rate_pct": round((n_pos / n_eval) * 100.0, 2),
            }

        for res, slug in ((base_res, left_slug), (tuned_res, right_slug)):
            if res["available"]:
                export_df[f"{slug}_pred"] = res["preds"]
                if res["probs"] is not None:
                    export_df[f"{slug}_prob_cancel"] = np.round(res["probs"], 5)
                if has_ground_truth and yt_arr is not None:
                    corr = np.full(len(export_df), None, dtype=object)
                    corr[valid_gt_mask] = (res["preds"][valid_gt_mask] == yt_arr[valid_gt_mask].astype(int))
                    export_df[f"{slug}_correct"] = corr

        if base_res["available"] and tuned_res["available"]:
            export_df["models_agree"] = base_res["preds"] == tuned_res["preds"]

        def _summarize_cls(res: Dict[str, Any]) -> Dict[str, Any]:
            if not res["available"]:
                return res
            preds = res["preds"]
            probs = res["probs"]
            canceled_count = int((preds == 1).sum())
            total = int(len(preds))
            return {
                "available": True,
                "file": res["file"],
                "threshold": res["threshold"],
                "latency_ms": res["latency_ms"],
                "predicted_canceled": canceled_count,
                "predicted_not_canceled": total - canceled_count,
                "canceled_rate_pct": round((canceled_count / total) * 100.0, 2),
                "avg_probability_cancel": round(float(probs.mean()), 5) if probs is not None else None,
                "metrics": compute_classification_metrics(y_true, preds, probs),
            }

        base_summary = _summarize_cls(base_res)
        tuned_summary = _summarize_cls(tuned_res)

        metric_deltas = None
        bm = base_summary.get("metrics") if base_summary.get("available") else None
        tm = tuned_summary.get("metrics") if tuned_summary.get("available") else None
        if bm and tm:
            metric_deltas = {
                k: round(tm[k] - bm[k], 5)
                for k in (
                    "accuracy", "balanced_accuracy", "precision", "recall",
                    "specificity", "f1", "roc_auc", "avg_precision", "log_loss",
                )
                if bm.get(k) is not None and tm.get(k) is not None
            }

        agreement_rate_pct = (
            round(float((base_res["preds"] == tuned_res["preds"]).mean()) * 100.0, 2)
            if (base_res["available"] and tuned_res["available"])
            else None
        )
        eval_plot_b64 = (
            render_classification_eval_plot(y_true, base_res, tuned_res, left_label, right_label)
            if has_ground_truth
            else None
        )

        preview_rows = []
        for i in range(preview_limit):
            row_obj: Dict[str, Any] = {"row": i + 1}
            actual_val = None
            if valid_gt_mask[i] and yt_arr is not None:
                actual_val = int(yt_arr[i])
                row_obj["actual"] = actual_val
            if base_res["available"]:
                bp = int(base_res["preds"][i])
                row_obj["baseline_pred"] = bp
                row_obj["baseline_prob"] = round(float(base_res["probs"][i]), 4) if base_res["probs"] is not None else None
                if actual_val is not None:
                    row_obj["baseline_correct"] = bool(bp == actual_val)
            if tuned_res["available"]:
                tp = int(tuned_res["preds"][i])
                row_obj["tuned_pred"] = tp
                row_obj["tuned_prob"] = round(float(tuned_res["probs"][i]), 4) if tuned_res["probs"] is not None else None
                if actual_val is not None:
                    row_obj["tuned_correct"] = bool(tp == actual_val)
            if base_res["available"] and tuned_res["available"]:
                row_obj["agree"] = bool(base_res["preds"][i] == tuned_res["preds"][i])
            preview_rows.append(row_obj)

        download_token = cache_csv_download(
            f"{stem}_{model}_comparison.csv", export_df.to_csv(index=False).encode("utf-8")
        )
        return {
            "task": task,
            "model_key": model,
            "model_name": spec["display_name"],
            "left_label": left_label,
            "right_label": right_label,
            "filename": file.filename,
            "total_rows": int(len(raw_df)),
            "has_ground_truth": has_ground_truth,
            "actual_summary": actual_summary,
            "metric_deltas": metric_deltas,
            "eval_plot_base64": eval_plot_b64,
            "input_summary": input_summary,
            "baseline": base_summary,
            "tuned": tuned_summary,
            "agreement_rate_pct": agreement_rate_pct,
            "preview": preview_rows,
            "download_url": f"/predict-csv/download/{download_token}",
        }

    # ---- REGRESSION ----
    if task == "regression":
        yt_arr = y_true.to_numpy(dtype=float) if y_true is not None else None
        valid_gt_mask = np.isfinite(yt_arr) if yt_arr is not None else np.zeros(len(raw_df), dtype=bool)
        has_ground_truth = bool(valid_gt_mask.any())

        actual_summary = None
        if has_ground_truth and yt_arr is not None:
            yt_v = yt_arr[valid_gt_mask]
            actual_summary = {
                "target_col": target_col,
                "evaluated_rows": int(len(yt_v)),
                "skipped_rows": int(len(raw_df) - len(yt_v)),
                "actual_mean": round(float(yt_v.mean()), 3),
                "actual_std": round(float(yt_v.std()), 3),
                "actual_min": round(float(yt_v.min()), 3),
                "actual_max": round(float(yt_v.max()), 3),
            }

        for res, slug in ((base_res, left_slug), (tuned_res, right_slug)):
            if res["available"]:
                export_df[f"{slug}_pred"] = np.round(res["preds"], 4)
                if has_ground_truth and yt_arr is not None:
                    err = np.full(len(export_df), np.nan, dtype=float)
                    err[valid_gt_mask] = res["preds"][valid_gt_mask] - yt_arr[valid_gt_mask]
                    export_df[f"{slug}_error"] = np.round(err, 4)
                    export_df[f"{slug}_abs_error"] = np.round(np.abs(err), 4)

        pair_summary = None
        if base_res["available"] and tuned_res["available"]:
            diff = tuned_res["preds"] - base_res["preds"]
            export_df["pred_diff_tuned_minus_base"] = np.round(diff, 4)
            finite_pair = np.isfinite(base_res["preds"]) & np.isfinite(tuned_res["preds"])
            if finite_pair.any():
                bp_v = base_res["preds"][finite_pair]
                tp_v = tuned_res["preds"][finite_pair]
                corr = None
                if len(bp_v) >= 2 and float(np.std(bp_v)) > 1e-12 and float(np.std(tp_v)) > 1e-12:
                    corr = round(float(np.corrcoef(bp_v, tp_v)[0, 1]), 5)
                pair_summary = {
                    "mean_abs_diff": round(float(np.mean(np.abs(tp_v - bp_v))), 4),
                    "max_abs_diff": round(float(np.max(np.abs(tp_v - bp_v))), 4),
                    "mean_signed_diff": round(float(np.mean(tp_v - bp_v)), 4),
                    "correlation": corr,
                }

        def _summarize_reg(res: Dict[str, Any]) -> Dict[str, Any]:
            if not res["available"]:
                return res
            pv = res["preds"]
            pv_f = pv[np.isfinite(pv)]
            return {
                "available": True,
                "file": res["file"],
                "latency_ms": res["latency_ms"],
                "mean_prediction": round(float(pv_f.mean()), 3) if len(pv_f) else None,
                "std_prediction": round(float(pv_f.std()), 3) if len(pv_f) else None,
                "median_prediction": round(float(np.median(pv_f)), 3) if len(pv_f) else None,
                "min_prediction": round(float(pv_f.min()), 3) if len(pv_f) else None,
                "max_prediction": round(float(pv_f.max()), 3) if len(pv_f) else None,
                "metrics": compute_regression_metrics(y_true, pv),
            }

        base_summary = _summarize_reg(base_res)
        tuned_summary = _summarize_reg(tuned_res)

        metric_deltas = None
        bm = base_summary.get("metrics") if base_summary.get("available") else None
        tm = tuned_summary.get("metrics") if tuned_summary.get("available") else None
        if bm and tm:
            metric_deltas = {
                k: round(tm[k] - bm[k], 5)
                for k in ("mae", "rmse", "mse", "r2", "medae", "mape_pct", "max_error", "bias")
                if bm.get(k) is not None and tm.get(k) is not None
            }
            if bm.get("bias") is not None and tm.get("bias") is not None:
                metric_deltas["bias_improved"] = bool(abs(tm["bias"]) < abs(bm["bias"]))

        eval_plot_b64 = render_regression_eval_plot(
            y_true, base_res, tuned_res, left_label, right_label, target_col or "Target"
        )

        preview_rows = []
        for i in range(preview_limit):
            row_obj: Dict[str, Any] = {"row": i + 1}
            actual_val = None
            if valid_gt_mask[i] and yt_arr is not None:
                actual_val = float(yt_arr[i])
                row_obj["actual"] = round(actual_val, 3)
            if base_res["available"]:
                bp = clean_float(base_res["preds"][i])
                row_obj["baseline_pred"] = round(bp, 3) if bp is not None else None
                if actual_val is not None and bp is not None:
                    row_obj["baseline_error"] = round(bp - actual_val, 3)
            if tuned_res["available"]:
                tp = clean_float(tuned_res["preds"][i])
                row_obj["tuned_pred"] = round(tp, 3) if tp is not None else None
                if actual_val is not None and tp is not None:
                    row_obj["tuned_error"] = round(tp - actual_val, 3)
            if base_res["available"] and tuned_res["available"]:
                bp = clean_float(base_res["preds"][i])
                tp = clean_float(tuned_res["preds"][i])
                if bp is not None and tp is not None:
                    row_obj["abs_diff"] = round(abs(tp - bp), 3)
            preview_rows.append(row_obj)

        download_token = cache_csv_download(
            f"{stem}_{model}_comparison.csv", export_df.to_csv(index=False).encode("utf-8")
        )
        return {
            "task": task,
            "model_key": model,
            "model_name": spec["display_name"],
            "target_col": target_col,
            "left_label": left_label,
            "right_label": right_label,
            "filename": file.filename,
            "total_rows": int(len(raw_df)),
            "has_ground_truth": has_ground_truth,
            "actual_summary": actual_summary,
            "pair_summary": pair_summary,
            "metric_deltas": metric_deltas,
            "eval_plot_base64": eval_plot_b64,
            "input_summary": input_summary,
            "baseline": base_summary,
            "tuned": tuned_summary,
            "preview": preview_rows,
            "download_url": f"/predict-csv/download/{download_token}",
        }

    # ---- CLUSTERING ----
    for res, slug in ((base_res, left_slug), (tuned_res, right_slug)):
        if res["available"]:
            export_df[f"{slug}_cluster"] = res["preds"]
            if res.get("assigned_dist") is not None:
                export_df[f"{slug}_dist_to_centroid"] = np.round(res["assigned_dist"], 5)
            if res.get("nearest_core_dist") is not None:
                export_df[f"{slug}_dist_to_nearest_core"] = np.round(res["nearest_core_dist"], 5)

    def _summarize_clu(res: Dict[str, Any]) -> Dict[str, Any]:
        if not res["available"]:
            return res
        preds = res["preds"]
        ad = res.get("assigned_dist")
        quality = compute_clustering_quality(res.get("Z"), preds)
        profiles, profile_cols = build_cluster_profiles(raw_df, preds, ad)

        csv_inertia = None
        mean_dist = None
        if ad is not None:
            ad_f = ad[np.isfinite(ad)]
            if len(ad_f) > 0:
                if res.get("algorithm") == "kmeans":
                    csv_inertia = round(float(np.sum(ad_f ** 2)), 2)
                mean_dist = round(float(ad_f.mean()), 4)

        core_dist = res.get("nearest_core_dist")
        shares = [p["share_pct"] for p in profiles if p["cluster"] != -1]
        return {
            "available": True,
            "file": res["file"],
            "algorithm": res.get("algorithm"),
            "mean_core_distance": clean_float(np.mean(core_dist)) if core_dist is not None else None,
            "latency_ms": res["latency_ms"],
            "n_clusters": res.get("n_clusters"),
            "active_clusters": int(len(set(map(int, preds)) - {-1})),
            "noise_count": int((preds == -1).sum()),
            "noise_ratio": float((preds == -1).mean()),
            "train_inertia": round(res["train_inertia"], 2) if res.get("train_inertia") is not None else None,
            "csv_inertia": csv_inertia,
            "mean_distance": mean_dist,
            "max_cluster_pct": round(max(shares), 2) if shares else None,
            "min_cluster_pct": round(min(shares), 2) if shares else None,
            "quality": quality,
            "cluster_profiles": profiles,
            "profile_columns": profile_cols,
        }

    base_summary = _summarize_clu(base_res)
    tuned_summary = _summarize_clu(tuned_res)

    pair_summary = None
    if base_res["available"] and tuned_res["available"]:
        bp = base_res["preds"]
        tp = tuned_res["preds"]
        pair_summary = {
            "ari": round(float(adjusted_rand_score(bp, tp)), 5),
            "nmi": round(float(normalized_mutual_info_score(bp, tp)), 5),
            "k_left": base_summary.get("n_clusters"),
            "k_right": tuned_summary.get("n_clusters"),
        }

    metric_deltas = None
    if base_summary.get("available") and tuned_summary.get("available"):
        bq = base_summary.get("quality") or {}
        tq = tuned_summary.get("quality") or {}
        metric_deltas = {}
        for k in ("silhouette", "davies_bouldin", "calinski_harabasz"):
            if bq.get(k) is not None and tq.get(k) is not None:
                metric_deltas[k] = round(tq[k] - bq[k], 5)
        if base_summary.get("mean_distance") is not None and tuned_summary.get("mean_distance") is not None:
            metric_deltas["mean_distance"] = round(tuned_summary["mean_distance"] - base_summary["mean_distance"], 4)
        if base_summary.get("n_clusters") is not None and tuned_summary.get("n_clusters") is not None:
            metric_deltas["n_clusters"] = int(tuned_summary["n_clusters"] - base_summary["n_clusters"])

    proj_plot_b64 = render_cluster_projection_plot(base_res, tuned_res, left_label, right_label)
    diag_plot_b64 = render_cluster_diag_plot(base_res, tuned_res, left_label, right_label)

    # Post-hoc IsCanceled reference column if present
    clean_cols = [str(c).strip() for c in raw_df.columns]
    cancel_series = None
    if "IsCanceled" in clean_cols:
        idx_c = clean_cols.index("IsCanceled")
        cancel_series = pd.to_numeric(raw_df.iloc[:, idx_c], errors="coerce")

    preview_rows = []
    for i in range(preview_limit):
        row_obj: Dict[str, Any] = {"row": i + 1}
        if cancel_series is not None and pd.notna(cancel_series.iloc[i]):
            row_obj["is_canceled_ref"] = int(cancel_series.iloc[i])
        if base_res["available"]:
            row_obj["baseline_pred"] = int(base_res["preds"][i])
            if base_res.get("assigned_dist") is not None and np.isfinite(base_res["assigned_dist"][i]):
                row_obj["baseline_dist"] = round(float(base_res["assigned_dist"][i]), 4)
            if base_res.get("nearest_core_dist") is not None:
                row_obj["baseline_core_dist"] = clean_float(base_res["nearest_core_dist"][i])
        if tuned_res["available"]:
            row_obj["tuned_pred"] = int(tuned_res["preds"][i])
            if tuned_res.get("assigned_dist") is not None and np.isfinite(tuned_res["assigned_dist"][i]):
                row_obj["tuned_dist"] = round(float(tuned_res["assigned_dist"][i]), 4)
            if tuned_res.get("nearest_core_dist") is not None:
                row_obj["tuned_core_dist"] = clean_float(tuned_res["nearest_core_dist"][i])
        preview_rows.append(row_obj)

    download_token = cache_csv_download(
        f"{stem}_{model}_clusters.csv", export_df.to_csv(index=False).encode("utf-8")
    )
    return {
        "task": task,
        "model_key": model,
        "model_name": spec["display_name"],
        "left_label": left_label,
        "right_label": right_label,
        "filename": file.filename,
        "total_rows": int(len(raw_df)),
        "has_ground_truth": False,
        "pair_summary": pair_summary,
        "metric_deltas": metric_deltas,
        "eval_plot_base64": proj_plot_b64,
        "cluster_diag_plot_base64": diag_plot_b64,
        "input_summary": input_summary,
        "baseline": base_summary,
        "tuned": tuned_summary,
        "preview": preview_rows,
        "download_url": f"/predict-csv/download/{download_token}",
    }


@app.get("/predict-csv/download/{token}")
def download_csv_result(token: str):
    item = CSV_DOWNLOAD_CACHE.get(token)
    if item is None:
        raise HTTPException(status_code=404, detail="CSV result expired or not found. Re-run batch prediction.")
    filename, csv_bytes = item
    return Response(
        content=csv_bytes,
        media_type="text/csv",
        headers={"Content-Disposition": f'attachment; filename="{filename}"'},
    )


# ---------------------------------------------------------------------------
# EDA endpoints
# ---------------------------------------------------------------------------
def render_top_categories(ax, series: pd.Series, col_name: str, top_n: int = 15):
    clean = series.fillna("NULL").astype(str).value_counts().head(top_n)
    labels = clean.index.tolist()[::-1]
    values = clean.values.tolist()[::-1]
    bars = ax.barh(labels, values, color=ACCENT, edgecolor="#162115", height=0.68, alpha=0.88)
    ax.set_xlabel("Count")
    ax.set_ylabel(col_name)
    ax.set_title(f"Top {len(labels)} Values of {col_name}")
    ax.xaxis.set_major_formatter(StrMethodFormatter("{x:,.0f}"))
    ax.grid(axis="x", linestyle="--", linewidth=0.6, color=GRID_COLOR, alpha=0.65)
    ax.grid(axis="y", visible=False)
    ax.bar_label(bars, fmt="{:,.0f}", padding=5, color=MUTED_TEXT, fontsize=8)
    ax.margins(x=0.14)


class EDARequest(BaseModel):
    plot_type: str
    feature_x: Optional[str] = None
    feature_y: Optional[str] = None


@app.get("/eda/columns")
def get_eda_columns():
    numeric_cols = [c for c in df.columns if is_numeric_feature(c)]
    categorical_cols = [c for c in df.columns if not is_numeric_feature(c)]
    return {
        "rows": int(len(df)),
        "columns": list(df.columns),
        "numeric": numeric_cols,
        "categorical": categorical_cols,
    }


@app.post("/eda/plot")
def generate_eda_plot(req: EDARequest):
    fig = None
    note = None
    title = ""

    try:
        if req.plot_type == "heatmap":
            numeric_df = df[[c for c in df.columns if is_numeric_feature(c)]]
            if numeric_df.shape[1] < 2:
                raise HTTPException(status_code=400, detail="Not enough numeric columns for a heatmap.")
            corr = numeric_df.corr()
            fig, ax = plt.subplots(figsize=(10.8, 5.8), facecolor=BG_COLOR)
            sns.heatmap(
                corr,
                cmap=DOOM_HEATMAP_CMAP,
                center=0,
                vmin=-1,
                vmax=1,
                annot=True,
                fmt=".2f",
                annot_kws={"size": 7, "color": "#eef4e8"},
                linewidths=0.45,
                linecolor=BG_COLOR,
                cbar_kws={"shrink": 0.85},
                ax=ax,
            )
            title = "Correlation Heatmap (Numeric Features)"
            ax.set_title(title, color=TEXT_COLOR, fontsize=12.5, fontweight="bold", pad=12)
            ax.tick_params(colors=MUTED_TEXT, labelsize=8)
            plt.setp(ax.get_xticklabels(), rotation=35, ha="right")
            plt.setp(ax.get_yticklabels(), rotation=0)
            cbar = ax.collections[0].colorbar
            cbar.ax.tick_params(colors=MUTED_TEXT, labelsize=8)

        else:
            if not req.feature_x or req.feature_x not in df.columns:
                raise HTTPException(status_code=400, detail=f"Column '{req.feature_x}' not found in H2.csv")

            fig, ax = plt.subplots(figsize=(10.8, 4.9), facecolor=BG_COLOR)
            apply_doom_axes_style(ax)

            if req.plot_type == "histogram":
                if not is_numeric_feature(req.feature_x):
                    render_top_categories(ax, df[req.feature_x], req.feature_x, top_n=15)
                    title = f"Distribution of {req.feature_x}"
                    note = "Categorical/ID column — showing top 15 values for readability"
                else:
                    clean = df[req.feature_x].dropna()
                    nunique = clean.nunique()
                    if nunique <= 20:
                        counts = clean.value_counts().sort_index()
                        bars = ax.bar(
                            counts.index.astype(str),
                            counts.values,
                            color=ACCENT,
                            edgecolor="#162115",
                            alpha=0.88,
                            width=0.68,
                        )
                        ax.set_xlabel(req.feature_x)
                        ax.set_ylabel("Count")
                        title = f"Distribution of {req.feature_x}"
                        ax.set_title(title)
                        ax.yaxis.set_major_formatter(StrMethodFormatter("{x:,.0f}"))
                        ax.grid(axis="x", visible=False)
                        ax.bar_label(bars, fmt="{:,.0f}", padding=4, color=MUTED_TEXT, fontsize=8)
                        ax.margins(y=0.14)
                        if nunique > 10:
                            plt.setp(ax.get_xticklabels(), rotation=30, ha="right")
                        note = f"Discrete numeric ({nunique} unique values)"
                    else:
                        sns.histplot(
                            x=clean,
                            bins=30,
                            color=ACCENT,
                            edgecolor="#162115",
                            linewidth=0.5,
                            alpha=0.78,
                            kde=True,
                            line_kws={"linewidth": 2.0, "color": "#d6f2a6"},
                            ax=ax,
                        )
                        ax.set_xlabel(req.feature_x)
                        ax.set_ylabel("Count")
                        title = f"Histogram of {req.feature_x}"
                        ax.set_title(title)
                        ax.xaxis.set_major_locator(MaxNLocator(nbins=10))
                        ax.yaxis.set_major_formatter(StrMethodFormatter("{x:,.0f}"))
                        ax.grid(axis="x", visible=False)

            elif req.plot_type == "boxplot":
                if not is_numeric_feature(req.feature_x):
                    raise HTTPException(
                        status_code=400,
                        detail=f"'{req.feature_x}' is categorical/ID — pick a numeric column for a boxplot.",
                    )
                clean = df[req.feature_x].dropna()
                sns.boxplot(
                    x=clean,
                    color=ACCENT_DARK,
                    linewidth=1.4,
                    linecolor=ACCENT,
                    flierprops={
                        "marker": "o",
                        "markersize": 3,
                        "alpha": 0.35,
                        "markerfacecolor": ACCENT,
                        "markeredgecolor": "none",
                    },
                    ax=ax,
                )
                ax.set_xlabel(req.feature_x)
                title = f"Boxplot of {req.feature_x}"
                ax.set_title(title)
                ax.xaxis.set_major_locator(MaxNLocator(nbins=10))
                ax.grid(axis="y", visible=False)

            elif req.plot_type == "barplot":
                render_top_categories(ax, df[req.feature_x], req.feature_x, top_n=15)
                title = f"Top 15 Values of {req.feature_x}"

            elif req.plot_type == "scatter":
                if not req.feature_y or req.feature_y not in df.columns:
                    raise HTTPException(status_code=400, detail="Select a valid Feature 2 (Y-axis).")
                subset = df[[req.feature_x, req.feature_y]].dropna()
                sample = subset.sample(min(len(subset), 3000), random_state=42)

                for col_name, axis_label in [(req.feature_x, "X"), (req.feature_y, "Y")]:
                    if not is_numeric_feature(col_name) and sample[col_name].nunique() > 12:
                        top_vals = subset[col_name].value_counts().head(12).index
                        sample = sample[sample[col_name].isin(top_vals)]
                        note = f"Showing top 12 categories for high-cardinality {axis_label}-axis"

                sns.scatterplot(
                    data=sample,
                    x=req.feature_x,
                    y=req.feature_y,
                    color=ACCENT,
                    alpha=0.5,
                    s=18,
                    edgecolor="none",
                    ax=ax,
                )
                title = f"{req.feature_x} vs {req.feature_y}"
                ax.set_title(title)
                if is_numeric_feature(req.feature_x):
                    ax.xaxis.set_major_locator(MaxNLocator(nbins=10))
                else:
                    plt.setp(ax.get_xticklabels(), rotation=30, ha="right")
                if is_numeric_feature(req.feature_y):
                    ax.yaxis.set_major_locator(MaxNLocator(nbins=8))

                if len(subset) > 3000:
                    sample_note = f"Sampled 3,000 of {len(subset):,} rows"
                    note = f"{sample_note} • {note}" if note else sample_note

            else:
                raise HTTPException(status_code=400, detail=f"Unsupported plot type: {req.plot_type}")

        fig.tight_layout()
        img_b64 = _fig_to_b64(fig)
        return {"image_base64": img_b64, "title": title, "note": note}

    except HTTPException:
        raise
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))
    finally:
        if fig is not None:
            plt.close(fig)


