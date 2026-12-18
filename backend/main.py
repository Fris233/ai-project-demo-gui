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
import seaborn as sns
from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import Response
from pydantic import BaseModel
from sklearn.compose import ColumnTransformer
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    balanced_accuracy_score,
    confusion_matrix,
    f1_score,
    log_loss,
    precision_recall_curve,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)
from sklearn.pipeline import Pipeline

# ---------------------------------------------------------------------------
# Import paths so joblib can unpickle TunableTorchMLPClassifier + build_CX9
# ---------------------------------------------------------------------------
BACKEND_DIR = Path(__file__).parent
PYCHARM_PROJECT_ROOT = Path("/home/fris/PycharmProjects/ML-Project")
HAKIM_DIR = PYCHARM_PROJECT_ROOT / "Hakim_Classification"
HAKIM_MODELS_DIR = HAKIM_DIR / "Models"

for _p in (BACKEND_DIR, PYCHARM_PROJECT_ROOT, HAKIM_DIR, HAKIM_MODELS_DIR):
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
ID_LIKE_COLS = {"agent", "company"}

DOOM_HEATMAP_CMAP = LinearSegmentedColormap.from_list(
    "doom_diverging",
    ["#355c69", "#151f18", "#4e7535", "#a6d36a"],
)

# ---------------------------------------------------------------------------
# Default feature schema & model registry (all 12 Classification .joblib files)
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
    },
    "regression": {},
    "clustering": {},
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


def _inspect_variant_schema(
    pipe: Any,
    fallback_num: List[str],
    fallback_cat: List[str],
) -> Tuple[List[str], List[str]]:
    expected: Optional[List[str]] = None

    if hasattr(pipe, "feature_names_in_"):
        expected = [str(c) for c in pipe.feature_names_in_]
    elif isinstance(pipe, Pipeline) and pipe.steps and hasattr(pipe.steps[0][1], "feature_names_in_"):
        expected = [str(c) for c in pipe.steps[0][1].feature_names_in_]

    ct_num_set = set()
    ct_cat_set = set()
    ct = _find_column_transformer(pipe)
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


def load_variant(rel_path: str, spec: Dict[str, Any]) -> Dict[str, Any]:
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
            "threshold": None,
            "num_cols": list(spec["num_cols"]),
            "cat_cols": list(spec["cat_cols"]),
            "error": f"File '{display_file}' not found. Searched: {searched}",
        }
    try:
        loaded = joblib.load(path)
        extra_threshold = None
        pipe = loaded

        if not hasattr(loaded, "predict") and isinstance(loaded, dict):
            extra_threshold = loaded.get("threshold")
            for k in ("pipeline", "model", "estimator", "classifier"):
                if k in loaded and hasattr(loaded[k], "predict"):
                    pipe = loaded[k]
                    break

        threshold = _extract_threshold(pipe, extra_threshold)
        num_cols, cat_cols = _inspect_variant_schema(pipe, spec["num_cols"], spec["cat_cols"])
        size_mb = path.stat().st_size / (1024 * 1024)
        thr_str = f"thr={threshold:.2f}" if threshold is not None else "thr=default"
        print(f"  [OK] {display_file} ({size_mb:.2f} MB | {len(num_cols) + len(cat_cols)} cols | {thr_str})")

        return {
            "available": True,
            "file": display_file,
            "path": str(path),
            "pipe": pipe,
            "threshold": threshold,
            "num_cols": num_cols,
            "cat_cols": cat_cols,
            "error": None,
        }
    except Exception as e:
        print(f"  [ERR] {display_file}: {type(e).__name__}: {e}")
        return {
            "available": False,
            "file": display_file,
            "path": str(path),
            "pipe": None,
            "threshold": None,
            "num_cols": list(spec["num_cols"]),
            "cat_cols": list(spec["cat_cols"]),
            "error": f"{type(e).__name__}: {e}",
        }


def load_all_models() -> None:
    print("\nLoading saved models...")
    for task, models in MODEL_SPECS.items():
        LOADED_MODELS[task] = {}
        for model_key, spec in models.items():
            base_entry = load_variant(spec["baseline_file"], spec)
            tuned_entry = load_variant(spec["tuned_file"], spec)
            union_num = _merge_unique(base_entry["num_cols"], tuned_entry["num_cols"])
            union_cat = _merge_unique(base_entry["cat_cols"], tuned_entry["cat_cols"])
            LOADED_MODELS[task][model_key] = {
                "spec": spec,
                "baseline": base_entry,
                "tuned": tuned_entry,
                "num_cols": union_num,
                "cat_cols": union_cat,
            }
    print("Model load pass complete.\n")


load_all_models()


# ---------------------------------------------------------------------------
# Smart DataFrame & dtype alignment helpers
# ---------------------------------------------------------------------------
def clean_float(val: Any) -> Optional[float]:
    if val is None:
        return None
    f = float(val)
    if math.isnan(f) or math.isinf(f):
        return None
    return f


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


def align_categorical_dtypes(X: pd.DataFrame, pipe: Any) -> pd.DataFrame:
    """Match fitted OneHotEncoder categories (e.g. '9' vs '9.0' vs numeric) at any nesting depth."""
    out = X.copy()
    try:
        ct = _find_column_transformer(pipe)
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
    variant_cols = _merge_unique(entry["num_cols"], entry["cat_cols"])
    X_slice = X[[c for c in variant_cols if c in X.columns]].copy()
    X_aligned = align_categorical_dtypes(X_slice, pipe)

    t0 = time.perf_counter()
    if task == "classification":
        threshold = entry["threshold"] if entry["threshold"] is not None else 0.5
        if hasattr(pipe, "predict_proba"):
            pos_idx = _positive_class_index(pipe)
            probs_pos = np.asarray(pipe.predict_proba(X_aligned)[:, pos_idx], dtype=float)
            preds = (probs_pos >= threshold).astype(int)
        else:
            preds = np.asarray(pipe.predict(X_aligned)).astype(int)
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

    preds = np.asarray(pipe.predict(X_aligned))
    latency_ms = round((time.perf_counter() - t0) * 1000.0, 2)
    return {
        "available": True,
        "file": entry["file"],
        "threshold": None,
        "preds": preds,
        "probs": None,
        "latency_ms": latency_ms,
    }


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


def render_eval_plot(
    y_true: Optional[pd.Series],
    base_res: Dict[str, Any],
    tuned_res: Dict[str, Any],
    left_label: str,
    right_label: str,
) -> Optional[str]:
    """Render side-by-side ROC and Precision–Recall curves comparing both models vs actual."""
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
        ax_roc.legend(
            loc="lower right",
            facecolor="#101812",
            edgecolor=GRID_COLOR,
            labelcolor=TEXT_COLOR,
            fontsize=8.5,
        )

        base_rate = float(yt.mean())
        ax_pr.axhline(base_rate, color="#516251", linestyle=":", linewidth=1.2, label=f"Base Rate ({base_rate:.4f})")
        ax_pr.set_title("Precision–Recall Curve (vs Actual IsCanceled)")
        ax_pr.set_xlabel("Recall")
        ax_pr.set_ylabel("Precision")
        ax_pr.set_xlim(-0.01, 1.01)
        ax_pr.set_ylim(-0.01, 1.03)
        ax_pr.legend(
            loc="best",
            facecolor="#101812",
            edgecolor=GRID_COLOR,
            labelcolor=TEXT_COLOR,
            fontsize=8.5,
        )

        fig.tight_layout(pad=1.6)
        buf = io.BytesIO()
        fig.savefig(buf, format="png", facecolor=BG_COLOR, dpi=130, bbox_inches="tight", pad_inches=0.2)
        buf.seek(0)
        return base64.b64encode(buf.read()).decode("utf-8")
    except Exception as e:
        print(f"  [WARN] Evaluation plot failed: {type(e).__name__}: {e}")
        return None
    finally:
        if fig is not None:
            plt.close(fig)


def get_model_bundle(task: str, model_key: str) -> Dict[str, Any]:
    if task not in LOADED_MODELS:
        raise HTTPException(status_code=404, detail=f"Unknown task: '{task}'")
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
            "expected_cols": _merge_unique(bundle["num_cols"], bundle["cat_cols"]),
            "num_cols": bundle["num_cols"],
            "cat_cols": bundle["cat_cols"],
            "baseline": {
                "available": bundle["baseline"]["available"],
                "file": bundle["baseline"]["file"],
                "threshold": bundle["baseline"]["threshold"],
                "error": bundle["baseline"]["error"],
            },
            "tuned": {
                "available": bundle["tuned"]["available"],
                "file": bundle["tuned"]["file"],
                "threshold": bundle["tuned"]["threshold"],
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

    raw_df = pd.DataFrame([req.features])
    X, input_summary, _ = prepare_dataframe(
        raw_df,
        num_cols=bundle["num_cols"],
        cat_cols=bundle["cat_cols"],
        target_col=spec.get("target_col"),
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
        pred_val = res["preds"][0]
        return {
            "available": True,
            "file": res["file"],
            "prediction": round(float(pred_val), 5) if task == "regression" else int(pred_val),
            "latency_ms": res["latency_ms"],
        }

    base_out = _format_single(base_res)
    tuned_out = _format_single(tuned_res)

    agreement = None
    delta_prob = None
    delta_pred = None
    if base_out["available"] and tuned_out["available"]:
        agreement = base_out["prediction"] == tuned_out["prediction"]
        if (
            task == "classification"
            and base_out["probability_cancel"] is not None
            and tuned_out["probability_cancel"] is not None
        ):
            delta_prob = round(tuned_out["probability_cancel"] - base_out["probability_cancel"], 5)
        elif task == "regression":
            delta_pred = round(float(tuned_out["prediction"]) - float(base_out["prediction"]), 5)

    return {
        "task": task,
        "model_key": req.model,
        "model_name": spec["display_name"],
        "left_label": left_label,
        "right_label": right_label,
        "input_summary": input_summary,
        "baseline": base_out,
        "tuned": tuned_out,
        "agreement": agreement,
        "delta_probability": delta_prob,
        "delta_prediction": delta_pred,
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
    left_slug = left_label.lower().replace(" ", "_")
    right_slug = right_label.lower().replace(" ", "_")

    raw_bytes = await file.read()
    if not raw_bytes:
        raise HTTPException(status_code=400, detail="Uploaded CSV file is empty.")
    try:
        raw_df = read_uploaded_csv(raw_bytes)
    except Exception as e:
        raise HTTPException(status_code=400, detail=f"Could not parse CSV: {e}")

    if len(raw_df) == 0:
        raise HTTPException(status_code=400, detail="Uploaded CSV has 0 data rows.")

    X, input_summary, y_true = prepare_dataframe(
        raw_df,
        num_cols=bundle["num_cols"],
        cat_cols=bundle["cat_cols"],
        target_col=spec.get("target_col"),
    )

    base_res = run_variant_inference(task, bundle["baseline"], X)
    tuned_res = run_variant_inference(task, bundle["tuned"], X)

    valid_gt_mask = (
        y_true.isin([0, 1]).to_numpy()
        if (task == "classification" and y_true is not None)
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

    export_df = raw_df.copy()
    if base_res["available"]:
        export_df[f"{left_slug}_pred"] = base_res["preds"]
        if base_res["probs"] is not None:
            export_df[f"{left_slug}_prob_cancel"] = np.round(base_res["probs"], 5)
        if has_ground_truth and yt_arr is not None:
            corr = np.full(len(export_df), None, dtype=object)
            corr[valid_gt_mask] = (base_res["preds"][valid_gt_mask] == yt_arr[valid_gt_mask].astype(int))
            export_df[f"{left_slug}_correct"] = corr

    if tuned_res["available"]:
        export_df[f"{right_slug}_pred"] = tuned_res["preds"]
        if tuned_res["probs"] is not None:
            export_df[f"{right_slug}_prob_cancel"] = np.round(tuned_res["probs"], 5)
        if has_ground_truth and yt_arr is not None:
            corr = np.full(len(export_df), None, dtype=object)
            corr[valid_gt_mask] = (tuned_res["preds"][valid_gt_mask] == yt_arr[valid_gt_mask].astype(int))
            export_df[f"{right_slug}_correct"] = corr

    if base_res["available"] and tuned_res["available"]:
        export_df["models_agree"] = base_res["preds"] == tuned_res["preds"]

    csv_out_bytes = export_df.to_csv(index=False).encode("utf-8")
    stem = Path(file.filename or "predictions").stem
    download_token = cache_csv_download(f"{stem}_{model}_comparison.csv", csv_out_bytes)

    def _summarize_batch(res: Dict[str, Any]) -> Dict[str, Any]:
        if not res["available"]:
            return res
        preds = res["preds"]
        probs = res["probs"]
        if task == "classification":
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
        return {
            "available": True,
            "file": res["file"],
            "latency_ms": res["latency_ms"],
            "mean_prediction": round(float(np.mean(preds)), 5) if task == "regression" else None,
            "min_prediction": round(float(np.min(preds)), 5) if task == "regression" else None,
            "max_prediction": round(float(np.max(preds)), 5) if task == "regression" else None,
        }

    base_summary = _summarize_batch(base_res)
    tuned_summary = _summarize_batch(tuned_res)

    metric_deltas = None
    bm = base_summary.get("metrics") if base_summary.get("available") else None
    tm = tuned_summary.get("metrics") if tuned_summary.get("available") else None
    if bm and tm:
        metric_deltas = {}
        for k in (
            "accuracy", "balanced_accuracy", "precision", "recall",
            "specificity", "f1", "roc_auc", "avg_precision", "log_loss",
        ):
            if bm.get(k) is not None and tm.get(k) is not None:
                metric_deltas[k] = round(tm[k] - bm[k], 5)

    agreement_rate_pct = None
    if base_res["available"] and tuned_res["available"]:
        agreement_rate_pct = round(
            float((base_res["preds"] == tuned_res["preds"]).mean()) * 100.0, 2
        )

    eval_plot_b64 = (
        render_eval_plot(y_true, base_res, tuned_res, left_label, right_label)
        if task == "classification" and has_ground_truth
        else None
    )

    preview_limit = min(len(raw_df), 25)
    preview_rows = []
    for i in range(preview_limit):
        row_obj: Dict[str, Any] = {"row": i + 1}
        actual_val = None
        if task == "classification" and valid_gt_mask[i] and yt_arr is not None:
            actual_val = int(yt_arr[i])
            row_obj["actual"] = actual_val
        elif y_true is not None and pd.notna(y_true.iloc[i]):
            row_obj["actual"] = round(float(y_true.iloc[i]), 4)

        if base_res["available"]:
            bp = base_res["preds"][i]
            row_obj["baseline_pred"] = int(bp) if task != "regression" else round(float(bp), 4)
            row_obj["baseline_prob"] = (
                round(float(base_res["probs"][i]), 4) if base_res["probs"] is not None else None
            )
            if actual_val is not None:
                row_obj["baseline_correct"] = bool(int(bp) == actual_val)

        if tuned_res["available"]:
            tp = tuned_res["preds"][i]
            row_obj["tuned_pred"] = int(tp) if task != "regression" else round(float(tp), 4)
            row_obj["tuned_prob"] = (
                round(float(tuned_res["probs"][i]), 4) if tuned_res["probs"] is not None else None
            )
            if actual_val is not None:
                row_obj["tuned_correct"] = bool(int(tp) == actual_val)

        if base_res["available"] and tuned_res["available"]:
            row_obj["agree"] = bool(base_res["preds"][i] == tuned_res["preds"][i])
        preview_rows.append(row_obj)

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
def is_numeric_feature(col: str) -> bool:
    series = df[col]
    return (
        pd.api.types.is_numeric_dtype(series)
        and not pd.api.types.is_bool_dtype(series)
        and col.lower() not in ID_LIKE_COLS
    )


def apply_doom_axes_style(ax):
    ax.set_facecolor(BG_COLOR)
    ax.tick_params(colors=MUTED_TEXT, labelsize=9)
    ax.xaxis.label.set_color(TEXT_COLOR)
    ax.yaxis.label.set_color(TEXT_COLOR)
    ax.xaxis.label.set_size(10)
    ax.yaxis.label.set_size(10)
    ax.title.set_color(TEXT_COLOR)
    ax.title.set_fontsize(12.5)
    ax.title.set_fontweight("bold")
    sns.despine(ax=ax, top=True, right=True)
    ax.spines["left"].set_color(GRID_COLOR)
    ax.spines["bottom"].set_color(GRID_COLOR)
    ax.grid(True, linestyle="--", linewidth=0.6, color=GRID_COLOR, alpha=0.65)
    ax.set_axisbelow(True)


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
        buf = io.BytesIO()
        fig.savefig(buf, format="png", facecolor=BG_COLOR, dpi=130, bbox_inches="tight", pad_inches=0.22)
        buf.seek(0)
        img_b64 = base64.b64encode(buf.read()).decode("utf-8")

        return {"image_base64": img_b64, "title": title, "note": note}

    except HTTPException:
        raise
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))
    finally:
        if fig is not None:
            plt.close(fig)
