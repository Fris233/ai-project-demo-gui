import base64
import io
from pathlib import Path
from typing import Optional

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.ticker import MaxNLocator, StrMethodFormatter
import pandas as pd
import seaborn as sns
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel

app = FastAPI()

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

DATA_PATH = Path(__file__).parent / "H2.csv"
df = pd.read_csv(DATA_PATH)

BG_COLOR = "#0b100c"
plt.rcParams["axes.titlepad"] = 12
TEXT_COLOR = "#e2ebd8"
MUTED_TEXT = "#9fb095"
GRID_COLOR = "#2d3b2d"
ACCENT = "#a6d36a"
ACCENT_DARK = "#5f8c3d"
ID_LIKE_COLS = {"agent", "company"}

DOOM_HEATMAP_CMAP = LinearSegmentedColormap.from_list(
    "doom_diverging",
    ["#355c69", "#151f18", "#4e7535", "#a6d36a"]
)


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
    # Reverse so the highest count appears at the top of a horizontal barplot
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
                        detail=f"'{req.feature_x}' is categorical/ID — pick a numeric column for a boxplot."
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
