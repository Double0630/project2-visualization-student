"""Run the Iris visualization project in a single file.

All plotting functions are defined in this module so the project does not
depend on tasks.py.  The supplied data/model pipeline is preserved and the
Task 4 replay is appended to it.
"""

from __future__ import annotations

import argparse
import json
from collections.abc import Iterable, Sequence
from pathlib import Path

import numpy as np
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap, Normalize
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
from sklearn.datasets import load_iris
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler


SPECIES_COLORS = ("#4C78A8", "#F2A541", "#59A14F")  # setosa, versicolor, virginica
SPECIES_NAMES = ("setosa", "versicolor", "virginica")
INK = "#263238"
GRID_COLOR = "#D7DEE5"
REGION_CMAP = ListedColormap(SPECIES_COLORS)
REGION_LEVELS = (-0.5, 0.5, 1.5, 2.5)
FEATURE_LABELS = (
    "Sepal width x2 (cm)",
    "Petal length x3 (cm)",
    "Petal width x4 (cm)",
)
PROBABILITY_CMAPS = ("Blues", "YlOrBr", "Greens")


def _validate_region_inputs(xx, yy, region):
    """Raise a useful error when a caller passes inconsistent grid arrays."""
    xx = np.asarray(xx)
    yy = np.asarray(yy)
    region = np.asarray(region)
    if xx.shape != yy.shape or xx.shape != region.shape:
        raise ValueError(
            "xx, yy and region must have the same shape; got "
            f"{xx.shape}, {yy.shape} and {region.shape}."
        )
    if xx.ndim != 2:
        raise ValueError("xx and yy must be two-dimensional meshgrid arrays.")
    return xx, yy, region


def _set_2d_axes(ax, xx, yy):
    ax.set_xlim(float(xx.min()), float(xx.max()))
    ax.set_ylim(float(yy.min()), float(yy.max()))
    ax.set_xlabel("Petal length x3 (cm)")
    ax.set_ylabel("Petal width x4 (cm)")
    ax.grid(color=GRID_COLOR, linewidth=0.6, alpha=0.55)
    ax.set_axisbelow(True)


def _class_point_handles(y):
    """Legend proxies for measured species shown in the 2D figures."""
    handles = []
    for class_id, (name, colour) in enumerate(zip(SPECIES_NAMES, SPECIES_COLORS)):
        count = int(np.count_nonzero(np.asarray(y) == class_id))
        if count:
            handles.append(
                Line2D(
                    [0],
                    [0],
                    marker="o",
                    color="none",
                    markerfacecolor=colour,
                    markeredgecolor="white",
                    markeredgewidth=0.7,
                    markersize=7,
                    label=f"{name} (n={count})",
                )
            )
    return handles


def plot_regions(ax, xx, yy, region, X, y):
    """Draw predicted species regions with the measured flowers overlaid.

    Parameters
    ----------
    ax : matplotlib.axes.Axes
        Two-dimensional axes that receive the plot.
    xx, yy : ndarray, shape (n_rows, n_columns)
        Meshgrid containing the raw petal-length/petal-width coordinates.
    region : ndarray, shape (n_rows, n_columns)
        Predicted integer species label at each grid point.
    X : ndarray, shape (n_samples, 2)
        Raw measurements in the order ``[petal length, petal width]``.
    y : ndarray, shape (n_samples,)
        Measured Iris species labels (0, 1 or 2).
    """
    xx, yy, region = _validate_region_inputs(xx, yy, region)
    X = np.asarray(X)
    y = np.asarray(y)
    if X.ndim != 2 or X.shape[1] != 2 or len(X) != len(y):
        raise ValueError("X must have shape (n_samples, 2) and match y in length.")

    ax.contourf(
        xx,
        yy,
        region,
        levels=REGION_LEVELS,
        cmap=REGION_CMAP,
        alpha=0.42,
        antialiased=True,
        zorder=0,
    )
    # Draw the visible winner switches as thin lines rather than cell edges.
    ax.contour(
        xx,
        yy,
        region,
        levels=(0.5, 1.5),
        colors=INK,
        linewidths=0.9,
        alpha=0.8,
        zorder=1,
    )

    for class_id, colour in enumerate(SPECIES_COLORS):
        mask = y == class_id
        if np.any(mask):
            ax.scatter(
                X[mask, 0],
                X[mask, 1],
                s=30,
                c=colour,
                edgecolors="white",
                linewidths=0.65,
                zorder=3,
            )

    _set_2d_axes(ax, xx, yy)
    ax.set_title("Predicted species regions and measured flowers", pad=10)
    ax.legend(
        handles=_class_point_handles(y),
        loc="lower right",
        frameon=True,
        framealpha=0.93,
        fontsize=9,
    )


def plot_probabilities(axes, xx, yy, probabilities, class_names):
    """Draw one 0--1 probability map per class using a shared colour scale."""
    axes = np.atleast_1d(axes).ravel()
    xx = np.asarray(xx)
    yy = np.asarray(yy)
    probabilities = np.asarray(probabilities)
    if probabilities.ndim != 3 or probabilities.shape[:2] != xx.shape:
        raise ValueError(
            "probabilities must have shape (n_rows, n_columns, n_classes) "
            "matching xx and yy."
        )
    if len(class_names) != probabilities.shape[2] or len(axes) != len(class_names):
        raise ValueError("One axes panel and one class name are required per class.")
    if not np.all(np.isfinite(probabilities)):
        raise ValueError("probabilities must be finite.")

    levels = np.linspace(0.0, 1.0, 11)
    for index, (ax, name) in enumerate(zip(axes, class_names)):
        panel = probabilities[..., index]
        cmap = plt.get_cmap(PROBABILITY_CMAPS[index % len(PROBABILITY_CMAPS)])
        image = ax.contourf(
            xx,
            yy,
            panel,
            levels=levels,
            cmap=cmap,
            vmin=0.0,
            vmax=1.0,
            antialiased=True,
        )
        # A single 0.5 contour makes the uncertain region easy to locate.
        ax.contour(
            xx,
            yy,
            panel,
            levels=(0.5,),
            colors=(INK,),
            linewidths=0.9,
            alpha=0.8,
        )
        _set_2d_axes(ax, xx, yy)
        ax.set_title(f"Probability of {name}")
        colourbar = ax.figure.colorbar(image, ax=ax, fraction=0.046, pad=0.04)
        colourbar.set_ticks(np.linspace(0.0, 1.0, 6))
        colourbar.set_label(f"P({name})", rotation=90)

    return axes


def _binary_model_context(model, X):
    """Validate a binary 3D model and return its coefficients and class names."""
    X = np.asarray(X)
    if X.ndim != 2 or X.shape[1] != 3:
        raise ValueError("X must have three feature columns for the 3D tasks.")
    if not hasattr(model, "coef_") or model.coef_.shape != (1, 3):
        raise ValueError("Expected a fitted binary linear classifier with 3 inputs.")
    if not hasattr(model, "classes_") or len(model.classes_) != 2:
        raise ValueError("Expected a fitted binary classifier with two classes.")

    labels = tuple(int(value) for value in model.classes_)
    if min(labels) < 0 or max(labels) >= len(SPECIES_NAMES):
        raise ValueError(f"Class labels {labels} are outside the Iris label range.")
    class_names = tuple(SPECIES_NAMES[value] for value in labels)
    return np.asarray(model.coef_[0], dtype=float), float(model.intercept_[0]), class_names


def _style_3d_axes(ax, X):
    X = np.asarray(X)
    ax.set_xlabel(FEATURE_LABELS[0], labelpad=8)
    ax.set_ylabel(FEATURE_LABELS[1], labelpad=8)
    ax.set_zlabel(FEATURE_LABELS[2], labelpad=8)
    ax.view_init(elev=24, azim=-128)
    try:
        ax.set_box_aspect((1.25, 1.0, 0.85))
    except AttributeError:  # pragma: no cover - older Matplotlib fallback
        pass
    ax.grid(color=GRID_COLOR, linewidth=0.6, alpha=0.65)


def plot_boundary_3d(ax, model, X, y):
    """Show the linear ``P(second class) = 0.5`` plane and observed flowers."""
    X = np.asarray(X)
    y = np.asarray(y)
    if len(X) != len(y):
        raise ValueError("X and y must have the same number of rows.")
    weights, intercept, class_names = _binary_model_context(model, X)
    if abs(weights[2]) < np.finfo(float).eps:
        raise ValueError("The petal-width coefficient is zero; no z=plane exists.")

    x2 = np.linspace(X[:, 0].min() - 0.04, X[:, 0].max() + 0.04, 45)
    x3 = np.linspace(X[:, 1].min() - 0.04, X[:, 1].max() + 0.04, 45)
    x2_grid, x3_grid = np.meshgrid(x2, x3)
    x4_plane = -(weights[0] * x2_grid + weights[1] * x3_grid + intercept) / weights[2]

    z_padding = 0.10 * (X[:, 2].max() - X[:, 2].min())
    z_low = X[:, 2].min() - z_padding
    z_high = X[:, 2].max() + z_padding
    # Hide the portions of the infinite plane outside the useful data window.
    x4_visible = np.ma.masked_where(
        (x4_plane < z_low) | (x4_plane > z_high), x4_plane
    )
    ax.plot_surface(
        x2_grid,
        x3_grid,
        x4_visible,
        color="#AEB8C2",
        alpha=0.38,
        linewidth=0,
        antialiased=True,
        shade=False,
    )

    for class_id, name in zip(model.classes_, class_names):
        colour = SPECIES_COLORS[int(class_id)]
        mask = y == class_id
        ax.scatter(
            X[mask, 0],
            X[mask, 1],
            X[mask, 2],
            s=30,
            c=colour,
            edgecolors="white",
            linewidths=0.6,
            depthshade=False,
            label=name,
        )

    ax.set_xlim(x2.min(), x2.max())
    ax.set_ylim(x3.min(), x3.max())
    ax.set_zlim(z_low, z_high)
    _style_3d_axes(ax, X)
    positive_name = class_names[1]
    ax.set_title(f"Linear decision plane: P({positive_name}) = 0.5", pad=12)
    handles = [
        Patch(facecolor="#AEB8C2", edgecolor="none", alpha=0.55, label="decision plane"),
        *[
            Line2D(
                [0],
                [0],
                marker="o",
                color="none",
                markerfacecolor=SPECIES_COLORS[int(class_id)],
                markeredgecolor="white",
                markersize=7,
                label=name,
            )
            for class_id, name in zip(model.classes_, class_names)
        ],
    ]
    ax.legend(handles=handles, loc="upper left", frameon=True, framealpha=0.9)


def plot_probability_3d(ax, model, X, y):
    """Plot ``P(second class)`` on a sparse coloured grid in feature space."""
    X = np.asarray(X)
    y = np.asarray(y)
    if len(X) != len(y):
        raise ValueError("X and y must have the same number of rows.")
    _, _, class_names = _binary_model_context(model, X)

    x2_values = np.linspace(X[:, 0].min(), X[:, 0].max(), 9)
    x3_values = np.linspace(X[:, 1].min(), X[:, 1].max(), 13)
    x4_values = np.linspace(X[:, 2].min(), X[:, 2].max(), 9)
    x2_grid, x3_grid, x4_grid = np.meshgrid(
        x2_values, x3_values, x4_values, indexing="ij"
    )
    probes = np.column_stack(
        (x2_grid.ravel(), x3_grid.ravel(), x4_grid.ravel())
    )
    # classes_ = [versicolor, virginica], so the second column is P(virginica).
    probability = model.predict_proba(probes)[:, 1]

    scatter = ax.scatter(
        probes[:, 0],
        probes[:, 1],
        probes[:, 2],
        c=probability,
        cmap="coolwarm",
        norm=Normalize(vmin=0.0, vmax=1.0),
        s=11,
        alpha=0.48,
        linewidths=0,
        depthshade=False,
    )
    ax.scatter(
        X[:, 0],
        X[:, 1],
        X[:, 2],
        facecolors="none",
        edgecolors=INK,
        linewidths=0.75,
        s=34,
        depthshade=False,
        label="measured flowers",
    )

    ax.set_xlim(x2_values.min(), x2_values.max())
    ax.set_ylim(x3_values.min(), x3_values.max())
    ax.set_zlim(x4_values.min(), x4_values.max())
    _style_3d_axes(ax, X)
    positive_name = class_names[1]
    ax.set_title(
        f"P({positive_name}) on a {len(x2_values)} x {len(x3_values)} x "
        f"{len(x4_values)} probe grid",
        pad=12,
    )
    colourbar = ax.figure.colorbar(scatter, ax=ax, shrink=0.68, pad=0.10)
    colourbar.set_ticks(np.linspace(0.0, 1.0, 6))
    colourbar.set_label(f"P({positive_name})", rotation=90)
    ax.legend(loc="upper left", frameon=True, framealpha=0.9)


def draw_frame(ax, state, grid, shape, X, y):
    """Draw one saved-state prediction frame for the Task 4 learning replay.

    ``state`` contains the saved weight matrix ``W``, bias vector ``b`` and the
    matching epoch/accuracy metadata.  ``grid`` is a mapping with raw meshgrid
    coordinates ``xx``/``yy`` and the standardized probe matrix ``points``.
    """
    weights = np.asarray(state["W"], dtype=float)
    biases = np.asarray(state["b"], dtype=float)
    xx = np.asarray(grid["xx"])
    yy = np.asarray(grid["yy"])
    points = np.asarray(grid["points"])
    if weights.shape != (2, 3) or biases.shape != (3,):
        raise ValueError("Saved state must contain W with shape (2, 3) and b with shape (3,).")
    if tuple(shape) != xx.shape or tuple(shape) != yy.shape:
        raise ValueError("shape must match the supplied meshgrid.")

    logits = points @ weights + biases
    predicted = np.argmax(logits, axis=1).reshape(shape)
    ax.contourf(
        xx,
        yy,
        predicted,
        levels=REGION_LEVELS,
        cmap=REGION_CMAP,
        alpha=0.42,
        antialiased=True,
    )
    ax.contour(
        xx,
        yy,
        predicted,
        levels=(0.5, 1.5),
        colors=INK,
        linewidths=0.75,
        alpha=0.75,
    )

    X = np.asarray(X)
    y = np.asarray(y)
    for class_id, colour in enumerate(SPECIES_COLORS):
        mask = y == class_id
        if np.any(mask):
            ax.scatter(
                X[mask, 0],
                X[mask, 1],
                s=13,
                c=colour,
                edgecolors="white",
                linewidths=0.35,
                zorder=3,
            )

    _set_2d_axes(ax, xx, yy)
    ax.tick_params(axis="both", labelsize=8)
    ax.set_title(
        f"Epoch {int(state['epoch'])}\n"
        f"train {100 * state['train_accuracy']:.1f}% | "
        f"val {100 * state['val_accuracy']:.1f}%",
        fontsize=10,
        pad=6,
    )


def plot_accuracy_history(ax, history, highlighted_epochs: Iterable[int] = ()):
    """Plot training and validation accuracy across the saved epochs."""
    epochs = np.asarray(history["epoch"])
    train = np.asarray(history["train_accuracy"])
    validation = np.asarray(history["val_accuracy"])
    ax.plot(epochs, 100 * train, color="#4C78A8", linewidth=2.0, label="Training")
    ax.plot(epochs, 100 * validation, color="#E45756", linewidth=2.0, label="Validation")
    highlighted_epochs = tuple(int(value) for value in highlighted_epochs)
    for epoch in highlighted_epochs:
        index = int(np.argmin(np.abs(epochs - epoch)))
        ax.axvline(epochs[index], color="#9AA5B1", linewidth=0.8, linestyle="--", alpha=0.75)
        ax.scatter(
            epochs[index],
            100 * train[index],
            s=35,
            color="#4C78A8",
            edgecolor="white",
            zorder=4,
        )
        ax.scatter(
            epochs[index],
            100 * validation[index],
            s=35,
            color="#E45756",
            edgecolor="white",
            zorder=4,
        )
    ax.set_xlim(epochs.min(), epochs.max())
    ax.set_ylim(max(15.0, 100 * min(train.min(), validation.min()) - 3), 101)
    ax.set_xlabel("Epoch")
    ax.set_ylabel("Accuracy (%)")
    ax.set_title("Saved classifier states: accuracy over training")
    ax.grid(color=GRID_COLOR, linewidth=0.7, alpha=0.7)
    ax.legend(loc="lower right", frameon=True, framealpha=0.95)


def plot_learning_replay(
    fig,
    weights,
    biases,
    history,
    xx,
    yy,
    scaler,
    X,
    y,
    epochs: Sequence[int] = (0, 15, 100, 300),
):
    """Create the six-panel Task 4 extension figure.

    The top row replays four saved states on the same petal-length/width grid;
    the bottom panel shows how the supplied training and validation accuracy
    changed across all 301 states.
    """
    weights = np.asarray(weights)
    biases = np.asarray(biases)
    if weights.ndim != 3 or weights.shape[1:] != (2, 3):
        raise ValueError("weights must have shape (n_states, 2, 3).")
    if biases.shape != (len(weights), 3):
        raise ValueError("biases must have shape (n_states, 3).")
    if len(weights) != len(history["epoch"]):
        raise ValueError("The saved weights and accuracy history have different lengths.")

    grid_points = scaler.transform(np.c_[xx.ravel(), yy.ravel()])
    grid = {"xx": xx, "yy": yy, "points": grid_points}
    grid_spec = fig.add_gridspec(2, 4, height_ratios=(1.0, 0.82))
    for column, epoch in enumerate(epochs):
        index = int(np.argmin(np.abs(history["epoch"] - epoch)))
        state = {
            "W": weights[index],
            "b": biases[index],
            "epoch": history["epoch"][index],
            "train_accuracy": history["train_accuracy"][index],
            "val_accuracy": history["val_accuracy"][index],
        }
        ax = fig.add_subplot(grid_spec[0, column])
        draw_frame(ax, state, grid, xx.shape, X, y)

    history_ax = fig.add_subplot(grid_spec[1, :])
    plot_accuracy_history(history_ax, history, highlighted_epochs=epochs)
    fig.suptitle(
        "Task 4 extension: replaying saved classifier states",
        fontsize=15,
        fontweight="bold",
        y=1.02,
    )
    return fig


BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR / "data"


def _validation_summary(model, scaler, X_val, y_val, validation_indices):
    predicted = model.predict(scaler.transform(X_val))
    correct = int(np.count_nonzero(predicted == y_val))
    errors = [
        {"sample_index": int(index), "actual": int(actual), "predicted": int(pred)}
        for index, actual, pred in zip(validation_indices, y_val, predicted)
        if actual != pred
    ]
    return {"correct": correct, "total": int(len(y_val)), "errors": errors}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=BASE_DIR / "outputs")
    parser.add_argument(
        "--completed",
        action="store_true",
        help="Exit with an error if any required plotting call is unfinished.",
    )
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)

    iris = load_iris()
    X, y = iris.data[:, 2:4], iris.target
    train, val = train_test_split(
        np.arange(len(y)), test_size=0.3, stratify=y, random_state=42
    )
    scaler = StandardScaler().fit(X[train])

    xx, yy = np.meshgrid(
        np.linspace(0.6, 7.3, 160), np.linspace(-0.1, 2.8, 120)
    )
    grid = np.c_[xx.ravel(), yy.ravel()]

    todo = 0
    jobs = []
    metrics = {
        "split": {"train": int(len(train)), "validation": int(len(val))},
        "two_dimensional_models": {},
    }
    classifiers = (
        ("logistic", LogisticRegression(max_iter=500)),
        ("forest", RandomForestClassifier(n_estimators=100, random_state=42)),
    )
    for name, model in classifiers:
        model.fit(scaler.transform(X[train]), y[train])
        probabilities = model.predict_proba(scaler.transform(grid))
        region = model.classes_[probabilities.argmax(axis=1)].reshape(xx.shape)
        accuracy = float(model.score(scaler.transform(X[val]), y[val]))
        print(f"{name} validation accuracy: {accuracy:.3f}")

        summary = _validation_summary(model, scaler, X[val], y[val], val)
        summary["accuracy"] = accuracy
        metrics["two_dimensional_models"][name] = summary

        jobs.extend(
            [
                (
                    f"{name}_regions",
                    lambda ax, r=region: plot_regions(ax, xx, yy, r, X, y),
                    "2d",
                ),
                (
                    f"{name}_probabilities",
                    lambda axes, p=probabilities: plot_probabilities(
                        axes, xx, yy, p.reshape(*xx.shape, -1), iris.target_names
                    ),
                    "panels",
                ),
            ]
        )

    # Task 2/3: raw-unit binary model fitted to every non-setosa flower.
    mask = y > 0
    X3 = iris.data[mask][:, [1, 2, 3]]
    y3 = y[mask]
    model3 = LogisticRegression(max_iter=1000).fit(X3, y3)
    metrics["binary_model"] = {
        "training_samples": int(len(y3)),
        "classes": [int(value) for value in model3.classes_],
        "coefficients": [float(value) for value in model3.coef_[0]],
        "intercept": float(model3.intercept_[0]),
    }
    jobs.extend(
        [
            (
                "boundary_3d",
                lambda ax: plot_boundary_3d(ax, model3, X3, y3),
                "3d",
            ),
            (
                "probability_3d",
                lambda ax: plot_probability_3d(ax, model3, X3, y3),
                "3d",
            ),
        ]
    )

    for name, draw, kind in jobs:
        if kind == "panels":
            fig, axes = plt.subplots(1, 3, figsize=(13.5, 4.2), layout="constrained")
            target = axes
        elif kind == "3d":
            fig = plt.figure(figsize=(8.6, 6.6), layout="constrained")
            target = fig.add_subplot(projection="3d")
        else:
            fig, target = plt.subplots(figsize=(7.5, 5.4), layout="constrained")
        try:
            draw(target)
            fig.savefig(args.out / f"{name}.png", dpi=180, bbox_inches="tight")
            print("SAVED", name)
        except NotImplementedError as exc:
            todo += 1
            print("TODO", exc)
        finally:
            plt.close(fig)

    # Task 4 extension: replay the supplied saved classifier states.
    saved = np.load(DATA_DIR / "learning_states.npz")
    history = np.genfromtxt(DATA_DIR / "learning_history.csv", delimiter=",", names=True)
    fig = plt.figure(figsize=(15.0, 9.0), layout="constrained")
    plot_learning_replay(
        fig,
        saved["weights"],
        saved["biases"],
        history,
        xx,
        yy,
        scaler,
        X,
        y,
        epochs=(0, 15, 100, 300),
    )
    fig.savefig(args.out / "learning_replay.png", dpi=170, bbox_inches="tight")
    print("SAVED learning_replay")
    plt.close(fig)

    metrics["task4"] = {
        "states": int(len(saved["weights"])),
        "selected_epochs": [0, 15, 100, 300],
    }
    with (args.out / "metrics.json").open("w", encoding="utf-8") as handle:
        json.dump(metrics, handle, indent=2, ensure_ascii=False)

    print("Unfinished plotting calls:", todo)
    raise SystemExit(1 if args.completed and todo else 0)


if __name__ == "__main__":
    main()
