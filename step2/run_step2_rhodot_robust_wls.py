from __future__ import annotations

import argparse
import json
import math
import time
from collections import defaultdict
from pathlib import Path
from typing import Any

import numpy as np
import pymap3d as pm


PROJECT_ROOT = Path(__file__).resolve().parent.parent
from step2_core import (
    EPS,
    USED_CONSTELLATIONS,
    aggregate_method_stats,
    build_observation_pool,
    evaluate_state_wls,
    huber_weights,
    is_all_finite,
    safe_solve,
    summarize_position_error,
    to_serializable,
)

def resolve_default_data_dir() -> Path:
    candidates = (
        PROJECT_ROOT / "step1_data_generation" / "output",
        PROJECT_ROOT.parent / "step1_data_generation" / "output",
    )
    for candidate in candidates:
        if candidate.exists():
            return candidate
    return candidates[0]


DEFAULT_OUTPUT_DIR = Path(__file__).resolve().parent / "output"
DEFAULT_DATA_DIR = resolve_default_data_dir()
METHOD_NAME = "robust_rhodot_wls"
SCATTER_COLORS = ("#1f77b4", "#d62728", "#2ca02c", "#9467bd", "#ff7f0e", "#8c564b", "#e377c2")


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Step2 integrated Monte Carlo experiment for static receiver positioning "
            "using pseudorange-rate observations and robust WLS."
        )
    )
    parser.add_argument("--data-dir", default=str(DEFAULT_DATA_DIR))
    parser.add_argument("--output-dir", default=str(DEFAULT_OUTPUT_DIR))
    parser.add_argument("--orbit-source", choices=("HPOP", "SGP4"), default="HPOP")
    parser.add_argument("--use-full-pass", dest="use_full_pass", action="store_true")
    parser.add_argument("--windowed", dest="use_full_pass", action="store_false")
    parser.set_defaults(use_full_pass=True)
    parser.add_argument("--start-sec", type=float, default=0.0)
    parser.add_argument("--duration-sec", type=float, default=300.0)
    parser.add_argument("--measurement-step-sec", type=float, default=0.5)
    parser.add_argument("--trial-count", type=int, default=500)
    parser.add_argument("--seed", type=int, default=20260326)
    parser.add_argument("--observation-sample-fraction", type=float, default=0.20)
    parser.add_argument("--initial-offset-km", type=float, default=50.0)
    parser.add_argument("--height-constraint-sigma-m", type=float, default=10.0)
    parser.add_argument("--sigma-iri-true", type=float, default=1.0)
    parser.add_argument("--sigma-orb-true", type=float, default=2.0)
    parser.add_argument("--receiver-clock-drift-true-mps", type=float, default=0.0)
    parser.add_argument("--robust-scale-mps", type=float, default=None)
    parser.add_argument("--outlier-rates", type=float, nargs="+", default=[0.02, 0.05, 0.08, 0.10])
    parser.add_argument("--outlier-scale-min", type=float, default=6.0)
    parser.add_argument("--outlier-scale-max", type=float, default=10.0)
    parser.add_argument("--huber-k", type=float, default=2.5)
    parser.add_argument("--inner-max-iter", type=int, default=30)
    parser.add_argument("--position-tol-m", type=float, default=1.0e-4)
    parser.add_argument("--clock-drift-tol-mps", type=float, default=1.0e-8)
    return parser.parse_args(argv)


def svg_escape(text: str) -> str:
    return (
        str(text)
        .replace("&", "&amp;")
        .replace("<", "&lt;")
        .replace(">", "&gt;")
        .replace('"', "&quot;")
    )


def save_svg(output_dir: Path, stem: str, content: str) -> str:
    path = output_dir / f"{stem}.svg"
    path.write_text(content, encoding="utf-8")
    return stem


def data_bounds(values: np.ndarray, fallback_half_span: float = 1.0) -> tuple[float, float]:
    values = np.asarray(values, dtype=float)
    vmin = float(np.min(values))
    vmax = float(np.max(values))
    if not np.isfinite(vmin) or not np.isfinite(vmax):
        return -fallback_half_span, fallback_half_span
    if abs(vmax - vmin) < 1.0e-12:
        return vmin - fallback_half_span, vmax + fallback_half_span
    pad = 0.08 * (vmax - vmin)
    return vmin - pad, vmax + pad


def line_chart_svg(
    x_values: np.ndarray,
    series: list[dict[str, Any]],
    title: str,
    x_label: str,
    y_label: str,
    output_dir: Path,
    stem: str,
    y_min_fixed: float | None = None,
    y_max_fixed: float | None = None,
) -> str:
    width = 920
    height = 620
    left = 95
    right = 240
    top = 70
    bottom = 85
    plot_w = width - left - right
    plot_h = height - top - bottom

    x_values = np.asarray(x_values, dtype=float)
    all_y = np.concatenate([np.asarray(item["y"], dtype=float) for item in series])
    x_min, x_max = data_bounds(x_values)
    y_min, y_max = data_bounds(all_y)
    if y_min_fixed is not None:
        y_min = float(y_min_fixed)
    if y_max_fixed is not None:
        y_max = float(y_max_fixed)

    def x_to_px(x: float) -> float:
        return left + (float(x) - x_min) / max(x_max - x_min, 1.0e-12) * plot_w

    def y_to_px(y: float) -> float:
        return top + plot_h - (float(y) - y_min) / max(y_max - y_min, 1.0e-12) * plot_h

    parts = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" viewBox="0 0 {width} {height}">',
        '<rect x="0" y="0" width="100%" height="100%" fill="white"/>',
        f'<text x="{width/2:.1f}" y="36" text-anchor="middle" font-size="24" font-family="Times New Roman">{svg_escape(title)}</text>',
    ]

    for i in range(6):
        frac = i / 5.0
        yv = y_min + frac * (y_max - y_min)
        py = y_to_px(yv)
        parts.append(f'<line x1="{left}" y1="{py:.2f}" x2="{left + plot_w}" y2="{py:.2f}" stroke="#dddddd" stroke-width="1"/>')
        parts.append(
            f'<text x="{left - 12}" y="{py + 4:.2f}" text-anchor="end" font-size="16" font-family="Times New Roman">{yv:.2f}</text>'
        )
    for xv in x_values:
        px = x_to_px(float(xv))
        parts.append(f'<line x1="{px:.2f}" y1="{top}" x2="{px:.2f}" y2="{top + plot_h}" stroke="#eeeeee" stroke-width="1"/>')
        parts.append(
            f'<text x="{px:.2f}" y="{top + plot_h + 28}" text-anchor="middle" font-size="16" font-family="Times New Roman">{float(xv):.1f}</text>'
        )

    parts.append(f'<line x1="{left}" y1="{top + plot_h}" x2="{left + plot_w}" y2="{top + plot_h}" stroke="black" stroke-width="1.5"/>')
    parts.append(f'<line x1="{left}" y1="{top}" x2="{left}" y2="{top + plot_h}" stroke="black" stroke-width="1.5"/>')

    for item in series:
        y_values = np.asarray(item["y"], dtype=float)
        color = str(item["color"])
        points = " ".join(f"{x_to_px(x):.2f},{y_to_px(y):.2f}" for x, y in zip(x_values, y_values, strict=False))
        parts.append(f'<polyline fill="none" stroke="{color}" stroke-width="2.2" points="{points}"/>')
        for x, y in zip(x_values, y_values, strict=False):
            parts.append(f'<circle cx="{x_to_px(x):.2f}" cy="{y_to_px(y):.2f}" r="4.2" fill="{color}"/>')

    parts.append(
        f'<text x="{left + plot_w/2:.1f}" y="{height - 20}" text-anchor="middle" font-size="18" font-family="Times New Roman">{svg_escape(x_label)}</text>'
    )
    parts.append(
        f'<text x="28" y="{top + plot_h/2:.1f}" text-anchor="middle" font-size="18" font-family="Times New Roman" transform="rotate(-90 28 {top + plot_h/2:.1f})">{svg_escape(y_label)}</text>'
    )

    legend_x = left + plot_w + 25
    legend_y = top + 20
    for idx, item in enumerate(series):
        ly = legend_y + idx * 30
        color = str(item["color"])
        label = str(item["label"])
        parts.append(f'<line x1="{legend_x}" y1="{ly}" x2="{legend_x + 28}" y2="{ly}" stroke="{color}" stroke-width="2.2"/>')
        parts.append(f'<circle cx="{legend_x + 14}" cy="{ly}" r="4.2" fill="{color}"/>')
        parts.append(
            f'<text x="{legend_x + 38}" y="{ly + 5}" font-size="16" font-family="Times New Roman">{svg_escape(label)}</text>'
        )

    parts.append("</svg>")
    return save_svg(output_dir, stem, "\n".join(parts))


def plot_combined_enu_scatter(trials: list[dict[str, Any]], output_dir: Path) -> str:
    width = 980
    height = 720
    left = 95
    right = 260
    top = 70
    bottom = 85
    plot_w = width - left - right
    plot_h = height - top - bottom

    grouped: dict[float, list[dict[str, Any]]] = defaultdict(list)
    for item in trials:
        grouped[float(item["outlier_rate"])].append(item)
    sorted_rates = sorted(grouped.keys())

    east_all = np.asarray([item["east_error_m"] for item in trials], dtype=float)
    north_all = np.asarray([item["north_error_m"] for item in trials], dtype=float)
    x_min, x_max = data_bounds(east_all)
    y_min, y_max = data_bounds(north_all)
    p90_values = {
        rate: float(np.quantile(np.asarray([item["horizontal_error_m"] for item in grouped[rate]], dtype=float), 0.90))
        for rate in sorted_rates
    }
    half_span = max(abs(x_min), abs(x_max), abs(y_min), abs(y_max), max(p90_values.values(), default=1.0) * 1.15, 1.0)
    x_min, x_max = -half_span, half_span
    y_min, y_max = -half_span, half_span

    def x_to_px(x: float) -> float:
        return left + (float(x) - x_min) / max(x_max - x_min, 1.0e-12) * plot_w

    def y_to_px(y: float) -> float:
        return top + plot_h - (float(y) - y_min) / max(y_max - y_min, 1.0e-12) * plot_h

    parts = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" viewBox="0 0 {width} {height}">',
        '<rect x="0" y="0" width="100%" height="100%" fill="white"/>',
        f'<text x="{width/2:.1f}" y="36" text-anchor="middle" font-size="24" font-family="Times New Roman">{svg_escape("ENU Scatter With All Outlier Rates")}</text>',
    ]

    ticks = np.linspace(-half_span, half_span, 7)
    for tick in ticks:
        px = x_to_px(float(tick))
        py = y_to_px(float(tick))
        parts.append(f'<line x1="{px:.2f}" y1="{top}" x2="{px:.2f}" y2="{top + plot_h}" stroke="#eeeeee" stroke-width="1"/>')
        parts.append(f'<line x1="{left}" y1="{py:.2f}" x2="{left + plot_w}" y2="{py:.2f}" stroke="#eeeeee" stroke-width="1"/>')
        parts.append(
            f'<text x="{px:.2f}" y="{top + plot_h + 28}" text-anchor="middle" font-size="16" font-family="Times New Roman">{tick:.1f}</text>'
        )
        parts.append(
            f'<text x="{left - 12}" y="{py + 4:.2f}" text-anchor="end" font-size="16" font-family="Times New Roman">{tick:.1f}</text>'
        )

    parts.append(f'<line x1="{left}" y1="{top + plot_h}" x2="{left + plot_w}" y2="{top + plot_h}" stroke="black" stroke-width="1.5"/>')
    parts.append(f'<line x1="{left}" y1="{top}" x2="{left}" y2="{top + plot_h}" stroke="black" stroke-width="1.5"/>')
    parts.append(f'<line x1="{x_to_px(0.0):.2f}" y1="{top}" x2="{x_to_px(0.0):.2f}" y2="{top + plot_h}" stroke="#666666" stroke-width="1"/>')
    parts.append(f'<line x1="{left}" y1="{y_to_px(0.0):.2f}" x2="{left + plot_w}" y2="{y_to_px(0.0):.2f}" stroke="#666666" stroke-width="1"/>')

    for idx, outlier_rate in enumerate(sorted_rates):
        color = SCATTER_COLORS[idx % len(SCATTER_COLORS)]
        for item in grouped[outlier_rate]:
            parts.append(
                f'<circle cx="{x_to_px(item["east_error_m"]):.2f}" cy="{y_to_px(item["north_error_m"]):.2f}" r="3.2" fill="{color}" fill-opacity="0.70"/>'
            )
        p90_radius = p90_values[outlier_rate]
        curve_points = []
        for theta in np.linspace(0.0, 2.0 * math.pi, 361):
            x = p90_radius * math.cos(theta)
            y = p90_radius * math.sin(theta)
            curve_points.append(f"{x_to_px(x):.2f},{y_to_px(y):.2f}")
        parts.append(
            f'<polyline fill="none" stroke="{color}" stroke-width="1.8" stroke-dasharray="7 5" points="{" ".join(curve_points)}"/>'
        )

    parts.append(
        f'<text x="{left + plot_w/2:.1f}" y="{height - 20}" text-anchor="middle" font-size="18" font-family="Times New Roman">East Error (m)</text>'
    )
    parts.append(
        f'<text x="28" y="{top + plot_h/2:.1f}" text-anchor="middle" font-size="18" font-family="Times New Roman" transform="rotate(-90 28 {top + plot_h/2:.1f})">North Error (m)</text>'
    )

    legend_x = left + plot_w + 25
    legend_y = top + 22
    for idx, outlier_rate in enumerate(sorted_rates):
        color = SCATTER_COLORS[idx % len(SCATTER_COLORS)]
        ly = legend_y + idx * 28
        p90_radius = p90_values[outlier_rate]
        parts.append(f'<circle cx="{legend_x + 7}" cy="{ly}" r="5" fill="{color}" fill-opacity="0.80"/>')
        parts.append(
            f'<text x="{legend_x + 22}" y="{ly + 5}" font-size="16" font-family="Times New Roman">Outlier {100.0 * outlier_rate:.1f}%</text>'
        )
        parts.append(
            f'<line x1="{legend_x + 122}" y1="{ly}" x2="{legend_x + 150}" y2="{ly}" stroke="{color}" stroke-width="1.8" stroke-dasharray="7 5"/>'
        )
        parts.append(
            f'<text x="{legend_x + 160}" y="{ly + 5}" font-size="16" font-family="Times New Roman">90% error = {p90_radius:.2f} m</text>'
        )

    parts.append("</svg>")
    return save_svg(output_dir, "fig_enu_scatter_all_outlier_rates", "\n".join(parts))


def plot_p90_vs_outlier_rate(summary_rows: list[dict[str, Any]], output_dir: Path) -> str:
    outlier_pct = 100.0 * np.asarray([item["outlier_rate"] for item in summary_rows], dtype=float)
    return line_chart_svg(
        x_values=outlier_pct,
        series=[
            {"y": np.asarray([item["p90_horizontal_error_m"] for item in summary_rows], dtype=float), "label": "Horizontal 90% Error", "color": "#d62728"},
        ],
        title=f"90% Positioning Error vs Outlier Rate ({METHOD_NAME})",
        x_label="Outlier Rate (%)",
        y_label="90% Horizontal Error (m)",
        output_dir=output_dir,
        stem="fig_p90_position_error_vs_outlier_rate",
    )


def plot_converged_rate_vs_outlier_rate(summary_rows: list[dict[str, Any]], output_dir: Path) -> str:
    outlier_pct = 100.0 * np.asarray([item["outlier_rate"] for item in summary_rows], dtype=float)
    return line_chart_svg(
        x_values=outlier_pct,
        series=[
            {"y": 100.0 * np.asarray([item["converged_rate"] for item in summary_rows], dtype=float), "label": "Convergence Rate", "color": "#9467bd"},
        ],
        title=f"Convergence Rate vs Outlier Rate ({METHOD_NAME})",
        x_label="Outlier Rate (%)",
        y_label="Convergence Rate (%)",
        output_dir=output_dir,
        stem="fig_convergence_rate_vs_outlier_rate",
        y_min_fixed=0.0,
        y_max_fixed=100.0,
    )


def simulate_measurements_with_uniform_outliers(
    observation_pool: dict[str, Any],
    rng: np.random.Generator,
    outlier_rate: float,
    outlier_scale_min: float,
    outlier_scale_max: float,
    receiver_clock_drift_true_mps: float,
) -> dict[str, np.ndarray | float]:
    rhodot_true = np.asarray(observation_pool["rhodot_true"], dtype=float)
    sigma_true = np.asarray(observation_pool["sigma_true"], dtype=float)
    noise = sigma_true * rng.standard_normal(rhodot_true.size)
    outlier_mask = rng.random(rhodot_true.size) < float(outlier_rate)
    outlier_sign = rng.choice(np.array([-1.0, 1.0], dtype=float), size=rhodot_true.size)
    outlier_scale = rng.uniform(float(outlier_scale_min), float(outlier_scale_max), size=rhodot_true.size)
    outlier_term = outlier_mask.astype(float) * outlier_sign * outlier_scale * sigma_true
    y_rhodot = rhodot_true + float(receiver_clock_drift_true_mps) + noise + outlier_term
    return {
        "y_rhodot": y_rhodot,
        "noise": noise,
        "outlier_mask": outlier_mask,
        "outlier_term": outlier_term,
        "realized_outlier_rate": float(np.mean(outlier_mask)),
    }


def sample_observation_subset(
    observation_pool: dict[str, Any],
    rng: np.random.Generator,
    sample_fraction: float,
) -> dict[str, Any]:
    observation_count = int(observation_pool["observation_count"])
    sample_fraction = min(max(float(sample_fraction), 0.0), 1.0)
    sample_count = int(round(sample_fraction * observation_count))
    sample_count = min(observation_count, max(len(USED_CONSTELLATIONS), sample_count))

    if sample_count >= observation_count:
        subset_pool = dict(observation_pool)
        subset_pool["observation_count"] = observation_count
        subset_pool["used_satellite_names"] = sorted({str(name) for name in observation_pool["satellite_name"].tolist()})
        subset_pool["sample_fraction"] = 1.0
        return subset_pool

    all_indices = np.arange(observation_count, dtype=int)
    constellation_all = np.asarray(observation_pool["constellation"], dtype=object)
    chosen_indices: np.ndarray | None = None
    for _ in range(20):
        trial_indices = np.sort(rng.choice(all_indices, size=sample_count, replace=False))
        if all(np.any(constellation_all[trial_indices] == name) for name in USED_CONSTELLATIONS):
            chosen_indices = trial_indices
            break
    if chosen_indices is None:
        chosen_indices = np.sort(rng.choice(all_indices, size=sample_count, replace=False))

    subset_pool = dict(observation_pool)
    slice_keys = (
        "constellation",
        "satellite_name",
        "pass_index",
        "pass_start_utc",
        "t_sec",
        "rs_ecef",
        "vs_ecef",
        "sigma_true",
        "rhodot_true",
    )
    for key in slice_keys:
        subset_pool[key] = np.asarray(observation_pool[key])[chosen_indices].copy()
    subset_pool["observation_count"] = int(chosen_indices.size)
    subset_pool["used_satellite_names"] = sorted({str(name) for name in subset_pool["satellite_name"].tolist()})
    subset_pool["sample_indices"] = chosen_indices.copy()
    subset_pool["sample_fraction"] = float(chosen_indices.size / max(observation_count, 1))
    return subset_pool


def sample_fixed_random_offset_ecef(
    receiver_ecef_m: np.ndarray,
    receiver_lla_deg_m: np.ndarray,
    offset_m: float,
    rng: np.random.Generator,
) -> tuple[np.ndarray, dict[str, float | np.ndarray]]:
    receiver_ecef_m = np.asarray(receiver_ecef_m, dtype=float).reshape(3)
    lat_deg = float(receiver_lla_deg_m[0])
    lon_deg = float(receiver_lla_deg_m[1])
    height_m = float(receiver_lla_deg_m[2])

    direction = np.asarray(rng.standard_normal(3), dtype=float)
    norm_dir = float(np.linalg.norm(direction))
    if not np.isfinite(norm_dir) or norm_dir <= EPS:
        direction = np.array([1.0, 0.0, 0.0], dtype=float)
        norm_dir = 1.0
    d_enu_m = float(offset_m) * direction / norm_dir
    x0_ecef_m = np.array(
        pm.enu2ecef(float(d_enu_m[0]), float(d_enu_m[1]), float(d_enu_m[2]), lat_deg, lon_deg, height_m, deg=True),
        dtype=float,
    )
    return x0_ecef_m, {
        "dE_m": float(d_enu_m[0]),
        "dN_m": float(d_enu_m[1]),
        "dU_m": float(d_enu_m[2]),
        "offset_3d_m": float(offset_m),
        "horizontal_offset_m": float(math.hypot(float(d_enu_m[0]), float(d_enu_m[1]))),
        "initial_position_ecef_m": x0_ecef_m,
    }


def evaluate_state_robust(
    state: np.ndarray,
    observation_pool: dict[str, Any],
    y_rhodot: np.ndarray,
    sigma2_map: dict[str, float],
    sigma_height_m: float,
    huber_k: float,
    robust_sigma2_map: dict[str, float] | None = None,
) -> dict[str, Any]:
    base = evaluate_state_wls(
        state=state,
        observation_pool=observation_pool,
        y_rhodot=y_rhodot,
        sigma2_map=sigma2_map,
        sigma_height_m=sigma_height_m,
    )
    if robust_sigma2_map is None:
        sigma_obs_robust = np.asarray(base["sigma_obs"], dtype=float)
    else:
        constellation = np.asarray(observation_pool["constellation"], dtype=object)
        sigma_obs_robust = np.where(
            constellation == "IRIDIUM",
            math.sqrt(max(float(robust_sigma2_map["IRIDIUM"]), EPS)),
            math.sqrt(max(float(robust_sigma2_map["ORBCOMM"]), EPS)),
        )
    standardized_obs = base["residual_obs"] / np.maximum(sigma_obs_robust, EPS)
    robust_obs = huber_weights(standardized_obs, huber_k)
    weights_obs = robust_obs / np.maximum(base["sigma_obs"] ** 2, EPS)
    weights_full = np.concatenate((weights_obs, np.array([base["weight_h"]], dtype=float)))
    cost = float(
        np.sum(
            np.where(
                np.abs(standardized_obs) <= huber_k,
                0.5 * standardized_obs**2,
                huber_k * np.abs(standardized_obs) - 0.5 * huber_k**2,
            )
        )
    )
    cost += 0.5 * float(base["weight_h"] * base["residual_h"] ** 2)
    return {
        **base,
        "robust_obs": robust_obs,
        "standardized_obs": standardized_obs,
        "sigma_obs_robust": sigma_obs_robust,
        "weights_obs": weights_obs,
        "weights_full": weights_full,
        "cost": cost,
    }


def solve_inner_robust_wls_with_clock(
    observation_pool: dict[str, Any],
    y_rhodot: np.ndarray,
    sigma2_map: dict[str, float],
    initial_pos_ecef: np.ndarray,
    sigma_height_m: float,
    huber_k: float,
    max_iter: int,
    tol_pos_m: float,
    tol_clock_drift_mps: float,
    robust_sigma2_map: dict[str, float] | None = None,
    lambda0: float = 1.0e-3,
) -> dict[str, Any]:
    state = np.concatenate((np.asarray(initial_pos_ecef, dtype=float).reshape(3), np.array([0.0], dtype=float)))
    lam = float(lambda0)
    converged = False
    accepted_iterations = 0
    start_time = time.perf_counter()

    for _iteration in range(1, max_iter + 1):
        current = evaluate_state_robust(
            state=state,
            observation_pool=observation_pool,
            y_rhodot=y_rhodot,
            sigma2_map=sigma2_map,
            sigma_height_m=sigma_height_m,
            huber_k=huber_k,
            robust_sigma2_map=robust_sigma2_map,
        )
        if not is_all_finite(current["design_full"], current["residual_full"], current["weights_full"], np.array([current["cost"]], dtype=float)):
            break
        with np.errstate(over="ignore", divide="ignore", invalid="ignore"):
            normal = current["design_full"].T @ (current["weights_full"][:, None] * current["design_full"])
            gradient = current["design_full"].T @ (current["weights_full"] * current["residual_full"])
        normal = 0.5 * (normal + normal.T)
        if not is_all_finite(normal, gradient):
            break
        damping = lam * np.maximum(np.abs(np.diag(normal)), 1.0)
        step = safe_solve(normal + np.diag(damping), gradient)
        if not is_all_finite(step):
            break

        trial_state = state + step
        trial = evaluate_state_robust(
            state=trial_state,
            observation_pool=observation_pool,
            y_rhodot=y_rhodot,
            sigma2_map=sigma2_map,
            sigma_height_m=sigma_height_m,
            huber_k=huber_k,
            robust_sigma2_map=robust_sigma2_map,
        )
        if not is_all_finite(trial["design_full"], trial["weights_full"], np.array([trial["cost"]], dtype=float)):
            lam = min(lam * 10.0, 1.0e12)
            continue

        if trial["cost"] < current["cost"]:
            state = trial_state
            lam = max(lam * 0.3, 1.0e-12)
            accepted_iterations += 1
            if np.linalg.norm(step[:3]) <= tol_pos_m and abs(float(step[3])) <= tol_clock_drift_mps:
                converged = True
                break
        else:
            lam = min(lam * 10.0, 1.0e12)

    final_eval = evaluate_state_robust(
        state=state,
        observation_pool=observation_pool,
        y_rhodot=y_rhodot,
        sigma2_map=sigma2_map,
        sigma_height_m=sigma_height_m,
        huber_k=huber_k,
        robust_sigma2_map=robust_sigma2_map,
    )
    runtime_sec = time.perf_counter() - start_time
    return {
        "state": np.asarray(state, dtype=float),
        "position_ecef_m": np.asarray(state[:3], dtype=float),
        "clock_drift_mps": float(state[3]),
        "converged": bool(converged),
        "iterations": int(accepted_iterations if accepted_iterations > 0 else max_iter),
        "runtime_sec": float(runtime_sec),
        **final_eval,
    }


def solve_robust_rhodot_wls(
    observation_pool: dict[str, Any],
    y_rhodot: np.ndarray,
    initial_pos_ecef: np.ndarray,
    sigma_height_m: float,
    huber_k: float,
    robust_scale_mps: float,
    inner_max_iter: int,
    tol_pos_m: float,
    tol_clock_drift_mps: float,
) -> dict[str, Any]:
    sigma2_map = {"IRIDIUM": 1.0, "ORBCOMM": 1.0}
    robust_sigma2_map = {
        "IRIDIUM": max(float(robust_scale_mps) ** 2, 1.0e-10),
        "ORBCOMM": max(float(robust_scale_mps) ** 2, 1.0e-10),
    }
    inner = solve_inner_robust_wls_with_clock(
        observation_pool=observation_pool,
        y_rhodot=y_rhodot,
        sigma2_map=sigma2_map,
        initial_pos_ecef=initial_pos_ecef,
        sigma_height_m=sigma_height_m,
        huber_k=huber_k,
        max_iter=inner_max_iter,
        tol_pos_m=tol_pos_m,
        tol_clock_drift_mps=tol_clock_drift_mps,
        robust_sigma2_map=robust_sigma2_map,
    )
    truth_ecef = np.asarray(observation_pool["receiver_ecef_m"], dtype=float)
    return {
        "method": METHOD_NAME,
        "converged": bool(inner["converged"]),
        "outer_iterations": 0,
        "iterations": int(inner["iterations"]),
        "runtime_sec": float(inner["runtime_sec"]),
        "clock_drift_hat_mps": float(inner["clock_drift_mps"]),
        "position_ecef_m": np.asarray(inner["position_ecef_m"], dtype=float),
        "residual_h": float(inner["residual_h"]),
        "robust_scale_mps": float(robust_scale_mps),
        "mean_robust_weight": float(np.mean(np.asarray(inner["robust_obs"], dtype=float))),
        "min_robust_weight": float(np.min(np.asarray(inner["robust_obs"], dtype=float))),
        **summarize_position_error(inner["position_ecef_m"], truth_ecef),
    }


def save_method_outputs(output_dir: Path, trials: list[dict[str, Any]]) -> None:
    json_rows: list[dict[str, Any]] = []
    for item in trials:
        row = {
            "trial_index": int(item["trial_index"]),
            "method": METHOD_NAME,
            "outlier_rate": float(item["outlier_rate"]),
            "realized_outlier_rate": float(item["realized_outlier_rate"]),
            "initial_offset_horizontal_m": float(item["initial_offset_horizontal_m"]),
            "initial_offset_e_m": float(item["initial_offset_e_m"]),
            "initial_offset_n_m": float(item["initial_offset_n_m"]),
            "initial_offset_u_m": float(item["initial_offset_u_m"]),
            "initial_offset_3d_m": float(item["initial_offset_3d_m"]),
            "sampled_observation_count": int(item["sampled_observation_count"]),
            "sampled_observation_fraction": float(item["sampled_observation_fraction"]),
            "converged": bool(item["converged"]),
            "outer_iterations": int(item["outer_iterations"]),
            "iterations": int(item["iterations"]),
            "runtime_sec": float(item["runtime_sec"]),
            "position_error_m": float(item["position_error_m"]),
            "horizontal_error_m": float(item["horizontal_error_m"]),
            "east_error_m": float(item["east_error_m"]),
            "north_error_m": float(item["north_error_m"]),
            "up_error_m": float(item["up_error_m"]),
            "height_residual_m": float(item["residual_h"]),
            "clock_drift_hat_mps": float(item["clock_drift_hat_mps"]),
            "robust_scale_mps": float(item["robust_scale_mps"]),
            "mean_robust_weight": float(item["mean_robust_weight"]),
            "min_robust_weight": float(item["min_robust_weight"]),
            "outlier_count": int(item["outlier_count"]),
        }
        json_rows.append(
            {
                **row,
                "position_ecef_m": np.asarray(item["position_ecef_m"], dtype=float),
            }
        )
    (output_dir / "trial_results.json").write_text(
        json.dumps(to_serializable(json_rows), indent=2, ensure_ascii=False),
        encoding="utf-8",
    )


def run_experiment(args: argparse.Namespace) -> None:
    output_dir = Path(args.output_dir).resolve()
    output_dir.mkdir(parents=True, exist_ok=True)

    observation_pool = build_observation_pool(
        data_dir=Path(args.data_dir),
        orbit_source=args.orbit_source,
        use_full_pass=bool(args.use_full_pass),
        start_sec=float(args.start_sec),
        duration_sec=float(args.duration_sec),
        measurement_step_sec=float(args.measurement_step_sec),
        sigma_iri_true=float(args.sigma_iri_true),
        sigma_orb_true=float(args.sigma_orb_true),
    )
    observation_meta = {
        "data_dir": str(Path(args.data_dir).resolve()),
        "orbit_source": args.orbit_source,
        "measurement_step_sec": float(args.measurement_step_sec),
        "observation_count_full": int(observation_pool["observation_count"]),
        "observation_sample_fraction": float(args.observation_sample_fraction),
        "used_constellations": list(USED_CONSTELLATIONS),
        "used_satellite_count": int(len(observation_pool["used_satellite_names"])),
        "used_satellite_names": list(observation_pool["used_satellite_names"]),
        "receiver_lla_deg_m": np.asarray(observation_pool["receiver_lla_deg_m"], dtype=float),
        "receiver_ecef_m": np.asarray(observation_pool["receiver_ecef_m"], dtype=float),
        "skipped_files": observation_pool["skipped_files"],
        "observation_type": "pseudorange_rate",
        "solver": METHOD_NAME,
    }
    (output_dir / "observation_pool_meta.json").write_text(
        json.dumps(to_serializable(observation_meta), indent=2, ensure_ascii=False),
        encoding="utf-8",
    )

    all_trial_rows: list[dict[str, Any]] = []
    summary_rows: list[dict[str, Any]] = []
    generated_figures: list[dict[str, Any]] = []
    init_sigma_default = 0.5 * (float(args.sigma_iri_true) + float(args.sigma_orb_true))
    robust_scale_mps = float(args.robust_scale_mps if args.robust_scale_mps is not None else init_sigma_default)

    for outlier_rate in [float(x) for x in args.outlier_rates]:
        rate_seed = int(args.seed + round(outlier_rate * 1.0e6))
        master_rng = np.random.default_rng(rate_seed)
        trials: list[dict[str, Any]] = []

        for trial_index in range(int(args.trial_count)):
            trial_seed = int(master_rng.integers(0, 2**32 - 1))
            meas_rng = np.random.default_rng(trial_seed)
            init_rng = np.random.default_rng(trial_seed ^ 0x5A5A5A5A)
            subset_rng = np.random.default_rng(trial_seed ^ 0x13579BDF)

            trial_observation_pool = sample_observation_subset(
                observation_pool=observation_pool,
                rng=subset_rng,
                sample_fraction=float(args.observation_sample_fraction),
            )
            sim = simulate_measurements_with_uniform_outliers(
                observation_pool=trial_observation_pool,
                rng=meas_rng,
                outlier_rate=outlier_rate,
                outlier_scale_min=float(args.outlier_scale_min),
                outlier_scale_max=float(args.outlier_scale_max),
                receiver_clock_drift_true_mps=float(args.receiver_clock_drift_true_mps),
            )
            initial_pos_ecef, initial_meta = sample_fixed_random_offset_ecef(
                trial_observation_pool["receiver_ecef_m"],
                trial_observation_pool["receiver_lla_deg_m"],
                offset_m=float(args.initial_offset_km) * 1.0e3,
                rng=init_rng,
            )
            result = solve_robust_rhodot_wls(
                observation_pool=trial_observation_pool,
                y_rhodot=np.asarray(sim["y_rhodot"], dtype=float),
                initial_pos_ecef=initial_pos_ecef,
                sigma_height_m=float(args.height_constraint_sigma_m),
                huber_k=float(args.huber_k),
                robust_scale_mps=robust_scale_mps,
                inner_max_iter=int(args.inner_max_iter),
                tol_pos_m=float(args.position_tol_m),
                tol_clock_drift_mps=float(args.clock_drift_tol_mps),
            )
            result["trial_index"] = int(trial_index)
            result["outlier_rate"] = float(outlier_rate)
            result["realized_outlier_rate"] = float(sim["realized_outlier_rate"])
            result["initial_offset_horizontal_m"] = float(initial_meta["horizontal_offset_m"])
            result["initial_offset_e_m"] = float(initial_meta["dE_m"])
            result["initial_offset_n_m"] = float(initial_meta["dN_m"])
            result["initial_offset_u_m"] = float(initial_meta["dU_m"])
            result["initial_offset_3d_m"] = float(initial_meta["offset_3d_m"])
            result["sampled_observation_count"] = int(trial_observation_pool["observation_count"])
            result["sampled_observation_fraction"] = float(trial_observation_pool["sample_fraction"])
            result["outlier_count"] = int(np.count_nonzero(np.asarray(sim["outlier_mask"], dtype=bool)))
            trials.append(result)

            if (trial_index + 1) % max(1, min(20, int(args.trial_count))) == 0 or trial_index == int(args.trial_count) - 1:
                print(f"[outlier={100.0 * outlier_rate:4.1f}%] trial {trial_index + 1:4d}/{int(args.trial_count)} completed")

        rate_tag = str(f"{100.0 * outlier_rate:04.1f}").replace(".", "p")
        rate_output_dir = output_dir / f"outlier_{rate_tag}pct"
        rate_output_dir.mkdir(parents=True, exist_ok=True)
        save_method_outputs(rate_output_dir, trials)

        stats = aggregate_method_stats(trials)
        stats["mean_robust_weight"] = float(np.mean(np.asarray([item["mean_robust_weight"] for item in trials], dtype=float)))
        stats["min_robust_weight"] = float(np.min(np.asarray([item["min_robust_weight"] for item in trials], dtype=float)))
        summary_row = {
            "method": METHOD_NAME,
            "outlier_rate": float(outlier_rate),
            "robust_scale_mps": float(robust_scale_mps),
            **stats,
        }
        summary_rows.append(summary_row)
        (rate_output_dir / "summary.json").write_text(
            json.dumps(to_serializable(summary_row), indent=2, ensure_ascii=False),
            encoding="utf-8",
        )

        for item in trials:
            all_trial_rows.append(
                {
                    "method": METHOD_NAME,
                    "trial_index": int(item["trial_index"]),
                    "outlier_rate": float(item["outlier_rate"]),
                    "realized_outlier_rate": float(item["realized_outlier_rate"]),
                    "initial_offset_horizontal_m": float(item["initial_offset_horizontal_m"]),
                    "initial_offset_e_m": float(item["initial_offset_e_m"]),
                    "initial_offset_n_m": float(item["initial_offset_n_m"]),
                    "initial_offset_u_m": float(item["initial_offset_u_m"]),
                    "initial_offset_3d_m": float(item["initial_offset_3d_m"]),
                    "sampled_observation_count": int(item["sampled_observation_count"]),
                    "sampled_observation_fraction": float(item["sampled_observation_fraction"]),
                    "converged": bool(item["converged"]),
                    "outer_iterations": int(item["outer_iterations"]),
                    "iterations": int(item["iterations"]),
                    "runtime_sec": float(item["runtime_sec"]),
                    "position_error_m": float(item["position_error_m"]),
                    "horizontal_error_m": float(item["horizontal_error_m"]),
                    "east_error_m": float(item["east_error_m"]),
                    "north_error_m": float(item["north_error_m"]),
                    "up_error_m": float(item["up_error_m"]),
                    "clock_drift_hat_mps": float(item["clock_drift_hat_mps"]),
                    "mean_robust_weight": float(item["mean_robust_weight"]),
                    "min_robust_weight": float(item["min_robust_weight"]),
                    "outlier_count": int(item["outlier_count"]),
                }
            )

    generated_figures.append({"figure": plot_combined_enu_scatter(all_trial_rows, output_dir)})
    generated_figures.append({"figure": plot_p90_vs_outlier_rate(summary_rows, output_dir)})
    generated_figures.append({"figure": plot_converged_rate_vs_outlier_rate(summary_rows, output_dir)})
    (output_dir / "summary_by_outlier_rate.json").write_text(
        json.dumps(to_serializable(summary_rows), indent=2, ensure_ascii=False),
        encoding="utf-8",
    )
    (output_dir / "all_trial_results.json").write_text(
        json.dumps(to_serializable(all_trial_rows), indent=2, ensure_ascii=False),
        encoding="utf-8",
    )
    summary = {
        "config": vars(args),
        "observation_pool": observation_meta,
        "method": METHOD_NAME,
        "outlier_rates": [float(x) for x in args.outlier_rates],
        "outlier_model": f"sign * U({args.outlier_scale_min} sigma, {args.outlier_scale_max} sigma)",
        "robust_scale_mps": float(robust_scale_mps),
        "summary_by_outlier_rate": summary_rows,
        "generated_figures": generated_figures,
    }
    (output_dir / "summary.json").write_text(
        json.dumps(to_serializable(summary), indent=2, ensure_ascii=False),
        encoding="utf-8",
    )
    print(f"Completed. Results saved to: {output_dir}")


def main() -> None:
    args = parse_args()
    run_experiment(args)


if __name__ == "__main__":
    main()
