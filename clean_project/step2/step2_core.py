from __future__ import annotations

import math
from pathlib import Path
from typing import Any

import numpy as np
import pymap3d as pm


USED_CONSTELLATIONS = ("IRIDIUM", "ORBCOMM")
EPS = np.finfo(float).eps


def classify_constellation(satellite_name: str) -> str:
    satellite_upper = str(satellite_name).upper()
    if "IRIDIUM" in satellite_upper:
        return "IRIDIUM"
    if "ORBCOMM" in satellite_upper:
        return "ORBCOMM"
    return "OTHER"


def normalize_orbit_series(array: np.ndarray, epoch_count: int, field_name: str) -> np.ndarray:
    array = np.asarray(array, dtype=float)
    if array.ndim != 2:
        raise ValueError(f"{field_name} must be 2D, got shape {array.shape}")
    if array.shape == (3, epoch_count):
        return array
    if array.shape == (epoch_count, 3):
        return array.T
    raise ValueError(f"{field_name} has incompatible shape {array.shape} for epoch_count={epoch_count}")


def load_step1_pass(pass_file: Path, orbit_source: str) -> dict[str, Any]:
    with np.load(pass_file, allow_pickle=False) as data:
        orbit_key = orbit_source.strip().upper()
        if orbit_key == "HPOP":
            pos_key = "hpop_ecef_pos_m"
            vel_key = "hpop_ecef_vel_mps"
        elif orbit_key == "SGP4":
            pos_key = "sgp4_ecef_pos_m"
            vel_key = "sgp4_ecef_vel_mps"
        else:
            raise ValueError(f"Unsupported orbit source: {orbit_source}")

        satellite_name = str(np.asarray(data["satellite_name"]).item())
        time_seconds = np.asarray(data["time_seconds"], dtype=float).reshape(-1)
        return {
            "satellite_name": satellite_name,
            "constellation_name": classify_constellation(satellite_name),
            "pass_index": int(np.asarray(data["pass_index"]).item()),
            "pass_start_utc": str(np.asarray(data["pass_start_utc"]).item()),
            "receiver_lla_deg_m": np.asarray(data["receiver_lla_deg_m"], dtype=float).reshape(3),
            "receiver_ecef_m": np.asarray(data["receiver_ecef_m"], dtype=float).reshape(3),
            "time_seconds": time_seconds,
            "rs_ecef": normalize_orbit_series(data[pos_key], time_seconds.size, pos_key),
            "vs_ecef": normalize_orbit_series(data[vel_key], time_seconds.size, vel_key),
        }


def slice_observation_window(
    time_seconds: np.ndarray,
    rs: np.ndarray,
    vs: np.ndarray,
    use_full_pass: bool,
    start_sec: float,
    duration_sec: float,
    measurement_step_sec: float,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    if use_full_pass:
        idx = np.arange(time_seconds.size)
    else:
        stop_sec = start_sec + duration_sec
        idx = np.where((time_seconds >= start_sec) & (time_seconds <= stop_sec))[0]
    if idx.size == 0:
        raise ValueError("No epochs remain after windowing.")

    if time_seconds.size > 1 and measurement_step_sec > 0.0:
        native_step = float(np.median(np.diff(time_seconds)))
        if native_step <= 0.0:
            raise ValueError("time_seconds must be strictly increasing.")
        stride = max(1, int(round(measurement_step_sec / native_step)))
        idx = idx[::stride]
    if idx.size == 0:
        raise ValueError("Measurement decimation removed all epochs.")

    t_sec = np.asarray(time_seconds[idx], dtype=float)
    t_sec -= t_sec[0]
    return t_sec, rs[:, idx], vs[:, idx]


def scan_pass_files(data_dir: Path) -> list[Path]:
    data_dir = Path(data_dir)
    if not data_dir.exists():
        raise FileNotFoundError(f"Data directory not found: {data_dir}")
    return sorted(path for path in data_dir.rglob("*.npz") if path.is_file())


def compute_rhodot_geometry(pos_ecef: np.ndarray, rs_ecef: np.ndarray, vs_ecef: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    pos_ecef = np.asarray(pos_ecef, dtype=float).reshape(1, 3)
    rs_ecef = np.asarray(rs_ecef, dtype=float).reshape(-1, 3)
    vs_ecef = np.asarray(vs_ecef, dtype=float).reshape(-1, 3)
    dr = pos_ecef - rs_ecef
    rho = np.linalg.norm(dr, axis=1)
    rho_safe = np.maximum(rho, np.finfo(float).tiny)
    rhodot = np.sum(-vs_ecef * dr, axis=1) / rho_safe
    jac = -vs_ecef / rho_safe[:, None] - dr * (rhodot / np.maximum(rho_safe**2, np.finfo(float).tiny))[:, None]
    return rhodot, jac


def build_observation_pool(
    data_dir: Path,
    orbit_source: str,
    use_full_pass: bool,
    start_sec: float,
    duration_sec: float,
    measurement_step_sec: float,
    sigma_iri_true: float,
    sigma_orb_true: float,
) -> dict[str, Any]:
    rows: list[dict[str, Any]] = []
    receiver_ecef_ref: np.ndarray | None = None
    receiver_lla_ref: np.ndarray | None = None
    skipped_files: list[dict[str, str]] = []

    for pass_file in scan_pass_files(data_dir):
        try:
            pass_data = load_step1_pass(pass_file, orbit_source=orbit_source)
            constellation = pass_data["constellation_name"]
            if constellation not in USED_CONSTELLATIONS:
                continue

            if receiver_ecef_ref is None:
                receiver_ecef_ref = np.asarray(pass_data["receiver_ecef_m"], dtype=float).reshape(3)
                receiver_lla_ref = np.asarray(pass_data["receiver_lla_deg_m"], dtype=float).reshape(3)
            elif np.linalg.norm(np.asarray(pass_data["receiver_ecef_m"], dtype=float) - receiver_ecef_ref) > 1.0e-3:
                raise ValueError("Receiver coordinates are inconsistent across files.")

            t_sec, rs_win, vs_win = slice_observation_window(
                pass_data["time_seconds"],
                pass_data["rs_ecef"],
                pass_data["vs_ecef"],
                use_full_pass=use_full_pass,
                start_sec=start_sec,
                duration_sec=duration_sec,
                measurement_step_sec=measurement_step_sec,
            )
            sigma_true = float(sigma_iri_true if constellation == "IRIDIUM" else sigma_orb_true)
            epoch_count = int(t_sec.size)
            rows.append(
                {
                    "constellation": np.full(epoch_count, constellation, dtype=object),
                    "satellite_name": np.full(epoch_count, pass_data["satellite_name"], dtype=object),
                    "pass_index": np.full(epoch_count, pass_data["pass_index"], dtype=int),
                    "pass_start_utc": np.full(epoch_count, pass_data["pass_start_utc"], dtype=object),
                    "t_sec": t_sec,
                    "rs_ecef": rs_win.T.copy(),
                    "vs_ecef": vs_win.T.copy(),
                    "sigma_true": np.full(epoch_count, sigma_true, dtype=float),
                }
            )
        except Exception as exc:
            skipped_files.append({"file": str(pass_file), "reason": str(exc)})

    if not rows or receiver_ecef_ref is None or receiver_lla_ref is None:
        raise ValueError("No usable IRIDIUM/ORBCOMM pass files were found.")

    constellation = np.concatenate([row["constellation"] for row in rows]).astype(object)
    if any(name not in set(constellation.tolist()) for name in USED_CONSTELLATIONS):
        raise ValueError("Both IRIDIUM and ORBCOMM observations are required.")

    pool = {
        "receiver_ecef_m": receiver_ecef_ref,
        "receiver_lla_deg_m": receiver_lla_ref,
        "constellation": constellation,
        "satellite_name": np.concatenate([row["satellite_name"] for row in rows]).astype(object),
        "pass_index": np.concatenate([row["pass_index"] for row in rows]).astype(int),
        "pass_start_utc": np.concatenate([row["pass_start_utc"] for row in rows]).astype(object),
        "t_sec": np.concatenate([row["t_sec"] for row in rows]).astype(float),
        "rs_ecef": np.vstack([row["rs_ecef"] for row in rows]).astype(float),
        "vs_ecef": np.vstack([row["vs_ecef"] for row in rows]).astype(float),
        "sigma_true": np.concatenate([row["sigma_true"] for row in rows]).astype(float),
        "skipped_files": skipped_files,
    }
    pool["rhodot_true"], _ = compute_rhodot_geometry(pool["receiver_ecef_m"], pool["rs_ecef"], pool["vs_ecef"])
    pool["observation_count"] = int(pool["rhodot_true"].size)
    pool["used_satellite_names"] = sorted({str(name) for name in pool["satellite_name"].tolist()})
    return pool


def ecef_to_enu_matrix(reference_ecef: np.ndarray) -> np.ndarray:
    lat_deg, lon_deg, _ = pm.ecef2geodetic(reference_ecef[0], reference_ecef[1], reference_ecef[2], deg=True)
    lat = math.radians(float(lat_deg))
    lon = math.radians(float(lon_deg))
    return np.array(
        [
            [-math.sin(lon), math.cos(lon), 0.0],
            [-math.sin(lat) * math.cos(lon), -math.sin(lat) * math.sin(lon), math.cos(lat)],
            [math.cos(lat) * math.cos(lon), math.cos(lat) * math.sin(lon), math.sin(lat)],
        ],
        dtype=float,
    )


def summarize_position_error(state: np.ndarray, truth_ecef: np.ndarray) -> dict[str, float]:
    dpos = np.asarray(state, dtype=float).reshape(3) - np.asarray(truth_ecef, dtype=float).reshape(3)
    enu = ecef_to_enu_matrix(truth_ecef) @ dpos
    east_m = float(enu[0])
    north_m = float(enu[1])
    up_m = float(enu[2])
    return {
        "position_error_m": float(np.linalg.norm(dpos)),
        "horizontal_error_m": float(math.hypot(east_m, north_m)),
        "east_error_m": east_m,
        "north_error_m": north_m,
        "up_error_m": up_m,
    }


def safe_solve(matrix: np.ndarray, rhs: np.ndarray) -> np.ndarray:
    matrix = np.asarray(matrix, dtype=float)
    rhs = np.asarray(rhs, dtype=float)
    matrix = 0.5 * (matrix + matrix.T)
    if np.linalg.cond(matrix) > 1.0e12:
        return np.linalg.pinv(matrix) @ rhs
    return np.linalg.solve(matrix, rhs)


def huber_weights(standardized_residual: np.ndarray, k: float) -> np.ndarray:
    u = np.abs(np.asarray(standardized_residual, dtype=float).reshape(-1))
    weights = np.ones_like(u)
    mask = u > max(float(k), EPS)
    weights[mask] = float(k) / u[mask]
    return weights


def height_constraint_residual_and_jacobian(pos_ecef: np.ndarray, target_height_m: float) -> tuple[float, np.ndarray]:
    pos_ecef = np.asarray(pos_ecef, dtype=float).reshape(3)
    _, _, height_m = pm.ecef2geodetic(pos_ecef[0], pos_ecef[1], pos_ecef[2], deg=True)
    up_row = ecef_to_enu_matrix(pos_ecef)[2, :]
    residual = float(target_height_m - height_m)
    jacobian = np.asarray(up_row, dtype=float).reshape(3)
    return residual, jacobian


def evaluate_state_wls(
    state: np.ndarray,
    observation_pool: dict[str, Any],
    y_rhodot: np.ndarray,
    sigma2_map: dict[str, float],
    sigma_height_m: float,
) -> dict[str, Any]:
    state = np.asarray(state, dtype=float).reshape(4)
    pos_ecef = state[:3]
    clock_drift_mps = float(state[3])
    constellation = np.asarray(observation_pool["constellation"], dtype=object)
    rs_ecef = np.asarray(observation_pool["rs_ecef"], dtype=float)
    vs_ecef = np.asarray(observation_pool["vs_ecef"], dtype=float)
    y_rhodot = np.asarray(y_rhodot, dtype=float).reshape(-1)
    target_height_m = float(observation_pool["receiver_lla_deg_m"][2])

    pred_rhodot, jac_obs = compute_rhodot_geometry(pos_ecef, rs_ecef, vs_ecef)
    residual_obs = y_rhodot - pred_rhodot - clock_drift_mps
    sigma_obs = np.where(
        constellation == "IRIDIUM",
        math.sqrt(max(float(sigma2_map["IRIDIUM"]), EPS)),
        math.sqrt(max(float(sigma2_map["ORBCOMM"]), EPS)),
    )
    weights_obs = 1.0 / np.maximum(sigma_obs**2, EPS)

    residual_h, jac_h = height_constraint_residual_and_jacobian(pos_ecef, target_height_m)
    weight_h = 1.0 / max(float(sigma_height_m) ** 2, EPS)

    obs_design = np.column_stack((jac_obs, np.ones(jac_obs.shape[0], dtype=float)))
    height_design = np.concatenate((jac_h.reshape(3), np.array([0.0], dtype=float))).reshape(1, 4)
    design_full = np.vstack((obs_design, height_design))
    residual_full = np.concatenate((residual_obs, np.array([residual_h], dtype=float)))
    weights_full = np.concatenate((weights_obs, np.array([weight_h], dtype=float)))
    cost = 0.5 * float(np.sum(weights_obs * residual_obs**2)) + 0.5 * float(weight_h * residual_h**2)

    return {
        "pred_rhodot": pred_rhodot,
        "jac_obs": jac_obs,
        "residual_obs": residual_obs,
        "sigma_obs": sigma_obs,
        "weights_obs": weights_obs,
        "residual_h": residual_h,
        "jac_h": jac_h,
        "weight_h": weight_h,
        "design_full": design_full,
        "residual_full": residual_full,
        "weights_full": weights_full,
        "cost": cost,
        "clock_drift_mps": clock_drift_mps,
    }


def is_all_finite(*arrays: np.ndarray) -> bool:
    return all(np.all(np.isfinite(np.asarray(array, dtype=float))) for array in arrays)


def aggregate_method_stats(trials: list[dict[str, Any]]) -> dict[str, float]:
    position_error = np.array([item["position_error_m"] for item in trials], dtype=float)
    horizontal_error = np.array([item["horizontal_error_m"] for item in trials], dtype=float)
    up_error = np.array([item["up_error_m"] for item in trials], dtype=float)
    runtime_sec = np.array([item["runtime_sec"] for item in trials], dtype=float)
    converged = np.array([item["converged"] for item in trials], dtype=bool)
    clock_drift_hat = np.array([item["clock_drift_hat_mps"] for item in trials], dtype=float)
    return {
        "rmse_position_m": float(np.sqrt(np.mean(position_error**2))),
        "rmse_horizontal_m": float(np.sqrt(np.mean(horizontal_error**2))),
        "rmse_vertical_m": float(np.sqrt(np.mean(up_error**2))),
        "mean_horizontal_error_m": float(np.mean(horizontal_error)),
        "median_horizontal_error_m": float(np.median(horizontal_error)),
        "p90_horizontal_error_m": float(np.quantile(horizontal_error, 0.90)),
        "p95_horizontal_error_m": float(np.quantile(horizontal_error, 0.95)),
        "converged_rate": float(np.mean(converged)),
        "mean_runtime_sec": float(np.mean(runtime_sec)),
        "mean_clock_drift_hat_mps": float(np.mean(clock_drift_hat)),
        "std_clock_drift_hat_mps": float(np.std(clock_drift_hat, ddof=0)),
    }


def to_serializable(value: Any) -> Any:
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, (np.floating,)):
        return float(value)
    if isinstance(value, (np.integer,)):
        return int(value)
    if isinstance(value, (np.bool_,)):
        return bool(value)
    if isinstance(value, dict):
        return {str(key): to_serializable(val) for key, val in value.items()}
    if isinstance(value, (list, tuple)):
        return [to_serializable(item) for item in value]
    return value
