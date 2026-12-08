import inspect
import math
import os
import shutil
from typing import Any, Dict, List, Optional, Tuple

import cv2
import numpy as np
from gymnasium import spaces

from xuance.environment.utils import RawEnvironment

DEFAULT_SUMO_SCENARIO = "2way-single-intersection"

BUILTIN_SUMO_SCENARIOS: Dict[str, Dict[str, Any]] = {
    "2way-single-intersection": {
        "net_file": "2way-single-intersection/single-intersection.net.xml",
        "route_file": "2way-single-intersection/single-intersection-vhvh.rou.xml",
        "begin_time": 0,
    },
    "single-intersection": {
        "net_file": "single-intersection/single-intersection.net.xml",
        "route_file": "single-intersection/single-intersection.rou.xml",
        "begin_time": 0,
    },
    "cologne1": {
        "net_file": "RESCO/cologne1/cologne1.net.xml",
        "route_file": "RESCO/cologne1/cologne1.rou.xml",
        "begin_time": 25200,
    },
    "ingolstadt1": {
        "net_file": "RESCO/ingolstadt1/ingolstadt1.net.xml",
        "route_file": "RESCO/ingolstadt1/ingolstadt1.rou.xml",
        "begin_time": 57600,
    },
}


def _ensure_sumo_home() -> Optional[str]:
    """Ensure ``SUMO_HOME`` is populated from env, ``eclipse-sumo``, or system ``sumo`` binary."""
    existing = os.environ.get("SUMO_HOME")
    if existing and os.path.isdir(existing):
        return existing

    try:
        import sumo as eclipse_sumo  # type: ignore

        wheel_home = getattr(eclipse_sumo, "SUMO_HOME", None)
        if wheel_home and os.path.isdir(wheel_home):
            os.environ["SUMO_HOME"] = wheel_home
            return wheel_home
    except Exception:
        pass

    sumo_bin = shutil.which("sumo")
    if sumo_bin:
        candidate = os.path.dirname(os.path.dirname(os.path.abspath(sumo_bin)))
        if os.path.isdir(os.path.join(candidate, "tools")) or os.path.isdir(os.path.join(candidate, "data")):
            os.environ["SUMO_HOME"] = candidate
            return candidate

    return None


_ensure_sumo_home()

try:
    import sumo_rl
    from sumo_rl import SumoEnvironment
except (ImportError, SystemExit, Exception) as err:
    sumo_rl = None
    SumoEnvironment = None
    _SUMO_IMPORT_ERROR: Optional[BaseException] = err
else:
    _SUMO_IMPORT_ERROR = None


def _require_sumo_rl():
    """Ensure ``sumo-rl`` and ``SUMO_HOME`` are available before creating SUMO environments."""
    global sumo_rl, SumoEnvironment, _SUMO_IMPORT_ERROR
    _ensure_sumo_home()
    if SumoEnvironment is None:
        try:
            import sumo_rl as _sumo_rl_mod
            from sumo_rl import SumoEnvironment as _SumoEnvCls

            sumo_rl = _sumo_rl_mod
            SumoEnvironment = _SumoEnvCls
            _SUMO_IMPORT_ERROR = None
        except (ImportError, SystemExit, Exception) as err:
            _SUMO_IMPORT_ERROR = err
            raise ImportError(
                "SUMO / sumo-rl is not available. Please install it via `pip install \"xuance[sumo]\"` "
                "or `pip install eclipse-sumo sumo-rl` (and ensure `SUMO_HOME` is configured)."
            ) from _SUMO_IMPORT_ERROR
    return SumoEnvironment


def _resolve_sumo_files(config: Any, validate_paths: bool = True) -> Tuple[str, str, Optional[int], str]:
    """Resolve ``(net_file, route_file, preset_begin_time, scenario_id)`` from config or presets."""
    extra_kwargs = dict(getattr(config, "sumo_kwargs", None) or {})
    net_file = getattr(config, "net_file", None) or extra_kwargs.get("net_file")
    route_file = getattr(config, "route_file", None) or extra_kwargs.get("route_file")

    if bool(net_file) != bool(route_file):
        raise ValueError("Both `net_file` and `route_file` must be provided together when specifying custom SUMO files.")

    if net_file and route_file:
        net_path = os.path.abspath(os.fspath(net_file)) if validate_paths else str(net_file)
        route_path = os.path.abspath(os.fspath(route_file)) if validate_paths else str(route_file)
        if validate_paths:
            if not os.path.isfile(net_path):
                raise FileNotFoundError(f"SUMO network file not found: '{net_path}'")
            if not os.path.isfile(route_path):
                raise FileNotFoundError(f"SUMO route file not found: '{route_path}'")
        base_name = os.path.basename(net_path)
        default_id = base_name[:-8] if base_name.endswith(".net.xml") else os.path.splitext(base_name)[0]
        scenario_id = str(getattr(config, "env_id", None) or default_id)
        return net_path, route_path, None, scenario_id

    scenario_id = str(getattr(config, "env_id", None) or getattr(config, "scenario", None) or DEFAULT_SUMO_SCENARIO)
    if scenario_id not in BUILTIN_SUMO_SCENARIOS:
        raise ValueError(
            f"Unknown SUMO scenario '{scenario_id}'. Available built-in presets: "
            f"{sorted(BUILTIN_SUMO_SCENARIOS.keys())}. Or specify explicit `net_file` and `route_file`."
        )

    preset = BUILTIN_SUMO_SCENARIOS[scenario_id]
    if sumo_rl is not None and getattr(sumo_rl, "__file__", None):
        nets_dir = os.path.join(os.path.dirname(os.path.abspath(sumo_rl.__file__)), "nets")
    else:
        nets_dir = "nets"

    net_path = os.path.join(nets_dir, preset["net_file"])
    route_path = os.path.join(nets_dir, preset["route_file"])
    if validate_paths:
        if not os.path.isfile(net_path):
            raise FileNotFoundError(f"Built-in SUMO network file not found: '{net_path}'")
        if not os.path.isfile(route_path):
            raise FileNotFoundError(f"Built-in SUMO route file not found: '{route_path}'")

    return net_path, route_path, preset.get("begin_time"), scenario_id


def _to_gymnasium_box(space: Any) -> spaces.Box:
    """Convert a Box-like observation space into a float32 ``gymnasium.spaces.Box``."""
    raw_shape = getattr(space, "shape", None)
    if raw_shape:
        flat_dim = int(np.prod(raw_shape))
        low = np.asarray(space.low, dtype=np.float32).reshape(flat_dim)
        high = np.asarray(space.high, dtype=np.float32).reshape(flat_dim)
        return spaces.Box(low=low, high=high, shape=(flat_dim,), dtype=np.float32)
    raise TypeError(f"Expected Box-like observation space for SUMO_Env, got {type(space).__name__}.")


def _to_gymnasium_discrete(space: Any) -> spaces.Discrete:
    """Convert a Discrete-like action space into ``gymnasium.spaces.Discrete``."""
    n = getattr(space, "n", None)
    if n is None:
        raise TypeError(f"Expected Discrete action space for single-agent SUMO_Env, got {type(space).__name__}.")
    start = int(getattr(space, "start", 0))
    return spaces.Discrete(int(n), start=start)


def _format_obs_vector(raw_obs: Any, target_dim: int) -> np.ndarray:
    """Convert a SUMO observation sequence into a contiguous float32 1-D array."""
    arr = np.asarray(raw_obs, dtype=np.float32).reshape(-1)
    if arr.shape[0] == target_dim:
        return arr.copy()
    if arr.shape[0] < target_dim:
        padded = np.zeros((target_dim,), dtype=np.float32)
        padded[: arr.shape[0]] = arr
        return padded
    return arr[:target_dim].copy()


def _create_sumo_env(config: Any) -> Tuple[Any, str]:
    """Instantiate a single-agent ``sumo_rl.SumoEnvironment`` from XuanCe config."""
    env_cls = _require_sumo_rl()
    is_stub = bool(getattr(env_cls, "_is_stub", False))
    net_file, route_file, preset_begin_time, scenario_id = _resolve_sumo_files(
        config, validate_paths=not is_stub
    )

    extra_kwargs = dict(getattr(config, "sumo_kwargs", None) or {})
    extra_kwargs.pop("net_file", None)
    extra_kwargs.pop("route_file", None)

    make_kwargs: Dict[str, Any] = dict(extra_kwargs)
    make_kwargs["single_agent"] = True
    # Render via XuanCe's headless dashboard instead of sumo-rl's SmartDisplay/Xvfb path.
    make_kwargs["render_mode"] = None

    use_gui = getattr(config, "use_gui", None)
    if use_gui is not None:
        make_kwargs["use_gui"] = bool(use_gui)
    else:
        make_kwargs.setdefault("use_gui", False)

    begin_time = getattr(config, "begin_time", None)
    if begin_time is not None:
        make_kwargs["begin_time"] = int(begin_time)
    elif "begin_time" not in make_kwargs and preset_begin_time is not None:
        make_kwargs["begin_time"] = int(preset_begin_time)
    else:
        make_kwargs.setdefault("begin_time", 0)

    for int_key, default_val in (
        ("num_seconds", 3600),
        ("delta_time", 5),
        ("yellow_time", 2),
        ("min_green", 5),
        ("max_green", 50),
    ):
        cfg_val = getattr(config, int_key, None)
        if cfg_val is not None:
            make_kwargs[int_key] = int(cfg_val)
        else:
            make_kwargs.setdefault(int_key, default_val)

    reward_fn = getattr(config, "reward_fn", None)
    if reward_fn is not None:
        make_kwargs["reward_fn"] = reward_fn
    else:
        make_kwargs.setdefault("reward_fn", "diff-waiting-time")

    sumo_warnings = getattr(config, "sumo_warnings", None)
    if sumo_warnings is not None:
        make_kwargs["sumo_warnings"] = bool(sumo_warnings)
    else:
        make_kwargs.setdefault("sumo_warnings", False)

    for opt_key in ("fixed_ts", "out_csv_name", "additional_sumo_cmd"):
        opt_val = getattr(config, opt_key, None)
        if opt_val is not None:
            make_kwargs[opt_key] = opt_val

    env_seed = getattr(config, "env_seed", None)
    if env_seed is not None and "sumo_seed" not in make_kwargs:
        make_kwargs["sumo_seed"] = int(env_seed)

    try:
        sig = inspect.signature(env_cls.__init__)
        has_var_kw = any(p.kind == inspect.Parameter.VAR_KEYWORD for p in sig.parameters.values())
        if not has_var_kw:
            allowed = set(sig.parameters.keys()) - {"self", "net_file", "route_file"}
            make_kwargs = {k: v for k, v in make_kwargs.items() if k in allowed}
    except (TypeError, ValueError):
        pass

    raw_env = env_cls(net_file=net_file, route_file=route_file, **make_kwargs)
    return raw_env, scenario_id


def _resolve_max_episode_steps(base_env: Any, config: Any) -> int:
    """Compute finite step horizon from simulation duration and ``delta_time``."""
    delta_time = max(1, int(getattr(base_env, "delta_time", getattr(config, "delta_time", 5)) or 5))
    sim_max_time = getattr(base_env, "sim_max_time", None)
    begin_time = int(getattr(base_env, "begin_time", getattr(config, "begin_time", 0)) or 0)

    if sim_max_time is not None and int(sim_max_time) > begin_time:
        duration = int(sim_max_time) - begin_time
    else:
        duration = int(getattr(config, "num_seconds", 3600) or 3600)

    raw_horizon = max(1, int(math.ceil(duration / float(delta_time))))
    cfg_max_steps = getattr(config, "max_episode_steps", None)
    if cfg_max_steps is not None:
        return max(1, min(raw_horizon, int(cfg_max_steps)))
    return raw_horizon


def _read_finite_float(info: Any, key: str) -> Optional[float]:
    """Safely extract a finite float metric from a SUMO info dict."""
    if not isinstance(info, dict) or key not in info:
        return None
    try:
        val = float(info[key])
    except (TypeError, ValueError):
        return None
    return val if np.isfinite(val) else None


def _extract_network_geometry(sumo_conn: Any, ts_ids: List[str]) -> Optional[Dict[str, Any]]:
    """Extract and cache static lane polylines, stop lines, and viewport bounds from TraCI."""
    if sumo_conn is None or not ts_ids:
        return None
    try:
        ts_id = ts_ids[0]
        links = sumo_conn.trafficlight.getControlledLinks(ts_id)
        stop_lines: List[Tuple[int, Tuple[float, float], Tuple[float, float]]] = []
        stop_pts: List[Tuple[float, float]] = []
        seen_in_lanes = set()

        for link_idx, group in enumerate(links):
            if not group:
                continue
            in_lane = group[0][0]
            shape = sumo_conn.lane.getShape(in_lane)
            if len(shape) >= 2:
                p_prev = (float(shape[-2][0]), float(shape[-2][1]))
                p_end = (float(shape[-1][0]), float(shape[-1][1]))
                stop_lines.append((link_idx, p_prev, p_end))
                if in_lane not in seen_in_lanes:
                    stop_pts.append(p_end)
                    seen_in_lanes.add(in_lane)

        if stop_pts:
            xs = [p[0] for p in stop_pts]
            ys = [p[1] for p in stop_pts]
            cx = 0.5 * (min(xs) + max(xs))
            cy = 0.5 * (min(ys) + max(ys))
            junction_r = 0.5 * max(max(xs) - min(xs), max(ys) - min(ys))
            half_span = max(85.0, min(160.0, junction_r + 75.0))
        else:
            cx, cy, half_span = 0.0, 0.0, 120.0

        lane_shapes: List[Tuple[List[Tuple[float, float]], bool]] = []
        for lid in sumo_conn.lane.getIDList():
            is_internal = lid.startswith(":")
            shape = sumo_conn.lane.getShape(lid)
            if len(shape) < 2:
                continue
            # Keep lanes near the active viewport to avoid rendering faraway city edges.
            if any(abs(float(px) - cx) <= half_span * 1.6 and abs(float(py) - cy) <= half_span * 1.6 for px, py in shape):
                lane_shapes.append(([(float(px), float(py)) for px, py in shape], is_internal))

        return {
            "cx": cx,
            "cy": cy,
            "half_span": half_span,
            "lane_shapes": lane_shapes,
            "stop_lines": stop_lines,
        }
    except Exception:
        return None


def _extract_live_scene(
    sumo_conn: Any, ts_ids: List[str], geom: Optional[Dict[str, Any]]
) -> Optional[Dict[str, Any]]:
    """Extract live vehicle positions/headings/speeds and traffic light state from TraCI."""
    if sumo_conn is None or geom is None or not ts_ids:
        return None
    try:
        ts_id = ts_ids[0]
        ryg_state = str(sumo_conn.trafficlight.getRedYellowGreenState(ts_id))
        cx, cy, half_span = geom["cx"], geom["cy"], geom["half_span"]
        vehicles: List[Tuple[float, float, float, float]] = []
        for vid in sumo_conn.vehicle.getIDList():
            vx, vy = sumo_conn.vehicle.getPosition(vid)
            if abs(float(vx) - cx) <= half_span * 1.15 and abs(float(vy) - cy) <= half_span * 1.15:
                angle = float(sumo_conn.vehicle.getAngle(vid))
                speed = float(sumo_conn.vehicle.getSpeed(vid))
                vehicles.append((float(vx), float(vy), angle, speed))
        return {
            "ryg_state": ryg_state,
            "vehicles": vehicles,
        }
    except Exception:
        return None


def _draw_topdown_intersection(
    frame: np.ndarray,
    px0: int,
    py0: int,
    pw: int,
    ph: int,
    geom: Dict[str, Any],
    scene: Dict[str, Any],
) -> None:
    """Draw a live top-down intersection view (RGB) inside the given panel bounds."""
    cx, cy, half_span = geom["cx"], geom["cy"], geom["half_span"]
    map_x0, map_y0 = px0 + 8, py0 + 34
    map_w, map_h = pw - 16, ph - 58
    scale = min(map_w, map_h) / max(1e-3, 2.0 * half_span)

    canvas = frame[map_y0 : map_y0 + map_h, map_x0 : map_x0 + map_w]
    canvas[:] = (19, 25, 39)
    local_mid_x = 0.5 * map_w
    local_mid_y = 0.5 * map_h

    def _w2local(wx: float, wy: float) -> Tuple[int, int]:
        px = int(round(local_mid_x + (wx - cx) * scale))
        py = int(round(local_mid_y - (wy - cy) * scale))
        return px, py

    lane_thick = max(4, int(round(3.4 * scale)))
    # Pass 1: asphalt base
    for shape, is_internal in geom["lane_shapes"]:
        pts = np.array([_w2local(x, y) for x, y in shape], dtype=np.int32)
        color = (42, 51, 70) if is_internal else (48, 58, 80)
        cv2.polylines(canvas, [pts], False, color, lane_thick, cv2.LINE_AA)
    # Pass 2: subtle lane centerlines on approach/exit lanes
    for shape, is_internal in geom["lane_shapes"]:
        if not is_internal:
            pts = np.array([_w2local(x, y) for x, y in shape], dtype=np.int32)
            cv2.polylines(canvas, [pts], False, (68, 80, 108), 1, cv2.LINE_AA)

    # Pass 3: traffic signal stop-line bars
    ryg = scene["ryg_state"]
    bar_half = max(2.0, 1.3 * scale)
    for link_idx, p_prev, p_end in geom["stop_lines"]:
        if link_idx >= len(ryg):
            continue
        ch = ryg[link_idx]
        if ch in ("G", "g"):
            sig_col = (74, 222, 128)
        elif ch in ("Y", "y"):
            sig_col = (250, 204, 21)
        else:
            sig_col = (248, 113, 113)
        ex, ey = _w2local(*p_end)
        px_prev, py_prev = _w2local(*p_prev)
        dx, dy = float(ex - px_prev), float(ey - py_prev)
        norm = math.hypot(dx, dy)
        if norm > 1e-3:
            nx, ny = -dy / norm, dx / norm
        else:
            nx, ny = 1.0, 0.0
        p1 = (int(round(ex - nx * bar_half)), int(round(ey - ny * bar_half)))
        p2 = (int(round(ex + nx * bar_half)), int(round(ey + ny * bar_half)))
        cv2.line(canvas, p1, p2, sig_col, max(2, lane_thick // 2), cv2.LINE_AA)

    # Pass 4: vehicles colored by speed (green=flowing, amber=slow, red=halted)
    veh_len = max(4.5, min(10.0, 4.6 * scale))
    veh_wid = max(2.4, min(5.2, 2.2 * scale))
    for vx, vy, angle_deg, speed in scene["vehicles"]:
        lx, ly = _w2local(vx, vy)
        rad = math.radians(angle_deg)
        fx, fy = math.sin(rad), -math.cos(rad)
        rx, ry = -fy, fx
        hl, hw = 0.5 * veh_len, 0.5 * veh_wid
        corners = np.array(
            [
                [lx + fx * hl + rx * hw, ly + fy * hl + ry * hw],
                [lx + fx * hl - rx * hw, ly + fy * hl - ry * hw],
                [lx - fx * hl - rx * hw, ly - fy * hl - ry * hw],
                [lx - fx * hl + rx * hw, ly - fy * hl + ry * hw],
            ],
            dtype=np.int32,
        )
        if speed < 0.1:
            v_col = (248, 113, 113)
        elif speed < 5.0:
            v_col = (250, 204, 21)
        else:
            v_col = (74, 222, 128)
        cv2.fillPoly(canvas, [corners], v_col, cv2.LINE_AA)

    cv2.rectangle(frame, (map_x0, map_y0), (map_x0 + map_w, map_y0 + map_h), (55, 70, 98), 1)
    # Compact legend along panel bottom
    legend_y = py0 + ph - 9
    for idx_leg, (lbl, col) in enumerate(
        (("Go", (74, 222, 128)), ("Slow", (250, 204, 21)), ("Stop", (248, 113, 113)))
    ):
        lx = px0 + 14 + idx_leg * 68
        cv2.circle(frame, (lx, legend_y - 3), 4, col, -1)
        cv2.putText(frame, lbl, (lx + 9, legend_y), cv2.FONT_HERSHEY_SIMPLEX, 0.36, (186, 204, 228), 1, cv2.LINE_AA)
    cv2.putText(
        frame,
        f"Veh: {len(scene['vehicles'])}",
        (px0 + pw - 74, legend_y),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.38,
        (148, 210, 255),
        1,
        cv2.LINE_AA,
    )


def _render_sumo_dashboard(
    episode_step: int,
    max_episode_steps: int,
    episode_reward: float,
    waiting_time_history: List[float],
    stopped_history: List[float],
    speed_history: List[float],
    last_action: Optional[int],
    num_phases: int,
    scenario_id: str,
    title: str = "XuanCe x SUMO (TSC)",
    geom: Optional[Dict[str, Any]] = None,
    scene: Optional[Dict[str, Any]] = None,
) -> np.ndarray:
    """Render a headless RGB dashboard with live top-down intersection view (when available) and KPIs."""
    height, width = 360, 640
    frame = np.full((height, width, 3), fill_value=(18, 24, 38), dtype=np.uint8)

    # Header bar
    cv2.rectangle(frame, (0, 0), (width, 46), (28, 37, 56), -1)
    cv2.putText(frame, title, (16, 29), cv2.FONT_HERSHEY_SIMPLEX, 0.62, (235, 242, 255), 2, cv2.LINE_AA)
    stats_txt = f"Step {episode_step}/{max_episode_steps}  |  Return {episode_reward:.2f}"
    cv2.putText(frame, stats_txt, (315, 29), cv2.FONT_HERSHEY_SIMPLEX, 0.48, (148, 210, 255), 1, cv2.LINE_AA)

    has_live_map = geom is not None and scene is not None

    # Left panel: Live top-down intersection map (or waiting-time trace for stubs)
    px0, py0, pw, ph = 20, 64, 356, 274
    cv2.rectangle(frame, (px0, py0), (px0 + pw, py0 + ph), (26, 33, 50), -1)
    cv2.rectangle(frame, (px0, py0), (px0 + pw, py0 + ph), (55, 70, 98), 1)
    left_title = "Live Intersection Simulation" if has_live_map else "System Total Waiting Time (s)"
    cv2.putText(frame, left_title, (px0 + 12, py0 + 22), cv2.FONT_HERSHEY_SIMPLEX, 0.48, (220, 230, 245), 1, cv2.LINE_AA)

    if has_live_map:
        _draw_topdown_intersection(frame, px0, py0, pw, ph, geom, scene)
    else:
        plot_x0, plot_y0 = px0 + 16, py0 + 42
        plot_w, plot_h = pw - 32, ph - 72
        vals = list(waiting_time_history)
        if vals:
            vmin = min(vals)
            vmax = max(vals)
            if vmax - vmin < 1e-3:
                vmin = max(0.0, vmin - 1.0)
                vmax = vmin + 2.0
            pad = 0.1 * (vmax - vmin)
            vmin = max(0.0, vmin - pad)
            vmax += pad

            def _to_pt(idx: int, total: int, val: float) -> Tuple[int, int]:
                denom_x = max(1, total - 1)
                x = plot_x0 + int(round((idx / denom_x) * plot_w))
                y_norm = (val - vmin) / max(1e-6, vmax - vmin)
                y = plot_y0 + plot_h - int(round(y_norm * plot_h))
                return x, y

            if len(vals) >= 2:
                pts = [_to_pt(i, len(vals), v) for i, v in enumerate(vals)]
                for i in range(len(pts) - 1):
                    cv2.line(frame, pts[i], pts[i + 1], (251, 146, 60), 2, cv2.LINE_AA)
            else:
                cv2.circle(frame, _to_pt(0, 2, vals[0]), 4, (251, 146, 60), -1)

            cv2.putText(
                frame,
                f"Mean: {float(np.mean(vals)):.1f}s  Now: {vals[-1]:.1f}s",
                (px0 + 14, py0 + ph - 12),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.42,
                (253, 186, 116),
                1,
                cv2.LINE_AA,
            )
        else:
            cv2.putText(
                frame,
                "Waiting for simulation step...",
                (px0 + 68, py0 + ph // 2),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.48,
                (140, 155, 180),
                1,
                cv2.LINE_AA,
            )

    # Right panel: Waiting-time sparkline (when live map is on left) + telemetry & signal phase
    rx0, ry0, rw, rh = 392, 64, 228, 274
    cv2.rectangle(frame, (rx0, ry0), (rx0 + rw, ry0 + rh), (26, 33, 50), -1)
    cv2.rectangle(frame, (rx0, ry0), (rx0 + rw, ry0 + rh), (55, 70, 98), 1)
    cv2.putText(frame, "Intersection Telemetry", (rx0 + 12, ry0 + 22), cv2.FONT_HERSHEY_SIMPLEX, 0.48, (220, 230, 245), 1, cv2.LINE_AA)

    if has_live_map:
        sx0, sy0, sw, sh = rx0 + 12, ry0 + 34, rw - 24, 72
        cv2.rectangle(frame, (sx0, sy0), (sx0 + sw, sy0 + sh), (19, 25, 39), -1)
        cv2.rectangle(frame, (sx0, sy0), (sx0 + sw, sy0 + sh), (45, 58, 84), 1)
        cv2.putText(frame, "Waiting Time (s)", (sx0 + 6, sy0 + 14), cv2.FONT_HERSHEY_SIMPLEX, 0.35, (170, 186, 212), 1, cv2.LINE_AA)
        vals = list(waiting_time_history)
        if vals:
            vmin = max(0.0, min(vals) * 0.9)
            vmax = max(vals) * 1.1 if max(vals) > 1e-3 else vmin + 2.0
            px_in, py_in = sx0 + 6, sy0 + 20
            pw_in, ph_in = sw - 12, sh - 26
            if len(vals) >= 2:
                pts = [
                    (
                        px_in + int(round((i / (len(vals) - 1)) * pw_in)),
                        py_in + ph_in - int(round(((v - vmin) / max(1e-6, vmax - vmin)) * ph_in)),
                    )
                    for i, v in enumerate(vals)
                ]
                for i in range(len(pts) - 1):
                    cv2.line(frame, pts[i], pts[i + 1], (251, 146, 60), 2, cv2.LINE_AA)
            cv2.putText(
                frame,
                f"{vals[-1]:.0f}s",
                (sx0 + sw - 40, sy0 + 14),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.35,
                (253, 186, 116),
                1,
                cv2.LINE_AA,
            )
        text_start_y = ry0 + 130
        line_gap = 23
    else:
        text_start_y = ry0 + 58
        line_gap = 28

    sc_label = scenario_id if len(scenario_id) <= 21 else scenario_id[:18] + "..."
    curr_stopped = f"{int(round(stopped_history[-1]))}" if stopped_history else "-"
    curr_speed = f"{speed_history[-1]:.2f} m/s" if speed_history else "-"
    mean_speed = f"{float(np.mean(speed_history)):.2f} m/s" if speed_history else "-"
    phase_str = f"Phase {last_action}/{max(1, num_phases)}" if last_action is not None else "Phase -"

    lines = [
        f"Map: {sc_label}",
        f"Stopped Veh: {curr_stopped}",
        f"Mean Speed: {curr_speed}",
        f"Ep Avg Speed: {mean_speed}",
        f"Control: {phase_str}",
    ]
    for idx_l, text in enumerate(lines):
        cv2.putText(
            frame,
            text,
            (rx0 + 12, text_start_y + idx_l * line_gap),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.40,
            (186, 214, 245),
            1,
            cv2.LINE_AA,
        )

    # Phase indicator lights at bottom right
    n_lights = min(max(1, num_phases), 8)
    light_y = ry0 + rh - 20
    for p_idx in range(n_lights):
        cx_l = rx0 + 22 + p_idx * 24
        is_active = last_action is not None and p_idx == int(last_action)
        color = (74, 222, 128) if is_active else (55, 68, 92)
        cv2.circle(frame, (cx_l, light_y), 6, color, -1)

    return frame


class SUMO_Env(RawEnvironment):
    """Single-agent Gymnasium wrapper for SUMO traffic signal control via ``sumo-rl``."""

    def __init__(self, config: Any):
        super().__init__()
        self.env, self.env_id = _create_sumo_env(config)
        self.render_mode = getattr(config, "render_mode", "rgb_array")
        self.evaluate_on_done = bool(getattr(config, "evaluate_on_done", False))
        self._initial_seed = getattr(config, "env_seed", None)

        self.observation_space = _to_gymnasium_box(self.env.observation_space)
        self.action_space = _to_gymnasium_discrete(self.env.action_space)
        self._obs_dim = int(self.observation_space.shape[0])
        self.max_episode_steps = _resolve_max_episode_steps(self.env, config)

        self._episode_step = 0
        self._episode_reward = 0.0
        self._last_action: Optional[int] = None
        self._waiting_time_history: List[float] = []
        self._stopped_history: List[float] = []
        self._speed_history: List[float] = []
        self._geom_cache: Optional[Dict[str, Any]] = None
        self._closed = False

    def _record_info_metrics(self, info: Any) -> None:
        wt = _read_finite_float(info, "system_total_waiting_time")
        if wt is None:
            wt = _read_finite_float(info, "system_mean_waiting_time")
        if wt is not None:
            self._waiting_time_history.append(wt)

        stopped = _read_finite_float(info, "system_total_stopped")
        if stopped is not None:
            self._stopped_history.append(stopped)

        speed = _read_finite_float(info, "system_mean_speed")
        if speed is not None:
            self._speed_history.append(speed)

    def evaluate_kpis(self) -> Dict[str, float]:
        """Compute episode-level traffic control KPIs for the current episode."""
        kpis: Dict[str, float] = {
            "total_reward": float(self._episode_reward),
            "episode_steps": float(self._episode_step),
        }
        if self._waiting_time_history:
            kpis["mean_waiting_time"] = float(np.mean(self._waiting_time_history))
            kpis["max_waiting_time"] = float(np.max(self._waiting_time_history))
        if self._stopped_history:
            kpis["mean_stopped_vehicles"] = float(np.mean(self._stopped_history))
        if self._speed_history:
            kpis["mean_speed"] = float(np.mean(self._speed_history))
        return kpis

    def reset(self, **kwargs):
        """Reset the single-agent SUMO environment."""
        reset_kwargs = dict(kwargs)
        if "seed" not in reset_kwargs and self._initial_seed is not None:
            reset_kwargs["seed"] = int(self._initial_seed)
            self._initial_seed = None

        try:
            reset_out = self.env.reset(**reset_kwargs)
        except TypeError:
            reset_out = self.env.reset()

        if isinstance(reset_out, tuple) and len(reset_out) == 2:
            raw_obs, raw_info = reset_out
        else:
            raw_obs, raw_info = reset_out, {}

        obs_vec = _format_obs_vector(raw_obs, self._obs_dim)
        self._episode_step = 0
        self._episode_reward = 0.0
        self._last_action = None
        self._waiting_time_history = []
        self._stopped_history = []
        self._speed_history = []
        self._record_info_metrics(raw_info)

        info = dict(raw_info) if isinstance(raw_info, dict) else {}
        return obs_vec, info

    def step(self, action):
        """Execute a discrete traffic signal phase action and advance one ``delta_time`` step."""
        act_int = int(np.asarray(action).item())
        raw_obs, raw_rew, raw_term, raw_trunc, raw_info = self.env.step(act_int)

        obs_vec = _format_obs_vector(raw_obs, self._obs_dim)
        reward = float(raw_rew)

        self._episode_step += 1
        self._episode_reward += reward
        self._last_action = act_int
        self._record_info_metrics(raw_info)

        terminated = bool(raw_term)
        truncated = bool(raw_trunc or (not terminated and self._episode_step >= self.max_episode_steps))
        info = dict(raw_info) if isinstance(raw_info, dict) else {}
        if (terminated or truncated) and self.evaluate_on_done:
            info["kpis"] = self.evaluate_kpis()

        return obs_vec, reward, terminated, truncated, info

    def render(self, *args, **kwargs):
        """Render a headless RGB dashboard frame with live intersection map (if active) and KPIs."""
        sumo_conn = getattr(self.env, "sumo", None)
        ts_ids = list(getattr(self.env, "ts_ids", []) or [])
        if self._geom_cache is None and sumo_conn is not None and ts_ids:
            self._geom_cache = _extract_network_geometry(sumo_conn, ts_ids)
        scene = _extract_live_scene(sumo_conn, ts_ids, self._geom_cache)
        return _render_sumo_dashboard(
            episode_step=self._episode_step,
            max_episode_steps=self.max_episode_steps,
            episode_reward=self._episode_reward,
            waiting_time_history=self._waiting_time_history,
            stopped_history=self._stopped_history,
            speed_history=self._speed_history,
            last_action=self._last_action,
            num_phases=int(self.action_space.n),
            scenario_id=self.env_id,
            geom=self._geom_cache,
            scene=scene,
        )

    def close(self):
        """Close the SUMO / TraCI simulation idempotently."""
        if self._closed:
            return
        self._closed = True
        if self.env is not None:
            try:
                self.env.close()
            except Exception:
                pass
