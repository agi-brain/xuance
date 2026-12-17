import argparse
import json
import os
import subprocess
import sys
import time
from collections import deque

if sys.stdout is None:
    sys.stdout = open(os.devnull, "w", encoding="utf-8")
if sys.stderr is None:
    sys.stderr = sys.stdout
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import imageio
import numpy as np
import torch
from PIL import Image, ImageDraw, ImageFont

_REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)

from xuance import get_runner
from xuance.common import BaseCallback, get_arguments
from xuance.environment import make_envs
from xuance.torch.agents import PPO_Agent


STAGE_SPECS = (
    ("stage0_untrained", "STAGE 1 · UNTRAINED (0%)", (148, 163, 184)),
    ("stage1_early", "STAGE 2 · EARLY GAIT (15%)", (251, 191, 36)),
    ("stage2_mid", "STAGE 3 · RUNNING (50%)", (56, 189, 248)),
    ("stage3_final", "STAGE 4 · PUSH RECOVERY (100%)", (52, 211, 153)),
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="XuanCe PPO x Genesis: Unitree G1 Dynamic Running & Impact Recovery Demo"
    )
    parser.add_argument(
        "--mode",
        type=str,
        default="all",
        choices=("train", "evolution-video", "viewer", "all"),
        help="Execution mode (default: all).",
    )
    parser.add_argument(
        "--output-dir",
        type=str,
        default=os.path.join(os.getcwd(), "runs", "g1_run_push"),
        help="Directory to store milestone checkpoints, metrics, and rendered videos.",
    )
    parser.add_argument(
        "--running-steps",
        type=int,
        default=16000000,
        help="Total environment steps for PPO training.",
    )
    parser.add_argument("--parallels", type=int, default=512, help="Number of parallel Genesis envs.")
    parser.add_argument("--seed", type=int, default=42, help="Random seed.")
    parser.add_argument(
        "--device",
        type=str,
        default="cuda:0" if torch.cuda.is_available() else "cpu",
        help="Training/inference device.",
    )
    parser.add_argument("--eval-cmd-vx", type=float, default=1.4, help="Target running speed (m/s) in demo.")
    parser.add_argument("--eval-steps", type=int, default=340, help="Steps per stage in evolution video (50 Hz).")
    parser.add_argument("--demo-impulse", type=float, default=0.35, help="Projectile horizontal impulse (m/s).")
    parser.add_argument(
        "--projectile-steps",
        type=int,
        nargs="+",
        default=[85, 175, 260],
        help="Rollout steps at which crimson spheres launch toward Unitree G1.",
    )
    return parser.parse_args()


def _write_mp4(path: str, frames: List[np.ndarray], fps: int = 50) -> None:
    """Encode RGB frames to an H.264 MP4 in-process via PyAV (avoids Windows ffmpeg handle issues)."""
    if not frames:
        return
    try:
        import av

        h, w = frames[0].shape[:2]
        container = av.open(path, mode="w")
        stream = container.add_stream("libx264", rate=fps)
        stream.width = w
        stream.height = h
        stream.pix_fmt = "yuv420p"
        stream.options = {"crf": "18", "preset": "fast"}
        for fr in frames:
            vframe = av.VideoFrame.from_ndarray(fr, format="rgb24")
            for packet in stream.encode(vframe):
                container.mux(packet)
        for packet in stream.encode():
            container.mux(packet)
        container.close()
    except ImportError:
        with imageio.get_writer(path, fps=fps, macro_block_size=1) as writer:
            for fr in frames:
                writer.append_data(fr)


def _format_duration(seconds: float) -> str:
    seconds = max(0, int(round(seconds)))
    m, s = divmod(seconds, 60)
    h, m = divmod(m, 60)
    if h > 0:
        return f"{h}h{m:02d}m{s:02d}s"
    return f"{m:02d}m{s:02d}s"


def _load_font(size: int, bold: bool = False) -> ImageFont.ImageFont:
    candidates = []
    if bold:
        candidates.extend([
            r"C:\Windows\Fonts\segoeuib.ttf",
            r"C:\Windows\Fonts\arialbd.ttf",
            "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
        ])
    else:
        candidates.extend([
            r"C:\Windows\Fonts\segoeui.ttf",
            r"C:\Windows\Fonts\arial.ttf",
            "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
        ])
    for path in candidates:
        if os.path.isfile(path):
            try:
                return ImageFont.truetype(path, size=size)
            except OSError:
                pass
    return ImageFont.load_default()


class _TelemetryCallback(BaseCallback):
    """Logs training throughput, smoothed ETA, and rolling episode return/length."""

    def __init__(self, total_steps: int, horizon_size: int, n_envs: int, agent: Optional[PPO_Agent] = None):
        super().__init__()
        self.total_steps = max(1, int(total_steps))
        self.horizon_size = int(horizon_size)
        self.n_envs = int(n_envs)
        self.agent = agent
        self.start_time = time.perf_counter()
        self.last_log_time = self.start_time
        self.last_log_step = 0
        self.ep_scores = deque(maxlen=256)
        self.ep_lens = deque(maxlen=256)
        self.history: List[Dict[str, Any]] = []
        self.best_score: float = -float("inf")
        self.best_payload: Optional[Dict[str, Any]] = None

    def on_train_episode_info(self, infos=None, env_id=0, **kwargs):
        if infos is not None and env_id < len(infos):
            self.ep_scores.append(float(infos[env_id].get("episode_score", 0.0)))
            self.ep_lens.append(int(infos[env_id].get("episode_step", 0)))

    def on_train_epochs_end(self, current_step, update_info=None, **kwargs):
        now = time.perf_counter()
        elapsed = now - self.start_time
        done_steps = int(current_step) + self.n_envs
        dt_window = max(now - self.last_log_time, 1e-6)
        fps_window = (done_steps - self.last_log_step) / dt_window
        overall_fps = done_steps / max(elapsed, 1e-6)
        eta_sec = max(0.0, (self.total_steps - done_steps) / max(overall_fps, 1e-6))

        mean_score = float(np.mean(self.ep_scores)) if self.ep_scores else 0.0
        mean_len = float(np.mean(self.ep_lens)) if self.ep_lens else 0.0
        pct = min(100.0, 100.0 * done_steps / self.total_steps)
        rec = {
            "step": done_steps,
            "elapsed_sec": round(elapsed, 2),
            "fps": round(fps_window, 1),
            "mean_ep_len": round(mean_len, 2),
            "mean_ep_score": round(mean_score, 3),
        }
        self.history.append(rec)
        if self.agent is not None and done_steps >= 0.60 * self.total_steps and mean_score > self.best_score:
            self.best_score = mean_score
            self.best_payload = _build_milestone_payload(self.agent, "Best (>60%)", self)
        print(
            f"[Train] {done_steps:>9,}/{self.total_steps:,} ({pct:5.1f}%) | "
            f"FPS={fps_window:7.0f} | EpLen={mean_len:6.1f} | EpScore={mean_score:7.2f} | "
            f"Elapsed={_format_duration(elapsed)} | ETA={_format_duration(eta_sec)}",
            flush=True,
        )
        self.last_log_time = now
        self.last_log_step = done_steps


def _build_milestone_payload(agent: PPO_Agent, stage_label: str, cb: _TelemetryCallback) -> Dict[str, Any]:
    obs_rms_state = None
    if agent.use_obsnorm and agent.obs_rms is not None:
        obs_rms_state = {
            "count": agent.obs_rms.count.detach().cpu().clone()
            if isinstance(agent.obs_rms.count, torch.Tensor)
            else agent.obs_rms.count,
            "mean": agent.obs_rms.mean.detach().cpu().clone()
            if isinstance(agent.obs_rms.mean, torch.Tensor)
            else agent.obs_rms.mean,
            "var": agent.obs_rms.var.detach().cpu().clone()
            if isinstance(agent.obs_rms.var, torch.Tensor)
            else agent.obs_rms.var,
        }
    mean_score = float(np.mean(cb.ep_scores)) if cb.ep_scores else 0.0
    mean_len = float(np.mean(cb.ep_lens)) if cb.ep_lens else 0.0
    return {
        "model": {k: v.detach().cpu().clone() for k, v in agent.model.state_dict().items()},
        "obs_rms": obs_rms_state,
        "step": int(agent.current_step),
        "stage_label": stage_label,
        "mean_ep_score": mean_score,
        "mean_ep_len": mean_len,
    }


def _save_milestone(agent: PPO_Agent, path: str, stage_label: str, cb: _TelemetryCallback) -> None:
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    payload = _build_milestone_payload(agent, stage_label, cb)
    torch.save(payload, path)
    print(f"[Milestone] Saved '{stage_label}' at step {agent.current_step:,} -> {path}", flush=True)


def _load_milestone(agent: PPO_Agent, path: str) -> Dict[str, Any]:
    ckpt = torch.load(path, map_location=agent.device, weights_only=False)
    agent.model.load_state_dict(ckpt["model"])
    agent.model.eval()
    obs_rms_state = ckpt.get("obs_rms")
    if agent.use_obsnorm and obs_rms_state is not None and agent.obs_rms is not None:
        for attr in ("count", "mean", "var"):
            val = obs_rms_state[attr]
            if agent.is_tensor_memory:
                setattr(agent.obs_rms, attr, torch.as_tensor(val, dtype=torch.float32, device=agent.device))
            else:
                setattr(agent.obs_rms, attr, np.asarray(val, dtype=np.float32))
    return ckpt


def run_train(args: argparse.Namespace) -> None:
    out_dir = os.path.abspath(args.output_dir)
    ckpt_dir = os.path.join(out_dir, "checkpoints")
    os.makedirs(ckpt_dir, exist_ok=True)

    overrides = argparse.Namespace(
        device=args.device,
        parallels=args.parallels,
        running_steps=args.running_steps,
        seed=args.seed,
        env_seed=args.seed,
        render=False,
        log_dir=os.path.join(out_dir, "tb_logs"),
        model_dir=os.path.join(out_dir, "models"),
    )
    runner = get_runner(
        algo="ppo",
        env="genesis_humanoid",
        env_id="UnitreeG1-RunPush-v0",
        parser_args=overrides,
    )
    agent: PPO_Agent = runner.agent
    horizon = int(agent.horizon_size)
    n_envs = int(agent.n_envs)
    total_rollouts = max(3, int(round(args.running_steps / (n_envs * horizon))) * horizon)

    cb = _TelemetryCallback(total_steps=total_rollouts * n_envs, horizon_size=horizon, n_envs=n_envs, agent=agent)
    agent.callback = cb

    # Align stage boundaries cleanly to horizon_size so updates finalize cleanly
    s1_steps = max(horizon, int(round(0.15 * total_rollouts / horizon)) * horizon)
    s2_steps = max(horizon, int(round(0.35 * total_rollouts / horizon)) * horizon)
    s3_steps = max(horizon, total_rollouts - s1_steps - s2_steps)

    try:
        _save_milestone(agent, os.path.join(ckpt_dir, "stage0_untrained.pt"), "0% (Untrained)", cb)
        agent.train(train_steps=s1_steps)
        _save_milestone(agent, os.path.join(ckpt_dir, "stage1_early.pt"), "15% (Early)", cb)
        agent.train(train_steps=s2_steps)
        _save_milestone(agent, os.path.join(ckpt_dir, "stage2_mid.pt"), "50% (Mid)", cb)
        agent.train(train_steps=s3_steps)
        _save_milestone(agent, os.path.join(ckpt_dir, "stage3_final.pt"), "100% (Final)", cb)
        if cb.best_payload is not None:
            best_path = os.path.join(ckpt_dir, "stage_best.pt")
            torch.save(cb.best_payload, best_path)
            print(f"[Milestone] Saved best (>60%) score={cb.best_score:.2f} -> {best_path}", flush=True)

        metrics_path = os.path.join(out_dir, "training_metrics.json")
        with open(metrics_path, "w", encoding="utf-8") as f:
            json.dump({"config": {"parallels": n_envs, "running_steps": args.running_steps}, "history": cb.history}, f, indent=2)
        print(f"[Train] Complete! Metrics saved to {metrics_path}", flush=True)
    finally:
        runner.envs.close()
        agent.finish()


def _annotate_tile(
    frame_rgb: np.ndarray,
    title: str,
    accent: Tuple[int, int, int],
    telemetry: Dict[str, Any],
    step_idx: int,
    steps_done_before_fall: Optional[int],
    font_title: ImageFont.ImageFont,
    font_body: ImageFont.ImageFont,
    font_small: ImageFont.ImageFont,
) -> np.ndarray:
    img = Image.fromarray(frame_rgb).convert("RGBA")
    w, h = img.size
    overlay = Image.new("RGBA", (w, h), (0, 0, 0, 0))
    draw = ImageDraw.Draw(overlay)

    # Top translucent bar
    draw.rectangle([(0, 0), (w, 34)], fill=(10, 15, 28, 200))
    draw.rectangle([(0, 0), (5, 34)], fill=(*accent, 255))
    draw.text((14, 7), title, fill=(241, 245, 249, 255), font=font_title)

    # Status pill
    fell = steps_done_before_fall is not None
    if fell:
        pill_text = f"FALLEN @ {steps_done_before_fall * 0.02:.1f}s"
        pill_col = (220, 38, 38, 235)
    elif telemetry.get("impact_active"):
        pill_text = "IMPACT RECOVERY!"
        pill_col = (245, 158, 11, 245)
    else:
        pill_text = "SPRINTING" if telemetry.get("vx", 0.0) > 0.6 else "BALANCING"
        pill_col = (16, 185, 129, 225)

    bbox = draw.textbbox((0, 0), pill_text, font=font_small)
    pw = (bbox[2] - bbox[0]) + 18
    draw.rounded_rectangle([(w - pw - 10, 6), (w - 10, 28)], radius=6, fill=pill_col)
    draw.text((w - pw - 1, 9), pill_text, fill=(255, 255, 255, 255), font=font_small)

    # Bottom HUD strip
    draw.rectangle([(0, h - 40), (w, h)], fill=(10, 15, 28, 195))
    vx = telemetry.get("vx", 0.0)
    cmd_vx = max(telemetry.get("cmd_vx", 1.4), 1e-4)
    hz = telemetry.get("height", 0.0)
    hits = telemetry.get("impact_count", 0)
    hud_left = f"vx: {vx:4.2f} / {cmd_vx:4.2f} m/s   |   Z: {hz:4.2f} m   |   Hits: {hits}"
    draw.text((12, h - 29), hud_left, fill=(226, 232, 240, 255), font=font_body)

    # Speed tracking mini bar on bottom right
    bar_w, bar_h = 120, 10
    bx0, by0 = w - bar_w - 14, h - 24
    draw.rounded_rectangle([(bx0, by0), (bx0 + bar_w, by0 + bar_h)], radius=4, fill=(51, 65, 85, 220))
    fill_frac = max(0.0, min(1.2, vx / cmd_vx)) / 1.2
    fill_w = max(2, int(bar_w * fill_frac))
    bar_col = (52, 211, 153, 255) if not fell else (239, 68, 68, 255)
    draw.rounded_rectangle([(bx0, by0), (bx0 + fill_w, by0 + bar_h)], radius=4, fill=bar_col)

    if fell:
        draw.rectangle([(0, 34), (w, h - 40)], fill=(120, 15, 20, 55))

    return np.array(Image.alpha_composite(img, overlay).convert("RGB"), dtype=np.uint8)


def _rollout_stage(
    env: Any,
    agent: PPO_Agent,
    ckpt_path: str,
    stage_title: str,
    accent: Tuple[int, int, int],
    eval_steps: int,
    projectile_steps: List[int],
    demo_impulse: float,
    font_title: ImageFont.ImageFont,
    font_body: ImageFont.ImageFont,
    font_small: ImageFont.ImageFont,
) -> Tuple[List[np.ndarray], Dict[str, Any]]:
    ckpt = _load_milestone(agent, ckpt_path)
    step_m = ckpt.get("step", 0) / 1e6
    header_title = f"{stage_title} ({step_m:.1f}M steps)"

    obs, _ = env.reset()
    frames: List[np.ndarray] = []
    fall_step: Optional[int] = None
    post_fall_settle = 0
    frozen_frame: Optional[np.ndarray] = None
    vx_samples: List[float] = []
    proj_set = set(int(s) for s in projectile_steps)
    prev_impact_active = False
    hits_survived = 0

    for t in range(eval_steps):
        if frozen_frame is not None:
            frames.append(frozen_frame)
            continue

        if t in proj_set and fall_step is None:
            side = "right" if (projectile_steps.index(t) % 2 == 0) else "left"
            env.launch_projectile(speed=7.8, side=side, impulse_xy=demo_impulse)

        with torch.no_grad():
            proc_obs = agent._process_observation(obs.clone())
            out = agent.get_actions(proc_obs, deterministic=True)
            acts = out.env_actions

        obs_next, _, terms, truncs, infos = env.step(acts)
        tel = env.get_telemetry()
        fell_now = bool(terms[0].item())

        if fell_now and fall_step is None:
            fall_step = t + 1
            tel["fell"] = True

        if fall_step is None:
            vx_samples.append(tel["vx"])
            impact_active = bool(tel.get("impact_active", False))
            if prev_impact_active and not impact_active:
                hits_survived += 1
            prev_impact_active = impact_active

        rgb = env.render("rgb_array")[0]
        tile = _annotate_tile(
            rgb,
            header_title,
            accent,
            tel,
            t,
            fall_step,
            font_title,
            font_body,
            font_small,
        )
        frames.append(tile)

        if fall_step is not None:
            post_fall_settle += 1
            if post_fall_settle >= 12:
                frozen_frame = tile
        else:
            obs = obs_next

    if fall_step is None:
        hits_survived = int(env.get_telemetry()["impact_count"])

    summary = {
        "stage_title": header_title,
        "survived_all_steps": fall_step is None,
        "fall_step": fall_step,
        "mean_vx": round(float(np.mean(vx_samples)) if vx_samples else 0.0, 3),
        "impacts_survived": hits_survived,
    }
    print(f"[Eval] {summary}", flush=True)
    return frames, summary


def run_evolution_video(args: argparse.Namespace) -> None:
    out_dir = os.path.abspath(args.output_dir)
    ckpt_dir = os.path.join(out_dir, "checkpoints")
    tile_w, tile_h = 640, 360

    cfg = get_arguments("ppo", "genesis_humanoid", "UnitreeG1-RunPush-v0")
    cfg.device = args.device
    cfg.parallels = 1
    cfg.render = True
    cfg.render_mode = "rgb_array"
    cfg.auto_reset = False
    cfg.enable_projectile = True
    cfg.push_robots = False
    cfg.eval_cmd_vx = float(args.eval_cmd_vx)
    cfg.max_episode_steps = int(args.eval_steps) + 100
    cfg.camera_res = (tile_w, tile_h)
    cfg.log_dir = os.path.join(out_dir, "tb_logs_eval")
    cfg.model_dir = os.path.join(out_dir, "models_eval")

    env = make_envs(cfg)
    agent = PPO_Agent(
        cfg,
        envs=None,
        observation_space=env.observation_space,
        action_space=env.action_space,
    )

    font_banner = _load_font(20, bold=True)
    font_title = _load_font(15, bold=True)
    font_body = _load_font(14, bold=False)
    font_small = _load_font(12, bold=True)

    stage_frames: List[List[np.ndarray]] = []
    summaries: List[Dict[str, Any]] = []
    try:
        for fname, label, accent in STAGE_SPECS:
            ckpt_path = os.path.join(ckpt_dir, f"{fname}.pt")
            if not os.path.isfile(ckpt_path):
                raise FileNotFoundError(f"Missing milestone checkpoint: {ckpt_path}")
            frames, summary = _rollout_stage(
                env=env,
                agent=agent,
                ckpt_path=ckpt_path,
                stage_title=label,
                accent=accent,
                eval_steps=args.eval_steps,
                projectile_steps=args.projectile_steps,
                demo_impulse=args.demo_impulse,
                font_title=font_title,
                font_body=font_body,
                font_small=font_small,
            )
            stage_frames.append(frames)
            summaries.append(summary)
    finally:
        env.close()
        agent.finish()

    # Compose 2x2 grid frames with a 42px global header banner
    banner_h = 42
    grid_w, grid_h = tile_w * 2, tile_h * 2 + banner_h
    banner_img = Image.new("RGB", (grid_w, banner_h), (15, 23, 42))
    bdraw = ImageDraw.Draw(banner_img)
    bdraw.text(
        (18, 9),
        f"XuanCe PPO x Genesis  |  Unitree G1 Dynamic Running & Crimson Sphere Impact Recovery (cmd vx={args.eval_cmd_vx:.1f} m/s)",
        fill=(248, 250, 252),
        font=font_banner,
    )
    banner_arr = np.array(banner_img, dtype=np.uint8)

    grid_frames: List[np.ndarray] = []
    for t in range(args.eval_steps):
        top = np.concatenate([stage_frames[0][t], stage_frames[1][t]], axis=1)
        bot = np.concatenate([stage_frames[2][t], stage_frames[3][t]], axis=1)
        canvas = np.concatenate([banner_arr, top, bot], axis=0)
        # Crisp 2px cyan-slate dividers between quadrants
        canvas[banner_h + tile_h - 1 : banner_h + tile_h + 1, :] = (51, 65, 85)
        canvas[banner_h:, tile_w - 1 : tile_w + 1] = (51, 65, 85)
        grid_frames.append(canvas)

    os.makedirs(out_dir, exist_ok=True)
    mp4_2x2 = os.path.join(out_dir, "g1_evolution_2x2.mp4")
    _write_mp4(mp4_2x2, grid_frames, fps=50)

    mp4_hero = os.path.join(out_dir, "g1_stage4_hero.mp4")
    _write_mp4(mp4_hero, stage_frames[3], fps=50)

    gif_path = os.path.join(out_dir, "g1_evolution_preview.gif")
    gif_frames = [
        np.array(Image.fromarray(fr).resize((864, 513), Image.Resampling.BILINEAR), dtype=np.uint8)
        for fr in grid_frames[::3]
    ]
    imageio.mimsave(gif_path, gif_frames, fps=17, loop=0)

    # Save 4-timestamp keyframe contact sheet (start, impact 1, impact 2, finish)
    key_indices = sorted(
        {
            min(args.eval_steps - 1, 55),
            min(args.eval_steps - 1, args.projectile_steps[0] + 14),
            min(args.eval_steps - 1, args.projectile_steps[min(1, len(args.projectile_steps) - 1)] + 14),
            max(0, args.eval_steps - 15),
        }
    )
    thumbs = [
        np.array(Image.fromarray(grid_frames[idx]).resize((640, 380), Image.Resampling.LANCZOS), dtype=np.uint8)
        for idx in key_indices
    ]
    while len(thumbs) < 4:
        thumbs.append(thumbs[-1])
    sheet = np.concatenate(
        [
            np.concatenate([thumbs[0], thumbs[1]], axis=1),
            np.concatenate([thumbs[2], thumbs[3]], axis=1),
        ],
        axis=0,
    )
    sheet_path = os.path.join(out_dir, "g1_evolution_keyframes.png")
    Image.fromarray(sheet).save(sheet_path)

    eval_json = os.path.join(out_dir, "eval_summary.json")
    with open(eval_json, "w", encoding="utf-8") as f:
        json.dump(summaries, f, indent=2)

    print(
        f"[Demo] Exported:\n  - 2x2 MP4: {mp4_2x2}\n  - Stage4 Hero MP4: {mp4_hero}\n"
        f"  - Preview GIF: {gif_path}\n  - Keyframes PNG: {sheet_path}\n  - Summary JSON: {eval_json}",
        flush=True,
    )


def run_viewer(args: argparse.Namespace) -> None:
    out_dir = os.path.abspath(args.output_dir)
    ckpt_path = os.path.join(out_dir, "checkpoints", "stage3_final.pt")
    if not os.path.isfile(ckpt_path):
        raise FileNotFoundError(f"Checkpoint not found: {ckpt_path}. Run --mode train first.")

    cfg = get_arguments("ppo", "genesis_humanoid", "UnitreeG1-RunPush-v0")
    cfg.device = args.device
    cfg.parallels = 1
    cfg.render = False
    cfg.show_viewer = True
    cfg.enable_projectile = True
    cfg.push_robots = False
    cfg.eval_cmd_vx = float(args.eval_cmd_vx)
    cfg.max_episode_steps = 5000
    cfg.log_dir = os.path.join(out_dir, "tb_logs_viewer")
    cfg.model_dir = os.path.join(out_dir, "models_viewer")

    env = make_envs(cfg)
    agent = PPO_Agent(
        cfg,
        envs=None,
        observation_space=env.observation_space,
        action_space=env.action_space,
    )
    _load_milestone(agent, ckpt_path)
    print("[Viewer] Interactive 3D Genesis Viewer running. Close window or press Ctrl+C to exit.", flush=True)

    obs, _ = env.reset()
    step_i = 0
    try:
        while True:
            if step_i > 0 and step_i % 150 == 0:
                side = "right" if ((step_i // 150) % 2 == 1) else "left"
                env.launch_projectile(speed=7.8, side=side, impulse_xy=args.demo_impulse)
            with torch.no_grad():
                proc_obs = agent._process_observation(obs.clone())
                acts = agent.get_actions(proc_obs, deterministic=True).env_actions
            obs, _, terms, truncs, _ = env.step(acts)
            if bool(terms[0].item()) or bool(truncs[0].item()):
                obs, _ = env.reset()
                step_i = 0
            else:
                step_i += 1
    except KeyboardInterrupt:
        pass
    finally:
        env.close()
        agent.finish()


def _run_subcommand(cmd: List[str]) -> None:
    """Run a child demo step with explicit pipes so Windows handle inheritance never fails."""
    proc = subprocess.Popen(
        cmd,
        stdin=subprocess.DEVNULL,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        bufsize=1,
    )
    assert proc.stdout is not None
    for line in proc.stdout:
        print(line, end="", flush=True)
    rc = proc.wait()
    if rc != 0:
        raise subprocess.CalledProcessError(rc, cmd)


def main() -> None:
    args = parse_args()
    if args.mode == "all":
        base_cmd = [
            sys.executable,
            os.path.abspath(__file__),
            "--output-dir",
            args.output_dir,
            "--running-steps",
            str(args.running_steps),
            "--parallels",
            str(args.parallels),
            "--seed",
            str(args.seed),
            "--device",
            args.device,
            "--eval-cmd-vx",
            str(args.eval_cmd_vx),
            "--eval-steps",
            str(args.eval_steps),
            "--demo-impulse",
            str(args.demo_impulse),
            "--projectile-steps",
            *[str(s) for s in args.projectile_steps],
        ]
        _run_subcommand(base_cmd + ["--mode", "train"])
        _run_subcommand(base_cmd + ["--mode", "evolution-video"])
    elif args.mode == "train":
        run_train(args)
    elif args.mode == "evolution-video":
        run_evolution_video(args)
    elif args.mode == "viewer":
        run_viewer(args)


if __name__ == "__main__":
    main()
