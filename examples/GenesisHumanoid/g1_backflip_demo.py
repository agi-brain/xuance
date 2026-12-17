import argparse
import json
import os
import subprocess
import sys
import time
from collections import deque
from typing import Any, Dict, List, Optional, Tuple

import imageio
import numpy as np
import torch
from PIL import Image, ImageDraw, ImageFont

if sys.stdout is None:
    sys.stdout = open(os.devnull, "w", encoding="utf-8")
if sys.stderr is None:
    sys.stderr = sys.stdout

_REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)

from xuance import get_runner
from xuance.common import BaseCallback, get_arguments
from xuance.environment import make_envs
from xuance.torch.agents import PPO_Agent


STAGE_SPECS = (
    ("stage0_untrained", "STAGE 1 · UNTRAINED (0%)", (148, 163, 184)),
    ("stage1_early", "STAGE 2 · EARLY JUMP (15%)", (251, 191, 36)),
    ("stage2_mid", "STAGE 3 · ROTATING (50%)", (56, 189, 248)),
    ("stage3_final", "STAGE 4 · 360 BACKFLIP (100%)", (52, 211, 153)),
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="XuanCe PPO x Genesis: Unitree G1 Standing 360-Degree Backflip Demo"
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
        default=os.path.join(os.getcwd(), "runs", "g1_backflip"),
        help="Directory to store milestone checkpoints, metrics, and rendered videos.",
    )
    parser.add_argument(
        "--running-steps",
        type=int,
        default=8000000,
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
    parser.add_argument("--eval-steps", type=int, default=140, help="Steps per stage in evolution video (50 Hz).")
    parser.add_argument(
        "--ent-coef",
        type=float,
        default=0.001,
        help="PPO entropy coefficient (low values prevent ankle std inflation on landing).",
    )
    parser.add_argument("--lr", type=float, default=None, help="Optional learning rate override.")
    parser.add_argument(
        "--resume-ckpt",
        type=str,
        default=None,
        help="Optional checkpoint path to resume Stage 4 training while preserving Stages 1-3.",
    )
    return parser.parse_args()


def _write_mp4(path: str, frames: List[np.ndarray], fps: int = 50) -> None:
    """Encode RGB frames to H.264 MP4 in-process via PyAV (avoids Windows ffmpeg handle issues)."""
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


class _BackflipTelemetryCallback(BaseCallback):
    """Logs training throughput, ETA, episode scores, and achieved backflip rotation angle."""

    def __init__(
        self,
        total_steps: int,
        horizon_size: int,
        n_envs: int,
        agent: Optional[PPO_Agent] = None,
        step_offset: int = 0,
    ):
        super().__init__()
        self.total_steps = max(1, int(total_steps))
        self.horizon_size = int(horizon_size)
        self.n_envs = int(n_envs)
        self.agent = agent
        self.step_offset = int(step_offset)
        self.start_time = time.perf_counter()
        self.last_log_time = self.start_time
        self.last_log_step = 0
        self.ep_scores = deque(maxlen=256)
        self.ep_lens = deque(maxlen=256)
        self.ep_flips = deque(maxlen=256)
        self.ep_peaks = deque(maxlen=256)
        self.history: List[Dict[str, Any]] = []
        self.best_score: float = -float("inf")
        self.best_payload: Optional[Dict[str, Any]] = None

    def on_train_episode_info(self, infos=None, env_id=0, **kwargs):
        if infos is not None and env_id < len(infos):
            info = infos[env_id]
            self.ep_scores.append(float(info.get("episode_score", 0.0)))
            self.ep_lens.append(int(info.get("episode_step", 0)))
            if "max_flip_deg" in info:
                self.ep_flips.append(float(info["max_flip_deg"]))
            if "peak_height" in info:
                self.ep_peaks.append(float(info["peak_height"]))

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
        mean_flip = float(np.mean(self.ep_flips)) if self.ep_flips else 0.0
        mean_peak = float(np.mean(self.ep_peaks)) if self.ep_peaks else 0.78
        pct = min(100.0, 100.0 * done_steps / self.total_steps)
        rec = {
            "step": done_steps,
            "elapsed_sec": round(elapsed, 2),
            "fps": round(fps_window, 1),
            "mean_ep_len": round(mean_len, 2),
            "mean_ep_score": round(mean_score, 3),
            "mean_max_flip_deg": round(mean_flip, 2),
            "mean_peak_height": round(mean_peak, 3),
        }
        self.history.append(rec)
        if self.agent is not None and done_steps >= (0.40 if self.step_offset > 0 else 0.60) * self.total_steps and mean_score > self.best_score:
            self.best_score = mean_score
            self.best_payload = _build_milestone_payload(self.agent, "Best (>60%)", self, step_offset=self.step_offset)
        print(
            f"[Train] {done_steps:>9,}/{self.total_steps:,} ({pct:5.1f}%) | "
            f"FPS={fps_window:7.0f} | EpLen={mean_len:5.1f} | EpScore={mean_score:6.2f} | "
            f"Flip={mean_flip:5.1f}deg | PeakZ={mean_peak:4.2f}m | "
            f"Elapsed={_format_duration(elapsed)} | ETA={_format_duration(eta_sec)}",
            flush=True,
        )
        self.last_log_time = now
        self.last_log_step = done_steps


def _build_milestone_payload(
    agent: PPO_Agent,
    stage_label: str,
    cb: _BackflipTelemetryCallback,
    step_offset: int = 0,
) -> Dict[str, Any]:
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
    return {
        "model": {k: v.detach().cpu().clone() for k, v in agent.model.state_dict().items()},
        "obs_rms": obs_rms_state,
        "step": int(agent.current_step) + int(step_offset),
        "stage_label": stage_label,
        "mean_ep_score": float(np.mean(cb.ep_scores)) if cb.ep_scores else 0.0,
        "mean_ep_len": float(np.mean(cb.ep_lens)) if cb.ep_lens else 0.0,
        "mean_max_flip_deg": float(np.mean(cb.ep_flips)) if cb.ep_flips else 0.0,
    }


def _save_milestone(
    agent: PPO_Agent,
    path: str,
    stage_label: str,
    cb: _BackflipTelemetryCallback,
    step_offset: int = 0,
) -> None:
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    payload = _build_milestone_payload(agent, stage_label, cb, step_offset=step_offset)
    torch.save(payload, path)
    print(f"[Milestone] Saved '{stage_label}' at step {payload['step']:,} -> {path}", flush=True)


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
        max_episode_steps=140,
        ent_coef=args.ent_coef,
        use_linear_lr_decay=True,
        end_factor_lr_decay=0.15,
        seed=args.seed,
        env_seed=args.seed,
        render=False,
        log_dir=os.path.join(out_dir, "tb_logs"),
        model_dir=os.path.join(out_dir, "models"),
    )
    if args.lr is not None:
        overrides.learning_rate = float(args.lr)
    runner = get_runner(
        algo="ppo",
        env="genesis_humanoid",
        env_id="UnitreeG1-Backflip-v0",
        parser_args=overrides,
    )
    agent: PPO_Agent = runner.agent
    horizon = int(agent.horizon_size)
    n_envs = int(agent.n_envs)
    total_rollouts = max(3, int(round(args.running_steps / (n_envs * horizon))) * horizon)

    step_offset = 0
    if args.resume_ckpt:
        resumed_ckpt = _load_milestone(agent, os.path.abspath(args.resume_ckpt))
        agent.model.train()
        with torch.no_grad():
            for pname, param in agent.model.named_parameters():
                if "log_std" in pname:
                    param.clamp_(max=float(np.log(0.25)))
        step_offset = int(resumed_ckpt.get("step", 0))
        print(
            f"[Resume] Loaded '{args.resume_ckpt}' (step_offset={step_offset:,}, ent_coef={args.ent_coef}, "
            f"lr={getattr(overrides, 'learning_rate', getattr(agent.config, 'learning_rate', None))})",
            flush=True,
        )

    cb = _BackflipTelemetryCallback(
        total_steps=total_rollouts * n_envs,
        horizon_size=horizon,
        n_envs=n_envs,
        agent=agent,
        step_offset=step_offset,
    )
    agent.callback = cb

    s1_steps = max(horizon, int(round(0.15 * total_rollouts / horizon)) * horizon)
    s2_steps = max(horizon, int(round(0.35 * total_rollouts / horizon)) * horizon)
    s3_steps = max(horizon, total_rollouts - s1_steps - s2_steps)

    try:
        if args.resume_ckpt:
            agent.train(train_steps=total_rollouts)
        else:
            _save_milestone(agent, os.path.join(ckpt_dir, "stage0_untrained.pt"), "0% (Untrained)", cb)
            agent.train(train_steps=s1_steps)
            _save_milestone(agent, os.path.join(ckpt_dir, "stage1_early.pt"), "15% (Early)", cb)
            agent.train(train_steps=s2_steps)
            _save_milestone(agent, os.path.join(ckpt_dir, "stage2_mid.pt"), "50% (Mid)", cb)
            agent.train(train_steps=s3_steps)
        _save_milestone(
            agent,
            os.path.join(ckpt_dir, "stage3_final.pt"),
            "100% (Final)",
            cb,
            step_offset=step_offset,
        )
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
    fall_step: Optional[int],
    font_title: ImageFont.ImageFont,
    font_body: ImageFont.ImageFont,
    font_small: ImageFont.ImageFont,
) -> np.ndarray:
    img = Image.fromarray(frame_rgb).convert("RGBA")
    w, h = img.size
    overlay = Image.new("RGBA", (w, h), (0, 0, 0, 0))
    draw = ImageDraw.Draw(overlay)

    draw.rectangle([(0, 0), (w, 34)], fill=(10, 15, 28, 200))
    draw.rectangle([(0, 0), (5, 34)], fill=(*accent, 255))
    draw.text((14, 7), title, fill=(241, 245, 249, 255), font=font_title)

    fell = fall_step is not None
    phase_name = telemetry.get("phase_name", "CROUCH")
    if fell:
        pill_text = f"CRASHED @ {fall_step * 0.02:.2f}s"
        pill_col = (220, 38, 38, 235)
    elif phase_name == "360 FLIP":
        pill_text = "360 FLIP!"
        pill_col = (56, 189, 248, 240)
    elif phase_name == "LAUNCH":
        pill_text = "LAUNCH!"
        pill_col = (245, 158, 11, 240)
    elif telemetry.get("landed_clean"):
        pill_text = "LANDED CLEAN!"
        pill_col = (16, 185, 129, 240)
    else:
        pill_text = phase_name
        pill_col = (100, 116, 139, 225)

    bbox = draw.textbbox((0, 0), pill_text, font=font_small)
    pw = (bbox[2] - bbox[0]) + 18
    draw.rounded_rectangle([(w - pw - 10, 6), (w - 10, 28)], radius=6, fill=pill_col)
    draw.text((w - pw - 1, 9), pill_text, fill=(255, 255, 255, 255), font=font_small)

    draw.rectangle([(0, h - 40), (w, h)], fill=(10, 15, 28, 195))
    flip_deg = telemetry.get("flip_angle_deg", 0.0)
    peak_z = telemetry.get("peak_height", 0.78)
    hz = telemetry.get("height", 0.0)
    hud_left = f"Flip: {flip_deg:5.1f} / 360 deg   |   Z: {hz:4.2f} m (Peak {peak_z:4.2f} m)"
    draw.text((12, h - 29), hud_left, fill=(226, 232, 240, 255), font=font_body)

    # Rotation progress mini bar
    bar_w, bar_h = 115, 10
    bx0, by0 = w - bar_w - 14, h - 24
    draw.rounded_rectangle([(bx0, by0), (bx0 + bar_w, by0 + bar_h)], radius=4, fill=(51, 65, 85, 220))
    frac = max(0.0, min(1.0, flip_deg / 360.0))
    fill_w = max(2, int(bar_w * frac))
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
    font_title: ImageFont.ImageFont,
    font_body: ImageFont.ImageFont,
    font_small: ImageFont.ImageFont,
) -> Tuple[List[np.ndarray], List[np.ndarray], Dict[str, Any]]:
    ckpt = _load_milestone(agent, ckpt_path)
    step_m = ckpt.get("step", 0) / 1e6
    header_title = f"{stage_title} ({step_m:.1f}M steps)"

    obs, _ = env.reset()
    frames: List[np.ndarray] = []
    raw_frames: List[np.ndarray] = []
    fall_step: Optional[int] = None
    post_fall_settle = 0
    frozen_frame: Optional[np.ndarray] = None
    last_tel: Dict[str, Any] = env.get_telemetry()

    for t in range(eval_steps):
        if frozen_frame is not None:
            frames.append(frozen_frame)
            raw_frames.append(raw_frames[-1])
            continue

        with torch.no_grad():
            proc_obs = agent._process_observation(obs.clone())
            acts = agent.get_actions(proc_obs, deterministic=True).env_actions

        obs_next, _, terms, truncs, _ = env.step(acts)
        tel = env.get_telemetry()
        fell_now = bool(terms[0].item())

        if fell_now and fall_step is None:
            fall_step = t + 1
            tel["fell"] = True

        last_tel = tel
        rgb = env.render("rgb_array")[0]
        raw_frames.append(rgb)
        tile = _annotate_tile(
            rgb,
            header_title,
            accent,
            tel,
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

    summary = {
        "stage_title": header_title,
        "ckpt_used": os.path.basename(ckpt_path),
        "survived_all_steps": fall_step is None,
        "fall_step": fall_step,
        "max_flip_deg": round(float(last_tel.get("max_flip_deg", 0.0)), 2),
        "final_flip_deg": round(float(last_tel.get("flip_angle_deg", 0.0)), 2),
        "peak_height": round(float(last_tel.get("peak_height", 0.0)), 3),
        "landed_clean": bool(last_tel.get("landed_clean", False)) and fall_step is None,
    }
    print(f"[Eval] {summary}", flush=True)
    return frames, raw_frames, summary


def _select_final_ckpt(ckpt_dir: str) -> str:
    final_path = os.path.join(ckpt_dir, "stage3_final.pt")
    best_path = os.path.join(ckpt_dir, "stage_best.pt")
    if not os.path.isfile(best_path):
        return final_path
    final_ckpt = torch.load(final_path, map_location="cpu", weights_only=False)
    best_ckpt = torch.load(best_path, map_location="cpu", weights_only=False)
    if best_ckpt.get("mean_ep_score", -1e9) > final_ckpt.get("mean_ep_score", -1e9) * 1.03:
        print(
            f"[Eval] Selecting stage_best.pt (score={best_ckpt.get('mean_ep_score'):.2f}) "
            f"over stage3_final.pt (score={final_ckpt.get('mean_ep_score'):.2f})",
            flush=True,
        )
        return best_path
    return final_path


def run_evolution_video(args: argparse.Namespace) -> None:
    out_dir = os.path.abspath(args.output_dir)
    ckpt_dir = os.path.join(out_dir, "checkpoints")
    tile_w, tile_h = 640, 360

    cfg = get_arguments("ppo", "genesis_humanoid", "UnitreeG1-Backflip-v0")
    cfg.device = args.device
    cfg.parallels = 1
    cfg.render = True
    cfg.render_mode = "rgb_array"
    cfg.auto_reset = False
    cfg.enable_projectile = False
    cfg.push_robots = False
    cfg.max_episode_steps = int(args.eval_steps)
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
    stage4_raw: List[np.ndarray] = []
    summaries: List[Dict[str, Any]] = []
    try:
        for idx, (fname, label, accent) in enumerate(STAGE_SPECS):
            if idx == 3:
                candidates = [
                    p
                    for p in (
                        os.path.join(ckpt_dir, "stage3_final.pt"),
                        os.path.join(ckpt_dir, "stage_best.pt"),
                    )
                    if os.path.isfile(p)
                ]
                if not candidates:
                    raise FileNotFoundError(f"Missing Stage 4 checkpoint under: {ckpt_dir}")
                best_tuple = None
                best_rank = None
                for cand_path in candidates:
                    c_frames, c_raw, c_summary = _rollout_stage(
                        env=env,
                        agent=agent,
                        ckpt_path=cand_path,
                        stage_title=label,
                        accent=accent,
                        eval_steps=args.eval_steps,
                        font_title=font_title,
                        font_body=font_body,
                        font_small=font_small,
                    )
                    rank = (
                        bool(c_summary["landed_clean"]),
                        bool(c_summary["survived_all_steps"]),
                        int(c_summary["fall_step"] if c_summary["fall_step"] is not None else 9999),
                        -abs(float(c_summary["final_flip_deg"]) - 360.0),
                    )
                    if best_rank is None or rank > best_rank:
                        best_rank = rank
                        best_tuple = (c_frames, c_raw, c_summary, os.path.basename(cand_path))
                assert best_tuple is not None
                frames, raw_frames, summary, winner_name = best_tuple
                print(f"[Eval] Selected Stage 4 checkpoint: {winner_name} (rank={best_rank})", flush=True)
                stage4_raw = raw_frames
            else:
                ckpt_path = os.path.join(ckpt_dir, f"{fname}.pt")
                if not os.path.isfile(ckpt_path):
                    raise FileNotFoundError(f"Missing milestone checkpoint: {ckpt_path}")
                frames, _, summary = _rollout_stage(
                    env=env,
                    agent=agent,
                    ckpt_path=ckpt_path,
                    stage_title=label,
                    accent=accent,
                    eval_steps=args.eval_steps,
                    font_title=font_title,
                    font_body=font_body,
                    font_small=font_small,
                )
            stage_frames.append(frames)
            summaries.append(summary)
    finally:
        env.close()
        agent.finish()

    banner_h = 42
    grid_w, grid_h = tile_w * 2, tile_h * 2 + banner_h
    banner_img = Image.new("RGB", (grid_w, banner_h), (15, 23, 42))
    bdraw = ImageDraw.Draw(banner_img)
    bdraw.text(
        (18, 9),
        "XuanCe PPO x Genesis  |  Unitree G1 Standing 360-Degree Backflip & Stuck Landing",
        fill=(248, 250, 252),
        font=font_banner,
    )
    banner_arr = np.array(banner_img, dtype=np.uint8)

    grid_frames: List[np.ndarray] = []
    for t in range(args.eval_steps):
        top = np.concatenate([stage_frames[0][t], stage_frames[1][t]], axis=1)
        bot = np.concatenate([stage_frames[2][t], stage_frames[3][t]], axis=1)
        canvas = np.concatenate([banner_arr, top, bot], axis=0)
        canvas[banner_h + tile_h - 1 : banner_h + tile_h + 1, :] = (51, 65, 85)
        canvas[banner_h:, tile_w - 1 : tile_w + 1] = (51, 65, 85)
        grid_frames.append(canvas)

    os.makedirs(out_dir, exist_ok=True)
    mp4_2x2 = os.path.join(out_dir, "g1_backflip_evolution_2x2.mp4")
    _write_mp4(mp4_2x2, grid_frames, fps=50)

    # 0.5x slow-motion hero video (50 Hz physics played at 25 fps)
    mp4_slowmo = os.path.join(out_dir, "g1_backflip_hero_slowmo.mp4")
    _write_mp4(mp4_slowmo, stage_frames[3], fps=25)

    gif_path = os.path.join(out_dir, "g1_backflip_preview.gif")
    gif_frames = [
        np.array(Image.fromarray(fr).resize((864, 513), Image.Resampling.BILINEAR), dtype=np.uint8)
        for fr in grid_frames[::2]
    ]
    imageio.mimsave(gif_path, gif_frames, fps=25, loop=0)

    # 8-frame chronophotography arc strip of Stage 4 across the backflip
    arc_steps = [10, 18, 26, 36, 44, 54, 66, min(args.eval_steps - 1, 120)]
    arc_steps = [min(args.eval_steps - 1, s) for s in arc_steps]
    arc_panels = []
    for s in arc_steps:
        panel = Image.fromarray(stage4_raw[s]).resize((400, 225), Image.Resampling.LANCZOS)
        pdraw = ImageDraw.Draw(panel)
        pdraw.rectangle([(0, 0), (135, 24)], fill=(15, 23, 42))
        pdraw.text((8, 4), f"t = {s * 0.02:.2f}s (step {s})", fill=(248, 250, 252), font=font_small)
        arc_panels.append(np.array(panel, dtype=np.uint8))
    arc_strip = np.concatenate(
        [
            np.concatenate(arc_panels[:4], axis=1),
            np.concatenate(arc_panels[4:], axis=1),
        ],
        axis=0,
    )
    arc_path = os.path.join(out_dir, "g1_backflip_arc_strip.png")
    Image.fromarray(arc_strip).save(arc_path)

    # 4-timestamp 2x2 keyframe sheet (crouch, inverted apex, touchdown, stuck landing)
    key_indices = [
        min(args.eval_steps - 1, 14),
        min(args.eval_steps - 1, 38),
        min(args.eval_steps - 1, 60),
        min(args.eval_steps - 1, 125),
    ]
    thumbs = [
        np.array(Image.fromarray(grid_frames[idx]).resize((640, 380), Image.Resampling.LANCZOS), dtype=np.uint8)
        for idx in key_indices
    ]
    sheet = np.concatenate(
        [
            np.concatenate([thumbs[0], thumbs[1]], axis=1),
            np.concatenate([thumbs[2], thumbs[3]], axis=1),
        ],
        axis=0,
    )
    sheet_path = os.path.join(out_dir, "g1_backflip_keyframes.png")
    Image.fromarray(sheet).save(sheet_path)

    eval_json = os.path.join(out_dir, "eval_summary.json")
    with open(eval_json, "w", encoding="utf-8") as f:
        json.dump(summaries, f, indent=2)

    print(
        f"[Demo] Exported:\n  - 2x2 MP4: {mp4_2x2}\n  - Stage4 0.5x SlowMo MP4: {mp4_slowmo}\n"
        f"  - Preview GIF: {gif_path}\n  - 8-Frame Arc Strip PNG: {arc_path}\n"
        f"  - Keyframes PNG: {sheet_path}\n  - Summary JSON: {eval_json}",
        flush=True,
    )


def run_viewer(args: argparse.Namespace) -> None:
    out_dir = os.path.abspath(args.output_dir)
    ckpt_dir = os.path.join(out_dir, "checkpoints")
    summary_path = os.path.join(out_dir, "eval_summary.json")
    ckpt_path = None
    if os.path.isfile(summary_path):
        try:
            with open(summary_path, "r", encoding="utf-8") as f:
                eval_rows = json.load(f)
            if isinstance(eval_rows, list) and len(eval_rows) >= 4 and eval_rows[-1].get("ckpt_used"):
                cand = os.path.join(ckpt_dir, str(eval_rows[-1]["ckpt_used"]))
                if os.path.isfile(cand):
                    ckpt_path = cand
        except (OSError, json.JSONDecodeError):
            ckpt_path = None
    if ckpt_path is None:
        ckpt_path = _select_final_ckpt(ckpt_dir)
    if not os.path.isfile(ckpt_path):
        raise FileNotFoundError(f"Checkpoint not found: {ckpt_path}. Run --mode train first.")

    cfg = get_arguments("ppo", "genesis_humanoid", "UnitreeG1-Backflip-v0")
    cfg.device = args.device
    cfg.parallels = 1
    cfg.render = False
    cfg.show_viewer = True
    cfg.enable_projectile = False
    cfg.push_robots = False
    cfg.max_episode_steps = 165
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
    print("[Viewer] Interactive 3D Genesis Backflip Viewer running. Close window or press Ctrl+C to exit.", flush=True)

    obs, _ = env.reset()
    try:
        while True:
            with torch.no_grad():
                proc_obs = agent._process_observation(obs.clone())
                acts = agent.get_actions(proc_obs, deterministic=True).env_actions
            obs, _, terms, truncs, _ = env.step(acts)
            if bool(terms[0].item()) or bool(truncs[0].item()):
                time.sleep(0.4)
                obs, _ = env.reset()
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
            "--eval-steps",
            str(args.eval_steps),
        ]
        train_cmd = base_cmd + ["--mode", "train", "--ent-coef", str(args.ent_coef)]
        if args.lr is not None:
            train_cmd.extend(["--lr", str(args.lr)])
        if args.resume_ckpt:
            train_cmd.extend(["--resume-ckpt", args.resume_ckpt])
        _run_subcommand(train_cmd)
        _run_subcommand(base_cmd + ["--mode", "evolution-video"])
    elif args.mode == "train":
        run_train(args)
    elif args.mode == "evolution-video":
        run_evolution_video(args)
    elif args.mode == "viewer":
        run_viewer(args)


if __name__ == "__main__":
    main()
