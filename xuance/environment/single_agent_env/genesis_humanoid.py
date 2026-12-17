import os
import re
import time
import urllib.request
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import torch
from gymnasium import spaces

from xuance.environment.vector_envs.native import NativeVecEnv

try:
    import genesis as gs
except ImportError as err:
    gs = None
    _GENESIS_IMPORT_ERROR: Optional[BaseException] = err
else:
    _GENESIS_IMPORT_ERROR = None


_UNITREE_G1_BASE_URL = (
    "https://raw.githubusercontent.com/unitreerobotics/unitree_rl_gym/main/"
    "resources/robots/g1_description"
)

_G1_ACTUATED_JOINTS: Tuple[str, ...] = (
    "left_hip_pitch_joint",
    "left_hip_roll_joint",
    "left_hip_yaw_joint",
    "left_knee_joint",
    "left_ankle_pitch_joint",
    "left_ankle_roll_joint",
    "right_hip_pitch_joint",
    "right_hip_roll_joint",
    "right_hip_yaw_joint",
    "right_knee_joint",
    "right_ankle_pitch_joint",
    "right_ankle_roll_joint",
)

_G1_DEFAULT_ANGLES: Dict[str, float] = {
    "left_hip_pitch_joint": -0.1,
    "left_hip_roll_joint": 0.0,
    "left_hip_yaw_joint": 0.0,
    "left_knee_joint": 0.3,
    "left_ankle_pitch_joint": -0.2,
    "left_ankle_roll_joint": 0.0,
    "right_hip_pitch_joint": -0.1,
    "right_hip_roll_joint": 0.0,
    "right_hip_yaw_joint": 0.0,
    "right_knee_joint": 0.3,
    "right_ankle_pitch_joint": -0.2,
    "right_ankle_roll_joint": 0.0,
}

_G1_KP: Dict[str, float] = {
    "hip_pitch": 100.0,
    "hip_roll": 100.0,
    "hip_yaw": 100.0,
    "knee": 150.0,
    "ankle_pitch": 40.0,
    "ankle_roll": 40.0,
}

_G1_KD: Dict[str, float] = {
    "hip_pitch": 2.0,
    "hip_roll": 2.0,
    "hip_yaw": 2.0,
    "knee": 4.0,
    "ankle_pitch": 2.0,
    "ankle_roll": 2.0,
}

_G1_BACKFLIP_ACTION_SCALE: Tuple[float, ...] = (
    2.4, 0.4, 0.4, 2.5, 0.8, 0.35,
    2.4, 0.4, 0.4, 2.5, 0.8, 0.35,
)

_G1_BACKFLIP_KP: Dict[str, float] = {
    "hip_pitch": 220.0,
    "hip_roll": 120.0,
    "hip_yaw": 120.0,
    "knee": 280.0,
    "ankle_pitch": 110.0,
    "ankle_roll": 50.0,
}

_G1_BACKFLIP_KD: Dict[str, float] = {
    "hip_pitch": 5.0,
    "hip_roll": 2.5,
    "hip_yaw": 2.5,
    "knee": 6.5,
    "ankle_pitch": 3.5,
    "ankle_roll": 2.0,
}

_G1_BACKFLIP_TORQUE_LIMITS: Dict[str, float] = {
    "hip_pitch": 220.0,
    "hip_roll": 120.0,
    "hip_yaw": 120.0,
    "knee": 300.0,
    "ankle_pitch": 140.0,
    "ankle_roll": 60.0,
}

_G1_TORQUE_LIMITS: Dict[str, float] = {
    "hip_pitch": 88.0,
    "hip_roll": 88.0,
    "hip_yaw": 88.0,
    "knee": 139.0,
    "ankle_pitch": 50.0,
    "ankle_roll": 50.0,
}


def _require_genesis():
    """Ensure ``genesis-world`` is installed before building a Genesis environment."""
    if gs is None:
        raise ImportError(
            "Genesis is not installed. Please install it via `pip install genesis-world`."
        ) from _GENESIS_IMPORT_ERROR
    return gs


def _download_with_retry(url: str, dst_path: str, retries: int = 3) -> None:
    """Download a file to ``dst_path`` atomically with retry support."""
    tmp_path = f"{dst_path}.part"
    last_err: Optional[Exception] = None
    for attempt in range(retries):
        try:
            urllib.request.urlretrieve(url, tmp_path)
            if os.path.isfile(tmp_path) and os.path.getsize(tmp_path) > 0:
                os.replace(tmp_path, dst_path)
                return
        except Exception as exc:
            last_err = exc
            if os.path.isfile(tmp_path):
                try:
                    os.remove(tmp_path)
                except OSError:
                    pass
            time.sleep(0.5 * (attempt + 1))
    raise RuntimeError(f"Failed to download Unitree G1 asset from {url}: {last_err}") from last_err


def ensure_unitree_g1_assets(asset_dir: Optional[str] = None) -> str:
    """Ensure the official Unitree G1 12-DoF URDF and STL meshes are cached locally.

    Returns:
        Absolute path to the cached ``g1_12dof.urdf`` file.
    """
    cache_root = asset_dir or os.path.join(
        os.path.expanduser("~"), ".cache", "xuance", "assets", "unitree_g1"
    )
    os.makedirs(os.path.join(cache_root, "meshes"), exist_ok=True)
    urdf_path = os.path.join(cache_root, "g1_12dof.urdf")

    if not os.path.isfile(urdf_path) or os.path.getsize(urdf_path) == 0:
        _download_with_retry(f"{_UNITREE_G1_BASE_URL}/g1_12dof.urdf", urdf_path)

    with open(urdf_path, "r", encoding="utf-8") as f:
        urdf_text = f.read()

    meshes = sorted(set(re.findall(r"meshes/[^\"]+", urdf_text)))
    for rel_mesh in meshes:
        dst_mesh = os.path.join(cache_root, rel_mesh.replace("/", os.sep))
        if not os.path.isfile(dst_mesh) or os.path.getsize(dst_mesh) == 0:
            _download_with_retry(f"{_UNITREE_G1_BASE_URL}/{rel_mesh}", dst_mesh)

    return urdf_path


def _quat_rotate_inverse(q: torch.Tensor, v: torch.Tensor) -> torch.Tensor:
    """Rotate 3D vector ``v`` from world frame into body frame using ``(w, x, y, z)`` quaternion ``q``."""
    q_w = q[:, 0:1]
    q_vec = q[:, 1:4]
    a = v * (2.0 * q_w * q_w - 1.0)
    b = torch.cross(q_vec, v, dim=-1) * q_w * 2.0
    c = q_vec * torch.sum(q_vec * v, dim=-1, keepdim=True) * 2.0
    return a - b + c


def _joint_param(mapping: Dict[str, float], joint_name: str) -> float:
    for key, val in mapping.items():
        if key in joint_name:
            return float(val)
    raise KeyError(f"No gain/limit entry matches joint '{joint_name}'.")


class GenesisHumanoidEnv(NativeVecEnv):
    """GPU-native batched Unitree G1 12-DoF locomotion and push-recovery environment in Genesis.

    Supported ``env_id`` tasks:
        - ``"UnitreeG1-RunPush-v0"``: Dynamic forward running with periodic horizontal push recovery
          and optional high-speed visual projectile impact showcase.
        - ``"UnitreeG1-Stand-v0"``: Upright balance and push recovery at zero target velocity.
        - ``"UnitreeG1-Backflip-v0"``: Standing 360-degree backward somersault and stuck landing.
    """

    @classmethod
    def make_vec_env(cls, config: Any) -> "GenesisHumanoidEnv":
        return cls(config)

    def __init__(self, config: Any):
        gs_pkg = _require_genesis()
        self.config = config
        self.env_id = getattr(config, "env_id", None) or "UnitreeG1-RunPush-v0"
        self.is_backflip = "backflip" in self.env_id.lower()
        num_envs = int(getattr(config, "parallels", 1))
        default_ep_steps = 140 if self.is_backflip else 1000
        self.max_episode_steps = int(getattr(config, "max_episode_steps", default_ep_steps))
        self.env_seed = int(getattr(config, "env_seed", 1))

        req_device = str(getattr(config, "genesis_device", getattr(config, "device", "cuda:0"))).lower()
        use_cuda = ("cuda" in req_device) and torch.cuda.is_available()
        self.sim_device = torch.device("cuda:0" if use_cuda else "cpu")

        self.render_enabled = bool(getattr(config, "render", False))
        self.render_mode = getattr(config, "render_mode", "rgb_array")
        self.show_viewer = bool(getattr(config, "show_viewer", False))
        self.auto_reset = bool(getattr(config, "auto_reset", True))
        self.enable_projectile = bool(getattr(config, "enable_projectile", False))
        self.camera_res = tuple(getattr(config, "camera_res", (960, 540)))
        default_cam_offset = (1.45, -2.85, 1.15) if self.is_backflip else (2.25, -2.35, 1.28)
        default_lookat_offset = (-0.15, 0.0, 0.88) if self.is_backflip else (0.35, 0.0, 0.72)
        self.camera_offset = tuple(getattr(config, "camera_offset", default_cam_offset))
        self.camera_lookat_offset = tuple(getattr(config, "camera_lookat_offset", default_lookat_offset))

        # Task & control configuration
        self.dt = float(getattr(config, "sim_dt", 0.02))
        self.substeps = int(getattr(config, "sim_substeps", 4))
        self.gait_period = float(getattr(config, "gait_period", 0.72))
        self.base_height_target = float(getattr(config, "base_height_target", 0.78))

        if self.is_backflip:
            custom_scale = getattr(config, "action_scale", None)
            if custom_scale is not None:
                self.action_scale = torch.full(
                    (1, 12), float(custom_scale), dtype=torch.float32, device=self.sim_device
                )
            else:
                self.action_scale = torch.tensor(
                    _G1_BACKFLIP_ACTION_SCALE, dtype=torch.float32, device=self.sim_device
                ).unsqueeze(0)
        else:
            self.action_scale = float(getattr(config, "action_scale", 0.50))

        is_stand = "stand" in self.env_id.lower()
        default_vx_range = (0.0, 0.0) if (is_stand or self.is_backflip) else (0.8, 1.6)
        self.cmd_vx_range = tuple(getattr(config, "cmd_vx_range", default_vx_range))
        self.eval_cmd_vx = getattr(config, "eval_cmd_vx", None)

        self.push_robots = bool(getattr(config, "push_robots", not self.is_backflip))
        self.push_interval_s = float(getattr(config, "push_interval_s", 4.0))
        self.push_interval_steps = max(1, int(round(self.push_interval_s / self.dt)))
        self.max_push_vel_xy = float(getattr(config, "max_push_vel_xy", 1.0))

        self.obs_dim = 50
        self.act_dim = 12
        observation_space = spaces.Box(
            low=-np.inf, high=np.inf, shape=(self.obs_dim,), dtype=np.float32
        )
        action_space = spaces.Box(
            low=-1.0, high=1.0, shape=(self.act_dim,), dtype=np.float32
        )
        super().__init__(num_envs, observation_space, action_space)
        self.is_tensor_env = True

        # Initialize Genesis once per process
        if not getattr(gs_pkg, "_initialized", False):
            gs_pkg.init(
                backend=gs_pkg.cuda if use_cuda else gs_pkg.cpu,
                logging_level=getattr(config, "genesis_logging_level", "warning"),
                seed=self.env_seed,
            )

        urdf_path = ensure_unitree_g1_assets(getattr(config, "asset_dir", None))

        viewer_opts = None
        if self.show_viewer:
            viewer_opts = gs_pkg.options.ViewerOptions(
                camera_pos=(2.8, -2.8, 1.55),
                camera_lookat=(0.5, 0.0, 0.75),
                camera_fov=45,
                max_FPS=60,
            )

        self.scene = gs_pkg.Scene(
            sim_options=gs_pkg.options.SimOptions(dt=self.dt, substeps=self.substeps),
            viewer_options=viewer_opts,
            show_viewer=self.show_viewer,
        )
        self.plane = self.scene.add_entity(gs_pkg.morphs.Plane())
        self.robot = self.scene.add_entity(
            gs_pkg.morphs.URDF(
                file=urdf_path,
                pos=(0.0, 0.0, 0.80),
                merge_fixed_links=True,
            )
        )

        self.projectile = None
        if self.enable_projectile:
            self.projectile = self.scene.add_entity(
                gs_pkg.morphs.Sphere(radius=0.14, pos=(0.0, 0.0, -5.0)),
                material=gs_pkg.materials.Rigid(rho=120.0),
                surface=gs_pkg.surfaces.Default(
                    color=(0.95, 0.16, 0.12, 1.0),
                    roughness=0.25,
                ),
            )

        self.camera = None
        if self.render_enabled or (self.render_mode == "rgb_array" and getattr(config, "create_camera", False)):
            self.camera = self.scene.add_camera(
                res=self.camera_res,
                pos=self.camera_offset,
                lookat=self.camera_lookat_offset,
                fov=44,
                GUI=False,
            )

        env_spacing = (3.0, 3.0) if self.num_envs > 1 else (0.0, 0.0)
        self.scene.build(n_envs=self.num_envs, env_spacing=env_spacing)
        if self.show_viewer and getattr(self.scene, "viewer", None) is not None:
            self.scene.viewer.follow_entity(
                self.robot,
                fixed_axis=(None, None, 0.75),
                smoothing=0.35,
                fix_orientation=True,
            )

        # Resolve canonical 12 leg DOFs and foot link indices
        joint_by_name = {j.name: j for j in self.robot.joints}
        actuated_dofs: List[int] = []
        default_angles: List[float] = []
        kp_vals: List[float] = []
        kd_vals: List[float] = []
        torque_vals: List[float] = []
        kp_map = _G1_BACKFLIP_KP if self.is_backflip else _G1_KP
        kd_map = _G1_BACKFLIP_KD if self.is_backflip else _G1_KD
        torque_map = _G1_BACKFLIP_TORQUE_LIMITS if self.is_backflip else _G1_TORQUE_LIMITS
        for jname in _G1_ACTUATED_JOINTS:
            joint = joint_by_name[jname]
            actuated_dofs.extend(joint.dofs_idx_local)
            default_angles.append(_G1_DEFAULT_ANGLES[jname])
            kp_vals.append(_joint_param(kp_map, jname))
            kd_vals.append(_joint_param(kd_map, jname))
            torque_vals.append(_joint_param(torque_map, jname))

        self.actuated_dofs_idx = torch.tensor(actuated_dofs, dtype=torch.int64, device=self.sim_device)
        self.root_xy_dofs_idx = torch.tensor([0, 1], dtype=torch.int64, device=self.sim_device)
        self.default_dof_pos = torch.tensor(default_angles, dtype=torch.float32, device=self.sim_device)

        link_by_name = {l.name: idx for idx, l in enumerate(self.robot.links)}
        self.left_foot_idx = link_by_name["left_ankle_roll_link"]
        self.right_foot_idx = link_by_name["right_ankle_roll_link"]
        self.feet_indices = torch.tensor(
            [self.left_foot_idx, self.right_foot_idx], dtype=torch.int64, device=self.sim_device
        )

        # Apply Unitree G1 PD stiffness, damping, and effort limits
        self.robot.set_dofs_kp(
            torch.tensor(kp_vals, dtype=torch.float32, device=self.sim_device),
            dofs_idx_local=self.actuated_dofs_idx,
        )
        self.robot.set_dofs_kv(
            torch.tensor(kd_vals, dtype=torch.float32, device=self.sim_device),
            dofs_idx_local=self.actuated_dofs_idx,
        )
        lim_t = torch.tensor(torque_vals, dtype=torch.float32, device=self.sim_device)
        self.robot.set_dofs_force_range(-lim_t, lim_t, dofs_idx_local=self.actuated_dofs_idx)

        # Canonical init qpos: (base_pos[3], base_quat[4], 12 joint angles)
        self.init_qpos = torch.zeros((self.robot.n_qs,), dtype=torch.float32, device=self.sim_device)
        self.init_qpos[0:3] = torch.tensor([0.0, 0.0, 0.78], dtype=torch.float32, device=self.sim_device)
        self.init_qpos[3:7] = torch.tensor([1.0, 0.0, 0.0, 0.0], dtype=torch.float32, device=self.sim_device)
        self.init_qpos[7:] = self.default_dof_pos

        self.gravity_vec = torch.tensor([0.0, 0.0, -1.0], dtype=torch.float32, device=self.sim_device).repeat(
            self.num_envs, 1
        )
        cmd_scale_vals = [1.0, 1.0, 1.0] if self.is_backflip else [2.0, 2.0, 0.25]
        self.cmd_scale = torch.tensor(cmd_scale_vals, dtype=torch.float32, device=self.sim_device)
        self.hip_roll_yaw_idx = torch.tensor([1, 2, 7, 8], dtype=torch.int64, device=self.sim_device)
        self.left_leg_slice = slice(0, 6)
        self.right_leg_slice = slice(6, 12)
        self.leg_mirror_sign = torch.tensor(
            [1.0, -1.0, -1.0, 1.0, 1.0, -1.0], dtype=torch.float32, device=self.sim_device
        )

        # Allocate GPU state and XuanCe output buffers
        self.commands = torch.zeros((self.num_envs, 3), dtype=torch.float32, device=self.sim_device)
        self.last_actions = torch.zeros((self.num_envs, self.act_dim), dtype=torch.float32, device=self.sim_device)
        self.last_dof_vel = torch.zeros((self.num_envs, self.act_dim), dtype=torch.float32, device=self.sim_device)
        self.phase = torch.zeros((self.num_envs,), dtype=torch.float32, device=self.sim_device)
        self.backflip_angle = torch.zeros((self.num_envs,), dtype=torch.float32, device=self.sim_device)
        self.max_flip_angle = torch.zeros((self.num_envs,), dtype=torch.float32, device=self.sim_device)
        self.peak_height = torch.full((self.num_envs,), 0.78, dtype=torch.float32, device=self.sim_device)

        self.buf_obs = torch.zeros((self.num_envs, self.obs_dim), dtype=torch.float32, device=self.sim_device)
        self.buf_rewards = torch.zeros((self.num_envs,), dtype=torch.float32, device=self.sim_device)
        self.buf_terminated = torch.zeros((self.num_envs,), dtype=torch.bool, device=self.sim_device)
        self.buf_truncated = torch.zeros((self.num_envs,), dtype=torch.bool, device=self.sim_device)
        self._episode_step = torch.zeros((self.num_envs,), dtype=torch.int64, device=self.sim_device)
        self._episode_score = torch.zeros((self.num_envs,), dtype=torch.float32, device=self.sim_device)
        self.buf_info = [{"episode_step": 0, "episode_score": 0.0} for _ in range(self.num_envs)]

        # Projectile & tracking camera state (env 0 showcase)
        self._projectile_active = False
        self._projectile_impacted = False
        self._projectile_impulse_xy = torch.zeros(2, dtype=torch.float32, device=self.sim_device)
        self._projectile_flight_steps = 0
        self._impact_flash_steps = 0
        self._impact_count = 0
        self._fell_flag = False
        self._cam_smooth_pos = None
        self._cam_smooth_lookat = None

        self._rng = torch.Generator(device=self.sim_device)
        self._rng.manual_seed(self.env_seed)

        # Cached state tensors refreshed each step
        self.base_pos = torch.zeros((self.num_envs, 3), dtype=torch.float32, device=self.sim_device)
        self.base_quat = torch.zeros((self.num_envs, 4), dtype=torch.float32, device=self.sim_device)
        self.world_base_lin_vel = torch.zeros((self.num_envs, 3), dtype=torch.float32, device=self.sim_device)
        self.base_lin_vel = torch.zeros((self.num_envs, 3), dtype=torch.float32, device=self.sim_device)
        self.base_ang_vel = torch.zeros((self.num_envs, 3), dtype=torch.float32, device=self.sim_device)
        self.projected_gravity = torch.zeros((self.num_envs, 3), dtype=torch.float32, device=self.sim_device)
        self.dof_pos = torch.zeros((self.num_envs, self.act_dim), dtype=torch.float32, device=self.sim_device)
        self.dof_vel = torch.zeros((self.num_envs, self.act_dim), dtype=torch.float32, device=self.sim_device)

    @staticmethod
    def _backflip_reference(t: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Compute smooth 4-phase backflip reference (z_ref, theta_ref, omega_ref) for time ``t``."""
        t_crouch = 0.30
        t_launch_end = 0.50
        t_air_dur = 0.64
        t_flip_end = t_launch_end + t_air_dur
        two_pi = 2.0 * np.pi

        z_ref = torch.full_like(t, 0.78)
        theta_ref = torch.zeros_like(t)
        omega_ref = torch.zeros_like(t)

        # Phase 0: deep crouch (0.00 -> 0.30s, 0.78m -> 0.46m)
        crouch_mask = t < t_crouch
        s_c = torch.clamp(t / t_crouch, 0.0, 1.0)
        z_crouch = 0.78 - 0.32 * 0.5 * (1.0 - torch.cos(np.pi * s_c))
        z_ref = torch.where(crouch_mask, z_crouch, z_ref)

        # Phase 1: explosive upward & backward push-off (0.30 -> 0.50s)
        launch_mask = (t >= t_crouch) & (t < t_launch_end)
        s_l = torch.clamp((t - t_crouch) / (t_launch_end - t_crouch), 0.0, 1.0)
        z_launch = 0.46 + 0.42 * s_l
        th_launch = 0.25 * np.pi * s_l * s_l
        om_launch = (1.75 * np.pi / t_air_dur) * s_l
        z_ref = torch.where(launch_mask, z_launch, z_ref)
        theta_ref = torch.where(launch_mask, th_launch, theta_ref)
        omega_ref = torch.where(launch_mask, om_launch, omega_ref)

        # Phase 2: free-flight conservation of angular momentum (0.50 -> 1.14s)
        air_mask = (t >= t_launch_end) & (t <= t_flip_end)
        u = torch.clamp((t - t_launch_end) / t_air_dur, 0.0, 1.0)
        z_air = 0.84 + 0.48 * torch.sin(np.pi * u)
        th_air = 0.25 * np.pi + 1.75 * np.pi * u
        om_air = torch.full_like(t, 1.75 * np.pi / t_air_dur)
        z_ref = torch.where(air_mask, z_air, z_ref)
        theta_ref = torch.where(air_mask, th_air, theta_ref)
        omega_ref = torch.where(air_mask, om_air, omega_ref)

        # Phase 3: stick landing (> 1.14s)
        land_mask = t > t_flip_end
        theta_ref = torch.where(land_mask, torch.full_like(t, two_pi), theta_ref)
        return z_ref, theta_ref, omega_ref

    @staticmethod
    def _backflip_q_ref(t: torch.Tensor) -> torch.Tensor:
        """Compute symmetric physics-verified 12-DoF joint posture reference across the backflip."""
        q_ref = torch.zeros((t.shape[0], 12), dtype=t.dtype, device=t.device)
        hp = torch.full_like(t, -0.10)
        kn = torch.full_like(t, 0.30)
        an = torch.full_like(t, -0.20)

        m0 = t < 0.30
        s0 = torch.clamp(t / 0.30, 0.0, 1.0)
        hp = torch.where(m0, -0.10 + (-1.10) * s0, hp)
        kn = torch.where(m0, 0.30 + 1.80 * s0, kn)
        an = torch.where(m0, -0.20 + (-0.65) * s0, an)

        m1 = (t >= 0.30) & (t < 0.50)
        s1 = torch.clamp((t - 0.30) / 0.20, 0.0, 1.0)
        hp = torch.where(m1, -1.20 + 2.70 * s1, hp)
        kn = torch.where(m1, 2.10 + (-2.10) * s1, kn)
        an = torch.where(m1, -0.85 + 1.37 * s1, an)

        m2 = (t >= 0.50) & (t < 0.62)
        s2 = torch.clamp((t - 0.50) / 0.12, 0.0, 1.0)
        hp = torch.where(m2, 1.50 + (-3.80) * s2, hp)
        kn = torch.where(m2, 0.00 + 2.60 * s2, kn)
        an = torch.where(m2, 0.52 + (-0.92) * s2, an)

        m3 = (t >= 0.62) & (t < 0.94)
        hp = torch.where(m3, torch.full_like(t, -2.30), hp)
        kn = torch.where(m3, torch.full_like(t, 2.60), kn)
        an = torch.where(m3, torch.full_like(t, -0.40), an)

        m4 = (t >= 0.94) & (t <= 1.14)
        s4 = torch.clamp((t - 0.94) / 0.20, 0.0, 1.0)
        hp = torch.where(m4, -2.30 + 2.05 * s4, hp)
        kn = torch.where(m4, 2.60 + (-2.05) * s4, kn)
        an = torch.where(m4, -0.40 + 0.10 * s4, an)

        for side in (0, 6):
            q_ref[:, side + 0] = hp
            q_ref[:, side + 3] = kn
            q_ref[:, side + 4] = an
        return q_ref

    def _update_backflip_command_obs(self) -> None:
        if not self.is_backflip:
            return
        t_sec = self._episode_step.float() * self.dt
        z_ref, _, _ = self._backflip_reference(t_sec)
        self.commands[:, 0] = torch.clamp(t_sec / 2.80, 0.0, 1.0)
        self.commands[:, 1] = z_ref
        self.commands[:, 2] = self.backflip_angle / (2.0 * np.pi)
        self.phase = torch.clamp((t_sec - 0.30) / 0.84, 0.0, 1.0)

    def _sample_commands(self, env_ids: torch.Tensor) -> None:
        n = int(env_ids.numel())
        if n == 0:
            return
        if self.is_backflip:
            self.commands[env_ids] = 0.0
            return
        if self.eval_cmd_vx is not None:
            self.commands[env_ids, 0] = float(self.eval_cmd_vx)
            self.commands[env_ids, 1] = 0.0
            self.commands[env_ids, 2] = 0.0
            return
        vx_min, vx_max = self.cmd_vx_range
        if vx_max > vx_min:
            u = torch.rand((n,), generator=self._rng, device=self.sim_device)
            self.commands[env_ids, 0] = vx_min + (vx_max - vx_min) * u
        else:
            self.commands[env_ids, 0] = float(vx_min)
        self.commands[env_ids, 1] = 0.0
        self.commands[env_ids, 2] = 0.0

    def _refresh_state_tensors(self) -> None:
        self.base_pos = self.robot.get_pos()
        self.base_quat = self.robot.get_quat()
        self.world_base_lin_vel = self.robot.get_vel()
        self.base_lin_vel = _quat_rotate_inverse(self.base_quat, self.world_base_lin_vel)
        self.base_ang_vel = _quat_rotate_inverse(self.base_quat, self.robot.get_ang())
        self.projected_gravity = _quat_rotate_inverse(self.base_quat, self.gravity_vec)
        self.dof_pos = self.robot.get_dofs_position(dofs_idx_local=self.actuated_dofs_idx)
        self.dof_vel = self.robot.get_dofs_velocity(dofs_idx_local=self.actuated_dofs_idx)

    def _compute_observations(self) -> torch.Tensor:
        phase_angle = 2.0 * np.pi * self.phase
        sin_phase = torch.sin(phase_angle).unsqueeze(1)
        cos_phase = torch.cos(phase_angle).unsqueeze(1)
        return torch.cat(
            (
                self.base_lin_vel * 2.0,
                self.base_ang_vel * 0.25,
                self.projected_gravity,
                self.commands * self.cmd_scale,
                self.dof_pos - self.default_dof_pos,
                self.dof_vel * 0.05,
                self.last_actions,
                sin_phase,
                cos_phase,
            ),
            dim=-1,
        )

    def _compute_backflip_rewards_and_dones(self) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        t = self._episode_step.float() * self.dt
        z_ref, theta_ref, _ = self._backflip_reference(t)
        two_pi = 2.0 * np.pi
        omega_back = -self.base_ang_vel[:, 1]

        t_crouch = 0.30
        t_launch_end = 0.50
        t_flip_end = 1.14
        is_crouch = (t < t_crouch).float()
        is_launch = ((t >= t_crouch) & (t < t_launch_end)).float()
        is_air = ((t >= t_launch_end) & (t <= t_flip_end)).float()
        is_pre_land = (t <= t_flip_end).float()
        is_land = (t > t_flip_end).float()

        links_pos = self.robot.get_links_pos()
        feet_z = links_pos[:, self.feet_indices, 2]
        min_foot_z = torch.min(feet_z, dim=1).values
        contact_forces = self.robot.get_links_net_contact_force()
        both_feet_contact = (contact_forces[:, self.feet_indices, 2] > 5.0).all(dim=1).float()
        upright_err = torch.sum(torch.square(self.projected_gravity - self.gravity_vec), dim=1)

        # Physics-verified joint posture guidance (crouch -> hip-snap -> tight tuck -> untuck)
        q_ref = self._backflip_q_ref(t)
        q_ref_err = torch.sum(torch.square(self.dof_pos - q_ref), dim=1)
        rew_q_ref = 4.5 * torch.exp(-q_ref_err / 1.8) * is_pre_land

        # Phase 0 [0.00, 0.30s]: Deep crouch
        rew_crouch_z = 2.0 * torch.exp(-torch.square(self.base_pos[:, 2] - z_ref) / 0.025) * is_crouch
        rew_crouch_orient = 1.5 * torch.exp(-upright_err / 0.25) * is_crouch
        rew_crouch_alive = 0.5 * is_crouch

        # Phase 1 [0.30, 0.50s]: Explosive upward jump & backward pitch impulse (omega dominates)
        vz = self.world_base_lin_vel[:, 2]
        rew_launch_vz = (
            2.5 * torch.exp(-torch.square(vz - 2.7) / 1.5) + 0.8 * (torch.clamp(vz, 0.0, 3.0) / 3.0)
        ) * is_launch
        rew_launch_omega = 5.0 * (torch.clamp(omega_back, 0.0, 12.0) / 12.0) * is_launch
        rew_launch_z = 1.5 * torch.exp(-torch.square(self.base_pos[:, 2] - z_ref) / 0.08) * is_launch

        # Phase 2 [0.50, 1.14s]: Free-flight height, airborne feet clearance, spin, & orientation
        g_ref = torch.stack(
            (-torch.sin(theta_ref), torch.zeros_like(theta_ref), -torch.cos(theta_ref)),
            dim=-1,
        )
        g_err = torch.sum(torch.square(self.projected_gravity - g_ref), dim=1)

        rew_air_z = 2.5 * torch.exp(-torch.square(self.base_pos[:, 2] - z_ref) / 0.10) * is_air
        rew_feet_air = (
            1.5 * torch.clamp(min_foot_z / 0.14, 0.0, 1.0) + 1.5 * (min_foot_z > 0.14).float()
        ) * is_air
        rew_air_angle = 4.5 * torch.exp(-torch.square(self.backflip_angle - theta_ref) / 0.55) * is_air
        need_spin = (self.backflip_angle < (330.0 * np.pi / 180.0)).float()
        rew_air_spin = 2.5 * (torch.clamp(omega_back, 0.0, 14.0) / 14.0) * need_spin * is_air
        rew_air_orient = 2.5 * torch.exp(-g_err / 0.35) * is_air

        # Phase 3 [> 1.14s]: Strictly gated upright landing after full 360-degree flip
        flip_gate = torch.exp(-torch.square(self.backflip_angle - two_pi) / 0.45)
        vel_norm_sq = torch.sum(torch.square(self.world_base_lin_vel), dim=1)
        ang_norm_sq = torch.sum(torch.square(self.base_ang_vel), dim=1)
        q_default_err = torch.sum(torch.square(self.dof_pos - self.default_dof_pos), dim=1)

        land_core = (
            4.5 * torch.exp(-upright_err / 0.15)
            + 3.0 * torch.exp(-torch.square(self.base_pos[:, 2] - 0.78) / 0.03)
            + 3.5 * torch.exp(-vel_norm_sq / 0.25)
            + 2.0 * torch.exp(-ang_norm_sq / 0.6)
            + 2.0 * torch.exp(-q_default_err / 1.0)
            + 1.5 * both_feet_contact * (t > 1.30).float()
        )
        rew_land = is_land * flip_gate * (land_core + 1.5)

        # Planar symmetry & cleanliness penalties across all phases
        q_left = self.dof_pos[:, self.left_leg_slice]
        q_right_mirror = self.dof_pos[:, self.right_leg_slice] * self.leg_mirror_sign
        pen_sym = -1.2 * torch.sum(torch.square(q_left - q_right_mirror), dim=1)
        pen_roll_yaw = -0.3 * (torch.square(self.base_ang_vel[:, 0]) + torch.square(self.base_ang_vel[:, 2]))
        excess_vx = torch.clamp(torch.abs(self.world_base_lin_vel[:, 0]) - 0.65, min=0.0)
        excess_x = torch.clamp(torch.abs(self.base_pos[:, 0]) - 0.40, min=0.0)
        pen_drift = (
            -1.5 * torch.square(self.base_pos[:, 1])
            - 0.5 * torch.square(self.world_base_lin_vel[:, 1])
            - 2.0 * torch.square(excess_vx)
            - 1.5 * torch.square(excess_x)
        )
        pen_smooth = -0.008 * torch.sum(torch.square(self.actions_clipped - self.last_actions), dim=1) - 3e-4 * torch.sum(
            torch.square(self.dof_vel), dim=1
        )

        total_rew = (
            rew_q_ref
            + rew_crouch_z
            + rew_crouch_orient
            + rew_crouch_alive
            + rew_launch_vz
            + rew_launch_omega
            + rew_launch_z
            + rew_air_z
            + rew_feet_air
            + rew_air_angle
            + rew_air_spin
            + rew_air_orient
            + rew_land
            + pen_sym
            + pen_roll_yaw
            + pen_drift
            + pen_smooth
        )
        total_rew = torch.clamp(total_rew, min=0.0)

        pelvis_impact = torch.norm(contact_forces[:, 0, :], dim=-1) > 5.0
        bad_crouch = (t < 0.26) & (self.projected_gravity[:, 2] > -0.60)
        bad_landing = (t > 1.50) & ((self.projected_gravity[:, 2] > -0.65) | (self.base_pos[:, 2] < 0.42))

        terminated = (
            ((self._episode_step > 5) & pelvis_impact)
            | (self.base_pos[:, 2] < 0.26)
            | (torch.abs(self.projected_gravity[:, 1]) > 0.80)
            | bad_crouch
            | bad_landing
            | torch.isnan(self.base_pos).any(dim=1)
            | torch.isnan(self.dof_pos).any(dim=1)
        )
        truncated = (self._episode_step >= self.max_episode_steps) & (~terminated)
        return total_rew, terminated, truncated

    def _compute_rewards_and_dones(self) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        if self.is_backflip:
            return self._compute_backflip_rewards_and_dones()
        # Velocity tracking (narrow sharp peak + wide basin gradient for strong forward drive)
        lin_vel_error = torch.sum(torch.square(self.commands[:, :2] - self.base_lin_vel[:, :2]), dim=1)
        vx_error = torch.square(self.commands[:, 0] - self.base_lin_vel[:, 0])
        ang_vel_error = torch.square(self.commands[:, 2] - self.base_ang_vel[:, 2])
        rew_track_lin = 2.8 * torch.exp(-lin_vel_error / 0.40) + 0.6 * torch.exp(-vx_error / 1.0)
        rew_track_ang = 0.25 * torch.exp(-ang_vel_error / 0.25)

        # Posture & stability
        rew_alive = torch.full((self.num_envs,), 0.12, dtype=torch.float32, device=self.sim_device)
        rew_orientation = -1.5 * torch.sum(torch.square(self.projected_gravity[:, :2]), dim=1)
        rew_base_height = -10.0 * torch.square(self.base_pos[:, 2] - self.base_height_target)
        rew_lin_vel_z = -1.5 * torch.square(self.base_lin_vel[:, 2])
        rew_ang_vel_xy = -0.05 * torch.sum(torch.square(self.base_ang_vel[:, :2]), dim=1)

        # Leg coordination, gait phase & smoothness
        rew_hip = -1.0 * torch.sum(torch.square(self.dof_pos[:, self.hip_roll_yaw_idx]), dim=1)
        rew_dof_vel = -1e-3 * torch.sum(torch.square(self.dof_vel), dim=1)
        dof_acc = (self.dof_vel - self.last_dof_vel) / self.dt
        rew_dof_acc = -2.5e-7 * torch.sum(torch.square(dof_acc), dim=1)
        rew_action_rate = -0.015 * torch.sum(torch.square(self.actions_clipped - self.last_actions), dim=1)

        # Rhythmic bipedal gait contact & swing clearance
        links_pos = self.robot.get_links_pos()
        feet_pos = links_pos[:, self.feet_indices, :]
        contact_forces = self.robot.get_links_net_contact_force()
        feet_contact = contact_forces[:, self.feet_indices, 2] > 1.0

        phase_left = self.phase
        phase_right = (self.phase + 0.5) % 1.0
        leg_phase = torch.stack([phase_left, phase_right], dim=1)
        is_stance = leg_phase < 0.55
        moving = (torch.abs(self.commands[:, 0]) > 0.2).float()

        # Reward matching contact phase and lifting swing foot
        contact_match = (feet_contact == is_stance).float().sum(dim=1)
        rew_contact = 0.25 * contact_match * moving
        swing_target_z = 0.09
        swing_err = torch.square(feet_pos[:, :, 2] - swing_target_z) * (~is_stance).float() * (~feet_contact).float()
        rew_swing = -5.0 * torch.sum(swing_err, dim=1) * moving

        # Mild foot separation guard to avoid self-crossing
        feet_y_dist = torch.abs(feet_pos[:, 0, 1] - feet_pos[:, 1, 1])
        rew_feet_sep = -2.0 * torch.clamp(0.14 - feet_y_dist, min=0.0)

        total_rew = (
            rew_track_lin
            + rew_track_ang
            + rew_alive
            + rew_orientation
            + rew_base_height
            + rew_lin_vel_z
            + rew_ang_vel_xy
            + rew_hip
            + rew_dof_vel
            + rew_dof_acc
            + rew_action_rate
            + rew_contact
            + rew_swing
            + rew_feet_sep
        )
        total_rew = torch.clamp(total_rew, min=0.0)

        terminated = (
            (self.projected_gravity[:, 2] > -0.5)
            | (self.base_pos[:, 2] < 0.42)
            | (self.base_pos[:, 2] > 1.35)
            | torch.isnan(self.base_pos).any(dim=1)
            | torch.isnan(self.dof_pos).any(dim=1)
        )
        truncated = (self._episode_step >= self.max_episode_steps) & (~terminated)
        return total_rew, terminated, truncated

    def _reset_idx(self, env_ids: torch.Tensor) -> None:
        n = int(env_ids.numel())
        if n == 0:
            return
        qpos_batch = self.init_qpos.unsqueeze(0).repeat(n, 1)
        # Small initial joint perturbation during training for robustness
        if not self.is_backflip and self.eval_cmd_vx is None and not self.enable_projectile:
            noise = (torch.rand((n, self.act_dim), generator=self._rng, device=self.sim_device) - 0.5) * 0.08
            qpos_batch[:, 7:] += noise

        self.robot.set_qpos(qpos_batch, envs_idx=env_ids, zero_velocity=True)
        self.robot.zero_all_dofs_velocity(envs_idx=env_ids)

        self._sample_commands(env_ids)
        self.last_actions[env_ids] = 0.0
        self.last_dof_vel[env_ids] = 0.0
        self.backflip_angle[env_ids] = 0.0
        self.max_flip_angle[env_ids] = 0.0
        self.peak_height[env_ids] = 0.78
        if not self.is_backflip and self.eval_cmd_vx is None and not self.enable_projectile:
            self.phase[env_ids] = torch.rand((n,), generator=self._rng, device=self.sim_device)
        else:
            self.phase[env_ids] = 0.0

        self._episode_step[env_ids] = 0
        self._episode_score[env_ids] = 0.0

    def reset(self):
        all_ids = torch.arange(self.num_envs, dtype=torch.int64, device=self.sim_device)
        self._reset_idx(all_ids)
        if self.projectile is not None:
            self._park_projectile()
        self._impact_flash_steps = 0
        self._impact_count = 0
        self._fell_flag = False
        self._cam_smooth_pos = None
        self._cam_smooth_lookat = None

        self._refresh_state_tensors()
        self._update_backflip_command_obs()
        self.buf_obs.copy_(self._compute_observations())
        self.buf_terminated.zero_()
        self.buf_truncated.zero_()
        self.buf_rewards.zero_()
        self.buf_info = [{"episode_step": 0, "episode_score": 0.0} for _ in range(self.num_envs)]
        return self.buf_obs.clone(), [dict(info) for info in self.buf_info]

    def _park_projectile(self) -> None:
        if self.projectile is None:
            return
        self.projectile.set_pos(
            torch.tensor([[0.0, 0.0, -5.0]], dtype=torch.float32, device=self.sim_device),
            zero_velocity=True,
        )
        self._projectile_active = False
        self._projectile_impacted = False
        self._projectile_flight_steps = 0

    def launch_projectile(
        self,
        speed: float = 7.8,
        side: Optional[str] = None,
        impulse_xy: float = 0.35,
    ) -> None:
        """Launch a visible crimson sphere toward env-0 G1 and impart a synchronized push impulse."""
        if self.projectile is None:
            return
        base_p = self.base_pos[0].detach()
        base_v = self.robot.get_vel()[0].detach()

        if side is None:
            side_sign = 1.0 if (self._impact_count % 2 == 0) else -1.0
        elif side == "left":
            side_sign = 1.0
        else:
            side_sign = -1.0

        # Intercept point slightly ahead along robot's current trajectory
        distance = 2.3
        flight_t = distance / max(speed, 1.0)
        target = torch.tensor(
            [
                float(base_p[0] + base_v[0] * flight_t * 0.75),
                float(base_p[1] + base_v[1] * flight_t * 0.75),
                float(torch.clamp(base_p[2], 0.55, 0.92)),
            ],
            dtype=torch.float32,
            device=self.sim_device,
        )
        spawn = torch.tensor(
            [
                float(target[0] + 0.95),
                float(target[1] + side_sign * 2.1),
                float(target[2] + 0.08),
            ],
            dtype=torch.float32,
            device=self.sim_device,
        )
        delta = target - spawn
        horiz_dir = delta / (torch.norm(delta) + 1e-6)
        # Compensate gravity drop so the projectile hits torso level cleanly
        vz_comp = 0.5 * 9.81 * flight_t
        vel = torch.tensor(
            [
                float(horiz_dir[0] * speed),
                float(horiz_dir[1] * speed),
                float(horiz_dir[2] * speed + vz_comp),
            ],
            dtype=torch.float32,
            device=self.sim_device,
        )
        self.projectile.set_pos(spawn.unsqueeze(0), zero_velocity=True)
        self.projectile.set_dofs_velocity(
            vel.unsqueeze(0),
            dofs_idx_local=torch.tensor([0, 1, 2], dtype=torch.int64, device=self.sim_device),
        )
        xy_dir = delta[:2] / (torch.norm(delta[:2]) + 1e-6)
        self._projectile_impulse_xy = xy_dir * float(impulse_xy)
        self._projectile_active = True
        self._projectile_impacted = False
        self._projectile_flight_steps = 0

    def _step_projectile(self) -> None:
        if not self._projectile_active or self.projectile is None:
            return
        self._projectile_flight_steps += 1
        ball_p = self.projectile.get_pos()[0]
        torso_p = self.base_pos[0]
        dist_xy = float(torch.norm(ball_p[:2] - torso_p[:2]).item())
        if not self._projectile_impacted and dist_xy < 0.48:
            # Apply calibrated horizontal push velocity impulse at impact moment
            env0_id = torch.tensor([0], dtype=torch.int64, device=self.sim_device)
            cur_vel = self.robot.get_vel()[0:1, :2]
            new_vel = cur_vel + self._projectile_impulse_xy.unsqueeze(0)
            self.robot.set_dofs_velocity(
                new_vel,
                dofs_idx_local=self.root_xy_dofs_idx,
                envs_idx=env0_id,
                skip_forward=True,
            )
            self._projectile_impacted = True
            self._impact_flash_steps = 25
            self._impact_count += 1
        elif self._projectile_flight_steps > 45:
            self._park_projectile()

    def _apply_random_pushes(self) -> None:
        if not self.push_robots or self.enable_projectile or self.max_push_vel_xy <= 0.0:
            return
        eligible = self._episode_step > 35
        prob = 1.0 / float(self.push_interval_steps)
        draw = torch.rand((self.num_envs,), generator=self._rng, device=self.sim_device) < prob
        push_ids = torch.nonzero(eligible & draw, as_tuple=False).flatten()
        if push_ids.numel() == 0:
            return
        delta_xy = (
            torch.rand((int(push_ids.numel()), 2), generator=self._rng, device=self.sim_device) * 2.0 - 1.0
        ) * self.max_push_vel_xy
        cur_xy = self.robot.get_vel(envs_idx=push_ids)[:, :2]
        self.robot.set_dofs_velocity(
            cur_xy + delta_xy,
            dofs_idx_local=self.root_xy_dofs_idx,
            envs_idx=push_ids,
            skip_forward=True,
        )

    def step_wait(self):
        if isinstance(self.actions, torch.Tensor):
            act_t = self.actions.to(device=self.sim_device, dtype=torch.float32)
        else:
            act_t = torch.as_tensor(np.asarray(self.actions), dtype=torch.float32, device=self.sim_device)
        if act_t.ndim == 1:
            act_t = act_t.unsqueeze(0)

        self.actions_clipped = torch.clamp(act_t, -1.0, 1.0)
        target_q = self.default_dof_pos.unsqueeze(0) + self.action_scale * self.actions_clipped
        self.robot.control_dofs_position(target_q, dofs_idx_local=self.actuated_dofs_idx)

        self._apply_random_pushes()
        self.scene.step()
        self._step_projectile()
        if self._impact_flash_steps > 0:
            self._impact_flash_steps -= 1

        self.last_dof_vel.copy_(self.dof_vel)
        self._refresh_state_tensors()
        self._episode_step += 1
        if self.is_backflip:
            self.backflip_angle += -self.base_ang_vel[:, 1] * self.dt
            self.max_flip_angle = torch.maximum(self.max_flip_angle, self.backflip_angle)
            self.peak_height = torch.maximum(self.peak_height, self.base_pos[:, 2])
            self._update_backflip_command_obs()
        else:
            self.phase = ((self._episode_step.float() * self.dt) % self.gait_period) / self.gait_period

        rew, terminated, truncated = self._compute_rewards_and_dones()
        self._episode_score += rew
        self.buf_rewards.copy_(rew)
        self.buf_terminated.copy_(terminated)
        self.buf_truncated.copy_(truncated)
        self._fell_flag = bool(terminated[0].item())

        done_mask = terminated | truncated
        done_ids = torch.nonzero(done_mask, as_tuple=False).flatten()

        obs_next = self._compute_observations()
        self.last_actions.copy_(self.actions_clipped)

        if done_ids.numel() > 0 and self.auto_reset:
            done_list = done_ids.cpu().tolist()
            ep_steps = self._episode_step[done_ids].cpu().tolist()
            ep_scores = self._episode_score[done_ids].cpu().tolist()
            ep_flips = (self.max_flip_angle[done_ids] * (180.0 / np.pi)).cpu().tolist()
            ep_peaks = self.peak_height[done_ids].cpu().tolist()

            self._reset_idx(done_ids)
            self._refresh_state_tensors()
            self._update_backflip_command_obs()
            reset_obs_all = self._compute_observations()

            # Return terminal obs in obs_next for non-reset views while updating buf_obs to reset_obs
            self.buf_obs.copy_(obs_next)
            self.buf_obs[done_ids] = reset_obs_all[done_ids]
            for idx, env_i in enumerate(done_list):
                self.buf_info[env_i] = {
                    "episode_step": int(ep_steps[idx]),
                    "episode_score": float(ep_scores[idx]),
                    "max_flip_deg": float(ep_flips[idx]),
                    "peak_height": float(ep_peaks[idx]),
                    "reset_obs": reset_obs_all[env_i].clone(),
                }
        else:
            self.buf_obs.copy_(obs_next)
            if done_ids.numel() > 0:
                for env_i in done_ids.cpu().tolist():
                    self.buf_info[env_i] = {
                        "episode_step": int(self._episode_step[env_i].item()),
                        "episode_score": float(self._episode_score[env_i].item()),
                        "max_flip_deg": float(self.max_flip_angle[env_i].item() * (180.0 / np.pi)),
                        "peak_height": float(self.peak_height[env_i].item()),
                        "reset_obs": obs_next[env_i].clone(),
                    }

        self.waiting = False
        return (
            obs_next,
            self.buf_rewards,
            self.buf_terminated,
            self.buf_truncated,
            self.buf_info,
        )

    def get_telemetry(self) -> Dict[str, Any]:
        """Return live physical telemetry for env 0 (used by demo HUD overlays)."""
        step0 = int(self._episode_step[0].item())
        t0 = step0 * self.dt
        flip_deg = float(self.backflip_angle[0].item() * (180.0 / np.pi))
        max_flip_deg = float(self.max_flip_angle[0].item() * (180.0 / np.pi))
        peak_h = float(self.peak_height[0].item())
        if t0 < 0.30:
            phase_name = "CROUCH"
        elif t0 < 0.50:
            phase_name = "LAUNCH"
        elif t0 <= 1.14:
            phase_name = "360 FLIP"
        else:
            phase_name = "LANDED!"
        landed_clean = (
            self.is_backflip
            and (not self._fell_flag)
            and max_flip_deg >= 310.0
            and float(self.projected_gravity[0, 2].item()) < -0.75
            and t0 >= 1.35
        )
        return {
            "step": step0,
            "episode_score": float(self._episode_score[0].item()),
            "vx": float(self.base_lin_vel[0, 0].item()),
            "vy": float(self.base_lin_vel[0, 1].item()),
            "cmd_vx": float(self.commands[0, 0].item()),
            "height": float(self.base_pos[0, 2].item()),
            "impact_active": self._impact_flash_steps > 0,
            "impact_count": int(self._impact_count),
            "fell": bool(self._fell_flag),
            "flip_angle_deg": flip_deg,
            "max_flip_deg": max_flip_deg,
            "peak_height": peak_h,
            "phase_name": phase_name,
            "landed_clean": landed_clean,
        }

    def render(self, mode: str = "rgb_array"):
        if self.camera is None:
            return [None for _ in range(self.num_envs)]
        p0 = self.base_pos[0].detach().cpu().numpy()
        target_pos = np.array(
            [p0[0] + self.camera_offset[0], p0[1] + self.camera_offset[1], self.camera_offset[2]],
            dtype=np.float32,
        )
        target_lookat = np.array(
            [p0[0] + self.camera_lookat_offset[0], p0[1] + self.camera_lookat_offset[1], self.camera_lookat_offset[2]],
            dtype=np.float32,
        )
        if self._cam_smooth_pos is None:
            self._cam_smooth_pos = target_pos
            self._cam_smooth_lookat = target_lookat
        else:
            alpha = 0.22
            self._cam_smooth_pos = (1.0 - alpha) * self._cam_smooth_pos + alpha * target_pos
            self._cam_smooth_lookat = (1.0 - alpha) * self._cam_smooth_lookat + alpha * target_lookat

        self.camera.set_pose(
            pos=tuple(self._cam_smooth_pos.tolist()),
            lookat=tuple(self._cam_smooth_lookat.tolist()),
        )
        rgb, _, _, _ = self.camera.render(rgb=True, depth=False, segmentation=False, normal=False)
        rgb_np = np.asarray(rgb)
        if rgb_np.dtype != np.uint8:
            rgb_np = np.clip(rgb_np * 255.0 if rgb_np.max() <= 1.0 else rgb_np, 0, 255).astype(np.uint8)
        return [rgb_np]

    def close_extras(self):
        self.camera = None
        self.projectile = None
        self.robot = None
        self.scene = None
