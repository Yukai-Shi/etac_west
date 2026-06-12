"""Task E 抓取-放置状态机和抓取姿态计算。"""

import torch
from isaaclab.utils.math import matrix_from_quat, quat_from_matrix

from .config import (
    STEPS, STATE_ORDER,
    CARRY_Z, PLACE_HEIGHT, PRE_GRASP_CLEARANCE,
    OBJECT_GRASP_Z_OFFSET, OBJECT_GRASP_XY_OFFSET,
    OBJECT_CARRY_Z, OBJECT_DESCEND_ALIGN_Z, OBJECT_PLACE_HEIGHT, OBJECT_PLACE_XY_OFFSET,
    OBJECT_STEPS, OBJECT_PRE_GRASP_ALIGN_QUAT,
    OBJECT_FORCE_DEFAULT_QUAT_STATES, OBJECT_YAW_ONLY_GRASP_QUAT,
    RETRACT_POS_X, RETRACT_POS_Y,
    GRASP_Z_OFFSET,
    BASKET_CENTER_X, BASKET_CENTER_Y,
    DEFAULT_PLACE_QUAT_W,
)


def _build_grasp_matrix(long_axis: torch.Tensor, grip_z: torch.Tensor) -> torch.Tensor:
    """根据物体长轴构造右手系夹爪姿态矩阵。

    Piper 夹爪开合方向按本脚本约定是末端局部 Y 轴，所以局部 Y 轴要尽量
    垂直于物体长轴；局部 Z 轴保持朝下，用来保证 top-down 抓取。
    """
    jaw_dir   = torch.linalg.cross(long_axis, grip_z)   # ⊥ long_axis, in XY plane
    jaw_dir   = jaw_dir / jaw_dir.norm().clamp(min=1e-6)
    align_dir = torch.linalg.cross(jaw_dir, grip_z)     # ∥ long_axis
    align_dir = align_dir / align_dir.norm().clamp(min=1e-6)
    return torch.stack([align_dir, jaw_dir, grip_z], dim=1)   # (3, 3)


def _yaw_only_from_default(default_quat: torch.Tensor, long_axis: torch.Tensor) -> torch.Tensor:
    # 保持默认 top-down 的垂直轴不变，只绕世界 Z 轴调整 yaw。
    # 这样末端“箭头/法向”始终像默认姿态一样垂直向下。
    yaw = torch.atan2(long_axis[1], long_axis[0])
    half = yaw * 0.5
    yaw_quat = torch.stack([
        torch.cos(half),
        torch.zeros_like(half),
        torch.zeros_like(half),
        torch.sin(half),
    ])
    w1, x1, y1, z1 = yaw_quat
    w2, x2, y2, z2 = default_quat
    return torch.stack([
        w1 * w2 - x1 * x2 - y1 * y2 - z1 * z2,
        w1 * x2 + x1 * w2 + y1 * z2 - z1 * y2,
        w1 * y2 - x1 * z2 + y1 * w2 + z1 * x2,
        w1 * z2 + x1 * y2 - y1 * x2 + z1 * w2,
    ])


def compute_grasp_quat(obj_quat_w: torch.Tensor, device: str, yaw_only: bool = False) -> torch.Tensor:
    """计算物体对应的 top-down 抓取四元数。

    先从物体姿态里找最接近桌面平面的轴作为“长轴”，再让夹爪开口方向和
    这个长轴错开。`yaw_only=True` 时，只在默认垂直向下姿态上绕世界 Z 轴转，
    避免末端法线/箭头变斜。
    """
    R_obj        = matrix_from_quat(obj_quat_w.unsqueeze(0)).squeeze(0)   # (3, 3)
    grip_z       = torch.tensor([0.0, 0.0, -1.0], device=device)
    default_quat = torch.tensor(DEFAULT_PLACE_QUAT_W, dtype=torch.float32, device=device)

    # Project each object column-axis onto XY plane; keep the most horizontal one(s)
    norms, axes_xy = [], []
    for col in range(3):
        ax = torch.tensor([R_obj[0, col].item(), R_obj[1, col].item(), 0.0], device=device)
        norms.append(ax.norm().item())
        axes_xy.append(ax)

    best_norm  = max(norms)
    candidates = [
        axes_xy[c] / max(norms[c], 1e-6)
        for c in range(3)
        if norms[c] >= best_norm - 1e-3
    ]

    # Among candidates, pick the one whose grasp frame is closest to the default orientation
    best_cos  = -2.0
    long_axis = candidates[0]
    for cand in candidates:
        q_cand  = quat_from_matrix(_build_grasp_matrix(cand, grip_z).unsqueeze(0)).squeeze(0)
        cos_sim = torch.abs((q_cand * default_quat).sum()).item()
        if cos_sim > best_cos:
            best_cos  = cos_sim
            long_axis = cand

    if yaw_only:
        return _yaw_only_from_default(default_quat, long_axis)

    R_grip = _build_grasp_matrix(long_axis, grip_z)                  # (3, 3)
    return quat_from_matrix(R_grip.unsqueeze(0)).squeeze(0)           # (4,) w,x,y,z


class PickPlaceStateMachine:
    """多物体抓取-放置状态机。"""

    def __init__(self, object_indices: list[int], device: str):
        self._obj_indices = object_indices
        self._device      = device
        self._grasp_quat_cache: dict[int, torch.Tensor] = {}
        self.reset()

    def reset(self) -> None:
        self._ptr             = 0
        self._state_idx       = 0
        self._count           = 0
        self.done             = False
        self._cached_obj_pos: torch.Tensor | None = None
        self._grasp_quat_cache.clear()

    def set_grasp_quat(self, obj_idx: int, obj_quat_w: torch.Tensor) -> None:
        """提前计算并缓存某个物体的抓取四元数。"""
        yaw_only = OBJECT_YAW_ONLY_GRASP_QUAT.get(obj_idx, False)
        self._grasp_quat_cache[obj_idx] = compute_grasp_quat(obj_quat_w, self._device, yaw_only=yaw_only)

    def grasp_quat_for(self, obj_idx: int) -> torch.Tensor | None:
        # 采集器用它在正式录制前先把末端摆到当前物体的抓取姿态。
        return self._grasp_quat_cache.get(obj_idx)

    def tick(self, obj_pos: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, str]:
        """走一帧状态机，返回目标位置、目标姿态和夹爪命令。

        现在不使用 ALIGN_DOWN 等待循环；如果某个阶段步数是 0，会直接跳过。
        """
        s = self.state
        d = self._device

        # 跳过未启用的 0 步状态。比如 ALIGN_DOWN 默认 0 步，只有 obj1 配置后才生效。
        while self._steps_for_state(s) <= 0:
            self._advance_state()
            s = self.state

        # DESCEND_ALIGN 结束后缓存抓取 XY；后续 REACH/CLOSE/LIFT 使用同一个点，形成真正的直上直下。
        if s == "REACH" and self._count == 0:
            self._cached_obj_pos = obj_pos.clone()
        if s in ("REACH", "CLOSE", "LIFT") and self._cached_obj_pos is not None:
            obj_pos = self._cached_obj_pos

        ee_pos, gripper = self._get_target_pos_gripper(s, obj_pos, d)
        ee_quat         = self._get_target_quat(s, d)

        self._count += 1
        if self._count >= self._steps_for_state(s):
            self._advance_state()

        return ee_pos, ee_quat, gripper

    # ------------------------------------------------------------------ #
    # 状态机属性
    # ------------------------------------------------------------------ #

    @property
    def state(self) -> str:
        return STATE_ORDER[self._state_idx]

    @property
    def current_object_key(self) -> str:
        return f"object_{self._obj_indices[self._ptr]}"

    @property
    def current_object_index(self) -> int:
        # 当前正在抓取的物体编号。用它读取 config.py 里的分物体覆盖参数。
        return self._obj_indices[min(self._ptr, len(self._obj_indices) - 1)]

    # ------------------------------------------------------------------ #
    # 内部辅助函数
    # ------------------------------------------------------------------ #

    def _steps_for_state(self, state: str) -> int:
        # 某个物体可以单独覆盖某些阶段的持续步数；未覆盖时使用全局 STEPS。
        return OBJECT_STEPS.get(self.current_object_index, {}).get(state, STEPS[state])

    def _advance_state(self) -> None:
        # 推进到下一个状态；完成一个物体后，从下一个物体的 PRE_GRASP 开始。
        self._count = 0
        if self.state == "RETRACT":
            self._ptr += 1
            self._cached_obj_pos = None
            if self._ptr >= len(self._obj_indices):
                self.done = True
                return
            self._state_idx = STATE_ORDER.index("PRE_GRASP")
        else:
            self._state_idx += 1

    def _get_target_pos_gripper(
        self, s: str, obj_pos: torch.Tensor, d: str
    ) -> tuple[torch.Tensor, str]:
        obj_idx = self.current_object_index
        # 这些参数都支持按物体编号覆盖，方便单独调 obj1/obj2 而不影响 obj3。
        grasp_z_offset = OBJECT_GRASP_Z_OFFSET.get(obj_idx, GRASP_Z_OFFSET)
        grasp_dx, grasp_dy = OBJECT_GRASP_XY_OFFSET.get(obj_idx, (0.0, 0.0))
        carry_z = OBJECT_CARRY_Z.get(obj_idx, CARRY_Z)
        descend_align_z = OBJECT_DESCEND_ALIGN_Z.get(
            obj_idx,
            max(float(obj_pos[2] + PRE_GRASP_CLEARANCE), float(obj_pos[2] + grasp_z_offset + 0.08)),
        )
        place_height = OBJECT_PLACE_HEIGHT.get(obj_idx, PLACE_HEIGHT)
        place_dx, place_dy = OBJECT_PLACE_XY_OFFSET.get(obj_idx, (0.0, 0.0))
        place_x = BASKET_CENTER_X + place_dx
        place_y = BASKET_CENTER_Y + place_dy

        # 抓取中心来自物体 root_pos_w；这里叠加 per-object XY 偏移。
        grasp_pos = obj_pos.clone()
        grasp_pos[0] += grasp_dx
        grasp_pos[1] += grasp_dy

        if s == "INIT":
            return torch.tensor([RETRACT_POS_X, RETRACT_POS_Y, CARRY_Z], device=d), "open"
        elif s == "PRE_GRASP":
            p = grasp_pos.clone(); p[2] = carry_z
            return p, "open"
        elif s == "DESCEND_ALIGN":
            # 第一段下降：保持在物体上方的安全高度，允许 XY 继续靠近抓取点。
            # 这一段主要给 IK 追 top-down 姿态留空间；真正锁 XY 的直下探从 REACH 开始。
            p = grasp_pos.clone()
            p[2] = descend_align_z
            return p, "open"
        elif s == "ALIGN_DOWN":
            # 到物体上方后，原地保持一段时间，让末端姿态先稳定成 top-down，再开始下探。
            p = grasp_pos.clone(); p[2] = carry_z
            return p, "open"
        elif s == "REACH":
            p = grasp_pos.clone(); p[2] += grasp_z_offset
            return p, "open"
        elif s == "CLOSE":
            p = grasp_pos.clone(); p[2] += grasp_z_offset
            return p, "close"
        elif s == "LIFT":
            p = grasp_pos.clone(); p[2] = carry_z
            return p, "close"
        elif s == "TRANSPORT":
            return torch.tensor([place_x, place_y, carry_z], device=d), "close"
        elif s == "PLACE":
            return torch.tensor([place_x, place_y, place_height], device=d), "close"
        elif s == "OPEN":
            return torch.tensor([place_x, place_y, place_height], device=d), "open"
        elif s == "LIFT_RETRACT":
            return torch.tensor([place_x, place_y, carry_z], device=d), "open"
        elif s == "RETRACT":
            return torch.tensor([RETRACT_POS_X, RETRACT_POS_Y, CARRY_Z], device=d), "open"
        else:
            raise ValueError(f"Unknown state: {s}")

    def _get_target_quat(self, s: str, d: str) -> torch.Tensor:
        default_quat = torch.tensor(DEFAULT_PLACE_QUAT_W, dtype=torch.float32, device=d)
        # 有些物体不适合斜着插入。这里可强制指定阶段保持默认 top-down 姿态。
        if s in OBJECT_FORCE_DEFAULT_QUAT_STATES.get(self.current_object_index, ()):
            return default_quat

        # 抓取前后的这些阶段都使用同一个抓取姿态。DESCEND_ALIGN 允许真实机械臂在安全高度追姿态；
        # REACH 开始后主要做固定 XY 的垂直下探。
        grasp_states = {"INIT", "PRE_GRASP", "DESCEND_ALIGN", "ALIGN_DOWN", "REACH", "CLOSE", "LIFT"}
        if OBJECT_PRE_GRASP_ALIGN_QUAT.get(self.current_object_index, False):
            grasp_states.add("PRE_GRASP")
        if s in grasp_states:
            return self._grasp_quat_cache.get(self.current_object_index, default_quat)
        return default_quat
