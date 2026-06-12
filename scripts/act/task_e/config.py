"""Task E demo-collection constants.
"""

from atec_rl_lab.tasks.task_e.env_cfg import (
    BASKET_CENTER_X, BASKET_CENTER_Y,
    TABLE_CENTER_X, TABLE_CENTER_Y, TABLE_TOP_Z, TABLE_HALF_X,
    BASKET_EXCL_HALF_X, BASKET_EXCL_HALF_Y,
)

__all__ = [
    "BASKET_CENTER_X", "BASKET_CENTER_Y",
    "TABLE_CENTER_X", "TABLE_CENTER_Y", "TABLE_TOP_Z", "TABLE_HALF_X",
    "BASKET_EXCL_HALF_X", "BASKET_EXCL_HALF_Y",
    # robot
    "EE_BODY_NAME", "ARM_JOINT_NAMES", "GRIPPER_JOINT_NAMES",
    "GRIPPER_OPEN_POS", "GRIPPER_CLOSE_POS", "ACTION_SCALE",
    # state machine
    "STEPS", "STATE_ORDER",
    # geometry
    "PRE_GRASP_CLEARANCE", "GRASP_Z_OFFSET",
    "CARRY_Z", "PLACE_HEIGHT",
    "OBJECT_GRASP_Z_OFFSET", "OBJECT_GRASP_XY_OFFSET",
    "OBJECT_CARRY_Z", "OBJECT_DESCEND_ALIGN_Z", "OBJECT_PLACE_HEIGHT", "OBJECT_PLACE_XY_OFFSET",
    "OBJECT_STEPS", "OBJECT_PRE_GRASP_ALIGN_QUAT",
    "OBJECT_FORCE_DEFAULT_QUAT_STATES", "OBJECT_YAW_ONLY_GRASP_QUAT",
    "RETRACT_POS_X", "RETRACT_POS_Y",
    "DEFAULT_PLACE_QUAT_W",
    # success check
    "BASKET_IN_X", "BASKET_IN_Y",
    # spawn regions
    "OBJ_SPAWN_X_MIN", "OBJ_SPAWN_X_MAX", "OBJ_SPAWN_Z", "OBJ_SPAWN_Y_BANDS",
    "OBJ_HALF_EXTENTS", "OBJ_BBOX_MARGIN",
    # camera
    "CAM_POS", "CAM_ROT", "CAM_H", "CAM_W", "CAM_FOCAL_LENGTH", "CAM_HORIZONTAL_APERTURE",
    # actuator
    "ACT_STIFFNESS", "ACT_DAMPING", "ACT_EFFORT_LIMIT", "ACT_VEL_LIMIT",
    "IK_LAMBDA_VAL", "IK_MAX_JOINT_DELTA",
    # warm-up
    "WARMUP_STEPS", "SETTLE_STEPS",
]

# ------------------------------------------------------------------ #
# Robot
# ------------------------------------------------------------------ #
EE_BODY_NAME        = "gripper_base"
ARM_JOINT_NAMES     = ["joint1", "joint2", "joint3", "joint4", "joint5", "joint6"]
GRIPPER_JOINT_NAMES = ["joint7", "joint8"]
GRIPPER_OPEN_POS    = [0.035, -0.035]   # joint7, joint8
GRIPPER_CLOSE_POS   = [-0.015,  0.015]

# Must match ActionsCfg: scale=0.5, use_default_offset=True
#   env_action = (joint_target - default_joint_pos) / ACTION_SCALE
ACTION_SCALE = 0.5

# ------------------------------------------------------------------ #
# State-machine
# ------------------------------------------------------------------ #
STEPS: dict[str, int] = {
    "INIT":         100,
    "PRE_GRASP":    200,
    "DESCEND_ALIGN":   0,
    "ALIGN_DOWN":      0,
    "REACH":        100,
    "CLOSE":         40,
    "LIFT":          50,
    "TRANSPORT":     50,
    "PLACE":         50,
    "OPEN":          20,
    "LIFT_RETRACT":  80,
    "RETRACT":       80,
}
STATE_ORDER = ["INIT", "PRE_GRASP", "DESCEND_ALIGN", "ALIGN_DOWN", "REACH", "CLOSE", "LIFT",
               "TRANSPORT", "PLACE", "OPEN", "LIFT_RETRACT", "RETRACT"]

# ------------------------------------------------------------------ #
# 几何参数
#
# 坐标方向：
#   +Z：向上，数值变大表示目标点更高。
#   +X：世界坐标 X 正方向；-X 表示反方向。
#   +Y：世界坐标 Y 正方向。按下面的生成区域，+Y 大致是从 object_3
#       所在的低 Y 区域，朝 object_2 / object_1 所在的高 Y 区域移动。
#
# 长度单位都是米。调 XY 偏移时建议每次只改 0.005~0.02。
# ------------------------------------------------------------------ #
PRE_GRASP_CLEARANCE = 0.12   # 预抓取高度，目前未参与状态机目标计算，保留作参考
GRASP_Z_OFFSET      = 0.09   # 抓取目标相对物体中心的高度；变大=抓得更高，变小=下探更深

CARRY_Z      = TABLE_TOP_Z + 0.40   # 搬运高度；变大=提得更高，变小=提得更低
PLACE_HEIGHT = TABLE_TOP_Z + 0.15   # 释放高度；变大=更高处松开，变小=更贴近篮子/桌面

# 分物体覆盖参数。object 3 保持全局默认，只在这里调 object 1/2，
# 这样已经能工作的 object 3 轨迹不会被影响。
OBJECT_GRASP_Z_OFFSET: dict[int, float] = {
    1: 0.087,
    # 2: 0.090,
}
OBJECT_GRASP_XY_OFFSET: dict[int, tuple[float, float]] = {
    # 抓取中心 XY 偏移：(dx, dy)。正负方向见本节开头坐标方向说明。
    # 例如 1: (0.02, -0.01) 表示 obj1 抓取点向 +X 移 2cm、向 -Y 移 1cm。
    # 1: (0.0, 0.0),
    # 2: (0.0, 0.0),
}
OBJECT_CARRY_Z: dict[int, float] = {
    # 单独覆盖某个物体的搬运高度；变大=该物体提得更高。
    1: TABLE_TOP_Z + 0.50,
    # 2: TABLE_TOP_Z + 0.40,
}
OBJECT_DESCEND_ALIGN_Z: dict[int, float] = {
    # 第一段下降/调姿态的安全高度。变大=离物体更远，更不容易砸到物体；
    # 变小=更接近物体，进入最终垂直下探前距离更短。
    # obj1 先保守一点，避免姿态还没完全 top-down 时夹爪扫到盒子/瓶子。
    1: TABLE_TOP_Z + 0.30,
    # 2: TABLE_TOP_Z + 0.28,
}
OBJECT_PLACE_HEIGHT: dict[int, float] = {
    # 单独覆盖某个物体的释放高度；变大=更高处松开，变小=更低处松开。
    # 1: TABLE_TOP_Z + 0.16,
    # 2: TABLE_TOP_Z + 0.15,
}
OBJECT_PLACE_XY_OFFSET: dict[int, tuple[float, float]] = {
    # 放置点相对篮子中心的 XY 偏移：(dx, dy)。正负方向同上。
    # 1: (0.0, 0.0),
    # 2: (0.0, 0.0),
}
OBJECT_STEPS: dict[int, dict[str, int]] = {
    # 单独覆盖某个物体各状态持续步数；数值越大，该阶段动作越慢/等待越久。
    # ALIGN_DOWN 是在物体上方原地保持 top-down 的等待阶段；默认 0，不影响 obj3。
    # obj1 现在拆成两段下降：
    #   DESCEND_ALIGN：在安全高度以上追 top-down，XY 不锁死，给 IK 调姿态留余量；
    #   REACH：姿态基本到位后，锁定抓取 XY 垂直下探。
    # ALIGN_DOWN 仍为 0，不做原地等待循环。
    1: {
        "INIT": 60,        # 回到初始安全位。
        "PRE_GRASP": 60,   # 高处靠近物体上方；姿态目标已经是 top-down，但不强求此时完全到位。
        "DESCEND_ALIGN": 80, # 第一段下降：高度不太低，允许 XY 继续靠近，同时尽快追 top-down。
        "ALIGN_DOWN": 0,    # 不额外停顿；直接进入最终垂直下探。
        "REACH": 80,        # 第二段下降：固定 XY 垂直下探；这里不再主动换姿态。
        "CLOSE": 40,        # 夹爪闭合等待；太小可能夹不稳，太大会多等。
        "LIFT": 40,        # 固定 XY 垂直上提到安全高度；太小可能还没提够就开始横移。
        "TRANSPORT": 40,    # 高处水平搬运到篮子上方；太小可能没到篮子上方就进入放置。
        "PLACE": 40,        # 从篮子上方下放到释放高度。
        "OPEN": 20,         # 打开夹爪释放物体。
        "LIFT_RETRACT": 50, # 释放后从篮子处上抬，避免撤回时碰到篮子或物体。
        "RETRACT": 50,      # 回到安全位，准备下一个物体或结束。
    },
    # 2: {"REACH": 110, "CLOSE": 50, "LIFT": 170},
}
OBJECT_PRE_GRASP_ALIGN_QUAT: dict[int, bool] = {
    # 在 PRE_GRASP 阶段就切到“物体朝向对应的 top-down 抓取姿态”。
    # obj1 从 INIT 开始就使用同一个抓取姿态；这个开关保留给状态机识别抓取姿态。
    1: True,
}
OBJECT_FORCE_DEFAULT_QUAT_STATES: dict[int, tuple[str, ...]] = {
    # 强制某个物体在指定阶段使用默认 top-down 姿态。
    # 现在 obj1 的 PRE_GRASP 已经开始使用最终抓取姿态，所以这里不再强制默认姿态。
    # 1: ("PRE_GRASP",),
}
OBJECT_YAW_ONLY_GRASP_QUAT: dict[int, bool] = {
    # True 表示抓取姿态只在默认 top-down 姿态基础上绕世界 Z 轴旋转。
    # 用它避免“夹爪开口方向对了，但末端箭头不是垂直向下”的情况。
    1: True,
}

RETRACT_POS_X = TABLE_CENTER_X + TABLE_HALF_X - 0.05
RETRACT_POS_Y = TABLE_CENTER_Y
DEFAULT_PLACE_QUAT_W = [0.0, 1.0, 0.0, 0.0]   # 自上而下的夹爪姿态，四元数顺序为 (w,x,y,z)

# ------------------------------------------------------------------ #
# Object spawn regions
#
#   object_1  Y ∈ [0.21, 0.28]   (top band)
#   object_2  Y ∈ [0.12, 0.19]   (middle band)
#   object_3  Y ∈ [0.03, 0.10]   (bottom band, closest to basket)
# ------------------------------------------------------------------ #
OBJ_SPAWN_X_MIN = TABLE_CENTER_X - 0.10
OBJ_SPAWN_X_MAX = TABLE_CENTER_X + 0.10
OBJ_SPAWN_Z     = TABLE_TOP_Z + 0.03

# Per-object Y-bands: {object_idx: (y_min, y_max)}
OBJ_SPAWN_Y_BANDS = {
    1: (TABLE_CENTER_Y + 0.20, TABLE_CENTER_Y + 0.25),
    2: (TABLE_CENTER_Y + 0.12, TABLE_CENTER_Y + 0.19),
    3: (TABLE_CENTER_Y + 0.03, TABLE_CENTER_Y + 0.10),
}

# Per-object 2-D bounding-box half-extents (metres, world XY plane, scale=1).
# Used for AABB overlap rejection during randomisation.
OBJ_HALF_EXTENTS: dict[int, tuple[float, float]] = {
    1: (0.050, 0.044),   # Sugar box   (half_x, half_y)
    2: (0.050, 0.030),   # Mustard bottle
    3: (0.100, 0.040),   # Banana
}
OBJ_BBOX_MARGIN = 0.015  # extra clearance between object bounding boxes

# ------------------------------------------------------------------ #
# Success / basket bounds
# ------------------------------------------------------------------ #
BASKET_IN_X = 0.20   # ± metres in X around BASKET_CENTER_X
BASKET_IN_Y = 0.11   # ± metres in Y around BASKET_CENTER_Y

# ------------------------------------------------------------------ #
# Camera (for --save_video / --save_images)
# ------------------------------------------------------------------ #
# 为了看清更多机械臂，当前相机比原配置略远、略高、略广角。
# 接近原配置可改回：
#   CAM_H, CAM_W = 480, 640
#   CAM_POS = (TABLE_CENTER_X - 1.2, TABLE_CENTER_Y, TABLE_TOP_Z + 0.8)
#   CAM_FOCAL_LENGTH = 24.0
#   CAM_HORIZONTAL_APERTURE = 20.955
CAM_H, CAM_W = 480, 640   # 调参可临时改成 240, 320；正式采集建议 480, 640
CAM_POS = (TABLE_CENTER_X - 1.4, TABLE_CENTER_Y, TABLE_TOP_Z + 0.95)  # 比上一版更近，物体更大，同时尽量保留机械臂
CAM_ROT = (0.957, 0.0, 0.290, 0.0)   # 相机朝向；当前沿用原旋转，优先调位置和广角
CAM_FOCAL_LENGTH = 18.0              # 比上一版 16.0 更近一点；变小=更广角，变大=更近
CAM_HORIZONTAL_APERTURE = 23.0       # 比上一版 24.0 稍收窄；变大=看得更全，变小=物体更大

# ------------------------------------------------------------------ #
# Actuator overrides for data collection (high stiffness for fast tracking)
# ------------------------------------------------------------------ #
ACT_STIFFNESS    = 800.0
ACT_DAMPING      = 80.0
ACT_EFFORT_LIMIT = 100.0
ACT_VEL_LIMIT    = 100.0

# IK 速度参数：
#   IK_MAX_JOINT_DELTA 越大，每个仿真步允许关节转得越多，姿态会更快追到 top-down；
#   太大可能导致抖动、穿模或轨迹不平滑。之前是 0.2，obj1 想更快转正可试 0.3~0.4。
#   IK_LAMBDA_VAL 越大越稳但更保守；越小越积极但可能抖。
IK_LAMBDA_VAL = 0.05
IK_MAX_JOINT_DELTA = 0.35

# ------------------------------------------------------------------ #
# Warm-up / settle steps before recording starts
# ------------------------------------------------------------------ #
WARMUP_STEPS = 150
SETTLE_STEPS = 30
