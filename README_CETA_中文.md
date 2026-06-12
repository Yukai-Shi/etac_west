# CETA2026 本地环境与 ACT 使用说明

## 目录与环境

- 项目目录：`/dev/shm/work/CETA/CETA2026`
- Conda 环境：`/dev/shm/work/conda_env/ceta2026`
- 激活脚本：`/dev/shm/work/CETA/activate.sh`
- Isaac Lab 源码：`/dev/shm/work/CETA/vendor/IsaacLab`，标签为 `v2.3.2`

激活环境：

```bash
source /dev/shm/work/CETA/activate.sh
```

激活后会自动进入项目目录 `/dev/shm/work/CETA/CETA2026`。

当前服务器需要使用下面这组 Kit 参数关闭 GPU interop，否则 headless 渲染/相机容易崩：

```bash
export CETA_KIT_ARGS="--/renderer/gpuEnumeration/glInterop/enabled=false --/physics/fabricUseGPUInterop=false --/rtx/verifyDriverVersion/enabled=false"
```

## Task D PPO 训练流程

Task D 是越障/避障任务。目标机器人使用轮足机器狗 `Unitree B2W + Piper`，对应评测环境是 `ATEC-TaskD-B2wPiper`。

仓库里已经新增 B2W 的 velocity PPO 训练环境：`ATEC-Isaac-Velocity-Flat-Unitree-B2W-v0` 和 `ATEC-Isaac-Velocity-Rough-Unitree-B2W-v0`。纯四足 B2 的官方环境仍可作为配置参考，但不能直接作为 B2W 轮足机器狗的最终模型，因为 B2W 多了 4 个轮关节，动作空间不同：腿关节是 position control，轮关节是 velocity control，机械臂建议先固定安全姿态。

建议流程：

1. 先用 B2W Flat 跑通 PPO、显存、日志和 checkpoint 流程。
2. 再用 B2W Rough 训练轮足底盘的复杂地形速度跟踪能力。
3. 再做 Task D 专用 B2W 训练环境，继承 `TaskDEnvB2WCfg`，加入更密的任务奖励和课程学习。
4. 最后在 `demo/solution.py` 里使用 `ATEC-TaskD-B2wPiper`，高层逻辑给低层策略输出速度/越障命令，机械臂先固定安全姿态。

### Flat 和 Rough 的区别

`Flat` 是平地速度跟踪训练，目标是让 B2W 稳定站立、前进、转向，并减少动作抖动。它更容易收敛，适合先打通训练链路：

```bash
source /dev/shm/work/CETA/activate.sh
export CETA_KIT_ARGS="--/renderer/gpuEnumeration/glInterop/enabled=false --/physics/fabricUseGPUInterop=false --/rtx/verifyDriverVersion/enabled=false"

python scripts/rsl_rl/train.py \
  --task ATEC-Isaac-Velocity-Flat-Unitree-B2W-v0 \
  --num_envs 4096 \
  --headless \
  --max_iterations 1000 \
  --kit_args="${CETA_KIT_ARGS}"
```

如果只是快速检查流程，`Flat 1000 iter` 就够；正式训练可以用官方默认的 `5000 iter`。

`Rough` 是复杂地形速度跟踪训练，目标是让 B2W 对坑、坡、台阶和扰动更鲁棒：

```bash
python scripts/rsl_rl/train.py \
  --task ATEC-Isaac-Velocity-Rough-Unitree-B2W-v0 \
  --num_envs 4096 \
  --headless \
  --max_iterations 20000 \
  --kit_args="${CETA_KIT_ARGS}"
```

如果显存不够，先把 `--num_envs 4096` 降到 `2048` 或 `1024`。训练日志和 checkpoint 会保存到：

```bash
logs/rsl_rl/
```

B2W 训练环境要点：

- 当前 velocity PPO 先使用不带机械臂的 `UNITREE_B2W_CFG` 训练轮足底盘。
- 腿关节 `leg_joint_names` 使用 joint position action。
- 轮关节 `wheel_joint_names` 使用 joint velocity action。
- 机械臂 `arm_joint_names` 早期固定默认姿态，不参与 PPO 探索。
- 不能直接加载纯 B2 checkpoint 到 B2W policy，除非专门写 partial weight transfer，只迁移共享的腿部网络经验。

### 三卡 distributed 训练单个模型

如果想用 GPU 4、5、6 一起训练同一个 PPO 模型，可以用 PyTorch distributed 启动。当前 4、5、6 是三张 RTX 4090 时，示例命令：

```bash
source /dev/shm/work/CETA/activate.sh
export CETA_KIT_ARGS="--/renderer/gpuEnumeration/glInterop/enabled=false --/physics/fabricUseGPUInterop=false --/rtx/verifyDriverVersion/enabled=false"

CUDA_VISIBLE_DEVICES=4,5,6 python -m torch.distributed.run \
  --standalone \
  --nnodes=1 \
  --nproc_per_node=3 \
  scripts/rsl_rl/train.py \
  --distributed \
  --task ATEC-Isaac-Velocity-Rough-Unitree-B2W-v0 \
  --num_envs 4096 \
  --headless \
  --max_iterations 20000 \
  --run_name b2w_rough_3gpu \
  --kit_args="${CETA_KIT_ARGS}"
```

注意这里的 `--num_envs 4096` 是每个进程/每张卡一份，三卡总采样量大约是 `4096 * 3`。如果显存不够，先改成：

```bash
--num_envs 2048
```

如果只是想更快筛出好结果，很多时候“三张卡分别跑三个不同 seed”比 distributed 更实用；distributed 适合已经确定配置后，加速训练单个模型。

### 视频保存

训练默认不会保存视频。只有加 `--video` 才会在训练过程中录制视频：

```bash
python scripts/rsl_rl/train.py \
  --task ATEC-Isaac-Velocity-Flat-Unitree-B2W-v0 \
  --num_envs 4096 \
  --headless \
  --max_iterations 1000 \
  --video \
  --kit_args="${CETA_KIT_ARGS}"
```

训练视频会保存到类似：

```bash
logs/rsl_rl/unitree_b2w_flat/<时间戳>/videos/train/
```

正式训练建议不要开 `--video`，会拖慢速度。更推荐先训练出 checkpoint，再用 `play.py` 单独回放录视频：

```bash
python scripts/rsl_rl/play.py \
  --task ATEC-Isaac-Velocity-Flat-Unitree-B2W-v0 \
  --num_envs 64 \
  --video \
  --video_length 500 \
  --kit_args="${CETA_KIT_ARGS}"
```

回放视频会保存到类似：

```bash
logs/rsl_rl/unitree_b2w_flat/<run>/videos/play/
```

### Task D 后续优化方向

不要直接只靠 `ATEC-TaskD-*` 当前稀疏奖励硬训 PPO。建议新建训练用环境，例如 `ATEC-TaskD-B2wPiper-Train-v0`，先固定机械臂，主要控制腿和轮，并逐步加入：

- `progress_x`：每步奖励 `robot_x - last_robot_x`。
- `upright` / `base_height`：保持机身姿态和高度稳定。
- `action_rate` / `joint_acc` / `torque`：减少抖动和高能耗。
- `fall_penalty`：摔倒给大负分。
- `non_foot_contact_penalty`：非脚部碰撞惩罚。
- `success`：到达 `robot_x > 3.5` 给大正分。
- 如果箱子影响得分，再加箱子朝目标区移动的连续奖励。

课程学习从简单到难：

1. 平地向前走。
2. 小坑、低平台。
3. 固定 Task D 地形，但降低坑宽和平台高度。
4. 慢慢扩大到官方范围。
5. 加摩擦、质量、初始姿态和外力扰动。
6. 加箱子和完整障碍交互。

Task D 官方难度范围在 `source/atec_rl_lab/atec_rl_lab/tasks/task_d/env_cfg.py`：

```python
pit_width_range = (1.3, 1.4)
platform_height_range = (1.0, 1.2)
```

训练早期可以先用更简单的范围，训稳后再逐步加难：

```python
pit_width_range = (0.4, 0.7)
platform_height_range = (0.2, 0.5)
```

## 用 ACT 跑 Task E 并录视频

已验证命令：

```bash
source /dev/shm/work/CETA/activate.sh
export CETA_KIT_ARGS="--/renderer/gpuEnumeration/glInterop/enabled=false --/physics/fabricUseGPUInterop=false --/rtx/verifyDriverVersion/enabled=false"

python scripts/play_atec_task.py \
  --task ATEC-TaskE-Piper \
  --solution act \
  --policy /dev/shm/work/CETA/CETA2026/atec_robot_model/baseline/act/policy.pt \
  --headless \
  --enable_cameras \
  --video \
  --video_length 300 \
  --kit_args="${CETA_KIT_ARGS}"
```

输出视频目录：

```bash
logs/videos/ATEC-TaskE-Piper/play/
```

本次已生成：

```bash
logs/videos/ATEC-TaskE-Piper/play/rl-video-step-0.mp4
```

## 指定 solution 和 policy

播放脚本现在支持：

```bash
--solution act
--solution rl
--solution zero
--solution custom
--solution demo.solution_act
--solution /path/to/solution_xxx.py
```

也可以指定权重文件：

```bash
--policy /path/to/policy.pt
```

`--policy` 会通过环境变量 `ATEC_POLICY_PATH` 传给 solution。当前已支持 `demo/solution_act.py` 和 `demo/solution_rl.py`。

不传 `--solution` 时，`ATEC-TaskE-*` 会默认使用 `solution_act`，其它任务默认使用 `solution`。

## 采集 Task E 数据集

示例采集 100 条成功轨迹，并保存 RGB 图像：

```bash
source /dev/shm/work/CETA/activate.sh
export CETA_KIT_ARGS="--/renderer/gpuEnumeration/glInterop/enabled=false --/physics/fabricUseGPUInterop=false --/rtx/verifyDriverVersion/enabled=false"

python scripts/act/collect_demos_task_e.py \
  --pick_objects 3 \
  --num_demos 100 \
  --only_success \
  --headless \
  --enable_cameras \
  --save_images \
  --output_dir datasets/atec_task_e \
  --kit_args="${CETA_KIT_ARGS}"
```

如需同时保存采集过程视频，加：

```bash
--save_video
```

采集输出：

```bash
datasets/atec_task_e/trajectory.hdf5
datasets/atec_task_e/trajectory.json
```

### 调参和正式采集的分辨率

调参看视频时可以临时降低相机分辨率，减少视频文件大小和写入开销。位置在 `scripts/act/task_e/config.py`：

```python
CAM_H, CAM_W = 480, 640
```

调参阶段可以临时改成：

```python
CAM_H, CAM_W = 240, 320
```

正式采集 ACT 训练数据时建议调回默认：

```python
CAM_H, CAM_W = 480, 640
```

原因是 RGB ACT 会把图像 resize 到 `224x224`，低分辨率也能跑，但正式数据保留更高原始分辨率更稳。

调参阶段只保存视频即可，不要加 `--save_images`：

```bash
python scripts/act/collect_demos_task_e.py \
  --pick_objects 1 \
  --num_demos 1 \
  --headless \
  --save_video \
  --output_dir datasets/debug_obj1 \
  --kit_args="${CETA_KIT_ARGS}"
```

正式采集训练数据时使用 `--save_images`，一般不需要保存视频：

```bash
python scripts/act/collect_demos_task_e.py \
  --pick_objects 3 \
  --num_demos 100 \
  --only_success \
  --headless \
  --save_images \
  --output_dir datasets/atec_task_e \
  --kit_args="${CETA_KIT_ARGS}"
```

### 三个物品分别采集

当前脚本对 `--pick_objects 3` 最稳。`--pick_objects 1 2 3` 表示在同一个 episode 里连续抓三个物品，现有 scripted oracle 容易失败，并且配合 `--only_success` 时会一直跳过失败轨迹。

更稳的做法是三个物品分别采集：

```bash
source /dev/shm/work/CETA/activate.sh
export CETA_KIT_ARGS="--/renderer/gpuEnumeration/glInterop/enabled=false --/physics/fabricUseGPUInterop=false --/rtx/verifyDriverVersion/enabled=false"

for obj in 1 2 3; do
  python scripts/act/collect_demos_task_e.py \
    --pick_objects ${obj} \
    --num_demos 100 \
    --only_success \
    --headless \
    --enable_cameras \
    --save_images \
    --output_dir datasets/atec_task_e_obj${obj} \
    --kit_args="${CETA_KIT_ARGS}"
done
```

然后分别过滤：

```bash
for obj in 1 2 3; do
  python scripts/act/filter_demos.py \
    --input datasets/atec_task_e_obj${obj}/trajectory.hdf5 \
    --output datasets/atec_task_e_obj${obj}/trajectory_filtered.hdf5 \
    --threshold 0.001
done
```

训练脚本默认读取一个 HDF5 文件。如果要把三个物品一起训练，需要先把三份 `trajectory_filtered.hdf5` 合并成一个，例如：

```bash
datasets/atec_task_e_all/trajectory_filtered.hdf5
```

这不是“过拟合方法”，而是行为克隆/模仿学习的数据采集方法：用 scripted oracle 生成成功示范，再让 ACT 学这些示范。真正的风险是数据分布太窄导致过拟合，例如物体位置、姿态、抓取顺序变化太少，模型只记住采集轨迹而不能泛化。降低风险的方式是增加随机初始位置、姿态和样本数量，并保留 `--only_success`，不要把失败轨迹硬塞进训练集。

### 单独调 obj1/obj2 而不影响 obj3

不要直接改全局 `GRASP_Z_OFFSET`、`CARRY_Z`、`PLACE_HEIGHT` 或 `STEPS`，否则会影响已经能工作的 `obj3`。现在 `scripts/act/task_e/config.py` 里有按物体编号覆盖的参数：

```python
OBJECT_GRASP_Z_OFFSET = {
    # 1: 0.085,
}
OBJECT_GRASP_XY_OFFSET = {
    # 1: (0.0, 0.0),
}
OBJECT_CARRY_Z = {
    # 1: TABLE_TOP_Z + 0.42,
}
OBJECT_PLACE_HEIGHT = {
    # 1: TABLE_TOP_Z + 0.16,
}
OBJECT_PLACE_XY_OFFSET = {
    # 1: (0.0, 0.0),
}
OBJECT_STEPS = {
    # 1: {"REACH": 120, "CLOSE": 60, "LIFT": 180},
}
OBJECT_PRE_GRASP_ALIGN_QUAT = {
    # 1: True,
}
OBJECT_FORCE_DEFAULT_QUAT_STATES = {
    1: ("PRE_GRASP", "REACH", "CLOSE", "LIFT"),
}
```

这些字典默认是空的，因此 `obj3` 仍使用全局默认参数。只想调 `obj1` 时，只填 `1:`；只想调 `obj2` 时，只填 `2:`。

调参流程建议：

```bash
python scripts/act/collect_demos_task_e.py \
  --pick_objects 1 \
  --num_demos 1 \
  --headless \
  --save_video \
  --output_dir datasets/debug_obj1 \
  --kit_args="${CETA_KIT_ARGS}"
```

抓取中心来自 `collector.py` 中的物体仿真根坐标 `root_pos_w`，不是摄像头检测出来的视觉中心，也不一定等于最适合夹爪夹的位置。如果视频里看起来 XY 没对准，优先调 `OBJECT_GRASP_XY_OFFSET`。

看 `datasets/debug_obj1/videos/demo_0000.mp4`，按失败类型调整：

- 平面中心没对准：调 `OBJECT_GRASP_XY_OFFSET[1]`，例如 `1: (0.02, -0.01)`。
- 需要避免斜插进入物体：设置 `OBJECT_FORCE_DEFAULT_QUAT_STATES[1] = ("PRE_GRASP", "REACH", "CLOSE", "LIFT")`，让 obj1 在这些阶段始终保持默认 top-down 姿态。
- 如果想在高处先旋转到物体朝向，再下探：才打开 `OBJECT_PRE_GRASP_ALIGN_QUAT[1] = True`。
- 抓得太高/夹不到：降低 `OBJECT_GRASP_Z_OFFSET[1]`。
- 撞到物体/桌面：提高 `OBJECT_GRASP_Z_OFFSET[1]`。
- 夹爪没夹稳：增大 `OBJECT_STEPS[1]["CLOSE"]` 或调整 `GRIPPER_CLOSE_POS`，但 `GRIPPER_CLOSE_POS` 是全局项，改它会影响所有物体。
- 提起时掉落：提高 `OBJECT_CARRY_Z[1]`，或增大 `OBJECT_STEPS[1]["LIFT"]`。
- 放篮子边缘/篮子外：调 `OBJECT_PLACE_XY_OFFSET[1]` 或 `OBJECT_PLACE_HEIGHT[1]`。

调好单条 debug 后，再打开 `--only_success` 批量采集。

## 过滤数据集

```bash
python scripts/act/filter_demos.py \
  --input datasets/atec_task_e/trajectory.hdf5 \
  --output datasets/atec_task_e/trajectory_filtered.hdf5 \
  --threshold 0.001
```

只看过滤统计、不写文件：

```bash
python scripts/act/filter_demos.py \
  --input datasets/atec_task_e/trajectory.hdf5 \
  --output datasets/atec_task_e/trajectory_filtered.hdf5 \
  --threshold 0.001 \
  --dry_run
```

## 备注

- `demo/policy_act.pt` 已链接到官方 ACT baseline 权重：`atec_robot_model/baseline/act/policy.pt`。
- `/dev/shm/work/nvidia-userlibs/570.211.01` 是为了匹配宿主机 NVIDIA 570.211.01 驱动复制进来的用户态库，不建议删除。
- `/dev/shm` 是内存盘，容器或宿主机重启后内容可能丢失；重要数据集和训练结果需要及时同步到持久存储。
