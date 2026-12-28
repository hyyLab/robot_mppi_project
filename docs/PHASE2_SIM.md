# 阶段二 · 二维差速机器人仿真

阶段二实现了机器人运动、障碍真值、六类随机地图和逐步执行接口。全量测试 **152 项通过**。在默认配置下，六类场景各用 30 个种子做两次相同输入的回放，180 组的逐帧状态和终止原因全部一致。

## 快速复核

在仓库根目录执行以下命令。出图使用 Matplotlib 离线渲染，重跑会覆盖两张同名 PNG。中文标注优先使用微软雅黑，也支持 Noto Sans CJK SC 和黑体。

```powershell
python -m pytest -q
python -m scripts.plot_phase2
```

以下示例重现场景 C 中的移动障碍碰撞。机器人保持静止，障碍物仍按仿真时钟运动。

```python
from pathlib import Path

import yaml

from environment.robot import RobotParams
from environment.simulator import Simulator

cfg = yaml.safe_load(Path("config/default.yaml").read_text(encoding="utf-8"))
sim = Simulator("C", robot_params=RobotParams(**cfg["robot"]), **cfg["simulation"])
obs, done, info = sim.reset(seed=42)
while not done:
    obs, done, info = sim.step((0.0, 0.0))

frames = sim.trajectory
print(len(frames) - 1, info)
# 67 {'collision': True, 'reached': False, 'timeout': False}
```

## 仿真接口

| 调用 | 行为 |
|---|---|
| `Simulator(scenario, *, dt, max_steps, goal_tolerance, robot_params)` | 接受场景代号 A–F、英文名或自定义 `Scenario(start, goal, obstacles)`。省略参数时使用 A 和下述默认值。要使用修改过的 YAML，按上例显式传参。 |
| `reset(seed=0)` | 用非负整数种子重建本回合，清空旧记录并检查第 0 帧，返回 `(obs, done, info)`。自定义场景沿用给定布局，仅重置运动随机流。 |
| `step(u)` | 接受长度为 2 的序列或形状为 `(2,)` 的 NumPy 数组，内容为请求的 `(v, w)`。执行一步后返回同样的三元组。首次重置前、终止后调用会引发 `RuntimeError`。非法指令不会推进时间。 |
| `sim.trajectory` | 返回已执行真值的只读元组快照。执行 N 步后有 N+1 帧，含初始帧和末帧。第 k 帧对应 `k * dt` 秒。 |

**观测**为不可变的 `Observation`。规划器只接收当前帧 `obs`。

- `obs.robot` 为 `RobotState(x, y, theta, v, w)`，速度是实际执行值。位置用 m，朝向用 rad，速度用 m/s 和 rad/s。
- `obs.obstacles` 为按固定顺序排列的 `ObstacleState(x, y, radius, vx, vy)` 元组。运动类型、转向时刻、随机流和真实未来轨迹均留在仿真器内。
- `obs.goal` 为目标点 `(x, y)`，单位为 m。

**运动约束**沿用 `step_robot`。先将指令限制到速度与加速度共同允许的范围，再按上一步朝向做前向 Euler 积分。默认步长 0.05 s，线速度和角速度的绝对上限为 1.0 m/s 和 1.5 rad/s，加速度的绝对上限为 1.0 m/s² 和 2.0 rad/s²，车体半径为 0.25 m。

**终止判定**在初始帧和每个执行帧使用同一规则。下表按优先级从高到低排列。运行中 `done=False`，三个标志均为假。终止时 `done=True`，仅第一个命中的标志为真。

| `info` 布尔字段 | 条件 |
|---|---|
| `collision` | `check_collision` 检查同一帧的每个障碍。任一中心距严格小于 `r_robot + r_obs` 即碰撞，恰好相切允许通过。 |
| `reached` | 机器人中心到目标点的距离小于或等于 `goal_tolerance`，本阶段取 0.25 m。无需停稳或满足终点航向。 |
| `timeout` | 已执行 `max_steps` 次控制，默认 600 步，即 30 s。最后一步到达仍计到达。 |

**回放**使用同一场景、参数、种子和控制序列。地图调用 `make_scenario`，各障碍由 `SeedSequence(seed).spawn(...)` 分配独立随机流。因此，改变控制器或延长回合不会改变同一时间段内的障碍运动。仿真器记录实际状态，需要复现外部控制器的指令时应另存请求序列。

## 两张图如何读

### 机器人运动

![机器人从静止起步、原地转向、沿弧线前进并到达目标，右侧对照指令速度和执行速度](../results/phase2_robot_motion.png)

左图给出车体圆盘与朝向，右图对照指令和实际速度。前三秒请求 1.2 m/s，实际线速度从 0 逐步升至上限 1.0 m/s。机器人在 4–6 s 原地转向，之后沿弧线右转。第 294 步（14.70 s）首次进入目标容差，中心距目标约 0.244 m，全程采样帧的最小边界间距约 0.255 m。该示例使用预先指定的控制序列，未运行避障规划器。

### 随机场景

![种子 42 的六类场景、障碍起点和实际运动轨迹，C 场景在 3.35 秒发生碰撞](../results/phase2_scenarios.png)

所有子图均取种子 42，起点为 (1, 4)，目标为 (11, 4)。绿色圆盘表示静止机器人，星标表示目标，灰蓝圆盘表示静态障碍。浅橙圆盘标出动态障碍初始位置，橙线及端点表示已执行的中心轨迹和末帧位置。C 在 3.35 s 发生碰撞，红圈标出碰撞时的障碍轮廓。其余五图截取前 8 s，回合仍在运行。

| 代号与名称 | 图中障碍数 | 场景特征 |
|---|---:|---|
| A · `open` | 3 | 稀疏静态圆盘 |
| B · `dense` | 21 | 三道错位的狭窄通道 |
| C · `dynamic` | 6 | 匀速直线与周期运动 |
| D · `uncertain` | 6 | 随机转向、变速与突然转向 |
| E · `local_minima` | 15 | 开口朝向起点的 U 型障碍 |
| F · `mixed` | 12 | 静态与多种动态障碍共同出现 |

## 验证记录

本次环境为 Windows 11、Python 3.12.3、NumPy 1.26.4、Matplotlib 3.9.2、pytest 7.4.4。执行 `python -m pytest -q tests/test_simulator.py` 得到 **30 passed**，执行 `python -m pytest -q` 得到 **152 passed**。

| 测试文件 | 通过数 | 主要检查项 |
|---|---:|---|
| `test_robot.py` | 49 | 直行、旋转、圆弧、限幅、非法输入 |
| `test_obstacles.py` | 20 | 运动模型、随机回放、转向时刻和观测隔离 |
| `test_scenarios.py` | 28 | 六类地图的几何约束、别名和随机种子 |
| `test_simulator.py` | 30 | 同步执行、相切边界、终止优先级、轨迹隔离、复位与回放 |
| `test_check_env.py`、`test_mc_budget_study.py` | 25 | 阶段一环境检查与风险采样回归 |

另做了两项端到端检查。

- 对 A–F 逐一使用种子 0–29，每次重置后持续发送 `(1.0, 0.0)` 直到终止，重复两遍。逐帧比对两遍轨迹和最终标志，并独立以欧氏距离复核首次终止帧。180 组全部一致。A 中 15 次到达、15 次碰撞，B–F 各 30 次碰撞。该检查只验证固定输入下的可重复性。
- 在同一环境连续两次运行出图命令，两张 PNG 分别逐字节一致。运动图为 2310 × 1155 像素，场景图为 2475 × 1567 像素。

## 遗留问题

1. 碰撞检测只覆盖离散帧。高速相对运动可能在两帧间穿过，应在后续实验中核验连续时间的最小间距。
2. 12 m × 8 m 仅为绘图窗口，边界没有墙体。当前观测也未模拟传感器噪声、遮挡或延迟。
3. 仿真器在重置时预生成障碍轨迹，存储量随障碍数和步数增加。更长回合需要评估内存开销。
4. 阶段三将接入 DWA、标准 MPPI 和风险感知 MPPI。届时需分别记录真实碰撞与预测风险，再评估闭环避障性能。
