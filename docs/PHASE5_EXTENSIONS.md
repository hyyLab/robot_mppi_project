# 阶段五（上） · 自适应探索与局部极小值脱困

**仅功能验证，不足以判优劣。** 在 E 的三个配对种子中，只开阶段四风险预算时均超时，加入脱困后均绕出并到达，三项全开也均到达。自适应探索改变了控制方差，B 仍然全部超时，D 的到达次数也没有变化。默认配置继续只启用 `threshold`。

[逐回合数据](../results/phase5_extension.csv) · [结果图](../results/phase5_extension.png) · [阶段四预算](PHASE4_BUDGET.md) · [阶段三基线](PHASE3_BASELINES.md) · [机制和复用边界](PHASE1_RESEARCH.md)

![E 的绕行轨迹与 B、D 的到达次数、采样方差和规划时间](../results/phase5_extension.png)

## 复现与接口

在项目根目录执行。第二条命令会重写阶段五的 CSV 和 PNG，耗时受本机调度影响。绘图优先使用 Microsoft YaHei，再尝试 Noto Sans CJK SC、Noto Sans CJK、Noto Sans SC、SimHei。阶段四也使用这个回退顺序，旧图由原提交的 48 行 CSV 重画，未重跑阶段四。

```powershell
python -m pytest -q
python -m scripts.phase5_validate --seeds 0 1 2
```

每回合新建控制器，步间保留滚动均值和进展窗口。沿用 `plan(obs) -> ((v, w), PlanDebug)`。只读取当前可观测的机器人状态、障碍圆及瞬时速度和目标。回合结束后才用执行轨迹评分。下例用项目默认规模运行三项全开的组合。

```python
from environment.simulator import Simulator
from scripts.phase3_validate import build_planner, load_config

cfg = load_config()
cfg["bara"].update(risk_budget_enabled=True, budget_strategy="threshold",
                   adaptive_exploration=True, escape_enabled=True)
seed = 0
planner = build_planner("BARA-MPPI", seed, cfg)
sim = Simulator("E", robot_params=planner.params, **cfg["simulation"])
obs, done, info = sim.reset(seed)
while not done:
    action, debug = planner.plan(obs)
    obs, done, info = sim.step(action)
print(info, planner.escape_count, planner.recovery_count)
```

| 构造入口 | 默认行为 | 关闭方式与对照 |
|---|---|---|
| `AdaptiveMPPI` | 标准 MPPI 加几何调方差和软屏障 | `adaptive_exploration=False` 还原标准 MPPI |
| `DRPAMPPI` | 标准 MPPI 加脱困，默认固定方差 | `escape_enabled=False` 还原标准 MPPI |
| `BARAMPPI` | `risk_budget_enabled=True`，`budget_strategy="threshold"`，两个扩展均为 False | 关闭风险预算会同时跳过风险惩罚和输出风险复核，原有几何代价仍在。三项全关还原标准 MPPI |

`build_planner` 接受上述类名和 `BARA`、`BARA-MPPI`。标准 MPPI 和阶段三的固定样本 `RiskMPPI` 仍然可用。配置按回合设定，控制采样和风险抽样分别使用 `[seed, 31]` 和 `[seed, 32]`。直接构造 BARA 时若省略 `risk_rng`，使用 NumPy `Generator.spawn` 派生子流，避免消耗控制采样。此接口需 NumPy 1.25 及以上，本次使用 1.26.4。

## 机制与参数来源

两个扩展均为本项目独立编写的简化实现，非官方代码。下面把文献启发与本项目的参数、判据分开列出。

### 自适应探索

**文献启发**　Wang、Cheng、Tao 的 [MPPI-DBaS](https://arxiv.org/abs/2502.14387) 式 (6)、(11) 将离散屏障状态引入代价，并依屏障代价调整控制协方差。本实现没有构造原论文的屏障状态动力学，也没有复用其对数调节式，不能继承原论文的安全保证。

**项目设计**　用当前机器人状态重新推演上次移位后的控制均值。障碍按观测速度匀速外推，第 \(k=1,\ldots,H\) 步的最小有符号净距为

\[
g_k(x)=\min_j\left(\|x_k-o_j-k\Delta t\,v_j\|_2-r_R-r_j\right).
\]

以均值轨迹 \(\bar x\) 的最小净距 \(g_*=\min_k g_k(\bar x)\) 作为接近程度的依据。空场取正无穷。调节的是块高斯扰动的协方差，发生在速度和加速度限幅之前。

\[
q=\operatorname{clip}(1-g_*/d,0,1),\quad
s=s_{\min}+(s_{\max}-s_{\min})q,\quad
\Sigma=s\,\operatorname{diag}(\sigma_v^2,\sigma_\omega^2).
\]

实际采样标准差乘 \(\sqrt{s}\)，每次都从基准值计算。候选 \(i\) 的附加代价为

\[
B_i=\frac{w_B}{H}\sum_{k=1}^{H}[1-g_k(x_i)/m]_+^2.
\]

这项软惩罚同时反映接近程度和持续时间，穿入时也保持有限。阶段三的最近净距和碰撞惩罚照常计算。\(q\) 是几何量，MC 碰撞概率由预算模块另算，障碍速度噪声参数保持不变。

| 参数 | 本项目取值与来源 |
|---|---|
| `noise_sigma`、`noise_block` | 沿用阶段三的 (0.45, 0.85) 和 8 步，基准方差为 (0.2025, 0.7225) |
| `exploration_distance`、`variance_limits` | 自定 0.80 m、(0.5, 2.0)。远处收紧，名义相切或穿入时达到上限 |
| `barrier_margin`、`barrier_weight` | 0.38 m 沿用阶段三净距尺度，权重 4 自定。权重设 0 可单测调方差，倍率上下限均设 1 可单测屏障 |

`last_nominal_gap`、`last_variance_scale`、`sampling_variance` 分别记录本步均值预测净距、方差倍率和限幅前两轴的理论方差。关闭时净距诊断为 None，倍率为 1。执行速度的经验方差会受限幅和闭环状态影响。

### 局部极小值脱困

**文献启发**　Fuke 等的 [DRPA-MPPI](https://arxiv.org/abs/2503.20134v1) 式 (8)–(10) 用预测末段位移检测困陷，以窗口均值估计局部极小点，用临时目标吸引和极小点排斥引导绕行。原方法面向**无全局路径的反应式局部导航**。本项目每步有同步圆障碍观测、可倒车、仅提供最终目标，适合检验静态凹陷。若已有全局参考路径，需另行定义沿路径进度及回接条件。

**项目设计**　以下窗口、阈值、静态阻挡条件、引导点几何和截断势场均为工程选择。

1. 令 \(d_t\) 为实际位置到真目标的距离。积满 `progress_window=20` 步（21 帧，1 s）后，若 \(d_{t-20}-\min_{j=t-20}^{t}d_j<0.10\) m（`min_progress`）且当前距目标超过 0.25 m，才继续检测。0.25 m 对应默认到达半径。
2. 从当前状态重推控制均值，取预测末半段 \(T\)，至少要有两个预测点。要求 \(\frac{1}{|T|}\sum_{k\in T}\|\bar x_k-\bar x_{\min T}\|\leq 0.20\) m（`trap_radius`）。取 \(p_{\min}=|T|^{-1}\sum_{k\in T}\bar x_k\)。
3. 还要有净距不超过 1 m 的静止障碍挡住直达目标的线段。以最近的阻挡圆为起点，按机器人半径膨胀，收集相接或相交的静止圆。仅有运动障碍时不会触发。瞬时零速度仍可能把短时停车误当成固定障碍。
4. 在朝向目标的坐标系内，给该连通障碍组的外接矩形再加 `guide_margin=0.60` m。必要时先退到后缘，随后指向较近一侧的后角和前角。距中间引导点 0.55 m 内切到下一点。只在候选评分中把真目标换成当前临时目标 \(p_{vt}\)，沿用阶段三的终端和平均目标距离代价，另加
   \[
   R_i=w_R[1.5-\|x_{i,H}-p_{\min}\|_2]_+,\qquad w_R=1.5.
   \]
   `repulsion_weight` 为自定权重，截断距离 1.5 m 限制远离极小点后的排斥。
5. 到真目标的直线相对原障碍组已有至少 0.20 m 净距时清空临时目标，恢复正常评分。若 `escape_timeout=360` 步仍未绕出，放弃本次引导并重新累计进展，单独记为中止。恢复和中止都不代表仿真到达。

`escape_target` 和 `local_minimum` 在非引导期为 None。`escape_count`、`recovery_count`、`abort_count` 分别计触发、恢复和中止。引导点没有全局可达性保证，绕行时其它障碍仍参与候选净距和已启用的风险评估。

### 完整组合与开关

先判定引导目标，再调整控制采样，使用同一批受约束候选。三个开关分别记作 \(b,a,e\)，其中 \(e_t\) 还要求本步正在引导。引导时 \(p_t=p_{vt}\)，否则 \(p_t=p_{goal}\)。给阶段四的首控影响排序传入已含引导和屏障的基础代价。

\[
J_i=J_{\mathrm{MPPI},i}(p_t)+aB_i+e_tR_i
+b\left(12U_i+18\mathbf{1}[U_i>0.05]\right).
\]

\(U_i\) 为阶段四的几何或统计上界。保留 `uniform`、`threshold`、`boundary`、`influence` 四种候选预算策略。输出计划仍独立用 `threshold` 复核，记录在 `last_output_risk_result`。风险模块关闭时概率为 None，风险评估次数为 0。默认不打开未经证实的扩展。

## 闭环结果与失败案例

沿用阶段四验证规模，32 条候选、20 步时域、128/384 检查点，`threshold` 和几何快筛固定开启，无墙钟制动替换。项目日常默认仍为 153 条候选、40 步时域、128/384/1024。步长 0.05 s，最多 600 步。种子 0、1、2 既用于开发检查也用于本次验证。24 个回合包含失败记录。时间只包围 `plan`，均值及 P95 先按回合计算，再对种子等权平均。

| 场景 | CSV 分组 | 到达 / 碰撞 / 超时 | 平均方差倍率 | 平均线 / 角速度采样方差 | 规划均值 / P95 (ms) |
|---|---|---:|---:|---:|---:|
| E | budget | 0 / 0 / 3 | 1.000 | 0.2025 / 0.7225 | 5.36 / 6.87 |
| E | escape | 3 / 0 / 0 | 1.000 | 0.2025 / 0.7225 | 5.37 / 6.42 |
| E | full | 3 / 0 / 0 | 0.802 | 0.1625 / 0.5797 | 5.62 / 6.94 |
| B | budget | 0 / 0 / 3 | 1.000 | 0.2025 / 0.7225 | 6.98 / 8.29 |
| B | explore | 0 / 0 / 3 | 1.526 | 0.3089 / 1.1022 | 7.35 / 9.30 |
| D | budget | 3 / 0 / 0 | 1.000 | 0.2025 / 0.7225 | 11.73 / 26.35 |
| D | explore | 3 / 0 / 0 | 1.176 | 0.2381 / 0.8497 | 12.12 / 25.55 |
| D | full | 3 / 0 / 0 | 1.176 | 0.2381 / 0.8497 | 11.67 / 24.10 |

`budget` 仅开预算，`escape` 加脱困，`explore` 加自适应探索和屏障，`full` 三项全开。方差单位分别为 (m/s)² 和 (rad/s)²。CSV 的 `first_escape_step` 和 `first_recovery_step` 从第 1 次规划计数，无事件时留空。

| E 种子 | 仅预算超时后距目标 (m) | 加脱困的触发 / 恢复 / 到达步 | 全开的触发 / 恢复 / 到达步 |
|---|---:|---:|---:|
| 0 | 4.049 | 158 / 440 / 534 | 156 / 433 / 528 |
| 1 | 4.233 | 157 / 418 / 518 | 152 / 411 / 511 |
| 2 | 4.452 | 153 / 417 / 519 | 150 / 413 / 515 |

- **E 的代价**　仅预算时均停在凹陷内。开启脱困的六个回合各触发一次、恢复一次，无引导中止。两组到达路径均长分别为 23.38 m、23.17 m。种子 0 只加脱困时最小真实净距约 3.6 cm，成功到达仍需关注贴障风险。
- **B 的失败**　两组均在第 600 步超时。种子 0 加探索只走了 2.246 m，结束时仍距目标 8.423 m。倍率在三个回合合计覆盖 0.50–1.77。居中穿过窄门时每侧仅余 0.17 m，小于原有及新增屏障的 0.38 m 尺度。短时域和近障代价可能抑制穿越，尚未分离两者的影响。
- **D 的对照**　倍率覆盖 0.50–1.61。加探索后平均每步计时从 11.73 ms 变为 12.12 ms，平均路径从 11.138 m 变为 11.188 m。对应全开组没有静态阻挡，脱困未触发，执行状态与探索组逐帧一致。计时差异不能据此解释为优化。
- **独立性边界**　脚本核对同种子各组共同前缀的障碍真值，以及 E 脱困激活前的执行轨迹。单元测试覆盖三个开关的八种组合、四种预算策略和关闭预算后的独立控制器回放。模块可独立启停，激活后仍会通过候选代价和闭环状态相互影响。B、E 为静态，几何层已定性，MC 次数为零。D 确实调用了 MC。

全量运行 `python -m pytest -q` 得到 **288 passed**，包含原有 247 项和新增 41 项。另按 CSV 重新计算了上表全部八组的指标，绘图时将缺字警告作为错误检查。

## 遗留问题

本轮没有做 30 种子批量实验。尚未验证跨种子统计差异、同墙钟预算下的表现和运动平滑性。B 需要分开检查方差、软屏障和预测时域。纯动态困陷、遮挡下的连通区域估计、引导途中环境变化，以及倒车受限的平台仍待验证。没有观察到碰撞不能外推为安全保证。
