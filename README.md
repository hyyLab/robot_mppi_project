# BARA-MPPI: Budget-Aware Risk-Adaptive MPPI

面向动态不确定环境的**预算感知风险自适应 MPPI**（Budget-Aware Risk-Adaptive MPPI）—— 纯 Python 的二维移动机器人动态避障仿真与基准平台。

> **阶段三已完成**。DWA、标准 MPPI 和风险感知 MPPI 在 18 次配对闭环验证中共 17 次到达、1 次碰撞。查看[基线说明与失败复盘](docs/PHASE3_BASELINES.md)、[逐回合数据](results/phase3_validation.csv)和[轨迹图](results/phase3_validation.png)。

## 复核阶段三

在仓库根目录运行下列命令。验证脚本覆盖本阶段的 CSV 和 PNG，规划计时会随机器负载变化。

```powershell
python -m pytest -q
python -m scripts.phase3_validate
```

## 复核阶段二

查看[仿真接口与测试记录](docs/PHASE2_SIM.md)、[机器人运动图](results/phase2_robot_motion.png)和[六类场景图](results/phase2_scenarios.png)。

```powershell
python -m pytest -q
python -m scripts.plot_phase2
```

## 复核阶段一

查看[研究报告](docs/PHASE1_RESEARCH.md)、[对比图](results/phase1_mc_study.png)与[任务书](docs/TASK_BRIEF.md)。汇总命令读取已提交的 CSV，复跑命令另存一份，避免覆盖原始计时。

```powershell
python scripts/check_env.py
python -m pytest -q
python scripts/mc_budget_study.py --summary-only
python scripts/mc_budget_study.py --out results/replay
```

## 目标

建立一个可在本地电脑快速运行的二维移动机器人仿真平台，以 MPPI（Model Predictive Path Integral control）为基础，对比 DRA-MPPI、MPPI-DBaS、DRPA-MPPI 等先进算法的关键机制，研究**风险评估与采样预算的自适应分配**方法，并在相同实验条件和计算预算下与基线公平比较。

## 目录结构

```
robot_mppi_project/
├── README.md
├── requirements.txt
├── config/                 # default.yaml / benchmark.yaml / algorithms.yaml
├── environment/            # robot.py / obstacles.py / simulator.py / scenarios.py
├── algorithms/             # base.py / dwa.py / mppi.py / risk_mppi.py / adaptive_mppi.py / drpa_mppi.py / bara_mppi.py
├── risk/                   # prediction.py / collision_probability.py / adaptive_mc.py / confidence.py
├── experiments/            # benchmark.py / ablation.py / scenarios.py
├── evaluation/             # metrics.py / statistics.py / visualization.py
├── scripts/                # 环境检查、离线实验、仿真出图与闭环验证
├── tests/                  # 单元测试
├── results/                # 原始实验数据与图表
├── docs/                   # 任务书、调研报告与仿真接口
├── main.py                 # 单次实验入口
└── run_benchmark.py        # 批量基准入口
```

模块之间保持相互独立：算法只依赖 `environment` 与 `risk` 的接口，实验统计只依赖 `evaluation`。

## 运行环境

- Windows 11，Python 3.10+
- 仅使用 `numpy`、`scipy`、`matplotlib`、`pandas`、`pyyaml`、`pytest`（`numba` 可选，后续按需启用）
- 第一阶段不依赖 ROS / Gazebo / Isaac Sim / Docker / GPU

```bash
pip install -r requirements.txt
```

## 计划路线

| 阶段 | 内容 | 状态 |
|---|---|---|
| 阶段一 | 文献调研、环境检查与离线风险预算验证 | 已完成 |
| 阶段二 | 仿真平台：机器人、障碍物、地图、运动模型 | 已完成 |
| 阶段三 | 基线：DWA、标准 MPPI、风险感知 MPPI | 已完成 |
| 阶段四 | BARA-MPPI：自适应风险计算预算等模块 | 待开始 |
| 阶段五 | 批量实验：多场景 × 30 seeds，CSV / 图表 / 统计 | 待开始 |
| 阶段六 | 分析、消融与总结报告 | 待开始 |

## 说明

- 本项目中的 DRA-MPPI、MPPI-DBaS、DRPA-MPPI 等基线若为自行实现，均为**论文启发的独立复现 / 简化实现**，不是官方原版代码。
- 所有实验数据必须真实保留，不得伪造；不预先假设新算法一定优于基线。
- 所有算法共用同一机器人模型、地图、障碍物真实轨迹、起点终点、随机种子与碰撞判定规则。
