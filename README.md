# BARA-MPPI · 机器人动态避障与风险预算

纯 Python 的二维移动机器人仿真与闭环评测项目。在同一组地图上比较七个规划器，研究如何在一次 MPPI 更新内分配碰撞风险样本，以及近障探索和局部脱困能带来什么收益。

**阶段一至八已完成。** [8 ms 等墙钟截止实验](docs/PHASE8_DEADLINE.md) · [独立种子与连续碰撞复核](docs/PHASE7_VALIDATION.md) · [实验总结与八问](docs/FINAL_REPORT.md) · [四张算法流程图](docs/ALGORITHM_FLOWCHART.md) · [任务书](docs/TASK_BRIEF.md) · [十二项交付清单](docs/DELIVERABLES.md)

阶段五主基准覆盖六场景 × 30 个种子 × 7 个规划器，共 **1,260 个回合**。BARA-full 到达 157/180，23 次超时全在密集窄门 B。相对 DRPAMPPI 的到达率优势未达统计显著，平均规划耗时约为其 16 倍。未观测到碰撞不代表安全保证。阶段八用相同种子另跑 1,260 回合，统一采用 8 ms 截止与备用制动。DRPAMPPI 到达 149/180，BARA-full 到达 55/180，后者在 F 有 96.38% 的步骤改用制动。论文启发的对照均为本项目独立简化实现。

![六场景的到达率、执行路径、最小净距与规划耗时](results/phase5_benchmark/phase5_benchmark.png)

## 安装与快速检查

在仓库根目录执行。项目使用 Python 3.10+，建议用已验证的 Python 3.12.3。以下是 Windows PowerShell 示例。依赖见 [requirements.txt](requirements.txt)，使用 CPU 即可，无需 ROS、Docker、GPU 或 Node.js。

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
python scripts/check_env.py
python -m pytest -q
```

[本次验证环境](docs/PHASE1_RESEARCH.md#1-运行环境)使用 NumPy 1.26.4、SciPy 1.13.1、Matplotlib 3.9.2、pandas 2.2.2、PyYAML 6.0.1 和 pytest 7.4.4。依赖文件未锁版本。若需贴近报告的运行环境，可在 Python 3.12 虚拟环境中使用下面的版本组合。

```powershell
python -m pip install numpy==1.26.4 scipy==1.13.1 matplotlib==3.9.2 pandas==2.2.2 PyYAML==6.0.1 pytest==7.4.4
```

先用 MPPI 跑一个种子，再用两个场景和两个种子验证全部规划器。两条命令写入不同的本地目录。

```powershell
python -m experiments.benchmark --scenarios A --seed-values 0 --algorithms MPPI --out work/single
python -m experiments.benchmark --scenarios A F --seeds 2 --all --out work/smoke
```

## 完整复现

### 阶段一至三 · 离线研究、仿真和基线

第一条命令只汇总已提交的离线 CSV，第二条从头运行离线研究。阶段二绘图与阶段三验证的模块入口固定写入 `results/`，会覆盖已有同名图表或 CSV。希望保留阶段三原始计时时，可改用下面的独立目录调用。

```powershell
python scripts/mc_budget_study.py --summary-only
python scripts/mc_budget_study.py --seed 20261228 --trials 50 --repeats 3 --out work/phase1
python -m scripts.plot_phase2
python -m scripts.phase3_validate
```

单独复跑阶段三且保留已提交记录的命令如下。

```powershell
python -c "from pathlib import Path; from scripts.phase3_validate import load_config, validate; validate(load_config(), Path('work/phase3'))"
```

### 阶段四至五 · 预算与扩展开关

阶段四比较四种预算策略的原生运行和 8 ms 截止后的备用制动。阶段五扩展试验检查探索和脱困。这里 `--seeds 0 1 2` 是三个具体种子，`--out` 指向独立目录。省略输出参数会重写 `results/` 中的同名记录。

```powershell
python -m scripts.phase4_validate --seeds 0 1 2 --wall-budget-ms 8.0 --num-samples 32 --horizon 20 --operational-max 384 --out work/phase4
python -m scripts.phase5_validate --seeds 0 1 2 --out work/phase5_extensions
```

### 阶段五批量基准与消融

从头复跑时使用空目录。第二条命令单独运行消融 A–F，六个版本均已包含在第一条的七组中。仅复核报告时可直接读已提交的数据，避免重复运行。

```powershell
python -m experiments.benchmark --all --seeds 30 --out work/benchmark
python -m experiments.ablation --scenarios A B C D E F --seeds 30 --variants A B C D E F --out work/ablation
```

**断点续跑。** 复用原输出目录，重复执行原命令即可。下例仅检查正式目录下的 F，已完成的组合跳过，缺失的组合补跑。即使没有缺失，仍会从目录内全部回合重建统计和图片。环境与绘图库版本可能影响图片。

```powershell
python -m experiments.benchmark --scenarios F --all --seeds 30 --out results/phase5_benchmark
```

- 批量入口的 `--seeds 30` 生成 0–29。指定单个种子用 `--seed-values 7`。显式 `--scenarios` 优先于 `--all` 的场景默认值。`python run_benchmark.py` 是兼容入口。
- 基准将 [benchmark.yaml](config/benchmark.yaml) 覆盖到 [default.yaml](config/default.yaml) 上。自定义 `--config` 文件直接叠加到默认配置。有效参数不同需另选输出目录。默认 MPPI 为 153 条候选、40 步，基准为 32 条、20 步，DWA 仍为 9 × 17 个网格点。
- 每回合写入 episodes，按场景、种子、算法联合去重。summary 为分组均值、标准差与区间，阶段五 paired 记录配对差、区间和未校正检验，failures 保留超时与碰撞。计时随系统负载变化，阶段四的制动替换还可能改变结局。

## 交付物索引

| 阶段 | 已完成内容 | 证据与入口 |
|---|---|---|
| 一 | [文献、源码与查重](docs/PHASE1_RESEARCH.md) | [离线更新](results/phase1_mc_study.csv) · [候选记录](results/phase1_mc_candidates.csv) · [对比图](results/phase1_mc_study.png) |
| 二 | [仿真与运动模型](docs/PHASE2_SIM.md) | [机器人运动](results/phase2_robot_motion.png) · [六类场景](results/phase2_scenarios.png) |
| 三 | [DWA、MPPI、RiskMPPI](docs/PHASE3_BASELINES.md) | [基线记录](results/phase3_validation.csv) · [执行轨迹](results/phase3_validation.png) |
| 四 | [自适应风险预算](docs/PHASE4_BUDGET.md) | [预算消融](results/phase4_budget.csv) · [对比图](results/phase4_budget.png) |
| 五 | [探索和脱困](docs/PHASE5_EXTENSIONS.md) · [批量评测与消融](docs/PHASE5_BENCHMARK.md) | [开关记录](results/phase5_extension.csv) · [开关对照图](results/phase5_extension.png) · [正式结果](results/phase5_benchmark/) |
| 六 | [最终报告](docs/FINAL_REPORT.md) | [流程图](docs/ALGORITHM_FLOWCHART.md) · [交付清单](docs/DELIVERABLES.md) |
| 七 | [独立种子复核与帧间连续碰撞核验](docs/PHASE7_VALIDATION.md) | [1,260 个新回合](results/phase7_benchmark/) · [两批配对对照](results/phase7_benchmark/phase7_benchmark_comparison.csv) · [穿越回放](results/phase7_benchmark/phase7_benchmark_crossings.csv) |
| 八 | [七算法 8 ms 等墙钟截止与备用制动](docs/PHASE8_DEADLINE.md) | [逐步动作与断点](results/phase8_deadline/) · [回合](results/phase8_deadline_episodes.csv) · [汇总](results/phase8_deadline_summary.csv) · [原生配对](results/phase8_deadline_paired.csv) · [图表](results/phase8_deadline.png) |

**阶段五基准文件**　[参数快照](results/phase5_benchmark/benchmark_config_snapshot.yaml) · [回合](results/phase5_benchmark/phase5_benchmark_episodes.csv) · [汇总](results/phase5_benchmark/phase5_benchmark_summary.csv) · [配对](results/phase5_benchmark/phase5_benchmark_paired.csv) · [失败](results/phase5_benchmark/phase5_benchmark_failures.csv) · [图表](results/phase5_benchmark/phase5_benchmark.png)

## 目录结构

```text
robot_mppi_project/
├── algorithms/       # 共用推演、DWA、MPPI、风险、探索、脱困与 BARA
├── environment/      # 差速机器人、障碍运动、六种场景与仿真器
├── risk/             # adaptive_mc.py 三层预算，confidence.py 置信区间
├── config/           # default.yaml 与 benchmark.yaml
├── experiments/      # benchmark.py 批量运行，deadline.py 截止实验，ablation.py 消融
├── evaluation/       # metrics.py 回合评分，statistics.py 配对统计，visualization.py 绘图
├── scripts/          # 环境检查、离线研究、场景绘图和阶段三至五验证
├── tests/            # 单元测试、闭环回归和命令行检查
├── results/          # 已提交数据与 PNG，阶段五、七、八各有独立断点目录
├── docs/             # 任务书、各阶段报告、流程图和交付清单
├── requirements.txt  # Python 依赖
├── run_benchmark.py  # 批量兼容入口
└── main.py           # 预留入口，单次实验请用上面的 benchmark 命令
```

[配置占位文件](config/algorithms.yaml)未参与基准。当前运动预测与碰撞概率计算见 [RiskMPPI](algorithms/risk_mppi.py) 和 [自适应评估器](risk/adaptive_mc.py)。两批数据分别以 [阶段五目录](results/phase5_benchmark/)和[阶段七目录](results/phase7_benchmark/)为准，`results/` 根部的同名 CSV、PNG 是同步副本。
