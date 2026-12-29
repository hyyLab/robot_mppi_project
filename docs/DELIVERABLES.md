# 最终交付清单

对照[任务书第 13 节](TASK_BRIEF.md#13-最终交付物)逐项定位。首次检查可从[运行说明](../README.md)开始，评审实验结论可直接看[最终报告](FINAL_REPORT.md)和[四张流程图](ALGORITHM_FLOWCHART.md)。

| 序号 | 任务书交付项 | 文件或目录 | 内容与核验方式 |
|---:|---|---|---|
| 1 | 完整 Python 项目源码 | [仿真](../environment/) · [规划器](../algorithms/) · [风险](../risk/) · [实验](../experiments/) · [评测](../evaluation/) · [脚本](../scripts/) · [测试](../tests/) | 由 [benchmark](../experiments/benchmark.py) 组织回合，[构建器](../scripts/phase3_validate.py) 创建规划器。批量兼容入口为 [run_benchmark.py](../run_benchmark.py) |
| 2 | 可重复运行的环境配置 | [依赖](../requirements.txt) · [环境检查](../scripts/check_env.py) · [默认参数](../config/default.yaml) · [基准参数](../config/benchmark.yaml) · [运行快照](../results/phase5_benchmark/benchmark_config_snapshot.yaml) | README 列出已验证版本与安装命令。物理参数、预测时域、候选规模与检查点可和快照交叉核对 |
| 3 | 论文与代码调研报告 | [阶段一研究报告](PHASE1_RESEARCH.md) · [离线研究脚本](../scripts/mc_budget_study.py) | 对照 MCMP、MA-ES Racing、DM-MPPI 等先例，说明源码条件、适用边界和研究定位 |
| 4 | 各算法实现说明 | [仿真接口](PHASE2_SIM.md) · [基线](PHASE3_BASELINES.md) · [风险预算](PHASE4_BUDGET.md) · [探索、脱困与组合](PHASE5_EXTENSIONS.md) | 说明论文启发、自选参数、模块开关、碰撞事件和决策顺序。对照均为本地独立实现 |
| 5 | 基线实验结果 | [逐回合 CSV](../results/phase3_validation.csv) · [执行轨迹](../results/phase3_validation.png) · [批量汇总](../results/phase5_benchmark/phase5_benchmark_summary.csv) | 阶段三用 A、C 测试 DWA、MPPI、RiskMPPI。阶段五按统一基准规模重新比较全部场景 |
| 6 | 改进算法实验结果 | [阶段五批量报告](PHASE5_BENCHMARK.md) · [配对统计](../results/phase5_benchmark/phase5_benchmark_paired.csv) · [失败案例](../results/phase5_benchmark/phase5_benchmark_failures.csv) | 核查 BARA-budget 和 BARA-full 的到达、碰撞、净距、路径、平滑性及延时。配对表含原始检验，报告另列二元精确检验与 Holm 校正 |
| 7 | 消融实验结果 | [四种预算策略](../results/phase4_budget.csv) · [扩展开关](../results/phase5_extension.csv) · [A–F 定义](../experiments/ablation.py) · [六版本对照表](PHASE5_BENCHMARK.md#消融-af) | A–F 按算法名选自主基准同批回合，DWA 为外部对照。开关验证中的 escape 还包含预算，批量版本 E 仅启用脱困 |
| 8 | CSV 原始数据 | [离线候选](../results/phase1_mc_candidates.csv) · [离线更新](../results/phase1_mc_study.csv) · [全部基准回合](../results/phase5_benchmark/phase5_benchmark_episodes.csv) | 另见第 5、7 项各阶段 CSV。主表用场景、种子和算法联合定位，含失败记录。汇总表和配对表均为派生数据 |
| 9 | 主要对比图表 | [离线预算](../results/phase1_mc_study.png) · [机器人运动](../results/phase2_robot_motion.png) · [六场景](../results/phase2_scenarios.png) · [基线](../results/phase3_validation.png) · [预算](../results/phase4_budget.png) · [扩展](../results/phase5_extension.png) · [主基准](../results/phase5_benchmark/phase5_benchmark.png) | 按实验阶段查看。主图给出到达率、路径、最小净距和规划耗时的均值与 95% 区间 |
| 10 | 算法流程图 | [ALGORITHM_FLOWCHART.md](ALGORITHM_FLOWCHART.md) | 四张 Mermaid 图分别覆盖 MPPI 主循环、三层风险预算、BARA-full 开关与消融结构 |
| 11 | 实验总结报告 | [FINAL_REPORT.md](FINAL_REPORT.md) | 第五节逐项回答八个问题，第六节给出失败复盘、适用边界和下一轮实验 |
| 12 | README 运行说明 | [README.md](../README.md) | 安装、测试、小规模运行、分阶段复现、断点续跑、完整基准与消融命令 |

## 核验顺序

1. 按 README 建立环境，在项目根目录执行 `python -m pytest -q`。先用小规模命令检查 CLI 和结果写入。
2. 在[正式结果目录](../results/phase5_benchmark/)查看参数快照和 episodes。用 `scenario + seed + algorithm` 定位回合，和 failures、summary 交叉核对。配对差的方向由 `algorithm − baseline` 决定。
3. 对照主报告检查推断边界。阶段四是小样本预算策略试验，阶段五是七算法原生闭环比较。若要复跑并保留原始计时，按 README 将新结果写入独立目录。

[项目根目录](../)下的 `work/` 与 `results/phase5_smoke*/` 仅供本地验证，不属于交付数据。
