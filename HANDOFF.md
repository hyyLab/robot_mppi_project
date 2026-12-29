# robot_mppi_project · 9.3 完成后交接

## 1. 当前总目标与验收标准

9.3 已完成。下一会话从 9.4 组合消融开始，检验窄门引导与各模块的贡献，再决定冻结配置和独立验证方案。以下六场景验收目标保持不变。

- 两个历史批次 0–29、1000–1029 各 180 回合，原生到达分别至少 157、154，第一批争取 165。离散碰撞保持 0，帧间核验不新增。B 各 ≥15/30、E 各 30/30、C/D/F 各批合计 ≥89/90。
- 原生回合等权规划均值 ≤3 ms，F 的回合 P95 均值 ≤8 ms。8 ms 超期率全局 ≤1%、各场景 ≤3%，相对自身原生损失 ≤3 次到达，碰撞目标 0，超过 1 次不通过。这些正式条件尚未全量验证。

## 2. 已完成改动清单

- 起点 63c6563。9.1 提交 9d0e6ab。risk/adaptive_mc.py 中 geometric_bounds、_builtin_sampler、AdaptiveMCEvaluator.evaluate 批量化几何和 MC、保留父流种子消耗、延迟建流。risk/confidence.py 的 interval_table 按检查点缓存 CP 表。scripts/phase9_equivalence.py 的 compare 与 tests/test_risk_equivalence.py 做回归。pytest.ini 限定默认发现 tests。results/phase9_equivalence/ 含 config.yaml、episodes.csv、steps.csv.gz。
- 9.2 提交 36a22b5。algorithms/bara_mppi.py 的 BARALite 沿用 full 的探索、屏障、脱困与上界计价。risk/adaptive_mc.py 的 velocity_envelope 和 shared_worlds 结合 risk/shared_mc.py 的 shared_sampler，单档 128 世界，输出单独复核。algorithms/drpa_risk.py 的 DRPARisk64 组合 DRPA 与固定 64 世界点估计。
- experiments/scenarios.py、scripts/phase3_validate.py 的 canonical_algorithm / build_planner 增加显式名称，experiments/benchmark.py 的 run_episode 新增 trace。scripts/phase9_validate.py 的 run / summarize / audit 生成并重放小试。tests/test_bara_lite.py、tests/test_drpa_risk.py、tests/test_phase9_validate.py 是新增测试。results/phase9_pilot/ 保存 config.yaml、episodes.csv、actions.csv.gz、summary.csv。完整报告 docs/PHASE9_PILOT.md。

- 9.3 与本交接同一提交，起点为干净的 36a22b5。algorithms/narrow_passage.py 的 Gate、_gates、_clearance、PassageTracker 做静态膨胀圆对识别、三点引导、全观测连线复核、阶段锁定和失败冷却。algorithms/drpa_mppi.py 的 DRPAMPPI.plan、escape_target、_costs、_barrier_cost 接入两个默认关闭的开关。algorithms/adaptive_mppi.py 的 barrier_cost、_barrier_cost 只调整额外软屏障。
- experiments/scenarios.py 的 NARROW_VARIANTS 和 scripts/phase3_validate.py 的 build_planner 暴露 BARA-Lite、Lite-Barrier、Lite-Guide、BARA-Narrow。experiments/benchmark.py 的 run_episode 新增计时外 on_step。evaluation/passage_crossings.py 的 crossings 独立记录真实正向跨越。scripts/phase9_narrow.py 的 PassageTrace、run、paired_times、audit 和 scripts/phase9_narrow_plot.py 的 draw 完成小试、交错计时、重放和绘图。
- tests/test_narrow_passage.py、tests/test_passage_crossings.py、tests/test_phase9_narrow.py 共新增 32 项。docs/PHASE9_NARROW.md 记录方法、数据、失败和限制。results/phase9_narrow/ 下 config.yaml、episodes.csv、actions.csv.gz、summary.csv、paired.csv.gz、paths.png 为本次数据。

## 3. 已运行验证与真实结果

- 从项目根目录运行 `python -B -m pytest -q -p no:cacheprovider`，9.1 为 358 passed，9.2 为 369 passed。起初发现 work/phase7/test_models.py 在 pytest 收集时重复追加定义，已核对并还原受影响的测试。暂存的组合测试曾触发 ModuleNotFoundError: No module named 'algorithms.drpa_risk'，已完成集成并复验。当前无未通过测试。
- `python -B -m scripts.phase9_equivalence --reference work/phase9_dev/original.py --out results/phase9_equivalence` 逐步对照 18 回合，6,236 步控制一致，均值 11.449 → 3.037 ms，F 回合 P95 均值 13.521 ms。复跑要另选新目录，原始评估器提取见报告。
- `python -B -m scripts.phase9_validate --out results/phase9_pilot`，`python -B -m scripts.phase9_validate --audit --out results/phase9_pilot`。A–F 开发种子 0–2 共 144 回合、50,987 步。Lite 原生及 8 ms 均 16/18 到达，零观测碰撞，原生均值 1.694 ms，F 回合 P95 均值 3.548 ms，截止超期 4/6,421。优化后 full 到达 16→15。简单组合和 DRPA 均 17→17。B 仍只有 Lite 1/3，DRPA 两组 2/3。Lite 原生动态平均净距 0.224 m，但比 full 平均慢 1 s 完成任务。小试不足以证明优越性。

- 9.3 先核验 9.2 的 144 回合和基线 369 项。用 PowerShell 设 `$env:MPLBACKEND = "Agg"` 后 `python -m pytest -q` 最终为 401 passed。基线自动尝试 Qt 时曾打印 `Windows fatal exception: code 0xc0000139`，进程退出码 0，改用 Agg 后未复现。新测试先红后绿。补测发现首次在门内选门时可能回指入口，已修正并用最终代码重放。当前无未通过测试。
- `python -m scripts.phase9_narrow --out results/phase9_narrow` 在新目录完成 B/E 各 0、1、2，四组 × 原生和 8 ms，共 48 回合。只读复核 `python -m scripts.phase9_narrow --audit --out results/phase9_narrow` 逐步重放 24,384 步通过。38 到达、10 超时，零观测离散碰撞、零帧间穿入。两种模式 B 到达数均为 Lite 1/3、屏障单开 0/3、引导单开 3/3、双开 3/3。后两组在每种模式都实际过门 9/9，全批无外绕。E 全部 3/3，轨迹控制与 9.2 Lite 逐步相同。
- 双开原生 B/E 回合等权均值 2.632 ms，8 ms 下 2.733 ms，0/2,789 步超期。独立闭环相对 Lite 分别为 −9.64%、+4.05%。同一批双开原生观测再用 `python -m scripts.phase9_narrow --paired --out results/phase9_narrow` 测得 2.874 → 2.978 ms，增幅 3.61%。`python -m scripts.phase9_narrow_plot --out results/phase9_narrow` 已生成六张轨迹子图。重测、交错计时和绘图请另用新目录。

## 4. 未完成事项与下一步第一条指令

1. 下一会话先执行 `git status --short --branch` 和 `git log -2 --oneline`，完整阅读 HANDOFF.md、docs/PHASE9_NARROW.md、docs/PHASE9_PILOT.md、docs/PHASE7_VALIDATION.md、docs/PHASE8_DEADLINE.md 及第 2 节列出的关键代码和测试。用 Agg 运行 `python -m pytest -q` 与 `python -m scripts.phase9_narrow --audit --out results/phase9_narrow`，核验后再开始 9.4。
2. 9.4 按约定做组合消融，先列比较组和评价口径，保留 Lite-Guide 与 BARA-Narrow 的区分，检查动态避障、E 原绕行和 8 ms 开销。引导单开与双开在本次小试到达数相同，双开没有已证实的额外收益。不可据此宣布配置已冻结。开发阶段不要动用预留种子。
3. 9.5–9.6 再冻结配置、做完整原生与截止试验，最后才使用全新预留 2000–2029。按原计划纳入 MPPI、RiskMPPI、DRPAMPPI、BARA-full、DRPA-Risk64、BARA-Lite 与新引导版本。预先声明比较族，做精确 McNemar、按种子交换、Holm 和种子聚类 bootstrap 5,000 次。报告所有失败、原始数据和局限，commit 不 push。9.4–9.6 在 9.3 会话中均未执行。

## 5. 关键约束与已排雷结论

- 用户要求所有读写、命令和 git 在项目根目录内。不要泄露凭据，不压缩、不换模型。多 Agent 分工不重叠。已有结果不覆盖，不挑种子，历史批已看过，不能充作全新盲测。到 78–80 轮或接近 180K–200K 输入时更新本文件并停下。
- 诊断暂存 work/phase9_diagnosis_63c6563/，未纳入 Git。两批 B 关闭预算后 full 的 60 回合结局、步数、路径、净距和控制变化与历史吻合，187 次脱困引导的末段连线全部与膨胀障碍相交。该现象也见于成功回合，不证明唯一致因。48 次超时中 36 次只越过两列。门中心净距 0.17 m、解除门槛 0.20 m、软代价尺度 0.38 m、绕行额外边距 0.60 m。不得写死 B 坐标或读取未来真值。
- 保留严格穿入判定、运动学约束及原截止规则。plan 完整返回后 >8 ms 才制动，内部更新保留，仿真每步 50 ms。样本上限不保证墙钟硬实时。不要在旧七算法列表直接插入新算法以免破坏阶段八顺序与历史分析。不要直接执行 work/phase7/test_models.py。

- 窄门功能以 BARALite 的 narrow_guidance、narrow_barrier 两个开关独立控制。原始 E 退绕优先。门候选来自静止圆，连线复核包含运动圆。当前净距没有未来安全保证。旧绕行与窄门分别记录，不能把识别到门、完成引导、实际穿门、终点到达混为同一指标。离线统计只适用于本批横向直墙。
- 三个开发种子只用于小试。未重做 9.1、9.2 的历史数据，未改变旧七算法列表。计时波动会改变制动和结局，交错计时没有增加独立样本。全程只操作用户指定的 robot_mppi_project 项目目录。
