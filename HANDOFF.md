# robot_mppi_project · 9.2 完成后交接

## 1. 当前总目标与验收标准

下一会话从 9.3 单独改进窄门引导，目标是在保持动态避障和 8 ms 可用性的同时提升到达率，随后按已确认计划做消融和独立验证。

- 两个历史批次 0–29、1000–1029 各 180 回合，原生到达分别至少 157、154，第一批争取 165。离散碰撞保持 0，帧间核验不新增。B 各 ≥15/30、E 各 30/30、C/D/F 各批合计 ≥89/90。
- 原生回合等权规划均值 ≤3 ms，F 的回合 P95 均值 ≤8 ms。8 ms 超期率全局 ≤1%、各场景 ≤3%，相对自身原生损失 ≤3 次到达，碰撞目标 0，超过 1 次不通过。这些正式条件尚未全量验证。

## 2. 已完成改动清单

- 起点 63c6563。9.1 提交 9d0e6ab。risk/adaptive_mc.py 中 geometric_bounds、_builtin_sampler、AdaptiveMCEvaluator.evaluate 批量化几何和 MC、保留父流种子消耗、延迟建流。risk/confidence.py 的 interval_table 按检查点缓存 CP 表。scripts/phase9_equivalence.py 的 compare 与 tests/test_risk_equivalence.py 做回归。pytest.ini 限定默认发现 tests。results/phase9_equivalence/ 含 config.yaml、episodes.csv、steps.csv.gz。
- 9.2 与本交接同一提交。algorithms/bara_mppi.py 的 BARALite 沿用 full 的探索、屏障、脱困与上界计价。risk/adaptive_mc.py 的 velocity_envelope 和 shared_worlds 结合 risk/shared_mc.py 的 shared_sampler，单档 128 世界，输出单独复核。algorithms/drpa_risk.py 的 DRPARisk64 组合 DRPA 与固定 64 世界点估计。
- experiments/scenarios.py、scripts/phase3_validate.py 的 canonical_algorithm / build_planner 增加显式名称，experiments/benchmark.py 的 run_episode 新增 trace。scripts/phase9_validate.py 的 run / summarize / audit 生成并重放小试。tests/test_bara_lite.py、tests/test_drpa_risk.py、tests/test_phase9_validate.py 是新增测试。results/phase9_pilot/ 保存 config.yaml、episodes.csv、actions.csv.gz、summary.csv。完整报告 docs/PHASE9_PILOT.md。

## 3. 已运行验证与真实结果

- 从项目根目录运行 `python -B -m pytest -q -p no:cacheprovider`，9.1 为 358 passed，9.2 为 369 passed。起初发现 work/phase7/test_models.py 在 pytest 收集时重复追加定义，已核对并还原受影响的测试。暂存的组合测试曾触发 ModuleNotFoundError: No module named 'algorithms.drpa_risk'，已完成集成并复验。当前无未通过测试。
- `python -B -m scripts.phase9_equivalence --reference work/phase9_dev/original.py --out results/phase9_equivalence` 逐步对照 18 回合，6,236 步控制一致，均值 11.449 → 3.037 ms，F 回合 P95 均值 13.521 ms。复跑要另选新目录，原始评估器提取见报告。
- `python -B -m scripts.phase9_validate --out results/phase9_pilot`，`python -B -m scripts.phase9_validate --audit --out results/phase9_pilot`。A–F 开发种子 0–2 共 144 回合、50,987 步。Lite 原生及 8 ms 均 16/18 到达，零观测碰撞，原生均值 1.694 ms，F 回合 P95 均值 3.548 ms，截止超期 4/6,421。优化后 full 到达 16→15。简单组合和 DRPA 均 17→17。B 仍只有 Lite 1/3，DRPA 两组 2/3。Lite 原生动态平均净距 0.224 m，但比 full 平均慢 1 s 完成任务。小试不足以证明优越性。

## 4. 未完成事项与下一步第一条指令

1. 先完整阅读本文件、docs/PHASE9_PILOT.md、上面列出的关键实现和测试，核对 `git status --short --branch`、`git log -2 --oneline` 并运行 `python -m scripts.phase9_validate --audit --out results/phase9_pilot`。读 algorithms/drpa_mppi.py、algorithms/adaptive_mppi.py、algorithms/mppi.py、environment/scenarios.py 及 docs/PHASE7_VALIDATION.md、docs/PHASE8_DEADLINE.md。
2. 9.3 单独开发可关闭的窄门引导。从当前观测的膨胀圆识别间隙，考虑门前、中心、门后引导点，全障碍净距检验和切换滞回。分别消融局部屏障和引导。保留 E 的原始脱困，记录实际过门、绕外侧、引导状态和连续净距。每步先测试再汇报。
3. 9.4–9.6 组合消融、冻结配置、完整原生与截止试验，最后才使用全新预留 2000–2029。加入 MPPI、RiskMPPI、DRPAMPPI、BARA-full、DRPA-Risk64、BARA-Lite 与新引导版本。预先声明比较族，做精确 McNemar、按种子交换、Holm 和种子聚类 bootstrap 5,000 次。报告所有失败、原始数据和局限，commit 不 push。

## 5. 关键约束与已排雷结论

- 用户要求所有读写、命令和 git 在项目根目录内。不要泄露凭据，不压缩、不换模型。多 Agent 分工不重叠。已有结果不覆盖，不挑种子，历史批已看过，不能充作全新盲测。到 78–80 轮或接近 180K–200K 输入时更新本文件并停下。
- 诊断暂存 work/phase9_diagnosis_63c6563/，未纳入 Git。两批 B 关闭预算后 full 的 60 回合结局、步数、路径、净距和控制变化与历史吻合，187 次脱困引导的末段连线全部与膨胀障碍相交。该现象也见于成功回合，不证明唯一致因。48 次超时中 36 次只越过两列。门中心净距 0.17 m、解除门槛 0.20 m、软代价尺度 0.38 m、绕行额外边距 0.60 m。不得写死 B 坐标或读取未来真值。
- 保留严格穿入判定、运动学约束及原截止规则。plan 完整返回后 >8 ms 才制动，内部更新保留，仿真每步 50 ms。样本上限不保证墙钟硬实时。不要在旧七算法列表直接插入新算法以免破坏阶段八顺序与历史分析。不要直接执行 work/phase7/test_models.py。
