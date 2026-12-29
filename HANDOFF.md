# robot_mppi_project · 9.5 完成后交接

## 1. 当前总目标与验收标准

9.5 已冻结 Lite-Guide，完成原生和 8 ms 两批历史种子的正式验证，所有历史验收项达标。下一轮 9.6 在不改方案的前提下预注册 2000–2029 独立盲测，完成全批及最终报告。9.5 未使用这批种子。新的独立盲测尚未验证。

- 历史目标保持原文口径。0–29、1000–1029 各 180 回合，原生到达分别至少 157、154，首批争取 165。离散碰撞 0、帧间核验不新增。B 各 ≥15/30、E 各 30/30、C/D/F 各批合计 ≥89/90。
- 原生回合等权规划均值 ≤3 ms，F 回合 P95 均值 ≤8 ms。8 ms 超期率全局 ≤1%、各场景 ≤3%，相对自身原生净损失 ≤3 次到达，碰撞目标 0，超过 1 次不通过。9.6 的总体到达门槛在看预留结果前明确，不能从两批历史分数事后择优认定。

## 2. 已完成改动清单

9.5 从干净的 05d4d3f 开始。计时前提交 05f1f30，正式实验、报告和本文件在随后同一提交。未改控制器、通用默认值、旧七算法顺序或阶段八制动。

- `config/phase9_formal.yaml`、`docs/PHASE9_FORMAL_PLAN.md` 冻结参数、种子、七组两模式、执行顺序、主终点和检验族。`evaluation/phase9_formal.py` 的 BATCHES、ALGORITHMS、PAIRS、comparisons 检查完整设计并独立处理每批。复用 `evaluation/phase9_ablation.py` 的 summarize、comparisons 和 `evaluation/validation.py` 的 holm、_seed_swap_p。
- `scripts/phase9_ablation.py` 提取 run_scene、save_tables，让 check_prefix 和 audit_scene 接收预定顺序，兼容恢复时单档检查点的 CSV 类型。`scripts/phase9_formal.py` 的 design、schedule、run、merge_blocks、analyze 核对实际构造、批次顺序、分块断点、执行重放、汇总和配对。9.4 旧分块与预注册未改。
- `scripts/phase9_formal_summary.py` 的 verify、acceptance、history 从现存分块严格重算统计，输出逐项验收和历史核对。`scripts/phase9_formal_plot.py` 的 draw 从逐步表画 F/17、F/1028 净距。`tests/test_phase9_formal.py`、`tests/test_phase9_formal_stats.py` 共新增 14 项，覆盖完整排程、恢复、错配拒绝、截止、统计与验收边界。
- `docs/PHASE9_FORMAL.md` 为完整结果与限制。`results/phase9_formal/` 含 config.yaml、acceptance.csv、history.csv、clearance_F.png。first/ 和 second/ 各含 episodes_A.csv 至 episodes_F.csv、actions_A.csv.gz 至 actions_F.csv.gz、episodes.csv、failures.csv、summary.csv、comparisons.csv。两批分别存放，原始数据和全部失败均保留。
- 既往实现索引。9.1 9d0e6ab 优化 `risk/adaptive_mc.py`、`risk/confidence.py`。9.2 36a22b5 增加 `algorithms/bara_mppi.py` 的 BARALite、`algorithms/drpa_risk.py` 的 DRPARisk64、`risk/shared_mc.py`。9.3 196df73 增加 `algorithms/narrow_passage.py` 的 PassageTracker、`algorithms/drpa_mppi.py` 和 `algorithms/adaptive_mppi.py` 的开关、`evaluation/passage_crossings.py` 的 crossings、`scripts/phase9_narrow.py` 的 PassageTrace。9.4 05d4d3f 完成组合消融。显式名称及构造见 `experiments/scenarios.py`、`scripts/phase3_validate.py`，正式闭环、计时及动作跟踪见 `experiments/benchmark.py` 的 run_episode。

## 3. 已运行验证与真实结果

以下命令均在仓库根目录，PowerShell 设置 `$env:MPLBACKEND = "Agg"`。

- `python -m pytest -q` 起点 410 passed，最终 424 passed（35.64 s）。`python -m scripts.phase9_ablation --analyze --out results/phase9_ablation` 共享代码提取前后均核验 1,440 回合、512,760 步通过。9.4 开发批两个方法分别 6/52、0/52 通过 Holm，不能合并进正式独立样本。
- 依序执行 `python -u -m scripts.phase9_formal --batch first`、同命令追加 `--analyze`，再对 second 执行同样两条。first 2,520 回合、882,916 步，原生到达/碰撞/超时 1032/18/210，截止 997/48/215。second 2,520 回合、891,808 步，原生 1022/21/217，截止 982/60/218。12 个分块执行重放全过。总计 5,040 回合、1,774,724 步、1,007 个离散失败。第二批 F/1025 的 MPPI、DRPAMPPI 各两模式共 4 次仅帧间新增，均为离散到达，保留线性判定。
- Lite-Guide 两批各模式均 180/180，离散、连续碰撞和到达损失全为 0。原生 B、E 各 30/30，动态 90/90，B 各过门 90/90。原生均值 2.151、1.974 ms，F 回合 P95 均值 3.982、4.315 ms。截止 18/59,724、17/61,107 步超期，最差场景 F 0.1283%、B 0.0681%。第一批两种校正检验均通过 13/24，第二批均 17/24。相对六组到达优势均通过，碰撞差跨两批均通过的只有截止相对 BARA-full。
- `python -W error::FutureWarning -m scripts.phase9_formal_summary` 重复通过。39 条验收记录中两批各 17 项硬性检查全通过，8 行历史对照共 1,440 对原生回合，结局、步数、风险次数、路径长度和离散净距无不符。`python -m scripts.phase9_formal_plot` 完成。报告 25 个链接、14 行总体结果及 24 个到达差和区间已核对。
- 第二批后台退出码 0。曾出现 `FutureWarning: The behavior of DataFrame concatenation with empty or all-NA entries is deprecated.` 源于 A–E 空穿入字段和 F 数值合并。merge_blocks 已统一数值类型。首次逐字比较文件换行差异引发 `AssertionError`，按行及逐值精确对照均通过，未替换原始数据、未重新计时。当前无未通过测试。

## 4. 未完成事项与下一步第一条指令

1. 9.6 先执行 `git status --short --branch`、`git log -2 --oneline`，读本文件、`docs/PHASE9_FORMAL_PLAN.md`、`docs/PHASE9_FORMAL.md`、`config/phase9_formal.yaml`、`results/phase9_formal/config.yaml`、第 2 节关键实现及测试。对照 `docs/PHASE9_ABLATION.md`、`docs/PHASE9_NARROW.md`、`docs/PHASE9_PILOT.md`、`docs/PHASE8_DEADLINE.md`、`docs/PHASE7_VALIDATION.md`、`docs/PHASE5_BENCHMARK.md`。设置 Agg 后运行 `python -m pytest -q` 和 `python -m scripts.phase9_formal_summary`。无需重跑历史计时。
2. 在首次接触盲测结果前另行预注册 9.6，列出盲测到达门槛与其他验收线、组别、随机顺序、两个模式及统计族。建议延续七组、两模式、六场景、30 种子，每个模式各 180 对，按 Lite-Guide 减六对照的到达与离散碰撞各做双侧精确 McNemar、按种子整体置换，每法 24 项 Holm、5,000 次种子簇 bootstrap。独立入口、独立目录和断点，不修改 9.5 的批次常量或快照。先用合成数据或开发种子验证。只在获授权开展 9.6 时运行预留 2000–2029。
3. 串行完整跑完再分析，复核动作与连续碰撞，全部失败计入，逐项判定。与两批历史数据分开展示，写最终报告并更新交接。全量测试后 commit，不 push。不得据盲测调整参数再把同一批称为盲测。

## 5. 关键约束与已排雷结论

- 所有命令、读写和 Git 留在用户指定的 robot_mppi_project。纯 Python + numpy/scipy/matplotlib/pandas/pyyaml/pytest。勿执行 `work/phase7/test_models.py`，它有写入副作用。pytest.ini 仅收集 tests。不要泄露凭据、不压缩、不切模型。任务分工不重复。接近 78–80 轮或 180K–200K 输入时先更新交接再停。
- Lite-Guide 是显式 BARALite 名称，原探索、软屏障、脱困保留，narrow_guidance 开，narrow_barrier 关。32 候选 × 20 步，128 共享世界单检查点，输出独立复核。通用 bara 段不等于实际构造。不要把新组插入旧七组。只读当前观测，不写死 B 坐标，不读取未来状态。穿门数按实际轨迹首次正向跨越，选门、引导、穿门和到达须区分。
- 严格负净距才判碰，原速度/加速度限制与仿真 50 ms 步长不变。plan 全部返回后严格 >8 ms 才保留内部更新并执行一次原制动，恰好 8 ms 采纳。不可将单次墙钟当作硬实时保证。F/17 截止 5 次制动后最近 40.88 mm，F/1028 两模式无制动仍近至 1.72 mm。小正净距不保证实际安全，连续线性口径也有曲线误差。
- 接口中断不代表计时进程失败。先查后台退出状态、快照、场景断点与已存汇总，绝不并发启动第二个计时任务或重测替换。正式两批历史数据已全部提交在本地，无需重跑。
