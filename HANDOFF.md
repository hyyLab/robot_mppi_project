# robot_mppi_project · 9.6 完成后交接

## 1. 当前总目标与验收标准

9.6 已按预注册完成 2000–2029 独立盲测，在同一批次全量复核原生与 8 ms 结果。Lite-Guide 通过 17 项硬性检查与 2 项另列目标。下一步把第 7、8、9 轮的结论并入 `docs/FINAL_REPORT.md`，逐项核对原始表、批次身份、统计口径和限制，不重测或合并独立样本。

- 本次原生硬门槛 ≥165/180，B ≥15/30、E 30/30、C/D/F 合计 ≥89/90，离散碰撞和仅连续新增均为 0。回合等权规划均值 ≤3 ms，F 回合内 P95 再平均 ≤8 ms。
- 截止全局超期率 ≤1%，A–F 各 ≤3%，自身原生到达减截止到达 ≤3，离散碰撞 ≤1 次。另列离散碰撞目标 0 和仅连续新增核验 0。历史首批 required 线 157/180、争取 165，第二批 154/180，仅作历史参照。

## 2. 已完成改动清单

从干净的 `a6bc641` 出发。用户确认后在首次盲测前提交 `8378807`，冻结预注册和实现。结果、报告及交接在后续本地提交。未 push。9.5 的 BATCHES、参数、快照、统计和原始结果均未改。

- `config/phase9_blind.yaml`、`docs/PHASE9_BLIND_PLAN.md` 固定计划、门槛、执行顺序与检验族。`scripts/phase9_blind.py` 的 design 在开发种子 0 核对七组构造与 9.5 快照，schedule 用 [96, 场景零基序号, seed]，_blocks、run 和 analyze 执行断点检查、串行计时和全批重放。独立目录只有一批，不可追加新种子。
- `evaluation/phase9_blind.py` 的 comparisons、acceptance 检查完整队列并逐项判定。复用 `evaluation/phase9_ablation.py` 的 comparisons、summarize，`scripts/phase9_ablation.py` 的 run_scene、check_prefix、audit_scene、save_tables，`scripts/phase9_formal.py` 的 design、merge_blocks。未改共用实现。
- `tests/test_phase9_blind.py`、`tests/test_phase9_blind_stats.py` 新增 15 项测试。开发种子 0、模拟时钟、合成数据覆盖协议、错配拒绝、截止边界、F 中断续跑、整批分析前置检查、统计与验收。
- [9.6 报告](docs/PHASE9_BLIND.md) 对照预注册逐项判定，单列历史 157/180，三批分开展示，附全部配对差及区间、失败与近接案例。`scripts/phase9_blind_plot.py` 的 draw 只读 comparisons.csv 绘制配对图。
- `results/phase9_blind/` 共 19 个文件。config.yaml 保存协议与生效参数。episodes_A.csv 至 episodes_F.csv、actions_A.csv.gz 至 actions_F.csv.gz 为原始分块。episodes.csv、failures.csv、summary.csv、comparisons.csv、acceptance.csv 和 paired_effects.png 为派生表与图。`HANDOFF.md` 为本次交接。
- 既往关键实现。9.1 的 `risk/adaptive_mc.py`、`risk/confidence.py`，9.2 的 `algorithms/bara_mppi.py`、`risk/shared_mc.py`、`algorithms/drpa_risk.py`，9.3 的 `algorithms/narrow_passage.py`、`evaluation/passage_crossings.py`。实际构造和闭环见 `scripts/phase3_validate.py` 的 build_planner、`experiments/benchmark.py` 的 run_episode。

## 3. 已运行验证与真实结果

以下命令在仓库根目录执行，MPLBACKEND=Agg，OPENBLAS_NUM_THREADS、MKL_NUM_THREADS、OMP_NUM_THREADS、NUMEXPR_NUM_THREADS 均为 1。

- `python -m pytest -q` 起点 424 passed，增加专项测试后 439 passed。最终全量回归 439 passed in 29.01s，无未通过项。`python -m scripts.phase9_blind --check` 通过。计时前未使用预留种子。
- 确认并提交后执行一次 `python -u -m scripts.phase9_blind --run`。同一进程串行 A–F，每场景 420 回合，退出码 0。全批前仅查进度。原生 443,609 步，到达/离散碰撞/超时 1,013/21/226，截止 447,810 步，992/41/227。合计 2,520 回合、891,419 步，515 次失败全部保留，62 次连续碰撞均有离散碰撞，未出现仅帧间新增。
- `python -u -m scripts.phase9_blind --analyze` 和 `python -W error::FutureWarning -u -m scripts.phase9_blind --analyze` 两次完整重放均通过，第二次前后 19 个文件的 SHA-256 全相同。另逐值核对合并表、失败表、汇总、验收与配对，独立复算精确 p、校正与区间。报告的 24 个链接、七组结局、24 项差值及区间、六场景超期率和三批参照均核对通过。配对图二次渲染曾报 DejaVu Sans 缺中文字形，已显式固定字体族，24 项图形、文字边界与 17 个实心标记核对通过。
- Lite-Guide 两模式均 180/180 到达，离散及连续碰撞 0，丢失与新增 0。原生 B、E 各 30/30，动态 90/90。原生均值 1.787 ms，F 回合 P95 均值 3.581 ms。截止超期 19/60,680 步（0.0313%），最高 F 6/9,632（0.0623%）。B 两模式各穿门 90/90，相对 BARA-Lite 分别多到达 25、26 次，原生 B 外执行位置与速度完全相同。F/2002 两模式无制动，连续净距仅 12.22 mm。
- 盲测每种方法各自做 24 项 Holm，精确 McNemar 与整种子置换均通过 17 项，逐项一致。含全部 12 项到达，碰撞仅两模式相对 MPPI、DRPAMPPI 和截止相对 BARA-full。full 截止碰撞 20 次，超期 8.2087%。相对 Lite 的碰撞零差无法判等效。
- `python -m scripts.phase9_formal_summary` 仍通过，历史 39 行验收和 8 行核对无误。9.5 两批各模式 Lite-Guide 也均 180/180，两法分别通过 13/24、17/24。0–29 和 1000–1029 为 9.5 历史参照。1000–1029 仅在第 7 轮首次评估当时的控制器时属独立批。

## 4. 未完成事项与下一步第一条指令

1. 先运行 `git status --short --branch`、`git log -3 --oneline`，读本交接及 `docs/FINAL_REPORT.md`。对照 `docs/PHASE5_BENCHMARK.md`、`docs/PHASE7_VALIDATION.md`、`docs/PHASE8_DEADLINE.md`，再读 `docs/PHASE9_PILOT.md`、`docs/PHASE9_NARROW.md`、`docs/PHASE9_ABLATION.md`、`docs/PHASE9_FORMAL.md`、`docs/PHASE9_BLIND.md` 和两份预注册。
2. 把第 7、8、9 轮结论并进 `docs/FINAL_REPORT.md`。保留早期 BARA-full 原始结果和任务书问题，区分算法版本、开发消融、两批历史和首次盲测。对比统一截止下的任务表现、窄门引导收益、动态代价和失败边界。此次 9.6 未改项目总报告。
3. 核对文档链接、数值与统计范围，运行 `python -m scripts.phase9_formal_summary`、`python -m pytest -q`。如需复核 9.6 用 `python -u -m scripts.phase9_blind --analyze`，不重新计时。更新交接后本地提交，不 push。

## 5. 关键约束与已排雷结论

- 所有操作留在 robot_mppi_project，纯 Python + numpy/scipy/matplotlib/pandas/pyyaml/pytest。pytest.ini 只收集 tests，不执行带副作用的 `work/phase7/test_models.py`。不泄露凭据、不压缩、不切模型、不开子代理。接近 78–80 轮或 180K–200K 输入时更新交接后停。
- 2000–2029 已全部使用。任何调参后重跑均不得再称为独立盲测。保留所有原始数据和失败，不挑种、不重测替换、不跨批合并检验。9.4 的 0–9 与首批重叠。阶段五未存逐步轨迹，无法追溯连续碰撞。
- Lite-Guide 是显式 BARALite 变体，32 候选 × 20 步，128 共享世界单档、独立输出复核，原探索、软屏障与原脱困保留，narrow_guidance 开、narrow_barrier 关。通用 bara 段不同于实际构造。只看当前观测，不硬编码 B 或读取未来。过门按实际首次正向穿越，选门、引导、过门和到达分开。
- 严格负净距才判碰。保留运动约束和 50 ms 步长。完整 plan 返回后严格 >8 ms 执行一次原可行制动，保留内部更新，等于 8 ms 采纳。单次墙钟不保证硬实时，仿真零碰撞无法保证实际安全。阶段七细分与线性复核可能不同，9.5、9.6 保留预注册线性口径。
