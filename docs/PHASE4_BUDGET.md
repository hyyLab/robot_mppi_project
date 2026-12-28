# 阶段四：自适应风险计算预算（BARA）

本阶段只改变一次 MPPI 更新内部的碰撞风险抽样预算。机器人运动学、障碍物接口、执行碰撞判定和 MPPI 外层控制采样保持阶段三语义。没有实现 DBaS 自适应探索，也没有实现 DRPA 脱困。

## 模块接口

### `risk/confidence.py`

```python
from risk.confidence import (
    clopper_pearson_interval, classify_interval, RiskDecision,
)
```

`clopper_pearson_interval(k, n, confidence=0.95, checkpoints=(128, 384, 1024))` 返回带有 `lower`、`upper`、`estimate`、`successes` 和 `trials` 字段的 `BinomialInterval`。三个检查点预先声明，函数将失败概率按检查点数分摊，使用并集界保证单条轨迹在任一检查点停止时的覆盖率不低于 95%。

`classify_interval(lower, upper, threshold)` 返回三态 `RiskDecision`。

- `SAFE` 只在 `upper <= threshold` 时返回。
- `DANGEROUS` 只在 `lower > threshold` 时返回。
- 其余情况为 `UNDETERMINED`。

因此，安全判定不会把点估计当成上界。阈值相等仍然保持未确定或安全的边界规则，危险判定不会把等于阈值的下界当成危险。

### `risk/adaptive_mc.py`

`AdaptiveMCEvaluator.evaluate(xy, obstacles, dt, radius, sampler=None, strategy=..., geometry=True)` 接收 `(N, H, 2)` 预测位置，返回 `AdaptiveMCResult`。结果中逐轨迹保存

- `samples`、`hits`、点估计、区间上下界和三态判定。
- 本轨迹风险计算次数、耗时和是否由几何层定性。
- 每次批量更新的检查点、活动轨迹数、新增样本数、风险计算次数和耗时。

省略 `sampler` 时使用和 `RiskMPPI` 相同的障碍速度误差模型。传入 `sampler(indices, count)` 可在离线实验中使用固定事件流。评估器只依赖预测位置和障碍观测，不读取仿真器未来真值。

`algorithms/bara_mppi.py` 中的 `BARAMPPI`、`BARA_MPPI` 和 `BaraMPPI` 是同一实现。`budget_strategy` 接受 `uniform`、`threshold`、`boundary`、`influence` 四个值。`scripts/phase3_validate.build_planner` 支持 `BARA`、`BARAMPPI` 和 `BARA-MPPI` 别名。

## 置信区间与三层规则

记一条轨迹在 `n` 个独立世界中命中 `k` 次，`p` 为碰撞概率。令

\[
\alpha_\mathrm{look}=\frac{1-0.95}{3},\qquad
L=\operatorname{Beta}^{-1}(\alpha_\mathrm{look}/2;k,n-k+1),
\]

\[
U=\operatorname{Beta}^{-1}(1-\alpha_\mathrm{look}/2;k+1,n-k).
\]

`k=0` 时 `L=0`，`k=n` 时 `U=1`。这是 Clopper–Pearson 精确区间。三个检查点上的失败概率总和不超过 5%。

### 第一层：几何快筛

对均值匀速预测计算每一帧净距。没有障碍时风险上界为零。对移动障碍的各时间点，位置误差是二维高斯速度误差乘时间，使用 Rayleigh 尾界并对障碍和时间做并集界

\[
U_\mathrm{geo}\leq \min\left(1,\sum_{j,k}
\exp\left[-\frac{g_{j,k}^2}{2(t_k\sigma)^2}\right]\right),
\]

其中 `g` 是非负名义净距。若名义轨迹穿入碰撞圆，几何层不伪造安全上界。名义穿入的误差球给出保守危险下界，只有下界超过阈值才零样本定性危险。静态障碍和 `sigma=0` 退化为确定性判断。无法由这个界定性的候选进入 MC 层。

### 第二层：重点 MC

边界候选首先抽 128 个世界。每个世界对一条轨迹只计一次“任一时刻、任一障碍碰撞”事件。每条轨迹的样本流独立，候选轨迹仍然全部参与 MPPI 加权。

### 第三层：置信度早停

在 128、384、1024 检查点更新区间。已确认安全或危险的轨迹停止抽样，未确定轨迹继续下一批直到上限。MPPI 风险惩罚使用区间上界，未确定轨迹不会因为点估计偏低而获得安全折扣。

## 四种预算策略

| 策略 | 分配规则 |
|---|---|
| `uniform` | 所有未被几何层定性的候选都抽到当前运行上限。正式闭环脚本的运行上限为 384，独立实现支持 1024。 |
| `threshold` | 每个检查点移除已经由上界或下界确认的轨迹，剩余轨迹继续抽样。 |
| `boundary` | 在未确定轨迹中按 `abs(p_hat-threshold)` 从近到远排序，128 后保留前 50%，384 后保留前 20%。这是阈值邻近强基线。 |
| `influence` | 以风险区间下、上端点分别重算一次归一化首控，按两次首控差的归一化范数排序，再按和 `boundary` 相同的比例保留。排序只改变预算，不删除候选。 |

阶段一离线结果表明阈值早停判断质量稳定，首控优先在临界候选密集时不稳定。因此配置文件默认使用 `threshold`。`boundary` 和 `influence` 保留在阶段四消融中，报告不把首控排序当成已经证实的优势。

## 闭环消融设置

运行命令如下。

```powershell
python -m pytest -q
python -m scripts.phase4_validate --seeds 0 1 2 --wall-budget-ms 8.0
```

脚本在 A（open）和 C（dynamic）上使用种子 0、1、2，四种策略使用完全相同的候选数和随机种子。为使 CPU 上的四策略、两种口径都能完整复现，本轮闭环消融固定为 32 条候选、20 步预测时域、运行上限 384。`config/default.yaml` 和 `BARAMPPI` 默认接口仍保留阶段三的 153 条候选、40 步时域与 128/384/1024 检查点。风险误差评分另对每次输出计划使用 1,024 世界参考，参考结果不反馈给控制器。

`native` 行记录原生预算闭环。`wall_clock` 行把超过 8 ms 的规划调用替换成按照当前线速度和角速度逐步减小的可行制动动作。相同样本数口径由 `uniform_384` 闭环行和每个输出计划的 `same_sample_384_error_mae` 共同记录，后者只比较 384 世界风险估计与 1,024 世界参考，不改变执行动作。

原始数据和图表见 [results/phase4_budget.csv](../results/phase4_budget.csv) 与 [results/phase4_budget.png](../results/phase4_budget.png)。

### Native，A 与 C 的三种子均值

| 场景 / 策略 | 到达/碰撞/超时 | 风险计算 / 步 | 平均样本 / 轨迹 | MAE（1,024 参考） | 覆盖率 | 未确定比例 | 风险时间均值 / P95 ms |
|---|---:|---:|---:|---:|---:|---:|---:|
| A / uniform | 3 / 0 / 0 | 0.0 | 0.00 | 0.000000 | 1.0000 | 0.0000 | 0.985 / 1.443 |
| A / threshold | 3 / 0 / 0 | 0.0 | 0.00 | 0.000000 | 1.0000 | 0.0000 | 1.145 / 2.346 |
| A / boundary | 3 / 0 / 0 | 0.0 | 0.00 | 0.000000 | 1.0000 | 0.0000 | 1.037 / 1.753 |
| A / influence | 3 / 0 / 0 | 0.0 | 0.00 | 0.000000 | 1.0000 | 0.0000 | 1.031 / 1.768 |
| C / uniform | 3 / 0 / 0 | 3408.2 | 105.35 | 0.001165 | 0.9973 | 0.0622 | 17.764 / 48.441 |
| C / threshold | 3 / 0 / 0 | 1979.9 | 60.93 | 0.001116 | 0.9889 | 0.0555 | 11.863 / 29.088 |
| C / boundary | 3 / 0 / 0 | 1392.6 | 42.82 | 0.000867 | 0.9932 | 0.0766 | 9.823 / 23.262 |
| C / influence | 3 / 0 / 0 | 1570.7 | 48.11 | 0.001005 | 0.9959 | 0.0765 | 11.304 / 26.609 |

### Wall-clock，8 ms 截止

| 场景 / 策略 | 到达/碰撞/超时 | 风险计算 / 步 | 平均样本 / 轨迹 | MAE（1,024 参考） | 覆盖率 | 备用制动次数 / 回合 |
|---|---:|---:|---:|---:|---:|---:|
| A / uniform | 3 / 0 / 0 | 0.0 | 0.00 | 0.000000 | 1.0000 | 0.3 |
| A / threshold | 3 / 0 / 0 | 0.0 | 0.00 | 0.000000 | 1.0000 | 0.0 |
| A / boundary | 3 / 0 / 0 | 0.0 | 0.00 | 0.000000 | 1.0000 | 0.0 |
| A / influence | 3 / 0 / 0 | 0.0 | 0.00 | 0.000000 | 1.0000 | 0.0 |
| C / uniform | 3 / 0 / 0 | 1403.8 | 42.99 | 0.001509 | 0.9960 | 151.3 |
| C / threshold | 3 / 0 / 0 | 908.4 | 27.79 | 0.001117 | 0.9983 | 149.7 |
| C / boundary | 2 / 1 / 0 | 926.5 | 28.17 | 0.002190 | 0.9968 | 170.0 |
| C / influence | 3 / 0 / 0 | 719.0 | 21.80 | 0.001331 | 0.9974 | 153.7 |

## 失败案例与解释

唯一记录的真实碰撞是 C、种子 1、`boundary`、`wall_clock`。运行在第 422 步结束，最小真实净距为 `-0.00929 m`，备用制动 191 次。原生 `boundary` 在相同种子到达。这个案例说明风险预测区间覆盖和实际碰撞是两个指标，墙钟截止后的动作替换会改变闭环轨迹。其它墙钟回合的额外步数来自备用制动降低速度，不能直接解释为更好的规划效率。

墙钟结果会受到 Windows 调度和本机负载影响。8 ms 是本轮比较线，不是控制器安全保证。预测风险使用障碍运动模型内的 MC 事件，真实碰撞由仿真器执行帧的圆形严格穿入规则判定。高预算参考也只检验预测模型内的抽样误差，不能校准模型失配、突然转向或未观测障碍行为。

## 验证与遗留问题

- `python -m pytest -q` 最终结果为 **247 passed**。
- `tests/test_confidence.py` 检查 CP 端点、三态边界、零命中和非法计数。
- `tests/test_adaptive_mc.py` 检查几何零 MC、逐检查点追加样本、阈值早停、边界排序、审计字段和几何界验证。
- `tests/test_bara_mppi.py` 检查四种策略、风险次数、空场零 MC、构建器接入和非法策略。
- `tests/test_phase4_validate.py` 检查 native/wall_clock 指标和备用动作路径。

当前遗留问题包括更复杂的多模态预测、连续时间碰撞核验、共享世界向量化的公平基线、至少 30 个种子的统计区间，以及用真实事件做风险校准。当前阶段没有把几何界当作预测模型正确性的证明，也没有把首控影响排序当作优于阈值早停的结论。
