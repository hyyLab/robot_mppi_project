# 阶段九小规模验证

## 9.1 保留 BARA-full 决策的实现优化

在基准配置下用 A–F 各 0、1、2 三个开发种子。每步将同一个观测交给两个各自保留控制状态和随机流的规划器，用独立随机流决定先后顺序。原版评估器来自 `63c6563:risk/adaptive_mc.py`，另一侧为优化实现。只计各自的 `plan(obs)`，核对控制和诊断后用原版动作推进一次仿真。两边共享未改变的标量 CP 函数。构造期的区间表预计算不计入 plan 耗时。

- 几何判别批量计算，保持按障碍及时间累加上界的顺序。仍按所有候选消耗父流种子，按需创建子流。分开计算两轴平方距离，按检查点查表获取双侧 CP 端点。
- 18 个回合共 6,236 步，控制最大绝对差 0，几何和抽样上下界最大绝对差 1.05×10⁻¹⁷ 以内。候选和输出复核的命中数、样本数、三态判定与 PlanDebug 一致。16 到达、0 碰撞、2 超时，结局、步数、风险次数与阶段五逐回合一致。
- 回合等权均值 11.449 → 3.037 ms，下降 73.47%。回合 P95 的均值 23.680 → 6.789 ms。F 的回合 P95 均值 45.598 → 13.521 ms。优化后有 5.55% 的原生调用超过 8 ms，本项没有制动替换。
- 本机一次对照仅代表小样本。历史基准的 10.45 ms 来自另一批运行，未用于计算加速比例。

[逐步对照](../results/phase9_equivalence/steps.csv.gz) · [回合结果](../results/phase9_equivalence/episodes.csv) · [配置](../results/phase9_equivalence/config.yaml)

从仓库根目录在 PowerShell 运行。使用空白新路径保存对照。pytest 默认收集 tests 目录，避免导入 work 下带写入副作用的历史生成脚本。

```powershell
python -m pytest -q
New-Item -ItemType Directory -Force work/phase9_recheck | Out-Null
git show 63c6563:risk/adaptive_mc.py | Set-Content -Encoding UTF8 work/phase9_recheck/original.py
python -m scripts.phase9_equivalence --reference work/phase9_recheck/original.py --out work/phase9_recheck/paired
```

## 9.2 BARA-Lite 与 DRPA-Risk64

**本次小试中，Lite 在 8 ms 下保留了全部 16 次原生到达，DRPA-Risk64 和 DRPAMPPI 各有 17 次到达。** 三个开发种子没有显示 Lite 相对简单组合的到达优势。尚未实施窄门引导改动。

### 算法与计数

- [BARA-Lite](../algorithms/bara_mppi.py) 沿用 full 的外层探索、软屏障、脱困和上界计价。对静态圆做确定性判别。一个世界内同一运动障碍共享恒定的高斯速度误差 e。若所有名义净距 g(t) 非负，穿入要求 ‖e‖ 至少达到 minₜ g(t)/t，因此可用该半径对应的 Rayleigh 尾概率覆盖全部时刻，再对障碍求和并截断到 1。名义穿入时上界为 1，最深的标准化穿入给出危险下界。这个界只适用于假设的速度误差模型。
- [未分离候选](../risk/adaptive_mc.py) 仅抽一批 [128 个共享世界](../risk/shared_mc.py)，按单检查点 95% 双侧 Clopper–Pearson 上界计价。不同候选的风险估计相关。每世界沿整条轨迹最多计一次穿入。用各帧样本中心包围盒排除确定不相交的帧，等于边界仍做距离核验。输出序列单独复核，若需抽样则使用新世界。单步最多 (32+1)×128 = 4,224 次轨迹与世界评估，没有追加或按墙钟抢占。复核仅提供诊断。
- [DRPA-Risk64](../algorithms/drpa_risk.py) 将 DRPA 引导与 RiskMPPI 的 64 世界点估计相加，关闭额外探索。输出另用 64 世界，沿用 RiskMPPI 计数规则，每步记 2,112 次，含静态场景。所有版本的运动限制、严格穿入判定和 600 步上限一致。内部风险计时只对 BARA 提供，比较端到端延迟统一使用完整 plan 耗时。

### 实验设计

在 9.1 优化后的同一工作树中串行运行。A–F 各用 0、1、2，四种算法 × 原生和 8 ms 两种模式，每格一次。每个场景和种子独立打乱八个组合。控制、风险、运行顺序使用不同随机流。超出 8 ms 后仍保留规划器内部更新并执行原有制动，等于截止值时采纳动作。仿真每步推进 50 ms。不能据此推断硬实时保证。试验没有选种、删除失败或将重复计时算成新种子。

[配置与顺序](../results/phase9_pilot/config.yaml) · [逐回合](../results/phase9_pilot/episodes.csv) · [全部逐步动作](../results/phase9_pilot/actions.csv.gz) · [分组与总体汇总](../results/phase9_pilot/summary.csv)

### 实测结果

前两项耗时按回合等权，F 的 P95 先分回合计算再平均。截止超期率按全部步骤汇合计算。四组在两种模式均未观测到离散或线性帧间碰撞，未到达的回合全部超时。

| 算法 | 原生到达 /18 | 原生均值 ms | 原生 F P95 ms | 8 ms 到达 /18 | 超期步 / 总步 | 超期率 | 最长连续制动步数 |
|---|---:|---:|---:|---:|---:|---:|---:|
| BARA-full（9.1） | 16 | 2.914 | 13.759 | 15 | 593 / 7,044 | 8.419% | 53 |
| BARA-Lite | 16 | 1.694 | 3.548 | 16 | 4 / 6,421 | 0.062% | 1 |
| DRPA-Risk64 | 17 | 1.774 | 4.819 | 17 | 22 / 6,297 | 0.349% | 3 |
| DRPAMPPI | 17 | 0.700 | 1.481 | 17 | 0 / 6,141 | 0% | 0 |

- **耗时**　同批 Lite 的回合等权均值比优化后 full 低 41.9%。与 DRPA-Risk64 的差较小，若按所有原生步汇合，Lite 为 1.851 ms，简单组合为 1.667 ms，排序反转。9.1 逐步交错计时和本批回合随机化计时分开报告。
- **截止**　Lite 在 B、C、F 各超期 2、1、1 步，最高单场景超期率为 C 的 0.137%。F 仍 3/3 到达。Lite 的截止试验最慢一次 17.228 ms，未做到每步都达标。优化后 full 在 F 超期 317/1,310 步，种子 2 制动 177 次后超时。
- **动态场景代价**　原生 C、D、F 四组均到达 9/9。Lite、优化后 full、DRPA-Risk64、DRPAMPPI 的最小净距均值为 0.224、0.193、0.154、0.060 m，完成时间均值为 14.03、13.03、13.16、12.32 s。Lite 比 full 平均多走 0.36 m，F 还多用 2.80 s。三种风险方法每回合的每步风险次数再取均值分别为 670、1,814、2,112。几何筛查、世界共享和计数规则都会影响这个数字。
- **窄门**　两种模式下两种 BARA 都只在 B 的种子 0 到达，另两组只在种子 1、2 到达。E 各组均到达 3/3。不能根据这批数据宣布 B 已解决，也不能将控制质量变化单独归因于一种风险机制。
- **验收范围**　Lite 在小试中达到原生均值 ≤3 ms、F 回合 P95 均值 ≤8 ms、总体超期率 ≤1%、单场景 ≤3% 的目标，未损失原生到达。仍没有 180 回合、独立批次或重复计时证据。没有做显著性或等效性声明，没有使用预留种子 2000–2029。

### 验证与复现

9.1 通过 358 项，9.2 通过 369 项。原生 full 与 DRPAMPPI 的 36 个回合逐一核对阶段五结局、步数、风险次数、路径长度和最小净距。独立重放了全部 144 个回合、50,987 步，核对排序、超期判罚、实际速度、终止步、结局、线性帧间碰撞和 56 行汇总。保存的动作可以复核历史计时对应的执行后果，重新测量墙钟可能改变结局。

```powershell
python -m pytest -q
python -m scripts.phase9_validate --audit --out results/phase9_pilot
python -m scripts.phase9_validate --out work/phase9_fresh
```

最后一条需要新的空目录。对原生单组试验可用 `python -m experiments.benchmark --algorithms BARA-Lite DRPA-Risk64 --scenarios C F --seed-values 0 1 2 --out work/phase9_native`。旧的七算法默认列表及阶段八协议没有变更。
