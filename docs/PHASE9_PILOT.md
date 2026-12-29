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
