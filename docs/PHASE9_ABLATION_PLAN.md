# 9.4 组合消融预注册

干净的 196df73 上复验 401 项与 9.3 的 48 回合后、9.4 第一次仿真前写入。0–2 参与过调试，0–9 见于历史结果。本轮只给开发建议，不冻结、不改种、不删除失败、不用预留种子。

## 设计

A–F × 种子 0–9 × 以下 12 组 × native、deadline (8 ms)，共 1,440 回合。每个场景内种子升序，以以下算法顺序和模式顺序取笛卡尔积，用 NumPy default_rng([94, 场景零基序号, seed]) 打乱 24 项。每回合重建，沿用 benchmark 参数及控制、风险随机流，串行执行。每场景分块，提交逐回合断点与原始动作，续跑核对配置与已提交前缀。计完整 plan，严格超过 8 ms 才保留内部更新并执行原制动。严格穿入、运动约束、50 ms 仿真、600 步上限不变。

1. MPPI
2. RiskMPPI
3. DRPAMPPI
4. BARA-full
5. DRPA-Risk64
6. BARA-Lite
7. Lite-Guide
8. BARA-Narrow
9. Lite-Barrier
10. Lite-NoRisk
11. Lite-NoExplore
12. Lite-NoEscape

前九组沿用显式名称。后三组在原 Lite 上分别单关风险评估和计价、自适应探索模块（含其额外软屏障）、原脱困。Lite 与 full 比较涵盖几何上界、采样分配及共享世界，无法单独分离样本数效应。

## 比较族

以下按左减右，按场景和种子配对。全六场景 13 对 × 两模式 × 到达及离散碰撞，共 52 项双侧精确 McNemar，跨 52 项一次 Holm。另以种子为单位整体交换六场景算法标签，精确双侧置换 p，单独同族 Holm。α = 0.05。按种子簇有放回重采样 5,000 次，随机种子 5000，差值报 95% 百分位区间。B/E 分场景仅探索不校正。退化区间不作等效证据。

| 左组 | 右组 |
|---|---|
| Lite-Guide | BARA-Lite |
| Lite-Barrier | BARA-Lite |
| BARA-Narrow | Lite-Guide |
| BARA-Narrow | Lite-Barrier |
| BARA-Lite | Lite-NoRisk |
| BARA-Lite | Lite-NoExplore |
| BARA-Lite | Lite-NoEscape |
| BARA-Lite | BARA-full |
| DRPA-Risk64 | DRPAMPPI |
| DRPAMPPI | MPPI |
| RiskMPPI | MPPI |
| Lite-Guide | DRPA-Risk64 |
| BARA-Narrow | DRPA-Risk64 |

## 指标和取舍

- 总体及各场景到达、碰撞、超时全计，另查线性帧间穿入。B 按 9.3 记录每列首次正向过门、外绕、撞柱及跨越帧。E 核对原绕行。保留引导、屏障、动作、制动。C/D/F 逐场景和合计报全部回合离散和连续最小净距均值与最小值、仅成功者完成时间及分母、全部回合仿真时长。
- 回合等权规划均值，F 先算回合 P95 再平均。全局及分场景超期率按总步数汇合。到达净损失为自身原生减截止，另报丢失和新增。
- 历史两批原生目标 157/180、154/180，首批争取 165/180，B ≥15/30，E 30/30，动态 ≥89/90，碰撞 0 且帧间无新增。原生均值 ≤3 ms，F P95 ≤8 ms。截止全局 ≤1%、各场景 ≤3%，到达净损失 ≤3/180，碰撞目标 0，超过 1 次不通过。小试仅按比例对照，不能替代正式验收。若双开未稳定提升 B 到达或安全性，建议优先引导单开，屏障保留可选。9.5 再决定冻结。
