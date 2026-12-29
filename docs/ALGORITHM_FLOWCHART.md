# 算法流程图

[实验总结](FINAL_REPORT.md) · [预算细节](PHASE4_BUDGET.md) · [探索与脱困](PHASE5_EXTENSIONS.md) · [消融结果](PHASE5_BENCHMARK.md)

图 1 展示一次规划如何进入闭环，图 2 放大风险计价，图 3 说明三项扩展的先后顺序，图 4 对照实际实验分组。所有图中，障碍未来真值只由仿真器持有。

## 1. MPPI 主循环

对应 [MPPI.plan](../algorithms/mppi.py)、[批量推演与净距](../algorithms/base.py)和[仿真器](../environment/simulator.py)。控制采样围绕上一步移位后的均值进行。输出序列会再次推演，因为非凸的避障条件可能在加权后失效。

```mermaid
flowchart TD
    Init["重置仿真器并初始化控制均值"] --> Done{"回合已终止？"}
    Done -->|是| Score["按执行轨迹记录到达、碰撞或超时"]
    Done -->|否| Obs["读取机器人、目标和障碍当前状态"]
    Obs --> Sample["围绕均值采样分块高斯扰动"]
    Sample --> Roll["按速度与加速度限制批量推演"]
    Roll --> Cost["计算目标距离、净距、穿入和控制变化代价"]
    Cost --> Weight["减去最小代价并计算归一化指数权重"]
    Weight --> Mix["加权实际受限控制序列"]
    Mix --> Check["重新推演输出计划并记录预测净距"]
    Check --> Shift["取出首控，均值左移并复制末项"]
    Shift --> Step["仿真器只执行首控，返回下一帧与终止标志"]
    Step --> Done
```

## 2. 三层自适应风险预算

对应 [AdaptiveMCEvaluator.evaluate](../risk/adaptive_mc.py) 和 [classify_interval](../risk/confidence.py)。L、U 为风险下界和上界，阈值为 0.05。下图按候选集合画出循环。每条轨迹只在需要时追加样本，已停抽的轨迹保留最后一次有效结果。

```mermaid
flowchart TD
    Input["候选轨迹、障碍观测和预设检查点"] --> Screen{"第一层：启用几何快筛？"}
    Screen -->|是| Bounds["计算静态穿入与运动障碍风险界"]
    Bounds --> Filter["保存可判定轨迹的界，仅将未确定者加入活动集"]
    Screen -->|否| All["全部候选加入活动集"]
    Filter --> Active{"活动集非空？"}
    All --> Active
    Active -->|否| Merge["合并几何与抽样结果，保留全部候选"]
    Active -->|是| Sample["第二层：为活动轨迹补样至下一检查点"]
    Sample --> Event["每个世界统计整个时域内是否发生过穿入"]
    Event --> CI["第三层：累计命中并更新精确二项区间"]
    CI --> Classify["按上下界标记阈值内、超阈值或未确定"]
    Classify --> Limit{"已到最后检查点？"}
    Limit -->|是| Merge
    Limit -->|否| Rule{"采用哪种策略？"}
    Rule -->|uniform| Keep["保留本轮全部活动轨迹"]
    Rule -->|threshold| Unresolved["只保留未确定轨迹"]
    Rule -->|boundary| Near["未确定者按估计值距阈值从近到远排序"]
    Rule -->|influence| Impact["未确定者按区间两端的首控差从大到小排序"]
    Near --> Quota["按本层比例选取，未入选者停止追加"]
    Impact --> Quota
    Quota --> Active
    Keep --> Active
    Unresolved --> Active
    Merge --> Output["返回风险界、判定与样本数，候选按上界计价"]
```

- 几何层和统计层都用 **U ≤ 0.05** 判为阈值内，**L > 0.05** 判为超阈值。达到上限仍跨阈值就保留未确定标记。
- 检查点是累计世界数。批量基准从 128 补至 384 时只新增 256 个。项目默认配置还有 1,024 层。
- 两种排序策略在第一层抽样后选未确定者的前 50%，后续若还有检查点则选前 20%，人数向上取整。活动集为空就结束。

## 3. BARA-full 总流程

对应 [BARAMPPI](../algorithms/bara_mppi.py)、[DRPAMPPI](../algorithms/drpa_mppi.py) 和 [AdaptiveMPPI](../algorithms/adaptive_mppi.py)。图示一次规划调用。三个判断分别对应 `escape_enabled`、`adaptive_exploration`、`risk_budget_enabled`。完整组合开启三项，只有进入引导状态才替换评分目标。

```mermaid
flowchart TD
    Obs["接收当前观测与移位后的控制均值"] --> Escape{"启用脱困？"}
    Escape -->|是| Update["根据进展、预测尾段和静态阻挡更新引导状态"]
    Update --> Guiding{"正在绕行？"}
    Guiding -->|是| Guide["以临时目标评分并启用局部排斥"]
    Guiding -->|否| Goal["使用真目标，无局部排斥"]
    Escape -->|否| Goal
    Guide --> Explore{"启用自适应探索？"}
    Goal --> Explore
    Explore -->|是| Scale["按名义最小净距调整协方差并启用软屏障"]
    Explore -->|否| Fixed["采用基准协方差，关闭附加屏障"]
    Scale --> Roll["采样并推演同一批受约束候选"]
    Fixed --> Roll
    Roll --> Cost["基础代价加本步启用的屏障和排斥"]
    Cost --> Budget{"启用风险预算？"}
    Budget -->|是| Risk["按图 2 评估候选，加入上界风险惩罚"]
    Budget -->|否| Mix["归一化加权并重新推演输出计划"]
    Risk --> Mix
    Mix --> Audit{"风险预算已启用？"}
    Audit -->|是| Review["用 threshold 独立复核输出风险并合计评估次数"]
    Audit -->|否| Geometry["仅记录预测净距，风险评估次数为零"]
    Review --> Return["移位均值，返回首控与诊断"]
    Geometry --> Return
    Return --> Sim["回到图 1 的仿真执行步骤"]
```

输出复核用于诊断，不会直接替换动作。阶段四限时实验的备用制动由外层验证脚本实施。探索调节控制噪声，风险模块使用单独的障碍速度噪声。

## 4. 消融 A–F 结构

对应 [ABLATION_VARIANTS](../experiments/ablation.py) 和 [planner_config](../experiments/benchmark.py)。字母是算法版本，每个版本都可在全部六种场景运行。下图从共同的 MPPI 基础分支，各版本相互独立。

```mermaid
flowchart LR
    Core["共同基础：受约束 MPPI"] --> Plain["无附加模块"]
    Core --> Fixed["固定世界 MC 与点估计惩罚"]
    Core --> Budget["自适应风险预算与上界惩罚"]
    Core --> Explore["调节探索方差并加软屏障"]
    Core --> Escape["静态阻挡检测与绕行引导"]
    Plain --> Va["A · MPPI"]
    Fixed --> Vb["B · RiskMPPI"]
    Budget --> Vc["C · BARA-budget"]
    Explore --> Vd["D · AdaptiveMPPI"]
    Escape --> Ve["E · DRPAMPPI"]
    Budget --> Combo["预算、探索和脱困同时启用"]
    Explore --> Combo
    Escape --> Combo
    Combo --> Vf["F · BARA-full"]
```

DWA 是第七个外部对照。消融 E 只启用脱困，区别于[阶段五扩展试验](PHASE5_EXTENSIONS.md)中保留风险预算的 `escape` 组。C 与 F 相差探索和脱困两个开关，不能仅凭这组差值估计单一模块的贡献。
