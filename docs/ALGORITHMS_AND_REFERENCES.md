# 算法与参考文献

本文只整理**本仓库实际包含的 Python 模拟器和 C++ 求解器**。训练代码、路线价值
模型、RL、MCTS 等不在范围内。

## 1. Python 模拟器

### 1.1 确定性规则引擎

核心实现：

- [`checkmate_sim/env.py`](../Battle_Simulation/checkmate_sim/env.py)：顶层环境、
  动作结算、波次推进、观测与状态哈希。
- [`checkmate_sim/resolver.py`](../Battle_Simulation/checkmate_sim/resolver.py)：
  棋子攻击/Manual、伤害、死亡队列、反应队列。
- [`checkmate_sim/enemy_effects.py`](../Battle_Simulation/checkmate_sim/enemy_effects.py)：
  敌人 Manual/Execute、触发器和机制效果。
- [`checkmate_sim/serialization.py`](../Battle_Simulation/checkmate_sim/serialization.py)：
  完整状态序列化/反序列化。

工程方法：

- 规则结算按**确定性的效果/事件/死亡顺序**执行，不是随机模拟；
- 状态使用显式数据结构保存，支持 `serialize` / `deserialize` / `clone` /
  `replay`；
- 玩家 RNG 使用显式 seed 的 `random.Random`，洗牌和随机抽牌可重复；
- `get_state_hash()` 对规范 JSON 计算 SHA-256，用于状态等价、搜索去重和回放校验；
- 非法动作不改变状态、日志、RNG 或哈希。

这部分是工程化的确定性规则实现，不是某一篇论文中的单一算法；其价值在于可作为
C++ 求解器和后续搜索的**规则基准/校验 oracle**。

### 1.2 Python 侧搜索（参考实现）

Python 侧搜索用于生成候选、调试和交叉检查 C++ 结果：

- [`checkmate_sim/wave_enumeration.py`](../Battle_Simulation/checkmate_sim/wave_enumeration.py)：
  单波清场的启发式 DFS，按动作优先级排序子节点，用规范状态键去重；
- [`checkmate_sim/global_search.py`](../Battle_Simulation/checkmate_sim/global_search.py)：
  动作级 beam search，支持多 restart/多进程，分数只用于裁剪，不宣称最优；
- [`checkmate_sim/route_search.py`](../Battle_Simulation/checkmate_sim/route_search.py)：
  长关的逐波组合搜索；
- [`search/evaluate.py`](../Battle_Simulation/search/evaluate.py)：人工线性启发式
  评分（HP、敌人 HP、倒计时、Alert、手牌、可持续性等）。

## 2. C++17 求解器

C++ 核心位于 [`Battle_Simulation/cpp_core/`](../Battle_Simulation/cpp_core/)，Python
桥接在 [`checkmate_sim/cpp_engine.py`](../Battle_Simulation/checkmate_sim/cpp_engine.py)。
首次调用会通过 cffi 自动编译 `c_api.cpp`、`sim_engine.hpp`、`por_search.hpp`、
`tree_search.hpp` 和 `sim_types.hpp`。

### 2.1 搜索主循环

- **Layer BFS + beam search**：按层展开 frontier，使用 `node_cap` 节点预算和
  `layer_beam` 保留高分状态；`max_depth=0` 表示深度不限、只受预算约束。
- 每个状态都保留根动作来源，最后可输出根动作分数 `root_actions/root_scores`；
  当前实现只为仍然出现在 frontier 的根动作填写有效分数，其他动作可能为
  `VAL_MIN`，还不是完整的逐动作 Q 值。
- 终局 WIN/LOSE 用 `±50000` 截断；非终局用下面的线性评估。
- 搜索对每个决策显式接受 `step_seed`，同一配置下可重复。

### 2.2 状态表示与去重

- `BattleState` 是平坦 POD，搜索中用 `memcpy` 克隆；
- `public_canonical_hash` 使用 FNV 风格混合，手牌/牌库/弃牌堆/void 只保留
  卡种多重集，**不读取隐藏牌序**；镜像状态取原/镜像哈希较小值；
- 可选的 **bitstate** 访问过滤：三个哈希位、Bloom-filter 风格，只有假阳性，
  没有假阴性；也可以切换为精确的 `unordered_set`；
- `bitstate/sleep/general symmetry` 在参考 A4 配置中按实验开关使用。

### 2.3 动作约简

- **Partial-Order Reduction（POR）**：对可交换的出牌/非致命攻击生成
  `por_key`，只展开一条代表顺序；遇到顺序敏感敌人/反应时关闭；
- **sleep sets**：在 POR 基础上避免不同排列的重复路径；
- **对称约简**：左右镜像棋盘的镜像动作折叠、相同手牌保留最左一张，以及严格对称
  状态下的 lexicographic mirror symmetry；
- **机制不可达剪枝**：例如 Rook/King 攻击病毒、Rook 穿透病毒、Checkmate 打到
  变身/免伤状态、Execute 高攻 Rook、Decima 下无效移动等。这里混合了真正的
  不可达规则与经验安全规则，不能当作完备的规则证明；
- **同层 Pareto 支配**：11 维向量（波次、HP、Alert、充能、Rook 数量/攻击/HP、
  King 安全度、敌人 HP、极近倒计时伤害、手牌数），被支配状态剪掉；可按敌人盘面
  分桶或按波次分桶。

### 2.4 抽牌、不确定性与风险

- **零泄漏抽牌步**：对抽牌动作先删除隐藏牌序，再以两个独立确定性洗牌世界模拟，
  取较差值；搜索不读取真实牌库顺序；
- **根节点抽牌 chance node**：按牌型多重集计算抽到各牌型的概率（最多 6 类），
  对每类做分层 rollout；带 Star1 上界剪枝（内部启发式，没有外部论文名称）；
- **危机/Boss 多世界 CVaR**：对排名靠前的根动作采样多个隐藏牌序世界，用
  “加权均值 + CVaR_α − 下行半偏差”聚合，默认 `α=0.35`、CVaR 权重 `0.50`、
  下行半偏差系数 `0.30`；Boss 波通常强制开启；`always_cvar=True` 时可对非危机
  状态也执行该多世界聚合；危机后的 rollout 深度由 `crisis_post_depth` 控制
  （默认 3，当前 150 图验收使用 5）；
- **跨波/跨阶段机会值**：普通下一波不读真实敌人身份，用按 Sector 分层的 6 个
  匿名原型（3 个平均/典型 + 3 个尾部风险）；公开 Boss 波可读取真实 Boss 波次；
  隐藏 Boss 用两个候选 Boss × 多世界分支；`future_chance_depth > 0` 时把 chance
  rollout 延伸到更后的阶段；
- `strict_no_future_map=True` 时禁止读取真实未来波次地图，只用通用 Sector 先验；
- **Stage 1 true-horizon rollout（`s1horizon`）**：`wave_idx < 10` 的 rollout 使用
  true-horizon 终局评估，深度 `d >= 1` 的空层使用 `-350` 死亡叶惩罚；Stage 2/3
  保持原稳健 rollout。

### 2.5 评估函数

- 54 维手工特征：HP/低血悬崖、波次、充能、Alert、手牌/过牌、Rook/Bishop/
  Queen/Knight/Pawn、敌人数量/HP/倒计时、Boss/Decima/Observer、Boss 前布局、
  King 安全度、无 King 手牌时的场面价值等；
- 线性打分：`V(s) = clip(Σ w_i φ_i(s) + value_bias, -50000, 50000)`；
- 默认权重为 `v5`，支持 `v6` 和任意自定义权重；这些权重是运行时常量，
  C++ 求解器本身不做在线学习；
- 搜索叶值额外减去 `12 * 回合差 + 1.5 * 深度` 的时间惩罚；
- 每个根动作按死亡叶比例扣 `-350 * dead_fraction`，避免“乐观 max”隐藏必死线路；
- 权重曾被外部 Python 脚本用 Texel/对比目标拟合；该拟合过程不属于 C++ 运行时。

### 2.6 并行

- layer BFS 的 frontier 展开和 CVaR 多世界使用 OpenMP 并行；
- 线程结果按固定线程顺序合并以实现同配置可复现；
- 参考 runner 使用 4 个 worker × 4 个 OpenMP 线程（总 16 线程）。

### 2.7 可选 DFS 树搜索

[`tree_search.hpp`](../Battle_Simulation/cpp_core/tree_search.hpp) 是另一套显式 DFS
树搜索，仅用于 A/B 基线：显式路径帧、bitstate、sleep sets、general symmetry、
nogoods、conflict-directed backjump、dead-node 传播。当前结果明显差于 layer BFS，
默认关闭，不应把它写成主算法。

## 3. 参考文献

本仓库的 C++ 求解器没有附正式文献列表；下面按实现方法补上对应的基础文献，
并在“相关但未采用”中区分没有落地的方向。

### 3.1 与当前实现直接对应

1. **Beam search / 启发式搜索**
   - Russell, S., & Norvig, P. (2021). *Artificial Intelligence: A Modern Approach*
     (4th ed.). Pearson. [书籍主页](https://aima.cs.berkeley.edu/)

2. **Partial-Order Reduction 与 sleep sets**
   - Godefroid, P. (1996). *Partial-Order Methods for the Verification of Concurrent
     Systems: An Approach to the State-Space Explosion Problem*. LNCS 1032,
     Springer. [DOI](https://doi.org/10.1007/3-540-60761-7)
   - Peled, D. (1993). *All from One, One from All: On Model Checking Using
     Representatives*. CAV 1993.

3. **对称性约简**
   - Clarke, E. M., Filkorn, T., & Jha, S. (1993). *Exploiting Symmetry in Temporal
     Logic Model Checking*. CAV 1993, pp. 450–462.
     [DOI](https://doi.org/10.1007/3-540-56922-7_37)

4. **Bitstate hashing / Bloom filter**
   - Holzmann, G. J. (1998). *An Analysis of Bitstate Hashing*. Formal Methods in
     System Design, 13, 289–307. [DOI](https://doi.org/10.1023/A:1008696026254)
   - Bloom, B. H. (1970). *Space/Time Trade-offs in Hash Coding with Allowable
     Errors*. Communications of the ACM, 13(7), 422–426.
     [DOI](https://doi.org/10.1145/362686.362692)

5. **CVaR 风险度量**
   - Rockafellar, R. T., & Uryasev, S. (2000). *Optimization of Conditional
     Value-at-Risk*. Journal of Risk, 2(3), 21–41.
     [DOI](https://doi.org/10.21314/JOR.2000.038)

6. **多世界抽样/确定化的概念背景**
   - Whitehouse, D., Powley, E. J., & Cowling, P. I. (2011). *Determinization and
     Information Set Monte Carlo Tree Search for the Card Game Dou Di Zhu*.
     IEEE CIG 2011. [DOI](https://doi.org/10.1109/CIG.2011.6031993)
   - Cowling, P. I., Ward, C. D., & Powley, E. J. (2012). *Ensemble Determinization
     in Monte Carlo Tree Search for the Imperfect Information Card Game Magic: The
     Gathering*. IEEE TCIAIG, 4(4), 241–257.
     [DOI](https://doi.org/10.1109/TCIAIG.2012.2204883)
   - 当前 C++ 实现只用“确定化世界/多世界聚合”的思想；**没有实现这两篇论文里的
     IS-MCTS 或 Ensemble MCTS**。

7. **Nogoods / conflict-directed backjump（仅可选 DFS）**
   - Prosser, P. (1993). *Hybrid Algorithms for the Constraint Satisfaction
     Problem*. Computational Intelligence, 9(3), 268–299.
     [DOI](https://doi.org/10.1111/j.1467-8640.1993.tb00310.x)
   - Dechter, R. (2003). *Constraint Processing*. Morgan Kaufmann.

8. **SplitMix64 确定性 PRNG**
   - Steele, G. L., Lea, D., & Flood, C. H. (2014). *Fast Splittable Pseudorandom
     Number Generators*. OOPSLA 2014. [DOI](https://doi.org/10.1145/2660193.2660195)

9. **Pareto dominance（同层剪枝）**
   - Ehrgott, M. (2005). *Multicriteria Optimization* (2nd ed.). Springer.

### 3.2 相关但本仓库没有落地

- **MCTS / AlphaZero / Gumbel planning / self-play**：没有实现；AlphaZero 不是
  本仓库算法。
- **PPO / MaskablePPO / behavior cloning / DAgger / entity embedding**：
  本仓库不包含这些训练方法。
- **AlphaDefect**：其 entity embedding/引擎后果特征思路不在当前 C++ 求解器里；
  C++ 用的是 54 维手工线性特征。
- **HiGHS / MILP**：不在动作级求解器里，属于外部路线/配置选择研究。
- **Texel/对比权重拟合**：只产生离线常量，不是 C++ 运行算法。若需要讨论该
  拟合方法，可参考 [Texel's Tuning Method](https://www.chessprogramming.org/Texel%27s_Tuning_Method)。

## 4. 边界

- C++ 引擎与 Python 引擎只对测试覆盖的关键路径做逐步对齐，不等于形式化证明
  全状态等价；
- `Star1` 是内部上界启发式，没有外部论文名称；
- 图表中的吞吐、胜率都依赖硬件、预算、权重和路线选择，不能跨配置直接比较；
- 当前仓库的 native A4 150 图验收为 **137/150 = 91.33%**（mwr=0.9536，
  peakR=25.91），使用 25 波、16 HP、`s1horizon`、`always_cvar`、nodom 和
  `--crisis-post-depth 5`；d=3 基线为 136/150。这是冻结搜索验收结果，
  **不是路线模型训练复现**。
