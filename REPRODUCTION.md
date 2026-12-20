# 复现说明

本文件记录本仓库能复现什么、怎么复现，以及哪些结果**不在**本仓库的承诺范围内。

测试基准环境：

| 项目 | 值 |
|---|---|
| OS | Windows 11 |
| Python | 3.12.10 |
| g++ | 14.2.0（MinGW，支持 OpenMP） |
| cffi | 1.17.1 |
| numpy | 1.26.4 |
| PyYAML | 6.0.2 |
| pytest | 9.1.0 |

## 1. 安装与构建

```powershell
cd Battle_Simulation
python -m pip install -e ".[test]"
```

C++ 核心不需要手工 `cmake`。第一次调用 `checkmate_sim.cpp_engine` 时，会通过
cffi 调用 `g++` 自动编译：

```text
cpp_core/c_api.cpp
  -> cpp_core/build/checkmate_cpp.dll
```

编译产物在 `.gitignore` 中，不入库。Windows 下 `g++` 需要出现在 `PATH`，或者放在
`cpp_engine.py` 里列出的 MinGW 路径之一。当前桥接代码按 Windows 的 MinGW/OpenMP
链接方式验证；其他平台需要自行调整编译参数。

## 2. 核心验证

在 `Battle_Simulation` 目录执行：

```powershell
python -m pytest -q
```

当前裁剪后的核心测试集：

- **280 tests passed**；
- 其中 C++ 核心/对齐相关测试共 **17** 个：
  `tests/test_cpp_core.py`（12 个）和 `tests/test_cpp_alignment.py`（5 个）；
- 相关命令子集：

```powershell
python -m pytest -q tests/test_cpp_core.py tests/test_cpp_alignment.py
```

这些测试覆盖：

- Python `CheckmateBattleEnv` 与 C++ `BattleState` 的逐步状态等价；
- 隐藏牌序反转后，C++ 搜索动作/分数/节点数不变（零泄漏）；
- OpenMP 多线程 BFS 的可复现性；
- `max_depth=0`（深度不限、受节点上限约束）；
- 53 维评估特征与 C++ 权重点积的一致性；
- 搜索吞吐下限（测试断言 `> 50,000 nodes/s`）；
- C++ `Set`/`Unreach`/Pareto/Star1/CVaR 等开关的基本行为。

> 完整测试集比 C++ 子集慢得多：本机完整 280 项约需 10 分钟；C++ 子集约 9 秒
> （首次运行还需编译）。这是研究代码，不是轻量单元测试集合。

## 3. C++ 求解器快速验证

```powershell
python scripts/cpp_search_demo.py
python scripts/cpp_search_demo.py --benchmark
```

第一个命令加载 `wave_data/scenarios/ascension_4.yaml`，在 seed `777001` 上做
`max_depth=4 / node_cap=8000 / layer_beam=64` 的搜索，输出最佳动作、根动作分数和
节点统计。第二个命令跑 BFS 消融 + 一个 native C++ episode。

本次整理仓库时的参考输出（机器相关，仅供量级参考）：

- BFS 消融：`5,399 expanded / 25.7 ms / 210,126.9 nodes/s`；
- native episode：120 steps、1,985,553 nodes、2,356.4 ms、
  **842,620.3 nodes/s**；
- 搜索器使用 4 个 OpenMP 线程。

不同 CPU、编译器、线程数和搜索预算会改变绝对数值；测试只对吞吐下限做断言。

## 4. 真实 A4 50 图 checkpoint（43/50）

本仓库附带一个冻结的参考结果：

[`Battle_Simulation/repro/true_a4/reference_acceptance50_2026121902.json`](Battle_Simulation/repro/true_a4/reference_acceptance50_2026121902.json)

它包含：

- 50 个随机地图种子；
- 每个地图的三个阶段路线选择 `route_choices`；
- 原始参考结果：**43/50 = 86%**；
- 搜索口径：`enable_crisis_cvar=True`、`enable_star1=True`、
  `stop_at_wave_clear=True`、`enable_enemy_chance_tree=True`、
  `node_cap=280000`、`layer_beam=128`、bitstate/sleep/general symmetry 关闭。

复现命令（在 `Battle_Simulation` 目录）：

```powershell
python repro/true_a4/run_true_a4_eval.py `
  --suite-seed 2026121902 --num-maps 50 `
  --workers 4 --omp-threads 4 `
  --no-bitstate --no-sleep --no-symmetry `
  --route-choices-json repro/true_a4/reference_acceptance50_2026121902.json `
  --label acceptance50_2026121902_v5off `
  --output repro/true_a4/reproduced_acceptance50_2026121902.json
```

运行时间较长：50 张图，每张图最多 600 个决策步，且每个决策都要做 C++ 搜索；
参考机器上通常是数十分钟量级。输出中的 `summary` 应为：

```json
{"episodes": 50, "wins": 43, "win_rate": 0.86}
```

### 只验证一个地图

```powershell
python repro/true_a4/run_true_a4_eval.py `
  --seeds 476771922 --workers 1 --omp-threads 4 `
  --node-cap 280000 --layer-beam 128 `
  --no-bitstate --no-sleep --no-symmetry `
  --route-choices-json repro/true_a4/reference_acceptance50_2026121902.json `
  --label reference_one_map `
  --output repro/true_a4/reproduced_one_map.json
```

种子 `476771922` 在参考结果中是 WIN。它会使用冻结的路线选择和完整的
`node_cap=280000 / layer_beam=128`，因此仍需数分钟。**这不是 90% 目标的验收**。

打包时的单图全预算验证（2026-12-19，参考机器，1 worker × 4 OpenMP threads）：
`WIN`，到达 **W22/21**，终局 HP **19**，耗时约 **294 s**，与参考文件中的
`476771922` 结果一致。

### 这个 checkpoint 是什么、不是什么

是：

- 一个**动作级 C++ 搜索**结果；
- 路线选择是冻结的 `route_v5off_160` 模型在 suite `2026121902` 上产生的；
- 给定路线选择 + seed + 搜索参数后，搜索过程是确定性的，可复现。

不是：

- 路线价值模型的训练/推理复现（路线模型权重未包含）；
- 一个干净的最终验收集（这套 50 图已经参与过观察和诊断）；
- 90% / oracle 95% 目标的达成证明。目标仍未达到；
- 单一无外部选择器、完全端到端的通用智能体成绩；
- **游戏原生 7 个 group 候选池的精确分布**：本仓库的 A4 生成器早于
  2026-12-20 的 native 解包，仍使用 empirical aggregated sector/route tables。
  精确的 group 映射、Mine 结论和 Boss 卡池见
  [docs/A4_CANDIDATE_POOLS.md](docs/A4_CANDIDATE_POOLS.md)；该文档不改变本
  checkpoint 的结果，也不能用来声称本 checkpoint 来自精确游戏分布。

## 5. C++ 求解器本身包含什么

更完整的算法说明和文献见
[docs/ALGORITHMS_AND_REFERENCES.md](docs/ALGORITHMS_AND_REFERENCES.md)。摘要：

- C++17 确定性战斗引擎，`memcpy` 克隆的平坦 POD 状态；
- layer BFS + beam search；
- public canonical state hash、bitstate 过滤；
- partial-order reduction、sleep sets、mirror symmetry、机制不可达剪枝；
- 同层 11 维 Pareto 支配剪枝；
- 53 维线性评估 + 时间/死亡叶惩罚；
- 隐藏牌序零泄漏的双世界抽牌、根节点分层抽牌 chance node + Star1 上界；
- 危机/Boss 多世界 CVaR（均值 + CVaR − 下行半偏差）；
- 匿名下一波/跨阶段机会值；
- OpenMP 并行，线程结果按固定顺序合并；
- 可选 DFS 树搜索（nogoods/backjump）仅作 A/B，默认不用。

不在本仓库：

- MCTS / AlphaZero / Gumbel MuZero / IS-MCTS；
- PPO / BC / DAgger / entity-embedding 网络；
- HiGHS / MILP；
- ASTRA / SearchSelectorNet / 路线价值模型；
- 游戏素材、原始采集数据和训练权重。

## 6. 确定性

所有搜索入口接受显式 `step_seed`。C++ 侧使用 SplitMix64 生成洗牌/rollout 世界的
确定性随机数，OpenMP 并行结果按固定线程顺序合并；因此给定根状态、搜索配置、
`step_seed` 和线程数时，搜索结果可重复。跨线程数比较时，部分配置的节点合并顺序
可能带来不同的浮点中间量，文档和测试以“同配置同线程数”外加重放、零泄漏不变量
为主要验证口径。
