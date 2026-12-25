# 复现说明

本文件记录本仓库能复现什么、怎么复现，以及哪些结果**不在**本仓库的承诺范围内。

测试基准环境：

| 项目 | 值 |
|---|---|
| OS | Windows 11（本地）/ Ubuntu（CI） |
| Python | 3.12.10 |
| g++ | 14.2.0（MinGW，本地）/ 发行版 g++（CI） |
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
  -> cpp_core/build/checkmate_cpp.{dll,so,dylib}
```

编译产物在 `.gitignore` 中，不入库。Windows 下 `g++` 需要出现在 `PATH`，或者放在
`cpp_engine.py` 里列出的 MinGW 路径之一；Linux/macOS 使用 `PATH` 中的 `g++`。
仓库 CI 分别在 Ubuntu 和 Windows 上运行同一套测试。

## 2. 核心验证

在 `Battle_Simulation` 目录执行：

```powershell
python -m pytest -q
```

当前裁剪后的核心测试集：

- **302 tests passed**；
- 其中 C++ 核心/对齐相关测试共 **37** 个：
  `tests/test_cpp_core.py`（32 个）和 `tests/test_cpp_alignment.py`（5 个）；
- 相关命令子集：

```powershell
python -m pytest -q tests/test_cpp_core.py tests/test_cpp_alignment.py
```

这些测试覆盖：

- Python `CheckmateBattleEnv` 与 C++ `BattleState` 的逐步状态等价；
- 隐藏牌序反转后，C++ 搜索动作/分数/节点数不变（零泄漏）；
- OpenMP 多线程 BFS 的可复现性；
- `max_depth=0`（深度不限、受节点上限约束）；
- 54 维评估特征与 C++ 权重点积的一致性；
- 搜索吞吐下限（测试断言 `> 50,000 nodes/s`）；
- C++ `Set`/`Unreach`/Pareto/Star1/CVaR 等开关的基本行为；
- 原生 A4 的 section0 / Navigation / 25 波流程及 Checkmate/Rook/Red.ghst/Soldier 修复。

> 本次验证：完整 302 项测试约 15 秒（首次运行还需编译）；C++ 子集约 4 秒。

## 3. C++ 求解器快速验证

```powershell
python scripts/cpp_search_demo.py
python scripts/cpp_search_demo.py --benchmark
```

第一个命令加载 `wave_data/scenarios/ascension_4.yaml`，在 seed `777001` 上做
`max_depth=4 / node_cap=8000 / layer_beam=64` 的搜索，输出最佳动作、根动作分数和
节点统计。第二个命令跑 BFS 消融 + 一个 native C++ episode。

本次整理仓库时的参考输出（机器相关，仅供量级参考）：

- BFS 消融：`5,517 expanded / 10.2 ms / 541,945.0 nodes/s`；
- native episode：120 steps、2,662,470 nodes、1,951.1 ms、
  **1,364,622.5 nodes/s**；
- 搜索器使用 4 个 OpenMP 线程。

不同 CPU、编译器、线程数和搜索预算会改变绝对数值；测试只对吞吐下限做断言。

## 4. Native A4 150 图验收（137/150）

当前代码对应 25 波、初始 HP 16、带 section0 与 Navigation 路线选择器的原生 A4
流程，细节见 [docs/A4_NATIVE_FLOW.md](docs/A4_NATIVE_FLOW.md)。仓库附带一个冻结
验收结果：

[`reference_acceptance150_2026122801.json`](Battle_Simulation/repro/true_a4/reference_acceptance150_2026122801.json)

它包含 150 个 seed、每个地图三阶段的 `route_choices` 和原始结果：
**137/150 = 91.33%，mwr=0.9536，peakR=25.91**。`--crisis-post-depth 3` 基线为
**136/150**；`--crisis-post-depth 5` 是本仓库当前使用的验收配置。路线选择来自
LogReg350 路线模型，权重不在本仓库。

搜索口径：`bitstate/sleep/general symmetry` 打开，`always_cvar` 打开，
`s1horizon` 自动生效，`safe_draw_dominance` 关闭（dominance-prune 参数已移除），
`node_cap=280000`，`layer_beam=128`，`enable_enemy_chance_tree=True`，
`future_chance_depth=0`，`crisis_post_depth=5`，`next_wave_positions` 打开，
`draw_time_penalty` 关闭。

复现命令（在 `Battle_Simulation` 目录）：

```powershell
python repro/true_a4/run_true_a4_eval.py `
  --suite-seed 2026122801 --num-maps 150 `
  --workers 4 --omp-threads 4 `
  --always-cvar --no-safe-draw-dominance `
  --crisis-post-depth 5 --next-wave-positions `
  --route-choices-json repro/true_a4/reference_acceptance150_2026122801.json `
  --label reproduced_2026122801 `
  --output repro/true_a4/reproduced_2026122801.json
```

运行时间较长：150 张图，每张图最多 600 个决策步，每个决策都做 C++ 搜索；参考
机器上通常需要数小时量级。输出中的 `summary` 应为：

```json
{"episodes": 150, "wins": 137, "win_rate": 0.9133}
```

### 只验证一个地图

```powershell
python repro/true_a4/run_true_a4_eval.py `
  --seeds 1251879329 --workers 1 --omp-threads 4 `
  --node-cap 280000 --layer-beam 128 `
  --always-cvar --no-safe-draw-dominance `
  --crisis-post-depth 5 --next-wave-positions `
  --route-choices-json repro/true_a4/reference_acceptance150_2026122801.json `
  --label reference_one_map `
  --output repro/true_a4/reproduced_one_map.json
```

种子 `1251879329` 在 150 图验收参考结果中是 WIN（W26/25、终局 HP 16）。

### 这个 checkpoint 是什么、不是什么

是：

- 一个**动作级 C++ 搜索**结果；
- 路线选择是冻结的 LogReg350 路线模型输出；
- 给定路线选择 + seed + 搜索参数后，搜索过程是确定性的，可复现。

不是：

- 路线价值模型的训练/推理复现（路线模型权重未包含）；
- 路线模型训练和路线选择过程的复现；
- 单一无外部选择器、完全端到端的通用智能体成绩。

## 5. C++ 求解器本身包含什么

更完整的算法说明和文献见
[docs/ALGORITHMS_AND_REFERENCES.md](docs/ALGORITHMS_AND_REFERENCES.md)。摘要：

- C++17 确定性战斗引擎，`memcpy` 克隆的平坦 POD 状态；
- layer BFS + beam search；
- public canonical state hash、bitstate 过滤；
- partial-order reduction、sleep sets、mirror symmetry、机制不可达剪枝；
- 同层 11 维 Pareto 支配剪枝；
- 54 维线性评估 + 时间/死亡叶惩罚；
- `s1horizon`：Stage 1 的 rollout 使用 true-horizon 和 `-350` 死亡叶惩罚，
  Stage 2/3 保持稳健 rollout；
- 隐藏牌序零泄漏的双世界抽牌、根节点分层抽牌 chance node + Star1 上界；
- 危机/Boss 多世界 CVaR（均值 + CVaR − 下行半偏差），支持 `always_cvar`；
- 原生 A4 的 section0 / Navigation / 25 波流程和 16 HP 初始状态；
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
