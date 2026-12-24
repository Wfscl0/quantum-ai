# Quantum Protocol — CHECKMATE Simulator & C++ Search Solver

[![CI](https://github.com/Wfscl0/quantum-ai/actions/workflows/ci.yml/badge.svg)](https://github.com/Wfscl0/quantum-ai/actions/workflows/ci.yml)

> An unofficial research reimplementation of the CHECKMATE battle system from
> *Quantum Protocol*: a deterministic Python simulator, a C++17 search solver
> exposed through Python/cffi, and the minimal data/tests needed to reproduce
> the core results.

本仓库是《Quantum Protocol》CHECKMATE 战斗系统的研究性重实现，聚焦两件事：

1. **Python 确定性模拟器**：完整规则引擎、存档/克隆/回放、状态哈希、
   YAML 场景加载、Python 侧搜索工具。
2. **C++17 求解器**：高性能 layer BFS / beam search，带 POR、对称约简、
   机制剪枝、同层 Pareto、bitstate、零泄漏抽牌处理、多世界 CVaR、
   匿名跨波机会值、OpenMP 并行；通过 cffi 自动编译并由 Python 调用。

## 不包含什么

这是从完整研究工作区中**裁剪出来的公开代码仓库**，刻意不包含：

- 游戏二进制、截图、音频、原始解包/采集产物；
- RL 训练代码（PPO、BC、DAgger、Gumbel AlphaZero、ASTRA 等）；
- 训练权重、路线价值模型权重、路线选择/配置选择器；
- 完整实验日志和内部交接文档。

因此：**本仓库里的 C++ 求解器是动作级搜索核心，不是路线选择器，也不是
训练框架。** 详细边界见 [REPRODUCTION.md](REPRODUCTION.md)。

## 30 秒目录

```text
Battle_Simulation/
  checkmate_sim/          Python 模拟器与 C++ cffi 桥
  cpp_core/               C++17 模拟/搜索核心（5 个头文件/源文件）
  search/evaluate.py      Python 启发式评估
  scripts/                CLI 与 C++ 求解器 demo
  tests/                  302 个核心测试
  repro/true_a4/          Native A4 50 图 checkpoint 的复现入口
enemy_data/               最小敌人数值表
wave_data/scenarios/      12 个 canonical 场景 YAML
docs/                     算法/文献说明、A4 候选池数据
```

## 快速开始

环境：Python 3.11+、兼容 C++17 的 `g++`、OpenMP。本地验证环境是
Windows 11 + Python 3.12.10 + MinGW g++ 14.2.0；仓库的 CI 工作流在
Ubuntu 和 Windows 上运行测试。

```powershell
cd Battle_Simulation
python -m pip install -e ".[test]"
python -m pytest -q
```

首次调用 C++ 接口会自动编译 `cpp_core/c_api.cpp` 到
`cpp_core/build/checkmate_cpp.{dll,so,dylib}`（按平台自动选择；构建产物不进版本库）。

```powershell
# Python 模拟器 API 和 C++ 搜索 demo
python scripts/cpp_search_demo.py
python scripts/cpp_search_demo.py --benchmark
```

当前验证结果：

- 裁剪后的 302 个 Python/C++ 核心测试全部通过；
- 其中 37 个 C++ 核心/对齐测试覆盖 Python↔C++ 逐步等价、隐藏牌序零泄漏、
  OpenMP 确定性以及搜索吞吐；
- 在本仓库的参考机器上，`cpp_search_demo.py --benchmark` 的 native episode
  约为 **1.36M nodes/s**（具体数值取决于 CPU 和搜索预算）；
- 当前代码在 25 波、16 HP 原生 A4 上：`s1horizon` 在 100 图上 **92/100**；
  suite 2026121905 **46/50**、2026122301 **46/50**、盲测 2026122701 **45/50**，
  三套合计 **137/150 = 91.3%**（当前最高纪录）。

## 复现成果

请看 [REPRODUCTION.md](REPRODUCTION.md)：

- 环境、构建、测试命令；
- C++/Python 等价性、零泄漏和吞吐验证；
- Native A4 50 图 checkpoint：**46/50**、**46/50**、blind **45/50**（冻结路线选择；
  `s1horizon` + 新 LogReg350 路线选择；25 波、16 HP、`always_cvar`、nodom 配置），
  合计 **137/150 = 91.3%**；同一盲测上旧路线为 43/50；这些是参考集结果，不是新的
  独立盲测验收；
- 路线价值模型和训练轨迹为什么不在本仓库范围内。

## 算法与文献

- [C++ 求解器算法说明与参考文献](docs/ALGORITHMS_AND_REFERENCES.md)
- [Native A4 25 波流程](docs/A4_NATIVE_FLOW.md)
- [A0–A4 候选池：group 映射、候选池与 Boss 卡池](docs/A4_CANDIDATE_POOLS.md)
- [Python 模拟器 API](Battle_Simulation/README.md)
- [场景 YAML 格式](wave_data/scenarios/README.md)

## 数据与版权

Quantum Protocol 的游戏内容、卡牌/敌人/波次名称及相关文本归其各自权利人
所有。本仓库是非官方研究项目，只保留运行模拟器和测试所必需的最小派生数据
（敌人统计 CSV、场景 YAML，以及 A4 候选池数据）；不包含游戏图像、音频或
原始解包文件。详见 [NOTICE.md](NOTICE.md)。

## License

本仓库的原创代码和文档采用 **MIT License**，详见 [LICENSE](LICENSE)。

MIT 授权仅覆盖贡献者有权许可的代码和文档，不覆盖从 Quantum Protocol 游戏
提取的派生数据（包括 `enemy_data/quantum_protocol_enemy_cards_sim.csv`、
`wave_data/scenarios/*.yaml` 和 `docs/data/a4_full_spawnlist.json`）。这些
游戏派生数据仍受各自权利人的条款约束；详见 [NOTICE.md](NOTICE.md)。
