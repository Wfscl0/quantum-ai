# A4 候选池（游戏 native 解包数据）

本文记录 2026-12-20 从游戏 native `AInfiniteSpawnChoices` 的私有候选数组和
`DT_EnemyBosses` 解包得到的 Ascension 4 候选池信息。机器可读版本：

- [`data/a4_full_spawnlist.json`](data/a4_full_spawnlist.json)

> 这是游戏数据的参考文档，不是本仓库 A4 生成器的运行输入。当前
> [`Battle_Simulation/checkmate_sim/a4_generation.py`](../Battle_Simulation/checkmate_sim/a4_generation.py)
> 仍使用更早的“empirical sector/route”聚合表；本仓库附带的 50 图 checkpoint
> 也是用那套生成器产生的。不要用本文数据反推该 checkpoint 的精确分布。

## 1. A0–A4 使用的 group

游戏把候选池分成 7 个 group（0..6）。每个进阶使用从 `ascensionLevel` 开始的
连续 3 个 group：

| 进阶 | 使用的 group |
|---|---|
| A0 | 0, 1, 2 |
| A1 | 1, 2, 3 |
| A2 | 2, 3, 4 |
| A3 | 3, 4, 5 |
| A4 | 4, 5, 6 |

## 2. Mine 结论

`enemyMine` 只出现在 group 0/1/2/3 的 `enemies1` 候选池中：

- A0（0/1/2）：有 Mine；
- A1（1/2/3）：有 Mine；
- A2（2/3/4）：group 2/3 有，group 4 没有；
- A3（3/4/5）：group 3 有，group 4/5 没有；
- **A4（4/5/6）：没有 Mine。**

因此 A4 不出 Mine 是 candidate-pool 结构的结果，不是采样运气。A2 的某些
实机 run 能见到 Mine，是因为 A2 使用 group 2/3；单个 canonical YAML 没抽到
不代表 A2 全局没有 Mine。

## 3. 7 个 group 的完整 enemy 候选池

标签使用游戏内部 FName；括号里是游戏内显示名。

### Group 0

- `enemies0`（7）：`enemyBug` (Bug.mw), `enemyWeakWall` (Firewall.sc),
  `enemyStrongBug` (StrongBug.mw), `enemyWormBlue` (Blue.wrm),
  `enemyWormRed` (Red.wrm), `enemyVirusBlue` (Blue.virus),
  `enemyArtillery` (Artillery.sc)
- `enemies1`（7）：`enemyRail` (RailGun.sc), **`enemyMine` (Mine.sc)**,
  `enemyInterceptor` (Interceptor.sc), `enemyGhostRed` (Red.ghst),
  `enemyTalismanBlack` (Black.tlsm), `enemyGhostBlue` (Blue.ghst),
  `enemyChandelier` (Chandelier.mw)
- `enemies2`（0）：无

### Group 1

- `enemies0`（7）：同 Group 0
- `enemies1`（7）：同 Group 0（含 **`enemyMine`**）
- `enemies2`（2）：`enemyMiasma` (Miasma.ex), `enemySignal` (Trance.ex)

### Group 2

- `enemies0`（8）：`enemyStrongBug`, `enemyWormBlue`, `enemyWormRed`,
  `enemyVirusBlue`, `enemyArtillery`, `enemyGhostRed`, `enemyRail`,
  `enemyChandelier`
- `enemies1`（9）：`enemyRail`, **`enemyMine`**, `enemyInterceptor`,
  `enemyGuardian`, `enemyTalismanBlack`, `enemyGhostBlue`, `enemyChandelier`,
  `enemyBlackVirus`, `enemyTalismanWhite`
- `enemies2`（3）：`enemyMiasma`, `enemySignal`, `enemyDaggers` (Daggers.ex)

### Group 3

- `enemies0`（10）：`enemyGuardian`, `enemyWormBlue`, `enemyWormRed`,
  `enemyVirusBlue`, `enemyArtillery`, `enemyGhostRed`, `enemyRail`,
  `enemyChandelier`, `enemyDisruptor`, `enemyBlackVirus`
- `enemies1`（9）：`enemyRail`, **`enemyMine`**, `enemyInterceptor`,
  `enemyGuardian`, `enemyTalismanBlack`, `enemyGhostBlue`, `enemyChandelier`,
  `enemyBlackVirus`, `enemyTalismanWhite`
- `enemies2`（3）：`enemyMiasma`, `enemySignal`, `enemyDaggers`

### Group 4

- `enemies0`（10）：同 Group 3
- `enemies1`（6）：`enemyInterceptor`, `enemyPathogen`, `enemyDisruptor`,
  `enemyBlackVirus`, `enemyTalismanWhite`, `enemyPredator`
- `enemies2`（3）：`enemyMiasma`, `enemySignal`, `enemyDaggers`

### Group 5

- `enemies0`（5）：`enemyPredator`, `enemyBlackVirus`, `enemyDisruptor`,
  `enemyPathogen`, `enemyVirusBlue`
- `enemies1`（6）：同 Group 4
- `enemies2`（2）：`enemyCollapse` (Guillotine.ex), `enemySignal`

### Group 6

- `enemies0`（5）：`enemyZombie`, `enemyPredator`, `enemyDisruptor`,
  `enemyPathogen`, `enemyInterceptor`
- `enemies1`（5）：`enemyVenom`, `enemyPathogen`, `enemyZombie`,
  `enemyBlackVirus`, `enemyPredator`
- `enemies2`（2）：`enemyObserver`, `enemySignal`

## 4. 生成规则

从游戏 native `getRandomInfiniteSpawnerSetting` 反汇编确认：

- 每个 group 的 `enemies0/enemies1/enemies2` 分别从三条候选池无放回随机取
  **4 / 3 / 2** 张；池为空时取 0 张；
- 抽取方式等价于先 Fisher-Yates 洗牌再取前 N 张；
- 生成结果 `FInfiniteSpawnerSettings.numWaves = 5`；
- Boss 从运行时 `AInfiniteSpawnChoices +0x250` 的 boss 候选数组随机取 1 张。
  该数组在主菜单创建的 actor 上为空，因此静态提取没有拿到每组 Boss 候选池；
  本仓库不把 YAML/实机样本推算的组→Boss 映射当作候选池事实。

## 5. 地点池

从同一 actor 私有数组解出：

```text
neskara, Quantum, mirror, harbor, anchor, comet, comet2, comet3,
stage, stage2, astrika, academy
```

## 6. Boss 卡池

下面是 `DT_EnemyBosses` 中 `usageType=ECARD_USAGE_TYPE::BOSS` 且 tag 不含
`Minion` 的 23 张 Boss 卡。它是**全局 Boss 卡全集**，不是 A0–A4 每组实际
会抽到的候选池。

| tag | 显示名 | cardSetNumber | cardSortSetIndex |
|---|---|---:|---:|
| boss1 | Zyrite.z | 0 | 15 |
| boss2 | Zlime.z | 2 | 0 |
| boss3 | Zarakuri.z | 4 | 0 |
| boss4 | Zeaper.z | 5 | 0 |
| boss5 | Zirus.z | 8 | 0 |
| bossMahou | TrialsOfHeart.x | 6 | 0 |
| omegaboss | Zira.z | 13 | 0 |
| omegacore | VoidSpike.z | 14 | 0 |
| omegabossUnstable | Zira.z | 15 | 0 |
| bossComet1 | Zira.z | 16 | 15 |
| bossComet2 | Zira.z | 18 | 15 |
| bossComet3 | Zira.z | 19 | 15 |
| bossCometDefeat | Zira.z | 22 | 15 |
| bossB2 | Remi.dark | 23 | 0 |
| bossB4 | Plasma.dark | 25 | 0 |
| bossB3 | MasterKobo.dark | 27 | 15 |
| bossB1 | Demeter.dark | 32 | 14 |
| bossB5 | Persephone.dark | 34 | 14 |
| bossB6 | Griffin.dark | 36 | 14 |
| bossB7 | Lorado.dark | 39 | 14 |
| bossB8 | Amaterasu.dark | 43 | 15 |
| bossB9 | Tsukuyomi.dark | 43 | 15 |
| bossB10 | Decima.dark | 43 | 15 |

## 7. 与本仓库 A4 代码的关系

- `checkmate_sim/a4_generation.py` 的 `A4_SECTOR_TIER_POOLS` 是**empirical
  aggregated sector pools**，不是这里的精确 group pools；
- `A4_ROUTE_OPTIONS` 也是早期用于评测的 empirical 路线选项表；
- `repro/true_a4` 的 43/50 checkpoint 使用上述早期生成器和冻结路线选择；
  本文档不会改动该 checkpoint 的结果；
- 如果未来要生成精确的“游戏 7-group 候选池”关卡，需要新增数据驱动的
  generator/mode，而不是直接把旧的 empirical sector 表换掉。

## 8. 数据边界

本文件只写从游戏对象/解包 DataTable 直接得到的候选池、地点和 Boss 卡全集。
`game_dump/waves` 的实机样本和 `wave_data/scenarios` 的 YAML 只用于验证，
不作为这里的候选池或组→Boss 表来源。游戏内容版权归其权利人所有；见
[NOTICE.md](../NOTICE.md)。
