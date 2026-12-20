# A0–A4 候选池

机器可读版本：[`data/a4_full_spawnlist.json`](data/a4_full_spawnlist.json)

## A0–A4 使用的 group

| 进阶 | 使用的 group |
|---|---|
| A0 | 0, 1, 2 |
| A1 | 1, 2, 3 |
| A2 | 2, 3, 4 |
| A3 | 3, 4, 5 |
| A4 | 4, 5, 6 |

## 7 个 group 的 enemy 候选池

标签为游戏内部 FName；括号里是游戏内显示名。

### Group 0

- `enemies0`（7）：`enemyBug` (Bug.mw), `enemyWeakWall` (Firewall.sc),
  `enemyStrongBug` (StrongBug.mw), `enemyWormBlue` (Blue.wrm),
  `enemyWormRed` (Red.wrm), `enemyVirusBlue` (Blue.virus),
  `enemyArtillery` (Artillery.sc)
- `enemies1`（7）：`enemyRail` (RailGun.sc), `enemyMine` (Mine.sc),
  `enemyInterceptor` (Interceptor.sc), `enemyGhostRed` (Red.ghst),
  `enemyTalismanBlack` (Black.tlsm), `enemyGhostBlue` (Blue.ghst),
  `enemyChandelier` (Chandelier.mw)
- `enemies2`（0）：无

### Group 1

- `enemies0`（7）：同 Group 0
- `enemies1`（7）：同 Group 0
- `enemies2`（2）：`enemyMiasma` (Miasma.ex), `enemySignal` (Trance.ex)

### Group 2

- `enemies0`（8）：`enemyStrongBug`, `enemyWormBlue`, `enemyWormRed`,
  `enemyVirusBlue`, `enemyArtillery`, `enemyGhostRed`, `enemyRail`,
  `enemyChandelier`
- `enemies1`（9）：`enemyRail`, `enemyMine`, `enemyInterceptor`,
  `enemyGuardian`, `enemyTalismanBlack`, `enemyGhostBlue`, `enemyChandelier`,
  `enemyBlackVirus`, `enemyTalismanWhite`
- `enemies2`（3）：`enemyMiasma`, `enemySignal`, `enemyDaggers` (Daggers.ex)

### Group 3

- `enemies0`（10）：`enemyGuardian`, `enemyWormBlue`, `enemyWormRed`,
  `enemyVirusBlue`, `enemyArtillery`, `enemyGhostRed`, `enemyRail`,
  `enemyChandelier`, `enemyDisruptor`, `enemyBlackVirus`
- `enemies1`（9）：`enemyRail`, `enemyMine`, `enemyInterceptor`,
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

## 生成规则

- `enemies0 / enemies1 / enemies2` 分别从对应候选池无放回随机取 `4 / 3 / 2` 张；
  池为空时取 0 张。
- 生成结果的 `numWaves = 5`。
- Boss 从 Boss 候选池随机取 1 张。

## 地点池

```text
neskara, Quantum, mirror, harbor, anchor, comet, comet2, comet3,
stage, stage2, astrika, academy
```

## Boss 卡池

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
