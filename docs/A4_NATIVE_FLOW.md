# A4 原生流程

## 25 波布局

| 波次（1-based） | 内容 |
|---:|---|
| W1 | section0：`e040_BitCache_section0`，出生倒计时 7 |
| W2 | stage 1 Navigation 路线选择器 |
| W3–W8 | stage 1 的 6 个普通波 |
| W9 | stage 1 CorruptedBit waystone |
| W10 | stage 1 Boss |
| W11 | stage 2 Navigation 路线选择器 |
| W12–W16 | stage 2 的 5 个普通波 |
| W17 | stage 2 CorruptedBit waystone |
| W18 | stage 2 Boss |
| W19 | stage 3 Navigation 路线选择器 |
| W20–W23 | stage 3 的 4 个普通波 |
| W24 | stage 3 CorruptedBit waystone |
| W25 | stage 3 Boss |

当前 stage 的关底 Boss 房（Boss 类型、随从、站位）在该 stage 路线选定后是公开
信息；后续 stage 的路线选项和 Boss 仍然隐藏。

## Navigation 路线选择器

- Navigation 出生倒计时为 6，出现时清空 Alert。
- 选择路线算一次动作：Alert 变为 1，Navigation 倒计时从 6 变为 5。
- Navigation 选择后留在场上；击杀 Navigation 后才进入该 stage 的第一波。
- 每击杀一个 Boss，下一个 stage 的 Navigation 以相同规则出现。
- 当前 stage 的 Boss 在一段公开的 CorruptedBit waystone 之后；搜索可以越过该
  waystone 看到当前 stage 的公开 Boss 房，但看不到未来 stage 的 Boss。

## 初始状态

- A4 生成关卡的初始玩家 HP 为 16。
- 生成关卡共 25 波；旧版 21 波场景仍可作为 legacy 场景加载。
