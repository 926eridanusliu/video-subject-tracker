# 第 11 天人工审核后的修复与回归

本轮使用已人工审核的五段完整视频做开发回归，**不是新的盲测，也不计算泛化准确率**。原始首遍文件未覆盖；运行前逐个复核了封存索引中的 155 个文件哈希。`reviewed_checkpoints.csv` 仅把审核日志明确提到的点标为 reviewed，其余保留 unreviewed。

## 固定输入与版本

- 原首遍索引 SHA-256：`500c068edc8beb05a558eb34b38bd5a12269f43b1791281073e411b574e02cb9`。
- 新推理脚本 SHA-256：`cd239b042c1d25259dea3565910cd72ac3158622ec54b9ca0899f30de1bf9f3f`。
- 原 `editorial_v1.pt` SHA-256：`5cc9150bff7c14f4edf661bc48695f6e2a6ce0e6dbcb145d5dee3d4d0d48ba22`；未训练或更新权重。
- 每段仍按原先每整数秒及末帧检查；候选检测器、冻结特征和编辑模型权重不变。修改限于零候选处理、轨迹状态、关联、在线推荐去重及短时接续。分数未经概率校准。

| 视频 | 检查点 | 首遍运行错误 | 修复版运行错误 | 首遍有推荐点 | 修复版有推荐点 | 首遍轨迹占满但显示不足5点 | 修复版暂隐点 | 修复版无候选接续点 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| v01 | 29 | 0 | 0 | 27 | 27 | 24 | 1 | 0 |
| v02 | 17 | 0 | 0 | 17 | 17 | 0 | 7 | 0 |
| v03 | 11 | 0 | 0 | 11 | 11 | 0 | 0 | 0 |
| v04 | 70 | 0 | 0 | 10 | 48 | 54 | 41 | 8 |
| v05 | 9 | 1 | 0 | 7 | 7 | 5 | 5 | 0 |

这些是同一批已审核视频上的输出数量变化，不表示正确率。首遍“轨迹占满但显示不足 5”只表明存在名额阻塞条件，不证明当时一定该启动新推荐。

## 修复归因

1. **预览运行 / 零候选：**v05 末帧原文件可读取，原始像素全为 0。首遍 `IndexError` 是推荐分支在零候选时对占位分数执行候选索引；修复版将黑帧直接输出 `none`、零轨迹并保存真实黑帧预览。非黑画面但零候选时输出 `uncertain`，不把检测失败当成 none。
2. **轨迹管理：**过去未匹配的 MIL 轨迹长期标记 active，会占满五个启动名额。修复版仅按当前可见、已匹配或可信短时接续的主体计五个名额；失配轨迹暂存身份、隐藏框，超过短暂窗口再退役。重新关联要求当前位置或上次确认框与候选有几何重叠。
3. **同一主体重复框：**在线推荐会合并高重叠框、包含框以及同一大框内部的局部框，并优先显示较完整的候选框。保留候选 CSV 中的全部原始提议，方便审查去重是否误合并独立主体。
4. **短时漏检：**只有跟踪框仍在画面内、位置变化和尺度可信、颜色与冻结视觉特征足够相似时才显示无候选接续；否则隐藏框，保留短暂内部身份。此条件是运行规则，不是新模型训练。
5. **候选生成：**v03 上方中间第四朵郁金香在 11 个检查点都没有独立候选；本次没有更改候选生成器，这一缺口仍在。v02 2 秒后方两只猫被一个框合并也属候选生成问题。

## 审核时刻的首遍与修复版

下表为人工审核提到的代表性时刻。每段的并排图集包含**所有**原定检查点；`checkpoint_comparison.csv` 包含全部 136 行。候选编号随帧独立编号，轨迹 ID 才表示程序尝试维持的身份。

| 视频 | 时刻 | 人工审核要点 | 首遍决策 / 候选 / 轨迹 | 修复版决策 / 候选 / 轨迹 | 接续 / 异常 |
| --- | ---: | --- | --- | --- | --- |
| v01 | 0.000 | missed moving subject; candidate/decision needs inspection | uncertain / #— / — | uncertain / #— / — | — |
| v01 | 1.001 | reviewed subject | recommend / #1;2 / T001;T002 | recommend / #1 / T001 | — |
| v01 | 4.004 | reviewed subject | recommend / #1;2;3;4;5 / T001;T003;T002;T004;T005 | recommend / #1 / T001 | — |
| v01 | 6.006 | reviewed subject | recommend / #1;2 / T002;T001 | recommend / #2 / T001 | — |
| v01 | 9.993 | reviewed subject | recommend / #1;2;3 / T003;T005;T001 | recommend / #1 / T001 | — |
| v01 | 10.994 | reviewed subject | recommend / #1;2 / T003;T001 | recommend / #1 / T001 | — |
| v01 | 17.000 | missed moving subject; candidate/decision needs inspection | none / #— / — | uncertain / #— / — | hide T001 |
| v01 | 18.001 | green box accepted; new left subject #2 also suitable | recommend / #1 / T005 | recommend / #1 / T001 | — |
| v01 | 22.005 | reviewed subject | recommend / #2;4 / T003;T004 | recommend / #2 / T001 | — |
| v01 | 26.994 | reviewed subject | recommend / #1;2 / T005;T003 | recommend / #1 / T001 | — |
| v02 | 0.000 | three separate cats | recommend / #1 / T001 | recommend / #1 / T001 | — |
| v02 | 2.000 | candidate #2 merges two rear cats; split proposal needed | recommend / #1 / T001 | recommend / #1 / T001 | — |
| v02 | 4.000 | five separate cats | recommend / #1;3;5 / T001;T002;T003 | recommend / #1;3 / T001;T002 | — |
| v02 | 7.000 | remove duplicate #4 | recommend / #1;2;4 / T001;T002;T004 | recommend / #2;1 / T002;T004 | hide T001 |
| v02 | 10.000 | five separate cats | recommend / #2;3;4;5 / T002;T004;T001;T003 | recommend / #4;2 / T001;T002 | — |
| v02 | 15.567 | four separate cats; last frame duplicate #5 | recommend / #2;3;4;5 / T004;T002;T003;T001 | recommend / #3 / T002 | hide T001 |
| v03 | 0.000 | four flower heads suitable; upper middle lacks candidate | recommend / #1;2;3 / T001;T002;T003 | recommend / #3;1;2 / T001;T002;T003 | — |
| v03 | 3.000 | four flower heads suitable; upper middle lacks candidate | recommend / #1;2;3 / T001;T002;T003 | recommend / #3;1;2 / T001;T002;T003 | — |
| v03 | 7.000 | four flower heads suitable; upper middle lacks candidate | recommend / #1;2;3 / T001;T003;T002 | recommend / #2;1;3 / T001;T002;T003 | — |
| v03 | 9.080 | four flower heads suitable; upper middle lacks candidate | recommend / #1;2;3 / T001;T003;T002 | recommend / #2;1;3 / T001;T002;T003 | — |
| v04 | 0.000 | distant boats do not merit recommendation | out_of_scope / #— / — | out_of_scope / #— / — | — |
| v04 | 9.009 | distant boats do not merit recommendation | out_of_scope / #— / — | out_of_scope / #— / — | — |
| v04 | 10.010 | prominent main boat should remain recommended | recommend / #1;2 / T001;T002 | recommend / #1;2 / T001;T002 | — |
| v04 | 16.016 | prominent main boat should remain recommended | recommend / #1 / T005 | recommend / #1;3;2 / T001;T005;T006 | carry T003; hide T004 |
| v04 | 24.992 | no recommendation; 24.99 reef box is false | recommend / #3 / T003 | recommend / #1;2 / T008;T009 | hide T006 |
| v04 | 47.014 | small edge boat does not merit recommendation | recommend / #1 / T005 | recommend / #1;2 / T011;T012 | — |
| v04 | 68.468 | 未逐点审核 | out_of_scope / #— / — | uncertain / #— / — | — |
| v05 | 0.000 | #4 is local duplicate of #3 | recommend / #1;2;3;4 / T001;T002;T003;T004 | recommend / #1;3;2 / T001;T002;T003 | — |
| v05 | 3.000 | two subjects | recommend / #1;2;3;5 / T001;T004;T005;T003 | recommend / #1;3;5 / T001;T004;T005 | hide T002;T003 |
| v05 | 4.000 | main surfer | recommend / #1;2 / T001;T005 | recommend / #1;2 / T001;T004 | hide T002;T003;T005 |
| v05 | 5.000 | main surfer | recommend / #1 / T001 | recommend / #1 / T001 | hide T002;T003;T004;T005 |
| v05 | 6.000 | #1 and #2 are alternate accurate boxes; show one, prefer complete #2 | recommend / #1;2 / T005;T001 | recommend / #2 / T001 | hide T002;T003;T005 |
| v05 | 7.000 | fully occluded; hide box, preserve internal identity | uncertain / #— / — | uncertain / #— / — | hide T001;T002;T003;T005 |
| v05 | 7.920 | 7.920 s all-black readable end frame; zero recommendation | uncertain / #— / — | none / #— / — | old error IndexError: list index out of range |

## 仍未解决与解释边界

- **海面视频有明显退步：**人工明确审核为零推荐的 17–46 秒区间，首遍 1 个检查点输出推荐，修复版 30 个检查点输出推荐。释放失效轨迹名额使原模型能发起更多错误推荐，在线跟踪随后延续它们；这版不能作为海面场景的默认改进。
- 推荐判断仍由原 `editorial_v1.pt` 给出。v01 0 秒、v02 0 秒其他猫、v05 1–4 秒多出的主体等，属于推荐决策或既有轨迹启动问题；本轮没有用审核标签重训。
- v02 4 秒、10 秒及末帧仍明显少于人工认可的独立猫数；v01 10.994 秒的编号也未与审核选择一致。去重与轨迹连续不等于推荐数或框定位都正确。
- v03 第四朵郁金香没有候选；v02 后方双猫合框需要候选生成层改进。推荐器无法从不存在的独立框直接输出第四个主体。
- 轨迹 ID 由程序在线关联，仍可能在遮挡、镜头运动或相邻相似主体间断开或误接；暂隐窗口和局部框合并是规则，可能抑制本应同时显示的相邻主体。逐点图片可用于复核。
- v05 7 秒完全遮挡时不应画漂移框；末帧黑屏是真实视频内容，首遍缺图则是独立的软件异常。

## 文件

- `regression_manifest.json`：输入、原首遍索引、原模型和修复代码哈希。
- `regression_v6/v01` 至 `v05`：修复版 `timeline.csv`、`candidates.csv`、逐点预览、运行日志和版本配置。
- `checkpoint_comparison.csv`、`reviewed_checkpoints.csv`：全部检查点对照与审核范围。
- `compare_v01.jpg` 至 `compare_v05.jpg`：原首遍与修复版逐点并排框图。首遍无预览的格子标注软件异常，不伪装成视频黑屏。
- `regression_summary.json`：纯描述性计数。开发试运行目录 `regression/`、`regression_final/`、`regression_release/` 仅供调试，不作为交付版本。
