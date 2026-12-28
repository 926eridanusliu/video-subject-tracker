# 第 9 天：三段全新视频首次盲测（第一遍原始结果）

本目录只用于首次新视频推理。三段完整视频均未加入训练集；运行中没有训练、更新权重、修改阈值或参照人工答案。开始前的 `frozen_versions_and_schedule.json` 固定了权重与代码 SHA-256、运行库版本、全部阈值和检查点。`postrun_integrity.json` 证明原权重及推理代码哈希在运行后保持不变。原始 `raw_first_pass_predictions.csv` 在开始时以独占新建方式写入，每个检查点随即刷盘；其 SHA-256 为 `1839bf0476d6aedb766794d8618a2e1e32db16d88c91f3726ade9c97bede7d53`。后续汇总及预览均从该文件生成，未改写原始预测。

检查日程在推理前固定：每个整数秒，加最后一帧。三个视频分别为 13.00 秒/24 fps/14 点，10.28 秒/25 fps/12 点，17.80 秒/25 fps/19 点，共 45 点。视频的首帧、中间帧和末帧均在推理前通过读取核验。

## 模型输出概览（无人工真值，不计算准确率）

| 视频 ID | 检查点 | 首次 `recommend` | 逐时刻输出与连续性 |
| --- | ---: | ---: | --- |
| 5380467 | 14 | 2.000 秒 | 7 点 `recommend`、6 点 `uncertain`、1 点 `invalid_candidate`。原在线轨迹 T01 在 2 秒创建；5 秒发生一次 MIL 新轨迹初始化异常，原始行保留错误和 `uncertain`；最后一帧无检测候选且输出 `uncertain`，T01 仍标记活跃但没有候选编号，不能据此宣称推荐一直有效到视频结束。 |
| 8487054 | 12 | 0.000 秒 | 全部检查点输出 `recommend`；最初两条轨迹延续到最后一帧，6 秒新增两条轨迹。候选编号在 6 秒和 10 秒重新排序，同一轨迹 ID 仍延续。 |
| 7889638 | 19 | 3.000 秒 | 前 3 点 `uncertain`，随后 16 点 `recommend`；T01 延续到最后一帧，7 秒新增 T02。候选编号多次变化，同一轨迹 ID 仍延续。 |

`decision` 和 `recommended_candidate_ids` 是当前检查点模型的输出；`online_recommended_candidate_ids` 和 `active_track_ids` 是模型此前决定产生的在线轨迹状态，二者可能不同。`history_matches` 保留每条在线轨迹与当前候选的 IoU 关联。编号变化本身不能证明主体身份切换；逐秒预览中未见明确的已有轨迹跳到另一主体，但本次没有人工真值，也没有对逐帧身份作审核。没有记录到 `tracking_lost_ids`，不等于所有框都定位准确。`5380467` 最后一帧的“活跃轨迹但无候选”尤其需要后续审核。模型分数均是未校准的输出。

## 文件

- `raw_first_pass_predictions.csv`：45 个原始检查点；包括决策、候选框/编号、未校准分数、在线轨迹 ID、关联、零推荐与错误行。
- `run.log`：逐检查点运行日志及 5 秒 MIL 异常。
- `frozen_versions_and_schedule.json`、`postrun_integrity.json`：运行前版本冻结与运行后校验。
- `preview_<ID>_all_checkpoints.mp4`：三段各一份、每秒播放一个检查点；末帧和失败点均保留。
- `contact_<ID>_all_checkpoints.jpg`：三份按时间排序的完整检查点图集。
- `previews/<ID>/`：原始逐点标注 JPEG；异常点在汇总预览中以占位帧呈现。
- `output_summary.json`：只从原始预测推导的计数和轨迹编号变化。
- `run_blind_adapter.py`：任意输入路径和固定检查日程的适配脚本，保留旧模型候选与在线决策逻辑。
- `render_first_pass.py`：只读原始 CSV 的后处理脚本。

等待用户审核后才能解释这些推荐是否符合编辑目标；本次不报告准确率。
