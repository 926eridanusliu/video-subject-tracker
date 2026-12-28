# 第 11 天审核后修复版

从项目根目录运行：

```sh
.venv/bin/python work/day11_postreview_fix/recommend_video_fixed.py /path/to/video.mp4 --output-dir work/day11_postreview_fix/my_run
```

输出目录必须是新的空目录。程序按每整数秒和末帧取检查点，逐帧在线更新轨迹；当前时刻仅使用当前及过去帧。`timeline.csv` 保存当前决策、在线候选与轨迹 ID。`online_carry_track_ids` 表示没有候选框但通过位置、颜色和冻结视觉特征校验、短时显示的旧轨迹；`hidden_track_ids` 表示只保留内部身份、不显示框也不占可见推荐名额。`candidates.csv` 保留全部候选、来源和未校准分数。`previews/` 为逐点框图。

训练权重仍为 `editorial_v1.pt`。本目录的 `regression_manifest.json` 固定了本轮代码和输入哈希；`REPORT.md` 说明已审核五段视频的回归结果与限制。`day11_holdout/` 的首次盲测结果不被覆盖。
