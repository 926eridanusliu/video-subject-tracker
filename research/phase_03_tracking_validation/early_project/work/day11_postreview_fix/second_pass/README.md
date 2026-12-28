# 第 11 天第二轮启动与显示逻辑

从项目根目录运行：

```sh
.venv/bin/python work/day11_postreview_fix/second_pass/recommend_video_startup_v2.py /path/to/video.mp4 --output-dir work/day11_postreview_fix/second_pass/my_run
```

输出目录需为空。程序逐帧更新轨迹，每整数秒与末帧保存 `timeline.csv`、`candidates.csv`、`run.log`、`version_config.json` 和 `previews/`。视频检查点只使用当前及之前的帧。

`startup_mode` 区分标准与谨慎启动。谨慎模式仅在已有候选连续多个检查点却没有可见推荐时触发：模型首次转为推荐，先接纳证据最强的一个主体；之后的新主体需有连续选中、相对自身历史增长和相对已入选主体的足够显著性。面积条件是**相对历史比例**，不是固定物体面积下限。已入选主体的持续推荐不受这个新启动门槛约束。`startup_rejected_candidate_ids` 保留被拦下的模型选择，`new_track_ids_at_checkpoint` 记录真正启动的轨迹。隐藏的轨迹身份不占可见名额。

这条规则针对“长期弃选的背景随后被分支误提议”的一般故障模式，可能漏掉长镜头中后来同时进入的多个合适主体。当前谨慎模式在同一视频内不自动识别剪辑切换。所有分数未校准；紫色候选规则仍是实验性质。`editorial_v1.pt` 和第 11 天首遍及上一轮 `regression_v6/` 均未修改。
