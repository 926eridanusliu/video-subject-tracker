# 第 12 天交付

主报告：[REPORT.md](REPORT.md)。最终推理入口：[recommend_video_v16.py](recommend_video_v16.py)。冻结的 `editorial_v1.pt` 由原项目 `work/day9_editorial/` 读取，权重未改。

在本机运行任意视频（输出目录须为空）：

```bash
<EARLY_PROJECT_ROOT>/.venv/bin/python \
  <PROJECT_ROOT>/day12_fix/recommend_video_v16.py \
  /absolute/path/to/video.mp4 \
  --output-dir /absolute/path/to/new_output
```

若迁移项目，可设置 `EDITORIAL_WORK_ROOT` 指向含原模型和依赖脚本的 `work/`，或使用 `--model` 指向同一冻结权重。输出包括 `timeline.csv`、`candidates.csv`、`previews/`、`run.log` 和 `version_config.json`。`model_selected_candidate_ids` 是原模型分支选择，`policy_selected_candidate_ids` 是后处理选择，`online_recommended_candidate_ids` 与 `online_track_ids` 是实际显示结果；`hidden_track_ids` 仅为内部保留身份。候选分数不代表已校准概率。

文件索引：

- `before/`、`before_eight/`：三段与八段的冻结 v8 输出及预览。
- `after_v16/`：11 段新时间线、候选表、预览与逐段日志。
- `compare_v16_*.jpg`：11 张按时间排列的前后图集。
- `checkpoint_comparison_v16.csv`、`comparison_summary_v16.json`：逐点及逐段对照。
- `run_eleven_v16_manifest.json`：脚本、权重、输入视频的版本与哈希。
- `before_manifest.json`、`before_eight_manifest.json`、`verification_v16.json`：封存与完整性检查。
- `run_eleven_v16.py`、`compare_eleven_v16.py`、`verify_v16.py`：回归、对照、验证脚本。

中间版本与试算保留在本目录供追查；正式回归和报告以 **v16** 为准。以上 11 段都是已分析视频的回归，不是新盲测。
