# 第 10 天：基础版视频编辑推荐器

这个入口接收**任意本地视频路径**，顺序读取到当前播放时刻。它沿用 `editorial_v1.pt` 和第 9 天审核后回放的检测、视觉特征、推荐与在线追踪流程；不读取人工审核框或未来帧，不训练或覆盖权重。视频 ID 和 Downloads 路径均不写在推理代码里。模型在项目的 `work/day9_editorial/` 下按固定 SHA-256 找到旧权重，也可用 `--model` 指定同一权重文件。

## 运行

从项目根目录 `<EARLY_PROJECT_ROOT>/` 执行：

```bash
.venv/bin/python work/day10_recommender/recommend_video.py "/path/to/your_video.mp4"
```

只模拟播放到 5.2 秒：

```bash
.venv/bin/python work/day10_recommender/recommend_video.py "/path/to/your_video.mp4" --until 5.2
```

默认每 1 秒输出一次，并包括已处理的最后一帧。可用 `--interval 0.5` 调整检查间隔，或用 `--output-dir /path/to/new/output` 指定一个空目录。默认输出到本目录的 `runs/` 下，以视频名和时间命名。`--until` 只读取指定时刻及之前的帧；每次调用都从首帧开始建立因果轨迹。

输出文件：

| 文件 | 内容 |
| --- | --- |
| `timeline.csv` | 每个检查点的时间、最终 `decision`、原模型 `model_decision`、当前/在线候选编号、稳定轨迹 ID、候选框与来源和分数、轨迹丢失及异常。零推荐仍保留一整行。 |
| `candidates.csv` | 每个候选一行：框坐标、`fasterrcnn` / `rescued_detector` / `color_component` 来源、提议分数、编辑分数、是否推荐、对应的稳定轨迹 ID。 |
| `previews/` | 每个检查点一张框图；绿框为在线推荐，蓝框为轨迹，橙框为其他候选。 |
| `version_config.json` | 原视频哈希、权重和入口版本、模型规则、运行库版本、已知限制。 |
| `run.log` | 顺序处理日志和错误。 |

项目级 `package_version.json` 另外记录了入口、全部依赖脚本、原权重、首遍 CSV 和预训练检测器权重的 SHA-256。

`decision` 是可供播放使用的当前结果：若已有推荐轨迹仍与当前候选关联，保持 `recommend`；否则采用原模型的 `none`、`invalid_candidate`、`uncertain` 或 `out_of_scope`。最多 5 条在线推荐轨迹，不为了凑数增加对象；重复框过滤和一对一关联只能近似保证对象独立，遮挡时仍可能重复或漂移。候选编号每时刻可重排，`T001` 等轨迹 ID 在同一次运行内稳定。所有分数均**不是已校准的正确概率**。

实际输出示例，纸船 5.000 秒：

```text
decision=recommend   model_decision=uncertain
online_recommended_candidate_ids=1   online_track_ids=T001
#1 box=[40.9, 564.4, 275.2, 696.5] source=fasterrcnn
proposal_score=0.707895   editorial_score=0.222061
```

同一视频的 12.958 秒：`decision=uncertain`、零候选、零在线推荐，`near_black_source_frame=True`，`tracking_lost_ids_since_previous_checkpoint=T001:black_frame`。

## 开发视频调用检查

三段完整视频都由新入口调用，固定每秒及末帧，共 45 点。逐点决策、候选数量和在线推荐编号集合与第 9 天审核后 v4 回放一致；无读取或推理异常。`--until 5` 的纸船结果与完整调用到 5 秒的决策、候选和轨迹 ID 一致。OpenCV MIL 在独立运行间可能使轨迹框有数像素差异，不能把框坐标当作逐字节确定性输出。详情见 `test_report.json`。

| 开发视频 | 检查点 | 最大同时在线推荐 | 零推荐检查点 | 关键核查 |
| --- | ---: | ---: | ---: | --- |
| 纸船 | 14 | 1 | 3 | 5 秒正常推荐 T001；末帧真实黑帧并结束 T001 |
| 羊群 | 12 | 4 | 0 | 6 秒保留四个框；10 秒当前模型选 #2、#3 |
| 紫甘蓝 | 19 | 2 | 2 | 葡萄独立候选可输出，但旧模型在审核点仍不选葡萄 |

运行结果分别在 `runs/paper_boat_full/`、`runs/sheep_full/`、`runs/purple_cabbage_full/`，纸船局部播放检查在 `runs/paper_boat_until_5s/`。这三段已用于开发，以上是入口调用检查，**不是泛化准确率**。

## 人工标签与伪标签候选

`human_label_inventory.csv` 保存原审核清单中的 38 条已审核记录，其中 36 条原本可训练：11 正向候选、16 明确负向候选、3 个 `none`、1 个可训练的 `invalid_candidate` 分支、5 个 `out_of_scope` 分支；另 2 条被排除。各条保留视频、时刻、候选编号、来源与可用状态。第 9 天三段开发视频的新审核观察另有 20 条：其中 11 条为明确认可的绿色推荐框，可在重建对应特征与清单后考虑用于训练；蓝色跟随框认可、过大框和漏检记录不自动转换成编辑正负例。

`pseudo_label_candidates.csv` 列出纸船、羊群连续轨迹及紫甘蓝葡萄新框等可供人工复核的候选。它们来自当前模型和追踪器，本身不是独立真值；羊群 T004 的后续身份还不稳，未选框也不能直接当负例。因此**目前没有足够可靠的伪标签可自动训练第 2 版，本次未训练**。

## 已知限制

- `color_component` 是根据这轮审核视频设计的紫色区域候选规则，尚未在新视频上验证。它的提议分数 0.25 只是模型几何特征的占位值，不是检测置信度。
- 葡萄在紫甘蓝视频中已有独立候选框，但旧编辑模型仍给它极低分并未选中；这项推荐判断问题没有被封装本身修好。
- MIL 可漂移；有轨迹但无可靠当前候选关联时，不输出该轨迹的在线推荐。羊群 10 秒一条细框轨迹的身份仍待核查。
- 训练集只有少量独立视频和明确负例；正式泛化结论需要全新完整视频盲测。
