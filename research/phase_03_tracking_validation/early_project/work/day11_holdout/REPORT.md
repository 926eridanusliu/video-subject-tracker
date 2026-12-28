# 第 11 天：五段完整视频首次盲测（待人工审核）

五段视频各作为一个完整测试单位。运行前冻结的输入文件哈希、模型与依赖脚本哈希、推理规则和每整数秒加末帧的检查点见 `pre_run_manifest.json`。原始模型输出先写入 `raw_runs/` 并在 `first_pass_artifact_hashes.json` 封存哈希；之后才生成检测分数基线、图集与本报告。本轮没有训练、修改权重或规则，也没有读取人工预期答案。以下只描述输出，**不计算准确率**。

## 输入与固定检查点

| 测试单位 | 文件名 | 时长 | FPS | 检查点 | SHA-256 |
| --- | --- | ---: | ---: | ---: | --- |
| v01 | `13155353_2160_3840_60fps.mp4` | 27.027s | 59.94006 | 29 | `77fa321ba64449402cdd1851c53bc2f8ba9b3314a74e63c53b0fc6e81ab7f077` |
| v02 | `14477316_2160_3840_30fps.mp4` | 15.600s | 30.00000 | 17 | `bb417142769da594b7835c93f64a9ad24f8c1fbd6d65edeff8b69b1e9a3c19f7` |
| v03 | `15726488_1920_1080_25fps.mp4` | 9.120s | 25.00000 | 11 | `1522d4efde715c6f967cb3a68d3e59140aa036c6f11dc10814e8fd522d9917b5` |
| v04 | `18971970-uhd_3840_2160_30fps.mp4` | 68.502s | 29.97003 | 70 | `56dc0b7120f9274a131eee3b1bfedecea962bb3d156ef3a6688648c43a7c4b5e` |
| v05 | `2867912-uhd_3840_2160_25fps.mp4` | 7.960s | 25.00000 | 9 | `a212a803a611fd82723e15af73afd2f02609dc66ebaf3cee777503d79d850076` |

检查点依实际帧率落在最接近整数秒的帧；例如 59.94 fps 视频会显示 1.001s。每段均另含最后一帧。

## 原模型与在线追踪输出

| 单位 | 首次在线推荐 | 最多同时推荐 | 零推荐检查点时段 | 可观察的轨迹持续与变化 | 运行异常 | 图集 |
| --- | ---: | ---: | --- | --- | --- | --- |
| v01 | 1.001 | 5 | 0.000–0.000s；17.000–17.000s | 5 个轨迹 ID；5 个间断后再出现；4 次整组 ID 更换 | 无 | [图集](contact_v01.jpg) |
| v02 | 0.000 | 4 | 无 | 4 个轨迹 ID；2 个间断后再出现；0 次整组 ID 更换 | 无 | [图集](contact_v02.jpg) |
| v03 | 0.000 | 3 | 无 | 3 个轨迹 ID；0 个间断后再出现；0 次整组 ID 更换 | 无 | [图集](contact_v03.jpg) |
| v04 | 10.010 | 3 | 0.000–9.009s；16.984–23.991s；25.993–46.013s；49.016–68.468s | 5 个轨迹 ID；2 个间断后再出现；1 次整组 ID 更换 | 无 | [图集](contact_v04.jpg) |
| v05 | 0.000 | 5 | 7.000–7.920s | 5 个轨迹 ID；1 个间断后再出现；0 次整组 ID 更换 | 1 项 | [图集](contact_v05.jpg) |

轨迹 ID 变化或候选编号重排只说明程序关联发生变化，无法在没有人工真值时断言主体是否真的切换。`trajectory_diagnostics.json` 逐条列出在线推荐的连续时间段、间断再出现和整组 ID 更换。它还记录同一时刻推荐框 IoU ≥ 0.5 的情况：v01 有 1 点，v05 有 1 点；这提示可能重叠，不能直接判定重复主体。`summary.json` 另列跟随丢失事件和运行异常。v05 的末帧 7.920s 可读取，但推理报 `IndexError: list index out of range`；原始 CSV 保留错误行且没有预览，图集该格明确标为无预览，不把它当作视频黑屏。

## 固定规则基线

基线在模型运行前写入 `baseline_rule.json`：对**同一检查点的同一批候选**按 `proposal_score_uncalibrated` 降序排列，相同分数按候选编号升序；贪心排除与已选框 IoU ≥ 0.8 的框，最多取 5 个。无候选时输出 `none`。它不使用编辑模型或历史轨迹，因此只作候选分数对照。`color_component` 的 0.25 是实验规则的特征占位值，不是检测概率。

| 单位 | 基线首次推荐 | 基线最多同时选框 | 基线文件 |
| --- | ---: | ---: | --- |
| v01 | 0.000 | 5 | [时间线](baseline_runs/v01/timeline.csv) · [候选](baseline_runs/v01/candidates.csv) |
| v02 | 0.000 | 5 | [时间线](baseline_runs/v02/timeline.csv) · [候选](baseline_runs/v02/candidates.csv) |
| v03 | 0.000 | 3 | [时间线](baseline_runs/v03/timeline.csv) · [候选](baseline_runs/v03/candidates.csv) |
| v04 | 0.000 | 5 | [时间线](baseline_runs/v04/timeline.csv) · [候选](baseline_runs/v04/candidates.csv) |
| v05 | 0.000 | 5 | [时间线](baseline_runs/v05/timeline.csv) · [候选](baseline_runs/v05/candidates.csv) |

## 文件与审核顺序

- `raw_runs/v01` 至 `raw_runs/v05`：各自的原始 `timeline.csv`、`candidates.csv`、`run.log`、`version_config.json` 和逐点 `previews/`。
- `first_pass_artifact_hashes.json`：在任何汇总前封存的原始文件哈希；`postprocess_integrity.json` 记录复核。
- `contact_v01.jpg` 至 `contact_v05.jpg`：按全部固定检查点顺序排列的五张图集，未挑选有利时刻。
- `baseline_runs/`：预先固定规则的独立输出；`summary.json` 与 `trajectory_diagnostics.json`：机器可读汇总。
- `day11_holdout_review.zip`：上述材料的审核包，不含原视频，以便另一窗口先审预测。

**人工审核前请勿根据本轮画面调整参数或解释准确率。**
