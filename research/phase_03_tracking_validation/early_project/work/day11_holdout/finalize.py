"""Create a human-review report and ZIP after raw and baseline outputs exist."""
from __future__ import annotations

import csv
import hashlib
import json
import zipfile
from pathlib import Path

HERE = Path(__file__).resolve().parent


def sha256(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(4 * 1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def periods(items):
    if not items:
        return "无"
    return "；".join(f"{p['from_s']}–{p['through_s']}s" for p in items)


def main():
    manifest = json.loads((HERE / "pre_run_manifest.json").read_text())
    seal = json.loads((HERE / "first_pass_artifact_hashes.json").read_text())
    summary = json.loads((HERE / "summary.json").read_text())
    trajectories = json.loads((HERE / "trajectory_diagnostics.json").read_text())
    integrity = json.loads((HERE / "postprocess_integrity.json").read_text())
    assert integrity["raw_first_pass_files_match_seal"]
    assert len(manifest["videos"]) == len(summary["videos"]) == 5
    assert len(seal["units"]) == 5
    for unit in seal["units"]:
        for relative, expected in unit["files"].items():
            if sha256(HERE / relative) != expected:
                raise RuntimeError(f"Raw file differs from sealed hash: {relative}")
    lines = [
        "# 第 11 天：五段完整视频首次盲测（待人工审核）", "",
        "五段视频各作为一个完整测试单位。运行前冻结的输入文件哈希、模型与依赖脚本哈希、推理规则和每整数秒加末帧的检查点见 `pre_run_manifest.json`。"
        "原始模型输出先写入 `raw_runs/` 并在 `first_pass_artifact_hashes.json` 封存哈希；之后才生成检测分数基线、图集与本报告。"
        "本轮没有训练、修改权重或规则，也没有读取人工预期答案。以下只描述输出，**不计算准确率**。", "",
        "## 输入与固定检查点", "",
        "| 测试单位 | 文件名 | 时长 | FPS | 检查点 | SHA-256 |", "| --- | --- | ---: | ---: | ---: | --- |",
    ]
    for v in manifest["videos"]:
        lines.append(f"| {v['unit_id']} | `{v['filename']}` | {v['duration_s']:.3f}s | {v['fps']:.5f} | {len(v['checkpoint_frame_indices'])} | `{v['sha256']}` |")
    lines += ["", "检查点依实际帧率落在最接近整数秒的帧；例如 59.94 fps 视频会显示 1.001s。每段均另含最后一帧。", "",
              "## 原模型与在线追踪输出", "",
              "| 单位 | 首次在线推荐 | 最多同时推荐 | 零推荐检查点时段 | 可观察的轨迹持续与变化 | 运行异常 | 图集 |",
              "| --- | ---: | ---: | --- | --- | --- | --- |"]
    for v in summary["videos"]:
        trace = trajectories[v["unit_id"]]
        track_text = (f"{len(trace['recommended_track_intervals'])} 个轨迹 ID；"
                      f"{len(trace['track_reappearances_after_gap'])} 个间断后再出现；"
                      f"{len(trace['complete_online_track_set_turnover'])} 次整组 ID 更换")
        errors = f"{len(v['runtime_errors'])} 项" if v["runtime_errors"] else "无"
        first = v["first_online_recommend_s"] if v["first_online_recommend_s"] is not None else "无"
        lines.append(f"| {v['unit_id']} | {first} | {v['max_simultaneous_online_recommendations']} | {periods(v['zero_recommendation_periods'])} | {track_text} | {errors} | [图集]({v['contact_sheet']}) |")
    lines += ["", "轨迹 ID 变化或候选编号重排只说明程序关联发生变化，无法在没有人工真值时断言主体是否真的切换。"
              "`trajectory_diagnostics.json` 逐条列出在线推荐的连续时间段、间断再出现和整组 ID 更换。"
              "它还记录同一时刻推荐框 IoU ≥ 0.5 的情况：v01 有 1 点，v05 有 1 点；这提示可能重叠，不能直接判定重复主体。"
              "`summary.json` 另列跟随丢失事件和运行异常。v05 的末帧 7.920s 可读取，但推理报 `IndexError: list index out of range`；"
              "原始 CSV 保留错误行且没有预览，图集该格明确标为无预览，不把它当作视频黑屏。", "",
              "## 固定规则基线", "",
              "基线在模型运行前写入 `baseline_rule.json`：对**同一检查点的同一批候选**按 `proposal_score_uncalibrated` 降序排列，"
              "相同分数按候选编号升序；贪心排除与已选框 IoU ≥ 0.8 的框，最多取 5 个。无候选时输出 `none`。"
              "它不使用编辑模型或历史轨迹，因此只作候选分数对照。`color_component` 的 0.25 是实验规则的特征占位值，不是检测概率。", "",
              "| 单位 | 基线首次推荐 | 基线最多同时选框 | 基线文件 |", "| --- | ---: | ---: | --- |"]
    for v in summary["videos"]:
        first = v["baseline_first_recommend_s"] if v["baseline_first_recommend_s"] is not None else "无"
        lines.append(f"| {v['unit_id']} | {first} | {v['baseline_max_simultaneous']} | [时间线](baseline_runs/{v['unit_id']}/timeline.csv) · [候选](baseline_runs/{v['unit_id']}/candidates.csv) |")
    lines += ["", "## 文件与审核顺序", "",
              "- `raw_runs/v01` 至 `raw_runs/v05`：各自的原始 `timeline.csv`、`candidates.csv`、`run.log`、`version_config.json` 和逐点 `previews/`。",
              "- `first_pass_artifact_hashes.json`：在任何汇总前封存的原始文件哈希；`postprocess_integrity.json` 记录复核。",
              "- `contact_v01.jpg` 至 `contact_v05.jpg`：按全部固定检查点顺序排列的五张图集，未挑选有利时刻。",
              "- `baseline_runs/`：预先固定规则的独立输出；`summary.json` 与 `trajectory_diagnostics.json`：机器可读汇总。",
              "- `day11_holdout_review.zip`：上述材料的审核包，不含原视频，以便另一窗口先审预测。",
              "", "**人工审核前请勿根据本轮画面调整参数或解释准确率。**", ""]
    report = HERE / "REPORT.md"
    with report.open("x", encoding="utf-8") as stream:
        stream.write("\n".join(lines))
    archive = HERE / "day11_holdout_review.zip"
    if archive.exists():
        raise FileExistsError(archive)
    inputs = sorted(p for p in HERE.rglob("*") if p.is_file() and p != archive and p.name != "day11_holdout_review.zip.sha256")
    with zipfile.ZipFile(archive, "x", compression=zipfile.ZIP_DEFLATED, compresslevel=6) as target:
        for path in inputs:
            target.write(path, path.relative_to(HERE))
    (HERE / "day11_holdout_review.zip.sha256").write_text(sha256(archive) + "  " + archive.name + "\n")
    print(f"REPORT {report}")
    print(f"ZIP {archive} bytes={archive.stat().st_size} sha256={sha256(archive)} files={len(inputs)}")


if __name__ == "__main__":
    main()
