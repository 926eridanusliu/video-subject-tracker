"""Describe the reviewed-video regression and the causal origin of v04 failures."""
import csv,hashlib,json
from pathlib import Path
HERE=Path(__file__).resolve().parent
PARENT=HERE.parent
rows=list(csv.DictReader((HERE/'checkpoint_comparison.csv').open()))
summary=json.loads((HERE/'comparison_summary.json').read_text())
version=json.loads((HERE/'version_manifest.json').read_text())
origin=list(csv.DictReader((HERE/'v04_false_track_origins.csv').open()))
wrong_points=len({r['time_s'] for r in origin})
new_starts=sum(r['is_new_track_this_checkpoint']=='True' for r in origin)
continuations=sum(r['mode']=='online_continuation' for r in origin)
model_current=sum(r['current_model_selected_this_candidate']=='True' for r in origin)
keys={v:{r['time_s']:r for r in rows if r['video_id']==v} for v in ('v01','v02','v03','v04','v05')}
lines=['# 第 11 天第二轮修复：推荐启动与显示','',
 '这五段视频均已参与人工审核，本轮仅用于开发回归，**不是新盲测，也不报告泛化准确率**。第 11 天首遍结果及上一轮 `regression_v6/` 保持原样。完整视频仍按原定每整数秒与末帧检查。','',
 '## 先定位 v04 错误来源','',
 f'- 上一轮 v04 人工判为零推荐的 17–46 秒共有 {wrong_points} 个检查点输出推荐。逐轨迹展开后有 {len(origin)} 次可见轨迹记录：{new_starts} 次是该区间内新轨迹首次显示，{continuations} 次是已建立轨迹的延续。',
 f'- 这些可见记录中，{model_current} 次对应当前帧模型也选中的候选；其余 {len(origin)-model_current} 次仅由在线轨迹保持。因此根因主要是**模型在背景与远处主体上不断发起推荐**，轨迹管理把错误延长，并非单纯跟踪框漂移。',
 '- 16.016 秒先启动 T005/T006；16.984 秒起，T006 及新 T007 开始跨入不应推荐区间。21.989 秒又启动 T008/T009，27.995 秒启动 T010，34.001 秒启动 T011。逐条依据见 `v04_false_track_origins.csv`。','',
 '## 通用修改','',
 '当一个有候选的画面连续至少两个检查点没有可见推荐时，后续模型首次转为推荐，先启动分数最高的一个主体。之后额外启动主体，必须被连续选中，并相对自身首次候选面积增长至少 1.5 倍、相对**已入选轨迹的历史最大面积**达到 0.25 倍。面积是相对历史比例，**没有固定物体面积下限**。普通启动模式仍允许零个至五个独立主体；已入选轨迹的持续显示不受新启动门槛约束，短时遮挡可暂存身份而不显示框。',
 '同一轨迹附近的局部候选使用稳定的选框规则；高重叠时保留更完整框，低重叠但明显更适合的局部替代框按编辑分数选择。OpenCV 随机种子固定为 19。零候选黑帧处理沿用上一轮修复。全部规则只用当前及过去的候选、轨迹与模型输出，不读取审核框、视频名或未来帧。`editorial_v1.pt` 未重训。','',
 '## 五段完整视频回归','',
 '| 视频 | 检查点 | 上一轮有推荐点 | 本轮有推荐点 | 上一轮异常 | 本轮异常 | 主要结论 |',
 '| --- | ---: | ---: | ---: | ---: | ---: | --- |']
notes={
 'v01':'主要轨迹继续保持；定点核对 10.994 秒应为 #1。',
 'v02':'核对独立猫、重复框与暂隐；原有少推荐仍未解决。',
 'v03':'三朵已有框继续推荐；第四朵无独立候选。',
 'v04':'长时间误推荐被谨慎启动拦下；主船 10–16 秒保持。',
 'v05':'核对 6 秒 #2 与 T001、7 秒遮挡、7.920 秒黑末帧。',
}
for v in ('v01','v02','v03','v04','v05'):
 s=summary[v];lines.append(f'| {v} | {s["checkpoints"]} | {s["v6_recommend_points"]} | {s["v2_recommend_points"]} | {s["v6_errors"]} | {s["v2_errors"]} | {notes[v]} |')
lines += ['','这些计数只描述同一批已审核视频的输出变化。逐点候选编号、轨迹 ID、拒绝的新启动及决策原因见 `checkpoint_comparison.csv`；五张 `compare_vXX.jpg` 包含每个固定检查点的前后框图。','',
 '### v04 人工审核时段','',
 '| 时段 | 检查点 | 上一轮有推荐点 | 本轮有推荐点 | 人工要求 |',
 '| --- | ---: | ---: | ---: | --- |']
for name,label,should in [('0_9','0–9 秒','零推荐'),('10_16','10–16 秒','只推荐突出船'),('17_46','17–46 秒','零推荐'),('47_48','47–48 秒','零推荐')]:
 s=summary['v04']['segment_'+name]
 lines.append(f'| {label} | {s["checkpoints"]} | {s["v6_recommend_points"]} | {s["v2_recommend_points"]} | {should} |')
lines += ['','零推荐时段的“有推荐点”即错误推荐点；10–16 秒须结合下一句检查主体。该段本轮每点只显示 #1、同一条 T001。17–46 秒模型仍提出新候选，但 `startup_rejected_candidate_ids` 记录了被拦下的候选，没有可见新轨迹。','',
 '## 关键点与未解决问题','']
for v,ts in {'v01':['1.001','10.994','17.000','18.001'], 'v02':['0.000','4.000','7.000','10.000','15.567'], 'v03':['0.000','9.080'], 'v05':['0.000','4.000','5.000','6.000','7.000','7.920']}.items():
 for t in ts:
  r=keys[v][t]
  lines.append(f'- {v} {t}s：上一轮 `{r["v6_decision"]}` #{r["v6_candidate_ids"] or "—"} / {r["v6_track_ids"] or "—"}；本轮 `{r["v2_decision"]}` #{r["v2_candidate_ids"] or "—"} / {r["v2_track_ids"] or "—"}。')
lines += ['','- v02 的独立猫推荐仍不足；v03 第四朵郁金香没有候选框。这属于尚未解决的推荐启动与候选生成问题。',
 '- 谨慎模式对长期弃选背景更保守，可能压掉后来同时进入画面的多个合适主体；目前在同一视频内不会自动识别剪辑切换。该风险需要新的完整视频盲测，而不能用这五段回归计数证明泛化。',
 '- v05 黑末帧可读取且原像素全黑；本轮仍输出 `none`、无可见轨迹、无异常。7 秒完全遮挡时隐藏跟随框，内部身份可暂存。', '',
 '## 版本与文件','',
 f'- 原模型 SHA-256：`{version["model_sha256"]}`；上一轮脚本：`{version["prior_script_sha256"]}`；本轮脚本：`{version["new_script_sha256"]}`。详细输入哈希见 `version_manifest.json`。',
 '- `recommend_video_startup_v2.py` 和 `README.md`：新入口与规则。',
 '- `regression_v4/v01` 至 `v05`：本轮时间线、候选表、日志、版本配置和逐点预览。',
 '- `checkpoint_comparison.csv`、`comparison_summary.json`、`v04_false_track_origins.csv`：逐点与归因表。',
 '- `compare_v01.jpg` 至 `compare_v05.jpg`：全部固定检查点的并排框图。','']
(HERE/'REPORT.md').write_text('\n'.join(lines),encoding='utf-8')
print(HERE/'REPORT.md')
