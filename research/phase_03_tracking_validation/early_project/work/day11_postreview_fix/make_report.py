"""Write a review-focused regression report without treating reviewed clips as blind tests."""
import csv,json,hashlib
from pathlib import Path
ROOT=Path(__file__).resolve().parent
rows=list(csv.DictReader((ROOT/'checkpoint_comparison.csv').open()))
by={(r['video_id'],r['time_s']):r for r in rows}
summary=json.loads((ROOT/'regression_summary.json').read_text())
sea_review=[r for r in rows if r['video_id']=='v04' and 17<=round(float(r['time_s']))<=46]
sea_old=sum(r['old_decision']=='recommend' for r in sea_review)
sea_new=sum(r['new_decision']=='recommend' for r in sea_review)
manifest=json.loads((ROOT/'regression_manifest.json').read_text())
old_full_but_less_visible={u:sum(len([x for x in r['old_active_ids'].split(';') if x])>=5 and len([x for x in r['old_candidate_ids'].split(';') if x])<5 for r in rows if r['video_id']==u) for u in summary}
focus={
 'v01':['0.000','1.001','4.004','6.006','9.993','10.994','17.000','18.001','22.005','26.994'],
 'v02':['0.000','2.000','4.000','7.000','10.000','15.567'],
 'v03':['0.000','3.000','7.000','9.080'],
 'v04':['0.000','9.009','10.010','16.016','24.992','47.014','68.468'],
 'v05':['0.000','3.000','4.000','5.000','6.000','7.000','7.920'],
}
lines=['# 第 11 天人工审核后的修复与回归','',
 '本轮使用已人工审核的五段完整视频做开发回归，**不是新的盲测，也不计算泛化准确率**。原始首遍文件未覆盖；运行前逐个复核了封存索引中的 155 个文件哈希。`reviewed_checkpoints.csv` 仅把审核日志明确提到的点标为 reviewed，其余保留 unreviewed。','',
 '## 固定输入与版本','',
 f'- 原首遍索引 SHA-256：`{manifest["original_hash_index_sha256"]}`。',
 f'- 新推理脚本 SHA-256：`{manifest["fixed_script_sha256"]}`。',
 f'- 原 `editorial_v1.pt` SHA-256：`{manifest["model_sha256"]}`；未训练或更新权重。',
 '- 每段仍按原先每整数秒及末帧检查；候选检测器、冻结特征和编辑模型权重不变。修改限于零候选处理、轨迹状态、关联、在线推荐去重及短时接续。分数未经概率校准。','',
 '| 视频 | 检查点 | 首遍运行错误 | 修复版运行错误 | 首遍有推荐点 | 修复版有推荐点 | 首遍轨迹占满但显示不足5点 | 修复版暂隐点 | 修复版无候选接续点 |',
 '| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |']
for unit,s in summary.items():
 lines.append(f'| {unit} | {s["checkpoints"]} | {s["old_errors"]} | {s["new_errors"]} | {s["old_recommend_points"]} | {s["new_recommend_points"]} | {old_full_but_less_visible[unit]} | {s["new_hidden_points"]} | {s["new_carry_points"]} |')
lines += ['','这些是同一批已审核视频上的输出数量变化，不表示正确率。首遍“轨迹占满但显示不足 5”只表明存在名额阻塞条件，不证明当时一定该启动新推荐。','',
 '## 修复归因','',
 '1. **预览运行 / 零候选：**v05 末帧原文件可读取，原始像素全为 0。首遍 `IndexError` 是推荐分支在零候选时对占位分数执行候选索引；修复版将黑帧直接输出 `none`、零轨迹并保存真实黑帧预览。非黑画面但零候选时输出 `uncertain`，不把检测失败当成 none。',
 '2. **轨迹管理：**过去未匹配的 MIL 轨迹长期标记 active，会占满五个启动名额。修复版仅按当前可见、已匹配或可信短时接续的主体计五个名额；失配轨迹暂存身份、隐藏框，超过短暂窗口再退役。重新关联要求当前位置或上次确认框与候选有几何重叠。',
 '3. **同一主体重复框：**在线推荐会合并高重叠框、包含框以及同一大框内部的局部框，并优先显示较完整的候选框。保留候选 CSV 中的全部原始提议，方便审查去重是否误合并独立主体。',
 '4. **短时漏检：**只有跟踪框仍在画面内、位置变化和尺度可信、颜色与冻结视觉特征足够相似时才显示无候选接续；否则隐藏框，保留短暂内部身份。此条件是运行规则，不是新模型训练。',
 '5. **候选生成：**v03 上方中间第四朵郁金香在 11 个检查点都没有独立候选；本次没有更改候选生成器，这一缺口仍在。v02 2 秒后方两只猫被一个框合并也属候选生成问题。','',
 '## 审核时刻的首遍与修复版','',
 '下表为人工审核提到的代表性时刻。每段的并排图集包含**所有**原定检查点；`checkpoint_comparison.csv` 包含全部 136 行。候选编号随帧独立编号，轨迹 ID 才表示程序尝试维持的身份。','',
 '| 视频 | 时刻 | 人工审核要点 | 首遍决策 / 候选 / 轨迹 | 修复版决策 / 候选 / 轨迹 | 接续 / 异常 |',
 '| --- | ---: | --- | --- | --- | --- |']
for unit,times in focus.items():
 for t in times:
  r=by.get((unit,t))
  if r is None:continue
  note=r['review_note'] if r['review_status']=='reviewed' else '未逐点审核'
  note=note.replace('|','/')
  old=f"{r['old_decision']} / #{r['old_candidate_ids'] or '—'} / {r['old_track_ids'] or '—'}"
  new=f"{r['new_decision']} / #{r['new_candidate_ids'] or '—'} / {r['new_track_ids'] or '—'}"
  extra='; '.join(x for x in [f"carry {r['new_carry_ids']}" if r['new_carry_ids'] else '',
                              f"hide {r['new_hidden_ids']}" if r['new_hidden_ids'] else '',
                              f"old error {r['old_error']}" if r['old_error'] else '',
                              f"new error {r['new_error']}" if r['new_error'] else ''] if x) or '—'
  lines.append(f'| {unit} | {t} | {note} | {old} | {new} | {extra} |')
lines += ['','## 仍未解决与解释边界','',
 f'- **海面视频有明显退步：**人工明确审核为零推荐的 17–46 秒区间，首遍 {sea_old} 个检查点输出推荐，修复版 {sea_new} 个检查点输出推荐。释放失效轨迹名额使原模型能发起更多错误推荐，在线跟踪随后延续它们；这版不能作为海面场景的默认改进。',
 '- 推荐判断仍由原 `editorial_v1.pt` 给出。v01 0 秒、v02 0 秒其他猫、v05 1–4 秒多出的主体等，属于推荐决策或既有轨迹启动问题；本轮没有用审核标签重训。',
 '- v02 4 秒、10 秒及末帧仍明显少于人工认可的独立猫数；v01 10.994 秒的编号也未与审核选择一致。去重与轨迹连续不等于推荐数或框定位都正确。',
 '- v03 第四朵郁金香没有候选；v02 后方双猫合框需要候选生成层改进。推荐器无法从不存在的独立框直接输出第四个主体。',
 '- 轨迹 ID 由程序在线关联，仍可能在遮挡、镜头运动或相邻相似主体间断开或误接；暂隐窗口和局部框合并是规则，可能抑制本应同时显示的相邻主体。逐点图片可用于复核。',
 '- v05 7 秒完全遮挡时不应画漂移框；末帧黑屏是真实视频内容，首遍缺图则是独立的软件异常。','',
 '## 文件','',
 '- `regression_manifest.json`：输入、原首遍索引、原模型和修复代码哈希。',
 '- `regression_v6/v01` 至 `v05`：修复版 `timeline.csv`、`candidates.csv`、逐点预览、运行日志和版本配置。',
 '- `checkpoint_comparison.csv`、`reviewed_checkpoints.csv`：全部检查点对照与审核范围。',
 '- `compare_v01.jpg` 至 `compare_v05.jpg`：原首遍与修复版逐点并排框图。首遍无预览的格子标注软件异常，不伪装成视频黑屏。',
 '- `regression_summary.json`：纯描述性计数。开发试运行目录 `regression/`、`regression_final/`、`regression_release/` 仅供调试，不作为交付版本。','']
(ROOT/'REPORT.md').write_text('\n'.join(lines),encoding='utf-8')
print(ROOT/'REPORT.md')
