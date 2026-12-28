# 下一轮视觉教师提示词（新视频使用）

请只读取提供的盲评文件夹、`blind_manifest.json` 和每个案例在 `frames` 中列出的、截至 `observed_until_s` 的图片（最多三张）；不得读取用户判断或审核资料，也不要猜测之后发生的事。

我们的第一版只处理画面中可区分的主体不超过五个的场景。若超过五个，标记 `out_of_scope`，仍可写观察，但不要生成训练标签。注意多个重叠框可能属于同一对象，计数时先去重。

对于范围内的画面，先用一句话描述**当前实际可见**的对象，不要仅凭之前的帧编造当前主体。然后按这个顺序判断：

1. 当前是否有清楚、可持续跟随的具体对象？一次有趣的事件（例如杯子碎裂）不自动等于此刻仍有可跟随对象。若没有，选 `none`，即使当前没有候选框。
2. 若有这样的对象，它是否被至少一个候选框有效圈住？如果没有，选 `invalid_candidate`，说明对象在哪里、框错在哪里。不要把检测失败当成“不值得推荐”。
3. 若有对象且框可用，选 `recommend`，列出一个或多个当前帧编号；同一物体的重复框只保留一个主编号。
4. 看不清对象或框时选 `uncertain`；不要为了填满推荐而猜测。

每个案例输出：`case_id`、`observed_until_s`、`visible_now`、`scope`（in_scope/out_of_scope）、`decision`（recommend/none/invalid_candidate/uncertain/out_of_scope）、`recommend_ids`（可空）、`reason`、`uncertainty`、`review_question`。理由必须来自已提供的画面。请先输出建议，之后再由人审核；你的判断不是真值。
