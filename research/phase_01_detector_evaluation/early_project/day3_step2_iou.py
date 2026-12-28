"""第 3 天第 2 步：用两张相邻视频帧中的人物框计算 IoU。"""


# 来自前一步实际输出，顺序：[左, 上, 右, 下]。
box_0 = [726.3, 219.1, 980.7, 709.8]
box_6 = [714.9, 230.3, 995.8, 706.4]


def box_area(box):
    x1, y1, x2, y2 = box
    return max(0.0, x2 - x1) * max(0.0, y2 - y1)


def calculate_iou(a, b):
    # 交集框：左边取两框更靠右的边，上边取更靠下的边；
    # 右边取更靠左的边，下边取更靠上的边。
    left = max(a[0], b[0])
    top = max(a[1], b[1])
    right = min(a[2], b[2])
    bottom = min(a[3], b[3])

    intersection = [left, top, right, bottom]
    intersection_area = box_area(intersection)
    area_a = box_area(a)
    area_b = box_area(b)
    union_area = area_a + area_b - intersection_area
    iou = intersection_area / union_area if union_area > 0 else 0.0
    return intersection, intersection_area, area_a, area_b, union_area, iou


intersection, overlap, area_0, area_6, union, iou = calculate_iou(box_0, box_6)
print(f"第 0 帧框：{box_0}")
print(f"第 6 帧框：{box_6}")
print(f"重叠区域：{intersection}")
print(f"第 0 帧面积：{area_0:.2f}，第 6 帧面积：{area_6:.2f}")
print(f"重叠面积：{overlap:.2f}，合并面积：{union:.2f}")
print(f"IoU = 重叠面积 / 合并面积 = {iou:.3f}")

# 用一个很远的框作对照：没有重叠时，交集宽度会被 max(0, ...) 变为 0。
far_box = [100.0, 100.0, 200.0, 200.0]
print(f"对照：第 0 帧框与远处框的 IoU = {calculate_iou(box_0, far_box)[-1]:.3f}")
