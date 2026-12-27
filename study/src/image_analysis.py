#HIDASのマーカーを検出し、重心・角度等を描画（入力：画像　出力：画像）

import argparse
import math
from pathlib import Path

import cv2
import numpy as np


# =========================
MAX_CENTER_DISTANCE = 5  # 同心円の組み合わせ・重複判定に使う中心間距離の閾値[px]
RADIUS_RATIO_MIN = 0.2  # 小さい円／大きい円の半径比の下限
RADIUS_RATIO_MAX = 0.8  # 小さい円／大きい円の半径比の上限
MIN_AREA = 18  # 円候補として採用する輪郭の最小面積[px²]

RANSAC_TRIALS = 256
RANSAC_MIN_INLIERS = 8  # 楕円の採用に必要な候補数
RANSAC_RADIUS_FACTOR = 3  # 変形を許容する距離（マーカー外半径の中央値の倍数）

#色のHSV範囲
lower_red1 = np.array([0,   80,   0])
upper_red1 = np.array([20,   255, 255])

lower_red2 = np.array([170, 80,   0])
upper_red2 = np.array([180, 255, 255])

lower_green = np.array([40,  30,   0])
upper_green = np.array([90, 255, 255])


BOTTOM_ANGLE_DEG = -90.0  # 真下位置として扱う角度[deg]


def find_circles(mask, MIN_AREA):
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    circles = []

    for cnt in contours:
        area = cv2.contourArea(cnt)
        if area < MIN_AREA:
            continue

        (x, y), r = cv2.minEnclosingCircle(cnt)
        circles.append(((int(x), int(y)), r, area))

    return circles


def get_color_name(hsv_pixel):
    h, s, v = hsv_pixel

    if s < 50 or v < 50:
        return "unknown"

    if (lower_red1[0] <= h <= upper_red1[0]) or (lower_red2[0] <= h <= upper_red2[0]):
        return "red"

    if lower_green[0] <= h <= upper_green[0]:
        return "green"

    return "unknown"


def majority_color(colors):
    red = colors.count("red")
    green = colors.count("green")

    if red > green:
        return "red"
    elif green > red:
        return "green"

    return "unknown"


def sample_color_at_radius(hsv, center, radius):
    cx, cy = center
    height, width = hsv.shape[:2]
    angles = [0, 45, 90, 135, 180, 225, 270, 315]
    colors = []

    for deg in angles:
        rad = math.radians(deg)
        x = int(cx + math.cos(rad) * radius)
        y = int(cy + math.sin(rad) * radius)

        if 0 <= x < width and 0 <= y < height:
            colors.append(get_color_name(hsv[y, x]))

    return majority_color(colors)


def judge_marker_type(hsv, center, outer_radius):
    inner_color = sample_color_at_radius(hsv, center, outer_radius * 0.18)
    middle_color = sample_color_at_radius(hsv, center, outer_radius * 0.48)
    outer_color = sample_color_at_radius(hsv, center, outer_radius * 0.78)

    if inner_color == "green" and middle_color == "red" and outer_color == "green":
        marker_type = 9
    elif inner_color == "green" and outer_color == "red":
        marker_type = 1
    elif inner_color == "red" and outer_color == "green":
        marker_type = 0
    else:
        marker_type = -1

    return marker_type, inner_color, middle_color, outer_color


def correct_id1_id9_by_red_area(markers):
    id1_candidates = [m for m in markers if m["type"] == 1]

    if len(id1_candidates) == 2:
        m1, m2 = id1_candidates

        if m1["red_area"] >= m2["red_area"]:
            m1["type"] = 1
            m2["type"] = 9
        else:
            m1["type"] = 9
            m2["type"] = 1

    return markers


def angle_from_center(point, hid_center):
    x, y = point
    cx, cy = hid_center
    return math.atan2(-(y - cy), x - cx)


def assign_ids_initial(markers):
    if len(markers) == 0:
        return markers, None

    hid_cx = sum(m["center"][0] for m in markers) / len(markers)
    hid_cy = sum(m["center"][1] for m in markers) / len(markers)
    hid_center = (hid_cx, hid_cy)

    for m in markers:
        m["angle"] = angle_from_center(m["center"], hid_center)
        m["angle_deg"] = math.degrees(m["angle"])

    markers_sorted = sorted(markers, key=lambda m: m["angle"])

    base_index = None
    base_id = None

    for i, m in enumerate(markers_sorted):
        if m["type"] == 1:
            base_index = i
            base_id = 1
            break

    if base_index is None:
        for i, m in enumerate(markers_sorted):
            if m["type"] == 9:
                base_index = i
                base_id = 9
                break

    if base_index is None:
        for m in markers_sorted:
            m["assigned_id"] = -1
        return markers_sorted, hid_center

    n = len(markers_sorted)

    for i, m in enumerate(markers_sorted):
        offset = (base_index - i) % n
        assigned_id = ((base_id - 1 + offset) % 16) + 1

        if m["type"] == 1:
            assigned_id = 1
        elif m["type"] == 9:
            assigned_id = 9

        m["assigned_id"] = assigned_id

    return markers_sorted, hid_center


def calculate_overall_circularity(markers):
    valid_markers = [m for m in markers if m["assigned_id"] != -1]

    if len(valid_markers) < 3:
        return None

    points = np.array(
        [m["center"] for m in sorted(valid_markers, key=lambda item: item["angle"])],
        dtype=np.float32
    )

    area = cv2.contourArea(points)
    perimeter = cv2.arcLength(points, True)

    if perimeter == 0:
        return None

    return 4 * math.pi * area / (perimeter ** 2)


def get_bottom_continuous_position(markers):
    """
    画像左方向への移動を正方向として、真下位置を連続値で求める。

    positionの範囲:
        0.0～1.0   : ID1 → ID2
        1.0～2.0   : ID2 → ID3
        ...
        15.0～16.0 : ID16 → ID1

    fraction=0.0は区間始点側、1.0は区間終点側。
    """
    marker_by_id = {
        m["assigned_id"]: m
        for m in markers
        if m["assigned_id"] != -1
    }

    for interval_index in range(16):
        start_id = interval_index + 1
        end_id = (start_id % 16) + 1

        if start_id not in marker_by_id or end_id not in marker_by_id:
            continue

        start_marker = marker_by_id[start_id]
        end_marker = marker_by_id[end_id]
        start_angle = start_marker["angle_deg"]
        end_angle = end_marker["angle_deg"]

        interval_angle = (start_angle - end_angle) % 360.0
        bottom_from_start = (start_angle - BOTTOM_ANGLE_DEG) % 360.0

        # 通常は約22.5deg。変形を考慮して90degまで許容する。
        if interval_angle <= 0.0 or interval_angle > 90.0:
            continue

        if bottom_from_start <= interval_angle:
            fraction = bottom_from_start / interval_angle
            return {
                "interval_index": interval_index,
                "fraction": fraction,
                "position": interval_index + fraction,
                "start_id": start_id,
                "end_id": end_id,
                "start_marker": start_marker,
                "end_marker": end_marker,
            }

    return None


def draw_neighbor_distances(image, markers, *, labels_only=False):
    if len(markers) < 2:
        return image

    markers_sorted = sorted(markers, key=lambda m: m["angle"])
    n = len(markers_sorted)

    height, width = image.shape[:2]
    font = cv2.FONT_HERSHEY_SIMPLEX
    for i in range(n if n > 2 else 1):
        m1 = markers_sorted[i]
        m2 = markers_sorted[(i + 1) % n]

        x1, y1 = m1["center"]
        x2, y2 = m2["center"]

        if not labels_only:
            cv2.line(image, (x1, y1), (x2, y2), (255, 255, 0), 1)
            continue

        dx, dy = x2 - x1, y2 - y1
        distance = math.hypot(dx, dy)
        if distance == 0:
            continue

        # 角度昇順のため、画像座標では (−dy, dx) が辺の外向き法線。
        label = f"{distance:.1f}px"
        (w, h), baseline = cv2.getTextSize(label, font, 0.5, 1)
        offset = 55 + max(0, 80 - distance)
        x = round((x1 + x2 - w) / 2 - offset * dy / distance)
        y = round((y1 + y2 + h) / 2 + offset * dx / distance)
        origin = (max(2, min(x, width - w - 2)), max(h + 2, min(y, height - baseline - 2)))
        cv2.putText(image, label, origin, font, 0.5, (0, 0, 0), 3, cv2.LINE_AA)
        cv2.putText(image, label, origin, font, 0.5, (255, 255, 0), 1, cv2.LINE_AA)

    return image


def draw_circularity_label(image, circularity):
    if circularity is None:
        return image

    _, width = image.shape[:2]
    x = max(10, width - 185)
    y = 30

    cv2.putText(
        image,
        f"Circularity: {circularity:.3f}",
        (x, y),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.55,
        (255, 255, 255),
        2
    )

    return image


def draw_bottom_reference(image, markers, hid_center):
    if hid_center is None:
        return image

    hx, hy = int(hid_center[0]), int(hid_center[1])
    h, _ = image.shape[:2]

    # HIDAS中心から画像下方向へ真下基準線を描画
    cv2.line(image, (hx, hy), (hx, h - 1), (0, 0, 255), 3)

    bottom_info = get_bottom_continuous_position(markers)
    if bottom_info is None:
        return image

    start_marker = bottom_info["start_marker"]
    end_marker = bottom_info["end_marker"]
    fraction = bottom_info["fraction"]

    for marker in (start_marker, end_marker):
        x, y = marker["center"]
        cv2.circle(image, (x, y), 12, (0, 255, 255), 3)
        cv2.line(image, (hx, hy), (x, y), (0, 255, 0), 2)

    cv2.line(
        image,
        start_marker["center"],
        end_marker["center"],
        (255, 0, 255),
        2
    )

    cv2.putText(
        image,
        f"BOTTOM: ID{bottom_info['start_id']}-ID{bottom_info['end_id']}  {fraction * 100.0:.1f}%",
        (20, 35),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.65,
        (0, 255, 255),
        2
    )

    return image


def filter_ransac_candidates(candidates):
    """楕円から離れた背景候補を除く。推定できない場合は元の候補を返す。"""
    count = len(candidates)
    if count < RANSAC_MIN_INLIERS:
        print(f"RANSAC: 候補が{count}個のため、絞り込みを省略します。")
        return candidates

    points = np.float32([c["center"] for c in candidates])
    tolerance = RANSAC_RADIUS_FACTOR * np.median([c["outer_radius"] for c in candidates])

    def evaluate(sample):
        try:
            center, diameters, angle = cv2.fitEllipseDirect(sample)
        except cv2.error:
            return None
        axes = np.asarray(diameters) / 2
        if not np.isfinite([*center, *axes, angle]).all() or axes.min() <= tolerance:
            return None

        # 楕円の軸に合わせて座標を回転し、中心から各点の方向に輪郭までの距離を測る。
        theta = math.radians(angle)
        cos, sin = math.cos(theta), math.sin(theta)
        dx, dy = (points - center).T
        nx = (cos * dx + sin * dy) / axes[0]
        ny = (-sin * dx + cos * dy) / axes[1]
        radius = np.hypot(nx, ny)
        distance = np.hypot(dx, dy)
        boundary = np.divide(distance, radius, out=np.full_like(radius, axes.min()), where=radius > 0)
        errors = np.abs(distance - boundary)
        mask = errors <= tolerance
        support = int(mask.sum())
        if support < RANSAC_MIN_INLIERS:
            return None

        # 片側の点だけで作った楕円を除く。同数なら平均誤差が小さい方を選ぶ。
        angles = np.sort(np.arctan2(ny[mask], nx[mask]))
        if np.diff(angles, append=angles[0] + math.tau).max() >= math.pi:
            return None
        return (support, -errors[mask].mean()), mask

    rng = np.random.default_rng(0)
    best = None
    for _ in range(RANSAC_TRIALS):
        model = evaluate(points[rng.choice(count, 5, replace=False)])
        if model is not None and (best is None or model[0] > best[0]):
            best = model
            if best[0][0] == count:
                break

    if best is None:
        print(f"RANSAC: 楕円を推定できないため、全{count}候補を残します。")
        return candidates

    refined = evaluate(points[best[1]])
    if refined is not None and refined[0] > best[0]:
        best = refined
    kept = [c for c, keep in zip(candidates, best[1]) if keep]
    print(f"RANSAC: {count}候補 → {len(kept)}個（許容距離 {tolerance:.1f}px）")
    return kept


def process_image(image):
    """BGR画像に直接描画し、処理画像と検出マーカーを返す。"""
    hsv = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)

    red1 = cv2.inRange(hsv, lower_red1, upper_red1)
    red2 = cv2.inRange(hsv, lower_red2, upper_red2)
    red_mask = cv2.bitwise_or(red1, red2)

    green_mask = cv2.inRange(hsv, lower_green, upper_green)

    red_circles = find_circles(red_mask, MIN_AREA)
    green_circles = find_circles(green_mask, MIN_AREA)

    candidates = []

    for center_r, r_r, area_r in red_circles:
        for center_g, r_g, area_g in green_circles:
            dist = np.linalg.norm(np.array(center_r) - np.array(center_g))

            small_r = min(r_r, r_g)
            large_r = max(r_r, r_g)
            ratio = small_r / large_r

            if dist < MAX_CENTER_DISTANCE and RADIUS_RATIO_MIN < ratio < RADIUS_RATIO_MAX:
                cx = int((center_r[0] + center_g[0]) / 2)
                cy = int((center_r[1] + center_g[1]) / 2)

                candidates.append({
                    "center": (cx, cy),
                    "outer_radius": large_r,
                    "red": (center_r, r_r),
                    "green": (center_g, r_g),
                    "red_area": area_r,
                    "green_area": area_g
                })

    final_candidates = []

    for cand in sorted(candidates, key=lambda c: c["outer_radius"], reverse=True):
        keep = True

        for saved in final_candidates:
            d = np.linalg.norm(np.array(cand["center"]) - np.array(saved["center"]))
            if d < MAX_CENTER_DISTANCE:
                keep = False
                break

        if keep:
            final_candidates.append(cand)

    markers = []

    for cand in filter_ransac_candidates(final_candidates):
        center = cand["center"]
        outer_radius = cand["outer_radius"]

        marker_type, inner_color, middle_color, outer_color = judge_marker_type(
            hsv, center, outer_radius
        )

        markers.append({
            "center": center,
            "outer_radius": outer_radius,
            "red": cand["red"],
            "green": cand["green"],
            "red_area": cand["red_area"],
            "green_area": cand["green_area"],
            "type": marker_type,
            "inner_color": inner_color,
            "middle_color": middle_color,
            "outer_color": outer_color,
            "assigned_id": -1,
            "angle": 0,
            "angle_deg": 0
        })

    markers = correct_id1_id9_by_red_area(markers)

    # まず、そのフレーム単体でIDを付与する
    markers, hid_center = assign_ids_initial(markers)
    circularity = calculate_overall_circularity(markers)

    image = draw_neighbor_distances(image, markers)
    image = draw_circularity_label(image, circularity)

    if hid_center is not None:
        hx, hy = int(hid_center[0]), int(hid_center[1])

        cv2.circle(image, (hx, hy), 7, (0, 255, 255), -1)
        cv2.circle(image, (hx, hy), 12, (0, 255, 255), 2)

        cv2.putText(
            image,
            "HIDAS CENTER",
            (hx + 10, hy - 10),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.6,
            (0, 255, 255),
            2
        )

        image = draw_bottom_reference(image, markers, hid_center)

    for m in markers:
        center = m["center"]
        center_r, r_r = m["red"]
        center_g, r_g = m["green"]

        if hid_center is not None:
            hx, hy = int(hid_center[0]), int(hid_center[1])
            cv2.line(image, (hx, hy), center, (0, 255, 255), 1)

        cv2.circle(image, center, 4, (255, 0, 255), -1)
        cv2.circle(image, center_r, int(r_r), (0, 0, 255), 1)
        cv2.circle(image, center_g, int(r_g), (0, 255, 0), 1)

        cv2.putText(
            image,
            f"ID:{m['assigned_id']}",
            (center[0] - 25, center[1] - 25),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.7,
            (255, 0, 0),
            2
        )

        cv2.putText(
            image,
            f"{m['angle_deg']:.1f}deg",
            (center[0] - 35, center[1] + 25),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.5,
            (0, 255, 255),
            2
        )
    draw_neighbor_distances(image, markers, labels_only=True)
    return image, markers


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    default_input = Path(__file__).resolve().parent / "images" / "284.jpg"
    parser.add_argument("input", type=Path, nargs="?", default=default_input,
                        help="入力画像のパス（省略時はスクリプトと同じ階層の images/284.jpg）")
    parser.add_argument("output", type=Path, nargs="?", help="出力先（省略時は入力名_result.png）")
    args = parser.parse_args()
    source = args.input
    output = args.output or source.with_name(source.stem + "_result.png")

    try:
        if source.resolve() == output.resolve() or (output.exists() and source.samefile(output)):
            parser.error("入力画像と異なる出力先を指定してください。")

        # Windowsで日本語を含むパスにも対応する。
        data = np.fromfile(source, dtype=np.uint8)
        image = cv2.imdecode(data, cv2.IMREAD_COLOR) if data.size else None
        if image is None:
            parser.error(f"画像を読み込めませんでした: {source}")

        result, markers = process_image(image)
        ok, encoded = cv2.imencode(output.suffix, result)
        if not ok:
            parser.error(f"画像を変換できませんでした: {output}")
        output.parent.mkdir(parents=True, exist_ok=True)
        encoded.tofile(output)
    except (OSError, cv2.error) as exc:
        parser.error(str(exc))

    print(f"検出マーカー数: {len(markers)}  保存先: {output}")


if __name__ == "__main__":
    main()
