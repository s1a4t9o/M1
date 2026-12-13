# HIDASマーカー認識・描画専用コード（楕円に基づく外れ値除去付き）
# 制御指示・TCP通信は行わない

import cv2
import numpy as np
import math
import os


# =========================
# パラメータ
# =========================
MAX_CENTER_DISTANCE = 5
RADIUS_RATIO_MIN = 0.2
RADIUS_RATIO_MAX = 0.8
MIN_AREA = 18
HIDAS_MARKER_COUNT = 16
ELLIPSE_SAMPLE_SIZE = 5
ELLIPSE_MAX_TRIALS = 64
MAX_BACKGROUND_CANDIDATES = 3
ELLIPSE_MAD_MULTIPLIER = 3.5
ELLIPSE_OUTLIER_GAP_RATIO = 1.5

# =========================
# HSV色閾値
# =========================
lower_red1 = np.array([0,   80,   0])
upper_red1 = np.array([20,   255, 255])

lower_red2 = np.array([170, 80,   0])
upper_red2 = np.array([180, 255, 255])

lower_green = np.array([55,  60,   0])
upper_green = np.array([90, 255, 255])

CIRCULARITY_THRESHOLD = 0.85
TARGET_ANGLE_DEG = -30

MAX_START_ID_JUMP = 3
MAX_TRACK_DISTANCE = 50

# HIDAS中心から見た画像下方向の角度
BOTTOM_ANGLE_DEG = -90.0


# =========================
# Raspberry Piカメラ設定
# =========================
CAMERA_WIDTH = 1920
CAMERA_HEIGHT = 1080

# 表示時だけ縮小するサイズ
DISPLAY_WIDTH = 1728
DISPLAY_HEIGHT = 972

# カメラを180度回転する設定
CAMERA_HFLIP = True
CAMERA_VFLIP = True

# 動画保存時のFPS
OUTPUT_VIDEO_FPS = 30.0

# 処理結果を動画保存するか
SAVE_OUTPUT_VIDEO = False
output_video_path = "mp4_output/output_marker_drawing2.mp4"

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


def ellipse_residuals(centers, ellipse):
    (cx, cy), diameters, angle_deg = ellipse
    axes = np.asarray(diameters, dtype=np.float64) / 2.0
    if not np.isfinite([cx, cy, *axes, angle_deg]).all() or np.any(axes <= 0):
        return None

    angle = math.radians(angle_deg)
    cos_angle, sin_angle = math.cos(angle), math.sin(angle)
    dx, dy = (centers - (cx, cy)).T
    x = cos_angle * dx + sin_angle * dy
    y = -sin_angle * dx + cos_angle * dy
    nx, ny = x / axes[0], y / axes[1]
    normalized_radius = np.hypot(nx, ny)

    # 楕円中心から点に向かう直線上で、楕円の内外へのずれを求める。
    ellipse_radius = np.divide(
        np.hypot(x, y),
        normalized_radius,
        out=np.full_like(normalized_radius, axes.min()),
        where=normalized_radius > 0,
    )
    residuals = (normalized_radius - 1) * ellipse_radius
    return residuals, np.arctan2(ny, nx)


def ellipse_inliers(residuals, angles, ellipse, support_size):
    distance = np.abs(residuals)
    typical_distance = np.median(distance)
    mad = np.median(np.abs(distance - typical_distance))
    # fitEllipseDirect の単精度演算で生じる丸め誤差も考慮する。
    rounding_error = np.finfo(np.float32).eps * max(ellipse[1])
    tolerance = typical_distance + ELLIPSE_MAD_MULTIPLIER * 1.4826 * mad + rounding_error
    # 離れ方が連続している点は残し、大きな隔たりがあるときだけ外れ値にする。
    # 想定する背景候補は最大3個なので、分割位置も距離が大きい側に限る。
    sorted_distances = np.sort(distance)
    outer_distances = sorted_distances[support_size:]
    gaps = np.flatnonzero(
        (outer_distances > tolerance)
        & (outer_distances > ELLIPSE_OUTLIER_GAP_RATIO * sorted_distances[support_size - 1:-1])
    )
    cutoff = outer_distances[gaps[0]] if gaps.size else math.inf
    inliers = distance < cutoff

    # 片側だけで支持された楕円は採用しない。
    sorted_angles = np.sort(angles[inliers])
    angle_gaps = np.diff(sorted_angles, append=sorted_angles[0] + math.tau)
    if angle_gaps.max() >= math.pi:
        return None
    return inliers, angle_gaps.max()


def evaluate_ellipse(centers, fit_points, indices, support_size):
    try:
        ellipse = cv2.fitEllipseDirect(fit_points[indices])
    except cv2.error:
        return None
    result = ellipse_residuals(centers, ellipse)
    if result is None:
        return None

    residuals, angles = result
    support = ellipse_inliers(residuals, angles, ellipse, support_size)
    if support is None:
        return None
    inliers, largest_gap = support

    # 中央値に加え、支持点全体のずれも見る。標本5点への過剰適合を抑える。
    distance = np.abs(residuals)
    closest = np.partition(distance, support_size - 1)[:support_size]
    distance_score = np.median(distance) + np.mean(closest)
    # 点が一部の弧に偏るモデルより、一周を説明できるモデルを優先する。
    relative_gap = largest_gap / (math.tau / np.count_nonzero(inliers))
    return distance_score * relative_gap, inliers


def filter_ellipse_candidates(candidates):
    if len(candidates) <= ELLIPSE_SAMPLE_SIZE:
        return []

    centers = np.asarray([candidate["center"] for candidate in candidates], dtype=np.float64)
    # 座標を原点付近に移してから、OpenCVに単精度で渡す。
    centers -= np.median(centers, axis=0)
    fit_points = centers.astype(np.float32)
    support_size = max(ELLIPSE_SAMPLE_SIZE + 1, len(centers) - MAX_BACKGROUND_CANDIDATES)
    rng = np.random.default_rng(0)
    best_score = math.inf
    best_inliers = None
    refined_by_support = {}
    full_fit = evaluate_ellipse(centers, fit_points, slice(None), support_size)
    if full_fit is not None:
        best_score, best_inliers = full_fit

    for _ in range(ELLIPSE_MAX_TRIALS):
        indices = rng.choice(len(centers), size=ELLIPSE_SAMPLE_SIZE, replace=False)
        estimate = evaluate_ellipse(centers, fit_points, indices, support_size)
        if estimate is None:
            continue
        score, inliers = estimate

        # 5点で作った楕円を支持点全体で当て直してから比較する。
        support_key = inliers.tobytes()
        if support_key not in refined_by_support:
            refined_by_support[support_key] = evaluate_ellipse(centers, fit_points, inliers, support_size)
        refined = refined_by_support[support_key]
        if refined is not None and refined[0] < score:
            score, inliers = refined
        if score < best_score:
            best_score, best_inliers = score, inliers

    # 実際のマーカー数を超える場合は、誤ったIDを割り当てずに次のフレームを待つ。
    if best_inliers is None or np.count_nonzero(best_inliers) > HIDAS_MARKER_COUNT:
        return []
    return [candidate for candidate, keep in zip(candidates, best_inliers) if keep]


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
        assigned_id = ((base_id - 1 + offset) % HIDAS_MARKER_COUNT) + 1

        if m["type"] == 1:
            assigned_id = 1
        elif m["type"] == 9:
            assigned_id = 9

        m["assigned_id"] = assigned_id

    return markers_sorted, hid_center


def build_id_positions(markers, prev_id_positions=None):
    if prev_id_positions is None:
        id_positions = {}
    else:
        id_positions = dict(prev_id_positions)

    for m in markers:
        if m["assigned_id"] != -1:
            id_positions[m["assigned_id"]] = m["center"]

    return id_positions


def stabilize_ids_by_previous_frame(markers, prev_id_positions):
    if prev_id_positions is None or len(prev_id_positions) == 0:
        return markers, build_id_positions(markers)

    used_indices = set()

    for m in markers:
        m["assigned_id"] = -1

    for prev_id, prev_center in prev_id_positions.items():
        best_index = None
        best_dist = None

        px, py = prev_center

        for i, m in enumerate(markers):
            if i in used_indices:
                continue

            cx, cy = m["center"]
            dist = math.sqrt((cx - px) ** 2 + (cy - py) ** 2)

            if dist <= MAX_TRACK_DISTANCE:
                if best_dist is None or dist < best_dist:
                    best_dist = dist
                    best_index = i

        if best_index is not None:
            markers[best_index]["assigned_id"] = prev_id
            used_indices.add(best_index)

    new_id_positions = build_id_positions(markers, prev_id_positions)

    return markers, new_id_positions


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

def draw_neighbor_distances(image, markers):
    if len(markers) < 2:
        return image

    markers_sorted = sorted(markers, key=lambda m: m["angle"])
    n = len(markers_sorted)

    for i in range(n):
        m1 = markers_sorted[i]
        m2 = markers_sorted[(i + 1) % n]

        x1, y1 = m1["center"]
        x2, y2 = m2["center"]

        cv2.line(image, (x1, y1), (x2, y2), (255, 255, 0), 1)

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

def get_bottom_continuous_position(markers):
    """
    HIDAS中心から見て、画像の真下（-90 deg）を挟む2つのマーカーを求める。

    戻り値:
        start_id, end_id, fraction などを格納した辞書。
        fraction=0.0 はstart側、1.0はend側。
    """
    marker_by_id = {
        m["assigned_id"]: m
        for m in markers
        if m["assigned_id"] != -1
    }

    for interval_index in range(HIDAS_MARKER_COUNT):
        start_id = interval_index + 1
        end_id = (start_id % HIDAS_MARKER_COUNT) + 1

        if start_id not in marker_by_id or end_id not in marker_by_id:
            continue

        start_marker = marker_by_id[start_id]
        end_marker = marker_by_id[end_id]
        start_angle = start_marker["angle_deg"]
        end_angle = end_marker["angle_deg"]

        # ID1→ID2→…の方向を角度減少方向として扱う。
        interval_angle = (start_angle - end_angle) % 360.0
        bottom_from_start = (start_angle - BOTTOM_ANGLE_DEG) % 360.0

        # 正常時は約22.5 deg。大きな誤対応を除外する。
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


def draw_bottom_reference(image, markers, hid_center):
    """真下基準線と、真下を挟む2つのマーカーを描画する。"""
    if hid_center is None:
        return image

    hx, hy = int(hid_center[0]), int(hid_center[1])
    height, _ = image.shape[:2]

    # HIDAS中心から画像下端まで赤い真下基準線を描画
    cv2.line(image, (hx, hy), (hx, height - 1), (0, 0, 255), 3)

    bottom_info = get_bottom_continuous_position(markers)
    if bottom_info is None:
        cv2.putText(
            image,
            "BOTTOM: NOT DETECTED",
            (20, 35),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.65,
            (0, 0, 255),
            2
        )
        return image

    start_marker = bottom_info["start_marker"]
    end_marker = bottom_info["end_marker"]
    fraction = bottom_info["fraction"]

    # 真下を挟む2マーカーを黄色で強調し、中心から緑線を引く
    for marker in (start_marker, end_marker):
        x, y = marker["center"]
        cv2.circle(image, (x, y), 12, (0, 255, 255), 3)
        cv2.line(image, (hx, hy), (x, y), (0, 255, 0), 2)

    # 真下を挟む2マーカー間を紫線で接続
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


def process_frame(image, prev_id_positions):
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

    for cand in filter_ellipse_candidates(final_candidates):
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

    # 前フレームのID位置がある場合は、一度トラッキングでIDを安定化する
    # ただし、トラッキング結果に assigned_id == -1 が出た場合は、
    # トラッキング失敗として、そのフレーム単体のID付与に戻す。
    if prev_id_positions is not None:
        tracked_markers, tracked_id_positions = stabilize_ids_by_previous_frame(
            markers,
            prev_id_positions
        )

        tracking_failed = any(m["assigned_id"] == -1 for m in tracked_markers)

        if tracking_failed:
            # 追跡でIDが付かなかった場合は、前フレーム追跡を捨ててIDを付け直す
            markers, hid_center = assign_ids_initial(markers)
            id_positions = build_id_positions(markers)

            cv2.putText(
                image,
                "TRACKING FAILED -> REASSIGN ID",
                (30, 90),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.7,
                (0, 0, 255),
                2
            )

        else:
            markers = tracked_markers
            id_positions = tracked_id_positions
    else:
        id_positions = build_id_positions(markers)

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

    return image, markers, circularity, id_positions




def main():
    from libcamera import Transform
    from picamera2 import Picamera2

    picam2 = Picamera2()

    camera_config = picam2.create_preview_configuration(
        main={
            "format": "XRGB8888",
            "size": (CAMERA_WIDTH, CAMERA_HEIGHT)
        },
        transform=Transform(
            hflip=CAMERA_HFLIP,
            vflip=CAMERA_VFLIP
        )
    )

    picam2.configure(camera_config)
    picam2.start()

    writer = None

    if SAVE_OUTPUT_VIDEO:
        output_dir = os.path.dirname(output_video_path)

        if output_dir:
            os.makedirs(output_dir, exist_ok=True)

        fourcc = cv2.VideoWriter_fourcc(*"mp4v")
        writer = cv2.VideoWriter(
            output_video_path,
            fourcc,
            OUTPUT_VIDEO_FPS,
            (CAMERA_WIDTH, CAMERA_HEIGHT)
        )

        if not writer.isOpened():
            picam2.stop()
            cv2.destroyAllWindows()
            raise RuntimeError(f"出力動画を開けません: {output_video_path}")

    print(
        f"描画専用モード開始: {CAMERA_WIDTH}x{CAMERA_HEIGHT}, "
        f"表示サイズ={DISPLAY_WIDTH}x{DISPLAY_HEIGHT}"
    )
    print("ESCキーで終了します")

    prev_id_positions = None

    try:
        while True:
            captured_frame = picam2.capture_array()

            frame = cv2.cvtColor(
                captured_frame,
                cv2.COLOR_BGRA2BGR
            )

            processed_frame, markers, circularity, prev_id_positions = process_frame(
                frame,
                prev_id_positions
            )

            if writer is not None:
                writer.write(processed_frame)

            display_frame = cv2.resize(
                processed_frame,
                (DISPLAY_WIDTH, DISPLAY_HEIGHT),
                interpolation=cv2.INTER_AREA
            )

            cv2.imshow("HIDAS marker drawing", display_frame)

            if cv2.waitKey(1) & 0xFF == 27:
                break

    finally:
        picam2.stop()

        if writer is not None:
            writer.release()

        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
