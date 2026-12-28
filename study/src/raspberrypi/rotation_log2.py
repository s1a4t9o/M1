#HIDASの左回転自動化を行いexperiment_logに動作を記録する

import cv2
import numpy as np
import math
import time
import select
import socket
import os
from picamera2 import Picamera2
from libcamera import Transform


# =========================
# パラメータ
# =========================
MAX_CENTER_DISTANCE = 5  # 同心円の組み合わせ・重複判定に使う中心間距離の閾値[px]
RADIUS_RATIO_MIN = 0.2  # 小さい円／大きい円の半径比の下限
RADIUS_RATIO_MAX = 0.8  # 小さい円／大きい円の半径比の上限
MIN_AREA = 18  # 円候補として採用する輪郭の最小面積[px²]

#色のHSV範囲
lower_red1 = np.array([0,   80,   0])
upper_red1 = np.array([20,   255, 255])

lower_red2 = np.array([170, 80,   0])
upper_red2 = np.array([180, 255, 255])

lower_green = np.array([55,  30,   0])
upper_green = np.array([90, 255, 255])

CIRCULARITY_THRESHOLD = 0.75  # この円形度を超えたら回転制御を開始
TARGET_ANGLE_DEG = -20  # 加圧開始セルを選ぶ基準角度[deg]

MAX_START_ID_JUMP = 3  # 開始セル更新を許すID間距離の上限（この値未満）
MAX_TRACK_DISTANCE = 50  # 前フレームと同じIDとして追跡する最大距離[px]

COMMAND_INTERVAL_SEC = 3.0  # 通常の加圧時間・1周後の結果確認と次周開始の各待ち時間[s]
FIRST_CELL_FROM_SECOND_SEQUENCE_SEC = 15.0  # 2回目以降の減圧指示で始まる制御の初回加圧時間[s]
IDLE_INTERVAL_SEC = 1.0  # Idle指示後、次のセルの加圧までの待ち時間[s]
IDLE_MARKER_TIMEOUT_SEC = 30.0  # 未検出のIdleセルを単独加圧する時間の上限[s]
DEPRESSURIZE_INTERVAL_SEC = 3.0  # 初回の減圧指示から加圧開始までの待ち時間[s]

# =========================
# 加圧・減圧セル停滞時の復帰動作
# =========================
INITIAL_MAX_STALLED_CYCLES = 10  # 最初の加圧・減圧構成
MAX_STALLED_CYCLES = 10  # 構成が一度でも変わった後
RECOVERY_SHORT_DISTANCE_RATIO = 0.65  # 隣接距離の中央値に対する比率がこの値未満ならIdleセルを単独加圧
RECOVERY_IDLE_TARGET_RATIO = 0.80  # 最新の隣接距離の中央値に対し、この比率以上で終了
RECOVERY_IDLE_PRESSURIZE_SEC = 5.0  # Idleセル単独加圧1回の時間[s]
RECOVERY_IDLE_WAIT_SEC = 1.0  # 全セルIdle後、距離を再判定するまでの時間[s]
RECOVERY_IDLE_MAX_ATTEMPTS = 10  # 初回を含む単独加圧の上限
RECOVERY_PRESSURIZE_SEC = 15.0  # 復帰時の一括加圧時間[s]
RECOVERY_MIN_VENT_PRESSURE_KPA = 1.0  # 従来復帰の探索・反復中のみ適用する共通の減圧下限値[kPa]
RECOVERY_EXCLUDED_UNITS = set()  # 復帰時の一括加圧から除外するユニットID

# 復帰後、最も移動しやすい加圧セルを探索するときの時間
RECOVERY_SEARCH_PRESSURIZE_SEC = 3.0  # 探索・最良セルの反復動作での加圧時間[s]
RECOVERY_SEARCH_IDLE_SEC = 3.0  # 探索・最良セルの反復動作でのIdle待ち時間[s]
RECOVERY_MAX_REPEAT_CYCLES = 15  # 最良セルの加圧→Idleをこの回数終えたら再探索（探索試験は除く）
RECOVERY_CONTROL_CHANGE_STABLE_FRAMES = 5  # 探索中の構成変更を確定する連続フレーム数

# =========================
# 真下セル通過による移動距離推定
# =========================
CELL_INTERVAL_LENGTH_CM = 35.14656  # 1セル区間の通過に対応する移動距離[cm]
BOTTOM_ANGLE_DEG = -90.0  # 真下位置として扱う角度[deg]
BOTTOM_INTERVAL_STABLE_FRAMES = 3  # 真下区間の切り替えを確定する連続フレーム数

# =========================
# TCP通信設定
# =========================
HOST = "192.168.10.3"  # HIDAS制御サーバーのIPアドレス
PORT = 60001  # HIDAS制御サーバーのTCPポート番号
SOCKET_TIMEOUT_SEC = 5.0  # TCP接続・送受信のタイムアウト時間[s]

LOW_PRESSURE_START_KPA = 1.0  # 通常加圧の1周終了時、この圧力以下のセルを補助加圧
ASSIST_WAIT_SEC = 1.0  # 対象がある場合のみ、補助加圧の前後にそれぞれ待つ時間[s]
PRESSURE_CHECK_INTERVAL_SEC = 1.0  # 補助加圧中の圧力確認・周回末の欠測時の再取得間隔[s]

# 全48セルの減圧下限値・補助加圧の終了圧力 [kPa]
# ユニットID: [セル1, セル2, セル3]（圧力応答の順）
# 各セルの圧力が対応する下限値以下なら、そのセルはIdleにする。
MIN_VENT_PRESSURE_KPA = {
    1: [1.8, 1.8, 1.8],
    2: [1.8, 1.8, 1.8],
    3: [1.8, 1.8, 1.8],
    4: [1.8, 1.8, 1.8],
    5: [1.8, 1.8, 1.8],
    6: [1.8, 1.8, 1.8],
    7: [1.8, 1.8, 1.8],
    8: [1.8, 1.8, 1.8],
    9: [1.8, 1.8, 1.8],
    10: [1.8, 1.8, 1.8],
    11: [1.8, 1.8, 1.8],
    12: [1.8, 1.8, 1.8],
    13: [1.8, 1.8, 1.8],
    14: [1.8, 1.8, 1.8],
    15: [1.8, 1.8, 1.8],
    16: [1.8, 1.8, 1.8],
}

# 1ユニット内の3セルに対する動作番号
CELL_IDLE = "000"  # Idle
CELL_INF = "111"  # 加圧
CELL_VENT = "222"  # 減圧

# 接続済みソケットを保持する
hidas_sock = None

# =========================
# Raspberry Piカメラ設定
# =========================
CAMERA_WIDTH = 1920
CAMERA_HEIGHT = 1080

# 画面表示時だけ縮小するサイズ
DISPLAY_WIDTH = 960
DISPLAY_HEIGHT = 540

# カメラ画像を180度回転する設定
CAMERA_HFLIP = True  # カメラ画像を左右反転するか
CAMERA_VFLIP = True  # カメラ画像を上下反転するか

# 動画保存時のFPS
OUTPUT_VIDEO_FPS = 30.0

# 処理結果を動画保存するか
SAVE_OUTPUT_VIDEO = False
output_video_path = "mp4_output/output_marker_control.mp4"


def connect_hidas():
    """HIDAS制御サーバーへTCP接続する。"""
    sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    sock.settimeout(SOCKET_TIMEOUT_SEC)

    print(f"{HOST}:{PORT} に接続します")
    sock.connect((HOST, PORT))
    print("TCP接続成功")

    return sock


def make_unit_states(
    pressurize_cells=None,
    depressurize_cells=None,
    depressurize_states=None,
):
    """
    CMBコマンド用に16ユニット分の状態を作る。

    加圧ユニット         : 111
    通常の減圧ユニット   : 222
    個別減圧指定         : 例 220, 202, 020
    それ以外             : 000

    depressurize_statesは、
        {ユニット番号: 3桁の状態文字列}
    の辞書で指定する。
    """
    pressurize_set = set(pressurize_cells or [])
    depressurize_set = set(depressurize_cells or [])
    depressurize_states = dict(depressurize_states or {})

    duplicate_cells = pressurize_set & (depressurize_set | set(depressurize_states))
    if duplicate_cells:
        raise ValueError(
            f"加圧と減圧の両方に指定されたユニットがあります: "
            f"{sorted(duplicate_cells)}"
        )

    all_cells = pressurize_set | depressurize_set | set(depressurize_states)
    invalid_cells = sorted(
        cell_id for cell_id in all_cells
        if not 1 <= cell_id <= 16
    )
    if invalid_cells:
        raise ValueError(
            f"ユニット番号は1～16で指定してください: {invalid_cells}"
        )

    for unit_id, state in depressurize_states.items():
        if len(state) != 3 or any(char not in "02" for char in state):
            raise ValueError(
                f"ユニット{unit_id}の個別減圧状態が不正です: {state}"
            )

    states = []

    for cell_id in range(1, 17):
        if cell_id in pressurize_set:
            states.append(CELL_INF)
        elif cell_id in depressurize_states:
            states.append(depressurize_states[cell_id])
        elif cell_id in depressurize_set:
            states.append(CELL_VENT)
        else:
            states.append(CELL_IDLE)

    return states


def make_cmb_command(pressurize_cells=None, depressurize_cells=None, depressurize_states=None):
    states = make_unit_states(pressurize_cells, depressurize_cells, depressurize_states)
    return "CMB " + " ".join(states)


def send_hidas_command(command):
    """コマンドを送信し、応答文字列を返す。"""
    global hidas_sock

    if hidas_sock is None:
        raise RuntimeError("HIDASとのTCP接続がありません")

    message = command.rstrip("\n") + "\n"
    hidas_sock.sendall(message.encode("utf-8"))
    if command.startswith("CMB"):
        log.sent()

    try:
        response = hidas_sock.recv(8192)
        if response:
            response_text = response.decode("utf-8", errors="replace").strip()
            # print(f"受信: {response_text}")
            return response_text
        log.event("通信切断・応答なし", command[:3])
    except socket.timeout:
        log.event("受信タイムアウト", command[:3])
        print("受信: タイムアウト（応答なし）")

    return None


def parse_sma_pressures(response):
    """
    CMAに対するSMA応答を解析する。

    戻り値:
        {
            1: [pressure1, pressure2, pressure3],
            ...
            16: [pressure1, pressure2, pressure3]
        }
    """
    if response is None:
        raise ValueError("SMA応答がありません")

    tokens = response.strip().split()

    if len(tokens) < 3 or tokens[0] != "SMA":
        raise ValueError(f"SMA応答ではありません: {response}")

    unit_count = int(tokens[1])
    expected_length = 3 + unit_count * 9

    if len(tokens) != expected_length:
        raise ValueError(
            f"SMA応答の項目数が不正です: "
            f"期待={expected_length}, 実際={len(tokens)}"
        )

    pressures_by_cell = {}
    index = 3

    for cell_id in range(1, unit_count + 1):
        # 各ユニットの並び:
        # acc_x acc_y acc_z mode1 pressure1 mode2 pressure2 mode3 pressure3
        pressure_1 = float(tokens[index + 4])
        pressure_2 = float(tokens[index + 6])
        pressure_3 = float(tokens[index + 8])

        pressures_by_cell[cell_id] = [
            pressure_1,
            pressure_2,
            pressure_3,
        ]

        index += 9

    return pressures_by_cell


def request_all_pressures():
    """CMAを送り、16セル分の3つの圧力を取得する。"""
    response = send_hidas_command("CMA")
    return parse_sma_pressures(response)


def make_depressurize_states_by_pressure(depressurize_cells, *, min_pressure_kpa=None):
    """
    減圧予定ユニットについてCMAで圧力を確認し、
    ユニット内の3セルを個別に判定した3桁状態を返す。

    各セルについて、
        圧力 > セル別閾値  : 2（VENT）
        圧力 <= セル別閾値 : 0（Idle）

    例:
        圧力 [0.50, 0.50, 0.50]、下限値 [0.30, 0.50, 0.40] kPa -> "202"

    min_pressure_kpaの指定時は全セルに共通の下限値を使う。
    圧力取得に失敗した場合は減圧対象をIdleにする。
    """
    requested_units = list(depressurize_cells or [])

    if len(requested_units) == 0:
        return {}

    try:
        pressures_by_cell = request_all_pressures()
    except (ValueError, TypeError, OSError) as exc:
        log.event("圧力取得失敗", str(exc))
        print(f"圧力取得に失敗したため減圧を中止します: {exc}")
        return {unit_id: CELL_IDLE for unit_id in requested_units}

    states_by_unit = {}

    for unit_id in requested_units:
        pressures = pressures_by_cell.get(unit_id)

        if pressures is None or len(pressures) != 3:
            # print(f"ユニット{unit_id}: 圧力データなし → 000")
            states_by_unit[unit_id] = CELL_IDLE
            continue

        if min_pressure_kpa is not None:
            states_by_unit[unit_id] = "".join(
                "2" if math.isfinite(pressure) and pressure > min_pressure_kpa else "0"
                for pressure in pressures
            )
            continue

        state_digits = []
        thresholds = MIN_VENT_PRESSURE_KPA.get(unit_id)

        if not isinstance(thresholds, (list, tuple)) or len(thresholds) != 3:
            # 3セル分の設定が揃わない場合はユニット全体をIdleにする。
            states_by_unit[unit_id] = CELL_IDLE
            continue

        for cell_no, pressure in enumerate(pressures, start=1):
            threshold = thresholds[cell_no - 1]
            if pressure > threshold:
                state_digits.append("2")
                result = "VENT"
            else:
                state_digits.append("0")
                result = "Idle"

            # print(
            #     f"ユニット{unit_id}・セル{cell_no}: "
            #     f"{pressure:.2f} kPa / 閾値{threshold:.2f} kPa → {result}"
            # )

        state = "".join(state_digits)
        states_by_unit[unit_id] = state
        # print(f"ユニット{unit_id}: 個別減圧指示 → {state}")

    return states_by_unit


def send_cell_command(pressurize_cells=None, depressurize_cells=None, *, min_pressure_kpa=None):
    """
    ユニット指定からCMBコマンドを作成して送信する。

    減圧ユニットが指定された場合は、CMB送信前にCMAで圧力を取得し、
    各ユニット内の3セルを個別判定して3桁の指示を作る。
    """
    depressurize_states = make_depressurize_states_by_pressure(
        depressurize_cells, min_pressure_kpa=min_pressure_kpa
    )

    command = make_cmb_command(
        pressurize_cells=pressurize_cells,
        depressurize_states=depressurize_states,
    )
    send_hidas_command(command)


def send_all_idle():
    """全16セルをIdleにする。"""
    send_cell_command()


class NormalPressureControl:
    """通常回転の指令と48セルの補助加圧を同じCMBにまとめる。"""

    def __init__(self):
        self.assist_phase = None
        self.assist_deadline = 0.0
        self.pending = set()
        self.base_states = []
        self.last_command = None
        self.next_check = 0.0

    def send(self, pressurize_cells=None, depressurize_cells=None):
        self.base_states = make_unit_states(pressurize_cells, depressurize_cells)
        self.update(force=True)

    def begin_cycle_check(self):
        # 最後のIdle指令を送った後の圧力で、今回の対象を一度だけ決める。
        self.assist_phase = "check"
        self.update(force=True)

    def cycle_check_finished(self):
        if self.assist_phase == "after" and time.monotonic() >= self.assist_deadline:
            self.assist_phase = None
            return True
        return False

    def update(self, *, force=False):
        # 通常回転中は指令時だけ減圧下限を判定し、加圧途中の再送を避ける。
        if not force and self.assist_phase in (None, "after"):
            return
        now = time.monotonic()
        if self.assist_phase == "before":
            if now < self.assist_deadline:
                return
            self.assist_phase = "filling"
            force = True
        if not self.base_states or (not force and now < self.next_check):
            return

        try:
            readings = request_all_pressures()
        except (ValueError, TypeError, OSError) as exc:
            log.event("圧力取得失敗", str(exc))
            readings = {}

        if self.assist_phase == "check":
            # 欠測時は対象なしとみなさず、全48セルが揃うまで再取得する。
            if all(len(readings.get(unit, ())) == 3 and all(map(math.isfinite, readings[unit]))
                   for unit in range(1, 17)):
                self.pending = {
                    (unit, index)
                    for unit in range(1, 17)
                    for index, pressure in enumerate(readings[unit], start=1)
                    if pressure <= LOW_PRESSURE_START_KPA
                }
                if self.pending:
                    self.assist_phase = "before"
                    self.assist_deadline = time.monotonic() + ASSIST_WAIT_SEC
                    log.event("補助加圧対象", str(sorted(self.pending)))
                else:
                    self.assist_phase = "after"
                    self.assist_deadline = 0.0

        states = []
        for unit, base in enumerate(self.base_states, start=1):
            pressures = readings.get(unit)
            limits = MIN_VENT_PRESSURE_KPA.get(unit)
            valid = (pressures is not None and len(pressures) == 3
                     and isinstance(limits, (list, tuple)) and len(limits) == 3)
            digits = []
            for index, mode in enumerate(base):
                key = (unit, index + 1)
                if not valid or not math.isfinite(pressures[index]):
                    # 補助加圧を止め、再測定できたときに終了圧力を再判定する。
                    digits.append("1" if mode == "1" else "0")
                    continue

                pressure, limit = pressures[index], limits[index]
                if self.assist_phase == "filling" and pressure >= limit:
                    self.pending.discard(key)

                if mode == "1":
                    digits.append("1")  # 通常の加圧時間は短縮しない
                elif self.assist_phase == "filling" and key in self.pending:
                    digits.append("1")
                elif mode == "2" and pressure > limit:
                    digits.append("2")
                else:
                    digits.append("0")

            # いったん停止した減圧は次の通常指令まで再開しない。
            state = "".join(digits)
            if "2" in base:
                self.base_states[unit - 1] = state.replace("1", "0")
            states.append(state)

        command = "CMB " + " ".join(states)
        if force or command != self.last_command:
            send_hidas_command(command)
            self.last_command = command
        if self.assist_phase == "filling" and not self.pending:
            self.assist_phase = "after"
            self.assist_deadline = time.monotonic() + ASSIST_WAIT_SEC
            log.event("補助加圧完了")
        self.next_check = time.monotonic() + PRESSURE_CHECK_INTERVAL_SEC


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


def idle_cell_id(start_id):
    # 左回転で次に加圧対象に入るセル（16の次は1）
    return start_id % 16 + 1


def make_cells_from_start_id(start_id):
    pressurize_cells = [
        ((start_id - 1 - i) % 16) + 1
        for i in range(7)
    ]

    # 左回転で次に加圧対象に入るセルは減圧せず、Idleにする（16の次は1）。
    next_start_id = idle_cell_id(start_id)
    depressurize_cells = [
        cell_id for cell_id in range(1, 17)
        if cell_id not in pressurize_cells and cell_id != next_start_id
    ]

    return pressurize_cells, depressurize_cells


def find_initial_start_id(markers):
    valid_markers = [
        m for m in markers
        if m["assigned_id"] != -1 and m["angle_deg"] > TARGET_ANGLE_DEG
    ]

    if len(valid_markers) == 0:
        return None

    start_marker = min(
        valid_markers,
        key=lambda m: abs(m["angle_deg"] - TARGET_ANGLE_DEG)
    )

    return start_marker["assigned_id"]


def find_new_over_start_id(markers, previous_over_ids):
    current_over_ids = set(
        m["assigned_id"] for m in markers
        if m["assigned_id"] != -1 and m["angle_deg"] > TARGET_ANGLE_DEG
    )

    new_over_ids = current_over_ids - previous_over_ids

    if len(new_over_ids) == 0:
        return None, current_over_ids

    new_over_markers = [
        m for m in markers
        if m["assigned_id"] in new_over_ids
    ]

    start_marker = min(
        new_over_markers,
        key=lambda m: abs(m["angle_deg"] - TARGET_ANGLE_DEG)
    )

    return start_marker["assigned_id"], current_over_ids


def cell_distance_circular(a, b):
    diff = abs(a - b)
    return min(diff, 16 - diff)


def normalize_angle_diff(diff):
    while diff > 180:
        diff -= 360
    while diff < -180:
        diff += 360
    return diff


def capture_motion_reference(markers):
    centroid = calculate_marker_centroid(markers)
    if centroid is None:
        return None

    return {"centroid_x": centroid[0]}


def print_motion_result(markers, motion_reference):
    if motion_reference is None:
        return

    centroid = calculate_marker_centroid(markers)
    if centroid is None:
        return

    current_x = centroid[0]
    previous_x = motion_reference["centroid_x"]
    dx = current_x - previous_x

    log.event("サイクル移動結果",f"HIDASの重心のX変位 {dx:+.1f} px")
    if dx < 0:
        print(f"HIDASの重心が左方向に{abs(dx):.1f}px移動しました")
    elif dx > 0:
        print(f"HIDASの重心が右方向に{dx:.1f}px移動しました")
    else:
        print("HIDASの重心の左右方向の移動はほぼありません")




def circular_positive_angle_diff(start_deg, end_deg):
    """start_degから反時計回りにend_degまで進む正の角度差[0, 360)。"""
    return (end_deg - start_deg) % 360.0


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


def normalize_interval_step(step):
    """16区間の円環として最短方向の移動量を返す。

    例:
        5 -> 7   : +2
        7 -> 4   : -3
        15 -> 1  : +2
        1 -> 15  : -2

    正負の向きは従来どおり、
    左方向を正、右方向を負として扱う。
    """
    if step > 8:
        step -= 16
    elif step < -8:
        step += 16

    return step


def initialize_boundary_tracker(markers):
    """開始時の区間番号と区間内割合を記録する。"""
    bottom_info = get_bottom_continuous_position(markers)
    if bottom_info is None:
        return None

    print(
        f"移動距離推定開始: 真下位置はセル{bottom_info['start_id']}-"
        f"セル{bottom_info['end_id']}間の{bottom_info['fraction'] * 100.0:.1f}%"
    )

    return {
        "start_fraction": bottom_info["fraction"],
        "stable_interval": bottom_info["interval_index"],
        "current_fraction": bottom_info["fraction"],
        "crossed_intervals": 0,
        "candidate_interval": None,
        "candidate_count": 0,
    }


def update_boundary_tracker(markers, tracker):
    """
    真下区間が隣接区間へ安定して移ったときだけ通過数を更新し、
    現在の区間内割合は毎フレーム更新する。
    """
    if tracker is None:
        return initialize_boundary_tracker(markers)

    bottom_info = get_bottom_continuous_position(markers)
    if bottom_info is None:
        return tracker

    current_interval = bottom_info["interval_index"]

    if current_interval == tracker["stable_interval"]:
        tracker["current_fraction"] = bottom_info["fraction"]
        tracker["candidate_interval"] = None
        tracker["candidate_count"] = 0
        return tracker

    if current_interval == tracker["candidate_interval"]:
        tracker["candidate_count"] += 1
    else:
        tracker["candidate_interval"] = current_interval
        tracker["candidate_count"] = 1

    if tracker["candidate_count"] < BOTTOM_INTERVAL_STABLE_FRAMES:
        return tracker

    raw_step = current_interval - tracker["stable_interval"]
    direction = normalize_interval_step(raw_step)

    previous_interval = tracker["stable_interval"]
    tracker["crossed_intervals"] += direction
    tracker["stable_interval"] = current_interval
    tracker["current_fraction"] = bottom_info["fraction"]
    tracker["candidate_interval"] = None
    tracker["candidate_count"] = 0

    print(
        f"真下区間通過: 区間{previous_interval + 1} → 区間{current_interval + 1} "
        f"（{direction:+d}区間）"
    )
    return tracker


def calculate_boundary_distance(tracker):
    """区間通過数と開始・現在の区間内割合から移動距離を計算する。"""
    if tracker is None:
        return None, None

    moved_intervals = (
        tracker["crossed_intervals"]
        + tracker["current_fraction"]
        - tracker["start_fraction"]
    )
    distance_cm = moved_intervals * CELL_INTERVAL_LENGTH_CM
    return moved_intervals, distance_cm


def print_boundary_distance(tracker, label="現在"):
    """真下位置の連続補間を使った移動距離を表示する。"""
    moved_intervals, distance_cm = calculate_boundary_distance(tracker)

    if moved_intervals is None or distance_cm is None:
        print(f"{label}の推定移動距離: まだ真下位置を確定できていません")
        return

    if moved_intervals > 0:
        direction = "画像左方向"
    elif moved_intervals < 0:
        direction = "画像右方向"
    else:
        direction = "移動なし"

    print(
        f"{label}の推定移動距離（真下位置補間法）: "
        f"{abs(distance_cm):.2f} cm "
        f"（{abs(moved_intervals):.2f}セル区間、{direction}）"
    )


def calculate_marker_centroid(markers):
    """IDが付いた全マーカーの重心座標(x, y)を返す。"""
    valid_markers = [
        m for m in markers
        if m["assigned_id"] != -1
    ]

    if len(valid_markers) == 0:
        return None

    centroid_x = sum(m["center"][0] for m in valid_markers) / len(valid_markers)
    centroid_y = sum(m["center"][1] for m in valid_markers) / len(valid_markers)
    return centroid_x, centroid_y


def start_new_sequence(start_id, sequence_number):
    """
    新しいサイクルを開始する。

    ここでいうサイクルは、
    「セル[...]を減圧してください」
    と出力されてから、次の減圧指示が出るまでを指す。
    """
    pressurize_cells, depressurize_cells = make_cells_from_start_id(start_id)

    print(f"セル{depressurize_cells}を減圧してください")
    name = "回転開始（Nセル群に減圧指令）" if sequence_number == 1 else "セル構成更新（Nセル群に減圧指令）"
    if log.stage in ("反復加圧", "Idleセル復帰"):
        name = "通常回転再開（新Nセル群に減圧指令）"
    log.command("通常回転", name, None, pressurize_cells, depressurize_cells)
    normal_pressure.send(depressurize_cells=depressurize_cells)

    return {
        "pressurize_cells": pressurize_cells,

        # 次の減圧指示が出るまで、この減圧状態を維持する
        "depressurize_cells": depressurize_cells,

        "sequence_index": 0,
        "cycle_count": 0,
        "waiting_after_depressurize": True,
        "depressurize_command_time": time.monotonic(),
        "active_pressurize_cell": None,
        "pressurize_start_time": None,
        "waiting_after_idle": False,
        "idle_start_time": None,
        "active_pressurize_duration": None,

        # 減圧指示を基準に数えたサイクル番号（1, 2, 3, ...）
        "sequence_number": sequence_number,

        # このサイクル内で最初の加圧をすでに行ったか
        "first_pressurize_done": False
    }


def measure_idle_gap(start_id, markers):
    """現在のフレームで両端のIDが一意に分かる隣接区間だけを比較する。"""
    centers = {}
    for marker in markers:
        cell_id = marker["assigned_id"]
        if 1 <= cell_id <= 16:
            centers[cell_id] = marker["center"] if cell_id not in centers else None

    distances = {}
    for cell_id, center in centers.items():
        neighbor = centers.get(idle_cell_id(cell_id))
        if center is not None and neighbor is not None:
            distances[cell_id] = math.dist(center, neighbor)

    pair = f"ID{start_id}-{idle_cell_id(start_id)}"
    if start_id not in distances or len(distances) < 2:
        return None

    distance = distances[start_id]
    median = float(np.median(list(distances.values())))
    if not math.isfinite(distance) or not math.isfinite(median) or median <= 0:
        return None
    detail = (f"{pair}: {distance:.2f}px / 中央値 {median:.2f}px "
              f"({len(distances)}区間) / 比率 {distance / median:.1%}")
    print(f"復帰距離判定: {detail}")
    return distance, median, detail


def start_idle_pulse(state):
    idle_id = idle_cell_id(state["start_id"])
    state["attempt"] += 1
    print(f"Idleセル{idle_id}を{RECOVERY_IDLE_PRESSURIZE_SEC}秒間単独加圧"
          f"（{state['attempt']}/{RECOVERY_IDLE_MAX_ATTEMPTS}回）")
    log.command("Idleセル復帰", "単独加圧開始", idle_id, [idle_id])
    send_cell_command(pressurize_cells=[idle_id])
    state["phase"] = "pressurize"
    state["deadline"] = time.monotonic() + RECOVERY_IDLE_PRESSURIZE_SEC


def start_stall_recovery(sequence_state, markers, stalled_cycles):
    """停滞時に一度だけ、Idleセル単独加圧と従来の一括加圧を選択する。"""
    if sequence_state is None:
        return None

    start_id = sequence_state["pressurize_cells"][0]
    gap = measure_idle_gap(start_id, markers)
    if gap is None:
        log.event("復帰距離判定不可・従来復帰", f"ID{start_id}-{idle_cell_id(start_id)}")
    else:
        distance, median, detail = gap
        if distance < median * RECOVERY_SHORT_DISTANCE_RATIO:
            log.event("短縮・Idleセル復帰", detail)
            state = {"start_id": start_id, "attempt": 0, "search_after": False}
            start_idle_pulse(state)
            return state
        log.event("従来復帰", detail)

    recovery_cells = sorted(
        set(sequence_state["depressurize_cells"])
        - RECOVERY_EXCLUDED_UNITS
    )

    if len(recovery_cells) == 0:
        log.event("復帰対象セルなし")
        print("復帰加圧できるユニットがないため、通常制御を再開します")
        return {
            "recovery_cells": [],
            "deadline": None,
            "search_after": True,
        }

    print(
        f"加圧・減圧セルが{stalled_cycles}サイクル変わらなかったため、"
        f"復帰動作を開始します"
    )
    print(
        f"直前まで減圧していたセル{recovery_cells}を加圧してください"
    )
    log.command("復帰加圧","一括加圧指令"," ".join(map(str,recovery_cells)))
    send_cell_command(pressurize_cells=recovery_cells)

    return {
        "recovery_cells": recovery_cells,
        "deadline": time.monotonic() + RECOVERY_PRESSURIZE_SEC,
        "search_after": True,
    }


def run_stall_recovery(recovery_state, markers):
    """従来復帰は一括加圧後に終了し、Idleセル復帰は毎回の待機後に再判定する。"""
    if recovery_state is None:
        return True

    if recovery_state["deadline"] is None:
        return True

    if time.monotonic() < recovery_state["deadline"]:
        return False

    if not recovery_state["search_after"] and recovery_state["phase"] == "wait":
        gap = measure_idle_gap(recovery_state["start_id"], markers)
        attempt = recovery_state["attempt"]
        if gap is None:
            # 距離が確認できないまま追加加圧しない。
            log.event("Idleセル復帰・判定不可で通常制御へ", attempt)
            return True
        distance, median, detail = gap
        if distance >= median * RECOVERY_IDLE_TARGET_RATIO:
            log.event("Idleセル復帰・目標到達", f"{attempt}回目 {detail}")
            return True
        if attempt >= RECOVERY_IDLE_MAX_ATTEMPTS:
            log.event("Idleセル復帰・回数上限", f"{attempt}回目 {detail}")
            return True
        log.event("Idleセル復帰・再加圧", f"{attempt}回目 {detail}")
        start_idle_pulse(recovery_state)
        return False

    print("復帰加圧を終了し、全セルをアイドル状態にします")
    stage = "復帰加圧" if recovery_state["search_after"] else "Idleセル復帰"
    log.command(stage, "復帰加圧終了・全セルIdle")
    send_all_idle()
    if not recovery_state["search_after"]:
        recovery_state["phase"] = "wait"
        recovery_state["deadline"] = time.monotonic() + RECOVERY_IDLE_WAIT_SEC
        return False
    return True


def send_recovery_search_command(depressurize_cells, active_cell=None):
    """従来復帰の探索・反復中に出す指令だけ、復帰専用の減圧下限を使う。"""
    send_cell_command(
        pressurize_cells=[active_cell] if active_cell is not None else [],
        depressurize_cells=depressurize_cells,
        min_pressure_kpa=RECOVERY_MIN_VENT_PRESSURE_KPA,
    )


def start_recovery_search(start_id, markers):
    """
    復帰加圧後の探索制御を開始する。

    現在の開始IDから加圧7セル・減圧8セル・Idle 1セルを決め、まず減圧指示を送る。
    その後、加圧7セルを1つずつ試して重心の左方向移動量を比較する。
    """
    pressurize_cells, depressurize_cells = make_cells_from_start_id(start_id)
    start_centroid = calculate_marker_centroid(markers)

    print("復帰後の加圧セル探索を開始します")
    print(f"探索対象の加圧セル: {pressurize_cells}")
    print(f"減圧セル: {depressurize_cells}")
    log.command("寄与度探索","探索開始（Nセル群に減圧指令）",None,pressurize_cells,depressurize_cells)
    send_recovery_search_command(depressurize_cells)

    return {
        "reference_start_id": start_id,
        "pressurize_cells": pressurize_cells,
        "depressurize_cells": depressurize_cells,
        "phase": "wait_after_depressurize",
        "phase_start_time": time.time(),
        "test_index": 0,
        "test_start_centroid_x": (
            start_centroid[0]
            if start_centroid is not None
            else None
        ),
        "scores": {},
        "best_cell": None,
        "completed_repeats": 0,
        "change_candidate_start_id": None,
        "change_candidate_count": 0,
    }


def run_recovery_search(search_state, markers):
    """
    復帰後の探索制御を進める。

    各候補セルを「3秒加圧→3秒Idle」で試す。加圧前後のマーカー重心X座標
    を比較し、重心を画像左方向へ最も動かした1セルを選ぶ。そのセルを
    同じ「3秒加圧→3秒Idle」で繰り返し、上限までに復帰しなければ再探索する。

    戻り値:
        search_state, changed_start_id

    changed_start_idは、加圧・減圧セルの組み合わせが変化したときの
    新しい開始ID。それ以外はNone。
    """
    if search_state is None:
        return None, None

    # 7セルすべての比較試験が終わるまでは探索を完了させる。
    # 加圧・減圧セルの変化判定は、最良セルの繰り返し加圧中だけ行う。
    search_phase = search_state["phase"]
    if search_phase in ("repeat_pressurize", "repeat_idle"):
        latest_start_id = find_initial_start_id(markers)
    else:
        latest_start_id = None
    reference_start_id = search_state["reference_start_id"]

    if latest_start_id is not None and latest_start_id != reference_start_id:
        jump = cell_distance_circular(reference_start_id, latest_start_id)

        if jump < MAX_START_ID_JUMP:
            if latest_start_id == search_state["change_candidate_start_id"]:
                search_state["change_candidate_count"] += 1
            else:
                search_state["change_candidate_start_id"] = latest_start_id
                search_state["change_candidate_count"] = 1

            if (
                search_state["change_candidate_count"]
                >= RECOVERY_CONTROL_CHANGE_STABLE_FRAMES
            ):
                print(
                    f"加圧・減圧セルの変化を検出しました: "
                    f"開始セル{reference_start_id} → 開始セル{latest_start_id}"
                )
                return search_state, latest_start_id
        else:
            search_state["change_candidate_start_id"] = None
            search_state["change_candidate_count"] = 0
    else:
        search_state["change_candidate_start_id"] = None
        search_state["change_candidate_count"] = 0

    now = time.time()
    elapsed = now - search_state["phase_start_time"]
    phase = search_state["phase"]
    pressurize_cells = search_state["pressurize_cells"]
    depressurize_cells = search_state["depressurize_cells"]

    if phase == "wait_after_depressurize":
        if elapsed < DEPRESSURIZE_INTERVAL_SEC:
            return search_state, None

        cell_id = pressurize_cells[0]
        current_centroid = calculate_marker_centroid(markers)
        search_state["test_start_centroid_x"] = (
            current_centroid[0]
            if current_centroid is not None
            else None
        )

        print(f"探索試験: セル{cell_id}を加圧してください")
        log.begin_test(markers)
        log.command("寄与度探索","探索セルに加圧指令",cell_id)
        send_recovery_search_command(depressurize_cells, cell_id)
        search_state["phase"] = "test_pressurize"
        search_state["phase_start_time"] = now
        return search_state, None

    if phase == "test_pressurize":
        if elapsed < RECOVERY_SEARCH_PRESSURIZE_SEC:
            return search_state, None

        cell_id = pressurize_cells[search_state["test_index"]]
        print(f"探索試験: セル{cell_id}をアイドル状態にしてください")
        log.command("寄与度探索","探索セルをIdleに変更",cell_id)
        send_recovery_search_command(depressurize_cells)
        search_state["phase"] = "test_idle"
        search_state["phase_start_time"] = now
        return search_state, None

    if phase == "test_idle":
        if elapsed < RECOVERY_SEARCH_IDLE_SEC:
            return search_state, None

        test_index = search_state["test_index"]
        cell_id = pressurize_cells[test_index]
        start_centroid_x = search_state["test_start_centroid_x"]
        current_centroid = calculate_marker_centroid(markers)
        current_centroid_x = (
            current_centroid[0]
            if current_centroid is not None
            else None
        )

        if start_centroid_x is not None and current_centroid_x is not None:
            # 画像ではX座標が小さくなるほど左方向なので、
            # 「開始X－終了X」を左方向への重心移動量とする。
            moved_left_px = start_centroid_x - current_centroid_x
            search_state["scores"][cell_id] = moved_left_px
            print(
                f"探索結果: セル{cell_id}による重心の左方向移動量 "
                f"{moved_left_px:+.2f} px "
                f"（X: {start_centroid_x:.2f} → {current_centroid_x:.2f}）"
            )
        else:
            print(f"探索結果: セル{cell_id}の重心移動量を取得できませんでした")

        log.result(test_index,cell_id,start_centroid_x,current_centroid_x,markers)
        next_index = test_index + 1

        if next_index < len(pressurize_cells):
            next_cell = pressurize_cells[next_index]
            search_state["test_index"] = next_index
            search_state["test_start_centroid_x"] = current_centroid_x

            print(f"探索試験: セル{next_cell}を加圧してください")
            log.begin_test(markers)
            log.command("寄与度探索","探索セルに加圧指令",next_cell)
            send_recovery_search_command(depressurize_cells, next_cell)
            search_state["phase"] = "test_pressurize"
            search_state["phase_start_time"] = now
            return search_state, None

        if len(search_state["scores"]) == 0:
            print("移動量を取得できなかったため、7セルの探索をやり直します")
            log.event("探索やり直し","全候補の寄与度取得不可")
            search_state["test_index"] = 0
            search_state["phase"] = "wait_after_depressurize"
            search_state["phase_start_time"] = now
            return search_state, None

        best_cell = max(
            search_state["scores"],
            key=search_state["scores"].get,
        )
        best_moved_left_px = search_state["scores"][best_cell]
        search_state["best_cell"] = best_cell

        print(
            f"重心を最も左方向へ移動させたセルは{best_cell}です "
            f"（{best_moved_left_px:+.2f} px）"
        )
        print(f"セル{best_cell}の繰り返し加圧を開始します")
        log.event("最良セルを選択",best_cell,score=best_moved_left_px,selected=best_cell)
        log.command("反復加圧","加圧指令",best_cell)
        send_recovery_search_command(depressurize_cells, best_cell)
        search_state["phase"] = "repeat_pressurize"
        search_state["phase_start_time"] = now
        return search_state, None

    if phase == "repeat_pressurize":
        if elapsed < RECOVERY_SEARCH_PRESSURIZE_SEC:
            return search_state, None

        best_cell = search_state["best_cell"]
        print(f"セル{best_cell}をアイドル状態にしてください")
        log.command("反復加圧","Idle指令",best_cell)
        send_recovery_search_command(depressurize_cells)
        search_state["phase"] = "repeat_idle"
        search_state["phase_start_time"] = now
        return search_state, None

    if phase == "repeat_idle":
        if elapsed < RECOVERY_SEARCH_IDLE_SEC:
            return search_state, None

        best_cell = search_state["best_cell"]
        search_state["completed_repeats"] += 1
        if search_state["completed_repeats"] >= RECOVERY_MAX_REPEAT_CYCLES:
            detail = f"セル{best_cell}の反復加圧が{RECOVERY_MAX_REPEAT_CYCLES}回完了"
            print(f"{detail}したため、7セルを再探索します")
            log.event("反復上限・再探索", detail)
            return start_recovery_search(reference_start_id, markers), None

        print(f"セル{best_cell}を再び加圧してください")
        log.command("反復加圧","加圧指令",best_cell)
        send_recovery_search_command(depressurize_cells, best_cell)
        search_state["phase"] = "repeat_pressurize"
        search_state["phase_start_time"] = now

    return search_state, None


def pause_for_idle_marker(cell_id):
    """未検出になった時点で一度だけ全セルを停止し、対象だけ加圧する。"""
    paused_at = time.monotonic()
    log.command("マーカー再検出待ち", "未検出・全セルIdle", cell_id)
    send_all_idle()
    log.command("マーカー再検出待ち", "単独加圧開始", cell_id, [cell_id])
    send_cell_command(pressurize_cells=[cell_id])
    return {
        "cell_id": cell_id,
        "paused_at": paused_at,
        "deadline": time.monotonic() + IDLE_MARKER_TIMEOUT_SEC,
    }


def resume_after_idle_marker(sequence_state, pause):
    """中断前の指令を復元し、通常制御のタイマーから中断時間を除く。"""
    active = sequence_state["active_pressurize_cell"]
    # 中断時点で既に加圧時間が終了していたセルは再加圧しない。
    if active is not None and (
        pause["paused_at"] - sequence_state["pressurize_start_time"]
        >= sequence_state["active_pressurize_duration"]
    ):
        active = None
    pressurize = [active] if active is not None else []
    depressurize = sequence_state["depressurize_cells"]
    log.command("通常回転", "再検出・中断位置から再開", pause["cell_id"],
                pressurize, depressurize)
    normal_pressure.send(pressurize_cells=pressurize, depressurize_cells=depressurize)
    duration = time.monotonic() - pause["paused_at"]
    for key in ("depressurize_command_time", "pressurize_start_time", "idle_start_time"):
        if sequence_state[key] is not None:
            sequence_state[key] += duration
    return duration


def run_pressurize_sequence(sequence_state):
    """
    1セルずつ、次の順番で指示を出す。

    加圧指示
        ↓ 加圧時間
    同じセルをIdleにする指示
        ↓ IDLE_INTERVAL_SEC 秒間待機
    次のセルの加圧指示

    2サイクル目以降は、各サイクルの本当の最初の加圧だけを長くする。
    同じサイクル内の2回目以降の加圧は通常時間とする。

    戻り値のone_cycle_finishedは、内部の加圧セル列を1周し、
    必要な補助加圧と前後の待機が完了した時点でTrueになる。
    """
    if sequence_state is None:
        return sequence_state, False

    now = time.monotonic()

    if normal_pressure.assist_phase is not None:
        return sequence_state, normal_pressure.cycle_check_finished()

    # 最初に減圧指示を出してから、指定時間だけ待つ
    if sequence_state.get("waiting_after_depressurize", False):
        depressurize_command_time = sequence_state["depressurize_command_time"]

        if now - depressurize_command_time < DEPRESSURIZE_INTERVAL_SEC:
            return sequence_state, False

        sequence_state["waiting_after_depressurize"] = False

    pressurize_cells = sequence_state["pressurize_cells"]
    depressurize_cells = sequence_state["depressurize_cells"]
    sequence_index = sequence_state["sequence_index"]
    cycle_count = sequence_state["cycle_count"]
    active_cell = sequence_state["active_pressurize_cell"]
    pressurize_start_time = sequence_state["pressurize_start_time"]
    active_pressurize_duration = sequence_state["active_pressurize_duration"]

    # 内部の1周目は7セル、2周目以降は先頭4セルを対象にする
    if cycle_count == 0:
        current_cycle_cells = pressurize_cells
    else:
        current_cycle_cells = pressurize_cells[:4]

    if len(current_cycle_cells) == 0:
        return sequence_state, False

    # 現在加圧中のセルがある場合、加圧時間が終わるまで待つ
    if active_cell is not None:
        if now - pressurize_start_time < active_pressurize_duration:
            return sequence_state, False

        # 通常加圧を終了する。
        print(f"セル{active_cell}をアイドル状態にしてください")

        log.command("通常回転","Idle指令",active_cell)
        normal_pressure.send(depressurize_cells=depressurize_cells)

        sequence_state["active_pressurize_cell"] = None
        sequence_state["pressurize_start_time"] = None
        sequence_state["active_pressurize_duration"] = None

        sequence_index += 1

        # 最後のセルをIdleにしたら、内部の1周は終了
        if sequence_index >= len(current_cycle_cells):
            sequence_state["sequence_index"] = 0
            sequence_state["cycle_count"] = cycle_count + 1
            sequence_state["waiting_after_idle"] = False
            sequence_state["idle_start_time"] = None
            normal_pressure.begin_cycle_check()
            return sequence_state, normal_pressure.cycle_check_finished()

        # 次のセルへ進む前に、Idle状態で待つ
        sequence_state["sequence_index"] = sequence_index
        sequence_state["waiting_after_idle"] = True
        sequence_state["idle_start_time"] = now
        return sequence_state, False

    # Idle指示を出した後、指定時間が経つまで次の加圧をしない
    if sequence_state.get("waiting_after_idle", False):
        idle_start_time = sequence_state["idle_start_time"]

        if now - idle_start_time < IDLE_INTERVAL_SEC:
            return sequence_state, False

        sequence_state["waiting_after_idle"] = False
        sequence_state["idle_start_time"] = None

    # 次のセルを加圧する
    current_sequence_index = sequence_state["sequence_index"]
    cell_id = current_cycle_cells[current_sequence_index]

    # 減圧指示を基準とした2サイクル目以降で、
    # そのサイクル内でまだ一度も加圧していない場合だけ長くする。
    if (
        sequence_state["sequence_number"] >= 2
        and not sequence_state["first_pressurize_done"]
    ):
        pressurize_duration = FIRST_CELL_FROM_SECOND_SEQUENCE_SEC
    else:
        pressurize_duration = COMMAND_INTERVAL_SEC

    print(f"セル{cell_id}を加圧してください")

    log.command("通常回転","加圧指令",cell_id)
    normal_pressure.send(
        pressurize_cells=[cell_id],
        depressurize_cells=depressurize_cells
    )

    sequence_state["active_pressurize_cell"] = cell_id
    sequence_state["pressurize_start_time"] = now
    sequence_state["active_pressurize_duration"] = pressurize_duration
    sequence_state["first_pressurize_done"] = True

    return sequence_state, False

def draw_motion_result(image, motion_result_text):
    if not motion_result_text:
        return image

    height, width = image.shape[:2]

    cv2.putText(
        image,
        motion_result_text,
        (20, height - 100),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.8,
        (0, 0, 0),
        2
    )

    return image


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

    for cand in final_candidates:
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


def show_marker_result(frame):
    display_frame = cv2.resize(
        frame, (DISPLAY_WIDTH, DISPLAY_HEIGHT), interpolation=cv2.INTER_AREA
    )
    cv2.imshow("marker result", display_frame)
    return display_frame


# --- 実験記録（制御指令の生成・送受信から独立） ---
import atexit
import sys
import tempfile
from datetime import date
from pathlib import Path
from queue import Queue, Empty
from threading import Thread
from openpyxl import Workbook
from openpyxl.styles import Font
from openpyxl.utils import get_column_letter


class ExperimentLog:
    def __init__(self, folder):
        folder.mkdir(parents=True, exist_ok=True)
        day = date.today().strftime("%Y%m%d")
        number = 1
        while True:
            suffix = "th" if 11 <= number % 100 <= 13 else {1:"st", 2:"nd", 3:"rd"}.get(number % 10, "th")
            self.path = folder / f"{day}_{number}{suffix}.xlsx"
            try:
                self.path.touch(exist_ok=False)
                break
            except FileExistsError:
                number += 1
        self.book = Workbook()
        self.summary = self.book.active
        self.summary.title = "実験結果一覧"
        self.events = self.book.create_sheet("制御イベント")
        self.search = self.book.create_sheet("寄与度探索結果")
        for sheet, headers in [
            (self.summary, "試行ID 目標距離_cm 終了時推定距離_cm 制御開始から終了_s 回転開始から終了_s 復帰回数 終了理由"),
            (self.events, "時刻_s 制御段階 イベント 対象セル・判定内容 円形度 検出数_個 推定距離_cm PセルID_加圧順 NセルID 復帰番号 左方向移動量_px"),
            (self.search, "復帰番号 試験順 セルID 開始_s 終了_s 開始重心X_px 終了重心X_px 左方向移動量_px 開始検出数 終了検出数 開始円形度 終了円形度 開始時の重心計算対象ID 終了時の重心計算対象ID 反復加圧に選択"),
        ]:
            sheet.append(headers.split())
            for cell in sheet[1]:
                cell.font = Font(bold=True)
                sheet.column_dimensions[get_column_letter(cell.column)].width = max(14, len(cell.value)*2+2)
        self.events.column_dimensions["D"].width = 48
        self.start = time.monotonic()
        self.rotation = None
        self.target = self.distance = self.circularity = self.count = None
        self.recovery = 0
        self.stage = "初期化"
        self.reason = "実行中"
        self.pending = self.test = None
        self.jobs = Queue()
        self.closed = False
        self.summary.append(self._summary(0))
        self._save()
        self.thread = Thread(target=self._writer, daemon=True)
        self.thread.start()
        atexit.register(self.close)
        print(f"実験記録: {self.path}", flush=True)

    def elapsed(self):
        return round(time.monotonic() - self.start, 3)

    def _summary(self, t):
        return [self.path.stem, self.target, self.distance, t, None if self.rotation is None else round(t-self.rotation, 3), self.recovery, self.reason]

    def _save(self):
        # 同じディレクトリ内で完成したブックだけを公開する。
        with tempfile.NamedTemporaryFile(dir=self.path.parent, suffix=".tmp", delete=False) as f:
            tmp = Path(f.name)
        try:
            self.book.save(tmp)
            os.replace(tmp, self.path)
        finally:
            tmp.unlink(missing_ok=True)

    def _writer(self):
        while True:
            batch = [self.jobs.get()]
            try:
                while batch[-1] is not None:
                    batch.append(self.jobs.get_nowait())
            except Empty:
                pass
            for item in batch:
                if item is None:
                    continue
                row, summary, trial, selected = item
                self.events.append(row)
                for col, value in enumerate(summary, 1):
                    self.summary.cell(2, col).value = value
                if trial is not None:
                    self.search.append(trial)
                if selected is not None:
                    for cells in reversed(list(self.search.rows)[1:]):
                        if cells[0].value == row[9] and cells[2].value == selected and cells[7].value is not None:
                            cells[-1].value = "○"
                            break
            try:
                self._save()
            except Exception as exc:
                print(f"実験記録の書き込み失敗: {exc}（保存先: {self.path}）", file=sys.stderr, flush=True)
            if batch[-1] is None:
                return

    def event(self, name, detail=None, p=None, n=None, score=None, trial=None, selected=None):
        t = self.elapsed()
        row = [t,self.stage,name,detail,self.circularity,self.count,self.distance,
               " ".join(map(str,p or [])) or None," ".join(map(str,n or [])) or None,self.recovery or None,score]
        self.jobs.put((row,self._summary(t),trial,selected))

    def command(self, stage, name, detail=None, p=None, n=None):
        self.stage = stage
        self.pending = (name, detail, p, n)

    def sent(self):
        if self.pending:
            self.event(*self.pending)
            self.pending = None

    def begin_test(self, markers):
        self.test = (self.elapsed(),self.count,self.circularity,self.ids(markers))

    @staticmethod
    def ids(markers):
        return " ".join(str(i) for i in sorted(m["assigned_id"] for m in markers if m["assigned_id"] != -1))

    def result(self, index, cell, x0, x1, markers):
        t, count, circ, ids = self.test
        score = None if x0 is None or x1 is None else x0-x1
        trial = [self.recovery,index+1,cell,t,self.elapsed(),x0,x1,score,count,self.count,circ,self.circularity,ids,self.ids(markers),None]
        self.event("寄与度確定" if score is not None else "寄与度取得不可",cell,score=score,trial=trial)

    def close(self):
        if self.closed:
            return
        self.closed = True
        if self.reason == "実行中":
            self.reason = "中断または例外終了"
        self.stage = "終了"
        self.event("制御終了",self.reason)
        self.jobs.put(None)
        self.thread.join()


log = ExperimentLog(Path(__file__).resolve().parent / "experiment_logs")

def _record_uncaught(kind, exc, tb):
    if isinstance(exc, KeyboardInterrupt):
        log.reason = "Ctrl+Cで中断"
    elif log.reason in ("実行中", "ESCで中断"):
        log.reason = f"{kind.__name__}: {exc}"
    log.event("例外終了", str(exc))
    sys.__excepthook__(kind, exc, tb)

sys.excepthook = _record_uncaught
# --- 実験記録ここまで ---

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
    f"Raspberry Piカメラ準備完了: "
    f"{CAMERA_WIDTH}x{CAMERA_HEIGHT}, "
    f"保存FPS={OUTPUT_VIDEO_FPS:.1f}"
)
# 目標移動距離[cm]を起動時に入力する
while True:
    try:
        target_distance_cm = float(input("目標移動距離を入力してください [cm]: "))

        if target_distance_cm <= 0:
            print("0より大きい値を入力してください")
            continue

        break
    except ValueError:
        print("数値を入力してください")

print(f"目標移動距離: {target_distance_cm:.2f} cm")
log.target = target_distance_cm
print("プレビュー中：端末または画像ウィンドウでEnterを押すと回転開始、画像ウィンドウでEscを押すと終了します")
previewing = True


step1_cleared = False
step1_instruction_printed = False
step2_first_output_done = False

current_start_id = None

prev_id_positions = None

sequence_state = None
normal_pressure = NormalPressureControl()
marker_pause = None
pending_start_id = None
motion_reference = None

waiting_for_motion_result = False
motion_result_wait_start = 0

waiting_for_next_cycle = False
next_cycle_wait_start = 0

# 減圧指示が出た回数を基準にしたサイクル番号
sequence_number = 0

# 真下セル通過法の移動距離推定状態
boundary_tracker = None
latest_markers = []

# 動画版と同じ描画用テキスト状態
motion_result_text = ""

# 目標距離到達による停止かどうか
target_reached = False

# 同じ加圧・減圧セルの組み合わせで終了した内部サイクル数
stalled_cycle_count = 0
stall_cycle_limit = INITIAL_MAX_STALLED_CYCLES
initial_start_id = None
stall_reference_control = None

# 加圧・減圧セル停滞時の復帰動作状態
recovery_state = None

# 復帰加圧後の最適セル探索状態
recovery_search_state = None


try:
    while True:
        # Raspberry PiカメラからXRGB8888画像を取得
        captured_frame = picam2.capture_array()

        # 4チャンネル画像をOpenCV用BGR画像へ変換
        frame = cv2.cvtColor(
            captured_frame,
            cv2.COLOR_BGRA2BGR
        )

        processed_frame, markers, circularity, prev_id_positions = process_frame(
            frame,
            prev_id_positions
        )

        if previewing:
            show_marker_result(processed_frame)
            key = cv2.waitKey(1) & 0xFF
            if key == 27:
                log.reason = "プレビュー中にESCで中断"
                break
            if key not in (10, 13):
                # Raspberry Piの端末入力を描画を止めずに確認する。
                if not select.select([sys.stdin], [], [], 0)[0]:
                    continue
                if not sys.stdin.readline().endswith("\n"):
                    log.reason = "プレビュー中に端末入力が終了"
                    break

            log.start = time.monotonic()
            log.event("制御開始")
            try:
                hidas_sock = connect_hidas()
            except OSError as exc:
                log.event("TCP接続失敗", str(exc))
                raise RuntimeError(f"HIDASにTCP接続できませんでした: {exc}") from exc
            print("回転モード開始")
            previewing = False
            # 接続後の新しいフレームから制御と録画を開始する。
            continue

        latest_markers = markers
        log.count = len(markers)
        log.circularity = None if circularity is None else float(circularity)

        # 回転開始後は、真下を通過したセル区間を毎フレーム監視する。
        if step1_cleared:
            old_interval = None if boundary_tracker is None else boundary_tracker["stable_interval"]
            boundary_tracker = update_boundary_tracker(markers, boundary_tracker)

            # 毎フレーム、現在の累積移動距離を計算して目標距離と比較する。
            moved_intervals, current_distance_cm = calculate_boundary_distance(
                boundary_tracker
            )

            log.distance = None if current_distance_cm is None else abs(current_distance_cm)
            if boundary_tracker is not None and old_interval != boundary_tracker["stable_interval"]:
                new_interval = boundary_tracker["stable_interval"] + 1
                log.event("真下セル区間の初回確定" if old_interval is None else "真下セル区間の切替確定", f"区間{new_interval} / 累積{boundary_tracker['crossed_intervals']}区間")
            if current_distance_cm is not None:
                if abs(current_distance_cm) >= target_distance_cm:
                    target_reached = True

                    log.reason = "推定距離が目標に到達"
                    log.stage = "終了"
                    log.event("目標到達判定")
                    print(
                        f"目標距離に到達しました: "
                        f"目標={target_distance_cm:.2f} cm, "
                        f"現在={abs(current_distance_cm):.2f} cm"
                    )

                    # 目標到達フレームで直ちに全セルをIdleへ戻す。
                    if hidas_sock is not None:
                        print("全セルをアイドル状態にします")
                        log.command("終了","全セルにIdle指令")
                        send_all_idle()

                    break

        processed_frame = draw_motion_result(processed_frame, motion_result_text)

        if writer is not None:
            writer.write(processed_frame)

        display_frame = show_marker_result(processed_frame)

        if not step1_cleared:
            valid_marker_count = sum(
                1 for m in markers
                if m["assigned_id"] != -1
            )

            # 検出マーカーが5個未満の場合はHIDASとして扱わない
            if valid_marker_count < 16:
                if not step1_instruction_printed:
                    log.event("HIDAS検出待ち")
                    print("HIDASが見つかりません（検出マーカー16個未満）")
                    step1_instruction_printed = True

                cv2.imshow("marker result", display_frame)

                if cv2.waitKey(1) & 0xFF == 27:
                    log.reason = "ESCで中断"
                    break

                continue

            # 5個以上検出できた場合は、従来どおり円形度で加圧/回転開始を判断
            if circularity is None:
                cv2.imshow("marker result", display_frame)

                if cv2.waitKey(1) & 0xFF == 27:
                    log.reason = "ESCで中断"
                    break

                continue

            if circularity > CIRCULARITY_THRESHOLD:
                if step1_instruction_printed:
                    print("全セルをアイドル状態にします")
                    log.command("初期加圧","開始条件成立・全セルIdle")
                    send_all_idle()

                print("回転開始")
                log.rotation = log.elapsed()
                step1_cleared = True
            else:
                if not step1_instruction_printed:
                    print("HIDASを加圧してください")
                    log.command("初期加圧","全セルに加圧指令","1〜16")
                    send_cell_command(pressurize_cells=list(range(1, 17)))
                    step1_instruction_printed = True

                if cv2.waitKey(1) & 0xFF == 27:
                    log.reason = "ESCで中断"
                    break

                continue

        if not step2_first_output_done:
            current_start_id = find_initial_start_id(markers)

            if current_start_id is not None:
                initial_start_id = current_start_id
                sequence_number += 1
                sequence_state = start_new_sequence(
                    current_start_id,
                    sequence_number
                )
                motion_reference = capture_motion_reference(markers)

                step2_first_output_done = True

        if recovery_state is not None:
            recovery_finished = run_stall_recovery(recovery_state, markers)

            if recovery_finished:
                search_after = recovery_state["search_after"]
                recovery_state = None
                stalled_cycle_count = 0
                stall_reference_control = None

                # 復帰加圧後の最新画像から、現在の加圧・減圧セルを決める。
                recovery_start_id = find_initial_start_id(markers)
                if recovery_start_id is None:
                    recovery_start_id = current_start_id

                current_start_id = recovery_start_id
                if search_after:
                    recovery_search_state = start_recovery_search(current_start_id, markers)
                else:
                    sequence_number += 1
                    sequence_state = start_new_sequence(current_start_id, sequence_number)
                motion_reference = capture_motion_reference(markers)

        if recovery_search_state is not None:
            recovery_search_state, changed_start_id = run_recovery_search(
                recovery_search_state,
                markers,
            )

            if changed_start_id is not None:
                # 探索中に加圧・減圧セルが変化したら、
                # 新しい組み合わせで通常回転制御へ戻る。
                current_start_id = changed_start_id
                recovery_search_state = None
                stalled_cycle_count = 0
                stall_reference_control = None
                sequence_number += 1
                sequence_state = start_new_sequence(
                    current_start_id,
                    sequence_number,
                )
                motion_reference = capture_motion_reference(markers)

        normal_rotation = (
            sequence_state is not None
            and recovery_state is None
            and recovery_search_state is None
        )
        # 周回末の補助加圧中にマーカー復帰指令で上書きしない。
        if normal_rotation and normal_pressure.assist_phase is None:
            idle_id = idle_cell_id(current_start_id)
            detected = any(m["assigned_id"] == idle_id for m in markers)
            if marker_pause is None and not detected:
                marker_pause = pause_for_idle_marker(idle_id)

            if marker_pause is not None:
                now = time.monotonic()
                if not detected and now < marker_pause["deadline"]:
                    if cv2.waitKey(1) & 0xFF == 27:
                        log.reason = "ESCで中断"
                        break
                    continue

                # 圧力取得を伴う通常指令の前に単独加圧を止める。
                resumed = detected and now <= marker_pause["deadline"]
                reason = "再検出" if resumed else "タイムアウト"
                log.command("マーカー再検出待ち", reason + "・全セルIdle", idle_id)
                send_all_idle()
                if resumed:
                    duration = resume_after_idle_marker(sequence_state, marker_pause)
                    if waiting_for_motion_result:
                        motion_result_wait_start += duration
                    if waiting_for_next_cycle:
                        next_cycle_wait_start += duration
                else:
                    # 旧構成の周回待ち・次候補・停滞判定を破棄する。
                    current_start_id = idle_id
                    pending_start_id = None
                    waiting_for_motion_result = False
                    waiting_for_next_cycle = False
                    stalled_cycle_count = 0
                    stall_reference_control = None
                    sequence_number += 1
                    sequence_state = start_new_sequence(current_start_id, sequence_number)
                    motion_reference = capture_motion_reference(markers)
                marker_pause = None

        if normal_rotation and not waiting_for_motion_result and not waiting_for_next_cycle:
            sequence_state, one_cycle_finished = run_pressurize_sequence(sequence_state)
        else:
            one_cycle_finished = False

        if one_cycle_finished:
            # 内部の加圧セル列を1周した時点の最新角度から、次の開始セル候補を決める
            latest_start_id = find_initial_start_id(markers)

            if latest_start_id is not None and latest_start_id != current_start_id:
                jump = cell_distance_circular(current_start_id, latest_start_id)

                if jump < MAX_START_ID_JUMP:
                    pending_start_id = latest_start_id

            # 次に使用する開始セルを基準に、加圧・減圧セルの組み合わせを作る。
            # サイクル終了時に新しい開始セルが見つかった場合は、
            # その新しい組み合わせを使って停滞判定する。
            control_start_id = (
                pending_start_id
                if pending_start_id is not None
                else current_start_id
            )
            control_pressurize, control_depressurize = make_cells_from_start_id(
                control_start_id
            )
            current_control = (
                tuple(control_pressurize),
                tuple(control_depressurize),
            )

            if stall_reference_control is None:
                stall_reference_control = current_control
                stalled_cycle_count = 1
            elif current_control == stall_reference_control:
                stalled_cycle_count += 1
            else:
                print("加圧・減圧セルが更新されました")
                stall_reference_control = current_control
                stalled_cycle_count = 1

            # 同じ構成での復帰では上限を維持し、構成変更後は初期値に戻さない。
            if current_start_id != initial_start_id or control_start_id != initial_start_id:
                stall_cycle_limit = MAX_STALLED_CYCLES

            log.event("加圧セル列を1周", f"同じP/N構成 {stalled_cycle_count}/{stall_cycle_limit}")
            print(
                f"同じ加圧・減圧セルでの経過サイクル数: "
                f"{stalled_cycle_count}/{stall_cycle_limit}"
            )

            if stalled_cycle_count >= stall_cycle_limit:
                log.recovery += 1
                log.stage = "停滞判定"
                log.event("停滞判定",f"同じP/N構成 {stalled_cycle_count}サイクル")
                normal_pressure = NormalPressureControl()
                recovery_state = start_stall_recovery(sequence_state, markers, stalled_cycle_count)
                waiting_for_motion_result = False
                waiting_for_next_cycle = False
                pending_start_id = None
                continue

            waiting_for_motion_result = True
            motion_result_wait_start = time.monotonic()

        if waiting_for_motion_result:
            now = time.monotonic()

            if now - motion_result_wait_start >= COMMAND_INTERVAL_SEC:
                print_motion_result(markers, motion_reference)
                print_boundary_distance(boundary_tracker, label="回転開始から現在まで")

                motion_reference = capture_motion_reference(markers)

                waiting_for_motion_result = False
                waiting_for_next_cycle = True
                next_cycle_wait_start = time.monotonic()

        if waiting_for_next_cycle:
            now = time.monotonic()

            if now - next_cycle_wait_start >= COMMAND_INTERVAL_SEC:
                if pending_start_id is not None:
                    current_start_id = pending_start_id
                    sequence_number += 1
                    sequence_state = start_new_sequence(
                        current_start_id,
                        sequence_number
                    )
                    pending_start_id = None

                waiting_for_next_cycle = False

        if normal_rotation and marker_pause is None:
            normal_pressure.update()

        if cv2.waitKey(1) & 0xFF == 27:
            log.reason = "ESCで中断"
            break

except KeyboardInterrupt:
    log.reason = "Ctrl+Cで中断"
    log.event("中断",log.reason)
    print("\nCtrl+Cによる中断を受け付けました")
    print_boundary_distance(boundary_tracker, label="中断時点")

finally:
    # ESC・Ctrl+C・例外終了のいずれでも最終結果を表示する。
    record_error = sys.exc_info()[1]
    if record_error is not None:
        log.reason = f"{type(record_error).__name__}: {record_error}"
        log.event("異常終了",log.reason)
    print_boundary_distance(boundary_tracker, label="終了時点")

    # 終了前に、加圧・減圧中のセルをすべてIdleへ戻す。
    # 目標到達時は到達フレームですでにIdle送信済みなので二重送信しない。
    if hidas_sock is not None and not target_reached:
        try:
            print("全セルをアイドル状態にします")
            log.command("終了","全セルにIdle指令")
            send_all_idle()
        except Exception as exc:
            log.event("終了時Idle送信失敗",str(exc))
            print(f"終了時のIdle送信に失敗しました: {exc}")

    picam2.stop()

    if writer is not None:
        writer.release()

    cv2.destroyAllWindows()

    if hidas_sock is not None:
        try:
            hidas_sock.close()
        except OSError:
            pass

