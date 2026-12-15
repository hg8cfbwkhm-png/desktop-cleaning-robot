import argparse
import heapq
import os
from pathlib import Path
import ctypes
import time
import math
import numpy as np
try:
    import cv2
except ImportError:
    cv2 = None

# ======================== 【YOLO 模型配置】 ========================
YOLO_MODEL_PATH = os.environ.get("YOLO_MODEL_PATH", str(Path(__file__).resolve().parent / "../YOLO/yolov8n.pt"))
CONF_THRESHOLD = 0.3
# 需要检测的 COCO 类别ID：39=瓶子, 46=香蕉
ALLOW_CLASSES = [39, 46]
CLASS_NAMES = {
    39: "Bottle",
    46: "Banana",
}

# ======================== 【1】视觉识别参数 ========================
mtx = np.array([
    [491.64971496, 0., 321.91498921],
    [0., 494.1249109, 173.21789748],
    [0., 0., 1.]
])
dist = np.array([[0.01494057, 0.04981607, -0.0442596, -0.01432666, -0.15489246]])
Z_depth_mm = 480

CALIB_OFFSET_X = -6
CALIB_OFFSET_Y = 30

fx = mtx[0, 0]
fy = mtx[1, 1]
cx = mtx[0, 2]
cy = mtx[1, 2]

def pixel2camera(u, v):
    X = (u - cx) * Z_depth_mm / fx
    Y = (v - cy) * Z_depth_mm / fy
    return X, Y

def pixel2camera_with_calib(u, v):
    X_mm, Y_mm = pixel2camera(u, v)
    X_cm = X_mm / 10.0 + CALIB_OFFSET_X
    Y_cm = Y_mm / 10.0 + CALIB_OFFSET_Y
    return X_cm, Y_cm

# ---------- YOLO 检测瓶子+香蕉，返回字典 {class_id: (X_cm, Y_cm)} ----------
def find_yolo_objects(frame, model):
    results = model(frame, classes=ALLOW_CLASSES, conf=CONF_THRESHOLD, verbose=False)
    boxes = results[0].boxes
    annotated = results[0].plot()
    objects = {}
    scores = {}
    if boxes is not None and len(boxes) > 0:
        cls_ids = boxes.cls.int().tolist()
        for i, cls_id in enumerate(cls_ids):
            if cls_id not in ALLOW_CLASSES:
                continue
            box = boxes[i]
            score = float(box.conf.item())
            if score <= scores.get(cls_id, -1):
                continue
            scores[cls_id] = score
            x1, y1, x2, y2 = map(int, box.xyxy[0].tolist())
            cx_pix = (x1 + x2) // 2
            cy_pix = (y1 + y2) // 2
            X_cm, Y_cm = pixel2camera_with_calib(cx_pix, cy_pix)
            objects[cls_id] = (X_cm, Y_cm)
            cv2.circle(annotated, (cx_pix, cy_pix), 5, (0, 255, 255), -1)
            cv2.putText(annotated, f"{CLASS_NAMES[cls_id]}: ({X_cm:.1f},{Y_cm:.1f})",
                        (x1, y1-10), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0,255,255), 2)
    return objects, annotated

# ---------- HSV 检测紫色瓶盖 ----------
def find_purple_cap(frame, display=None, centers=None):
    hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
    lower_purple = np.array([150, 100, 40])
    upper_purple = np.array([170, 255, 100])
    mask = cv2.inRange(hsv, lower_purple, upper_purple)
    mask = cv2.erode(mask, None, iterations=1)
    mask = cv2.dilate(mask, None, iterations=2)
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    frame = frame.copy() if display is None else display
    first = None
    for cnt in sorted(contours, key=cv2.contourArea, reverse=True):
        if cv2.contourArea(cnt) > 200:
            x, y, w, h = cv2.boundingRect(cnt)
            cx, cy = x + w//2, y + h//2
            cv2.rectangle(frame, (x, y), (x+w, y+h), (255, 0, 255), 2)
            cv2.circle(frame, (cx, cy), 5, (0, 255, 0), -1)
            cv2.putText(frame, "Purple Cap", (x, y-10), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 0, 255), 2)
            if first is None:
                first = (cx, cy)
            if centers is not None:
                centers.append((cx, cy))
    return first, frame

# ---------- HSV 检测蓝色瓶盖 ----------
def find_blue_cap(frame, display=None, centers=None):
    hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
    lower_blue = np.array([90, 100, 80])
    upper_blue = np.array([120, 255, 255])
    mask = cv2.inRange(hsv, lower_blue, upper_blue)
    mask = cv2.erode(mask, None, iterations=1)
    mask = cv2.dilate(mask, None, iterations=2)
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    frame = frame.copy() if display is None else display
    first = None
    for cnt in sorted(contours, key=cv2.contourArea, reverse=True):
        if cv2.contourArea(cnt) > 150:
            x, y, w, h = cv2.boundingRect(cnt)
            cx, cy = x + w//2, y + h//2
            cv2.rectangle(frame, (x, y), (x+w, y+h), (255, 0, 0), 2)
            cv2.circle(frame, (cx, cy), 5, (0, 255, 0), -1)
            cv2.putText(frame, "Blue Cap", (x, y-10), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 0, 0), 2)
            if first is None:
                first = (cx, cy)
            if centers is not None:
                centers.append((cx, cy))
    return first, frame

# ======================== 【2】机械臂参数配置 ========================
H_BASE = 8.5
L1, L2, L3 = 27.4, 9.0, 25
OFFSETS = {0: 160.0, 4: 25.0, 7: 120.0, 12: 90.0}
MOVE_SPEED = 20.0
MIN_MOVE_TIME = 0.5
STEP_INTERVAL = 0.01
SERVO_CONFIG = {
    0: {'range': 180, 'limit': (0, 180)},
    4: {'range': 180, 'limit': (10, 170)},
    7: {'range': 180, 'limit': (0, 180)},
    12: {'range': 270, 'limit': (0, 270)},
}
CHANNELS = [0, 4, 7, 12]

# ======================== 【3】硬件驱动层 ========================
DLL_PATH = os.environ.get("CH347_DLL", str(Path(__file__).resolve().with_name("CH347DLLA64.DLL")))
PCA9685_ADDR = 0x40
DEV_INDEX = 0
ch347 = None
HARDWARE = False

def open_device():
    global ch347
    driver = ctypes.WinDLL(DLL_PATH)
    driver.CH347OpenDevice.restype = ctypes.c_void_p
    driver.CH347StreamI2C.restype = ctypes.c_bool
    handle = driver.CH347OpenDevice(DEV_INDEX)
    if handle in (None, ctypes.c_void_p(-1).value):
        raise RuntimeError("无法打开CH347设备")
    ch347 = driver
    if not ch347.CH347I2C_Set(DEV_INDEX, 1) or not init_pca9685():
        raise RuntimeError("硬件初始化失败")

def i2c_write(reg, data):
    addr_byte = (PCA9685_ADDR << 1)
    if isinstance(data, int):
        data = [data]
    buf = bytes([addr_byte, reg] + data)
    if not ch347.CH347StreamI2C(DEV_INDEX, len(buf), buf, 0, None):
        raise OSError(f"I2C写入失败: {reg:#04x}")
    return True

def i2c_read(reg, length=1):
    write_buf = bytes([(PCA9685_ADDR << 1), reg])
    read_buf = ctypes.create_string_buffer(length)
    if ch347.CH347StreamI2C(DEV_INDEX, len(write_buf), write_buf, length, read_buf):
        return read_buf.raw[:length]
    return None

def init_pca9685():
    mode1 = i2c_read(0x00)
    if not mode1:
        return False
    i2c_write(0x00, mode1[0] | 0x10)
    prescale = int(round(25e6 / (4096 * 50)) - 1)
    i2c_write(0xFE, prescale)
    i2c_write(0x00, (mode1[0] & ~0x10) | 0xa0)
    time.sleep(0.005)
    return True

def angles_ok(angles):
    return len(angles) == len(CHANNELS) and all(
        math.isfinite(a) and SERVO_CONFIG[ch]['limit'][0] <= a <= SERVO_CONFIG[ch]['limit'][1]
        for ch, a in zip(CHANNELS, angles)
    )

def set_servo_angle(channel, angle):
    cfg = SERVO_CONFIG.get(channel)
    if not cfg['limit'][0] <= angle <= cfg['limit'][1]:
        raise ValueError(f"通道{channel}目标角超限: {angle:.2f}°")
    if not HARDWARE:
        return
    pulse_ms = 0.5 + (angle / cfg['range']) * 2.0
    off_val = int((pulse_ms / 20.0) * 4096)
    base_reg = 0x06 + channel * 4
    i2c_write(base_reg, [0, 0, off_val & 0xFF, off_val >> 8])

def set_servo_angles_sync(current_angles, target_angles):
    if not angles_ok(current_angles) or not angles_ok(target_angles):
        raise ValueError("关节角度超限，取消动作")
    if not HARDWARE:
        return
    deltas = [abs(target_angles[i] - current_angles[i]) for i in range(4)]
    max_delta = max(deltas)
    if max_delta == 0:
        return
    move_time = max(MIN_MOVE_TIME, max_delta / MOVE_SPEED)
    steps = max(20, int(move_time / STEP_INTERVAL))
    actual_step_time = move_time / steps
    step_angles = [(target_angles[i] - current_angles[i]) / steps for i in range(4)]
    print(f"🐢 慢速运动: 预计耗时 {move_time:.1f}s")
    for step in range(1, steps + 1):
        for i, ch in enumerate(CHANNELS):
            intermediate_angle = current_angles[i] + step_angles[i] * step
            set_servo_angle(ch, target_angles[i] if step == steps else intermediate_angle)
        time.sleep(actual_step_time)

# ======================== 【4】运动学核心层 ========================
def forward_kinematics(current_angles):
    b = math.radians(250 - current_angles[0])
    a1 = math.radians(current_angles[1] + OFFSETS[4] + 4)
    a2 = math.radians(60 - current_angles[2])
    theta = a1 + a2
    r_arm = L1 * math.cos(a1) + L2 * math.cos(theta)
    z_arm = H_BASE + L1 * math.sin(a1) + L2 * math.sin(theta)
    r_tip = r_arm + L3 * math.sin(theta)
    z_tip = z_arm - L3 * math.cos(theta)
    x = r_tip * math.cos(b)
    y = r_tip * math.sin(b)
    return np.array([x, y, z_tip])

def solve_ik(target_xyz, keep_end_horizontal=True):
    x, y, z_des = target_xyz
    if not all(map(math.isfinite, target_xyz)) or math.hypot(x, y) < 1e-8:
        raise ValueError("目标坐标异常或底座方向不确定")
    theo_rad_base = math.atan2(y, x)
    A = math.sqrt(x**2 + y**2)
    B = z_des - H_BASE
    P = L2 * A - L3 * B
    Q = L2 * B + L3 * A
    D = A**2 + B**2 + L2**2 + L3**2 - L1**2
    R = D / 2.0
    norm = math.hypot(P, Q)
    if norm == 0:
        raise ValueError("运动学奇异")
    cos_val = R / norm
    if abs(cos_val) > 1 + 1e-9:
        raise ValueError("目标点不可达")
    cos_val = max(-1.0, min(1.0, cos_val))
    phi = math.atan2(Q, P)
    solutions = []
    for sign in [-1, 1]:
        theta = phi + sign * math.acos(cos_val)
        Cx = A - (L2 * math.cos(theta) + L3 * math.sin(theta))
        Cy = B - (L2 * math.sin(theta) - L3 * math.cos(theta))
        if abs(math.hypot(Cx, Cy) - L1) > 0.01:
            continue
        a1 = math.atan2(Cy, Cx)
        a2 = theta - a1
        a2 = math.atan2(math.sin(a2), math.cos(a2))
        solutions.append((a1, theta, a2))
    if not solutions:
        raise RuntimeError("目标点不可达")
    for a1_final, theta_final, a2_final in solutions:
        deg_base = (250 - math.degrees(theo_rad_base)) % 360
        deg_arm1 = math.degrees(a1_final) - OFFSETS[4] - 4
        deg_arm2 = -math.degrees(a2_final) + 60
        deg_end = 130
        angles = [deg_base, deg_arm1, deg_arm2, deg_end]
        if angles_ok(angles) and math.dist(forward_kinematics(angles), target_xyz) < 1e-5:
            return angles
    raise ValueError("目标点超出舵机限位或正逆解不一致")

# ======================== 【5】动作指令层 ========================
def move_to_pos(x, y, z, current_angles, keep_end_horizontal=True):
    print(f"\n🎯 目标坐标: X={x:.1f}cm, Y={y:.1f}cm, Z={z:.1f}cm")
    target_angles = solve_ik([x, y, z], keep_end_horizontal)
    print(f"📐 目标角度: 底座={target_angles[0]:.1f}°, 大臂={target_angles[1]:.1f}°, 小臂={target_angles[2]:.1f}°, 末端={target_angles[3]:.1f}°")
    set_servo_angles_sync(current_angles, target_angles)
    return target_angles

def go_home(current_angles):
    print("\n🏠 返回Home位置...")
    home_angles = [OFFSETS[0], OFFSETS[4], OFFSETS[7], OFFSETS[12]]
    set_servo_angles_sync(current_angles, home_angles)
    return home_angles

GRID_CM = 1.0
CAP_RADIUS_CM = 1.0
CLEARANCE_CM = 1.0

def path_clear(p, q, obstacles):
    dx, dy = q[0] - p[0], q[1] - p[1]
    length_sq = dx*dx + dy*dy
    for x, y in obstacles:
        t = ((x-p[0])*dx + (y-p[1])*dy) / length_sq if length_sq else 0
        t = min(1.0, max(0.0, t))
        if math.hypot(p[0]+dx*t-x, p[1]+dy*t-y) <= CAP_RADIUS_CM + CLEARANCE_CM:
            return False
    return True

def check_segment(a, b, obstacles):
    steps = max(1, math.ceil(max(abs(i-j) for i, j in zip(a, b)) / 0.5))
    prev = forward_kinematics(a)
    for k in range(1, steps+1):
        angles = [i + (j-i)*k/steps for i, j in zip(a, b)]
        pos = forward_kinematics(angles)
        if not path_clear(prev, pos, obstacles):
            return False
        prev = pos
    return True

def astar_path(start, goal, obstacles):
    if any(len(p) != 2 or not all(map(math.isfinite, p)) for p in [start, goal, *obstacles]):
        raise ValueError("坐标无效")
    if not all(path_clear(p, p, obstacles) for p in (start, goal)):
        raise ValueError("起点或终点被障碍物占用")
    end = tuple(round((g-s)/GRID_CM) for s, g in zip(start, goal))

    def point(cell):
        return (start[0]+cell[0]*GRID_CM, start[1]+cell[1]*GRID_CM)

    if math.dist(point(end), goal) > 1e-6:
        raise ValueError("横扫距离必须是网格间距的整数倍")

    cache = {}
    def valid_angles(cell):
        if cell not in cache:
            x, y = point(cell)
            cache[cell] = None
            if y >= 0 and math.hypot(x, y) <= L1 + L2 and path_clear((x,y), (x,y), obstacles):
                try:
                    cache[cell] = solve_ik((x, y, 0.0))
                except (ValueError, RuntimeError):
                    pass
        return cache[cell]

    def heuristic(cell):
        return abs(cell[0]-end[0]) + abs(cell[1]-end[1])

    origin = (0, 0)
    if valid_angles(origin) is None or valid_angles(end) is None:
        raise ValueError("横扫起点或终点不可达")
    queue = [(heuristic(origin), 0, origin)]
    costs = {origin: 0}
    parent = {}
    while queue:
        _, steps, cell = heapq.heappop(queue)
        if steps != costs[cell]:
            continue
        if cell == end:
            path = [point(cell)]
            while cell != origin:
                cell = parent[cell]
                path.append(point(cell))
            return path[::-1]
        x, y = cell
        for nxt in ((x+1,y), (x-1,y), (x,y+1), (x,y-1)):
            if steps + 1 >= costs.get(nxt, math.inf) or valid_angles(nxt) is None:
                continue
            if not path_clear(point(cell), point(nxt), obstacles):
                continue
            if obstacles and not check_segment(cache[cell], cache[nxt], obstacles):
                continue
            costs[nxt] = steps + 1
            parent[nxt] = cell
            heapq.heappush(queue, (steps + 1 + heuristic(nxt), steps + 1, nxt))
    raise ValueError("没有可行的横扫路径")

def execute_pick_and_place(start_x_cm, start_y_cm, curr_angles, purple_coord=None):
    print("\n" + "=" * 50)
    print(f"🎯 目标位置: X={start_x_cm:.1f}cm, Y={start_y_cm:.1f}cm")
    if purple_coord is None:
        obstacles = []
    elif len(purple_coord) == 2 and all(np.isscalar(v) for v in purple_coord):
        obstacles = [purple_coord]
    else:
        obstacles = list(purple_coord)

    # 沿 X 轴平移（横扫），避开紫色物体
    TRANSLATE_X = 10.0
    new_X = start_x_cm + TRANSLATE_X
    target_Y = 10.0
    try:
        path = astar_path((start_x_cm, start_y_cm), (new_X, start_y_cm), obstacles)
        start_angles = solve_ik((*path[0], 0.0))
        last_angles = solve_ik((*path[-1], 0.0))
        end_angles = solve_ik((new_X, target_Y, 0.0))
        if not check_segment(curr_angles, start_angles, obstacles):
            raise ValueError("接近目标的路径受阻")
        if not path_clear(path[-1], (new_X, target_Y), obstacles) or not check_segment(last_angles, end_angles, obstacles):
            raise ValueError("Y轴移动路径受阻")
        safe = end_angles.copy()
        safe[1] = 30.0
        if not check_segment(end_angles, safe, obstacles) or not check_segment(safe, [OFFSETS[i] for i in CHANNELS], obstacles):
            raise ValueError("回位路径受阻")
    except (ValueError, RuntimeError) as e:
        print(f"⚠️ 取消动作: {e}")
        return curr_angles

    print(f"A* 横扫路径：{len(path)-1} 步，{(len(path)-1)*GRID_CM:.1f} cm")
    print("🚀 正在移动到目标位置...")
    curr_angles = move_to_pos(start_x_cm, start_y_cm, 0.0, curr_angles)
    if HARDWARE:
        time.sleep(0.5)
    for x, y in path[1:]:
        curr_angles = move_to_pos(x, y, 0.0, curr_angles)

    # 沿Y轴一次性移动到 Y=10 cm
    print(f"🔄 沿Y轴一次性移动到 Y={target_Y:.1f}cm (Z=0.0cm)")
    curr_angles = move_to_pos(new_X, target_Y, 0.0, curr_angles)

    # 安全回位
    print("\n🆙 设置大臂到安全角度（30°）...")
    safe_angles = curr_angles.copy()
    safe_angles[1] = 30.0
    safe_angles[1] = max(SERVO_CONFIG[4]['limit'][0], min(safe_angles[1], SERVO_CONFIG[4]['limit'][1]))
    set_servo_angles_sync(curr_angles, safe_angles)
    if HARDWARE:
        time.sleep(0.5)
    curr_angles = go_home(safe_angles)

    print("✅ 动作完成，已返回Home位置")
    return curr_angles

# ======================== 【6】主程序 ========================
if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--hardware", action="store_true", help="连接实际机械臂，需先核对标定、限位及初始姿态")
    mode.add_argument("--demo", action="store_true", help="离线路径演示")
    args = parser.parse_args()
    HARDWARE = args.hardware
    if not HARDWARE:
        print("🔎 模拟模式：只计算动作，不发送舵机指令")
    if args.demo:
        demo_start = (-22.0, 16.0)
        demo_path = astar_path(demo_start, (-12.0, 16.0), [(-17.0, 16.0)])
        print("A* 路径（cm）:", demo_path)
        print(f"横扫距离: {(len(demo_path)-1)*GRID_CM:.1f} cm")
        raise SystemExit(0)
    if cv2 is None:
        raise SystemExit("请安装 opencv-python，或使用 --demo")
    from ultralytics import YOLO

    print("="*50)
    print("🔧 坐标偏差修正配置:")
    print(f"   X方向修正: {CALIB_OFFSET_X:.1f} cm")
    print(f"   Y方向修正: {CALIB_OFFSET_Y:.1f} cm")
    print("="*50)

    print("🚀 正在加载 YOLO 模型...")
    yolo_model = YOLO(YOLO_MODEL_PATH)
    print("✅ YOLO 模型加载完成")

    curr_angles = [OFFSETS[0], OFFSETS[4], OFFSETS[7], OFFSETS[12]]
    init_p = forward_kinematics(curr_angles)
    print(f"🏠 机械臂初始位置: X={init_p[0]:.1f}cm, Y={init_p[1]:.1f}cm, Z={init_p[2]:.1f}cm")
    print("="*50)

    cap = cv2.VideoCapture(0, cv2.CAP_DSHOW) if os.name == "nt" else cv2.VideoCapture(0)
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
    if not cap.isOpened():
        print("❌ 无法打开摄像头")
        cap.release()
        raise SystemExit(1)

    print("\n🎥 摄像头已启动 - 实时监测模式")
    print("  画面中会实时显示检测框和坐标")
    print("按 's' - 移动到瓶子")
    print("按 'b' - 移动到香蕉")
    print("按 'a' - 移动到紫色瓶盖")
    print("按 'd' - 移动到蓝色瓶盖（自动避让紫色）")
    print("按 'h' - 回到Home位置")
    print("按 'c' - 显示偏差修正值")
    print("按 'q' - 退出程序")
    print("="*50)

    last_objects = {}       # {39: (X,Y), 46: (X,Y)}
    last_purple_coord = None
    last_blue_coord = None

    try:
        if HARDWARE:
            open_device()
        while True:
            ret, frame = cap.read()
            if not ret:
                print("⚠️ 视频帧获取失败，重试...")
                continue

            if frame.shape[:2] != (480, 640):
                raise RuntimeError("摄像头分辨率与标定不符，要求640×480")
            frame = cv2.undistort(frame, mtx, dist)

            # YOLO 检测瓶子+香蕉
            objects, display_frame = find_yolo_objects(frame, yolo_model)
            last_objects = objects

            # 显示YOLO检测到的物体坐标
            y_offset = 30
            for cls_id, (X_cm, Y_cm) in objects.items():
                name = CLASS_NAMES[cls_id]
                cv2.putText(display_frame, f"{name}: ({X_cm:.1f}, {Y_cm:.1f})cm",
                            (10, y_offset), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0,255,0), 2)
                y_offset += 25

            # 检测紫色瓶盖
            purple_centers = []
            center_purple, display_frame = find_purple_cap(frame, display_frame, purple_centers)
            purple_coords = [pixel2camera_with_calib(*p) for p in purple_centers]
            if center_purple is not None:
                u, v = center_purple
                X_cm, Y_cm = pixel2camera_with_calib(u, v)
                last_purple_coord = (X_cm, Y_cm)
                cv2.putText(display_frame, f"Purple Cap: ({X_cm:.1f}, {Y_cm:.1f})cm",
                            (10, y_offset), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0,255,0), 2)
                y_offset += 25
            else:
                last_purple_coord = None
                cv2.putText(display_frame, "Purple Cap: None", (10, y_offset),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0,0,255), 2)
                y_offset += 25

            # 检测蓝色瓶盖
            center_blue, display_frame = find_blue_cap(frame, display_frame)
            if center_blue is not None:
                u, v = center_blue
                X_cm, Y_cm = pixel2camera_with_calib(u, v)
                last_blue_coord = (X_cm, Y_cm)
                cv2.putText(display_frame, f"Blue Cap: ({X_cm:.1f}, {Y_cm:.1f})cm",
                            (10, y_offset), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0,255,0), 2)
                y_offset += 25
            else:
                last_blue_coord = None
                cv2.putText(display_frame, "Blue Cap: None", (10, y_offset),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0,0,255), 2)
                y_offset += 25

            # 显示偏差修正
            cv2.putText(display_frame, f"Offset: X+{CALIB_OFFSET_X:.1f} Y+{CALIB_OFFSET_Y:.1f}",
                        (10, y_offset+10), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255,255,0), 1)

            # 按键提示（精简为四个）
            cv2.putText(display_frame, "s:bottle b:banana a:purple d:blue(avoid purple) h:home c:calib q:quit",
                        (10, display_frame.shape[0]-10), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255,255,255), 1)

            cv2.imshow("4-Key Control: Bottle/Banana/Purple/Blue", display_frame)

            key = cv2.waitKey(1) & 0xFF
            if key == ord('q'):
                break
            elif key == ord('h'):
                curr_angles = go_home(curr_angles)
            elif key == ord('c'):
                print("\n" + "="*50)
                print(f"🔧 当前偏差修正: X={CALIB_OFFSET_X:.1f}cm, Y={CALIB_OFFSET_Y:.1f}cm")
                print("="*50)
            elif key == ord('s'):   # 瓶子
                if 39 in last_objects:
                    X_cm, Y_cm = last_objects[39]
                    print(f"\n🎯 使用瓶子坐标: X={X_cm:.1f}cm, Y={Y_cm:.1f}cm")
                    curr_angles = execute_pick_and_place(X_cm, Y_cm, curr_angles, purple_coords)
                else:
                    print("\n⚠️ 未检测到瓶子")
            elif key == ord('b'):   # 香蕉
                if 46 in last_objects:
                    X_cm, Y_cm = last_objects[46]
                    print(f"\n🎯 使用香蕉坐标: X={X_cm:.1f}cm, Y={Y_cm:.1f}cm")
                    curr_angles = execute_pick_and_place(X_cm, Y_cm, curr_angles, purple_coords)
                else:
                    print("\n⚠️ 未检测到香蕉")
            elif key == ord('a'):   # 紫色瓶盖
                if last_purple_coord is not None:
                    X_cm, Y_cm = last_purple_coord
                    print(f"\n🎯 使用紫色瓶盖坐标: X={X_cm:.1f}cm, Y={Y_cm:.1f}cm")
                    curr_angles = execute_pick_and_place(X_cm, Y_cm, curr_angles, purple_coords[1:])
                else:
                    print("\n⚠️ 未检测到紫色瓶盖")
            elif key == ord('d'):   # 蓝色瓶盖（需避让紫色）
                if last_blue_coord is not None:
                    X_cm, Y_cm = last_blue_coord
                    print(f"\n🎯 使用蓝色瓶盖坐标: X={X_cm:.1f}cm, Y={Y_cm:.1f}cm")
                    curr_angles = execute_pick_and_place(X_cm, Y_cm, curr_angles, purple_coords)
                else:
                    print("\n⚠️ 未检测到蓝色瓶盖")

    except KeyboardInterrupt:
        print("\n⚠️ 程序被手动停止")
    except Exception as e:
        print(f"\n❌ 运行错误: {e}")
        import traceback
        traceback.print_exc()
        raise SystemExit(1)
    finally:
        cap.release()
        cv2.destroyAllWindows()
        if ch347 is not None:
            ch347.CH347CloseDevice(DEV_INDEX)
        print("🔌 设备已安全关闭")
