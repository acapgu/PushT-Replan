"""
Push-T 的末段几何控制器。流匹配先把物块推到目标附近，随后根据位姿误差规划短推。
使用 gym-pusht 0.1.8 的已知几何和推动器动力学，无需读取未来状态或试跑候选轨迹。
"""

from collections import deque

import numpy as np


HANDOVER = 0.70
RADIUS = 15.0
CENTER = np.array([0.0, 45.0])
INERTIA = 3000.0
ANGLE_SCALE = 55.0
GOAL_ANGLE = np.pi / 4

# T 形由横梁和竖杆组成。每行依次是局部坐标系的左、上、右、下边界。
RECTANGLES = np.array([
    [-60, 0, 60, 30],
    [-15, 30, 15, 120],
])

# 在轮廓外围预留转弯点。推动器中心与物块之间留出半径 15 和额外 7 像素。
CORNERS = np.array([
    [-82, -22], [82, -22], [82, 52], [37, 52],
    [37, 142], [-37, 142], [-37, 52], [-82, 52],
])


def rotation(angle):
    """输入弧度角，返回从物块局部坐标系到世界坐标系的二维旋转矩阵。"""
    c = np.cos(angle)
    s = np.sin(angle)
    return np.array([[c, -s], [s, c]])


# 环境的 (256, 256) 是目标局部原点，计算平移误差时要对齐质心。
GOAL_CENTER = np.array([256.0, 256.0]) + rotation(GOAL_ANGLE) @ CENTER


def make_contacts():
    """
    按 T 形轮廓采样接触位置，无需外部输入。
    返回两个 (N, 2) 数组，分别为接触时的推动器圆心和指向物块内部的单位推力方向。
    """
    points = []
    # 1. 横梁上、下边缘。横梁下方的中间部分被竖杆挡住。
    for x in range(-56, 57, 8):
        points.append((x, -15, 0, 1))
        if abs(x) >= 32:
            points.append((x, 45, 0, -1))

    # 2. 横梁和竖杆的侧面，以及竖杆末端。
    for side in (-1, 1):
        for y in (2, 15, 28):
            points.append((side * 75, y, -side, 0))
        for y in range(49, 120, 7):
            points.append((side * 30, y, -side, 0))
    for x in (-13, 0, 13):
        points.append((x, 135, 0, -1))

    # 3. 在六个凸角周围采样斜推方向，允许一次推动同时调整平移和转角。
    for side in (-1, 1):
        for x, y, vertical in [(60, 0, -1), (60, 30, 1), (15, 120, 1)]:
            for degrees in range(15, 90, 15):
                angle = np.radians(degrees)
                nx = -side * np.cos(angle)
                ny = -vertical * np.sin(angle)
                px = side * x - RADIUS * nx
                py = y - RADIUS * ny
                points.append((px, py, nx, ny))

    contacts = np.asarray(points, dtype=float)
    return contacts[:, :2], contacts[:, 2:]


POSITIONS, NORMALS = make_contacts()


def choose_push(error):
    """
    输入局部坐标系下的误差 (dx, dy, 加权角度差)。
    返回推动器的接触位置 (2,)、推力方向 (2,) 和本轮短推距离（像素）。
    """
    # 1. 同一方向下，越偏离质心的推力通常产生越大的旋转。二维叉积给出带符号力臂。
    offset = POSITIONS - CENTER
    lever = offset[:, 0] * NORMALS[:, 1] - offset[:, 1] * NORMALS[:, 0]
    angular_motion = lever / INERTIA
    # 用一个典型半径把弧度换算到像素量级，便于与平移误差一起比较。
    motions = np.column_stack([NORMALS, ANGLE_SCALE * angular_motion])

    # 2. 将期望位姿变化投影到各个候选方向。只能推，不能把物块拉回来。
    projection = motions @ error
    squared_length = np.sum(motions ** 2, axis=1)
    amounts = np.maximum(0.0, projection / squared_length)
    predicted = motions * amounts[:, None]
    residual = np.linalg.norm(error - predicted, axis=1)
    best = int(np.argmin(residual))

    # 3. 接触点随转动也会移动。保留少量余量，短推结束后再根据真实反馈修正。
    travel = amounts[best] * (1 + lever[best] ** 2 / INERTIA)
    length = min(16.0, 0.9 * travel)
    return POSITIONS[best], NORMALS[best], length


def rectangle_offsets(points):
    """输入局部坐标 (..., 2)，返回两个矩形最近点到输入点的向量 (..., 2, 2)。"""
    expanded = points[..., None, :]
    nearest = np.clip(expanded, RECTANGLES[:, :2], RECTANGLES[:, 2:])
    return expanded - nearest


def find_route(start, end):
    """
    输入局部坐标中的起点和接近点，各为 (2,)。
    离散检查直线路段是否会碰到 T 形，再用 Dijkstra 最短路返回途经点列表，包含终点。
    """
    nodes = np.vstack([start, CORNERS, end])
    count = len(nodes)
    # 每对节点只检查一次。沿每条线段等距采样，保留额外的碰撞余量。
    left, right = np.triu_indices(count, 1)
    segments = nodes[right] - nodes[left]
    fractions = np.linspace(0, 1, 42)
    samples = nodes[left, None, :] + segments[:, None, :] * fractions[None, :, None]
    offsets = rectangle_offsets(samples)
    distances = np.linalg.norm(offsets, axis=-1)
    shortest = distances.min(axis=(1, 2))
    clear = shortest >= RADIUS + 0.3

    lengths = np.linalg.norm(segments, axis=1)
    edges = np.full((count, count), np.inf)
    edges[left[clear], right[clear]] = lengths[clear]
    edges = np.minimum(edges, edges.T)

    # 每轮选出尚未访问的最近节点，尝试经过它到达其他节点。
    costs = np.full(count, np.inf)
    costs[0] = 0
    parent = np.zeros(count, dtype=int)
    visited = np.zeros(count, dtype=bool)
    for _ in range(count):
        available = np.where(visited, np.inf, costs)
        current = int(np.argmin(available))
        if not np.isfinite(available[current]) or current == count - 1:
            break
        visited[current] = True
        candidate = costs[current] + edges[current]
        improved = candidate < costs
        costs[improved] = candidate[improved]
        parent[improved] = current

    if not np.isfinite(costs[-1]):
        return []
    path = []
    current = count - 1
    while current != 0:
        path.append(nodes[current])
        current = parent[current]
    path.reverse()
    return path


def plan_stroke(state):
    """
    输入原始状态 (5,)，按当前位姿生成一轮“脱离、绕行、接近、短推”。
    返回世界坐标下期望到达的圆心位置 (N, 2)，还需转换为环境目标指令。
    """
    position = state[:2]
    origin = state[2:4]
    angle = state[4]
    matrix = rotation(angle)
    local = (position - origin) @ matrix
    translation = (GOAL_CENTER - origin) @ matrix - CENTER
    angle_error = GOAL_ANGLE - angle
    angle_error = np.arctan2(np.sin(angle_error), np.cos(angle_error))
    error = np.array([translation[0], translation[1], ANGLE_SCALE * angle_error])
    contact, normal, length = choose_push(error)

    # 贴着物块时先退出，避免绕行时继续推动。在内角处可能同时贴着两条边。
    waypoints = []
    offsets = rectangle_offsets(local)
    distance = np.linalg.norm(offsets, axis=1)
    close = distance < RADIUS + 2
    if np.any(close):
        outward = offsets[close].sum(axis=0)
        direction = outward / max(np.linalg.norm(outward), 1e-8)
        local = local + 7 * direction
        waypoints.append(local)

    approach = contact - 6 * normal
    route = find_route(local, approach)
    if not route:
        # 非常贴近边缘时先单独退让一步，再用下次观察重新规划。
        return np.array([local @ matrix.T + origin])

    for point in route:
        distance = np.linalg.norm(point - local)
        steps = int(np.ceil(distance / 20))
        waypoints.extend(np.linspace(local, point, steps + 1)[1:])
        local = point

    # 绕行时每步最多 20 像素，真正接触后改成每步最多 4 像素。
    waypoints.append(contact - 0.5 * normal)
    steps = int(np.ceil(length / 4))
    for travel in np.linspace(0, length, steps + 1)[1:]:
        waypoints.append(contact + travel * normal)
    return np.asarray(waypoints) @ matrix.T + origin


def motion_gains():
    """
    按 Push-T 的比例微分控制参数推导一步响应，无需外部输入。
    返回 (2, 2) 矩阵，把目标偏移和初速度映射为实际位移和末速度。
    """
    # 两列分别计算“单位目标偏移”和“单位初速度”的响应，两个坐标轴使用相同公式。
    target = np.array([1.0, 0.0])
    position = np.zeros(2)
    velocity = np.array([0.0, 1.0])
    dt = 0.01
    for _ in range(10):
        acceleration = 100 * (target - position) - 20 * velocity
        velocity = velocity + acceleration * dt
        position = position + velocity * dt
    return np.vstack([position, velocity])


GAINS = motion_gains()


class GeometryFinish:
    """维护单局的推动器速度估计和几何路径。接管后每轮短推结束重新观测物块。"""

    def __init__(self):
        """从静止开始，保存本局的速度、待走位置和首次接管标志。"""
        self.velocity = np.zeros(2)
        self.waypoints = deque()
        self.active = False
        self.strokes = 0

    def action(self, state, coverage, policy):
        """
        输入当前原始状态 (5,)、已知覆盖率和流匹配策略，返回环境目标坐标 (2,)。
        接管前原样使用学习策略，接管后仅运行几何控制，不再消耗网络推理。
        """
        if coverage is not None and coverage >= HANDOVER:
            self.active = True

        position = state[:2]
        if self.active:
            if not self.waypoints:
                self.waypoints.extend(plan_stroke(state))
                self.strokes += 1
            desired = self.waypoints.popleft()
            # 推动器有惯性。先扣除初速度造成的位移，再反求环境接收的目标坐标。
            remaining = desired - position - GAINS[0, 1] * self.velocity
            target = position + remaining / GAINS[0, 0]
        else:
            target = policy(state)

        # 推动器是运动学刚体，速度可由实际下发的指令递推，不需要读取仿真器隐藏状态。
        target = np.asarray(target, dtype=np.float32)
        executed = np.clip(target, 0, 512)
        offset = executed - position
        self.velocity = GAINS[1, 0] * offset + GAINS[1, 1] * self.velocity
        return target
