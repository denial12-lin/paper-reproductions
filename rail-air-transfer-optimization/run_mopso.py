import itertools
from collections import defaultdict
import pandas as pd
import numpy as np
import random
import matplotlib.pyplot as plt
import math
from bisect import bisect_right
import matplotlib
import functools  # 导入functools用于lru_cache
from distribution import distribution

matplotlib.use('TkAgg')
plt.rcParams['font.sans-serif'] = ['SimHei']  # 使用支持中文的字体
plt.rcParams['axes.unicode_minus'] = False  # 确保负号显示正确
np.set_printoptions(threshold=np.inf)

df1 = pd.read_excel("成都东换乘旅客数量矩阵.xlsx", sheet_name="换乘旅客数量", usecols="C:EB", skiprows=1, nrows=175)
df2 = pd.read_excel("双流换乘旅客数量矩阵.xlsx", sheet_name="换乘旅客数量", usecols="C:EB", skiprows=1, nrows=40)
df3 = pd.read_excel("天府机场站换乘旅客数量矩阵.xlsx", sheet_name="换乘旅客数量", usecols="C:EB", skiprows=1, nrows=64)
passenger = [np.array(df1), np.array(df2), np.array(df3)]  # 客流：一维火车站，二维到达批次，三维目的地

df = pd.read_excel("合并后的映射表.xlsx", sheet_name="Sheet1", usecols="B", skiprows=1, header=None, dtype=str)
data_list = df.iloc[:, 0].fillna("").tolist()
air_destination = [
    [int(num) for num in (data_list[i] + " " + data_list[i + 1]).split()] if data_list[i] or data_list[i + 1] else []
    for i in range(0, len(data_list), 2)]

from all_data import airplane_time, airplane_cont, train_time

numofair = 735  # 飞机个数
pre_airport = [0, 479, 256]  # 每个机场有几个飞机:加一个0
numoftrain = 279  # 火车个数
pre_station = [0, 175, 40, 64]  # 每个车站有几个火车:加一个0
turn_time = [[112, 160], [130, 95], [65, 150]]  # 中转时间：火车站数*飞机场数

time_confort = [80, 110]  # 最舒适时间的上下限
interval = 5  # 飞机调整时间间隔
interval_max = 30
limit_time = [10, 30, 60]  # 最大间隔时间
limit_num = [[9, 22, 39], [6, 14, 23]]  # 最多飞机个数
co_comfort = [0.005, 0.003]  # 少等多等的舒适系数
inchange = [103, 104, 105, 106, 107, 108, 109, 110, 111, 112, 113, 114, 115, 116, 117, 118, 119, 120, 121, 122, 123,
            124, 125, 126, 127, 128, 129, 130, 131, 132, 133, 134, 135, 136, 137, 138, 139, 140, 141, 142, 143, 144,
            145,
            558, 559, 560, 561, 562, 563, 564, 565, 566, 567, 568, 569, 570, 571, 572, 573, 574, 575, 576, 577, 578,
            579, 580, 581, 582, 583, 584, 585, 586, 587]  # 从头开始的
time_longer = 1200

# 粒子群优化的参数
w = 0.4  # 惯性权重
c1 = 2.0  # 认知因子
c2 = 2.0  # 社会因子
vmax = 2  # 最大速度限制


def init_position():
    """初始化粒子位置"""
    position = np.zeros(numofair, dtype=int)
    num_max = interval_max // interval
    for i in range(len(position)):
        if i not in inchange:
            position[i] = random.randint(-num_max, num_max)
        elif i in inchange:
            position[i] = 0
    return position


def init_velocity():
    """初始化粒子速度"""
    velocity = np.zeros(numofair, dtype=float)
    for i in range(len(velocity)):
        if i not in inchange:
            velocity[i] = random.uniform(-vmax, vmax)
    return velocity


def penality1(position):
    """计算惩罚值"""
    position = np.array(position)
    sum_values = 0

    # 检查位置是否超出边界
    positions = np.where((position > (interval_max / interval)) | (position < -(interval_max / interval)))
    sum_values = sum_values + np.abs(position[positions]).sum() * 1000000

    for i in range(1, len(pre_airport)):
        pianduan = position[pre_airport[i - 1]:pre_airport[i]]
        chromosome_time = pianduan * interval + airplane_time[pre_airport[i - 1]:pre_airport[i]]

        for j in range(len(pianduan)):
            sorted_time = np.sort(chromosome_time)

            # 10分钟窗口
            start_idx = bisect_right(sorted_time, sorted_time[j] - limit_time[0], 0, j)
            count = j - start_idx
            if count > limit_num[i - 1][0]:
                sum_values += 1000000

            # 30分钟窗口
            start_idx = bisect_right(sorted_time, sorted_time[j] - limit_time[1], 0, j)
            count = j - start_idx
            if count > limit_num[i - 1][1]:
                sum_values += 1000000

            # 60分钟窗口
            start_idx = bisect_right(sorted_time, sorted_time[j] - limit_time[2], 0, j)
            count = j - start_idx
            if count > limit_num[i - 1][2]:
                sum_values += 1000000

    return sum_values


def function1(position):
    """目标函数1：飞机调整总时间"""
    return np.sum(np.abs(position)) * interval


def evaluate_particle(position):
    """评估粒子的目标函数值"""
    f = defaultdict(float)
    f[1] = function1(position) + penality1(position)

    # 计算飞机起飞时间
    fly_time = position * interval + airplane_time

    # 调用分配函数
    assignment, total_dissatisfaction, assignment_cost_total, penalty_cost_total, unassigned_passengers = distribution(
        fly_time)

    f[2] = total_dissatisfaction

    return f, penality1(position), assignment_cost_total, penalty_cost_total, assignment, unassigned_passengers


class Particle:
    def __init__(self):
        self.position = init_position()
        self.velocity = init_velocity()
        self.best_position = self.position.copy()
        self.objective = defaultdict(float)
        self.best_objective = defaultdict(float)
        self.penality = 0
        self.assignment_cost = 0
        self.penalty_cost = 0
        self.assignment = None
        self.unassigned_passengers = None
        self.rank = 0  # 粒子在非支配排序中的等级
        self.distance = 0  # 拥挤度距离
        self.dominationCount = 0  # 支配该粒子的粒子数量
        self.dominatedSet = []  # 被该粒子支配的粒子集合

    def evaluate(self, objective_fun):
        """评估粒子的适应度"""
        self.objective, self.penality, self.assignment_cost, self.penalty_cost, self.assignment, self.unassigned_passengers = objective_fun(
            self.position)

        # 如果当前位置比个体最优位置更好，则更新个体最优位置
        if self.is_better_than(self.best_objective, self.objective):
            self.best_position = self.position.copy()
            self.best_objective = self.objective.copy()

    def is_better_than(self, obj1, obj2):
        """判断obj2是否优于obj1（多目标意义上）"""
        # 如果是第一次计算，obj1会是空的
        if not obj1:
            return True

        # 检查obj2是否支配obj1
        better_in_any = False
        for key in obj2:
            if obj2[key] > obj1[key]:
                return False
            if obj2[key] < obj1[key]:
                better_in_any = True

        return better_in_any

    def update_velocity(self, global_best_position):
        """更新粒子速度"""
        r1 = random.random()
        r2 = random.random()

        inertia = w * self.velocity
        cognitive = c1 * r1 * (self.best_position - self.position)
        social = c2 * r2 * (global_best_position - self.position)

        self.velocity = inertia + cognitive + social

        # 限制速度
        self.velocity = np.clip(self.velocity, -vmax, vmax)

        # 对不可变位置设置速度为0
        for i in inchange:
            self.velocity[i] = 0

    def update_position(self):
        """更新粒子位置"""
        self.position = self.position + self.velocity.astype(int)

        # 对不可变位置重置为0
        for i in inchange:
            self.position[i] = 0

        # 限制位置在合法范围内
        num_max = interval_max // interval
        self.position = np.clip(self.position, -num_max, num_max)

    def __lt__(self, other):
        """重载小于号，用于比较两个粒子的支配关系"""
        v1 = list(self.objective.values())
        v2 = list(other.objective.values())
        for i in range(len(v1)):
            if v1[i] > v2[i]:
                return False
        return True


def fast_non_dominated_sort(particles):
    """非支配排序"""
    F = defaultdict(list)

    # 初始化
    for p in particles:
        p.dominatedSet = []
        p.dominationCount = 0

    # 确定支配关系
    for p in particles:
        for q in particles:
            if p < q:  # p支配q
                p.dominatedSet.append(q)
            elif q < p:  # q支配p
                p.dominationCount += 1

        # 第一层非支配解
        if p.dominationCount == 0:
            p.rank = 1
            F[1].append(p)

    # 构建各层非支配解
    i = 1
    while F[i]:
        next_front = []
        for p in F[i]:
            for q in p.dominatedSet:
                q.dominationCount -= 1
                if q.dominationCount == 0:
                    q.rank = i + 1
                    next_front.append(q)
        i += 1
        F[i] = next_front

    return F


def crowding_distance_assignment(front):
    """计算拥挤度距离"""
    l = len(front)
    if l <= 2:  # 如果前沿中只有1或2个粒子，则设置最大距离
        for p in front:
            p.distance = float('inf')
        return

    # 初始化距离
    for p in front:
        p.distance = 0

    # 对每个目标，计算拥挤度
    for m in front[0].objective.keys():
        # 按目标m排序
        front.sort(key=lambda x: x.objective[m])

        # 边界点设置无穷距离
        front[0].distance = float('inf')
        front[l - 1].distance = float('inf')

        # 计算其他点的距离
        f_max = front[l - 1].objective[m]
        f_min = front[0].objective[m]

        if f_max != f_min:
            for i in range(1, l - 1):
                front[i].distance += (front[i + 1].objective[m] - front[i - 1].objective[m]) / (f_max - f_min)


def select_leader(archive, n=1):
    """选择全局最优粒子作为领导者"""
    if not archive:
        return None

    # 基于锦标赛选择
    tournament_size = min(5, len(archive))
    candidates = random.sample(archive, tournament_size)

    # 按支配排序等级排序
    candidates.sort(key=lambda x: x.rank)

    # 如果有多个相同等级的候选者，则按拥挤度距离排序
    min_rank = candidates[0].rank
    best_candidates = [p for p in candidates if p.rank == min_rank]

    if len(best_candidates) > 1:
        best_candidates.sort(key=lambda x: x.distance, reverse=True)

    return best_candidates[0].best_position


def update_archive(archive, particles, max_size=100):
    """更新粒子外部存档"""
    # 合并当前存档和新的非支配粒子
    combined = archive.copy()
    combined.extend(particles)

    # 进行非支配排序
    fronts = fast_non_dominated_sort(combined)

    # 重置归档
    new_archive = []

    # 按等级添加粒子到归档
    i = 1
    while len(new_archive) + len(fronts[i]) <= max_size and fronts[i]:
        # 计算拥挤度
        crowding_distance_assignment(fronts[i])
        new_archive.extend(fronts[i])
        i += 1

    # 如果归档还有空间并且还有下一个等级的粒子，按拥挤度排序添加
    if len(new_archive) < max_size and fronts[i]:
        crowding_distance_assignment(fronts[i])
        fronts[i].sort(key=lambda x: x.distance, reverse=True)
        new_archive.extend(fronts[i][:max_size - len(new_archive)])

    return new_archive


def plot_particles(particles, ax, color='blue', alpha=0.6):
    """绘制粒子群"""
    X = []
    Y = []
    for p in particles:
        X.append(p.objective[1])
        Y.append(p.objective[2])
    ax.scatter(X, Y, color=color, marker='o', alpha=alpha)


def plot_archive(archive, ax):
    """绘制存档粒子（Pareto前沿）"""
    X = []
    Y = []
    for p in archive:
        X.append(p.objective[1])
        Y.append(p.objective[2])
    ax.scatter(X, Y, color='red', marker='o', s=40)


def main():
    # 初始化参数
    max_iter = 100  # 最大迭代次数
    num_particles = 40  # 粒子数量
    archive_size = 20  # 外部存档大小

    # 初始化粒子群
    particles = [Particle() for _ in range(num_particles)]

    # 评估初始粒子群
    for p in particles:
        p.evaluate(evaluate_particle)

    # 非支配排序
    fronts = fast_non_dominated_sort(particles)

    # 初始化外部存档（保存非支配解）
    archive = []
    for p in particles:
        if p.rank == 1:  # 只保存第一个非支配前沿
            archive.append(p)

    # 设置图形显示
    fig, ax = plt.subplots(figsize=(10, 6))
    plt.ion()  # 交互模式
    plt.show()

    # 迭代优化
    for t in range(max_iter):
        print(f"迭代 {t + 1}/{max_iter}")

        # 为每个粒子选择一个全局最优位置
        global_best_position = select_leader(archive)

        if global_best_position is None:
            global_best_position = particles[0].best_position  # 如果存档为空，使用第一个粒子的位置

        # 更新每个粒子
        for p in particles:
            p.update_velocity(global_best_position)
            p.update_position()
            p.evaluate(evaluate_particle)

        # 更新存档
        archive = update_archive(archive, particles, archive_size)

        # 对存档中的粒子进行非支配排序和拥挤度计算
        fronts = fast_non_dominated_sort(archive)

        # 打印当前最优解信息
        print(f"第{t + 1}代的非支配解有{len(fronts[1])}个")
        for idx, p in enumerate(fronts[1], 1):
            print(f"非支配解 {idx}:")
            print(f"  函数值: 调整时间 = {p.objective[1]}, 不满意度 = {p.objective[2]}")
            print(f"  惩罚: {p.penality}")
            print(f"  分配不满意度: {p.assignment_cost}")
            print(f"  未分配惩罚: {p.penalty_cost}")
            print(f"  未分配乘客数: {len(p.unassigned_passengers) if p.unassigned_passengers else 0}")
            print()

        # 可视化
        ax.clear()
        plt.title(f"MOPSO迭代: {t + 1}/{max_iter}")
        plot_particles(particles, ax, alpha=0.4)
        plot_archive(archive, ax, )
        ax.set_xlabel('F1：飞机调整总时间')
        ax.set_ylabel('F2：旅客不满意度')
        ax.grid(True)
        plt.draw()
        plt.pause(0.1)

    # 保存最终的非支配解
    for q, p in enumerate(fronts[1], start=1):
        filename = f"mopso_solution_{q}.csv"
        with open(filename, "w", encoding="utf-8") as f:
            f.write(f"第{q}个非支配解：\n")
            f.write(f"飞机调整时间: {p.position},\n")
            f.write(f"飞机调整惩罚: {p.penality},\n")
            f.write(f'分配方式: {p.assignment}\n')
            f.write(f"目标值: {p.objective},\n")
            f.write(f"未分配情况: {p.unassigned_passengers},\n")
            f.write(f"未分配人员数: {p.penalty_cost / 1000},\n")
            f.write(f'分配人员不满意度: {p.assignment_cost}')

    print("每个解的输出文件已保存，可用Excel查看")
    plt.ioff()
    plt.show()
    input("按回车键退出...")
    return 0


if __name__ == "__main__":
    main()