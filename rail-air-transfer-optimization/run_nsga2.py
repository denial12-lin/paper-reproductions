import itertools
from collections import defaultdict
import pandas as pd
import numpy as np
import random
import matplotlib.pyplot as plt
import math
from bisect import bisect_right
import matplotlib
import time
import os
from concurrent.futures import ThreadPoolExecutor

# 导入distribution函数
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

time_confort = [15, 60]  # 最舒适时间的上下限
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

# 修复问题1：将嵌套函数移到全局范围
def calculate_single_objective(ind, objective_fun):
    if ind.last_solution is None or not np.array_equal(ind.solution, ind.last_solution):
        ind.objective, ind.penality1, ind.assignment_cost_total, ind.penalty_cost_total, ind.assignment, ind.unassigned_passengers = objective_fun(
            ind.solution)
        ind.last_solution = ind.solution.copy()
    return ind


# 优化的Individual类
class Individual(object):
    # 使用__slots__
    __slots__ = ('solution', 'objective', 'n', 'rank', 'S', 'distance', 'penality1',
                 'assignment_cost_total', 'penalty_cost_total', 'assignment',
                 'unassigned_passengers', 'last_solution')

    def __init__(self, solution=None):
        self.solution = solution if solution is not None else np.zeros(numofair, dtype=int)
        self.objective = defaultdict()
        self.n = 0  # 解p被几个解支配
        self.rank = 0  # 解p所在层数
        self.S = []  # 解p支配解的集合
        self.distance = 0  # 拥挤度距离
        self.penality1 = 0
        self.assignment_cost_total = 0
        self.penalty_cost_total = 0
        self.assignment = None
        self.unassigned_passengers = None
        self.last_solution = None  # 保存上次计算时的 solution

    def calculate_objective(self, objective_fun):
        if self.last_solution is None or not np.array_equal(self.solution, self.last_solution):
            self.objective, self.penality1, self.assignment_cost_total, self.penalty_cost_total, self.assignment, self.unassigned_passengers = objective_fun(
                self.solution)
            self.last_solution = self.solution.copy()

    def dominates(self, other):
        """检查当前个体是否支配另一个个体"""
        v1 = list(self.objective.values())
        v2 = list(other.objective.values())
        for i in range(len(v1)):
            if v1[i] > v2[i]:
                return False
        return any(v1[i] < v2[i] for i in range(len(v1)))

    def __lt__(self, other):
        """重载小于号，检查当前个体是否支配另一个个体"""
        return self.dominates(other)


# 优化的目标函数
def penality1_optimized(chromosome1):

    chromosome1 = np.array(chromosome1)


    positions = np.where(np.abs(chromosome1) > (interval_max / interval))
    sum_values = np.sum(np.abs(chromosome1[positions])) * 1000000

    for i in range(1, len(pre_airport)):

        pianduan = chromosome1[pre_airport[i - 1]:pre_airport[i]]
        chromosome_time = pianduan * interval + airplane_time[pre_airport[i - 1]:pre_airport[i]]

        # 排序时间
        sorted_time = np.sort(chromosome_time)

        # 检查每个时间窗口约束
        for j in range(len(sorted_time)):
            # 10分钟窗口
            start_idx = bisect_right(sorted_time, sorted_time[j] - limit_time[0], 0, j)
            count = j - start_idx
            if count > limit_num[i - 1][0]:
                sum_values += 10000

            # 30分钟窗口
            start_idx = bisect_right(sorted_time, sorted_time[j] - limit_time[1], 0, j)
            count = j - start_idx
            if count > limit_num[i - 1][1]:
                sum_values += 10000

            # 60分钟窗口
            start_idx = bisect_right(sorted_time, sorted_time[j] - limit_time[2], 0, j)
            count = j - start_idx
            if count > limit_num[i - 1][2]:
                sum_values += 10000

    return sum_values


def function1_optimized(chromosome1):

    return np.sum(np.abs(chromosome1)) * interval


def question_optimized(chromosome1):

    f1_value = function1_optimized(chromosome1)
    penalty_value = penality1_optimized(chromosome1)
    # 计算飞行时间
    fly_time = chromosome1 * interval + airplane_time
    # 计算第二个目标
    assignment, total_dissatisfaction, assignment_cost_total, penalty_cost_total, unassigned_passengers = distribution(
        fly_time)
    # 组织结果
    f = defaultdict(float)
    f[1] = f1_value + penalty_value
    f[2] = total_dissatisfaction

    return f, penalty_value, assignment_cost_total, penalty_cost_total, assignment, unassigned_passengers


# 创建初始染色体
def creat_chromosome1():
    """创建初始染色体"""
    chromosome = np.zeros(numofair, dtype=int)
    num_max = interval_max // interval

    # 使用向量化操作初始化
    mask = ~np.isin(np.arange(numofair), inchange)
    random_values = np.random.randint(-num_max, num_max + 1, size=np.sum(mask))
    chromosome[mask] = random_values

    return chromosome


# 非支配排序
def fast_non_dominated_sort(population):
    """快速非支配排序"""
    n = len(population)
    F = defaultdict(list)

    # 初始化
    for p in population:
        p.S = []
        p.n = 0

    # 计算支配关系
    for i in range(n):
        for j in range(n):
            if i != j:
                if population[i].dominates(population[j]):
                    population[i].S.append(population[j])
                elif population[j].dominates(population[i]):
                    population[i].n += 1

        # 第一个非支配层
        if population[i].n == 0:
            population[i].rank = 1
            F[1].append(population[i])

    # 计算其余非支配层
    i = 1
    while F[i]:
        next_front = []
        for p in F[i]:
            for q in p.S:
                q.n -= 1
                if q.n == 0:
                    q.rank = i + 1
                    next_front.append(q)
        i += 1
        F[i] = next_front

    return F


# 拥挤度计算
def crowding_distance_assignment(front):
    """计算拥挤度距离"""
    if not front:
        return

    n = len(front)
    if n <= 2:
        for ind in front:
            ind.distance = float('inf')
        return

    # 对每个目标进行排序和计算距离
    for m in front[0].objective.keys():
        front.sort(key=lambda x: x.objective[m])

        # 边界点设为无穷大
        front[0].distance = float('inf')
        front[n - 1].distance = float('inf')

        # 计算中间点的距离
        f_min = front[0].objective[m]
        f_max = front[n - 1].objective[m]

        if f_max > f_min:
            scale = f_max - f_min
            for i in range(1, n - 1):
                front[i].distance += (front[i + 1].objective[m] - front[i - 1].objective[m]) / scale


# 二元锦标赛选择
def binary_tornament(ind1, ind2):
    """二元锦标赛选择"""
    if ind1.rank != ind2.rank:
        return ind1 if ind1.rank < ind2.rank else ind2
    elif ind1.distance != ind2.distance:
        return ind1 if ind1.distance > ind2.distance else ind2
    else:
        return ind1 if random.random() < 0.5 else ind2


# 交叉和变异
def crossover_mutation(parent1, parent2, objective_fun):
    """交叉和变异操作"""
    # 创建子代
    offspring1 = Individual(parent1.solution.copy())
    offspring2 = Individual(parent2.solution.copy())

    # 交叉
    num_max = interval_max // interval
    mask = np.logical_and(np.random.random(numofair) < 0.8, ~np.isin(np.arange(numofair), inchange))

    # 交换指定位置的基因
    temp = offspring1.solution[mask].copy()
    offspring1.solution[mask] = offspring2.solution[mask]
    offspring2.solution[mask] = temp

    # 变异
    mutation_mask1 = np.logical_and(np.random.random(numofair) < 0.35, ~np.isin(np.arange(numofair), inchange))
    mutation_mask2 = np.logical_and(np.random.random(numofair) < 0.35, ~np.isin(np.arange(numofair), inchange))

    if np.any(mutation_mask1):
        offspring1.solution[mutation_mask1] = np.random.randint(-num_max, num_max + 1, size=np.sum(mutation_mask1))

    if np.any(mutation_mask2):
        offspring2.solution[mutation_mask2] = np.random.randint(-num_max, num_max + 1, size=np.sum(mutation_mask2))

    # 计算目标函数


    return offspring1, offspring2


# 创建新种群
def make_new_pop(population, objective_fun,num_threads=1):

    popnum = len(population)
    new_population = []

    # 创建子代
    for _ in range(popnum // 2):
        # 选择父代
        idx1, idx2 = random.sample(range(popnum), 2)
        idx3, idx4 = random.sample(range(popnum), 2)

        parent1 = binary_tornament(population[idx1], population[idx2])
        parent2 = binary_tornament(population[idx3], population[idx4])

        # 确保父代不同
        attempts = 0
        while np.array_equal(parent1.solution, parent2.solution) and attempts < 5:
            idx3, idx4 = random.sample(range(popnum), 2)
            parent2 = binary_tornament(population[idx3], population[idx4])
            attempts += 1

        # 交叉和变异
        off1, off2 = crossover_mutation(parent1, parent2, objective_fun)
        new_population.extend([off1, off2])
    if num_threads > 1:
        new_population = evaluate_population(new_population, objective_fun, num_threads)

    return new_population


# 绘图函数
#def plot_P(P, ax):

    X = []
    Y = []
    for ind in P:
        X.append(ind.objective[1])
        Y.append(ind.objective[2])
    ax.scatter(X, Y, marker='o', alpha=0.6)


def plot_pareto(L, ax):

    X = []
    Y = []
    for ind in L:
        if ind.penality1==0 and ind.penalty_cost_total==0:
            X.append(ind.objective[1])
            Y.append(ind.objective[2])
    ax.scatter(X, Y, color='red', marker='o', s=40)


# 多线程适应度评估
def evaluate_population(population, objective_fun, num_threads=4):
    """使用多线程评估"""
    from concurrent.futures import ThreadPoolExecutor

    # 定义一个工作函数来计算单个个体的适应度
    def calculate_single_individual(ind):
        ind.calculate_objective(objective_fun)
        return ind

    # 使用线程池并行处理
    with ThreadPoolExecutor(max_workers=num_threads) as executor:
        # 确保我们获取结果并替换原始列表中的个体
        result_population = list(executor.map(calculate_single_individual, population))

    return result_population

# 主函数
def main_optimized():

    # 初始化参数
    generations = 300  # 迭代次数
    popnum = 100  # 种群大小
    num_threads = min(8, os.cpu_count() or 4)  # 线程数

    objective_fun = question_optimized  # 使用优化的目标函数

    # 记录开始时间
    start_time = time.time()

    # 生成第一代种群
    print("生成初始种群...")
    P = []

    for i in range(popnum):
        ind = Individual()
        ind.solution = creat_chromosome1()
        P.append(ind)

    # 计算初始种群的目标函数
    print("并行计算初始种群的适应度...")
    P = evaluate_population(P, objective_fun, num_threads)

    # 快速非支配排序
    # print("进行非支配排序...")
    # F = fast_non_dominated_sort(P)

    # 创建子代
    print("创建第一代子代...")
    Q = make_new_pop(P, objective_fun, num_threads)

    P_t = P  # 当前父代
    Q_t = Q  # 当前子代

    # 设置图形
    fig, ax = plt.subplots(figsize=(10, 8))
    plt.ion()  # 开启交互模式
    plt.show()
    # 主循环
    for gen_cur in range(generations):
        gen_start_time = time.time()
        print(f"\n开始第 {gen_cur + 1}/{generations} 代...")

        # 合并父代和子代
        R_t = P_t + Q_t

        # 非支配排序
        F = fast_non_dominated_sort(R_t)

        # 选择下一代种群
        P_n = []
        i = 1

        # 从每个前沿依次选择个体
        while i in F and len(P_n) + len(F[i]) <= popnum:
            # 计算当前前沿的拥挤度
            crowding_distance_assignment(F[i])
            P_n.extend(F[i])
            i += 1

        # 如果最后一个前沿放不下，按拥挤度排序
        if i in F and len(P_n) < popnum:
            crowding_distance_assignment(F[i])
            F[i].sort(key=lambda x: -x.distance)  # 降序排序
            P_n.extend(F[i][:popnum - len(P_n)])

        # 获取非支配排序
        L = fast_non_dominated_sort(P_n)

        # 输出当前代的信息
        valid_solutions = [ind for ind in L[1]]
        print(f"第 {gen_cur + 1} 代的Pareto解数量: {len(valid_solutions)}")
        print(f"本代计算用时: {time.time() - gen_start_time:.2f}秒")

        # 打印部分最优解
        max_to_show = len(valid_solutions)
        for i, ind in enumerate(valid_solutions[:max_to_show]):
            print(f"解 {i + 1} - 函数值: {ind.objective}")
            print(f"  - 分配不满意度: {ind.assignment_cost_total:.2f}")
            print(f"  - 机场容量惩罚度: {ind.penality1:.2f}")
            print(f"  - 未分配人数: {ind.penalty_cost_total / 1000:.2f}")
            print(f"w未分配情况：{ind.unassigned_passengers}")

        # 创建下一代子代
        Q_n = make_new_pop(P_n, objective_fun, num_threads)

        # 更新当前种群
        P_t = P_n
        Q_t = Q_n

        # 可视化
        ax.clear()
        plt.title(f"第 {gen_cur + 1} 代 - 总用时: {(time.time() - start_time) / 60:.1f}分钟")
        #plot_P(P_t, ax)
        plot_pareto(L[1], ax)
        ax.set_xlabel('F1：飞机调整总时间')
        ax.set_ylabel('F2：旅客不满意度')
        ax.grid(True)
        plt.draw()
        plt.pause(0.1)

    # 输出总计算时间
    total_time = time.time() - start_time
    print(f"\n优化完成！总计算用时: {total_time:.2f}秒 ({total_time / 60:.2f}分钟)")

    # 保存结果
    valid_solutions = [ind for ind in L[1] if ind.penality1 == 0 and ind.penalty_cost_total == 0]
    print(f"最终找到 {len(valid_solutions)} 个有效Pareto解")

    for q, ind in enumerate(valid_solutions, start=1):
        filename = f"output_{q}.csv"
        with open(filename, "w", encoding="utf-8") as f:
            f.write(f"第{q}个解：\n")
            f.write(f"飞机调整时间: {ind.solution}\n")
            f.write(f"飞机调整惩罚: {ind.penality1}\n")
            f.write(f"分配方式: {ind.assignment}\n")
            f.write(f"目标值: {ind.objective}\n")
            f.write(f"未分配情况: {ind.unassigned_passengers}\n")
            f.write(f"未分配人员: {ind.penalty_cost_total / 1000}\n")
            f.write(f"分配人员不满意度: {ind.assignment_cost_total}")

    print("所有解的输出文件已保存，可用Excel查看")
    plt.ioff()  # 关闭交互模式
    plt.show()  # 显示最终结果

    input("按回车键退出...")
    return 0


# 主程序入口
if __name__ == "__main__":
    main_optimized()