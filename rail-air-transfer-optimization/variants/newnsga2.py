import itertools
from collections import defaultdict
import pandas as pd
import numpy as np
import random
import matplotlib.pyplot as plt
import math
from bisect import bisect_right
import matplotlib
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


def random_numbers_with_sum(M, n):#M为和n为数量
    if n == 1:
        return [M]
    cuts = sorted(random.uniform(0, M) for _ in range(n - 1))
    points = [0] + cuts + [M]
    random_nums = [points[i + 1] - points[i] for i in range(n)]
    return random_nums


def creat_chromosome1():
    chromosome = np.zeros(numofair, dtype=int)
    num_max = interval_max // interval
    for i in range(len(chromosome)):
        if i not in inchange:
            chromosome[i] = random.randint(-num_max, num_max)
        elif i in inchange:
            chromosome[i] = 0
    return chromosome


def penality1(chromosome1):
    chromosome1 = np.array(chromosome1)
    # print("chromosome1",chromosome1)
    positions = np.where((chromosome1 > (interval_max / interval)) | (chromosome1 < -(interval_max / interval)))
    sum_values = chromosome1[positions].sum() * 1000000
    for i in range(1, len(pre_airport)):
        pianduan = chromosome1[pre_airport[i - 1]:pre_airport[i]]
        # print("pianduan",pianduan)
        # print("len(pianduan)",len(pianduan))
        # print("len(airplane_time[pre_airport[i - 1]:pre_airport[i])",len(airplane_time[pre_airport[i - 1]:pre_airport[i]]))
        chromosome_time = pianduan * interval + airplane_time[pre_airport[i - 1]:pre_airport[i]]
        for j in range(len(pianduan)):

            sorted_time = np.sort(chromosome_time)
            start_idx = bisect_right(sorted_time, sorted_time[j] - limit_time[0], 0, j)
            count = j - start_idx  # 计算10分钟内的飞机数量
            if count > limit_num[i - 1][0]:
                sum_values += 1000000
            # 判断30分钟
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


def function1(chromosome1):
    sum_value = 0
    for i in chromosome1:
        sum_value += abs(i) * interval
    return sum_value



def question(chromosome1):
    f = defaultdict(float)
    fly_time=chromosome1*interval+airplane_time
    assignment, total_dissatisfaction, assignment_cost_total, penalty_cost_total,unassigned_passengers=distribution(fly_time)
    f[1] = function1(chromosome1) + penality1(chromosome1)+ penalty_cost_total
    f[2] = total_dissatisfaction+penality1(chromosome1)
    return f, penality1(chromosome1),assignment_cost_total, penalty_cost_total,assignment,unassigned_passengers


class Individual(object):
    def __init__(self,solution=None):
        self.solution = solution if solution is not None else np.zeros(numofair, dtype=int)
        self.objective = defaultdict()
        self.n = 0  # 解p被几个解支配
        self.rank = 0  # 解p所在层数
        self.S = []  # 解p支配解的集合
        self.distance = 0  # 拥挤度距离
        self.penality1 = 0
        self.assignment_cost_total=0
        self.penalty_cost_total=0
        self.assignment=None
        self.unassigned_passengers=None
        self.last_solution = None  # 保存上次计算时的 solution

    def calculate_objective(self, objective_fun):
        """
        计算目标值
        :param objective_fun: 目标函数
        :return:
        """
        if self.last_solution is None or not np.array_equal(self.solution, self.last_solution):
            self.objective, self.penality1, self.assignment_cost_total, self.penalty_cost_total, self.assignment, self.unassigned_passengers = objective_fun(self.solution)
            # 更新 last_solution 为当前 solution 的副本
            self.last_solution = self.solution.copy()

    def __lt__(self, other):
        """
        重载小于号，只有当solution中全部小于对方，才判断小于
        :param other: 比较的个体
        :return: 1：小于 0：大于
        """
        v1 = list(self.objective.values())
        v2 = list(other.objective.values())
        for i in range(len(v1)):
            if v1[i] > v2[i]:
                return 0
        return 1


def fast_non_dominated_sort(P):
    """
    非支配排序
    :param P: 种群P
    :return: F：分层结果，返回值类型为dict，键为层号，值为list（该层中的个体）
    """
    F = defaultdict(list)

    for p in P:
        p.S = []
        p.n = 0
        for q in P:
            if p < q:  # p支配q
                p.S.append(q)
            elif q < p:  # q支配p
                p.n += 1
        if p.n == 0:
            p.rank = 1
            F[1].append(p)
    i = 1
    while F[i]:
        Q = []
        for p in F[i]:
            for q in p.S:
                q.n -= 1
                if q.n == 0:
                    q.rank = i + 1
                    Q.append(q)
        i += 1
        F[i] = Q
    return F


def crowding_distance_assignment(L):
    """
    计算拥挤度
    :param L: F[i]，是个list，为第i层的节点集合
    :return:
    """
    l = len(L)
    # 初始化距离
    for i in range(l):
        L[i].distance = 0
    # 遍历每个目标方向（有几个优化目标，就有几个目标方向）
    for m in L[0].objective.keys():
        L.sort(key=lambda x: x.objective[m])  # 使用objective值排序
        L[0].distance = float('inf')
        L[l - 1].distance = float('inf')
        f_max = L[l - 1].objective[m]
        f_min = L[0].objective[m]
        # 当某一个目标方向上的最大值和最小值相同时，会出现除0错误
        try:
            for i in range(1, l - 1):
                L[i].distance = L[i].distance + (L[i + 1].objective[m] - L[i - 1].objective[m]) / (f_max - f_min)
        except Exception:
            print(str(m) + "目标方向上，最大值为：" + str(f_max) + " 最小值为：" + str(f_min))


def binary_tornament(ind1, ind2):
    """
    二元锦标赛：先选非支配排序靠前的，再选拥挤度低（即距离远）；如果都不行，则随机
    :param ind1: 个体1
    :param ind2: 个体1
    :return: 返回较优的个体
    """
    if ind1.rank != ind2.rank:
        return ind1 if ind1.rank < ind2.rank else ind2
    elif ind1.distance != ind2.distance:
        return ind1 if ind1.distance > ind2.distance else ind2
    else:
        return ind1


def crossover_mutation(parent1, parent2, objective_fun):
    poplength = len(parent1.solution)
    offspring1 = Individual()
    offspring2 = Individual()

    offspring1.solution = parent1.solution.copy()
    offspring2.solution = parent2.solution.copy()

    num_max = interval_max // interval
    for i in range(poplength):
        if i not in inchange:
            rand = random.random()
            if rand < 0.75:
                offspring1.solution[i] = parent2.solution[i]
                offspring2.solution[i] = parent1.solution[i]

    for i in range(poplength):
        if i not in inchange:
            if random.random() < 0.25:
                offspring1.solution[i] = random.randint(-num_max, num_max)
            if random.random() < 0.25:
                offspring2.solution[i] = random.randint(-num_max, num_max)


    offspring1.calculate_objective(objective_fun)
    offspring2.calculate_objective(objective_fun)
    return [offspring1, offspring2]


def make_new_pop(P, objective_fun):
    """
    选择交叉变异获得新后代
    :param P: 父代种群
    :param eta: 变异参数，越大则后代个体越逼近父代
    :param bound_min: 定义域下限
    :param bound_max: 定义域上限
    :param objective_fun: 目标函数
    :return: 子代种群
    """
    popnum = len(P)  # 种群个数
    Q = []
    # 二元锦标赛选择
    for i in range(int(popnum / 2)):
        # 从种群中随机选择两个个体，进行二元锦标赛，选择一个parent
        i = random.randint(0, popnum - 1)
        j = random.randint(0, popnum - 1)
        parent1 = binary_tornament(P[i], P[j])
        parent2 = binary_tornament(P[i], P[j])
        while (parent1.solution == parent2.solution).all() :  # 小细节all
            i = random.randint(0, popnum - 1)
            j = random.randint(0, popnum - 1)
            parent2 = binary_tornament(P[i], P[j])
        Two_offspring = crossover_mutation(parent1, parent2, objective_fun)
        Q.append(Two_offspring[0])
        Q.append(Two_offspring[1])

    return Q


def plot_P(P, ax):
    """
    给种群绘图
    :param P: 种群集合
    :return:
    """
    X = []
    Y = []
    for ind in P:
        X.append(ind.objective[1])
        Y.append(ind.objective[2])
    ax.scatter(X, Y, marker='o', alpha=0.6)


def plot_pareto(L, ax):
    """
    给种群绘图
    :param P: 种群集合
    :return:
    """
    X = []
    Y = []
    for ind in L:
        if ind.penality1 == 0 and ind.penalty_cost_total == 0:
            X.append(ind.objective[1])
            Y.append(ind.objective[2])
    ax.scatter(X, Y, color='red', marker='o', s=40)


def main():
    # 初始化参数
    generations =150 # 迭代次数
    popnum = 75  # 种群大小

    objective_fun = question

    # 生成第一代种群
    P = []
    for i in range(popnum):
        P.append(Individual())
        P[i].solution = creat_chromosome1()

        P[i].calculate_objective(objective_fun)  # 计算目标值

    # 快速非支配排序
    fast_non_dominated_sort(P)
    Q = make_new_pop(P, objective_fun)
    P_t = P  # 当前这一代的父代种群
    Q_t = Q  # 当前这一代的子代种群
    fig, ax = plt.subplots()
    plt.ion()  # 打开交互模式
    plt.show()  # 显示窗口但不阻塞
    for gen_cur in range(generations):
        R_t = P_t + Q_t
        F = fast_non_dominated_sort(R_t)
        P_n = []  # 即为P_t+1，表示下一代的父代
        i = 1
        # 依次将最高级别的支配平面中的节点放入到P_n中，之后更新非支配，直到达到要求的规模
        while len(P_n) + len(F[i]) < popnum:
            crowding_distance_assignment(F[i])
            P_n += F[i]
            i += 1
        # 按照支配排序选完之后，再按照拥挤度来选择
        F[i].sort(key=lambda x: x.distance)
        P_n = P_n + F[i][:popnum - len(P_n)]
        L = fast_non_dominated_sort(P_n)
        print(f"第{gen_cur}代的子代最优有{len(L[1])}个")
        for ind in L[1]:
            print(
                f"函数值为：{ind.objective}\n惩罚：{ind.penality1}分配不满意度{ind.assignment_cost_total}未分配惩罚{ind.penalty_cost_total}\n未分配情况{ind.unassigned_passengers}\n")
        Q_n = make_new_pop(P_n, objective_fun)


        # 将下一届的父代和子代成为当前的父代和子代
        P_t = P_n
        Q_t = Q_n

        # 可视化
        ax.clear()
        plt.title("current generation: " + str(gen_cur + 1))
        plot_P(P_t, ax)
        plot_pareto(L[1], ax)
        ax.set_xlabel('F1：飞机调整总时间')
        ax.set_ylabel('F2：旅客不满意度')
        ax.grid(True)
        plt.draw()
        plt.pause(0.1)

    for q, ind in enumerate(L[1], start=1):
        filename = f"output_{q}.csv"
        with open(filename, "w", encoding="utf-8") as f:
            f.write(f"第{q}个解：\n")
            f.write(f"飞机调整时间: {ind.solution},\n")
            f.write(f"飞机调整惩罚: {ind.penality1},\n")
            f.write(f'分配方式{ind.assignment}\n')
            f.write(f"目标值: {ind.objective},\n")
            f.write(f"未分配情况: {ind.unassigned_passengers},\n")
            f.write(f"未分配人员: {ind.penalty_cost_total/1000},\n")
            f.write((f'分配人员不满意度{ind.assignment_cost_total}'))

    print("每个解的输出文件已保存，可用 Excel 查看")
    plt.ioff()  # 关闭交互模式
    plt.show()  # 阻塞显示窗口，直到你手动关闭窗口
    input("按回车键退出...")  # 可选：等待用户输入后再退出
    return 0


if __name__ == "__main__":
    main()






