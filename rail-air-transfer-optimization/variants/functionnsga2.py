import itertools
from collections import defaultdict
import pandas as pd
import numpy as np
import random
import matplotlib.pyplot as plt
import math
from bisect import bisect_right
import matplotlib
matplotlib.use('TkAgg')
plt.rcParams['font.sans-serif'] = ['SimHei']  # 使用支持中文的字体
plt.rcParams['axes.unicode_minus'] = False    # 确保负号显示正确
np.set_printoptions(threshold=np.inf)

df1 = pd.read_excel("成都东换乘旅客数量矩阵.xlsx", sheet_name="换乘旅客数量", usecols="C:EB", skiprows=1, nrows=175)
df2=pd.read_excel("双流换乘旅客数量矩阵.xlsx",sheet_name="换乘旅客数量",usecols="C:EB", skiprows=1, nrows=40)
df3=pd.read_excel("天府机场站换乘旅客数量矩阵.xlsx",sheet_name="换乘旅客数量",usecols="C:EB", skiprows=1, nrows=64)
passenger = [np.array(df1), np.array(df2), np.array(df3)]#客流：一维火车站，二维到达批次，三维目的地

df = pd.read_excel("合并后的映射表.xlsx", sheet_name="Sheet1",usecols="B", skiprows=1, header=None, dtype=str)
data_list = df.iloc[:, 0].fillna("").tolist()
air_destination= [[int(num) for num in (data_list[i] + " " + data_list[i+1]).split()] if data_list[i] or data_list[i+1] else []
                for i in range(0, len(data_list), 2)]

from all_data import airplane_time,airplane_cont,train_time

numofair=735#飞机个数
pre_airport=[0,479,256]#每个机场有几个飞机:加一个0
numoftrain=279#火车个数
pre_station=[0,175,40,64]#每个车站有几个火车:加一个0
turn_time=[[112, 160], [130, 95], [65, 150]]#中转时间：火车站数*飞机场数


time_confort=[80,110]#最舒适时间的上下限
interval=5#飞机调整时间间隔
interval_max=30
limit_time=[10,30,60]#最大间隔时间
limit_num=[[9,22,39],[6,14,23]]#最多飞机个数
co_comfort=[0.005,0.003]#少等多等的舒适系数
inchange= [103, 104, 105, 106, 107, 108, 109, 110, 111, 112, 113, 114, 115, 116, 117, 118, 119, 120, 121, 122, 123, 124, 125, 126, 127, 128, 129, 130, 131, 132, 133, 134, 135, 136, 137, 138, 139, 140, 141, 142, 143, 144, 145,
        558, 559, 560, 561, 562, 563, 564, 565, 566, 567, 568, 569, 570, 571, 572, 573, 574, 575, 576, 577, 578, 579, 580, 581, 582, 583, 584, 585, 586, 587]#从头开始的
time_longer=1200
def random_partition(total, num_parts):
    # 生成 total 个随机索引
    indices = np.random.choice(num_parts, total)
    # 统计每个索引的出现次数
    result = np.bincount(indices, minlength=num_parts)
    return result.tolist()


def creat_chromosome1():
    chromosome=np.zeros(numofair,dtype=int)
    num_max=interval_max//interval
    for i in range(len(chromosome)):
        if i not in inchange:
            chromosome[i]=random.randint(-num_max,num_max)
        elif i in inchange:
            chromosome[i]=0
    return chromosome


def penality1(chromosome1):
    chromosome1 = np.array(chromosome1)
    # print("chromosome1",chromosome1)
    positions = np.where((chromosome1 > (interval_max/interval)) | (chromosome1 < -(interval_max/interval)))
    sum_values = chromosome1[positions].sum()*1000000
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
    sum_value=0
    for i in chromosome1:
        sum_value+=abs(i)*interval
    return sum_value


def creat_chromosome2(chromosome1):
    chromosome2 = np.zeros((numoftrain,numofair), dtype=int)
    chromosome1=np.array(chromosome1)
    chromosome1=chromosome1*interval+airplane_time
    for i in range(len(passenger)):
        for j in range(len(passenger[i])):
            for h in range(len(passenger[i][j])):
                num_passenger = passenger[i][j][h]
                if num_passenger > 0:
                    airplanes = [x - 1 for x in air_destination[h]]
                    available=[]
                    for airplane in airplanes:
                        if airplane<pre_airport[1]:
                            airport_id=0
                        else:
                            airport_id = 1
                        wait_time = chromosome1[airplane] - train_time[i][j] - turn_time[i][airport_id]
                        if  wait_time>0 and chromosome1[airplane]-train_time[i][j]<time_longer:
                            available.append(airplane)
                    # if len(available)==0:
                    #     print('i,j,h',i,j,h)
                    #     print('train_time[i][j]',train_time[i][j])
                    #     print("airplanes",airplanes)
                    #     print("np.array(airplane_time)[airplanes]",np.array(airplane_time)[airplanes])
                    #     print("chromosome1[airplanes]",chromosome1[airplanes])
                    if len(available)>0:
                        chromosome2[j+pre_station[i],available]=random_partition(num_passenger,len(available))

    return chromosome2

def penality2(chromosome2):
    penality=0
    pre_cont=np.sum(chromosome2,axis=0)
    not_seat=[]
    not_seat_num=0
    for i in range(len(pre_cont)):
        penality+=max(pre_cont[i]-airplane_cont[i],0)*10000
    for i in range(len(passenger)):
        for j in range(len(passenger[i])):
            for h in range(len(passenger[i][j])):
                num_passenger = passenger[i][j][h]
                if num_passenger > 0:
                    airplanes = [x - 1 for x in air_destination[h]]
                    value=num_passenger - chromosome2[j + pre_station[i], airplanes].sum()
                    if value != 0:
                        not_seat.append([j+pre_station[i],value,h])
                        not_seat_num+=abs(value)
    return penality, not_seat,not_seat_num#飞机容量惩罚，无座人数，无座情况

def function2(chromosome1,chromosome2):
    sum_value=0
    penality=0
    chromosome1=np.array(chromosome1)
    chromosome1 = chromosome1 * interval + airplane_time
    for i in range(len(passenger)):
        for j in range(len(passenger[i])):
            for h in range(len(passenger[i][j])):
                num_passenger = passenger[i][j][h]
                if num_passenger > 0:
                    airplanes = [x - 1 for x in air_destination[h]]
                    airplanes_time = chromosome1[airplanes]
                    for  airplane,id_time in zip(airplanes,airplanes_time):
                        if chromosome2[j+pre_station[i],airplane]>0:
                            if airplane < pre_airport[i]:
                                airport_id = 0
                            else:
                                airport_id = 1
                            wait_time=id_time-train_time[i][j]-turn_time[i][airport_id]
                            if wait_time<=time_confort[1] and wait_time>=time_confort[0]:
                                sum_value +=0
                            elif wait_time>time_confort[1] and id_time-train_time[i][j]<time_longer:
                                sum_value+=chromosome2[j+pre_station[i],airplane]*(wait_time-time_confort[1])*co_comfort[1]
                            elif wait_time<time_confort[0] and wait_time>0:
                                sum_value += chromosome2[j + pre_station[i], airplane] * (time_confort[0]-wait_time) * co_comfort[0]
                            elif  wait_time<=0 or id_time-train_time[i][j]>=time_longer:
                                penality+=chromosome2[j + pre_station[i], airplane]*10000
    return sum_value,penality#不满意度，非可行时间内人数惩罚





def question(chromosome1,chromosome2):
    f = defaultdict(float)
    penality_cont, not_seat, not_seat_num = penality2(chromosome2)
    sum_value, penality_infeasible = function2(chromosome1, chromosome2)
    f[1] = function1(chromosome1) + penality1(chromosome1)+penality_infeasible
    f[2]=sum_value+penality_cont+penality_infeasible
    return f,penality1(chromosome1),penality_infeasible,not_seat,penality_cont,not_seat_num


class Individual(object):
    def __init__(self):
        self.solution1 = None  # 实际为nparray类型，方便四则运算
        self.solution2 = None
        self.objective = defaultdict()
        self.result=None
        self.n = 0  # 解p被几个解支配
        self.rank = 0  # 解p所在层数
        self.S = []  # 解p支配解的集合
        self.distance = 0  # 拥挤度距离
        self.penality1=0
        self.penality_infeasible = 0#2为正常的惩罚：在不可行时间段内的惩罚
        self.not_seat=None
        self.penality_cont=0#飞机容量惩罚
        self.not_seat_num=0#没有分配人数
    def calculate_objective(self, objective_fun):
        """
        计算目标值
        :param objective_fun: 目标函数
        :return:
        """
        self.objective,self.penality1,self.penality_infeasible,self.not_seat,self.penality_cont,self.not_seat_num= objective_fun(self.solution1,self.solution2)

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

def crossover_mutation(parent1, parent2,objective_fun):
    poplength = len(parent1.solution1)
    offspring1 = Individual()
    offspring2 = Individual()
    offspring1.solution1 = np.empty(numofair,dtype=int)
    offspring2.solution1 = np.empty(numofair, dtype=int)
    offspring1.solution2 = np.empty((numoftrain,numofair), dtype=int)
    offspring2.solution2 = np.empty((numoftrain,numofair), dtype=int)
    offspring1.solution1 = parent1.solution1.copy()
    offspring2.solution1 = parent2.solution1.copy()
    offspring1.solution2 = parent1.solution2.copy()
    offspring2.solution2 = parent2.solution2.copy()
    num_max = interval_max // interval
    for i in range(poplength):
        if i not in inchange:
            rand = random.random()
            if rand < 0.75:
                offspring1.solution1[i]=parent2.solution1[i]
                offspring2.solution1[i] = parent1.solution1[i]

    for i in range(poplength):
        if i not in inchange:
            rand = random.random()
            if rand < 0.2:
                offspring1.solution1[i]=random.randint(-num_max,+num_max)
    for i in range(poplength):
        if i not in inchange:
            rand = random.random()
            if rand < 0.2:
                offspring2.solution1[i]=random.randint(-num_max,+num_max)

    for i in range(len(offspring1.solution2)):
        rand = random.random()
        if rand < 0.3:
            offspring1.solution2[i] = parent2.solution2[i]
            offspring2.solution2[i] = parent1.solution2[i]

    chromosome1=offspring1.solution1*interval+airplane_time
    chromosome2 = offspring2.solution1 * interval + airplane_time
    for i in range(len(passenger)):
        for j in range(len(passenger[i])):
            for h in range(len(passenger[i][j])):
                num_passenger = passenger[i][j][h]
                if num_passenger > 0:
                    rand = random.random()
                    if rand < 0.75:
                        airplanes = [x - 1 for x in air_destination[h]]
                        available = []
                        for airplane in airplanes:
                            if airplane < pre_airport[1]:
                                airport_id = 0
                            else:
                                airport_id = 1
                            wait_time = chromosome1[airplane] - train_time[i][j] - turn_time[i][airport_id]
                            if wait_time > 0 and chromosome1[airplane] - train_time[i][j] < time_longer:
                                available.append(airplane)
                        offspring1.solution2[j + pre_station[i], airplanes] = 0
                        if len(available)>0:

                            offspring1.solution2[j + pre_station[i], available] = random_partition(num_passenger, len(available))
    for i in range(len(passenger)):
        for j in range(len(passenger[i])):
            for h in range(len(passenger[i][j])):
                num_passenger = passenger[i][j][h]
                if num_passenger > 0:
                    rand = random.random()
                    if rand < 0.75:
                        airplanes = [x - 1 for x in air_destination[h]]
                        available = []
                        for airplane in airplanes:
                            if airplane < pre_airport[1]:
                                airport_id = 0
                            else:
                                airport_id = 1
                            wait_time = chromosome2[airplane] - train_time[i][j] - turn_time[i][airport_id]
                            if wait_time > 0 and chromosome2[airplane] - train_time[i][j] < 600:
                                available.append(airplane)
                        offspring2.solution2[j + pre_station[i], airplanes] = 0
                        if len(available) > 0:

                            offspring2.solution2[j + pre_station[i], available] = random_partition(num_passenger,len(available))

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
        while (parent1.solution1 == parent2.solution1).all() and (parent1.solution2 == parent2.solution2).all():  # 小细节all
            i = random.randint(0, popnum - 1)
            j = random.randint(0, popnum - 1)
            parent2 = binary_tornament(P[i], P[j])
        Two_offspring = crossover_mutation(parent1, parent2,objective_fun)
        Q.append(Two_offspring[0])
        Q.append(Two_offspring[1])

    return Q

def plot_P(P,ax):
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

def plot_pareto(L,ax):
    """
    给种群绘图
    :param P: 种群集合
    :return:
    """
    X = []
    Y = []
    for ind in L:
        X.append(ind.objective[1])
        Y.append(ind.objective[2])
    ax.scatter(X, Y, color='red', marker='o', s=40)


def main():
    # 初始化参数
    generations = 200  # 迭代次数
    popnum = 50  # 种群大小

    objective_fun = question

    # 生成第一代种群
    P = []
    for i in range(popnum):
        P.append(Individual())
        P[i].solution1 = creat_chromosome1()
        P[i].solution2 = creat_chromosome2(P[i].solution1)
        P[i].calculate_objective(objective_fun)  # 计算目标值

    # 快速非支配排序
    fast_non_dominated_sort(P)
    Q = make_new_pop(P,objective_fun)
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
            print(f"函数值为：{ind.objective}\n惩罚：{ind.penality1}and{ind.penality_infeasible}and{ind.penality_cont}没有分配到的人：{ind.not_seat_num}")
        Q_n = make_new_pop(P_n,objective_fun)

        # 将下一届的父代和子代成为当前的父代和子代
        P_t = P_n
        Q_t = Q_n

        # 可视化
        ax.clear()
        plt.title("current generation: " + str(gen_cur + 1))
        plot_P(P_t,ax)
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
            f.write(f"飞机调整时间: {ind.solution1},\n")
            f.write(f"分配情况: {ind.solution2},\n")
            f.write(f"目标值: {ind.objective},\n")
            f.write(f"每个火车人数分配: {np.sum(ind.solution2, axis=1)},\n")
            f.write(f"分配人数总和: {np.sum(ind.solution2)},\n")
            f.write(f"每个飞机分配人数: {np.sum(ind.solution2, axis=0)},\n")
            f.write(f"没有分配到的情况：{ind.not_seat}")
            f.write(f"没有分配到的人：{ind.not_seat_num}")
    print("每个解的输出文件已保存，可用 Excel 查看")
    plt.ioff()  # 关闭交互模式
    plt.show()  # 阻塞显示窗口，直到你手动关闭窗口
    input("按回车键退出...")  # 可选：等待用户输入后再退出
    return 0


if __name__ == "__main__":
    main()


        



