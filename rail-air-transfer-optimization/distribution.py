import time
from functools import lru_cache

import pandas as pd
import numpy as np

import matplotlib.pyplot as plt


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


time_confort=[15,60]#最舒适时间的上下限
interval=5#飞机调整时间间隔
interval_max=30#飞机最大调整时间
limit_time=[10,30,60]#最大间隔时间
limit_num=[[9,22,39],[6,14,23]]#最多飞机个数
co_comfort=[0.005,0.003]#少等多等的舒适系数
inchange= [103, 104, 105, 106, 107, 108, 109, 110, 111, 112, 113, 114, 115, 116, 117, 118, 119, 120, 121, 122, 123, 124, 125, 126, 127, 128, 129, 130, 131, 132, 133, 134, 135, 136, 137, 138, 139, 140, 141, 142, 143, 144, 145,
        558, 559, 560, 561, 562, 563, 564, 565, 566, 567, 568, 569, 570, 571, 572, 573, 574, 575, 576, 577, 578, 579, 580, 581, 582, 583, 584, 585, 586, 587]#从头开始的
time_longer=1200


import numpy as np
import pulp
from collections import defaultdict


def distribution(chromosome1):
    """
    参数：
        chromosome1: list[int] - 每架飞机的起飞时间（替换原始 airplane_time）
    返回：
        assignment: dict - 乘客的分配方案 {(i, j, h, k): 分配人数}
        total_dissatisfaction: float - 总不满意度
        assignment_cost_total: float - 乘客分配成本
        penalty_cost_total: float - 未分配乘客惩罚成本
        unassigned_passengers: dict - 未分配乘客信息
    """
    # 用染色体更新飞机起飞时间
    start_time = time.time()
    flight_time = np.array(chromosome1)
    num_station = len(passenger)  # 站点数（火车站数）
    penalty_cost = 1000  # 未分配乘客的惩罚成本

    # 预先计算每个机场ID的映射
    airport_ids = [0 if k < pre_airport[1] else 1 for k in range(len(flight_time))]

    # 提前计算所有火车发车时间
    all_train_times = {(i, j): train_time[i][j]
                       for i in range(num_station)
                       for j in range(len(train_time[i]))}

    # 预先计算时间舒适度约束
    time_comfort_lower = time_confort[0]
    time_comfort_upper = time_confort[1]
    comfort_coef_lower = co_comfort[0]
    comfort_coef_upper = co_comfort[1]

    # 使用字典推导式一次性构建
    candidate_flights = {}
    flight_cost_cache = {}  # 预计算分配成本

    for i in range(num_station):
        num_train = passenger[i].shape[0]
        num_dest = passenger[i].shape[1]
        for j in range(num_train):
            t_train = all_train_times[(i, j)]
            for h in range(num_dest):
                if passenger[i][j, h] <= 0:  # 跳过没有乘客的情况
                    continue

                # 计算候选飞机
                cand = []
                for flight_idx in [f - 1 for f in air_destination[h]]:
                    airport_id = airport_ids[flight_idx]
                    t_turn = turn_time[i][airport_id]
                    if t_train + t_turn <= flight_time[flight_idx] and (flight_time[flight_idx] - t_train) < 600:
                        cand.append(flight_idx)

                        # 提前计算分配成本并缓存
                        w = flight_time[flight_idx] - (t_train + t_turn)
                        if w < time_comfort_lower:
                            cost = comfort_coef_lower * (time_comfort_lower - w)
                        elif w > time_comfort_upper:
                            cost = comfort_coef_upper * (w - time_comfort_upper)
                        else:
                            cost = 0.0
                        flight_cost_cache[(i, j, h, flight_idx)] = cost

                candidate_flights[(i, j, h)] = cand

    # ----------------------------

    prob = pulp.LpProblem("Global_Passenger_Assignment", pulp.LpMinimize)

    # 决策变量：x[(i,j,h,k)]，只为有候选飞机的情况创建变量
    x = {}
    objective_terms = []

    # 创建未分配乘客变量和约束
    s = {}
    constraints_count = 0

    # 预先计算每个飞机的容量约束表达式
    capacity_constraints = {k: [] for k in range(len(flight_time))}

    for i in range(num_station):
        num_train = passenger[i].shape[0]
        num_dest = passenger[i].shape[1]
        for j in range(num_train):
            for h in range(num_dest):
                group_size = int(passenger[i][j, h])
                if group_size <= 0:  # 跳过没有乘客的情况
                    continue

                # 为每个乘客组创建未分配变量
                var_name = f"s_{i}_{j}_{h}"
                s[(i, j, h)] = pulp.LpVariable(var_name, lowBound=0, cat="Integer")
                objective_terms.append(penalty_cost * s[(i, j, h)])

                # 获取候选飞机
                cand = candidate_flights.get((i, j, h), [])
                if cand:
                    # 为每个候选飞机创建分配变量
                    group_vars = []
                    for k in cand:
                        var_name = f"x_{i}_{j}_{h}_{k}"
                        x[(i, j, h, k)] = pulp.LpVariable(var_name, lowBound=0, cat="Integer")
                        cost = flight_cost_cache[(i, j, h, k)]
                        objective_terms.append(cost * x[(i, j, h, k)])
                        group_vars.append(x[(i, j, h, k)])

                        # 更新容量约束
                        capacity_constraints[k].append(x[(i, j, h, k)])

                    # 添加分配约束
                    prob += (
                            pulp.lpSum(group_vars) + s[(i, j, h)] == group_size
                    ), f"Assign_{constraints_count}"
                    constraints_count += 1
                else:
                    # 如果无候选飞机，则所有乘客都记作未分配
                    prob += s[(i, j, h)] == group_size, f"Assign_{constraints_count}_no_candidate"
                    constraints_count += 1

    # 添加目标函数
    prob += pulp.lpSum(objective_terms), "Total_Dissatisfaction"

    # 添加飞机容量约束
    for k, vars_list in capacity_constraints.items():
        if vars_list:
            prob += pulp.lpSum(vars_list) <= airplane_cont[k], f"Capacity_{k}"

    # 求解模型
    solver = pulp.GUROBI_CMD(msg=0, timeLimit=60, logPath="")  # 添加时间限制
    print("正在求解...")
    prob.solve(solver)

    # ----------------------------
    # 解析结果
    assignment = {
        (i, j, h, k): int(var.varValue)
        for (i, j, h, k), var in x.items()
        if var.varValue is not None and var.varValue > 0
    }
    unassigned_passengers = {
        key: int(slack_var.varValue)
        for key, slack_var in s.items()
        if slack_var.varValue is not None and slack_var.varValue > 0
    }


    assignment_cost_total = sum(
        flight_cost_cache[(i, j, h, k)] * var.varValue
        for (i, j, h, k), var in x.items()
        if var.varValue is not None and var.varValue > 0
    )

    penalty_cost_total = sum(
        penalty_cost * var.varValue
        for var in s.values()
        if var.varValue is not None and var.varValue > 0
    )

    total_dissatisfaction = assignment_cost_total + penalty_cost_total
    end_time = time.time()
    print(f"求解时间: {end_time - start_time:.4f} 秒")
    return assignment, total_dissatisfaction, assignment_cost_total, penalty_cost_total, unassigned_passengers

def main():
    assignment, total_dissatisfaction, assignment_cost_total, penalty_cost_total, unassigned_passengers = distribution(
        airplane_time)
    print(assignment)
    print("未分配", unassigned_passengers)

if __name__ == "__main__":
    main()
