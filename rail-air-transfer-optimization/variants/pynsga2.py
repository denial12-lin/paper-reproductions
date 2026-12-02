import numpy as np
from pymoo.core.problem import ElementwiseProblem
from pymoo.algorithms.moo.nsga2 import NSGA2
from pymoo.optimize import minimize
from pymoo.core.callback import Callback
import random
import pandas as pd
import pulp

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
interval_max=30#飞机最大调整时间
limit_time=[10,30,60]#最大间隔时间
limit_num=[[9,22,39],[6,14,23]]#最多飞机个数
co_comfort=[0.005,0.003]#少等多等的舒适系数
inchange= [103, 104, 105, 106, 107, 108, 109, 110, 111, 112, 113, 114, 115, 116, 117, 118, 119, 120, 121, 122, 123, 124, 125, 126, 127, 128, 129, 130, 131, 132, 133, 134, 135, 136, 137, 138, 139, 140, 141, 142, 143, 144, 145,
        558, 559, 560, 561, 562, 563, 564, 565, 566, 567, 568, 569, 570, 571, 572, 573, 574, 575, 576, 577, 578, 579, 580, 581, 582, 583, 584, 585, 586, 587]#从头开始的
time_longer=1200
# 假设 distribution 函数如下（你的代码中已有）：
def distribution(chromosome1):
    """
    计算乘客的最优分配方案，并返回：
      assignment, total_dissatisfaction, assignment_cost_total, penalty_cost_total, unassigned_passengers
    """
    flight_time = np.array(chromosome1)

    # 构造候选飞机集合 candidate_flights[(i,j,h)]
    num_station = len(passenger)
    candidate_flights = {}
    for i in range(num_station):
        num_train = passenger[i].shape[0]
        num_dest = passenger[i].shape[1]
        for j in range(num_train):
            for h in range(num_dest):
                cand = []
                for flight in air_destination[h]:
                    k = flight - 1  # 转换为0-index
                    airport_id = 0 if k < pre_airport[1] else 1
                    t_train = train_time[i][j]
                    t_turn = turn_time[i][airport_id]
                    if (t_train + t_turn <= flight_time[k]) and ((flight_time[k] - t_train) < 600):
                        cand.append(k)
                candidate_flights[(i, j, h)] = cand

    def allocation_cost(i, j, h, k):
        airport_id = 0 if k < pre_airport[1] else 1
        t_train = train_time[i][j]
        t_turn = turn_time[i][airport_id]
        w = flight_time[k] - (t_train + t_turn)
        if w < time_confort[0]:
            return co_comfort[0] * (time_confort[0] - w)
        elif w > time_confort[1]:
            return co_comfort[1] * (w - time_confort[1])
        else:
            return 0.0

    penalty_cost = 1000

    prob = pulp.LpProblem("Global_Passenger_Assignment", pulp.LpMinimize)

    x = {}
    for key, cand in candidate_flights.items():
        i, j, h = key
        for k in cand:
            var_name = f"x_{i}_{j}_{h}_{k}"
            x[(i, j, h, k)] = pulp.LpVariable(var_name, lowBound=0, cat="Integer")

    s = {}
    for i in range(num_station):
        num_train = passenger[i].shape[0]
        num_dest = passenger[i].shape[1]
        for j in range(num_train):
            for h in range(num_dest):
                var_name = f"s_{i}_{j}_{h}"
                s[(i, j, h)] = pulp.LpVariable(var_name, lowBound=0, cat="Integer")

    objective_terms = []
    for (i, j, h, k), var in x.items():
        cost = allocation_cost(i, j, h, k)
        objective_terms.append(cost * var)
    for key, slack_var in s.items():
        objective_terms.append(penalty_cost * slack_var)
    prob += pulp.lpSum(objective_terms), "Total_Dissatisfaction"

    for i in range(num_station):
        num_train = passenger[i].shape[0]
        num_dest = passenger[i].shape[1]
        for j in range(num_train):
            for h in range(num_dest):
                group_size = int(passenger[i][j, h])
                if candidate_flights[(i, j, h)]:
                    prob += (pulp.lpSum([x[(i, j, h, k)] for k in candidate_flights[(i, j, h)]])
                             + s[(i, j, h)] == group_size), f"Assign_{i}_{j}_{h}"
                else:
                    prob += s[(i, j, h)] == group_size, f"Assign_{i}_{j}_{h}_no_candidate"

    num_total_flights = len(flight_time)
    for k in range(num_total_flights):
        prob += pulp.lpSum([x[(i, j, h, k)]
                            for (i, j, h, k_prime) in x if k_prime == k]) <= airplane_cont[k], f"Capacity_{k}"

    solver = pulp.PULP_CBC_CMD(msg=0)
    prob.solve(solver)
    print("正在求解。。。")

    assignment = {}
    for (i, j, h, k), var in x.items():
        if var.varValue is not None and var.varValue > 0:
            assignment[(i, j, h, k)] = int(var.varValue)

    unassigned_passengers = {}
    for key, slack_var in s.items():
        if slack_var.varValue is not None and slack_var.varValue > 0:
            unassigned_passengers[key] = int(slack_var.varValue)

    assignment_cost_total = sum(
        allocation_cost(i, j, h, k) * x[(i, j, h, k)].varValue
        for (i, j, h, k) in x if x[(i, j, h, k)].varValue is not None
    )
    penalty_cost_total = sum(
        penalty_cost * s[(i, j, h)].varValue
        for (i, j, h) in s if s[(i, j, h)].varValue is not None
    )

    total_dissatisfaction = assignment_cost_total + penalty_cost_total
    return assignment, total_dissatisfaction, assignment_cost_total, penalty_cost_total, unassigned_passengers


# -----------------------
# 定义多目标问题，用于飞机调整（决策变量为每架飞机调整步数，每步 interval 分钟）
# 目标 1：总调整时间最小
# 目标 2：乘客分配不满意度最小
num_max = interval_max // interval  # 允许的最大步数
n_air = len(airplane_time)  # 飞机数


class AircraftAdjustmentProblem(ElementwiseProblem):
    def __init__(self):
        # 决策变量个数等于飞机数，变量取值范围为 [-num_max, num_max]
        xl = np.array([-num_max] * n_air)
        xu = np.array([num_max] * n_air)
        super().__init__(n_var=n_air, n_obj=2, n_constr=0, xl=xl, xu=xu, elementwise=True)

    def _evaluate(self, x, out, *args, **kwargs):
        # 调整后的飞机起飞时间 = 原始飞机时间 + x * interval
        adjusted_flight_times = airplane_time + x * interval

        # 目标1：飞机总调整时间（分钟）
        f1 = np.sum(np.abs(x)) * interval

        # 目标2：乘客分配不满意度，通过 distribution 计算
        # distribution 返回 (assignment, total_dissatisfaction, assignment_cost_total, penalty_cost_total, unassigned_passengers)
        _, total_dissatisfaction, assignment_cost_total, penalty_cost_total, _ = distribution(adjusted_flight_times)
        f2 = total_dissatisfaction

        out["F"] = [f1, f2]
        # 同时保存惩罚值信息到额外属性 "P"
        out["P"] = [assignment_cost_total, penalty_cost_total]


# -----------------------
# 定义自定义回调函数，在每代结束时输出目标值和惩罚值
class MyCallback(Callback):
    def __init__(self):
        super().__init__()
        self.history = []

    def notify(self, algorithm):
        gen = algorithm.n_gen
        pop = algorithm.pop
        F = pop.get("F")  # 目标值数组 shape=(pop_size,2)
        # 获取保存的惩罚值，如果有
        # 这里假设每个个体存储了 "P" 属性，形如 [assignment_cost_total, penalty_cost_total]
        P = pop.get("P")
        print(f"Generation {gen}:")
        for i, (f, p) in enumerate(zip(F, P)):
            print(f"  Individual {i}: Obj = {f}, Penalty = {p}")
        self.history.append((gen, F.copy(), P.copy()))


# -----------------------
# 运行 NSGA-II 求解
algorithm = NSGA2(pop_size=100)
termination = ('n_gen', 200)
callback = MyCallback()

res = minimize(AircraftAdjustmentProblem(),
               algorithm,
               termination,
               seed=1,
               callback=callback,
               verbose=True)

# 输出最终 Pareto 前沿
print("Final Pareto Front (Objective Values):")
print(res.F)
print("Final Pareto Solutions (Adjustment Steps):")
print(res.X)
