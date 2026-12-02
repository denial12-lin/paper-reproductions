from distribution import distribution

import matplotlib
import numpy as np
import matplotlib.pyplot as plt
from collections import defaultdict
import time
from bisect import bisect_right
import random
import os

import pandas as pd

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
# 导入pymoo库 (使用新的导入方式)
from pymoo.core.problem import ElementwiseProblem
from pymoo.algorithms.moo.moead import MOEAD
from pymoo.decomposition.tchebicheff import Tchebicheff
from pymoo.operators.sampling.rnd import IntegerRandomSampling
from pymoo.operators.crossover.sbx import SBX
from pymoo.operators.mutation.pm import PM
from pymoo.optimize import minimize
from pymoo.core.callback import Callback
from pymoo.visualization.scatter import Scatter
from pymoo.util.ref_dirs import get_reference_directions



# 定义问题类
class AirportSchedulingProblem(ElementwiseProblem):
    def __init__(self):
        # 定义变量范围: numofair个变量，每个取值范围是[-interval_max/interval, interval_max/interval]
        n_var = numofair
        xl = np.ones(n_var) * (-interval_max / interval)
        xu = np.ones(n_var) * (interval_max / interval)

        # 对不能调整的飞机，将区间设为[0, 0]
        for idx in inchange:
            xl[idx] = 0
            xu[idx] = 0

        # 定义两个目标函数
        n_obj = 2

        # 没有额外约束（约束会在目标函数中以惩罚方式处理）
        n_constr = 0

        super().__init__(n_var=n_var, n_obj=n_obj, n_constr=n_constr, xl=xl, xu=xu,
                         vtype=int)  # 使用整数类型变量

    def _evaluate(self, x, out, *args, **kwargs):
        # 确保决策变量是整数
        x = np.rint(x).astype(int)

        # 计算目标值和惩罚值
        f, penalty_value, assignment_cost_total, penalty_cost_total, assignment, unassigned_passengers = question_optimized(
            x)

        # 设置输出
        out["F"] = np.array([f[1], f[2]])

        # 存储额外信息供后续分析
        out["penalty"] = penalty_value
        out["assignment_cost"] = assignment_cost_total
        out["penalty_cost"] = penalty_cost_total
        out["assignment"] = assignment
        out["unassigned"] = unassigned_passengers


# 定义回调函数用于监控和可视化
class MyCallback(Callback):
    def __init__(self):
        super().__init__()
        self.data["best_f1"] = []
        self.data["best_f2"] = []
        self.data["valid_solutions"] = []
        self.start_time = time.time()

        # 创建图形
        self.fig, self.ax = plt.subplots(figsize=(10, 8))
        plt.ion()
        plt.show()

    def notify(self, algorithm):
        # 从当前种群中获取有效解
        pop = algorithm.pop
        F = pop.get("F")

        # 获取额外数据
        penalties = pop.get("penalty")
        penalty_costs = pop.get("penalty_cost")

        # 找出有效解（无惩罚和无未分配乘客）
        valid_mask = (penalties == 0) & (penalty_costs == 0)
        valid_solutions = np.sum(valid_mask)

        # 记录有效解数量
        self.data["valid_solutions"].append(valid_solutions)

        # 获取最优目标值
        if np.any(valid_mask):
            valid_F = F[valid_mask]
            best_f1 = np.min(valid_F[:, 0]) if len(valid_F) > 0 else np.inf
            best_f2 = np.min(valid_F[:, 1]) if len(valid_F) > 0 else np.inf
        else:
            best_f1 = np.inf
            best_f2 = np.inf

        self.data["best_f1"].append(best_f1)
        self.data["best_f2"].append(best_f2)

        # 绘制当前种群
        self.ax.clear()

        # 所有解
        self.ax.scatter(F[:, 0], F[:, 1], color='blue', s=20, alpha=0.6)

        # 有效解（无惩罚值）
        if np.any(valid_mask):
            self.ax.scatter(F[valid_mask, 0], F[valid_mask, 1], color='red', s=40)

        # 更新标题和坐标
        current_time = time.time() - self.start_time
        gen = algorithm.n_gen
        self.ax.set_title(f"第 {gen} 代 - 总用时: {current_time / 60:.1f}分钟 - 有效解: {valid_solutions}")
        self.ax.set_xlabel('F1：飞机调整总时间')
        self.ax.set_ylabel('F2：旅客不满意度')
        self.ax.grid(True)

        # 输出当前迭代信息
        print(f"\n第 {gen} 代:")
        print(f"有效解数量: {valid_solutions}")
        print(f"最佳F1值: {best_f1:.2f}, 最佳F2值: {best_f2:.2f}")
        print(f"当前用时: {current_time:.2f}秒 ({current_time / 60:.2f}分钟)")

        # 如果有有效解，展示前几个最优解的详细信息
        if np.any(valid_mask):
            valid_indices = np.where(valid_mask)[0]
            max_to_show = min(3, len(valid_indices))

            print("\n部分最优解详情:")
            for i in range(max_to_show):
                idx = valid_indices[i]
                print(f"解 {i + 1}:")
                print(f"  - F1: {F[idx, 0]:.2f}, F2: {F[idx, 1]:.2f}")
                print(f"  - 分配不满意度: {pop[idx].get('assignment_cost'):.2f}")
                print(f"  - 未分配人数: {pop[idx].get('penalty_cost') / 1000:.2f}")

        plt.draw()
        plt.pause(0.1)


# 从原始代码中保留必要的函数
def penality1_optimized(chromosome1):
    """优化的惩罚函数计算"""
    chromosome1 = np.array(chromosome1)

    # 直接检查并计算所有违反约束的值
    positions = np.where(np.abs(chromosome1) > (interval_max / interval))
    sum_values = np.sum(np.abs(chromosome1[positions])) * 1000000

    for i in range(1, len(pre_airport)):
        # 提取当前机场的飞机调整时间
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
                sum_values += 100000

            # 30分钟窗口
            start_idx = bisect_right(sorted_time, sorted_time[j] - limit_time[1], 0, j)
            count = j - start_idx
            if count > limit_num[i - 1][1]:
                sum_values += 100000

            # 60分钟窗口
            start_idx = bisect_right(sorted_time, sorted_time[j] - limit_time[2], 0, j)
            count = j - start_idx
            if count > limit_num[i - 1][2]:
                sum_values += 100000

    return sum_values


def function1_optimized(chromosome1):
    """优化的第一个目标函数计算"""
    return np.sum(np.abs(chromosome1)) * interval



def question_optimized(chromosome1):
    """优化的整体目标函数计算"""
    # 计算第一个目标
    f1_value = function1_optimized(chromosome1)
    penalty_value = penality1_optimized(chromosome1)
    # 计算飞行时间
    fly_time = chromosome1 * interval + airplane_time
    # 计算第二个目标
    assignment, total_dissatisfaction, assignment_cost_total, penalty_cost_total, unassigned_passengers = distribution(
        fly_time)
    # 组织结果
    f = defaultdict(float)
    f[1] = f1_value + penalty_value+ penalty_cost_total
    f[2] = total_dissatisfaction+ penalty_value

    return f, penalty_value, assignment_cost_total, penalty_cost_total, assignment, unassigned_passengers


# 主函数 - 使用pymoo MOEA/D优化
def main_moead():
    """使用pymoo框架的MOEA/D算法进行优化"""
    print("开始使用pymoo的MOEA/D算法进行优化...")

    # 创建问题实例
    problem = AirportSchedulingProblem()

    # 创建参考方向（用于分解）
    ref_dirs = get_reference_directions("das-dennis", 2, n_partitions=12)

    # 配置MOEA/D算法
    algorithm = MOEAD(
        sampling=IntegerRandomSampling(),
        crossover=SBX(prob=0.9, eta=15),
        mutation=PM(prob=0.1, eta=20),
        ref_dirs=ref_dirs,
        n_neighbors=15,  # 邻居数量
        decomposition=Tchebicheff(),  # 切比雪夫分解对象
        prob_neighbor_mating=0.7,  # 从邻居中选择父代的概率
    )

    # 创建回调对象
    callback = MyCallback()

    # 记录开始时间
    start_time = time.time()

    # 运行优化
    res = minimize(
        problem,
        algorithm,
        ('n_gen', 150),  # 150代的迭代
        callback=callback,
        seed=42,
        verbose=True
    )

    # 计算总时间
    total_time = time.time() - start_time

    # 输出结果
    print("\n优化完成!")
    print(f"总计算用时: {total_time:.2f}秒 ({total_time / 60:.2f}分钟)")

    # 绘制最终结果
    plot = Scatter()
    plot.add(res.F, color="blue", alpha=0.6)

    # 提取有效解
    valid_mask = (res.pop.get("penalty") == 0) & (res.pop.get("penalty_cost") == 0)
    if np.any(valid_mask):
        valid_F = res.F[valid_mask]
        plot.add(valid_F, color="red", s=40)

    # 保存有效解
    valid_solutions = np.where(valid_mask)[0]
    print(f"最终找到 {len(valid_solutions)} 个有效Pareto解")

    # 保存结果
    for q, idx in enumerate(valid_solutions, start=1):
        filename = f"output_MOEAD_{q}.csv"
        with open(filename, "w", encoding="utf-8") as f:
            f.write(f"第{q}个解：\n")
            X = res.X[idx].astype(int)
            f.write(f"飞机调整时间: {X}\n")
            f.write(f"飞机调整惩罚: {res.pop[idx].get('penalty')}\n")
            f.write(f"分配方式: {res.pop[idx].get('assignment')}\n")
            f.write(f"目标值: {res.F[idx]}\n")
            f.write(f"未分配情况: {res.pop[idx].get('unassigned')}\n")
            f.write(f"未分配人员: {res.pop[idx].get('penalty_cost') / 1000}\n")
            f.write(f"分配人员不满意度: {res.pop[idx].get('assignment_cost')}")

    print("所有解的输出文件已保存，可用Excel查看")
    plt.ioff()
    plot.show()

    input("按回车键退出...")
    return res


# 主函数 - 使用pymoo AGE-MOEA优化
def main_agemoea():
    """使用pymoo框架的AGE-MOEA算法进行优化"""
    # 导入AGE-MOEA算法
    try:
        from pymoo.algorithms.moo.age import AGEMOEA

        print("开始使用pymoo的AGE-MOEA算法进行优化...")

        # 创建问题实例
        problem = AirportSchedulingProblem()

        # 配置AGE-MOEA算法
        algorithm = AGEMOEA(
            pop_size=75,
            sampling=IntegerRandomSampling(),
            crossover=SBX(prob=0.9, eta=15),
            mutation=PM(prob=0.1, eta=20),
            eliminate_duplicates=True
        )

        # 创建回调对象
        callback = MyCallback()

        # 记录开始时间
        start_time = time.time()

        # 运行优化
        res = minimize(
            problem,
            algorithm,
            ('n_gen', 150),  # 150代的迭代
            callback=callback,
            seed=42,
            verbose=True
        )

        # 计算总时间
        total_time = time.time() - start_time

        # 输出结果
        print("\n优化完成!")
        print(f"总计算用时: {total_time:.2f}秒 ({total_time / 60:.2f}分钟)")

        # 绘制最终结果
        plot = Scatter()
        plot.add(res.F, color="blue", alpha=0.6)

        # 提取有效解
        valid_mask = (res.pop.get("penalty") == 0) & (res.pop.get("penalty_cost") == 0)
        if np.any(valid_mask):
            valid_F = res.F[valid_mask]
            plot.add(valid_F, color="red", s=40)

        # 保存有效解
        valid_solutions = np.where(valid_mask)[0]
        print(f"最终找到 {len(valid_solutions)} 个有效Pareto解")

        # 保存结果
        for q, idx in enumerate(valid_solutions, start=1):
            filename = f"output_AGEMOEA_{q}.csv"
            with open(filename, "w", encoding="utf-8") as f:
                f.write(f"第{q}个解：\n")
                X = res.X[idx].astype(int)
                f.write(f"飞机调整时间: {X}\n")
                f.write(f"飞机调整惩罚: {res.pop[idx].get('penalty')}\n")
                f.write(f"分配方式: {res.pop[idx].get('assignment')}\n")
                f.write(f"目标值: {res.F[idx]}\n")
                f.write(f"未分配情况: {res.pop[idx].get('unassigned')}\n")
                f.write(f"未分配人员: {res.pop[idx].get('penalty_cost') / 1000}\n")
                f.write(f"分配人员不满意度: {res.pop[idx].get('assignment_cost')}")

        print("所有解的输出文件已保存，可用Excel查看")
        plt.ioff()
        plot.show()

        input("按回车键退出...")
        return res

    except ImportError:
        print("AGE-MOEA算法在当前pymoo版本不可用，请使用MOEA/D算法")
        return main_moead()


if __name__ == "__main__":
    # 尝试导入MOPSO，如果成功则使用MOPSO
    try:
        from pymoo.algorithms.moo.mopso import MOPSO


        def main_mopso():
            """使用pymoo框架的多目标粒子群优化"""
            print("开始使用pymoo的MOPSO算法进行优化...")

            # 创建问题实例
            problem = AirportSchedulingProblem()

            # 配置MOPSO算法
            algorithm = MOPSO(
                pop_size=75,  # 粒子数量
                sampling=IntegerRandomSampling(),
                mutation=PM(prob=0.1, eta=20),
                n_partitions=10  # 用于自适应网格的分区数
            )

            # 创建回调对象
            callback = MyCallback()

            # 记录开始时间
            start_time = time.time()

            # 运行优化
            res = minimize(
                problem,
                algorithm,
                ('n_gen', 150),  # 150代的迭代
                callback=callback,
                seed=42,
                verbose=True
            )

            # 计算总时间
            total_time = time.time() - start_time

            # 输出结果
            print("\n优化完成!")
            print(f"总计算用时: {total_time:.2f}秒 ({total_time / 60:.2f}分钟)")

            # 绘制最终结果
            plot = Scatter()
            plot.add(res.F, color="blue", alpha=0.6)

            # 提取有效解
            valid_mask = (res.pop.get("penalty") == 0) & (res.pop.get("penalty_cost") == 0)
            if np.any(valid_mask):
                valid_F = res.F[valid_mask]
                plot.add(valid_F, color="red", s=40)

            # 保存有效解
            valid_solutions = np.where(valid_mask)[0]
            print(f"最终找到 {len(valid_solutions)} 个有效Pareto解")

            # 保存结果
            for q, idx in enumerate(valid_solutions, start=1):
                filename = f"output_MOPSO_{q}.csv"
                with open(filename, "w", encoding="utf-8") as f:
                    f.write(f"第{q}个解：\n")
                    X = res.X[idx].astype(int)
                    f.write(f"飞机调整时间: {X}\n")
                    f.write(f"飞机调整惩罚: {res.pop[idx].get('penalty')}\n")
                    f.write(f"分配方式: {res.pop[idx].get('assignment')}\n")
                    f.write(f"目标值: {res.F[idx]}\n")
                    f.write(f"未分配情况: {res.pop[idx].get('unassigned')}\n")
                    f.write(f"未分配人员: {res.pop[idx].get('penalty_cost') / 1000}\n")
                    f.write(f"分配人员不满意度: {res.pop[idx].get('assignment_cost')}")

            print("所有解的输出文件已保存，可用Excel查看")
            plt.ioff()
            plot.show()

            input("按回车键退出...")
            return res


        print("发现MOPSO可用，尝试使用MOPSO算法...")
        result = main_mopso()
    except ImportError:
        # 尝试使用AGE-MOEA
        print("MOPSO不可用，尝试AGE-MOEA算法...")
        try:
            from pymoo.algorithms.moo.age import AGEMOEA

            result = main_agemoea()
        except ImportError:
            # 如果AGE-MOEA也不可用，使用MOEA/D
            print("AGE-MOEA不可用，使用MOEA/D算法...")
            result = main_moead()