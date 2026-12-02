import numpy as np
import os
import re
from datetime import datetime

from config import DATA_PATH, IIS_OUTPUT_DIR, SSG_OUTPUT_DIR

# 是否在 SP 不可行时执行诊断性二次求解并输出 IIS 文件。
ENABLE_SP_IIS = False

# 业务口径：SP 固定读取规则生成的数据副本，避免工作目录变化或旧主数据影响实验口径。
data = np.load(DATA_PATH, allow_pickle=True)

baseMVA = float(data['baseMVA'])  # 系统基准功率（MVA）

# 母线、支路、发电机原始数据（NumPy数组）
bus = data['bus']              # 母线数据，每行：[BUS_I, PD, QD, ...]
branch = data['branch']        # 支路数据

gen = data['gen']              # 发电机数据

# 列名（用于还原 DataFrame，非建模必需）
bus_columns = data['bus_columns'].tolist()
branch_columns = data['branch_columns'].tolist()
gen_columns = data['gen_columns'].tolist()

# ------------------ 系统配置 ------------------
T = int(data['T'])                     # 时间段数（24小时）
K = int(data['K'])                     # 快充站（FCS）数量
N_ev = int(data['N_ev'])               # 电动汽车（EV）总数
N_controllable = int(data['N_controllable'])   # 可控EV数量（上层可优化）
N_uncontrollable = N_ev - N_controllable       # 不可控EV数量（下层最坏响应）

# FCS接入的配电网母线编号（MATPOWER节点号，从1开始）
FCS_NODES = data['FCS_NODES'].tolist()  # 例如 [23, 35, 42, 47]

# ------------------ 电价参数（LToU）------------------
pi_avg = float(data['pi_avg'])   # 日平均充电电价（$/kWh）
pi_min = float(data['pi_min'])   # 电价下限（$/kWh）
pi_max = float(data['pi_max'])   # 电价上限（$/kWh）
S = int(data['S'])               # 离散价格段数（S=9）
price_segments = data['price_segments']  # 离散价格候选集 [0.075, 0.1, ..., 0.225]（$/kWh）

# ------------------ 时序负荷与光伏 ------------------
# base_load/base_q_load/pv_power 均为建模用 pu；换算到 MW/MVar 需乘以 baseMVA
base_load = data['base_load']   # 形状 (N_bus, T)，有功基础负荷 pu
base_q_load = data['base_q_load']  # 形状 (N_bus, T)，无功基础负荷 pu
pv_power = data['pv_power']     # 形状 (N_bus, T)，光伏有功出力 pu；母线12配置 1 MW 光伏
# ------------------ EV 用户行为参数 ------------------
En = float(data['En'])          # 每辆EV所需充电能量（kWh）
Pn = float(data['Pn'])          # 建模用 EV 充电功率 pu；物理值为 80 kW = 0.08 MW

# T_tr[n, k]：EV n 到 FCS k 的行驶时间（小时），用于计算距离成本
T_tr = data['T_tr']             # 形状 (N_ev, K)

# eta[n, t]：EV n 在时段 t 的“插枪时间不适感”（无量纲）
eta = data['eta']               # 形状 (N_ev, T)
#   - 白天（9:00–22:00）：[0.0, 0.5]（较舒适）
#   - 夜间（23:00–8:00）：[0.5, 1.5]（较不适）

# alpha[n], beta[n], gamma[n]：EV n 对三项成本的偏好权重（满足 α+β+γ=1）
alpha = data['alpha']           # 充电费用权重
beta = data['beta']             # 行驶距离权重
gamma = data['gamma']           # 时间不适权重
# 不可控车辆索引 (0-based)
price_span = max(pi_max - pi_min, 1e-9)
T_tr_min = float(np.min(T_tr))
T_tr_span = max(float(np.max(T_tr) - T_tr_min), 1e-9)
eta_max = max(float(np.max(eta)), 1e-9)

# User cost mode:
#   "normalized"   keeps the current balanced synthetic-data behavior.
#   "paper"        uses the paper-like original units: alpha*pi*En + beta*T_tr + gamma*eta.
#   "paper_scaled" keeps the paper-like form but allows scale calibration for T_tr and eta.
# 业务口径：下层用户目标按论文式 C_{n,k,t}=alpha*pi*En+beta*T_tr+gamma*eta，不做归一化。
USER_COST_MODE = "paper"
TRAVEL_COST_SCALE = 1.0
ETA_COST_SCALE = 1.0
ENERGY_PER_EV = En


def selected_user_cost_expr(n, k, t, I, phi):
    """
    构造 EV n 已选择方案 (k, t) 的用户成本表达式。

    用于近优约束左侧 sum I*C，其中价格项通过 phi = I*pi 线性化。
    n、k、t 均为 1-based 索引。

    Args:
        n: EV 编号，1-based。
        k: FCS 编号，1-based。
        t: 时间段编号，1-based。
        I: Gurobi 二进制选择变量 I[n,k,t]。
        phi: Gurobi 辅助变量 phi[n,k,t]，表示 I[n,k,t] * pi[k,t]。

    Returns:
        Gurobi 线性表达式，表示加权用户成本。
    """
    if USER_COST_MODE == "normalized":
        price_term = (phi[n, k, t] - pi_min * I[n, k, t]) / price_span
        travel_term = ((T_tr[n - 1, k - 1] - T_tr_min) / T_tr_span) * I[n, k, t]
        eta_term = (eta[n - 1, t - 1] / eta_max) * I[n, k, t]
    elif USER_COST_MODE == "paper":
        price_term = ENERGY_PER_EV * phi[n, k, t]
        travel_term = T_tr[n - 1, k - 1] * I[n, k, t]
        eta_term = eta[n - 1, t - 1] * I[n, k, t]
    elif USER_COST_MODE == "paper_scaled":
        price_term = ENERGY_PER_EV * phi[n, k, t]
        travel_term = TRAVEL_COST_SCALE * T_tr[n - 1, k - 1] * I[n, k, t]
        eta_term = ETA_COST_SCALE * eta[n - 1, t - 1] * I[n, k, t]
    else:
        raise ValueError(f"Unsupported USER_COST_MODE: {USER_COST_MODE}")
    return alpha[n - 1] * price_term + beta[n - 1] * travel_term + gamma[n - 1] * eta_term


def candidate_user_cost_expr(n, k, t, pi):
    """
    构造 EV n 候选方案 (k, t) 的用户成本表达式。

    用于 zn 下界约束 zn <= C[n,k,t]。该函数不包含 I[n,k,t]，
    表示 EV n 在固定候选 FCS 和时间段下的成本。
    n、k、t 均为 1-based 索引。

    Args:
        n: EV 编号，1-based。
        k: FCS 编号，1-based。
        t: 时间段编号，1-based。
        pi: Gurobi 电价变量 pi[k,t]。

    Returns:
        Gurobi 线性表达式，表示候选方案的加权用户成本。
    """
    if USER_COST_MODE == "normalized":
        price_term = (pi[k, t] - pi_min) / price_span
        travel_term = (T_tr[n - 1, k - 1] - T_tr_min) / T_tr_span
        eta_term = eta[n - 1, t - 1] / eta_max
    elif USER_COST_MODE == "paper":
        price_term = ENERGY_PER_EV * pi[k, t]
        travel_term = T_tr[n - 1, k - 1]
        eta_term = eta[n - 1, t - 1]
    elif USER_COST_MODE == "paper_scaled":
        price_term = ENERGY_PER_EV * pi[k, t]
        travel_term = TRAVEL_COST_SCALE * T_tr[n - 1, k - 1]
        eta_term = ETA_COST_SCALE * eta[n - 1, t - 1]
    else:
        raise ValueError(f"Unsupported USER_COST_MODE: {USER_COST_MODE}")
    return alpha[n - 1] * price_term + beta[n - 1] * travel_term + gamma[n - 1] * eta_term


def get_user_choice_cost(n, k, t, fixed_prices):
    """
    计算固定电价下 EV n 选择方案 (k, t) 的数值成本。

    用于反事实排序阶段，在不引入 Gurobi 变量的情况下评估用户成本。
    成本模式与 USER_COST_MODE 保持一致。
    n、k、t 均为 1-based 索引。

    Args:
        n: EV 编号，1-based。
        k: FCS 编号，1-based。
        t: 时间段编号，1-based。
        fixed_prices: 固定电价矩阵，形状为 (K, T)，使用 0-based 数组索引。

    Returns:
        float，表示 EV n 选择 FCS k、时段 t 的加权用户成本。
    """
    if USER_COST_MODE == "normalized":
        price_term = (fixed_prices[k - 1, t - 1] - pi_min) / price_span
        travel_term = (T_tr[n - 1, k - 1] - T_tr_min) / T_tr_span
        eta_term = eta[n - 1, t - 1] / eta_max
    elif USER_COST_MODE == "paper":
        price_term = ENERGY_PER_EV * fixed_prices[k - 1, t - 1]
        travel_term = T_tr[n - 1, k - 1]
        eta_term = eta[n - 1, t - 1]
    elif USER_COST_MODE == "paper_scaled":
        price_term = ENERGY_PER_EV * fixed_prices[k - 1, t - 1]
        travel_term = TRAVEL_COST_SCALE * T_tr[n - 1, k - 1]
        eta_term = ETA_COST_SCALE * eta[n - 1, t - 1]
    else:
        raise ValueError(f"Unsupported USER_COST_MODE: {USER_COST_MODE}")
    return alpha[n - 1] * price_term + beta[n - 1] * travel_term + gamma[n - 1] * eta_term


def get_controllable_choices_from_prices(fixed_prices):
    fixed_prices = np.asarray(fixed_prices, dtype=float)
    if fixed_prices.shape != (K, T):
        raise ValueError(f"fixed_prices 形状必须为 {(K, T)}，当前为 {fixed_prices.shape}")

    choices = {}
    slot_counts = {(k, t): 0 for k in sorted(FCS_set) for t in T_set}
    for n in controllable_ev_set:
        candidates = []
        for k in sorted(FCS_set):
            for t in T_set:
                cost = get_user_choice_cost(n, k, t, fixed_prices)
                candidates.append((cost, k, t))

        min_cost = min(cost for cost, _, _ in candidates)
        near_best = [
            (k, t)
            for cost, k, t in candidates
            if abs(cost - min_cost) <= 1e-9
        ]
        best_k, best_t = min(
            near_best,
            key=lambda kt: (slot_counts[kt], kt[0], kt[1])
        )
        choices[int(n)] = (int(best_k), int(best_t))
        slot_counts[(best_k, best_t)] += 1

    return choices


def build_fixed_ev_load(ev_choices):
    """
    将固定 EV 选择转换为节点-时段 EV 负荷矩阵。

    ev_choices 中每行表示一辆 EV 的固定选择 [k, t]，其中 k 是 FCS 编号，
    t 是时间段编号，均为 1-based。函数根据 FCS_to_node 映射，将每辆 EV
    的充电功率 Pn 累加到对应配电网节点和时间段。

    Args:
        ev_choices: EV 选择矩阵，形状为 (N_ev, 2)，每行 [k, t]，均为 1-based。

    Returns:
        np.ndarray，形状与 base_load 相同，表示节点-时段 EV 有功负荷，单位 pu。
    """
    fixed_ev_load = np.zeros_like(base_load, dtype=float)
    for k_raw, t_raw in np.asarray(ev_choices):
        k = int(k_raw)
        t = int(t_raw)
        if k <= 0 or t <= 0:
            continue
        if k not in FCS_to_node or t not in T_set:
            raise ValueError(f"Invalid EV choice: FCS={k}, time={t}")
        node = FCS_to_node[k]
        fixed_ev_load[node - 1, t - 1] += Pn
    return fixed_ev_load


uncontrollable_ev_indices = data['uncontrollable_ev_indices']  # 例如: array([...])
delta_n1 = float(data['delta_n1'])  # 可控 EV 的近优容忍度基准值
delta_n2 = float(data['delta_n2'])  # 不可控 EV 的近优容忍度基准值
if 'delta_n' in data.files:
    delta_n = np.asarray(data['delta_n'], dtype=float)
else:
    unctrl_set_for_delta = set(map(int, uncontrollable_ev_indices))
    delta_n = np.array(
        [delta_n2 if idx0 in unctrl_set_for_delta else delta_n1 for idx0 in range(N_ev)],
        dtype=float,
    )
# ------------------ 算法参数 ------------------
big_M = float(data['big_M'])        # 用于线性化双线性项 I * pi 的大M常数（论文设为150）
tolerance = float(data['tolerance'])  # SSG算法收敛容差 Δ（论文Algorithm 1中为1.0）
worst_ev_ratio = float(data['worst_ev_ratio'])  # 每次迭代冻结前 worst_ev_ratio（如0.7）比例的最坏EV

# ------------------ 辅助：FCS到母线的映射（0-based索引）------------------
# 将MATPOWER节点编号（1-based）转为Python数组索引（0-based）
fcs_to_bus_idx = [node - 1 for node in FCS_NODES]  # 例如 [22, 34, 41, 46]

# 节点集合（MATPOWER 节点编号，1-based）
Nodes = set(int(row[0]) for row in bus)
# print(f'Nodes = {Nodes}')
# 发电机集合
# 支路集合（(i,j) 对）
Branches = []
for row in branch:
    f_bus = int(row[0])
    t_bus = int(row[1])
    Branches.append((f_bus, t_bus))
# print(f"Branches:{Branches}")
# print("总支路数:", len(Branches))  # 应为 68
# print("支路 (61,62) 是否在 Branches 中？", (61, 62) in Branches)
Generators = {int(row[0]) for row in gen}  # {1}
# print(f'Generators = {Generators}')
# 时间段集合
T_set = list(range(1, T + 1))  # {1, 2, ..., 24}
# print(f"T_set = {T_set}")
# FCS 集合
FCS_set = set(range(1, K + 1))  # {1, 2, 3, 4}
# print(f"FCS_set = {FCS_set}")
# EV 集合
EV_set = set(range(1, N_ev + 1))  # {1, 2, ..., 50}
uncontrollable_ev_set = set(int(idx0) + 1 for idx0 in uncontrollable_ev_indices)
controllable_ev_set = sorted(EV_set - uncontrollable_ev_set)
STATION_SLOT_CAPACITY = 10
# 业务口径：论文口径。SP 固定 MP 给出的价格；controllable EV 在该价格下固定为各自最低用户成本选择；
# 若最低成本并列，则优先选择当前同一 FCS-时段已分配可控车辆数最少的充电桩。
# print(f"EV_set = {EV_set}")
# FCS 到节点的映射
FCS_to_node = {
    1: 23,
    2: 35,
    3: 42,
    4: 47
}
# 提取 R, X
R_vals = branch[:, 2].astype(float)
X_vals = branch[:, 3].astype(float)

# 计算 gij = R / (R² + X²), bij = -X / (R² + X²)
Z2_vals = R_vals**2 + X_vals**2
gij_vals = R_vals / Z2_vals
bij_vals = -X_vals / Z2_vals

# 构建 (i,j) -> (gij, bij) 映射
gij_dict = {}
bij_dict = {}
for idx, (i, j) in enumerate(Branches):  # 现在 Branches 是 list，顺序固定
    gij_dict[(i, j)] = gij_vals[idx]
    bij_dict[(i, j)] = bij_vals[idx]


def sp_solver(
    fixed_prices=None,
    prev_vi2=None,
    prev_theta=None,
    iteration=None,
    operator_pair=None,
):
    from gurobipy import Model, GRB, quicksum as gpquicksum


    # ==================== 初始化模型 ====================
    m = Model("SP")

    price_fixed = fixed_prices is not None
    if price_fixed:
        fixed_prices = np.asarray(fixed_prices, dtype=float)
        if fixed_prices.shape != (K, T):
            raise ValueError("fixed_prices 形状必须为 (K, T)")

    # ==================== 定义变量 ====================
    # 发电机出力（pu）
    Pgen = m.addVars(Generators, T_set, name="Pgen")
    Qgen = m.addVars(Generators, T_set, name="Qgen")

    # 电价
    pi = m.addVars(FCS_set, T_set, lb=pi_min, ub=pi_max, name="pi")

    # 价格选择
    U = m.addVars(FCS_set, T_set, range(1, S+1), vtype=GRB.BINARY, name="U")

    # EV 选择
    I = m.addVars(EV_set, FCS_set, T_set, vtype=GRB.BINARY, name="I")

    # 节点总负荷（pu）
    Pload = m.addVars(Nodes, T_set, name="Pload")
    Qload = m.addVars(Nodes, T_set, name="Qload")

    # EV 充电负荷（pu）
    Pic_ts = m.addVars(Nodes, T_set, lb=0, name="Pic_ts")
    # 电压平方（vi2）和相角差（theta_ij）变量
    vi2 = m.addVars(Nodes, T_set, lb=0.9**2, ub=1.1**2, name="vi2")
    theta = m.addVars(Nodes, T_set, name="theta")
    Pline = m.addVars(Branches, T_set, lb=-GRB.INFINITY, name="Pline")
    Qline = m.addVars(Branches, T_set, lb=-GRB.INFINITY, name="Qline")
    # print(f"Pline : {Pline}")  # 应为 len(Branches) * len(T_set)
    # print("Sample Pline keys:", list(Pline.keys())[:3])  # 应输出 [((1,2),1), ((1,2),2), ((1,2),3)] 或类似
    # print("Is ((1,2),1) in Pline?", ((1, 2), 1) in Pline)
    # ==================== 固定电价约束 ====================
    if price_fixed:
        print(f"输入的固定价格是：{fixed_prices}")
        for k in FCS_set:
            for t in T_set:
                m.addConstr(pi[k, t] == float(fixed_prices[k - 1, t - 1]),
                            name="fix_price_{k}_{t}")
    else:
        print(f"没有固定价格，使用自由电价计算，注意！")

    if not price_fixed:
        raise ValueError("SP 需要 fixed_prices，用于在固定电价下求 worst-case EV 选择")
    # 业务口径：本轮实验中，SP 只固定 MP 给出的价格；controllable EV 不再固定 MP 选择，
    # 而是在 SP 模型内作为 I[n,k,t] 变量自由优化。
    # fixed_controllable_choices = get_controllable_choices_from_prices(fixed_prices)
    print("SP 不固定 MP 的可控 EV 选择；controllable EV 在 SP 中自由优化。")

    # ==================== 构建 EV 充电负荷 Pic_ts[i,t] ====================
    for i in Nodes:
        for t in T_set:
            ev_load = 0.0
            for k in FCS_set:
                if FCS_to_node[k] == i:  # FCS k 接入节点 i
                    ev_load += gpquicksum(I[n, k, t] * (Pn) for n in EV_set)
            m.addConstr(Pic_ts[i, t] == ev_load, name="Pic_ts_{i}_{t}")


    # ==================== 构建潮流约束 ：有功and无功 ====================
    if isinstance(prev_vi2, np.ndarray) and prev_vi2.shape == (len(Nodes), T):
        v_tilde = {}
        for i in Nodes:  # i 是 1-based 节点编号
            vi2_series = prev_vi2[i - 1, :]  # shape: (T,)
            vi2_clipped = np.clip(vi2_series, 0.9 ** 2, 1.1 ** 2)
            v_tilde[i] = np.sqrt(vi2_clipped)  # shape: (T,)
    else:
        print("传入的 prev_vi2 无效，使用 flat start")
        v_tilde = {i: np.ones(T) for i in Nodes}

    if isinstance(prev_theta, np.ndarray) and prev_theta.shape == (len(Nodes), T):
        theta_tilde = {}
        for (i, j) in Branches:  # (i,j) 是 1-based 节点对
            theta_i = prev_theta[i - 1, :]  # 节点 i 的相角序列，shape: (T,)
            theta_j = prev_theta[j - 1, :]  # 节点 j 的相角序列，shape: (T,)
            theta_diff = theta_i - theta_j  # 支路 (i,j) 的相角差序列，shape: (T,)
            theta_tilde[(i, j)] = theta_diff  # 保留时间维度！
    else:
        print("传入的 prev_theta 无效，使用 flat start (全 0)")
        theta_tilde = {(i, j): np.zeros(T) for (i, j) in Branches}
    for (i, j) in Branches:
        gij = gij_dict[(i, j)]
        bij = bij_dict[(i, j)]
        for t in T_set:  # t 是 1-based 时间索引（如 1..24）
            t_idx = t-1  # 转为 0-based 索引用于 v_tilde / theta_tilde

            # --- 有功潮流 (10) ---
            term1 = gij * (
                    (vi2[i, t] - vi2[j, t]) / 2
                    + theta_tilde[(i, j)][t_idx] * (theta[i, t] - theta[j, t])
                    - 0.5 * (theta_tilde[(i, j)][t_idx] ** 2)
            )
            term2 = -bij * (theta[i, t] - theta[j, t])
            correction = (
                    gij * (v_tilde[i][t_idx] - v_tilde[j][t_idx]) / (v_tilde[i][t_idx] + v_tilde[j][t_idx]) * (
                        vi2[i, t] - vi2[j, t])
                    + 0.5 * gij * ((v_tilde[i][t_idx] ** 2 - v_tilde[j][t_idx] ** 2) ** 2)
            )
            m.addConstr(Pline[i, j, t] == term1 + term2 + correction, name=f"Pline_{i}_{j}_{t}")

            # --- 无功潮流 (11) ---
            term1_q = bij * (
                    (vi2[j, t] - vi2[i, t]) / 2
                    - theta_tilde[(i, j)][t_idx] * (theta[i, t] - theta[j, t])
                    + 0.5 * (theta_tilde[(i, j)][t_idx] ** 2)
            )
            term2_q = -gij * (theta[i, t] - theta[j, t])
            correction_q = (
                    -bij * (v_tilde[i][t_idx] - v_tilde[j][t_idx]) / (v_tilde[i][t_idx] + v_tilde[j][t_idx]) * (
                        vi2[i, t] - vi2[j, t])
                    - 0.5 * bij * ((v_tilde[i][t_idx] ** 2 - v_tilde[j][t_idx] ** 2) ** 2)
            )
            m.addConstr(Qline[i, j, t] == term1_q + term2_q + correction_q, name=f"Qline_{i}_{j}_{t}")


    # ==================== 构建无功负荷 Qload[i,t] ====================
    for i in Nodes:
        for t in T_set:
            base_q_t = base_q_load[i-1, t-1]  # 0-based 索引
            # EV 充电为纯有功，无功为 0
            m.addConstr(Qload[i, t] == base_q_t, name="Qload_{i}_{t}")
    # ==================== 构建总有功负荷 Pload[i,t] ====================
    for i in Nodes:
        for t in T_set:
            base_load_t = base_load[i-1, t-1]  # 0-based 索引
            m.addConstr(Pload[i, t] == base_load_t + Pic_ts[i, t], name="Pload_{i}_{t}")

    # ==================== 构建有功功率平衡约束（式 8）====================
    # 预处理：哪些发电机接在节点 i？
    Gen_at_node = {i: [] for i in Nodes}
    gen_bus_col_idx = gen_columns.index('GEN_BUS')
    for g_row in gen:
        g_bus = int(g_row[gen_bus_col_idx])
        Gen_at_node[g_bus].append(g_bus)
    #Gen_at_node = {1: [1],........}

    # 有功平衡约束（公式 8）
    for i in Nodes:
        for t in T_set:
            gen_p = gpquicksum(Pgen[g, t] for g in Gen_at_node[i])
            pv_p = pv_power[i-1, t-1]
            out_flow_p = gpquicksum(Pline[f_bus, t_bus, t] for (f_bus, t_bus) in Branches if f_bus == i)
            in_flow_p  = gpquicksum(Pline[f_bus, t_bus, t] for (f_bus, t_bus) in Branches if t_bus == i)
            m.addConstr(gen_p + pv_p - Pload[i, t] == out_flow_p - in_flow_p,
                        name="active_balance_{i}_{t}")

    # ==================== 构建无功功率平衡约束（式 9）====================
    # 预处理：构建邻接关系（含方向）
    for i in Nodes:
        for t in T_set:
            gen_q = gpquicksum(Qgen[g, t] for g in Gen_at_node[i])
            out_flow_q = gpquicksum(Qline[f_bus, t_bus, t] for (f_bus, t_bus) in Branches if f_bus == i)
            in_flow_q  = gpquicksum(Qline[f_bus, t_bus, t] for (f_bus, t_bus) in Branches if t_bus == i)
            m.addConstr(gen_q - Qload[i, t] == out_flow_q - in_flow_q,
                        name="reactive_balance_{i}_{t}")

            # 公式 (9)
    # ==================== 构建发电机有功和无功出力的上下限约束（式 12and13  ）====================
    # 从 gen.csv 提取发电机参数
    gen_bus_col_idx = gen_columns.index('GEN_BUS')
    pmin_col_idx = gen_columns.index('PMIN')
    pmax_col_idx = gen_columns.index('PMAX')
    qmin_col_idx = gen_columns.index('QMIN')
    qmax_col_idx = gen_columns.index('QMAX')
    # print(f"gen_bus_col_idx={gen_bus_col_idx}, pmin_col_idx={pmin_col_idx}, pmax_col_idx={pmax_col_idx}, qmin_col_idx={qmin_col_idx}, qmax_col_idx={qmax_col_idx}")
    for g_row in gen:
        g_bus = int(g_row[gen_bus_col_idx])
        pmin = float(g_row[pmin_col_idx])/ baseMVA
        pmax = float(g_row[pmax_col_idx])/ baseMVA
        qmin = float(g_row[qmin_col_idx])/ baseMVA
        qmax = float(g_row[qmax_col_idx])/ baseMVA

        # 对于该发电机 g，在所有时段 t 上添加约束
        for t in T_set:
            # 公式 (12): 有功出力上下限
            m.addConstr(Pgen[g_bus, t] >= pmin, name=f"Pgen_min_{g_bus}_{t}")
            m.addConstr(Pgen[g_bus, t] <= pmax, name=f"Pgen_max_{g_bus}_{t}")

            # 公式 (13): 无功出力上下限
            m.addConstr(Qgen[g_bus, t] >= qmin, name=f"Qgen_min_{g_bus}_{t}")
            m.addConstr(Qgen[g_bus, t] <= qmax, name=f"Qgen_max_{g_bus}_{t}")
    # ==================== 构建母线的电压约束（式 14  ）====================
    # 从 bus.csv 提取 VMIN 和 VMAX
    vmin_col_idx = bus_columns.index('VMIN')
    vmax_col_idx = bus_columns.index('VMAX')

    for row in bus:
        i = int(row[0])  # 节点编号
        vmin = float(row[vmin_col_idx])
        vmax = float(row[vmax_col_idx])
        vi2_min = vmin**2
        vi2_max = vmax**2

        for t in T_set:
            # 公式 (14)
            m.addConstr(vi2[i, t] >= vi2_min, name=f"vi2_min_{i}_{t}")
            m.addConstr(vi2[i, t] <= vi2_max, name=f"vi2_max_{i}_{t}")

    # # ==================== 添加公式 (15): 日平均电价约束 ====================
    # for k in FCS_set:
    #     # 计算平均电价
    #     avg_price = gpquicksum(pi[k, t] for t in T_set) / T
    #     # 等于 pi_avg
    #     m.addConstr(avg_price == pi_avg, name=f"avg_price_{k}")
    #
    # # ==================== 添加公式 (16): 离散电价选择 ====================
    # for k in FCS_set:
    #     for t in T_set:
    #         # pi[k,t] = sum(U[k,t,s] * price_segments[s]) for s in S
    #         m.addConstr(
    #             pi[k, t] == gpquicksum(U[k, t, s] * price_segments[s-1] for s in range(1, S+1)),
    #             name=f"price_select_{k}_{t}"
    #         )
    #
    # # ==================== 添加公式 (17): 价格段互斥 ====================
    # for k in FCS_set:
    #     for t in T_set:
    #         # sum(U[k,t,s]) = 1
    #         m.addConstr(
    #             gpquicksum(U[k, t, s] for s in range(1, S+1)) == 1,
    #             name=f"price_exclusive_{k}_{t}"
    #         )
    #
    # # ==================== 添加公式 (19): 电价变化率约束 ====================
    # # 设定变化率上下限
    # delta_pi_min = -0.4  # 电价每小时最大下降幅度
    # delta_pi_max = 0.4   # 电价每小时最大上升幅度
    #
    # for k in FCS_set:
    #     for t in range(1, T):  # t 从 1 到 23（因为 t+1 最大为 24）
    #         diff = pi[k, t+1] - pi[k, t]
    #         m.addConstr(diff >= delta_pi_min, name=f"delta_pi_min_{k}_{t}")
    #         m.addConstr(diff <= delta_pi_max, name=f"delta_pi_max_{k}_{t}")


    # ==================== 添加公式 (37): 近优性约束 ====================
    phi = m.addVars(EV_set, FCS_set, T_set, lb=0, ub=pi_max, name="phi")#线性化在下方
    zn = m.addVars(EV_set, lb=0.0, name="zn")
    for n in EV_set:
        idx0 = n - 1  # 0-based
        delta = float(delta_n[idx0])
        cost_expr = gpquicksum(selected_user_cost_expr(n, k, t, I, phi) for k in FCS_set for t in T_set)
        m.addConstr(cost_expr <= zn[n] + delta, name=f"near_optimal_{n}")

    # ==================== 添加公式 (38): 最优值下界 ====================
    for n in EV_set:
        for k in FCS_set:
            for t in T_set:
                cost_kt = candidate_user_cost_expr(n, k, t, pi)
                m.addConstr(zn[n] <= cost_kt, name=f"zn_lower_{n}_{k}_{t}")
    # ==================== 添加公式: 唯一性约束 ====================
    for n in EV_set:
        m.addConstr(
            gpquicksum(I[n, k, t] for k in FCS_set for t in T_set) == 1,
            name=f"ev_choose_one_{n}"
        )
    for k in FCS_set:
        for t in T_set:
            m.addConstr(
                gpquicksum(I[n, k, t] for n in EV_set) <= STATION_SLOT_CAPACITY,
                name=f"station_capacity_{k}_{t}"
            )
    # ==================== 线性化约束 (41)–(42) ====================
    for n in EV_set:
        for k in FCS_set:
            for t in T_set:
                # (41): (I[n,k,t] - 1) * pi_max + pi[k,t] <= phi[n,k,t] <= pi[k,t]
                m.addConstr(
                    phi[n, k, t] >= (I[n, k, t] - 1) * pi_max + pi[k, t],
                    name=f"phi_41_lower_{n}_{k}_{t}"
                )
                m.addConstr(
                    phi[n, k, t] <= pi[k, t],
                    name=f"phi_41_upper_{n}_{k}_{t}"
                )

                # (42): I[n,k,t] * pi_min <= phi[n,k,t] <= I[n,k,t] * pi_max
                m.addConstr(
                    phi[n, k, t] >= I[n, k, t] * pi_min,
                    name=f"phi_42_lower_{n}_{k}_{t}"
                )
                m.addConstr(
                    phi[n, k, t] <= I[n, k, t] * pi_max,
                    name=f"phi_42_upper_{n}_{k}_{t}"
                )

    # ==================== 发电机分段成本线性化 ====================
    # 更正：发电机 g=1，分 5 段
    p_seg = [0.0, 2.5 / baseMVA, 3.0 / baseMVA, 3.5 / baseMVA, 4.0 / baseMVA, 8.0 / baseMVA]  # L+1=6
    c_seg = [74.02, 81.42, 118.43, 207.23, 296.09]  # 斜率(边际成本)，长度 L=5
    L = 5

    # 计算各断点的函数值 f(p_seg[l]) (累计成本)，对应公式中的 f(p^{seg}_{l,g})
    f_vals = [0.0]
    for k in range(1, len(p_seg)):
        incr = c_seg[k - 1] * (p_seg[k] - p_seg[k - 1]) * baseMVA
        f_vals.append(f_vals[-1] + incr)
    # f_vals[l] = f(p_seg[l])

    # 变量
    w = m.addVars(range(1, L + 2), Generators, T_set, name="w")  # 权重 w_{l,g,t}
    u = m.addVars(range(1, L + 1), Generators, T_set, vtype=GRB.BINARY, name="u")  # 段选择 u_{l,g,t}

    for g in Generators:
        for t in T_set:
            # (3) 功率为断点功率的凸组合
            m.addConstr(
                Pgen[g, t] == gpquicksum(w[l, g, t] * p_seg[l - 1] for l in range(1, L + 2)),
                name=f"Pgen_seg_{g}_{t}"
            )
            # (4)-(5) 邻接链式
            m.addConstr(w[1, g, t] <= u[1, g, t], name=f"w1_u1_{g}_{t}")
            for l in range(2, L + 1):
                m.addConstr(w[l, g, t] <= u[l - 1, g, t] + u[l, g, t], name=f"w{l}_u{l - 1}u{l}_{g}_{t}")
            m.addConstr(w[L + 1, g, t] <= u[L, g, t], name=f"w{L + 1}_u{L}_{g}_{t}")
            # (6) 若允许关机：Σ w = y_{g,t}; 若不允许关机则改成 ==1
            m.addConstr(
                gpquicksum(w[l, g, t] for l in range(1, L + 2)) == 1,
                name=f"w_sum_{g}_{t}"
            )
            # (7) 段选择至多一个
            m.addConstr(
                gpquicksum(u[l, g, t] for l in range(1, L + 1)) <= 1,
                name=f"u_sum_{g}_{t}"
            )

    # (2) 目标函数：Σ w_{l,g,t} * f(p^{seg}_{l,g})
    objective = gpquicksum(
        w[l, g, t] * f_vals[l - 1]
        for l in range(1, L + 2)
        for g in Generators
        for t in T_set
    )
    m.setObjective(objective, GRB.MAXIMIZE)
    # ==================== 求解模型 ====================
    print("🚀 正在求解子问题（SP）...")
    m.Params.OutputFlag = 0  # 关闭 Gurobi 求解日志
    m.Params.TimeLimit = 600  # 可选：设置时间限制（秒）
    # m.Params.MIPGap = 0.01 

    m.optimize()
    status = m.status
    if ENABLE_SP_IIS and status == GRB.INF_OR_UNBD:
        m.Params.DualReductions = 0
        m.optimize()
        status = m.status

    feasible = (m.SolCount > 0)
    if ENABLE_SP_IIS and status == GRB.INFEASIBLE:
        m.computeIIS()
        iteration_number = 0 if iteration is None else int(iteration)
        operator_label = re.sub(
            r"[^A-Za-z0-9_-]+",
            "_",
            operator_pair or "UNKNOWN",
        ).strip("_") or "UNKNOWN"
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
        iis_filename = (
            f"sp_infeasible_iter_{iteration_number:06d}_"
            f"{operator_label}_{timestamp}.ilp"
        )
        IIS_OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
        iis_path = IIS_OUTPUT_DIR / iis_filename
        m.write(str(iis_path))
        print(f"SP IIS 已保存至: {iis_path}")
    if not feasible:
        print(f"SP 未找到可行解，status={status}，跳过变量值提取。")
        prices = np.asarray(fixed_prices, dtype=float).copy() if fixed_prices is not None else np.full((K, T), np.nan)
        ev_choices = np.zeros((N_ev, 2), dtype=int)
        vi2_matrix = np.full((len(bus), T), np.nan)
        theta_matrix = np.full((len(bus), T), np.nan)
        v_matrix = np.full((len(bus), T), np.nan)
        pgen1_pu = np.full(T, np.nan)
        return prices, ev_choices, status, float("nan"), [], vi2_matrix, theta_matrix, v_matrix, pgen1_pu

    pgen1_pu = np.array([Pgen[1, t].X for t in T_set], dtype=float)  # shape = (T,)



    # for i in Nodes:
    #     for t in T_set:
    #         # 发电、光伏、负荷
    #         gen_val = sum(Pgen[g, t].X for g in Gen_at_node[i])
    #         pv_val = pv_power[i - 1, t - 1]
    #         load_val = Pload[i, t].X
    #
    #         # 找出所有从 i 流出的支路 (i -> j)
    #         out_lines = [(f, j) for (f, j) in Branches if f == i]
    #         out_val = sum(Pline[f, j, t].X for (f, j) in out_lines)
    #
    #         # 找出所有流入 i 的支路 (j -> i)
    #         in_lines = [(j, f) for (j, f) in Branches if f == i]  # 注意：Branches 存的是 (j, i)
    #         in_val = sum(Pline[j, i, t].X for (j, i) in in_lines)
    #
    #         # 打印
    #         print(f"=== 节点 {i}, 时段 {t} ===")
    #         print(f"  发电: {gen_val:.3f} pu")
    #         print(f"  光伏: {pv_val:.3f} pu")
    #         print(f"  负荷: {load_val:.3f} pu")
    #         print(f"  净注入: {gen_val + pv_val - load_val:.3f} pu")
    #
    #         print(f"  流出支路 (i -> j):")
    #         if out_lines:
    #             for (f, j) in out_lines:
    #                 val = Pline[f, j, t].X
    #                 print(f"    Pline[{f}, {j}, {t}] = {val:.3f} pu")
    #         else:
    #             print("    无流出支路")
    #
    #         print(f"  流入支路 (j -> i):")
    #         if in_lines:
    #             for (j, i_in) in in_lines:
    #                 val = Pline[j, i_in, t].X
    #                 print(f"    Pline[{j}, {i_in}, {t}] = {val:.3f} pu")
    #         else:
    #             print("    无流入支路")
    #
    #         print(f"  out_val = {out_val:.3f} pu")
    #         print(f"  in_val  = {in_val:.3f} pu")
    #         print(f"  净流出 = out_val - in_val = {out_val - in_val:.3f} pu")
    #         error = abs(gen_val + pv_val - load_val - (out_val - in_val))
    #         print(f"  误差 = {error:.6f} pu")
    #         print()
    # 4) 在函数末尾添加结果提取与返回（替换原先函数外部对 pi/I 的打印与保存逻辑）
    prices = np.zeros((K, T))
    for k in range(1, K + 1):
        for t in range(1, T + 1):
            prices[k - 1, t - 1] = pi[k, t].X
    if fixed_prices is not None:
        # 精确比较可用: equal = np.array_equal(prices, fixed_prices)
        equal = np.allclose(prices, fixed_prices, atol=1e-6)
        if equal:
            print("最终价格矩阵与固定价格矩阵一致")
        else:
            print("最终价格矩阵与固定价格矩阵不一致")
    else:
        print("未提供固定价格, 跳过一致性比较")
    ev_choices = np.zeros((N_ev, 2), dtype=int)  # 每行 [FCS(1-based), Time(1-based)]
    for n in range(N_ev):
        picked = False
        for k in range(1, K + 1):
            for t in range(1, T + 1):
                if I[n + 1, k, t].X > 0.5:
                    ev_choices[n] = [k, t]
                    picked = True
                    break
            if picked:
                break

    # 需要选取的数量 = ceil(worst_ev_ratio * 不可控总数)
    num_unctrl = len(uncontrollable_ev_indices)
    select_cnt = int(np.ceil(worst_ev_ratio * num_unctrl))

    # 按论文描述，从 SP worst-case 结果中选取对净负荷峰值贡献最大的不可控 EV。
    # 业务口径：与 Fig.5/Fig.8 保持一致，净负荷 = base_load - pv_power + EV_load。
    # 一级评分：该 EV 所选时段的系统总净负荷；二级评分：所选 FCS 节点局部净负荷。
    sp_ev_load = build_fixed_ev_load(ev_choices)
    sp_net_load = base_load - pv_power + sp_ev_load
    sp_total_net_load_by_time = sp_net_load.sum(axis=0)

    scores = []  # [(system_load_score, local_load_score, ev_id, k, t), ...]
    for idx0 in uncontrollable_ev_indices:
        k_sel, t_sel = ev_choices[idx0]  # ev_choices 为 0-based, 元素是 (k_1based, t_1based)
        if t_sel > 0 and k_sel > 0:
            ev_id_1b = idx0 + 1
            node = FCS_to_node[int(k_sel)]
            system_load_score = sp_total_net_load_by_time[t_sel - 1]
            local_load_score = sp_net_load[node - 1, t_sel - 1]
            scores.append((system_load_score, local_load_score, ev_id_1b, int(k_sel), int(t_sel)))

    # 排序并截取
    scores.sort(key=lambda x: (x[0], x[1], -x[2]), reverse=True)
    if len(scores) < select_cnt:
        select_cnt = len(scores)

    # 构造最坏选择 (EV_1based, FCS_1based, Time_1based)
    worst_ev_choices = [
        (ev_id, k_sel, t_sel)
        for _, _, ev_id, k_sel, t_sel in scores[:select_cnt]
    ]



    # 返回包含具体最差选择的列表 worst_ev_choices，替换原有的 prev_I_vec_14
    bus_numbers = [int(row[0]) for row in bus]  # 母线号（1-based）
    vi2_matrix = np.zeros((len(bus_numbers), T))
    theta_matrix = np.zeros((len(bus_numbers), T))
    for bi, bno in enumerate(bus_numbers):
        for t in range(1, T + 1):
            vi2_matrix[bi, t - 1] = vi2[bno, t].X
            theta_matrix[bi, t - 1] = theta[bno, t].X
    v_matrix = np.sqrt(vi2_matrix)  # 电压幅值

    status = m.status
    feasible = (m.SolCount > 0)
    obj_value = float(m.objVal) if feasible else float('nan')
    # ===== 改动：在原有四个返回值基础上，追加 I_top70 =====
    return prices, ev_choices, status, obj_value, worst_ev_choices, vi2_matrix, theta_matrix, v_matrix, pgen1_pu


if __name__ == "__main__":
    prices, ev_choices, status, obj_value, I_top70, vi2_matrix, theta_matrix, v_matrix, pgen1_pu=sp_solver()
    os.makedirs(SSG_OUTPUT_DIR, exist_ok=True)
    price_path = os.path.join(SSG_OUTPUT_DIR, "LToU_prices.csv")
    ev_choices_path = os.path.join(SSG_OUTPUT_DIR, "EV_choices.csv")
    top70_path = os.path.join(SSG_OUTPUT_DIR, "I_top70_list.csv")
    top70_npy_path = os.path.join(SSG_OUTPUT_DIR, "I_top70.npy")
    np.savetxt(price_path, prices, delimiter=",", fmt="%.4f")
    print(f"✅ 电价已保存至 {price_path}")

    # 保存 EV 选择：每行 [FCS(1-based), Time(1-based)]
    np.savetxt(
        ev_choices_path,
        ev_choices.astype(int),
        delimiter=",",
        fmt="%d",
        header="FCS,Time",
        comments=""
    )
    print(f"✅ EV 选择已保存至 {ev_choices_path}")
    # 保存 top worst EV：每行 [EV(1-based), FCS(1-based), Time(1-based)]
    top70_array = np.asarray(I_top70, dtype=int)
    if top70_array.size == 0:
        top70_array = np.empty((0, 3), dtype=int)
    else:
        top70_array = top70_array.reshape(-1, 3)

    np.save(top70_npy_path, top70_array)
    if top70_array.size > 0:
        np.savetxt(
            top70_path,
            top70_array,
            delimiter=",",
            fmt="%d",
            header="EV,FCS,Time",
            comments=""
        )
    else:
        # 没有 1 时仍写入表头，避免空文件
        with open("I_top70_list.csv", "w", encoding="utf-8") as f:
            f.write("EV,FCS,Time\n")
    print("机组1各时段出力 (pu)：")
    for t, val in enumerate(pgen1_pu, start=1):
        print(f"时段 {t}: Pgen1 = {val:.4f} pu")
