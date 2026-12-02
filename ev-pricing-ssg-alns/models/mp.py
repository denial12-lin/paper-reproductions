import numpy as np
import os
from config import DATA_PATH, SSG_OUTPUT_DIR

MP_SILENT_MODE = True


def _mp_print(*values: object) -> None:
    """按 MP 总静默开关输出运行信息。

    逻辑：仅当 MP_SILENT_MODE 关闭时调用标准 print 输出传入内容。
    输入：object 类型的可变参数，表示待输出内容。
    输出：None。
    业务目的：由单一开关统一控制 MP 求解日志和脚本结果打印。
    """
    if not MP_SILENT_MODE:
        print(*values)


# 业务口径：MP 固定读取规则生成的数据副本，避免工作目录变化或旧主数据影响实验口径。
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

def mp_solver(
    prev_I=None,
    prev_vi2=None,
    prev_theta=None,
    fast_init=False,
    fixed_prices=None,
    enable_log=False,
):
    """求解 MP，并可固定外部价格方案后重新优化其余决策。

    逻辑：校验可选固定价格矩阵并映射到唯一离散档位；构建原 MP 模型，
    由 MP_SILENT_MODE 总开关优先控制全部输出，非静默时再按调用级开关控制
    Gurobi 控制台日志；固定对应价格档位后求解并返回结果。
    输入：可选固定 EV 选择、潮流线性化参考矩阵、快速初始化标记、
    shape=(K, T) 的可选固定实际价格矩阵，以及非静默模式下使用的日志标记。
    输出：tuple，依次包含价格、EV 选择、状态、目标值、vi2、theta、电压和
    1 号发电机出力。
    业务目的：兼容原 MP 求解流程，并支持用 ALNS 最优价格复算 MP 结果及
    按需观察该次复算的 Gurobi 求解过程。
    """
    from gurobipy import Model, GRB, quicksum as gpquicksum

    fixed_price_indices = None
    if fixed_prices is not None:
        fixed_prices_array = np.asarray(fixed_prices, dtype=float)
        if fixed_prices_array.shape != (K, T):
            raise ValueError(
                f"fixed_prices 形状必须为 {(K, T)}，当前为 "
                f"{fixed_prices_array.shape}"
            )
        if not np.all(np.isfinite(fixed_prices_array)):
            raise ValueError("fixed_prices 必须全部为有限数值")

        price_matches = np.isclose(
            fixed_prices_array[..., None],
            np.asarray(price_segments, dtype=float),
            rtol=0.0,
            atol=1e-9,
        )
        if not np.all(np.sum(price_matches, axis=2) == 1):
            raise ValueError("fixed_prices 每个价格必须唯一匹配一个离散价格段")
        fixed_price_indices = np.argmax(price_matches, axis=2) + 1

    # ==================== 初始化模型 ====================
    m = Model("Power_Balance_Constraints")

    # ==================== 定义索引集合 ====================
    REQUIRED_PREV_I_LEN = 14

    # === 严格校验 prev_I ===


    # 从 bus.csv 提取 QD（标幺值）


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

    # ==================== 构建 EV 充电负荷 Pic_ts[i,t] ====================
    for i in Nodes:
        for t in T_set:
            ev_load = 0.0
            for k in FCS_set:
                if FCS_to_node[k] == i:  # FCS k 接入节点 i
                    ev_load += gpquicksum(I[n, k, t] * (Pn) for n in EV_set)
            m.addConstr(Pic_ts[i, t] == ev_load, name=f"Pic_ts_{i}_{t}")

    # ==================== 构建潮流约束 ：有功and无功 ====================
    if isinstance(prev_vi2, np.ndarray) and prev_vi2.shape == (len(Nodes), T):
        v_tilde = {}
        for i in Nodes:  # i 是 1-based 节点编号
            vi2_series = prev_vi2[i - 1, :]  # shape: (T,)
            vi2_clipped = np.clip(vi2_series, 0.9 ** 2, 1.1 ** 2)
            v_tilde[i] = np.sqrt(vi2_clipped)  # shape: (T,)
    else:
        _mp_print("传入的 prev_vi2 无效，使用 flat start")
        v_tilde = {i: np.ones(T) for i in Nodes}

    if isinstance(prev_theta, np.ndarray) and prev_theta.shape == (len(Nodes), T):
        theta_tilde = {}
        for (i, j) in Branches:  # (i,j) 是 1-based 节点对
            theta_i = prev_theta[i - 1, :]  # 节点 i 的相角序列，shape: (T,)
            theta_j = prev_theta[j - 1, :]  # 节点 j 的相角序列，shape: (T,)
            theta_diff = theta_i - theta_j  # 支路 (i,j) 的相角差序列，shape: (T,)
            theta_tilde[(i, j)] = theta_diff  # 保留时间维度！
    else:
        _mp_print("传入的 prev_theta 无效，使用 flat start (全 0)")
        theta_tilde = {(i, j): np.zeros(T) for (i, j) in Branches}
    for (i, j) in Branches:
        gij = gij_dict[(i, j)]
        bij = bij_dict[(i, j)]
        for t in T_set:  # t 是 1-based 时间索引（如 1..24）
            t_idx = t - 1  # 转为 0-based 索引用于 v_tilde / theta_tilde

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
            m.addConstr(Qload[i, t] == base_q_t, name=f"Qload_{i}_{t}")
    # ==================== 构建总有功负荷 Pload[i,t] ====================
    for i in Nodes:
        for t in T_set:
            base_load_t = base_load[i-1, t-1]  # 0-based 索引
            m.addConstr(Pload[i, t] == base_load_t + Pic_ts[i, t], name=f"Pload_{i}_{t}")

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
                        name=f"active_balance_{i}_{t}")

    # ==================== 构建无功功率平衡约束（式 9）====================

    for i in Nodes:
        for t in T_set:
            gen_q = gpquicksum(Qgen[g, t] for g in Gen_at_node[i])
            out_flow_q = gpquicksum(Qline[f_bus, t_bus, t] for (f_bus, t_bus) in Branches if f_bus == i)
            in_flow_q  = gpquicksum(Qline[f_bus, t_bus, t] for (f_bus, t_bus) in Branches if t_bus == i)
            m.addConstr(gen_q - Qload[i, t] == out_flow_q - in_flow_q,
                        name=f"reactive_balance_{i}_{t}")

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

    # ==================== 添加公式 (15): 日平均电价约束 ====================
    for k in FCS_set:
        # 计算平均电价
        avg_price = gpquicksum(pi[k, t] for t in T_set) / T
        # 等于 pi_avg
        m.addConstr(avg_price == pi_avg, name=f"avg_price_{k}")

    # ==================== 添加公式 (16): 离散电价选择 ====================
    for k in FCS_set:
        for t in T_set:
            # pi[k,t] = sum(U[k,t,s] * price_segments[s]) for s in S
            m.addConstr(
                pi[k, t] == gpquicksum(U[k, t, s] * price_segments[s-1] for s in range(1, S+1)),
                name=f"price_select_{k}_{t}"
            )

    # ==================== 添加公式 (17): 价格段互斥 ====================
    for k in FCS_set:
        for t in T_set:
            # sum(U[k,t,s]) = 1
            m.addConstr(
                gpquicksum(U[k, t, s] for s in range(1, S+1)) == 1,
                name=f"price_exclusive_{k}_{t}"
            )

    if fixed_price_indices is not None:
        for k in FCS_set:
            for t in T_set:
                fixed_segment = int(fixed_price_indices[k - 1, t - 1])
                m.addConstr(
                    U[k, t, fixed_segment] == 1,
                    name=f"fix_price_segment_{k}_{t}",
                )

    # ==================== 添加公式 (19): 电价变化率约束 ====================
    # 设定变化率上下限
    delta_pi_min = -0.075  # 电价每小时最多下降 3 个离散挡位
    delta_pi_max = 0.075  # 电价每小时最多上升 3 个离散挡位

    for k in FCS_set:
        for t in range(1, T):  # t 从 1 到 23（因为 t+1 最大为 24）
            diff = pi[k, t+1] - pi[k, t]
            m.addConstr(diff >= delta_pi_min, name=f"delta_pi_min_{k}_{t}")
            m.addConstr(diff <= delta_pi_max, name=f"delta_pi_max_{k}_{t}")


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
    if not isinstance(prev_I, list):
        _mp_print("\n" + "=" * 72)
        _mp_print("⚠️⚠️⚠️  未传入任何固定车辆，请检查 prev_I 参数！  ⚠️⚠️⚠️")
        _mp_print("=" * 72)
    else:
        worst_choices_to_fix = prev_I
        _mp_print(f'选中车辆数量为{len(worst_choices_to_fix)}，分别是：{worst_choices_to_fix}')
        for (n, k, t) in worst_choices_to_fix:
            # 将这些“最差”EV的选择固定为1
            m.addConstr(I[n, k, t] == 1, name=f"fix_worst_choice_ev{n}")

    # ==================== 添加公式 (18): EV 选择唯一性约束 ====================
    # 确保每辆 EV 在所有 K 个充电站和 T 个时段中只选择一个
    for n in EV_set:
        m.addConstr(
            gpquicksum(I[n, k, t] for k in FCS_set for t in T_set) == 1,
            name=f"ev_choose_one_{n}"
        )
    for k in FCS_set:
        for t in T_set:
            m.addConstr(
                gpquicksum(I[n, k, t] for n in EV_set) <= 10,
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
    # p_seg 为 pu；f_vals 通过乘 baseMVA 把分段宽度折回 MW 后计算发电成本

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
    m.setObjective(objective, GRB.MINIMIZE)


    # ==================== 求解模型 ====================
    _mp_print("🚀 正在求解主问题（MP）...")
    m.Params.OutputFlag = 0 if MP_SILENT_MODE else (1 if enable_log else 0)

        # 业务口径：SSG 第 0 次 MP 只用于生成初始价格，允许较粗的可行解以加快初始化。
    m.Params.TimeLimit = 300
    # m.Params.MIPGap = 0.10
    m.Params.MIPFocus = 1
    m.Params.Heuristics = 0.5


    m.optimize()
    if m.Status == GRB.INFEASIBLE:
        m.computeIIS()
        m.write("mp_infeasible.ilp")
    if fixed_price_indices is not None and m.SolCount == 0:
        raise RuntimeError(
            f"固定 ALNS 最优价格后的 MP 未找到可行解，求解状态: {m.Status}"
        )
    pgen1_pu = np.array([Pgen[1, t].X for t in T_set], dtype=float)  # shape = (T,)

    # 4) 在函数末尾添加结果提取与返回
    prices = np.zeros((K, T))
    for k in FCS_set:
        for t in T_set:
            prices[k - 1, t - 1] = pi[k, t].X

    ev_choices = np.zeros((N_ev, 2), dtype=int)  # 每行 [FCS(1-based), Time(1-based)]
    # 遍历 1-based 的 EV 集合
    for n in EV_set:
        picked = False
        # 遍历 1-based 的 FCS 和 T 集合
        for k in FCS_set:
            for t in T_set:
                # 检查 I[n,k,t] 是否被选中
                if I[n, k, t].X > 0.5:
                    # n 是 1-based, ev_choices 是 0-based 索引
                    ev_choices[n - 1] = [k, t]
                    picked = True
                    break
            if picked:
                break

    # 提取电压平方与相角（按 bus 原顺序）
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
    # 返回新增的电压与相角
    return prices, ev_choices, status, obj_value, vi2_matrix, theta_matrix, v_matrix,pgen1_pu


if __name__ == "__main__":
    prices, ev_choices, status, obj_value, vi2_matrix, theta_matrix, v_matrix,pgen1_pu=mp_solver()
    os.makedirs(SSG_OUTPUT_DIR, exist_ok=True)
    price_path = os.path.join(SSG_OUTPUT_DIR, "LToU_prices.csv")
    ev_choices_path = os.path.join(SSG_OUTPUT_DIR, "EV_choices.csv")
    np.savetxt(price_path, prices, delimiter=",", fmt="%.4f")
    _mp_print(f"✅ 电价已保存至 {price_path}")

    # 保存 EV 选择：每行 [FCS(1-based), Time(1-based)]
    np.savetxt(
        ev_choices_path,
        ev_choices.astype(int),
        delimiter=",",
        fmt="%d",
        header="FCS,Time",
        comments=""
    )
    _mp_print(f"✅ EV 选择已保存至 {ev_choices_path}")
    for t, val in enumerate(pgen1_pu, start=1):
        _mp_print(f"时段 {t}: Pgen1 = {val:.4f} pu")
