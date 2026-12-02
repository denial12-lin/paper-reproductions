# -*- coding: utf-8 -*-
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
from config import RAW_DATA_DIR as BASE_DIR, DATA_DIR, DATA_PATH


CASE_NPZ = BASE_DIR / "case69_arrays.npz"
OUT_DIR = DATA_DIR
OUT_NPZ = DATA_PATH

T = 24
K = 4
N_EV = 50
N_CONTROLLABLE = 30
FCS_NODES = [23, 35, 42, 47]

PI_AVG = 0.15
PI_MIN = 0.075
PI_MAX = 0.225
S = 9
EN_KWH = 80.0
PN_KW = 80.0

# 业务口径：delta_n 按 EV 单独生成；下面两个值只作为可控/不可控平均口径写入 npz 以兼容旧脚本。
DELTA_N1_TARGET = 0.3
DELTA_N2_TARGET = 0.8   
DELTA_N1_MIN = 0.25
DELTA_N1_MAX = 0.35
DELTA_N2_MIN = 0.7
DELTA_N2_MAX = 0.9
BIG_M = 800.0
TOLERANCE = 1.0
WORST_EV_RATIO = 0.7

# 业务口径：不可控 EV 固定 20 辆，类型配比 8 price / 6 mixed / 3 distance / 3 time，最近 FCS 分布 5/5/5/5。
UNCONTROLLABLE_EV_IDS = [1, 2, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 16, 17, 18, 27, 31, 43, 44]

PRICE_IDS = {1, 2, 3, 5, 6, 9, 10, 13, 14, 15, 19, 23, 24, 28, 32}
DISTANCE_IDS = {25, 26, 27, 41, 42, 43, 44}
TIME_IDS = {4, 8, 29, 30, 31, 45, 46, 47}

BUS_COLUMNS = [
    "BUS_I", "BUS_TYPE", "PD", "QD", "GS", "BS", "BUS_AREA", "VM", "VA",
    "BASE_KV", "ZONE", "VMAX", "VMIN",
]
BRANCH_COLUMNS = [
    "F_BUS", "T_BUS", "BR_R", "BR_X", "BR_B", "RATE_A", "RATE_B", "RATE_C",
    "TAP", "SHIFT", "BR_STATUS", "ANGMIN", "ANGMAX",
]
GEN_COLUMNS = [
    "GEN_BUS", "PG", "QG", "QMAX", "QMIN", "VG", "MBASE", "GEN_STATUS",
    "PMAX", "PMIN", "PC1", "PC2", "QC1MIN", "QC1MAX", "QC2MIN", "QC2MAX",
    "RAMP_AGC", "RAMP_10", "RAMP_30", "RAMP_Q", "APF",
]


def load_case69_data() -> tuple[float, pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    # 业务口径：固定使用工作区内 case69_arrays.npz 作为配电网数据源，不再做 CSV/NPZ 双路径兜底。
    if not CASE_NPZ.exists():
        raise FileNotFoundError(f"缺少配电网数据文件: {CASE_NPZ}")
    data = np.load(CASE_NPZ, allow_pickle=True)
    return (
        float(data["baseMVA"]),
        pd.DataFrame(data["bus"], columns=BUS_COLUMNS),
        pd.DataFrame(data["branch"], columns=BRANCH_COLUMNS),
        pd.DataFrame(data["gen"], columns=GEN_COLUMNS),
    )


def build_grid_profiles(df_bus: pd.DataFrame, base_mva: float) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    # 业务口径：基础负荷和无功负荷保存为建模 pu 值；换算 MW/MVar 时乘 baseMVA。
    relative_load_ratio = np.array([
        0.72, 0.71, 0.71, 0.76, 0.86, 0.97,
        1.03, 1.04, 1.05, 1.04, 1.03, 1.01,
        1.00, 0.99, 0.98, 0.99, 1.00, 1.01,
        0.98, 0.92, 0.88, 0.83, 0.78, 0.74,
    ])
    pv_capacity_factor = np.array([
        0.00, 0.00, 0.00, 0.02, 0.05, 0.15,
        0.32, 0.54, 0.70, 0.83, 0.97, 1.00,
        0.95, 0.84, 0.66, 0.45, 0.27, 0.12,
        0.03, 0.00, 0.00, 0.00, 0.00, 0.00,
    ])

    base_load = np.zeros((len(df_bus), T), dtype=float)
    base_q_load = np.zeros((len(df_bus), T), dtype=float)
    for i in range(len(df_bus)):
        base_load[i, :] = (float(df_bus.iloc[i]["PD"]) / base_mva) * relative_load_ratio
        base_q_load[i, :] = (float(df_bus.iloc[i]["QD"]) / base_mva) * relative_load_ratio

    # 业务口径：PV 位于母线 12，容量 1 MW，保存为 (1 MW / baseMVA) * capacity_factor 的 pu 值。
    pv_power = np.zeros((len(df_bus), T), dtype=float)
    pv_power[12 - 1, :] = (1.0 / base_mva) * pv_capacity_factor
    return base_load, base_q_load, pv_power


def build_nearest_station() -> np.ndarray:
    # 业务口径：每个 EV 的最近 FCS 由 EV 编号固定决定，0-based；EV-1,5,9,... 最近 FCS-1。
    return np.asarray([(ev_id - 1) % K for ev_id in range(1, N_EV + 1)], dtype=int)


def build_travel_time(nearest_station: np.ndarray) -> np.ndarray:
    # 业务口径：T_tr[n,k] 为 EV n 到 FCS k 的行驶时间，单位小时；最近/次近/远站保持论文范围内的固定差异。
    t_tr = np.zeros((N_EV, K), dtype=float)
    for n in range(N_EV):
        ev_id = n + 1
        near = int(nearest_station[n])
        for k in range(K):
            rank = (k - near) % K
            if rank == 0:
                value = 0.10 + 0.01 * ((ev_id * 3) % 10)
            elif rank == 1:
                value = 0.22 + 0.01 * ((ev_id * 5 + k) % 12)
            else:
                value = 0.38 + 0.01 * ((ev_id * 7 + k * 2) % 20)
            t_tr[n, k] = round(value, 3)
    return t_tr


def build_eta() -> np.ndarray:
    # 业务口径：eta[n,t] 是插枪时间不适感；白天 slot 9-22 限制到 [0,0.5]，夜间/清晨限制到 [0.5,1.5]。
    # 业务口径：每个用户固定一个白天偏好充电窗口，避免所有 EV 共享同一个中午低谷。
    slots = np.arange(1, T + 1)
    day_mask = (slots >= 9) & (slots <= 22)
    night_mask = ~day_mask
    preferred_centers = np.array([10.0, 13.0, 16.0, 19.0, 21.5])
    night_base = np.array([
        1.18, 1.24, 1.30, 1.27, 1.15, 1.02, 0.84, 0.66,
        0.00, 0.00, 0.00, 0.00, 0.00, 0.00, 0.00, 0.00,
        0.00, 0.00, 0.00, 0.00, 0.00, 0.00, 0.88, 1.03,
    ])

    eta = np.zeros((N_EV, T), dtype=float)
    for n in range(N_EV):
        ev_id = n + 1
        center = preferred_centers[(ev_id - 1) % len(preferred_centers)]
        personal_bias = ((ev_id - 1) % 7 - 3) * 0.01
        ripple = 0.012 * np.sin((slots + ev_id) * np.pi / 6.0)
        eta[n, night_mask] = night_base[night_mask] + personal_bias + ripple[night_mask]
        eta[n, day_mask] = 0.07 + 0.038 * np.abs(slots[day_mask] - center) + personal_bias + ripple[day_mask]

    eta[:, day_mask] = np.clip(eta[:, day_mask], 0.0, 0.5)
    eta[:, night_mask] = np.clip(eta[:, night_mask], 0.5, 1.5)
    return np.round(eta, 2)


def build_preference_groups() -> np.ndarray:
    # 业务口径：50 个用户固定分为 15 price、7 distance、8 time、20 mixed，不再随机抽样。
    groups = []
    for ev_id in range(1, N_EV + 1):
        if ev_id in PRICE_IDS:
            groups.append("price_sensitive")
        elif ev_id in DISTANCE_IDS:
            groups.append("distance_sensitive")
        elif ev_id in TIME_IDS:
            groups.append("time_sensitive")
        else:
            groups.append("mixed")
    return np.asarray(groups, dtype="<U32")


def build_preference_weights(groups: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    # 业务口径：alpha/beta/gamma 只由用户 preference_group 决定，不再根据 EV 是否可控调整权重。
    templates = {
        "price_sensitive": np.array([
            [0.72, 0.16, 0.12],
            [0.78, 0.12, 0.10],
            [0.68, 0.20, 0.12],
            [0.82, 0.10, 0.08],
            [0.70, 0.18, 0.12],
        ]),
        "distance_sensitive": np.array([
            [0.30, 0.58, 0.12],
            [0.35, 0.52, 0.13],
            [0.32, 0.58, 0.10],
            [0.40, 0.50, 0.10],
        ]),
        "time_sensitive": np.array([
            [0.35, 0.15, 0.50],
            [0.38, 0.14, 0.48],
            [0.32, 0.18, 0.50],
            [0.42, 0.15, 0.43],
        ]),
        "mixed": np.array([
            [0.45, 0.30, 0.25],
            [0.50, 0.30, 0.20],
            [0.55, 0.28, 0.17],
            [0.60, 0.23, 0.17],
            [0.65, 0.20, 0.15],
        ]),
    }

    weights = np.zeros((N_EV, 3), dtype=float)
    for n, group in enumerate(groups):
        group_templates = templates[str(group)]
        weights[n, :] = group_templates[((n + 1) * 7) % len(group_templates)]

    # 业务口径：保留论文 Fig.4 解释锚点，EV-15 高价格敏感，EV-27 高距离敏感，EV-17/22/33/37 低 plug-in time 权重。
    weights[15 - 1] = [0.90, 0.07, 0.03]
    weights[27 - 1] = [0.30, 0.65, 0.05]
    for ev_id, values in {
        17: [0.50, 0.45, 0.05],
        22: [0.60, 0.35, 0.05],
        33: [0.45, 0.50, 0.05],
        37: [0.65, 0.30, 0.05],
    }.items():
        weights[ev_id - 1] = values

    weights = weights / weights.sum(axis=1, keepdims=True)
    return weights[:, 0], weights[:, 1], weights[:, 2]


def build_uncontrollable_indices(groups: np.ndarray, nearest_station: np.ndarray) -> np.ndarray:
    # 业务口径：不可控 EV 使用固定名单，下面只做口径校验，不再动态搜索或兜底选择。
    indices = np.asarray([ev_id - 1 for ev_id in UNCONTROLLABLE_EV_IDS], dtype=int)
    group_counts = pd.Series(groups[indices]).value_counts().to_dict()
    nearest_counts = np.bincount(nearest_station[indices], minlength=K).tolist()
    expected_group_counts = {
        "price_sensitive": 8,
        "mixed": 6,
        "distance_sensitive": 3,
        "time_sensitive": 3,
    }
    if len(indices) != 20 or len(set(indices.tolist())) != 20:
        raise ValueError("不可控 EV 固定名单必须是 20 个不重复 EV")
    if group_counts != expected_group_counts:
        raise ValueError(f"不可控 EV 类型配比错误: {group_counts}")
    if nearest_counts != [5, 5, 5, 5]:
        raise ValueError(f"不可控 EV 最近 FCS 分布错误: {nearest_counts}")
    return indices


def build_delta_n(
    uncontrollable_indices: np.ndarray,
    t_tr: np.ndarray,
    eta: np.ndarray,
    groups: np.ndarray,
    alpha: np.ndarray,
    beta: np.ndarray,
    gamma: np.ndarray,
) -> np.ndarray:
    # 业务口径：论文使用逐车 delta_n 描述 human-choice uncertainty。
    # 可控 EV 近似理性但保留少量选择余地，delta_n 围绕 0.05；不可控 EV 放大到 0.30 左右。
    uncontrollable_set = set(map(int, uncontrollable_indices))
    controllable_indices = [n for n in range(N_EV) if n not in uncontrollable_set]
    group_multiplier = {
        "price_sensitive": 0.95,
        "mixed": 1.00,
        "distance_sensitive": 1.08,
        "time_sensitive": 1.08,
    }
    best_costs = np.zeros(N_EV, dtype=float)
    for n in range(N_EV):
        candidate_costs = [
            alpha[n] * EN_KWH * PI_AVG + beta[n] * t_tr[n, k] + gamma[n] * eta[n, t]
            for k in range(K)
            for t in range(T)
        ]
        best_costs[n] = min(candidate_costs)

    ctrl_mean = max(float(best_costs[controllable_indices].mean()), 1e-9)
    unctrl_mean = max(float(best_costs[uncontrollable_indices].mean()), 1e-9)
    delta_n = np.zeros(N_EV, dtype=float)
    for n in range(N_EV):
        if n in uncontrollable_set:
            multiplier = group_multiplier[str(groups[n])]
            raw_delta = DELTA_N2_TARGET * best_costs[n] / unctrl_mean * multiplier
            delta_n[n] = np.clip(raw_delta, DELTA_N2_MIN, DELTA_N2_MAX)
        else:
            raw_delta = DELTA_N1_TARGET * best_costs[n] / ctrl_mean
            delta_n[n] = np.clip(raw_delta, DELTA_N1_MIN, DELTA_N1_MAX)
    return np.round(delta_n, 4)


def save_csv_sidecars(
    t_tr: np.ndarray,
    eta: np.ndarray,
    nearest_station: np.ndarray,
    groups: np.ndarray,
    alpha: np.ndarray,
    beta: np.ndarray,
    gamma: np.ndarray,
    delta_n: np.ndarray,
    uncontrollable_indices: np.ndarray,
) -> None:
    uncontrollable_set = set(map(int, uncontrollable_indices))
    users = pd.DataFrame({
        "EV": np.arange(1, N_EV + 1),
        "nearest_FCS": nearest_station + 1,
        "preference_group": groups,
        "alpha_price": alpha,
        "beta_distance": beta,
        "gamma_time": gamma,
        "delta_n": delta_n,
        "is_uncontrollable": [idx in uncontrollable_set for idx in range(N_EV)],
    })
    users.to_csv(OUT_DIR / "fixed_ev_users.csv", index=False, encoding="utf-8-sig")

    travel = pd.DataFrame(t_tr, columns=[f"FCS_{k + 1}_travel_h" for k in range(K)])
    travel.insert(0, "nearest_FCS", nearest_station + 1)
    travel.insert(0, "EV", np.arange(1, N_EV + 1))
    travel.to_csv(OUT_DIR / "fixed_travel_time.csv", index=False, encoding="utf-8-sig")

    eta_df = pd.DataFrame(eta, columns=[f"eta_t{t + 1:02d}" for t in range(T)])
    eta_df.insert(0, "EV", np.arange(1, N_EV + 1))
    eta_df.to_csv(OUT_DIR / "fixed_eta.csv", index=False, encoding="utf-8-sig")


def write_summary(
    base_mva: float,
    pn_pu: float,
    nearest_station: np.ndarray,
    groups: np.ndarray,
    uncontrollable_indices: np.ndarray,
    delta_n: np.ndarray,
) -> None:
    unctrl_groups = pd.Series(groups[uncontrollable_indices]).value_counts().sort_index().to_dict()
    lines = [
        "fixed EV data generation summary",
        f"baseMVA={base_mva}",
        f"Pn_pu={pn_pu:.8f}, Pn_MW={pn_pu * base_mva:.6f}",
        f"nearest_FCS_counts={np.bincount(nearest_station, minlength=K).tolist()}",
        f"preference_group_counts={dict(pd.Series(groups).value_counts().sort_index())}",
        f"uncontrollable_EV_ids={(uncontrollable_indices + 1).tolist()}",
        f"uncontrollable_group_counts={unctrl_groups}",
        f"uncontrollable_nearest_FCS_counts={np.bincount(nearest_station[uncontrollable_indices], minlength=K).tolist()}",
        f"delta_n_min_max={float(delta_n.min()):.4f},{float(delta_n.max()):.4f}",
    ]
    (OUT_DIR / "fixed_data_summary.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")


def build_and_save() -> None:
    base_mva, df_bus, df_branch, df_gen = load_case69_data()
    pn_pu = (PN_KW / 1000.0) / base_mva
    price_segments = np.linspace(PI_MIN, PI_MAX, S)

    base_load, base_q_load, pv_power = build_grid_profiles(df_bus, base_mva)
    nearest_station = build_nearest_station()
    t_tr = build_travel_time(nearest_station)
    eta = build_eta()
    groups = build_preference_groups()
    alpha, beta, gamma = build_preference_weights(groups)
    uncontrollable_indices = build_uncontrollable_indices(groups, nearest_station)
    delta_n = build_delta_n(uncontrollable_indices, t_tr, eta, groups, alpha, beta, gamma)
    controllable_mask = np.ones(N_EV, dtype=bool)
    controllable_mask[uncontrollable_indices] = False
    delta_n1 = float(delta_n[controllable_mask].mean())
    delta_n2 = float(delta_n[uncontrollable_indices].mean())

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        OUT_NPZ,
        baseMVA=base_mva,
        bus=df_bus.values,
        branch=df_branch.values,
        gen=df_gen.values,
        bus_columns=df_bus.columns.tolist(),
        branch_columns=df_branch.columns.tolist(),
        gen_columns=df_gen.columns.tolist(),
        T=T,
        K=K,
        N_ev=N_EV,
        N_controllable=N_CONTROLLABLE,
        FCS_NODES=FCS_NODES,
        seed=-1,
        data_generation_mode="fixed_rules_no_random_clean",
        pi_avg=PI_AVG,
        pi_min=PI_MIN,
        pi_max=PI_MAX,
        S=S,
        price_segments=price_segments,
        base_load=base_load,
        base_q_load=base_q_load,
        pv_power=pv_power,
        En=EN_KWH,
        Pn=pn_pu,
        T_tr=t_tr,
        nearest_station=nearest_station,
        eta=eta,
        alpha=alpha,
        beta=beta,
        gamma=gamma,
        preference_groups=groups,
        delta_n=delta_n,
        delta_n2=delta_n2,
        delta_n1=delta_n1,
        big_M=BIG_M,
        tolerance=TOLERANCE,
        worst_ev_ratio=WORST_EV_RATIO,
        uncontrollable_ev_indices=uncontrollable_indices,
    )

    save_csv_sidecars(t_tr, eta, nearest_station, groups, alpha, beta, gamma, delta_n, uncontrollable_indices)
    write_summary(base_mva, pn_pu, nearest_station, groups, uncontrollable_indices, delta_n)

    print(f"fixed npz: {OUT_NPZ}")
    print(f"sidecar csv dir: {OUT_DIR}")
    print(f"uncontrollable EV ids: {(uncontrollable_indices + 1).tolist()}")
    print(f"uncontrollable nearest FCS counts: {np.bincount(nearest_station[uncontrollable_indices], minlength=K).tolist()}")
    print(f"delta_n range: {delta_n.min():.4f}-{delta_n.max():.4f}")


if __name__ == "__main__":
    build_and_save()
