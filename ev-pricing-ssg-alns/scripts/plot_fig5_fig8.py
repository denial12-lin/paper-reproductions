# -*- coding: utf-8 -*-
from __future__ import annotations

import csv
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
from config import ALNS_OUTPUT_DIR, DATA_PATH, FIG_OUTPUT_DIR


# 业务口径：Fig.5/Fig.8 读取同次 ALNS 运行保存的 MP、初始 SP 和最优 SP 选择。
SOURCE_OUTPUT_DIR = ALNS_OUTPUT_DIR
OUT_DIR = FIG_OUTPUT_DIR


def load_ev_choices(path: Path, expected_ev_count: int, k_count: int, t_count: int) -> np.ndarray:
    # 业务口径：EV choices CSV 每行表示一辆 EV 的 [FCS, Time] 选择；
    # FCS 和 Time 均为 1-based 编号，FCS=1..K，Time=1..T。
    rows: list[list[int]] = []
    with path.open("r", encoding="utf-8-sig", newline="") as f:
        reader = csv.reader(f)
        for line_no, row in enumerate(reader, start=1):
            if not row or all(not item.strip() for item in row):
                continue
            if len(row) < 2:
                raise ValueError(f"{path} line {line_no}: expected at least 2 columns, got {row}")
            try:
                fcs_id = int(round(float(row[0])))
                time_slot = int(round(float(row[1])))
            except ValueError:
                if line_no == 1:
                    continue
                raise
            rows.append([fcs_id, time_slot])

    choices = np.asarray(rows, dtype=int)
    if choices.shape != (expected_ev_count, 2):
        raise ValueError(f"{path} shape must be {(expected_ev_count, 2)}, got {choices.shape}")
    if np.any(choices[:, 0] < 1) or np.any(choices[:, 0] > k_count):
        raise ValueError(f"{path} has FCS id outside 1..{k_count}")
    if np.any(choices[:, 1] < 1) or np.any(choices[:, 1] > t_count):
        raise ValueError(f"{path} has Time outside 1..{t_count}")
    return choices


def build_ev_load_pu(
    choices: np.ndarray,
    base_load: np.ndarray,
    fcs_nodes: np.ndarray,
    pn_pu: float,
) -> np.ndarray:
    # 业务口径：每辆 EV 在所选 FCS 对应母线和所选时段增加 Pn；
    # Pn 在输入数据中是 pu，物理含义为 80 kW = 0.08 MW。
    ev_load = np.zeros_like(base_load, dtype=float)
    for fcs_id, time_slot in choices:
        node_id = int(fcs_nodes[fcs_id - 1])
        ev_load[node_id - 1, time_slot - 1] += pn_pu
    return ev_load


def net_load_profile_mw(
    base_load: np.ndarray,
    pv_power: np.ndarray,
    ev_load: np.ndarray,
    base_mva: float,
) -> np.ndarray:
    # 业务口径：系统净负荷 = sum(base_load - pv_power + EV_load) * baseMVA；
    # base_load、pv_power、EV_load 三者均使用建模 pu 值。
    return np.sum(base_load - pv_power + ev_load, axis=0) * base_mva


def ev_count_by_time(choices: np.ndarray, t_count: int) -> np.ndarray:
    return np.bincount(choices[:, 1] - 1, minlength=t_count).astype(int)


def save_profiles_csv(path: Path, columns: list[tuple[str, np.ndarray]]) -> None:
    header = ",".join(name for name, _ in columns)
    data = np.column_stack([values for _, values in columns])
    np.savetxt(path, data, delimiter=",", fmt="%.6f", header=header, comments="")


def style_axis(ax: plt.Axes, hours: np.ndarray, profiles: list[np.ndarray]) -> None:
    y_values = np.concatenate([np.asarray(profile, dtype=float) for profile in profiles])
    y_min = float(y_values.min())
    y_max = float(y_values.max())
    margin = max(0.12, (y_max - y_min) * 0.12)
    ax.set_xlim(0, 25)
    ax.set_ylim(y_min - margin, y_max + margin)
    ax.set_xticks(np.arange(0, int(hours[-1]) + 2, 5))
    ax.set_xlabel("Time slot")
    ax.set_ylabel("Load level (MW)")
    ax.grid(True, linestyle="--", linewidth=0.6, alpha=0.35)
    ax.legend(loc="upper left", frameon=True)


def plot_fig5(
    hours: np.ndarray,
    no_ev: np.ndarray,
    optimistic: np.ndarray,
    pessimistic: np.ndarray,
    save_path: Path,
) -> None:
    # 业务口径：Fig.5 对应“不考虑不确定性”的初始 optimistic LToU；
    # optimistic 曲线使用初始 MP 的 mp_ev_choices，pessimistic 曲线使用该初始价格下初始 SP 的 ev_choices。
    fig, ax = plt.subplots(figsize=(9, 4.8))
    ax.plot(hours, no_ev, "k-.o", linewidth=1.5, markersize=4.5, label="net load without EV")
    ax.plot(
        hours,
        optimistic,
        color="royalblue",
        linestyle="-",
        marker="o",
        linewidth=1.6,
        markersize=4.5,
        markerfacecolor="none",
        label="optimistic load based on optimistic LToU",
    )
    ax.plot(
        hours,
        pessimistic,
        color="red",
        linestyle="-",
        marker="s",
        linewidth=1.6,
        markersize=4.2,
        label="pessimistic load based on optimistic LToU",
    )
    ax.set_title("Fig. 5. Net load versus time without considering uncertainty")
    style_axis(ax, hours, [no_ev, optimistic, pessimistic])
    fig.subplots_adjust(left=0.08, right=0.98, bottom=0.13, top=0.88)
    fig.savefig(save_path, dpi=300)
    plt.close(fig)


def plot_fig8(
    hours: np.ndarray,
    no_ev: np.ndarray,
    optimistic_ltou: np.ndarray,
    robust_ltou: np.ndarray,
    save_path: Path,
) -> None:
    # 业务口径：Fig.8 比较 worst-case/pessimistic EV 响应下的 optimistic LToU 和 robust LToU；
    # optimistic LToU 使用初始 SP 的 ev_choices，robust LToU 使用迭代后保存的 final_ev_choices。
    fig, ax = plt.subplots(figsize=(9, 4.8))
    ax.plot(hours, no_ev, "k-.o", linewidth=1.5, markersize=4.5, label="net load without EV")
    ax.plot(
        hours,
        optimistic_ltou,
        color="red",
        linestyle="-",
        marker="s",
        linewidth=1.6,
        markersize=4.2,
        label="pessimistic load based on optimistic LToU",
    )
    ax.plot(
        hours,
        robust_ltou,
        color="royalblue",
        linestyle="-",
        marker="*",
        linewidth=1.6,
        markersize=7.0,
        label="pessimistic load based on robust LToU",
    )
    ax.set_title("Fig. 8. Net load profiles under robust and optimistic LToU")
    style_axis(ax, hours, [no_ev, optimistic_ltou, robust_ltou])
    fig.subplots_adjust(left=0.08, right=0.98, bottom=0.13, top=0.88)
    fig.savefig(save_path, dpi=300)
    plt.close(fig)


def print_peak(name: str, values: np.ndarray) -> None:
    peak_idx = int(np.argmax(values))
    print(f"{name}: peak={values[peak_idx]:.6f} MW at time {peak_idx + 1}")


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    data = np.load(DATA_PATH, allow_pickle=True)
    base_mva = float(data["baseMVA"])
    base_load = np.asarray(data["base_load"], dtype=float)
    pv_power = np.asarray(data["pv_power"], dtype=float)
    fcs_nodes = np.asarray(data["FCS_NODES"], dtype=int)
    pn_pu = float(data["Pn"])
    t_count = int(data["T"])
    k_count = int(data["K"])
    n_ev = int(data["N_ev"])
    hours = np.arange(1, t_count + 1)

    initial_mp_choices = load_ev_choices(
        SOURCE_OUTPUT_DIR / "initial_mp_ev_choices.csv", n_ev, k_count, t_count
    )
    first_sp_choices = load_ev_choices(SOURCE_OUTPUT_DIR / "first_ev_choices.csv", n_ev, k_count, t_count)
    final_sp_choices = load_ev_choices(SOURCE_OUTPUT_DIR / "final_ev_choices.csv", n_ev, k_count, t_count)

    zero_ev_load = np.zeros_like(base_load, dtype=float)
    initial_mp_ev_load = build_ev_load_pu(initial_mp_choices, base_load, fcs_nodes, pn_pu)
    first_sp_ev_load = build_ev_load_pu(first_sp_choices, base_load, fcs_nodes, pn_pu)
    final_sp_ev_load = build_ev_load_pu(final_sp_choices, base_load, fcs_nodes, pn_pu)

    no_ev = net_load_profile_mw(base_load, pv_power, zero_ev_load, base_mva)
    initial_mp_net = net_load_profile_mw(base_load, pv_power, initial_mp_ev_load, base_mva)
    first_sp_net = net_load_profile_mw(base_load, pv_power, first_sp_ev_load, base_mva)
    final_sp_net = net_load_profile_mw(base_load, pv_power, final_sp_ev_load, base_mva)

    initial_mp_count = ev_count_by_time(initial_mp_choices, t_count)
    first_sp_count = ev_count_by_time(first_sp_choices, t_count)
    final_sp_count = ev_count_by_time(final_sp_choices, t_count)

    save_profiles_csv(
        OUT_DIR / "fig5_net_load_profiles.csv",
        [
            ("Time", hours),
            ("net_load_without_EV_MW", no_ev),
            ("optimistic_load_based_on_optimistic_LToU_MW", initial_mp_net),
            ("pessimistic_load_based_on_optimistic_LToU_MW", first_sp_net),
            ("initial_MP_EV_count", initial_mp_count),
            ("initial_SP_EV_count", first_sp_count),
        ],
    )
    save_profiles_csv(
        OUT_DIR / "fig8_net_load_profiles.csv",
        [
            ("Time", hours),
            ("net_load_without_EV_MW", no_ev),
            ("pessimistic_load_based_on_optimistic_LToU_MW", first_sp_net),
            ("pessimistic_load_based_on_robust_LToU_MW", final_sp_net),
            ("optimistic_LToU_EV_count", first_sp_count),
            ("robust_LToU_EV_count", final_sp_count),
        ],
    )

    plot_fig5(hours, no_ev, initial_mp_net, first_sp_net, OUT_DIR / "fig5_net_load.png")
    plot_fig8(hours, no_ev, first_sp_net, final_sp_net, OUT_DIR / "fig8_net_load.png")

    print(f"Saved outputs to {OUT_DIR}")
    print_peak("net load without EV", no_ev)
    print_peak("Fig.5 optimistic load based on optimistic LToU", initial_mp_net)
    print_peak("Fig.5 pessimistic load based on optimistic LToU", first_sp_net)
    print_peak("Fig.8 pessimistic load based on robust LToU", final_sp_net)


if __name__ == "__main__":
    main()
