"""染色体与 SP 子问题之间的惰性评价适配。"""

from contextlib import redirect_stdout
from io import StringIO

import numpy as np

from .chromosome import decode_chromosome
from .types import LoadGuidance, PriceDomain, SpEvaluation


def _build_load_guidance(
    ev_choices: np.ndarray,
    domain: PriceDomain,
    base_load: np.ndarray,
    pv_power: np.ndarray,
    fcs_to_node: dict[int, int],
    charging_power: float,
) -> LoadGuidance:
    """从 SP 的 EV 选择构建 D5 使用的 FCS 级负荷数据。

    逻辑：按 1-based FCS/时段选择统计车辆数量并乘充电功率，同时从各 FCS
    接入节点提取日常负荷减光伏出力，形成两张 FCS×时段矩阵。
    输入：EV 选择、价格领域、节点基础负荷、光伏出力、FCS 节点映射和充电功率。
    输出：LoadGuidance，包含基础净负荷与 FCS 车辆充电负荷。
    业务目的：不改变 SP 返回接口，为 D5 提供与本次 SP 解一致的评分数据。
    """
    choices = np.asarray(ev_choices)
    if choices.ndim != 2 or choices.shape[1] != 2:
        raise ValueError("ev_choices 形状必须为 (N_ev, 2)")

    base = np.asarray(base_load, dtype=float)
    pv = np.asarray(pv_power, dtype=float)
    if base.shape != pv.shape or base.ndim != 2:
        raise ValueError("base_load 与 pv_power 必须是同形二维矩阵")
    if base.shape[1] != domain.n_periods:
        raise ValueError("节点负荷时段数必须与价格领域一致")
    if not np.isfinite(charging_power) or charging_power < 0:
        raise ValueError("charging_power 必须是非负有限数值")

    baseline_net_load = np.empty(domain.shape, dtype=float)
    for fcs_index in range(domain.n_fcs):
        fcs_number = fcs_index + 1
        if fcs_number not in fcs_to_node:
            raise ValueError(f"缺少 FCS {fcs_number} 的接入节点映射")
        node_index = int(fcs_to_node[fcs_number]) - 1
        if node_index < 0 or node_index >= base.shape[0]:
            raise ValueError(f"FCS {fcs_number} 的接入节点超出负荷矩阵范围")
        baseline_net_load[fcs_index] = base[node_index] - pv[node_index]

    vehicle_counts = np.zeros(domain.shape, dtype=int)
    for fcs_raw, period_raw in choices:
        fcs_number = int(fcs_raw)
        period_number = int(period_raw)
        if fcs_number <= 0 or period_number <= 0:
            continue
        if fcs_number > domain.n_fcs or period_number > domain.n_periods:
            raise ValueError(
                "ev_choices 包含超出价格领域的 FCS 或时段编号"
            )
        vehicle_counts[fcs_number - 1, period_number - 1] += 1

    return LoadGuidance(
        baseline_net_load=baseline_net_load,
        fcs_ev_load=vehicle_counts.astype(float) * float(charging_power),
    )


def evaluate_sp(
    chromosome: np.ndarray,
    domain: PriceDomain,
    prev_vi2: np.ndarray | None = None,
    prev_theta: np.ndarray | None = None,
    iteration: int | None = None,
    operator_pair: str | None = None,
) -> SpEvaluation:
    """求解固定电价 SP 并返回目标值与 D5 负荷引导数据。

    逻辑：惰性导入 SP，解码固定价格并静默求解；有限目标下从同次求解的
    EV 选择构建 LoadGuidance，非有限目标返回正无穷且不生成引导数据。
    输入：价格染色体、领域、可选潮流线性化参考矩阵，以及用于 IIS 文件
    追踪的可选迭代号和算子组合。
    输出：SpEvaluation，绑定适应度与同一 SP 解的可选负荷引导。
    业务目的：为后续 ALNS 维护当前已接受解的 D5 状态提供原子评价结果，
    并让不可行 SP 的 IIS 文件能够定位到具体搜索步骤。
    """
    from models.sp import FCS_to_node, Pn, base_load, pv_power, sp_solver

    _, fixed_prices = decode_chromosome(chromosome, domain)
    with redirect_stdout(StringIO()):
        result = sp_solver(
            fixed_prices=fixed_prices,
            prev_vi2=prev_vi2,
            prev_theta=prev_theta,
            iteration=iteration,
            operator_pair=operator_pair,
        )

    sp_objective = float(result[3])
    if not np.isfinite(sp_objective):
        return SpEvaluation(
            fitness=float("inf"),
            guidance=None,
            ev_choices=None,
        )

    ev_choices = np.asarray(result[1])
    guidance = _build_load_guidance(
        ev_choices=ev_choices,
        domain=domain,
        base_load=base_load,
        pv_power=pv_power,
        fcs_to_node=FCS_to_node,
        charging_power=float(Pn),
    )
    return SpEvaluation(
        fitness=sp_objective,
        guidance=guidance,
        ev_choices=ev_choices,
    )


def evaluate_sp_fitness(
    chromosome: np.ndarray,
    domain: PriceDomain,
    prev_vi2: np.ndarray | None = None,
    prev_theta: np.ndarray | None = None,
) -> float:
    """返回固定电价 SP 的标量适应度。

    逻辑：委托详细评价入口执行一次 SP 求解，仅提取适应度以保持原调用协议。
    输入：价格染色体、价格领域及可选潮流线性化参考矩阵。
    输出：float，SP 全天发电成本或正无穷。
    业务目的：兼容现有 SA 求解器，同时复用包含 D5 数据的统一评价过程。
    """
    return evaluate_sp(
        chromosome,
        domain,
        prev_vi2=prev_vi2,
        prev_theta=prev_theta,
    ).fitness
