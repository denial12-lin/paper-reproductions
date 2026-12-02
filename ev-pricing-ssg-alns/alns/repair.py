"""ALNS 使用的可行动态规划修复算子。"""

from typing import Literal

import numpy as np

from .chromosome import initialize_chromosome
from .destroy import (
    D5_SELECTION_COUNT,
    DestroyedBlock,
    DestroyedFcsRegions,
    LoadGuidedDestroyContext,
)
from .types import PriceDomain


_RepairStrategy = Literal["uniform", "min_distance", "max_distance"]
_State = tuple[int, int, bool]
_Predecessor = tuple[_State | None, int]
_LayerEntry = tuple[int, int, list[_Predecessor]]


def _random_below(rng: np.random.Generator, upper_bound: int) -> int:
    """从任意大的非负整数区间中严格均匀抽取一个整数。

    逻辑：按上界位数生成随机字节，并通过拒绝采样消除模运算偏差。
    输入：NumPy 随机数生成器和正整数上界。
    输出：int，位于 [0, upper_bound) 的均匀随机整数。
    业务目的：支持超过 int64 的可行路径计数，保证 R1 和并列最优路径均匀抽样。
    """
    if upper_bound <= 0:
        raise ValueError("upper_bound 必须是正整数")

    byte_count = max(1, (upper_bound.bit_length() + 7) // 8)
    sample_space = 1 << (8 * byte_count)
    acceptance_limit = sample_space - sample_space % upper_bound
    while True:
        sample = int.from_bytes(rng.bytes(byte_count), "little")
        if sample < acceptance_limit:
            return sample % upper_bound


def _sample_weighted(
    weighted_values: list[tuple[_State | None, int]],
    rng: np.random.Generator,
) -> _State | None:
    """按正整数权重抽取一个状态或起始空前驱。

    逻辑：汇总路径计数，用任意精度均匀整数定位所属权重区间。
    输入：状态与正整数权重列表、NumPy 随机数生成器。
    输出：被抽中的状态；第一层的起始空前驱可返回 None。
    业务目的：按完整可行路径数量回溯，避免局部均匀选择造成路径分布偏差。
    """
    total_weight = sum(weight for _, weight in weighted_values)
    selected_index = _random_below(rng, total_weight)
    for value, weight in weighted_values:
        if selected_index < weight:
            return value
        selected_index -= weight
    raise RuntimeError("加权路径抽样未命中任何状态")


def _extend_layer_entry(
    layer: dict[_State, _LayerEntry],
    state: _State,
    predecessor: _State | None,
    predecessor_count: int,
    candidate_score: int,
    strategy: _RepairStrategy,
) -> None:
    """按修复策略合并到达同一 DP 状态的路径信息。

    逻辑：R1 累加全部路径；R2/R3 仅保留当前状态下最优分数路径，并累计
    同分路径数量及其前驱权重。
    输入：当前层、目标状态、前驱、前驱路径数、候选分数和修复策略。
    输出：None；原地更新当前 DP 层。
    业务目的：共享可行状态图，同时支持均匀、最小距离和最大距离三种修复。
    """
    current = layer.get(state)
    predecessor_entry = (predecessor, predecessor_count)
    if current is None:
        layer[state] = (
            candidate_score,
            predecessor_count,
            [predecessor_entry],
        )
        return

    current_score, current_count, predecessors = current
    if strategy == "uniform":
        layer[state] = (
            current_score,
            current_count + predecessor_count,
            [*predecessors, predecessor_entry],
        )
        return

    is_better = (
        candidate_score < current_score
        if strategy == "min_distance"
        else candidate_score > current_score
    )
    if is_better:
        layer[state] = (
            candidate_score,
            predecessor_count,
            [predecessor_entry],
        )
    elif candidate_score == current_score:
        layer[state] = (
            current_score,
            current_count + predecessor_count,
            [*predecessors, predecessor_entry],
        )


def _select_terminal_states(
    terminal_layer: dict[_State, _LayerEntry],
    target_sum: int,
    strategy: _RepairStrategy,
) -> list[tuple[_State | None, int]]:
    """筛选满足守恒和非原解要求的终点并应用距离目标。

    逻辑：先保留累计和等于目标且已变化的状态；R1 保留全部，R2/R3 再
    筛选最小或最大 L1 分数，最终以完整路径数作为抽样权重。
    输入：末层状态、原破坏位置档位和及修复策略。
    输出：终点状态与正整数路径数列表；没有替代路径时为空。
    业务目的：统一 R1/R2/R3 的最终候选集合和并列路径随机规则。
    """
    candidates = [
        (state, entry)
        for state, entry in terminal_layer.items()
        if state[0] == target_sum and state[2]
    ]
    if not candidates:
        return []
    if strategy != "uniform":
        scores = [entry[0] for _, entry in candidates]
        target_score = (
            min(scores) if strategy == "min_distance" else max(scores)
        )
        candidates = [
            (state, entry)
            for state, entry in candidates
            if entry[0] == target_score
        ]
    return [(state, entry[1]) for state, entry in candidates]


def _repair_one_fcs(
    repaired_matrix: np.ndarray,
    fcs_index: int,
    positions: np.ndarray,
    original_values: np.ndarray,
    target_sum: int,
    domain: PriceDomain,
    rng: np.random.Generator,
    strategy: _RepairStrategy,
) -> None:
    """用统一分层状态图原地修复一个 FCS 的全部破坏位置。

    逻辑：恢复原值作为固定锚点基准，按累计和、末档位和变化标记构建可行
    状态图；统一检查档位、区域内爬坡及区域左右锚点，再按策略对完整路径
    均匀抽样、最小化或最大化 L1 档位距离。没有替代路径时保留原解。
    输入：染色体矩阵、FCS 下标、升序破坏位置、原值、原档位和、领域、RNG
    及修复策略。
    输出：None；原地写入完整可行修复值。
    业务目的：为连续和多区域 R1/R2/R3 提供唯一约束与路径选择实现。
    """
    if strategy not in {"uniform", "min_distance", "max_distance"}:
        raise ValueError(f"未知修复策略: {strategy}")

    row = repaired_matrix[fcs_index]
    row[positions] = original_values
    position_count = int(positions.size)
    layers: list[dict[_State, _LayerEntry]] = []

    for index, position_value in enumerate(positions):
        position = int(position_value)
        continues_region = (
            index > 0 and int(positions[index - 1]) + 1 == position
        )
        ends_region = (
            index == position_count - 1
            or position + 1 != int(positions[index + 1])
        )
        left_anchor = (
            int(row[position - 1])
            if not continues_region and position > 0
            else None
        )
        right_anchor = (
            int(row[position + 1])
            if ends_region and position + 1 < domain.n_periods
            else None
        )
        previous_states: list[_State | None] = (
            [None] if index == 0 else list(layers[-1])
        )
        current_layer: dict[_State, _LayerEntry] = {}

        for previous_state in previous_states:
            if previous_state is None:
                previous_sum = 0
                previous_value = None
                was_different = False
                previous_score = 0
                previous_count = 1
            else:
                previous_sum, previous_value, was_different = previous_state
                previous_entry = layers[-1][previous_state]
                previous_score = previous_entry[0]
                previous_count = previous_entry[1]

            for value in range(domain.min_offset, domain.max_offset + 1):
                if (
                    continues_region
                    and previous_value is not None
                    and abs(value - previous_value) > domain.ramp_limit
                ):
                    continue
                if (
                    not continues_region
                    and left_anchor is not None
                    and abs(value - left_anchor) > domain.ramp_limit
                ):
                    continue
                if (
                    right_anchor is not None
                    and abs(value - right_anchor) > domain.ramp_limit
                ):
                    continue

                cumulative_sum = previous_sum + value
                remaining = position_count - index - 1
                minimum_reachable = (
                    cumulative_sum + domain.min_offset * remaining
                )
                maximum_reachable = (
                    cumulative_sum + domain.max_offset * remaining
                )
                if not minimum_reachable <= target_sum <= maximum_reachable:
                    continue

                distance = abs(value - int(original_values[index]))
                candidate_score = (
                    0
                    if strategy == "uniform"
                    else previous_score + distance
                )
                state = (
                    cumulative_sum,
                    value,
                    was_different or distance > 0,
                )
                _extend_layer_entry(
                    current_layer,
                    state,
                    previous_state,
                    previous_count,
                    candidate_score,
                    strategy,
                )

        layers.append(current_layer)

    if not layers:
        raise RuntimeError("修复状态图缺少位置层")
    terminal_states = _select_terminal_states(
        layers[-1],
        target_sum,
        strategy,
    )
    if not terminal_states:
        return

    selected_state = _sample_weighted(terminal_states, rng)
    if selected_state is None:
        raise RuntimeError("修复终点不能是空前驱")
    repaired_values = np.empty(position_count, dtype=int)
    for index in range(position_count - 1, -1, -1):
        repaired_values[index] = selected_state[1]
        predecessors = layers[index][selected_state][2]
        predecessor = _sample_weighted(predecessors, rng)
        if index == 0:
            if predecessor is not None:
                raise RuntimeError("修复首层前驱必须为空")
            break
        if predecessor is None:
            raise RuntimeError("修复路径缺少前驱状态")
        selected_state = predecessor

    row[positions] = repaired_values


def _validate_contiguous_context(
    context: DestroyedBlock,
    domain: PriceDomain,
) -> tuple[np.ndarray, np.ndarray]:
    """校验连续块上下文并展开破坏位置和原值。

    逻辑：检查 FCS、块边界、整数原值、档位范围和目标和一致性。
    输入：连续块破坏上下文和价格领域。
    输出：tuple[np.ndarray, np.ndarray]，连续时段下标及对应原始整数值。
    业务目的：将 D1/D2 上下文规范化为统一修复内核输入。
    """
    integer_fields = {
        "fcs_index": context.fcs_index,
        "start": context.start,
        "original_sum": context.original_sum,
    }
    for name, value in integer_fields.items():
        if isinstance(value, (bool, np.bool_)) or not isinstance(
            value,
            (int, np.integer),
        ):
            raise TypeError(f"破坏上下文中的 {name} 必须是整数")

    fcs_index = int(context.fcs_index)
    start = int(context.start)
    target_sum = int(context.original_sum)
    original_values = np.asarray(context.original_block)
    if not np.issubdtype(original_values.dtype, np.integer):
        raise TypeError("破坏上下文中的原始块必须是整数")
    if original_values.ndim != 1 or original_values.size < 1:
        raise ValueError("破坏上下文中的原始块必须是一维非空数组")

    block_length = int(original_values.size)
    end = start + block_length
    if (
        not 0 <= fcs_index < domain.n_fcs
        or start < 0
        or end > domain.n_periods
    ):
        raise ValueError("破坏上下文中的 FCS 或时段范围无效")
    if int(np.sum(original_values)) != target_sum:
        raise ValueError("破坏上下文中的原始块与目标档位和不一致")
    if np.any(original_values < domain.min_offset) or np.any(
        original_values > domain.max_offset
    ):
        raise ValueError("破坏上下文中的原始块超出价格档位范围")
    return (
        np.arange(start, end, dtype=int),
        original_values.astype(int, copy=False),
    )


def _repair_contiguous(
    destroyed_chromosome: np.ndarray,
    context: DestroyedBlock,
    domain: PriceDomain,
    rng: np.random.Generator,
    strategy: _RepairStrategy,
) -> np.ndarray:
    """按指定策略修复连续块并返回完整可行染色体。

    逻辑：校验待修复染色体和连续上下文，委托统一单 FCS 状态图修复，最后
    使用领域初始化入口验证完整染色体。
    输入：待修复染色体、连续块上下文、价格领域、RNG 和内部策略。
    输出：np.ndarray，满足全部价格约束的一维整数染色体。
    业务目的：共享 D1/D2 对应 R1/R2/R3 的输入处理和最终验证。
    """
    destroyed = np.asarray(destroyed_chromosome)
    if not np.issubdtype(destroyed.dtype, np.integer):
        raise TypeError("destroyed_chromosome 必须是整数染色体")
    if destroyed.size != domain.size:
        raise ValueError(
            "destroyed_chromosome 长度必须为 "
            f"{domain.size}，当前为 {destroyed.size}"
        )

    positions, original_values = _validate_contiguous_context(context, domain)
    repaired_matrix = destroyed.astype(int, copy=True).reshape(domain.shape)
    _repair_one_fcs(
        repaired_matrix,
        context.fcs_index,
        positions,
        original_values,
        context.original_sum,
        domain,
        rng,
        strategy,
    )
    return initialize_chromosome(repaired_matrix.reshape(-1), domain)


def repair_random_feasible(
    destroyed_chromosome: np.ndarray,
    context: DestroyedBlock,
    domain: PriceDomain,
    rng: np.random.Generator,
) -> np.ndarray:
    """R1：从 D1/D2 连续块的完整可行替代路径中均匀随机修复。

    逻辑：统一状态图统计完整路径数，并按路径数加权回溯；无替代路径时恢复
    原块。修复后保持原块档位和、完整爬坡约束及未破坏位置不变。
    输入：待修复染色体、连续块上下文、价格领域和随机数生成器。
    输出：np.ndarray，满足全部价格约束的一维整数染色体副本。
    业务目的：为 D1/D2 提供无路径偏差的随机可行邻域候选解。
    """
    return _repair_contiguous(
        destroyed_chromosome,
        context,
        domain,
        rng,
        "uniform",
    )


def repair_min_distance(
    destroyed_chromosome: np.ndarray,
    context: DestroyedBlock,
    domain: PriceDomain,
    rng: np.random.Generator,
) -> np.ndarray:
    """R2：以最小非零 L1 档位距离修复 D1/D2 连续块。

    逻辑：在全部可行替代路径中最小化相对原块的 L1 档位距离，并在并列
    最优完整路径中均匀随机；无替代路径时恢复原块。
    输入：待修复染色体、连续块上下文、价格领域和随机数生成器。
    输出：np.ndarray，满足全部价格约束的一维整数染色体副本。
    业务目的：生成改动幅度最小的精细局部搜索候选解。
    """
    return _repair_contiguous(
        destroyed_chromosome,
        context,
        domain,
        rng,
        "min_distance",
    )


def repair_max_distance(
    destroyed_chromosome: np.ndarray,
    context: DestroyedBlock,
    domain: PriceDomain,
    rng: np.random.Generator,
) -> np.ndarray:
    """R3：以最大 L1 档位距离修复 D1/D2 连续块。

    逻辑：在全部可行替代路径中最大化相对原块的 L1 档位距离，并在并列
    最优完整路径中均匀随机；无替代路径时恢复原块。
    输入：待修复染色体、连续块上下文、价格领域和随机数生成器。
    输出：np.ndarray，满足全部价格约束的一维整数染色体副本。
    业务目的：生成跨度最大的多样化邻域候选解以增强跳出局部最优能力。
    """
    return _repair_contiguous(
        destroyed_chromosome,
        context,
        domain,
        rng,
        "max_distance",
    )


def _validate_fcs_regions(
    context: DestroyedFcsRegions,
    domain: PriceDomain,
) -> tuple[np.ndarray, np.ndarray]:
    """校验单个 FCS 的多区域上下文并展开破坏位置与原值。

    逻辑：检查 FCS、区域顺序、边界、非重叠间隔、整数原值和聚合档位和，
    再按时段顺序展开全部破坏位置及其原始值。
    输入：单 FCS 多区域上下文和价格领域。
    输出：tuple[np.ndarray, np.ndarray]，破坏时段下标及对应原始整数值。
    业务目的：为联合 DP 提供无歧义、不能依赖零占位推断的修复坐标。
    """
    if isinstance(context.fcs_index, (bool, np.bool_)) or not isinstance(
        context.fcs_index,
        (int, np.integer),
    ):
        raise TypeError("多区域上下文中的 FCS 下标必须是整数")
    if isinstance(context.original_sum, (bool, np.bool_)) or not isinstance(
        context.original_sum,
        (int, np.integer),
    ):
        raise TypeError("多区域上下文中的目标档位和必须是整数")
    if not 0 <= context.fcs_index < domain.n_fcs:
        raise ValueError("多区域上下文中的 FCS 下标无效")
    if not context.regions:
        raise ValueError("多区域上下文至少需要一个破坏区域")

    positions: list[int] = []
    original_values: list[int] = []
    previous_end: int | None = None
    for region in context.regions:
        if isinstance(region.start, (bool, np.bool_)) or not isinstance(
            region.start,
            (int, np.integer),
        ):
            raise TypeError("多区域上下文中的区域起点必须是整数")
        values = np.asarray(region.original_values)
        if not np.issubdtype(values.dtype, np.integer):
            raise TypeError("多区域上下文中的原始值必须是整数")
        if values.ndim != 1 or values.size < 1:
            raise ValueError("多区域上下文中的原始值必须是一维非空数组")
        if region.start < 0 or region.end > domain.n_periods:
            raise ValueError("多区域上下文中的时段范围无效")
        if previous_end is not None and region.start <= previous_end:
            raise ValueError("多区域上下文中的区域必须按顺序排列且互不相邻")

        positions.extend(range(region.start, region.end))
        original_values.extend(int(value) for value in values)
        previous_end = region.end

    position_array = np.asarray(positions, dtype=int)
    original_array = np.asarray(original_values, dtype=int)
    if int(np.sum(original_array)) != context.original_sum:
        raise ValueError("多区域原始值与目标档位和不一致")
    if np.any(original_array < domain.min_offset) or np.any(
        original_array > domain.max_offset
    ):
        raise ValueError("多区域上下文中的原始值超出价格档位范围")
    return position_array, original_array


def _repair_regions(
    destroyed_chromosome: np.ndarray,
    contexts: tuple[DestroyedFcsRegions, ...],
    domain: PriceDomain,
    rng: np.random.Generator,
    strategy: _RepairStrategy,
) -> np.ndarray:
    """按指定策略修复多 FCS、多区域破坏结果。

    逻辑：校验待修复染色体和按 FCS 排序的唯一上下文，逐个 FCS 将全部
    破坏区域联合送入统一状态图，分别保持各自聚合档位和，最后完整校验。
    输入：待修复染色体、多区域上下文、价格领域、RNG 和内部修复策略。
    输出：np.ndarray，满足全部价格约束的一维整数染色体。
    业务目的：共享 D3/D4 对应 R1/R2/R3 的多区域调度与守恒边界。
    """
    destroyed = np.asarray(destroyed_chromosome)
    if not np.issubdtype(destroyed.dtype, np.integer):
        raise TypeError("destroyed_chromosome 必须是整数染色体")
    if destroyed.size != domain.size:
        raise ValueError(
            "destroyed_chromosome 长度必须为 "
            f"{domain.size}，当前为 {destroyed.size}"
        )
    if not contexts:
        raise ValueError("多区域修复至少需要一个 FCS 上下文")

    fcs_indices = [context.fcs_index for context in contexts]
    if len(set(fcs_indices)) != len(fcs_indices):
        raise ValueError("同一个 FCS 只能出现一个多区域修复上下文")
    if fcs_indices != sorted(fcs_indices):
        raise ValueError("多区域修复上下文必须按 FCS 下标排序")

    repaired_matrix = destroyed.astype(int, copy=True).reshape(domain.shape)
    for context in contexts:
        positions, original_values = _validate_fcs_regions(context, domain)
        _repair_one_fcs(
            repaired_matrix,
            context.fcs_index,
            positions,
            original_values,
            context.original_sum,
            domain,
            rng,
            strategy,
        )
    return initialize_chromosome(repaired_matrix.reshape(-1), domain)


def repair_random_feasible_regions(
    destroyed_chromosome: np.ndarray,
    contexts: tuple[DestroyedFcsRegions, ...],
    domain: PriceDomain,
    rng: np.random.Generator,
) -> np.ndarray:
    """R1：从 D3/D4 多区域完整可行替代路径中均匀随机修复。

    逻辑：每个 FCS 联合其全部破坏区域统计完整路径数并按路径数回溯，分别
    保持聚合档位和；无替代路径时对应 FCS 恢复原值。
    输入：待修复染色体、多区域上下文元组、价格领域和随机数生成器。
    输出：np.ndarray，满足档位、守恒和全时段相邻变化约束的一维染色体。
    业务目的：为 D3/D4 提供无路径偏差的随机可行修复候选解。
    """
    return _repair_regions(
        destroyed_chromosome,
        contexts,
        domain,
        rng,
        "uniform",
    )


def repair_min_distance_regions(
    destroyed_chromosome: np.ndarray,
    contexts: tuple[DestroyedFcsRegions, ...],
    domain: PriceDomain,
    rng: np.random.Generator,
) -> np.ndarray:
    """R2：以每个 FCS 最小非零 L1 距离修复 D3/D4 多区域破坏。

    逻辑：每个 FCS 在其全部破坏区域的可行替代路径中独立最小化 L1 档位
    距离，并在并列最优完整路径中均匀随机；无替代路径时恢复原值。
    输入：待修复染色体、多区域上下文元组、价格领域和随机数生成器。
    输出：np.ndarray，满足档位、守恒和全时段相邻变化约束的一维染色体。
    业务目的：为 D3/D4 生成每站改动幅度最小的精细搜索候选解。
    """
    return _repair_regions(
        destroyed_chromosome,
        contexts,
        domain,
        rng,
        "min_distance",
    )


def repair_max_distance_regions(
    destroyed_chromosome: np.ndarray,
    contexts: tuple[DestroyedFcsRegions, ...],
    domain: PriceDomain,
    rng: np.random.Generator,
) -> np.ndarray:
    """R3：以每个 FCS 最大 L1 距离修复 D3/D4 多区域破坏。

    逻辑：每个 FCS 在其全部破坏区域的可行替代路径中独立最大化 L1 档位
    距离，并在并列最优完整路径中均匀随机；无替代路径时恢复原值。
    输入：待修复染色体、多区域上下文元组、价格领域和随机数生成器。
    输出：np.ndarray，满足档位、守恒和全时段相邻变化约束的一维染色体。
    业务目的：为 D3/D4 生成每站跨度最大的多样化搜索候选解。
    """
    return _repair_regions(
        destroyed_chromosome,
        contexts,
        domain,
        rng,
        "max_distance",
    )


def _validate_load_guided_context(
    context: LoadGuidedDestroyContext,
    domain: PriceDomain,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """校验并按时段展开 D5 的 R4 修复上下文。

    逻辑：检查 FCS、目标和、高低时段及原档位的类型、数量、范围和唯一性，
    再将六个位置按时段升序排列并对齐原值和高负荷标签。
    输入：D5 产生的 LoadGuidedDestroyContext 和价格领域。
    输出：时段下标、原始档位和高负荷布尔标签三个对齐的一维数组。
    业务目的：为 R4 提供不能依赖零占位推断的可靠稀疏修复坐标。
    """
    integer_fields = {
        "fcs_index": context.fcs_index,
        "original_sum": context.original_sum,
    }
    for name, value in integer_fields.items():
        if isinstance(value, (bool, np.bool_)) or not isinstance(
            value,
            (int, np.integer),
        ):
            raise TypeError(f"R4 上下文中的 {name} 必须是整数")
    if not 0 <= context.fcs_index < domain.n_fcs:
        raise ValueError("R4 上下文中的 FCS 下标无效")

    high_periods = tuple(context.high_periods)
    low_periods = tuple(context.low_periods)
    high_offsets = tuple(context.original_high_offsets)
    low_offsets = tuple(context.original_low_offsets)
    if (
        len(high_periods) != D5_SELECTION_COUNT
        or len(high_offsets) != D5_SELECTION_COUNT
    ):
        raise ValueError(
            f"R4 高负荷时段和原档位必须各有 {D5_SELECTION_COUNT} 个"
        )
    if (
        len(low_periods) != D5_SELECTION_COUNT
        or len(low_offsets) != D5_SELECTION_COUNT
    ):
        raise ValueError(
            f"R4 低负荷时段和原档位必须各有 {D5_SELECTION_COUNT} 个"
        )

    entries: list[tuple[int, int, bool]] = []
    for role, periods, offsets in (
        ("高负荷", high_periods, high_offsets),
        ("低负荷", low_periods, low_offsets),
    ):
        for period, offset in zip(periods, offsets):
            if isinstance(period, (bool, np.bool_)) or not isinstance(
                period,
                (int, np.integer),
            ):
                raise TypeError(f"R4 {role}时段必须是整数")
            if isinstance(offset, (bool, np.bool_)) or not isinstance(
                offset,
                (int, np.integer),
            ):
                raise TypeError(f"R4 {role}原档位必须是整数")
            period_value = int(period)
            offset_value = int(offset)
            if not 0 <= period_value < domain.n_periods:
                raise ValueError(f"R4 {role}时段超出价格领域")
            if not domain.min_offset <= offset_value <= domain.max_offset:
                raise ValueError(f"R4 {role}原档位超出价格领域")
            entries.append((period_value, offset_value, role == "高负荷"))

    positions = [entry[0] for entry in entries]
    if len(set(positions)) != len(positions):
        raise ValueError("R4 高低负荷时段必须互不重复")
    if sum(entry[1] for entry in entries) != context.original_sum:
        raise ValueError("R4 原始档位与目标档位和不一致")

    entries.sort(key=lambda entry: entry[0])
    return (
        np.asarray([entry[0] for entry in entries], dtype=int),
        np.asarray([entry[1] for entry in entries], dtype=int),
        np.asarray([entry[2] for entry in entries], dtype=bool),
    )


def _sample_load_guided_offsets(
    row: np.ndarray,
    positions: np.ndarray,
    original_offsets: np.ndarray,
    is_high: np.ndarray,
    target_sum: int,
    domain: PriceDomain,
    rng: np.random.Generator,
    *,
    strict: bool,
) -> np.ndarray | None:
    """在单个方向阶段中回溯并均匀抽取一个 R4 可行赋值。

    逻辑：为六个稀疏位置构造严格或放宽候选档位，按时段递归赋值；使用
    剩余候选和范围与完整相邻边剪枝，并通过蓄水池抽样保留一个完整候选。
    输入：恢复后的 FCS 行、修复坐标与原值、高负荷标签、目标和、领域、RNG
    及 strict 阶段标记。
    输出：一个可行档位数组；当前阶段没有正向替代解时返回 None。
    业务目的：无需外部求解器或保存全部组合，为 R4 生成随机定向可行解。
    """
    position_to_index = {
        int(position): index for index, position in enumerate(positions)
    }
    candidate_values: list[tuple[int, ...]] = []
    for original_value, high_role in zip(original_offsets, is_high):
        original = int(original_value)
        if strict and bool(high_role):
            values = tuple(range(original, domain.max_offset + 1))
        elif strict:
            values = tuple(range(domain.min_offset, original + 1))
        else:
            values = tuple(range(domain.min_offset, domain.max_offset + 1))
        candidate_values.append(values)

    position_count = int(positions.size)
    remaining_minimum = np.zeros(position_count + 1, dtype=int)
    remaining_maximum = np.zeros(position_count + 1, dtype=int)
    remaining_high_delta_maximum = np.zeros(position_count + 1, dtype=int)
    for index in range(position_count - 1, -1, -1):
        remaining_minimum[index] = (
            remaining_minimum[index + 1] + min(candidate_values[index])
        )
        remaining_maximum[index] = (
            remaining_maximum[index + 1] + max(candidate_values[index])
        )
        remaining_high_delta_maximum[index] = (
            remaining_high_delta_maximum[index + 1]
            + (
                max(candidate_values[index]) - int(original_offsets[index])
                if bool(is_high[index])
                else 0
            )
        )

    assignments = np.empty(position_count, dtype=int)
    selected: np.ndarray | None = None
    candidate_count = 0

    def search(index: int, assigned_sum: int, high_delta_sum: int) -> None:
        """递归枚举可达且满足已知相邻约束的部分赋值。"""
        nonlocal candidate_count, selected
        if index == position_count:
            if assigned_sum != target_sum or high_delta_sum <= 0:
                return
            candidate_count += 1
            if candidate_count == 1 or int(
                rng.integers(0, candidate_count)
            ) == 0:
                selected = assignments.copy()
            return

        position = int(positions[index])
        for value in candidate_values[index]:
            if position > 0:
                left_index = position_to_index.get(position - 1)
                left_value = (
                    int(assignments[left_index])
                    if left_index is not None and left_index < index
                    else int(row[position - 1])
                )
                if abs(value - left_value) > domain.ramp_limit:
                    continue

            if position + 1 < domain.n_periods:
                right_index = position_to_index.get(position + 1)
                if right_index is None:
                    if abs(value - int(row[position + 1])) > domain.ramp_limit:
                        continue
                elif right_index < index:
                    if abs(value - int(assignments[right_index])) > domain.ramp_limit:
                        continue

            next_sum = assigned_sum + value
            minimum_reachable = next_sum + int(remaining_minimum[index + 1])
            maximum_reachable = next_sum + int(remaining_maximum[index + 1])
            if not minimum_reachable <= target_sum <= maximum_reachable:
                continue

            assignments[index] = value
            next_high_delta = high_delta_sum
            if bool(is_high[index]):
                next_high_delta += value - int(original_offsets[index])
            if (
                next_high_delta
                + int(remaining_high_delta_maximum[index + 1])
                <= 0
            ):
                continue
            search(index + 1, next_sum, next_high_delta)

    search(0, 0, 0)
    return selected


def repair_load_guided(
    destroyed_chromosome: np.ndarray,
    context: LoadGuidedDestroyContext,
    domain: PriceDomain,
    rng: np.random.Generator,
) -> np.ndarray:
    """R4：定向修复 D5 产生的单 FCS 高低负荷稀疏位置。

    逻辑：从上下文恢复原始可行解，先搜索高位不降且低位不升的严格方向解；
    无解时允许个别位置逆向，但要求高位聚合档位严格增加；仍无解则恢复原解。
    两阶段均以固定破坏档位和、档位边界及完整相邻时段爬坡约束剪枝。
    输入：D5 破坏染色体、负荷引导上下文、价格领域和统一 RNG。
    输出：完整可行的一维整数染色体；无正向替代解时为原解副本。
    业务目的：提高高综合负荷时段电价并降低低综合负荷时段电价，引导削峰。
    """
    destroyed = np.asarray(destroyed_chromosome)
    if not np.issubdtype(destroyed.dtype, np.integer):
        raise TypeError("destroyed_chromosome 必须是整数染色体")
    if destroyed.size != domain.size:
        raise ValueError(
            "destroyed_chromosome 长度必须为 "
            f"{domain.size}，当前为 {destroyed.size}"
        )

    positions, original_offsets, is_high = _validate_load_guided_context(
        context,
        domain,
    )
    restored_matrix = destroyed.astype(int, copy=True).reshape(domain.shape)
    restored_matrix[context.fcs_index, positions] = original_offsets
    original_chromosome = initialize_chromosome(
        restored_matrix.reshape(-1),
        domain,
    )
    original_matrix = original_chromosome.reshape(domain.shape)
    row = original_matrix[context.fcs_index]

    repaired_offsets = _sample_load_guided_offsets(
        row,
        positions,
        original_offsets,
        is_high,
        context.original_sum,
        domain,
        rng,
        strict=True,
    )
    if repaired_offsets is None:
        repaired_offsets = _sample_load_guided_offsets(
            row,
            positions,
            original_offsets,
            is_high,
            context.original_sum,
            domain,
            rng,
            strict=False,
        )
    if repaired_offsets is None:
        return original_chromosome.copy()

    repaired_matrix = original_matrix.copy()
    repaired_matrix[context.fcs_index, positions] = repaired_offsets
    return initialize_chromosome(repaired_matrix.reshape(-1), domain)
