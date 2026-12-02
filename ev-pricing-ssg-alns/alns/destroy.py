"""ALNS 使用的单 FCS 连续块破坏算子。"""

from dataclasses import dataclass
from itertools import combinations

import numpy as np

from .chromosome import initialize_chromosome
from .types import LoadGuidance, PriceDomain

DEFAULT_DESTROY_BLOCK_LENGTH = 4
D2_DESTROY_BLOCK_LENGTH_MIN = 8
D2_DESTROY_BLOCK_LENGTH_MAX = 12
# D3 默认同时破坏的 FCS 数量；调用方可通过 fcs_count 覆盖。
D3_FCS_COUNT = 2
# D3 默认公共连续块长度，单位为时段；调用方可通过 block_length 覆盖。
D3_BLOCK_LENGTH = 4
# D4 默认在单个 FCS 中选择的非连续区域数量。
D4_REGION_COUNT = 3
# D4 每个破坏区域的默认连续时段数。
D4_REGION_LENGTH = 2
# D4 相邻破坏区域之间至少保留的未破坏时段数。
D4_MINIMUM_GAP = 1
# D5 在高、低综合评分端分别纳入候选池的时段比例。
D5_POOL_RATIO = 0.2
# D5 从高、低候选池中分别无放回选择的时段数。
D5_SELECTION_COUNT = 3
# D5 基础净负荷与 FCS 车辆充电负荷的固定评分权重。
D5_BASE_LOAD_WEIGHT = 0.4
D5_EV_LOAD_WEIGHT = 0.6


@dataclass(frozen=True)
class DestroyedBlock:
    """描述一次连续时段块破坏所需的最小修复上下文。

    逻辑：保存被破坏块的位置、原始整数值和原始档位和，字段引用不可变。
    输入：FCS 下标、起始时段、原始整数档位块和原始块档位和。
    输出：由 destroy_contiguous_block() 创建并传给修复算子的上下文。
    业务目的：隔离邻域选择信息与染色体，使修复过程无需访问 SP。
    """

    fcs_index: int
    start: int
    original_block: np.ndarray
    original_sum: int


def destroy_contiguous_block(
    chromosome: np.ndarray,
    domain: PriceDomain,
    rng: np.random.Generator,
    block_length: int | None = None,
) -> tuple[np.ndarray, DestroyedBlock]:
    """随机选择一个 FCS 的连续时段块并生成待修复染色体。

    逻辑：严格校验完整染色体后，依次随机选择 FCS 与合法起点，将目标块
    置零，同时保存修复所需的原块及其档位和；RNG 调用顺序与原 SA 一致。
    输入：染色体、价格领域、随机数生成器和可选破坏块长度。
    输出：tuple[np.ndarray, DestroyedBlock]，待修复副本与修复上下文。
    业务目的：在不修改当前解的前提下生成原 SA 的连续块邻域。
    """
    length = DEFAULT_DESTROY_BLOCK_LENGTH if block_length is None else block_length
    if not isinstance(length, (int, np.integer)):
        raise TypeError("block_length 必须是整数")
    length = int(length)
    if length < 1 or length > domain.n_periods:
        raise ValueError(
            f"block_length 必须位于 [1, {domain.n_periods}] 区间"
        )

    source = initialize_chromosome(chromosome, domain)
    matrix = source.reshape(domain.shape).copy()
    fcs_index = int(rng.integers(0, domain.n_fcs))
    start = int(rng.integers(0, domain.n_periods - length + 1))
    end = start + length

    original_block = matrix[fcs_index, start:end].copy()
    original_block.setflags(write=False)
    context = DestroyedBlock(
        fcs_index=fcs_index,
        start=start,
        original_block=original_block,
        original_sum=int(np.sum(original_block)),
    )
    matrix[fcs_index, start:end] = 0
    return matrix.reshape(-1), context


def destroy_long_contiguous_block(
    chromosome: np.ndarray,
    domain: PriceDomain,
    rng: np.random.Generator,
) -> tuple[np.ndarray, DestroyedBlock]:
    """D2：随机破坏单个 FCS 中长度为 8～12 的连续时段块。

    逻辑：在领域允许范围内随机选择 8～12 的连续块长度，再复用连续块破坏
    基础能力随机选择 FCS 和合法起点，将对应价格档位置零，并保留修复上下文。
    输入：chromosome 为完整可行染色体，domain 为价格领域，rng 为随机数生成器。
    输出：tuple[np.ndarray, DestroyedBlock]，待修复染色体及其破坏上下文。
    业务目的：动态调整单次时域搜索范围，增强 ALNS 邻域的多样性。
    """
    if domain.n_periods < D2_DESTROY_BLOCK_LENGTH_MIN:
        raise ValueError(
            "D2 破坏算子要求时段数不少于 "
            f"{D2_DESTROY_BLOCK_LENGTH_MIN}"
        )

    max_length = min(D2_DESTROY_BLOCK_LENGTH_MAX, domain.n_periods)
    block_length = int(
        rng.integers(D2_DESTROY_BLOCK_LENGTH_MIN, max_length + 1)
    )
    return destroy_contiguous_block(
        chromosome,
        domain,
        rng,
        block_length=block_length,
    )


@dataclass(frozen=True)
class DestroyedRegion:
    """描述同一 FCS 中一个连续破坏区域。

    逻辑：保存区域起点和破坏前的整数档位，区域终点由原值长度推导。
    输入：区域起始时段和破坏前的整数档位数组。
    输出：由 D3、D4 创建并交给多区域修复算子的不可变区域上下文。
    业务目的：显式标识合法零档位也可能出现的破坏位置，避免依赖占位值判断。
    """

    start: int  # 区域首个被破坏时段的零基下标。
    original_values: np.ndarray  # 该连续区域破坏前的整数价格档位副本。

    @property
    def end(self) -> int:
        """返回破坏区域的右开区间终点。"""
        return self.start + int(self.original_values.size)


@dataclass(frozen=True)
class DestroyedFcsRegions:
    """描述一个 FCS 中需要联合修复的全部破坏区域。

    逻辑：按时段顺序保存互不重叠的区域，并记录全部破坏档位的聚合原始和。
    输入：FCS 下标、破坏区域元组和这些区域原值的整数总和。
    输出：D3、D4 的单 FCS 修复上下文。
    业务目的：使 D4 的非连续区域能够在保持均值不变时交换档位调整量。
    """

    fcs_index: int  # 受影响 FCS 在染色体矩阵中的零基行下标。
    regions: tuple[DestroyedRegion, ...]  # 按起始时段升序排列的破坏区域。
    original_sum: int  # 该 FCS 所有破坏位置在破坏前的整数档位总和。


def _build_fcs_context(
    matrix: np.ndarray,
    fcs_index: int,
    starts: tuple[int, ...],
    region_length: int,
) -> DestroyedFcsRegions:
    """从染色体矩阵构造一个 FCS 的只读多区域破坏上下文。

    逻辑：依次复制各区域原值、冻结数组内容，并聚合全部区域的整数档位和。
    参数：
        matrix：形状为 ``domain.shape`` 的完整整数染色体矩阵；只读取，不修改。
        fcs_index：待构造上下文的 FCS 零基行下标。
        starts：按时段升序排列的区域起点元组，各区域不得重叠。
        region_length：所有区域统一包含的连续时段数。
    输出：DestroyedFcsRegions，不修改输入矩阵。
    业务目的：统一 D3、D4 的上下文构造口径并保留准确修复目标。
    """
    regions: list[DestroyedRegion] = []
    original_sum = 0
    for start in starts:
        original_values = matrix[
            fcs_index,
            start:start + region_length,
        ].copy()
        original_values.setflags(write=False)
        regions.append(
            DestroyedRegion(
                start=start,
                original_values=original_values,
            )
        )
        original_sum += int(np.sum(original_values))

    return DestroyedFcsRegions(
        fcs_index=fcs_index,
        regions=tuple(regions),
        original_sum=original_sum,
    )


def destroy_same_period_across_fcs(
    chromosome: np.ndarray,
    domain: PriceDomain,
    rng: np.random.Generator,
    fcs_count: int | np.integer = D3_FCS_COUNT,
    block_length: int | np.integer = D3_BLOCK_LENGTH,
) -> tuple[np.ndarray, tuple[DestroyedFcsRegions, ...]]:
    """D3：破坏多个 FCS 在同一连续时段内的价格档位。

    逻辑：无放回选择 FCS 并生成一个公共起点，保存每个 FCS 的原块及独立
    档位和，再将所有对应区域置零；上下文按 FCS 下标排序以固定修复顺序。
    参数：
        chromosome：长度为 ``domain.size`` 的完整可行整数染色体。
        domain：定义 FCS 数、时段数、档位边界和爬坡限制的价格领域。
        rng：负责无放回选择 FCS 和抽取公共起点的 NumPy 随机数生成器。
        fcs_count：同时参与破坏的 FCS 数量，取值范围为
            ``[1, domain.n_fcs]``。
        block_length：每个选中 FCS 使用的公共连续块长度，单位为时段，
            取值范围为 ``[1, domain.n_periods]``。
    输出：待修复一维染色体及每个受影响 FCS 的多区域上下文元组。
    业务目的：搜索多个充电站在相同时段的协同定价邻域。
    """
    if isinstance(fcs_count, (bool, np.bool_)) or not isinstance(
        fcs_count,
        (int, np.integer),
    ):
        raise TypeError("fcs_count 必须是整数")
    if isinstance(block_length, (bool, np.bool_)) or not isinstance(
        block_length,
        (int, np.integer),
    ):
        raise TypeError("block_length 必须是整数")
    fcs_count = int(fcs_count)
    block_length = int(block_length)
    if fcs_count < 1 or fcs_count > domain.n_fcs:
        raise ValueError(f"fcs_count 必须位于 [1, {domain.n_fcs}] 区间")
    if block_length < 1 or block_length > domain.n_periods:
        raise ValueError(
            f"block_length 必须位于 [1, {domain.n_periods}] 区间"
        )

    source = initialize_chromosome(chromosome, domain)
    matrix = source.reshape(domain.shape).copy()
    selected_fcs = np.sort(
        rng.choice(domain.n_fcs, size=fcs_count, replace=False)
    )
    start = int(rng.integers(0, domain.n_periods - block_length + 1))

    contexts = tuple(
        _build_fcs_context(
            matrix,
            int(fcs_index),
            (start,),
            block_length,
        )
        for fcs_index in selected_fcs
    )
    for context in contexts:
        matrix[
            context.fcs_index,
            start:start + block_length,
        ] = 0
    return matrix.reshape(-1), contexts


def destroy_disjoint_regions(
    chromosome: np.ndarray,
    domain: PriceDomain,
    rng: np.random.Generator,
    region_count: int | np.integer = D4_REGION_COUNT,
    region_length: int | np.integer = D4_REGION_LENGTH,
    minimum_gap: int | np.integer = D4_MINIMUM_GAP,
) -> tuple[np.ndarray, tuple[DestroyedFcsRegions, ...]]:
    """D4：破坏单个 FCS 中多个互不相邻的连续短区域。

    逻辑：随机选择一个 FCS，再从全部满足间隔要求的区域起点组合中随机选择
    一组，保存联合档位和后将对应区域置零；不会通过重复试抽寻找合法组合。
    参数：
        chromosome：长度为 ``domain.size`` 的完整可行整数染色体。
        domain：定义 FCS 数、时段数、档位边界和爬坡限制的价格领域。
        rng：负责选择 FCS 和合法区域起点组合的 NumPy 随机数生成器。
        region_count：在选中 FCS 内破坏的非连续区域数量，必须大于 0。
        region_length：每个区域统一包含的连续时段数，必须大于 0。
        minimum_gap：相邻破坏区域之间至少保留的未破坏时段数，必须大于等于 1。
    输出：待修复一维染色体及包含一个 FCS 的多区域上下文元组。
    业务目的：构造可在相距较远时段之间转移档位调整量的非连续邻域。
    """
    integer_parameters = {
        "region_count": region_count,
        "region_length": region_length,
        "minimum_gap": minimum_gap,
    }
    for name, value in integer_parameters.items():
        if isinstance(value, (bool, np.bool_)) or not isinstance(
            value,
            (int, np.integer),
        ):
            raise TypeError(f"{name} 必须是整数")
    region_count = int(region_count)
    region_length = int(region_length)
    minimum_gap = int(minimum_gap)
    if region_count < 1:
        raise ValueError("region_count 必须大于 0")
    if region_length < 1:
        raise ValueError("region_length 必须大于 0")
    if minimum_gap < 1:
        raise ValueError("minimum_gap 必须大于等于 1")

    required_periods = (
        region_count * region_length
        + (region_count - 1) * minimum_gap
    )
    if required_periods > domain.n_periods:
        raise ValueError(
            "D4 破坏区域无法放入当前时段范围：至少需要 "
            f"{required_periods} 个时段"
        )

    source = initialize_chromosome(chromosome, domain)
    matrix = source.reshape(domain.shape).copy()
    valid_starts = tuple(
        starts
        for starts in combinations(
            range(domain.n_periods - region_length + 1),
            region_count,
        )
        if all(
            right - left >= region_length + minimum_gap
            for left, right in zip(starts, starts[1:])
        )
    )
    if not valid_starts:
        raise RuntimeError("D4 未找到合法的非连续区域组合")

    fcs_index = int(rng.integers(0, domain.n_fcs))
    starts = valid_starts[int(rng.integers(0, len(valid_starts)))]
    context = _build_fcs_context(
        matrix,
        fcs_index,
        starts,
        region_length,
    )
    for region in context.regions:
        matrix[fcs_index, region.start:region.end] = 0
    return matrix.reshape(-1), (context,)


@dataclass(frozen=True)
class LoadGuidedDestroyContext:
    """描述 D5 为 R4 保留的单 FCS 高低负荷破坏信息。

    逻辑：分别保存高、低综合评分时段及其原始价格档位，并记录六个位置的
    原始档位总和；位置元组即为修复范围，不依赖零占位值识别破坏位置。
    输入：FCS 下标、高低时段、对应原档位及聚合原始档位和。
    输出：D5 创建并供未来 R4 执行定向峰谷修复的不可变上下文。
    业务目的：让 R4 能提高高负荷时段价格、降低低负荷时段价格并保持均值约束。
    """

    fcs_index: int
    high_periods: tuple[int, ...]
    low_periods: tuple[int, ...]
    original_high_offsets: tuple[int, ...]
    original_low_offsets: tuple[int, ...]
    original_sum: int


def _minmax_normalize(values: np.ndarray) -> np.ndarray:
    """将一维有限序列缩放到零至一区间。

    逻辑：非常量序列使用 min-max 归一化，常量序列返回全零以避免除零。
    输入：np.ndarray，一维有限浮点序列。
    输出：np.ndarray，与输入同形的归一化浮点数组。
    业务目的：使基础净负荷和车辆负荷的固定权重具有可比较含义。
    """
    series = np.asarray(values, dtype=float)
    minimum = float(np.min(series))
    span = float(np.max(series) - minimum)
    if span == 0.0:
        return np.zeros_like(series, dtype=float)
    return (series - minimum) / span


def destroy_load_guided_periods(
    chromosome: np.ndarray,
    domain: PriceDomain,
    rng: np.random.Generator,
    guidance: LoadGuidance,
) -> tuple[np.ndarray, LoadGuidedDestroyContext]:
    """D5：破坏车辆最多 FCS 中高低综合负荷评分的六个时段。

    逻辑：选择全天车辆负荷总量最大的 FCS，并列时随机选择；分别归一化该
    FCS 的基础净负荷和车辆充电负荷，按 0.4/0.6 加权；从评分最高和最低
    20% 的互斥候选池中各无放回随机选择三个时段，将六处置零并保留高低标签。
    输入：完整可行染色体、价格领域、统一 RNG 和当前已接受解的 LoadGuidance。
    输出：待修复一维染色体及包含 R4 定向修复数据的 LoadGuidedDestroyContext。
    业务目的：集中调整车辆最聚集充电站的峰谷价格，形成削峰引导的大邻域。
    """
    if guidance.baseline_net_load.shape != domain.shape:
        raise ValueError(
            "baseline_net_load 形状必须与价格领域一致"
        )
    if guidance.fcs_ev_load.shape != domain.shape:
        raise ValueError("fcs_ev_load 形状必须与价格领域一致")

    pool_size = int(np.ceil(D5_POOL_RATIO * domain.n_periods))
    if pool_size < D5_SELECTION_COUNT:
        raise ValueError(
            "D5 候选池不足以无放回选择 "
            f"{D5_SELECTION_COUNT} 个时段"
        )
    if 2 * pool_size > domain.n_periods:
        raise ValueError("D5 高低候选池无法保持互斥")

    vehicle_totals = np.sum(guidance.fcs_ev_load, axis=1)
    maximum_vehicle_load = float(np.max(vehicle_totals))
    if maximum_vehicle_load <= 0:
        raise ValueError("D5 要求当前 SP 解至少包含一辆有效充电车辆")
    tied_fcs = np.flatnonzero(
        np.isclose(vehicle_totals, maximum_vehicle_load)
    )
    if tied_fcs.size == 1:
        fcs_index = int(tied_fcs[0])
    else:
        fcs_index = int(rng.choice(tied_fcs))

    baseline_score = _minmax_normalize(
        guidance.baseline_net_load[fcs_index]
    )
    ev_score = _minmax_normalize(guidance.fcs_ev_load[fcs_index])
    combined_score = (
        D5_BASE_LOAD_WEIGHT * baseline_score
        + D5_EV_LOAD_WEIGHT * ev_score
    )

    ordered_periods = np.argsort(combined_score, kind="stable")
    low_pool = ordered_periods[:pool_size]
    high_pool = ordered_periods[-pool_size:]
    low_periods = tuple(
        int(period)
        for period in np.sort(
            rng.choice(
                low_pool,
                size=D5_SELECTION_COUNT,
                replace=False,
            )
        )
    )
    high_periods = tuple(
        int(period)
        for period in np.sort(
            rng.choice(
                high_pool,
                size=D5_SELECTION_COUNT,
                replace=False,
            )
        )
    )

    source = initialize_chromosome(chromosome, domain)
    matrix = source.reshape(domain.shape).copy()
    original_high_offsets = tuple(
        int(matrix[fcs_index, period]) for period in high_periods
    )
    original_low_offsets = tuple(
        int(matrix[fcs_index, period]) for period in low_periods
    )
    context = LoadGuidedDestroyContext(
        fcs_index=fcs_index,
        high_periods=high_periods,
        low_periods=low_periods,
        original_high_offsets=original_high_offsets,
        original_low_offsets=original_low_offsets,
        original_sum=sum(original_high_offsets) + sum(original_low_offsets),
    )

    matrix[fcs_index, high_periods] = 0
    matrix[fcs_index, low_periods] = 0
    return matrix.reshape(-1), context
