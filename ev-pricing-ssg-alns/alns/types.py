"""ALNS 共享领域类型。"""

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True, eq=False)
class PriceDomain:
    """描述离散价格染色体的固定领域规则。

    逻辑：复制价格档位并冻结字段引用，校验 FCS 数、时段数、爬坡限制和档位数据，
    其余染色体边界均通过属性从这些基础数据派生。
    输入：价格档位数组、FCS 数、时段数和非负整数爬坡限制。
    输出：字段引用冻结的 PriceDomain 实例；价格档位内容保留基准可变语义。
    业务目的：为染色体编码、解码和可行性校验提供唯一规则来源。
    """

    price_segments: np.ndarray
    n_fcs: int
    n_periods: int
    ramp_limit: int = 4

    def __post_init__(self) -> None:
        """校验并冻结领域基础数据。

        逻辑：要求计数为正整数、爬坡限制为非负整数，价格档位为一维、
        非空且有限的数值数组；保存独立可写副本，使领域对象不共享输入数组。
        输入：实例构造时传入的字段值。
        输出：None；通过 object.__setattr__ 写入规范化后的字段。
        业务目的：阻止无效领域配置，同时保持基准价格档位数组的可变语义。
        """
        if (
            isinstance(self.n_fcs, (bool, np.bool_))
            or not isinstance(self.n_fcs, (int, np.integer))
            or int(self.n_fcs) <= 0
        ):
            raise ValueError("n_fcs 必须是正整数")
        if (
            isinstance(self.n_periods, (bool, np.bool_))
            or not isinstance(self.n_periods, (int, np.integer))
            or int(self.n_periods) <= 0
        ):
            raise ValueError("n_periods 必须是正整数")
        if (
            isinstance(self.ramp_limit, (bool, np.bool_))
            or not isinstance(self.ramp_limit, (int, np.integer))
            or int(self.ramp_limit) < 0
        ):
            raise ValueError("ramp_limit 必须是非负整数")

        segments = np.asarray(self.price_segments, dtype=float)
        if segments.ndim != 1 or segments.size == 0:
            raise ValueError("price_segments 必须是一维非空数组")
        if not np.all(np.isfinite(segments)):
            raise ValueError("price_segments 必须全部为有限数值")

        mutable_segments = segments.astype(float, copy=True)
        object.__setattr__(self, "price_segments", mutable_segments)
        object.__setattr__(self, "n_fcs", int(self.n_fcs))
        object.__setattr__(self, "n_periods", int(self.n_periods))
        object.__setattr__(self, "ramp_limit", int(self.ramp_limit))

    @property
    def center_index(self) -> int:
        """返回零偏移对应的价格档位索引。"""
        return int(self.price_segments.size // 2)

    @property
    def min_offset(self) -> int:
        """返回染色体允许的最小价格档位偏移。"""
        return -self.center_index

    @property
    def max_offset(self) -> int:
        """返回染色体允许的最大价格档位偏移。"""
        return int(self.price_segments.size - self.center_index - 1)

    @property
    def shape(self) -> tuple[int, int]:
        """返回染色体矩阵的 FCS×时段形状。"""
        return self.n_fcs, self.n_periods

    @property
    def size(self) -> int:
        """返回一维染色体的基因总数。"""
        return self.n_fcs * self.n_periods


@dataclass(frozen=True)
class LoadGuidance:
    """保存 D5 使用的 FCS 级逐时负荷数据。

    逻辑：校验基础净负荷与车辆充电负荷均为同形二维有限矩阵，随后复制并
    冻结数组，避免评价结果在搜索过程中被意外修改。
    输入：baseline_net_load 和 fcs_ev_load，形状均为 FCS×时段。
    输出：字段引用不可变且数组内容只读的 LoadGuidance 实例。
    业务目的：向 D5 提供不重复计算 EV 的基础净负荷与车辆负荷评分依据。
    """

    baseline_net_load: np.ndarray
    fcs_ev_load: np.ndarray

    def __post_init__(self) -> None:
        """规范化并冻结两类 FCS 负荷矩阵。

        逻辑：转换为浮点数组，要求二维、同形、非空且全部有限，再保存独立
        只读副本。
        输入：构造时传入的 baseline_net_load 和 fcs_ev_load。
        输出：None；规范化结果写回冻结实例。
        业务目的：保证 D5 接收到稳定、可比较且维度一致的引导数据。
        """
        baseline = np.asarray(self.baseline_net_load, dtype=float)
        ev_load = np.asarray(self.fcs_ev_load, dtype=float)
        if baseline.ndim != 2 or baseline.size == 0:
            raise ValueError("baseline_net_load 必须是二维非空矩阵")
        if ev_load.shape != baseline.shape:
            raise ValueError(
                "fcs_ev_load 形状必须与 baseline_net_load 一致"
            )
        if not np.all(np.isfinite(baseline)):
            raise ValueError("baseline_net_load 必须全部为有限数值")
        if not np.all(np.isfinite(ev_load)):
            raise ValueError("fcs_ev_load 必须全部为有限数值")
        if np.any(ev_load < 0):
            raise ValueError("fcs_ev_load 不能包含负值")

        baseline_copy = baseline.copy()
        ev_load_copy = ev_load.copy()
        baseline_copy.setflags(write=False)
        ev_load_copy.setflags(write=False)
        object.__setattr__(self, "baseline_net_load", baseline_copy)
        object.__setattr__(self, "fcs_ev_load", ev_load_copy)


@dataclass(frozen=True)
class SpEvaluation:
    """保存一次 SP 目标评价及其同次负荷、EV 选择数据。

    逻辑：将适应度与同次 SP 的负荷引导、EV 选择绑定；EV 选择存在时要求
    形状为 (N_ev, 2)，并复制为只读整数矩阵。
    输入：fitness 为最小化目标值，guidance 为负荷数据或 None，ev_choices
    为同次 SP 的 1-based FCS/时段选择或 None。
    输出：字段引用不可变，且 EV 选择内容只读的 SpEvaluation 实例。
    业务目的：让 ALNS 初始与最优状态直接输出同次评价的绘图数据，避免
    额外重跑 SP 导致价格、适应度和 EV 选择错配。
    """

    fitness: float
    guidance: LoadGuidance | None
    ev_choices: np.ndarray | None = None

    def __post_init__(self) -> None:
        """校验并冻结同次 SP 的 EV 选择。

        逻辑：允许不可行评价不携带选择；否则要求二维两列整数矩阵并保存只读副本。
        输入：构造时传入的 ev_choices。
        输出：None；规范化结果写回冻结实例。
        业务目的：防止 SP 返回数组后续变化污染 ALNS 已保存的评价快照。
        """
        if self.ev_choices is None:
            return
        choices = np.asarray(self.ev_choices)
        if choices.ndim != 2 or choices.shape[0] == 0 or choices.shape[1] != 2:
            raise ValueError("ev_choices 形状必须为 (N_ev, 2)")
        if not np.issubdtype(choices.dtype, np.integer):
            raise TypeError("ev_choices 必须是整数矩阵")
        choices_copy = choices.astype(int, copy=True)
        choices_copy.setflags(write=False)
        object.__setattr__(self, "ev_choices", choices_copy)


@dataclass
class AlnsSolutionState:
    """保存一个 ALNS 个体的价格解、适应度、负荷引导和 EV 选择。

    逻辑：个体初始为空；每次 SP 评价后通过 update() 同步覆盖四个属性，
    一轮结束或不再需要时通过 clear() 恢复空状态。
    输入：由 update() 接收价格染色体及其同次 SpEvaluation。
    输出：可重复更新的个体状态对象。
    业务目的：使 current、candidate、best 各自持有完整原子状态，D5 读取
    current.guidance，结果输出读取同次 ev_choices。
    """

    solution: np.ndarray | None = None
    fitness: float = float("inf")
    guidance: LoadGuidance | None = None
    ev_choices: np.ndarray | None = None

    def update(
        self,
        solution: np.ndarray,
        evaluation: SpEvaluation,
    ) -> None:
        """按一次 SP 返回同步更新个体的全部属性。

        逻辑：复制一维整数价格染色体和可选 EV 选择，并从同一个 SpEvaluation
        同步取得 fitness、guidance，原子覆盖旧状态。
        输入：np.ndarray 价格染色体及其 SpEvaluation。
        输出：None；更新 solution、fitness、guidance、ev_choices。
        业务目的：防止价格解、目标值、D5 负荷和绘图选择来自不同次 SP 求解。
        """
        source = np.asarray(solution)
        if not np.issubdtype(source.dtype, np.integer):
            raise TypeError("solution 必须是整数价格染色体")
        if source.ndim != 1 or source.size == 0:
            raise ValueError("solution 必须是一维非空数组")
        updated_solution = source.astype(int, copy=True)
        updated_fitness = float(evaluation.fitness)
        updated_guidance = evaluation.guidance
        updated_ev_choices = None
        if evaluation.ev_choices is not None:
            updated_ev_choices = evaluation.ev_choices.copy()
            updated_ev_choices.setflags(write=False)

        self.solution = updated_solution
        self.fitness = updated_fitness
        self.guidance = updated_guidance
        self.ev_choices = updated_ev_choices

    def clear(self) -> None:
        """清空个体中上一轮保存的解与评价信息。

        逻辑：将解、负荷引导和 EV 选择恢复为 None，并将适应度恢复为正无穷。
        输入：无。
        输出：None；重置全部个体属性。
        业务目的：避免 candidate 等临时个体在下一轮误用旧 SP 返回。
        """
        self.solution = None
        self.fitness = float("inf")
        self.guidance = None
        self.ev_choices = None
