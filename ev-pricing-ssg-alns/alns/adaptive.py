"""ALNS 算子选择、奖励统计与分段权重更新策略。"""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
from types import MappingProxyType
from typing import Mapping, Sequence, TypeVar

import numpy as np


INITIAL_WEIGHT = 1.0
MINIMUM_WEIGHT = 0.05
REACTION_FACTOR = 0.2
SEGMENT_LENGTH = 10


class DestroyOperator(str, Enum):
    """ALNS 逻辑破坏算子标识。"""

    D1 = "D1"
    D2 = "D2"
    D3 = "D3"
    D4 = "D4"
    D5 = "D5"


class RepairOperator(str, Enum):
    """ALNS 逻辑修复算子标识。"""

    R1 = "R1"
    R2 = "R2"
    R3 = "R3"
    R4 = "R4"


class SearchOutcome(str, Enum):
    """候选解完成评价与接受判断后的互斥搜索结果。"""

    NEW_BEST = "new_best"
    IMPROVED_CURRENT = "improved_current"
    ACCEPTED_WORSE = "accepted_worse"
    UNCHANGED = "unchanged"
    REJECTED = "rejected"
    INVALID = "invalid"


COMPATIBLE_REPAIR_OPERATORS: Mapping[
    DestroyOperator,
    tuple[RepairOperator, ...],
] = MappingProxyType(
    {
        DestroyOperator.D1: (
            RepairOperator.R1,
            RepairOperator.R2,
            RepairOperator.R3,
        ),
        DestroyOperator.D2: (
            RepairOperator.R1,
            RepairOperator.R2,
            RepairOperator.R3,
        ),
        DestroyOperator.D3: (
            RepairOperator.R1,
            RepairOperator.R2,
            RepairOperator.R3,
        ),
        DestroyOperator.D4: (
            RepairOperator.R1,
            RepairOperator.R2,
            RepairOperator.R3,
        ),
        DestroyOperator.D5: (RepairOperator.R4,),
    }
)

DEFAULT_REWARDS: Mapping[SearchOutcome, float] = MappingProxyType(
    {
        SearchOutcome.NEW_BEST: 10.0,
        SearchOutcome.IMPROVED_CURRENT: 5.0,
        SearchOutcome.ACCEPTED_WORSE: 2.0,
        SearchOutcome.UNCHANGED: 0.0,
        SearchOutcome.REJECTED: 0.0,
        SearchOutcome.INVALID: 0.0,
    }
)


@dataclass
class _OperatorStatistics:
    """保存单个算子的当前权重与本周期统计。"""

    weight: float
    score: float = 0.0
    uses: int = 0
    result_count: dict[SearchOutcome, int] = field(
        default_factory=lambda: {outcome: 0 for outcome in SearchOutcome}
    )


@dataclass(frozen=True)
class OperatorStatisticsSnapshot:
    """单个算子状态的只读值快照。"""

    weight: float
    score: float
    uses: int
    result_count: Mapping[SearchOutcome, int]


_Operator = TypeVar("_Operator", DestroyOperator, RepairOperator)


def classify_search_outcome(
    candidate_fitness: float,
    current_fitness_before: float,
    best_fitness_before: float | None,
    *,
    accepted: bool,
    unchanged: bool,
) -> SearchOutcome:
    """根据更新前目标值和接受结果分类一次搜索结果。

    逻辑：非有限候选优先判为无效，其次识别未变化和拒绝；已接受候选依次
    判断是否刷新历史最优、是否改善旧当前解，否则归为接受的非改善解。
    输入：候选、更新前当前和更新前最优适应度，以及接受和未变化标记。
    输出：SearchOutcome，互斥的搜索结果类别。
    业务目的：确保奖励分类不受后续当前解和历史最优状态更新影响。
    """
    candidate = float(candidate_fitness)
    current = float(current_fitness_before)
    best = None if best_fitness_before is None else float(best_fitness_before)

    if not np.isfinite(candidate):
        return SearchOutcome.INVALID
    if unchanged:
        return SearchOutcome.UNCHANGED
    if not accepted:
        return SearchOutcome.REJECTED
    if best is None or not np.isfinite(best) or candidate < best:
        return SearchOutcome.NEW_BEST
    if not np.isfinite(current) or candidate < current:
        return SearchOutcome.IMPROVED_CURRENT
    return SearchOutcome.ACCEPTED_WORSE


class AdaptiveOperatorSelector:
    """维护 ALNS 分层轮盘赌选择及分段反应式权重。

    业务目的：独立管理邻域算子的选择偏好和周期表现，不持有候选解、温度、
    当前解或历史最优解等求解器业务状态。
    """

    def __init__(
        self,
        rng: np.random.Generator,
        *,
        initial_weight: float = INITIAL_WEIGHT,
        minimum_weight: float = MINIMUM_WEIGHT,
        reaction_factor: float = REACTION_FACTOR,
        segment_length: int | np.integer = SEGMENT_LENGTH,
        rewards: Mapping[SearchOutcome, float] | None = None,
    ) -> None:
        """初始化两组算子权重、奖励规则和周期计数。

        逻辑：校验策略参数，完整规范化六类奖励，并为全部 D、R 算子建立
        相互独立且初始等权的周期统计。
        输入：统一 RNG、权重参数、反应系数、周期长度和可选奖励映射。
        输出：None；策略状态写入实例。
        业务目的：建立可复现且不依赖具体算子函数的自适应控制状态。
        """
        self.initial_weight = self._validate_positive_finite(
            initial_weight,
            "initial_weight",
        )
        self.minimum_weight = self._validate_positive_finite(
            minimum_weight,
            "minimum_weight",
        )
        if self.initial_weight < self.minimum_weight:
            raise ValueError("initial_weight 不能小于 minimum_weight")

        reaction = float(reaction_factor)
        if not np.isfinite(reaction) or not 0.0 < reaction <= 1.0:
            raise ValueError("reaction_factor 必须位于 (0, 1] 区间")
        if isinstance(segment_length, (bool, np.bool_)) or not isinstance(
            segment_length,
            (int, np.integer),
        ):
            raise TypeError("segment_length 必须是整数")
        if int(segment_length) < 1:
            raise ValueError("segment_length 必须大于 0")

        self.rng = rng
        self.reaction_factor = reaction
        self.segment_length = int(segment_length)
        self.rewards = self._normalize_rewards(rewards)
        self._destroy_statistics = {
            operator: _OperatorStatistics(self.initial_weight)
            for operator in DestroyOperator
        }
        self._repair_statistics = {
            operator: _OperatorStatistics(self.initial_weight)
            for operator in RepairOperator
        }
        self._iterations_in_segment = 0

    @staticmethod
    def _validate_positive_finite(value: float, name: str) -> float:
        """将参数规范化为有限正浮点数。"""
        normalized = float(value)
        if not np.isfinite(normalized) or normalized <= 0.0:
            raise ValueError(f"{name} 必须是有限正数")
        return normalized

    @staticmethod
    def _normalize_rewards(
        rewards: Mapping[SearchOutcome, float] | None,
    ) -> Mapping[SearchOutcome, float]:
        """校验奖励映射完整性并返回不可变副本。"""
        source = DEFAULT_REWARDS if rewards is None else rewards
        normalized: dict[SearchOutcome, float] = {}
        for outcome in SearchOutcome:
            if outcome not in source:
                raise ValueError(f"rewards 缺少 {outcome.value} 奖励")
            reward = float(source[outcome])
            if not np.isfinite(reward) or reward < 0.0:
                raise ValueError("算子奖励必须是有限非负数")
            normalized[outcome] = reward
        if len(source) != len(SearchOutcome):
            raise ValueError("rewards 包含未知的搜索结果")
        return MappingProxyType(normalized)

    def select_destroy_operator(self) -> DestroyOperator:
        """按当前破坏权重轮盘赌选择一个破坏算子。

        逻辑：对 D1～D5 的当前权重应用最低权重保护并即时归一化抽样。
        输入：无，使用实例权重和 RNG。
        输出：DestroyOperator，本轮选择的逻辑破坏算子。
        业务目的：让高表现破坏算子更常出现，同时保留所有算子的探索机会。
        """
        return self._weighted_choice(
            tuple(DestroyOperator),
            self._destroy_statistics,
        )

    def select_repair_operator(
        self,
        destroy_operator: DestroyOperator,
    ) -> RepairOperator:
        """从所选破坏算子的兼容集合中轮盘赌选择修复算子。

        逻辑：校验破坏标识，再仅归一化兼容 R 算子的当前权重进行抽样。
        输入：DestroyOperator，本轮已选择的破坏算子。
        输出：RepairOperator，与破坏上下文直接兼容的逻辑修复算子。
        业务目的：避免先全局选择再重试导致的概率偏差和上下文类型错配。
        """
        destroy = self._as_destroy_operator(destroy_operator)
        return self._weighted_choice(
            COMPATIBLE_REPAIR_OPERATORS[destroy],
            self._repair_statistics,
        )

    def select_operator_pair(
        self,
    ) -> tuple[DestroyOperator, RepairOperator]:
        """依次选择一个破坏算子和一个兼容修复算子。

        逻辑：先调用破坏轮盘赌，再以其兼容集合执行修复轮盘赌。
        输入：无，使用实例权重和 RNG。
        输出：破坏与修复逻辑标识组成的元组。
        业务目的：为后续求解器接线提供单一且无非法组合的选择入口。
        """
        destroy = self.select_destroy_operator()
        return destroy, self.select_repair_operator(destroy)

    def _weighted_choice(
        self,
        operators: Sequence[_Operator],
        statistics: Mapping[_Operator, _OperatorStatistics],
    ) -> _Operator:
        """按最低权重保护后的归一化概率抽取一个算子。"""
        if not operators:
            raise ValueError("轮盘赌候选算子不能为空")
        weights = np.asarray(
            [
                max(statistics[operator].weight, self.minimum_weight)
                for operator in operators
            ],
            dtype=float,
        )
        total_weight = float(np.sum(weights))
        if not np.isfinite(total_weight) or total_weight <= 0.0:
            raise RuntimeError("候选算子权重无法归一化")
        probabilities = weights / total_weight
        selected_index = int(self.rng.choice(len(operators), p=probabilities))
        return operators[selected_index]

    def record_result(
        self,
        destroy_operator: DestroyOperator,
        repair_operator: RepairOperator,
        outcome: SearchOutcome,
    ) -> bool:
        """记录一次完整迭代结果并在周期边界更新权重。

        逻辑：校验 D-R 兼容性和结果类型，将同一奖励分别累计到所选 D、R，
        零奖励结果也累计使用次数；达到周期长度后统一刷新两组权重。
        输入：本轮破坏算子、修复算子和互斥搜索结果。
        输出：bool，本次记录是否触发了周期权重更新。
        业务目的：用平均搜索表现同时学习破坏与修复算子的长期选择偏好。
        """
        destroy = self._as_destroy_operator(destroy_operator)
        repair = self._as_repair_operator(repair_operator)
        result = self._as_search_outcome(outcome)
        if repair not in COMPATIBLE_REPAIR_OPERATORS[destroy]:
            raise ValueError(f"{destroy.value} 与 {repair.value} 不兼容")

        reward = self.rewards[result]
        for statistics in (
            self._destroy_statistics[destroy],
            self._repair_statistics[repair],
        ):
            statistics.score += reward
            statistics.uses += 1
            statistics.result_count[result] += 1

        self._iterations_in_segment += 1
        if self._iterations_in_segment < self.segment_length:
            return False
        self._update_weights()
        return True

    def finish_segment(self) -> bool:
        """刷新求解结束时不足一个完整周期的尾段统计。

        逻辑：存在尚未更新的迭代时按相同公式刷新；周期边界刚更新或没有记录
        时保持状态不变，避免重复衰减权重。
        输入：无。
        输出：bool，本次调用是否实际更新了权重。
        业务目的：确保求解尾段产生的算子表现不会被静默丢弃。
        """
        if self._iterations_in_segment == 0:
            return False
        self._update_weights()
        return True

    def _update_weights(self) -> None:
        """按周期平均奖励刷新两组权重并清空周期统计。"""
        for group in (self._destroy_statistics, self._repair_statistics):
            for statistics in group.values():
                if statistics.uses > 0:
                    average_reward = statistics.score / statistics.uses
                    statistics.weight = max(
                        self.minimum_weight,
                        (1.0 - self.reaction_factor) * statistics.weight
                        + self.reaction_factor * average_reward,
                    )
                statistics.score = 0.0
                statistics.uses = 0
                for outcome in SearchOutcome:
                    statistics.result_count[outcome] = 0
        self._iterations_in_segment = 0

    def destroy_statistics(
        self,
    ) -> Mapping[DestroyOperator, OperatorStatisticsSnapshot]:
        """返回破坏算子当前权重和周期统计的独立只读快照。

        逻辑：复制每个 D 算子的权重、得分、次数和结果计数。
        输入：无。
        输出：不可变映射，值为 OperatorStatisticsSnapshot。
        业务目的：支持测试、日志和实验诊断而不暴露内部可变状态。
        """
        return self._statistics_snapshot(self._destroy_statistics)

    def repair_statistics(
        self,
    ) -> Mapping[RepairOperator, OperatorStatisticsSnapshot]:
        """返回修复算子当前权重和周期统计的独立只读快照。

        逻辑：复制每个 R 算子的权重、得分、次数和结果计数。
        输入：无。
        输出：不可变映射，值为 OperatorStatisticsSnapshot。
        业务目的：支持测试、日志和实验诊断而不暴露内部可变状态。
        """
        return self._statistics_snapshot(self._repair_statistics)

    @staticmethod
    def _statistics_snapshot(
        statistics: Mapping[_Operator, _OperatorStatistics],
    ) -> Mapping[_Operator, OperatorStatisticsSnapshot]:
        """复制一组内部统计并冻结所有映射层。"""
        snapshot = {
            operator: OperatorStatisticsSnapshot(
                weight=value.weight,
                score=value.score,
                uses=value.uses,
                result_count=MappingProxyType(value.result_count.copy()),
            )
            for operator, value in statistics.items()
        }
        return MappingProxyType(snapshot)

    @staticmethod
    def _as_destroy_operator(value: DestroyOperator) -> DestroyOperator:
        """校验并规范化破坏算子标识。"""
        try:
            return DestroyOperator(value)
        except (TypeError, ValueError) as error:
            raise ValueError(f"未知破坏算子: {value!r}") from error

    @staticmethod
    def _as_repair_operator(value: RepairOperator) -> RepairOperator:
        """校验并规范化修复算子标识。"""
        try:
            return RepairOperator(value)
        except (TypeError, ValueError) as error:
            raise ValueError(f"未知修复算子: {value!r}") from error

    @staticmethod
    def _as_search_outcome(value: SearchOutcome) -> SearchOutcome:
        """校验并规范化搜索结果标识。"""
        try:
            return SearchOutcome(value)
        except (TypeError, ValueError) as error:
            raise ValueError(f"未知搜索结果: {value!r}") from error
