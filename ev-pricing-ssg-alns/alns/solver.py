"""SA 等价基线的求解状态与流程编排。"""

from pathlib import Path
from typing import Callable

import numpy as np

from .adaptive import (
    AdaptiveOperatorSelector,
    DestroyOperator,
    RepairOperator,
    classify_search_outcome,
)
from .chromosome import (
    decode_chromosome as decode_price_chromosome,
    initialize_chromosome as initialize_price_chromosome,
)
from .destroy import (
    DEFAULT_DESTROY_BLOCK_LENGTH,
    DestroyedBlock,
    destroy_contiguous_block,
    destroy_disjoint_regions,
    destroy_load_guided_periods,
    destroy_long_contiguous_block,
    destroy_same_period_across_fcs,
)
from .evaluator import evaluate_sp, evaluate_sp_fitness
from .repair import (
    repair_load_guided,
    repair_max_distance,
    repair_max_distance_regions,
    repair_min_distance,
    repair_min_distance_regions,
    repair_random_feasible,
    repair_random_feasible_regions,
)
from .types import AlnsSolutionState, PriceDomain, SpEvaluation

OPTIMIZATION_DIRECTION = "min"
MAX_REPAIR_CANDIDATES = 6
MAX_REPAIR_ATTEMPTS = 48


def build_default_domain() -> PriceDomain:
    """从 SP 模块构造当前项目的默认价格领域。

    逻辑：调用时才导入 SP 的 K、T 和价格档位，并使用原 SA 的爬坡上限 4。
    输入：无。
    输出：PriceDomain，当前 SP 数据口径对应的价格染色体领域。
    业务目的：保持默认求解入口兼容，同时避免导入 alns 时加载 SP/Gurobi。
    """
    from models.sp import K, T, price_segments

    return PriceDomain(
        price_segments=price_segments,
        n_fcs=K,
        n_periods=T,
        ramp_limit=4,
    )


def build_sa_problem(domain: PriceDomain | None = None) -> dict[str, object]:
    """构造与原 SA_PROBLEM 等价的最小问题描述。

    逻辑：按一维染色体基因顺序重复相同偏移边界，并声明最小化方向。
    输入：可选 PriceDomain；未提供时惰性构造项目默认领域。
    输出：dict[str, object]，包含 bounds 和 minmax 的问题字典。
    业务目的：迁移原模块级 SA_PROBLEM 语义且不引入导入期 SP 依赖。
    """
    active_domain = build_default_domain() if domain is None else domain
    return {
        "bounds": [
            (active_domain.min_offset, active_domain.max_offset)
            for _ in range(active_domain.size)
        ],
        "minmax": OPTIMIZATION_DIRECTION,
    }


class SimulatedAnnealingSolver:
    """管理 SA 求解过程、染色体解码和 SP 适应度评估。

    输入：可选目标函数、初始染色体、退火参数、随机种子、潮流参考点和领域。
    输出：初始化后的求解器实例。
    业务目的：在拆分模块后保持原 SA 的状态、随机过程和求解行为。
    """

    def __init__(
        self,
        objective: Callable[[np.ndarray], float] | None = None,
        initial_solution: np.ndarray | None = None,
        initial_temperature: float = 100.0,
        final_temperature: float = 1.0,
        max_iterations: int = 100,
        seed: int | None = None,
        prev_vi2: np.ndarray | None = None,
        prev_theta: np.ndarray | None = None,
        domain: PriceDomain | None = None,
        mp_objective_evaluator: Callable[[np.ndarray], float] | None = None,
    ) -> None:
        """初始化 SA 参数、随机数生成器和解状态。

        逻辑：校验温度与迭代次数，建立价格领域并初始化染色体，随后按原公式
        计算几何降温率，创建不在重复 solve() 时重置的随机数生成器，并保存
        可选的固定价格 MP 目标评价回调。
        输入：目标函数、初始解、温度参数、迭代次数、种子、潮流参考点、领域，
        以及可选的染色体到 MP 目标值回调。
        输出：None；状态写入实例属性。
        业务目的：建立邻域搜索、SP 评价、MP 迭代对照和接受判断所需的统一状态。
        """
        if initial_temperature <= 0:
            raise ValueError("initial_temperature 必须大于 0")
        if final_temperature <= 0 or final_temperature >= initial_temperature:
            raise ValueError("final_temperature 必须大于 0 且小于初始温度")
        if max_iterations <= 0:
            raise ValueError("max_iterations 必须大于 0")

        self.domain = build_default_domain() if domain is None else domain
        solution = self.initialize_chromosome(initial_solution)

        self.prev_vi2 = prev_vi2
        self.prev_theta = prev_theta
        self.objective = self.evaluate_fitness if objective is None else objective
        self.mp_objective_evaluator = mp_objective_evaluator
        self.initial_temperature = float(initial_temperature)
        self.final_temperature = float(final_temperature)
        self.max_iterations = int(max_iterations)
        self.cooling_rate = (
            (self.final_temperature / self.initial_temperature)
            ** (1.0 / (self.max_iterations - 1))
            if self.max_iterations > 1
            else 1.0
        )
        self.rng = np.random.default_rng(seed)

        self.temperature = self.initial_temperature
        self.iteration = 0
        self.initial_solution = solution.copy()
        self.current_solution = solution.copy()
        self.current_fitness: float | None = None
        self.best_solution = solution.copy()
        self.best_fitness: float | None = None
        self.history: list[float] = []
        self.mp_history: list[float] = []

    @staticmethod
    def decode_chromosome(
        chromosome: np.ndarray,
        domain: PriceDomain | None = None,
    ) -> tuple[np.ndarray, np.ndarray]:
        """解码一维染色体为档位偏移矩阵和实际价格矩阵。

        逻辑：未提供领域时惰性使用项目默认领域，再委托基础层宽容解码。
        输入：染色体和可选价格领域。
        输出：tuple[np.ndarray, np.ndarray]，偏移矩阵与实际价格矩阵。
        业务目的：保留原静态解码入口并复用统一染色体规则。
        """
        active_domain = build_default_domain() if domain is None else domain
        return decode_price_chromosome(chromosome, active_domain)

    def evaluate_fitness(self, chromosome: np.ndarray) -> float:
        """解码染色体并求解固定电价下的 SP 适应度。

        逻辑：委托惰性 SP 评价器，并透传求解器持有的潮流线性化参考点。
        输入：np.ndarray，价格档位染色体。
        输出：float，SP 全天发电成本或正无穷。
        业务目的：把 SA 价格方案连接到 SP 最坏用户响应和电网成本。
        """
        return evaluate_sp_fitness(
            chromosome,
            self.domain,
            prev_vi2=self.prev_vi2,
            prev_theta=self.prev_theta,
        )

    def initialize_chromosome(
        self,
        initial_chromosome: np.ndarray | None,
    ) -> np.ndarray:
        """初始化并校验 SA 使用的整数价格染色体。

        逻辑：委托染色体基础层创建默认全零起点或严格校验外部起点。
        输入：np.ndarray | None，外部整数染色体或 None。
        输出：np.ndarray，独立一维整数染色体副本。
        业务目的：保持原 SA 的起点和非法输入边界。
        """
        return initialize_price_chromosome(initial_chromosome, self.domain)

    def save_best_solution(
        self,
        solution: np.ndarray,
        fitness: float,
    ) -> None:
        """保存已经确认的历史最优解及其适应度。

        逻辑：复制候选解并同步记录其适应度，避免后续数组变化污染快照。
        输入：已确认的整数染色体及对应有限适应度。
        输出：None；更新实例最优状态。
        业务目的：集中维护搜索过程中的历史最优解快照和目标值。
        """
        self.best_solution = np.asarray(solution).copy()
        self.best_fitness = float(fitness)

    def update_best_solution(
        self,
        solution: np.ndarray,
        fitness: float,
    ) -> bool:
        """在候选适应度严格更低时更新历史最优状态。

        逻辑：拒绝非有限适应度；无最优值或候选严格更低时保存候选。
        输入：待比较的染色体及其适应度。
        输出：bool，发生历史最优更新时为 True。
        业务目的：统一执行原最小化问题的历史最优比较。
        """
        candidate_fitness = float(fitness)
        if not np.isfinite(candidate_fitness):
            return False
        if self.best_fitness is not None and candidate_fitness >= self.best_fitness:
            return False

        self.save_best_solution(solution, candidate_fitness)
        return True

    def Metropolis_justice(
        self,
        candidate_fitness: float,
        current_fitness: float | None = None,
    ) -> bool:
        """根据当前适应度和退火温度执行 Metropolis 接受判断。

        逻辑：更优或相等候选直接接受；较差候选按指数概率接受；拒绝非有限
        候选，并在指数尺度达到 745 时直接拒绝，保持原随机调用时机。
        输入：候选适应度，以及可选的原子状态当前适应度；未提供时沿用
        self.current_fitness，以保持旧 SA 调用协议。
        输出：bool，候选解是否替换当前解。
        业务目的：让 SA 与 ALNS 共享接受规则，同时避免 ALNS 从拆散字段读取
        当前适应度。
        """
        active_current = (
            self.current_fitness
            if current_fitness is None
            else float(current_fitness)
        )
        if active_current is None:
            raise RuntimeError("Metropolis 判断前必须先计算当前解适应度")

        candidate = float(candidate_fitness)
        if not np.isfinite(candidate):
            return False

        current = float(active_current)
        if not np.isfinite(current):
            return True

        fitness_difference = candidate - current
        if fitness_difference <= 0:
            return True
        if self.temperature <= 0:
            return False

        scaled_difference = fitness_difference / self.temperature
        if scaled_difference >= 745.0:
            return False

        acceptance_probability = float(np.exp(-scaled_difference))
        return bool(self.rng.random() < acceptance_probability)

    def destroy(
        self,
        chromosome: np.ndarray,
        block_length: int | None = None,
    ) -> tuple[np.ndarray, DestroyedBlock]:
        """使用原连续块破坏算子生成待修复染色体。

        逻辑：委托 D1，并传入实例领域和 RNG，保持原随机抽样顺序。
        输入：整数染色体和可选块长度。
        输出：待修复染色体与 DestroyedBlock。
        业务目的：保留原求解器方法入口并隔离破坏算子实现。
        """
        return destroy_contiguous_block(
            chromosome,
            self.domain,
            self.rng,
            block_length=block_length,
        )

    def repair(
        self,
        destroyed_chromosome: np.ndarray,
        context: DestroyedBlock,
    ) -> np.ndarray:
        """使用原随机可行动态规划修复被破坏的连续块。

        逻辑：委托 R1，并传入实例领域和 RNG，保持 DP 与随机回溯顺序。
        输入：待修复染色体和破坏上下文。
        输出：满足全部价格约束的一维整数染色体。
        业务目的：保留原求解器方法入口并隔离修复算子实现。
        """
        return repair_random_feasible(
            destroyed_chromosome,
            context,
            self.domain,
            self.rng,
        )

    def solve(
        self,
        block_length: int = DEFAULT_DESTROY_BLOCK_LENGTH,
    ) -> tuple[np.ndarray, float]:
        """执行完整模拟退火搜索并返回历史最优结果。

        逻辑：每次从构造时初始解重置业务状态，依次执行初始评价、破坏、
        修复、候选评价、Metropolis 判断、当前解和历史最优更新；固定迭代并
        按索引几何降温，重复调用时不重置 RNG。
        输入：int，单次连续破坏块长度。
        输出：tuple[np.ndarray, float]，历史最优染色体副本及有限适应度。
        业务目的：保持原 SA 状态流，为后续 ALNS 扩展提供等价基线。
        """
        self.temperature = self.initial_temperature
        self.iteration = 0
        self.current_solution = self.initial_solution.copy()
        self.current_fitness = float(self.objective(self.current_solution))
        print(f"初始适应度: {self.current_fitness}")
        self.best_solution = self.initial_solution.copy()
        self.best_fitness = None
        self.history.clear()

        self.update_best_solution(
            self.current_solution,
            self.current_fitness,
        )
        self.history.append(
            self.best_fitness
            if self.best_fitness is not None
            else float("inf")
        )

        while self.iteration < self.max_iterations:
            self.temperature = (
                self.initial_temperature
                * self.cooling_rate ** self.iteration
            )
            destroyed_solution, context = self.destroy(
                self.current_solution,
                block_length=block_length,
            )
            candidate_solution = self.repair(
                destroyed_solution,
                context,
            )

            if np.array_equal(candidate_solution, self.current_solution):
                candidate_fitness = self.current_fitness
            else:
                candidate_fitness = float(self.objective(candidate_solution))

            accepted = self.Metropolis_justice(candidate_fitness)
            if accepted:
                self.current_solution = candidate_solution.copy()
                self.current_fitness = candidate_fitness
                self.update_best_solution(
                    self.current_solution,
                    self.current_fitness,
                )

            print(
                f"迭代 {self.iteration + 1}: "
                f"温度={self.temperature}, "
                f"候选适应度={candidate_fitness}, "
                f"当前适应度={self.current_fitness}, "
                f"历史最优适应度={self.best_fitness}, "
                f"是否接受={accepted}"
            )

            self.history.append(
                self.best_fitness
                if self.best_fitness is not None
                else float("inf")
            )
            self.iteration += 1

        best_fitness = self.best_fitness
        if best_fitness is None:
            raise RuntimeError("SA 未找到有限适应度的可行解")

        return self.best_solution.copy(), float(best_fitness)

    def record_mp_history(
        self,
        chromosome: np.ndarray,
        *,
        recompute: bool,
    ) -> None:
        """记录与当前 SP 历史点对应的固定价格 MP 目标值。

        逻辑：历史最优染色体未变化时复用上一结果；需要重算时调用注入的 MP
        评价回调，异常或非有限结果统一记为 NaN，并保持与 SP history 等长。
        输入：当前历史最优染色体，以及是否需要重新求解 MP。
        输出：None；向 mp_history 追加一个浮点值。
        业务目的：让收敛图逐点比较同一价格方案下的 SP 与 MP 目标值，同时避免
        历史最优未变化时重复求解 MP。
        """
        if not recompute and self.mp_history:
            self.mp_history.append(self.mp_history[-1])
            return
        if self.mp_objective_evaluator is None:
            self.mp_history.append(float("nan"))
            return

        try:
            mp_objective = float(self.mp_objective_evaluator(chromosome.copy()))
        except Exception as error:
            print(f"迭代 {self.iteration} 的固定价格 MP 求解失败: {error}")
            self.mp_history.append(float("nan"))
            return
        if not np.isfinite(mp_objective):
            print(f"迭代 {self.iteration} 的固定价格 MP 目标值非有限，绘图将跳过")
            mp_objective = float("nan")
        self.mp_history.append(mp_objective)

    def plot_history(
        self,
        output_path: str | Path = "iteration_history.png",
        show: bool = True,
        mp_objective: float | None = None,
        title: str = "SA Iteration History",
    ) -> None:
        """绘制并保存历史最优 SP 与对应固定价格 MP 的迭代曲线。

        逻辑：使用真实 history 索引绘制有限 SP 值；当存在等长 mp_history 时
        以原红色虚线格式绘制对应染色体的逐点 MP 结果；无逐点历史时仍兼容
        调用方传入的 MP 标量参考线；另建独立图绘制逐迭代 SP - MP Gap，最后
        分别保存两张图并按需显示。
        输入：输出路径、是否显示、兼容用可选 MP 标量和图表标题。
        输出：None；SP/MP 图写入 output_path，Gap 图写入同目录的 *_gap 文件。
        业务目的：分别展示历史最优 SP/MP 目标值及其 Gap 随迭代次数的变化，
        同时保持原 SA 调用方的标量参考线能力。
        """
        import matplotlib.pyplot as plt
        from matplotlib.ticker import MultipleLocator

        history = np.asarray(self.history, dtype=float)
        iterations = np.arange(history.size)
        finite_mask = np.isfinite(history)

        figure, axis = plt.subplots(figsize=(8, 5))
        if np.any(finite_mask):
            axis.plot(
                iterations[finite_mask],
                history[finite_mask],
                color="blue",
                linestyle="-",
                marker="s",
                markersize=4,
                markerfacecolor="blue",
                markeredgecolor="blue",
                label="Best Fitness",
            )
        else:
            axis.text(
                0.5,
                0.5,
                "No finite fitness found",
                ha="center",
                va="center",
                transform=axis.transAxes,
            )

        difference_axis = None
        mp_history = np.asarray(self.mp_history, dtype=float)
        if mp_history.size not in (0, history.size):
            raise RuntimeError("MP 历史与 SP 历史长度不一致，无法绘制对应曲线")

        if mp_history.size == history.size and np.any(np.isfinite(mp_history)):
            axis.plot(
                iterations,
                mp_history,
                color="red",
                linestyle="--",
                label="MP Objective",
            )
            # Gap 绘图按需求停用。
            # difference_mask = finite_mask & np.isfinite(mp_history)
            # if np.any(difference_mask):
            #     objective_difference = np.full(history.shape, np.nan)
            #     objective_difference[difference_mask] = (
            #         history[difference_mask] - mp_history[difference_mask]
            #     )
            #     difference_axis = axis.twinx()
            #     difference_axis.plot(
            #         iterations,
            #         objective_difference,
            #         color="orangered",
            #         linestyle="-",
            #         marker="o",
            #         markersize=4,
            #         markerfacecolor="none",
            #         markeredgecolor="orangered",
            #         label="Best Fitness - MP Objective",
            #     )
            #     difference_axis.set_ylabel(
            #         "Objective Difference",
            #         color="orangered",
            #     )
            #     difference_axis.tick_params(axis="y", labelcolor="orangered")
        elif mp_objective is not None and np.isfinite(mp_objective):
            mp_objective_value = float(mp_objective)
            axis.axhline(
                y=mp_objective_value,
                color="red",
                linestyle="--",
                label="MP Objective",
            )
            # Gap 绘图按需求停用。
            # if np.any(finite_mask):
            #     difference_axis = axis.twinx()
            #     difference_axis.plot(
            #         iterations[finite_mask],
            #         history[finite_mask] - mp_objective_value,
            #         color="orangered",
            #         linestyle="-",
            #         marker="o",
            #         markersize=4,
            #         markerfacecolor="none",
            #         markeredgecolor="orangered",
            #         label="Best Fitness - MP Objective",
            #     )
            #     difference_axis.set_ylabel(
            #         "Objective Difference",
            #         color="orangered",
            #     )
            #     difference_axis.tick_params(axis="y", labelcolor="orangered")

        handles, labels = axis.get_legend_handles_labels()
        if difference_axis is not None:
            difference_handles, difference_labels = (
                difference_axis.get_legend_handles_labels()
            )
            handles.extend(difference_handles)
            labels.extend(difference_labels)
        if handles:
            axis.legend(handles, labels)

        axis.set_title(title)
        axis.set_xlabel("Iteration")
        axis.xaxis.set_major_locator(MultipleLocator(10))
        axis.set_ylabel("Best Fitness")
        axis.grid(True)
        figure.tight_layout()

        save_path = Path(output_path)
        save_path.parent.mkdir(parents=True, exist_ok=True)
        figure.savefig(save_path, dpi=300, bbox_inches="tight")
        print(f"迭代图像已保存: {save_path.resolve()}")

        gap_values = np.full(history.shape, np.nan)
        if mp_history.size == history.size and np.any(np.isfinite(mp_history)):
            gap_mask = finite_mask & np.isfinite(mp_history)
            gap_values[gap_mask] = history[gap_mask] - mp_history[gap_mask]
        elif mp_objective is not None and np.isfinite(mp_objective):
            gap_values[finite_mask] = history[finite_mask] - float(mp_objective)

        gap_figure, gap_axis = plt.subplots(figsize=(8, 5))
        finite_gap_mask = np.isfinite(gap_values)
        if np.any(finite_gap_mask):
            gap_axis.plot(
                iterations[finite_gap_mask],
                gap_values[finite_gap_mask],
                color="orangered",
                linestyle="-",
                marker="o",
                markersize=4,
                markerfacecolor="none",
                markeredgecolor="orangered",
                label="SP - MP Gap",
            )
            gap_axis.legend()
        else:
            gap_axis.text(
                0.5,
                0.5,
                "No finite gap found",
                ha="center",
                va="center",
                transform=gap_axis.transAxes,
            )
        gap_axis.set_title("SP - MP Gap Iteration History")
        gap_axis.set_xlabel("Iteration")
        gap_axis.xaxis.set_major_locator(MultipleLocator(10))
        gap_axis.set_ylabel("Gap (SP - MP)")
        gap_axis.grid(True)
        gap_figure.tight_layout()

        gap_save_path = save_path.with_name(
            f"{save_path.stem}_gap{save_path.suffix}"
        )
        gap_figure.savefig(gap_save_path, dpi=300, bbox_inches="tight")
        print(f"Gap 图像已保存: {gap_save_path.resolve()}")

        if show:
            plt.show()
        plt.close(figure)
        plt.close(gap_figure)


class AdaptiveAlnsSolver(SimulatedAnnealingSolver):
    """使用多组破坏/修复算子执行自适应大邻域搜索。

    输入：沿用 SimulatedAnnealingSolver 的初始化参数；实际评价固定使用
    evaluate_sp()，确保染色体、目标值和 D5 引导来自同一次 SP 求解。
    输出：由 solve() 返回历史最优染色体及其有限适应度。
    业务目的：保留原 SA 基线不变，在独立求解器中补齐 ALNS 的完整主流程。
    """

    initial_evaluation: SpEvaluation | None = None

    def solve(self) -> tuple[np.ndarray, float]:
        """执行完整自适应大邻域搜索并返回历史最优结果。

        逻辑：初始化原子解状态；每轮按自适应权重选择兼容 D/R，直接分派
        D1～D5 和 R1～R4；同一破坏上下文最多收集六个不同变化候选并逐一
        评价 SP，首个有限候选进入既有 Metropolis 判断，全部不可行才返回
        正无穷；最后执行结果奖励、原子状态替换和尾段算子权重结算。
        输入：无，使用构造阶段保存的初始解、退火参数、领域、RNG 和潮流参考。
        输出：tuple[np.ndarray, float]，历史最优染色体副本及有限适应度。
        业务目的：以一个主方法串联现有算子、候选回退、评价、自适应选择和
        SA 接受规则，且始终绑定 solution、fitness、guidance，防止状态错配。
        """
        self.temperature = self.initial_temperature
        self.iteration = 0
        self.history.clear()
        self.mp_history.clear()
        self.operator_selector = AdaptiveOperatorSelector(self.rng)
        self.current_state = AlnsSolutionState()
        self.candidate_state = AlnsSolutionState()
        self.best_state = AlnsSolutionState()

        initial_evaluation = evaluate_sp(
            self.initial_solution,
            self.domain,
            prev_vi2=self.prev_vi2,
            prev_theta=self.prev_theta,
            iteration=0,
            operator_pair="INIT",
        )
        self.initial_evaluation = initial_evaluation
        if not np.isfinite(initial_evaluation.fitness):
            raise RuntimeError("ALNS 初始方案没有有限 SP 适应度")
        self.current_state.update(self.initial_solution, initial_evaluation)
        self.best_state.update(self.initial_solution, initial_evaluation)
        self.current_solution = self.current_state.solution.copy()
        self.current_fitness = self.current_state.fitness
        self.best_solution = self.best_state.solution.copy()
        self.best_fitness = self.best_state.fitness
        self.history.append(self.best_state.fitness)
        self.record_mp_history(self.best_state.solution, recompute=True)
        print(f"初始适应度: {self.current_state.fitness}")

        while self.iteration < self.max_iterations:
            self.temperature = (
                self.initial_temperature
                * self.cooling_rate ** self.iteration
            )
            destroy_operator, repair_operator = (
                self.operator_selector.select_operator_pair()
            )
            current_solution = self.current_state.solution
            if current_solution is None:
                raise RuntimeError("ALNS 当前原子状态缺少价格染色体")

            if destroy_operator is DestroyOperator.D1:
                destroyed_solution, context = destroy_contiguous_block(
                    current_solution,
                    self.domain,
                    self.rng,
                )
            elif destroy_operator is DestroyOperator.D2:
                destroyed_solution, context = destroy_long_contiguous_block(
                    current_solution,
                    self.domain,
                    self.rng,
                )
            elif destroy_operator is DestroyOperator.D3:
                destroyed_solution, context = destroy_same_period_across_fcs(
                    current_solution,
                    self.domain,
                    self.rng,
                )
            elif destroy_operator is DestroyOperator.D4:
                destroyed_solution, context = destroy_disjoint_regions(
                    current_solution,
                    self.domain,
                    self.rng,
                )
            else:
                guidance = self.current_state.guidance
                if guidance is None:
                    raise RuntimeError("D5 要求当前原子状态包含负荷引导")
                destroyed_solution, context = destroy_load_guided_periods(
                    current_solution,
                    self.domain,
                    self.rng,
                    guidance,
                )

            candidate_solutions: list[np.ndarray] = []
            candidate_keys: set[bytes] = set()
            for _ in range(MAX_REPAIR_ATTEMPTS):
                if destroy_operator in (
                    DestroyOperator.D1,
                    DestroyOperator.D2,
                ):
                    if repair_operator is RepairOperator.R1:
                        repaired_solution = repair_random_feasible(
                            destroyed_solution,
                            context,
                            self.domain,
                            self.rng,
                        )
                    elif repair_operator is RepairOperator.R2:
                        repaired_solution = repair_min_distance(
                            destroyed_solution,
                            context,
                            self.domain,
                            self.rng,
                        )
                    else:
                        repaired_solution = repair_max_distance(
                            destroyed_solution,
                            context,
                            self.domain,
                            self.rng,
                        )
                elif destroy_operator in (
                    DestroyOperator.D3,
                    DestroyOperator.D4,
                ):
                    if repair_operator is RepairOperator.R1:
                        repaired_solution = repair_random_feasible_regions(
                            destroyed_solution,
                            context,
                            self.domain,
                            self.rng,
                        )
                    elif repair_operator is RepairOperator.R2:
                        repaired_solution = repair_min_distance_regions(
                            destroyed_solution,
                            context,
                            self.domain,
                            self.rng,
                        )
                    else:
                        repaired_solution = repair_max_distance_regions(
                            destroyed_solution,
                            context,
                            self.domain,
                            self.rng,
                        )
                else:
                    if repair_operator is not RepairOperator.R4:
                        raise RuntimeError("D5 只能与 R4 配对")
                    repaired_solution = repair_load_guided(
                        destroyed_solution,
                        context,
                        self.domain,
                        self.rng,
                    )

                if np.array_equal(repaired_solution, current_solution):
                    continue
                candidate_key = repaired_solution.tobytes()
                if candidate_key in candidate_keys:
                    continue
                candidate_keys.add(candidate_key)
                candidate_solutions.append(repaired_solution.copy())
                if len(candidate_solutions) == MAX_REPAIR_CANDIDATES:
                    break

            if not candidate_solutions:
                unchanged = True
                candidate_solution = current_solution.copy()
                candidate_evaluation = SpEvaluation(
                    fitness=self.current_state.fitness,
                    guidance=self.current_state.guidance,
                    ev_choices=self.current_state.ev_choices,
                )
                sp_attempt_count = 0
            else:
                unchanged = False
                candidate_solution = candidate_solutions[-1]
                candidate_evaluation = SpEvaluation(
                    fitness=float("inf"),
                    guidance=None,
                )
                sp_attempt_count = 0
                operator_pair = (
                    f"{destroy_operator.value}+{repair_operator.value}"
                )
                for candidate_solution in candidate_solutions:
                    sp_attempt_count += 1
                    candidate_evaluation = evaluate_sp(
                        candidate_solution,
                        self.domain,
                        prev_vi2=self.prev_vi2,
                        prev_theta=self.prev_theta,
                        iteration=self.iteration + 1,
                        operator_pair=operator_pair,
                    )
                    if np.isfinite(candidate_evaluation.fitness):
                        break

            self.candidate_state.clear()
            self.candidate_state.update(
                candidate_solution,
                candidate_evaluation,
            )

            accepted = self.Metropolis_justice(
                self.candidate_state.fitness,
                current_fitness=self.current_state.fitness,
            )
            outcome = classify_search_outcome(
                self.candidate_state.fitness,
                self.current_state.fitness,
                self.best_state.fitness,
                accepted=accepted,
                unchanged=unchanged,
            )
            self.operator_selector.record_result(
                destroy_operator,
                repair_operator,
                outcome,
            )

            best_updated = False
            if accepted:
                self.current_state.update(
                    self.candidate_state.solution,
                    candidate_evaluation,
                )
                if self.current_state.fitness < self.best_state.fitness:
                    self.best_state.update(
                        self.current_state.solution,
                        candidate_evaluation,
                    )
                    best_updated = True

            self.current_solution = self.current_state.solution.copy()
            self.current_fitness = self.current_state.fitness
            self.best_solution = self.best_state.solution.copy()
            self.best_fitness = self.best_state.fitness
            self.history.append(self.best_state.fitness)
            self.record_mp_history(
                self.best_state.solution,
                recompute=best_updated,
            )
            print(
                f"迭代 {self.iteration + 1}: "
                f"温度={self.temperature}, "
                f"算子={destroy_operator.value}+{repair_operator.value}, "
                f"候选池={len(candidate_solutions)}, "
                f"SP尝试={sp_attempt_count}, "
                f"候选适应度={self.candidate_state.fitness}, "
                f"当前适应度={self.current_state.fitness}, "
                f"历史最优适应度={self.best_state.fitness}, "
                f"结果={outcome.value}"
            )
            self.iteration += 1

        self.operator_selector.finish_segment()
        best_solution = self.best_state.solution
        if best_solution is None or not np.isfinite(self.best_state.fitness):
            raise RuntimeError("ALNS 未找到有限适应度的可行解")
        return best_solution.copy(), float(self.best_state.fitness)
