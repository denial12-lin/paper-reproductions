"""自适应 ALNS 与 MP/SP 集成的程序入口。"""

import numpy as np

from alns import (
    AdaptiveAlnsSolver,
    build_default_domain,
    encode_prices,
)
from config import ALNS_OUTPUT_DIR


def main() -> None:
    """执行完整的 MP-ALNS-SP 求解流程。

    逻辑：调用时才导入并运行 MP，编码 MP 初始价格后创建 150 次迭代的
    AdaptiveAlnsSolver，原子保留初始与最优 SP 的 EV 选择，输出最优价格方案，
    将三阶段绘图数据、最优实际电价矩阵和 ALNS 收敛曲线统一保存到
    ALNS_OUTPUT_DIR，最后固定该价格方案并沿用首次 MP 的潮流参考点重新求解 MP。
    输入：无；使用项目 MP/SP 默认数据与参数。
    输出：None；打印求解与固定价格复算结果，写入三份 EV 选择 CSV、
    best_prices.csv 和收敛图。
    业务目的：提供项目正式 ALNS 运行入口，同时保留 sa_in_SP.py 作为 SA 基线。
    """
    from models.mp import mp_solver

    (
        mp_prices,
        mp_ev_choices,
        _,
        mp_obj_value,
        mp_vi2_matrix,
        mp_theta_matrix,
        _,
        _,
    ) = mp_solver(fast_init=True)
    print(f"MP 目标函数值: {mp_obj_value}")
    print("MP 幅值的平方参考点: vi2")
    print(mp_vi2_matrix)
    print("MP 相角参考点: theta")
    print(mp_theta_matrix)
    domain = build_default_domain()
    initial_solution = encode_prices(mp_prices, domain)

    def evaluate_mp_objective(chromosome: np.ndarray) -> float:
        """计算指定价格染色体对应的固定价格 MP 目标值。

        逻辑：将整数染色体解码为实际价格矩阵，复用首次 MP 的潮流参考点，
        固定该价格重新求解 MP，并提取目标函数值。
        输入：np.ndarray，一维整数价格染色体。
        输出：float，固定该价格方案后的 MP 目标函数值。
        业务目的：为 ALNS 的每个历史最优价格点提供同方案 MP 对照值。
        """
        _, decoded_prices = AdaptiveAlnsSolver.decode_chromosome(
            chromosome,
            domain=domain,
        )
        mp_result = mp_solver(
            prev_vi2=mp_vi2_matrix,
            prev_theta=mp_theta_matrix,
            fixed_prices=decoded_prices,
            enable_log=False,
        )
        mp_objective = float(mp_result[3])
        print(f"历史最优染色体对应 MP 目标函数值: {mp_objective}")
        return mp_objective

    solver = AdaptiveAlnsSolver(
        initial_solution=initial_solution,
        max_iterations=250,
        prev_vi2=mp_vi2_matrix,
        prev_theta=mp_theta_matrix,
        domain=domain,
        mp_objective_evaluator=evaluate_mp_objective,
    )
    best_solution, best_fitness = solver.solve()
    best_offsets, best_prices = solver.decode_chromosome(
        best_solution,
        domain=domain,
    )

    print(f"ALNS 最优适应度: {best_fitness}")
    print("最优价格档位矩阵:")
    print(best_offsets)
    print("最优实际电价矩阵:")
    print(best_prices)

    initial_evaluation = solver.initial_evaluation
    initial_sp_choices = (
        None if initial_evaluation is None else initial_evaluation.ev_choices
    )
    final_sp_choices = solver.best_state.ev_choices
    choices_by_filename = {
        "initial_mp_ev_choices.csv": np.asarray(mp_ev_choices),
        "first_ev_choices.csv": initial_sp_choices,
        "final_ev_choices.csv": final_sp_choices,
    }
    expected_shape = np.asarray(mp_ev_choices).shape
    if len(expected_shape) != 2 or expected_shape[0] == 0 or expected_shape[1] != 2:
        raise RuntimeError(
            f"初始 MP EV 选择形状必须为 (N_ev, 2)，实际为 {expected_shape}"
        )
    for filename, choices in choices_by_filename.items():
        if choices is None:
            raise RuntimeError(f"缺少与 ALNS 同次评价绑定的 EV 选择: {filename}")
        choices_array = np.asarray(choices)
        if choices_array.shape != expected_shape:
            raise RuntimeError(
                f"{filename} 形状必须为 {expected_shape}，实际为 {choices_array.shape}"
            )
        if not np.issubdtype(choices_array.dtype, np.integer):
            raise RuntimeError(f"{filename} 必须是整数 EV 选择矩阵")

    ALNS_OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    for filename, choices in choices_by_filename.items():
        choices_path = ALNS_OUTPUT_DIR / filename
        np.savetxt(
            choices_path,
            np.asarray(choices, dtype=int),
            delimiter=",",
            fmt="%d",
        )
        print(f"EV 选择已保存: {choices_path.resolve()}")

    best_prices_path = ALNS_OUTPUT_DIR / "best_prices.csv"
    np.savetxt(best_prices_path, best_prices, delimiter=",", fmt="%.4f")
    print(f"最优实际电价矩阵已保存: {best_prices_path.resolve()}")

    solver.plot_history(
        output_path=ALNS_OUTPUT_DIR / "alns_iteration_history.png",
        title="ALNS Iteration History",
    )

    (
        _,
        _,
        _,
        fixed_price_mp_obj_value,
        _,
        _,
        _,
        _,
    ) = mp_solver(
        prev_vi2=mp_vi2_matrix,
        prev_theta=mp_theta_matrix,
        fixed_prices=best_prices,
        enable_log=True,
    )
    print(f"固定 ALNS 最优价格后的 MP 目标函数值: {fixed_price_mp_obj_value}")


if __name__ == "__main__":
    main()