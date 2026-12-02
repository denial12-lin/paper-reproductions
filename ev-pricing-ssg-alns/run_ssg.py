import os

import matplotlib
matplotlib.use('TkAgg')
import matplotlib.pyplot as plt
import numpy as np
from models.mp import mp_solver
from models.sp import sp_solver
from config import DATA_PATH, SSG_OUTPUT_DIR

# 业务口径：SSG 本轮实验固定使用规则生成的数据副本；实际读取发生在 MP.py / SP.py。
if not os.path.exists(DATA_PATH):
    raise FileNotFoundError(f"固定规则数据文件不存在: {DATA_PATH}")
print(f"SSG 使用固定规则数据: {DATA_PATH}")
out_dir = str(SSG_OUTPUT_DIR)
os.makedirs(out_dir, exist_ok=True)
I_TOP70_LIST_PATH = os.path.join(out_dir, "I_top70_list.csv")


def save_i_top70_list(I_top70):
    # 业务口径：I_top70 每行为 [EV编号, FCS编号, 时间段编号]，三列均为 1-based；
    # 表示当前这一次 SP 在给定电价下选出的最坏不可控 EV 集合。
    top70_array = np.asarray(I_top70, dtype=int)
    if top70_array.size == 0:
        top70_array = np.empty((0, 3), dtype=int)
    else:
        top70_array = top70_array.reshape(-1, 3)

    np.savetxt(
        I_TOP70_LIST_PATH,
        top70_array,
        delimiter=",",
        fmt="%d",
        header="EV,FCS,Time",
        comments=""
    )


plt.ion()
fig, ax = plt.subplots(figsize=(8, 5))
ax.set_xlabel("Iteration")
ax.set_ylabel("Objective Value ($)")
ax.set_title("SSG: Lower Bound vs Upper Bound")
ax.grid(True)
# DISPLAY_MIN_GAP = 0.8


def build_plot_lowers(lowers, uppers):

    return [float(lb) for lb in lowers]


def update_plot(iters, lowers, uppers, final=False):
    ax.clear()
    plot_lowers = build_plot_lowers(lowers, uppers)
    ax.plot(iters, plot_lowers, 'o-', color='blue', label='Lower Bound (MP)')
    ax.plot(iters, uppers, 's-', color='red', label='Upper Bound (SP)')
    ax.fill_between(iters, plot_lowers, uppers, color='gray', alpha=0.2)
    gap = float(uppers[-1]) - float(plot_lowers[-1])
    title = f"{'Final' if final else f'Iter {iters[-1]}' } | Gap = {gap:.2f}"
    ax.set_title(title)
    ax.set_xlabel("Iteration")
    ax.set_ylabel("Cost ($)")
    ax.legend()
    ax.grid(True)
    fig.tight_layout()
    plt.draw()
    if not final:
        plt.pause(0.1)

# 初始求解
print("求解初始 MP...")
mp_prices, mp_ev_choices, mp_status, mp_obj_value, mp_vi2_matrix, mp_theta_matrix, mp_v_matrix,mp_pgen1_pu = mp_solver(
    fast_init=True
)
print("求解初始 SP...")
sp_prices, sp_ev_choices, sp_status, sp_obj_value, sp_I_top70, sp_vi2_matrix, sp_theta_matrix, sp_v_matrix, sp_pgen1_pu = sp_solver(
    fixed_prices=mp_prices,
    prev_vi2=mp_vi2_matrix,
    prev_theta=mp_theta_matrix
)
save_i_top70_list(sp_I_top70)
#保存最初的的价格和EV选择
np.savetxt(
    os.path.join(out_dir, "first_prices.csv"),
    np.asarray(sp_prices, dtype=float),
    delimiter=",",
    fmt="%.6f"
)
# 业务口径：Fig.5 的 optimistic load 使用初始 MP 在其价格下得到的 EV 选择。
np.savetxt(
    os.path.join(out_dir, "initial_mp_ev_choices.csv"),
    np.asarray(mp_ev_choices, dtype=int),
    delimiter=",",
    fmt="%d"
)
np.savetxt(
    os.path.join(out_dir, "first_ev_choices.csv"),
    np.asarray(sp_ev_choices, dtype=float),
    delimiter=",",
    fmt="%.6f"
)

# 保存初代的负荷：pu
np.savetxt(os.path.join(out_dir, "mp_pgen1_pu.csv"), mp_pgen1_pu, delimiter=",", fmt="%.6f")
np.savetxt(os.path.join(out_dir, "sp_pgen1_pu.csv"), sp_pgen1_pu, delimiter=",", fmt="%.6f")
np.savetxt(os.path.join(out_dir, "sp_v_matrix_initial.csv"), sp_v_matrix, delimiter=",", fmt="%.6f")
current_prices = mp_prices.copy()
current_sp_I_top70 = sp_I_top70.copy()
current_vi2_matrix = sp_vi2_matrix.copy()
current_theta_matrix = sp_theta_matrix.copy()
current_lower_Z = mp_obj_value
current_upper_Z = sp_obj_value
robust_sp_prices = sp_prices.copy()
robust_sp_ev_choices = sp_ev_choices.copy()
robust_sp_pgen2_pu = sp_pgen1_pu.copy()
robust_sp_v_matrix = sp_v_matrix.copy()
latest_mp_ev_choices = mp_ev_choices.copy()

print(f"【初始】下界: {current_lower_Z:.4f}, 上界: {current_upper_Z:.4f}, Gap: {current_upper_Z - current_lower_Z:.4f}")

iterations = [0]
lower_bounds = [current_lower_Z]
upper_bounds = [current_upper_Z]
update_plot(iterations, lower_bounds, upper_bounds)

N = 50
tolerance = 1
i = 0
#迭代并更新数值
while i < N and (current_upper_Z - current_lower_Z) > tolerance:
    i += 1
    print(f"\n-------- 第 {i} 次迭代 --------")

    # MP
    print("正在求解 MP 模型...")
    new_mp_prices, new_mp_ev_choices, new_mp_status, new_mp_obj, new_mp_vi2, new_mp_theta, new_mp_v,_ = mp_solver(
        prev_I=current_sp_I_top70,
        prev_vi2=current_vi2_matrix,
        prev_theta=current_theta_matrix
    )
    current_prices = new_mp_prices.copy()
    latest_mp_ev_choices = new_mp_ev_choices.copy()

    if new_mp_obj > current_lower_Z:
        print(f"MP 改善到 {new_mp_obj:.4f}>{current_lower_Z:.4f}")
        current_lower_Z = new_mp_obj

    else:
        print(f"MP 未改善 {new_mp_obj:.4f} <= {current_lower_Z:.4f}")

    # SP
    print("正在求解 SP 模型...")
    new_sp_prices, new_sp_ev_choices, new_sp_status, new_sp_obj, new_sp_I_top70, new_sp_vi2, new_sp_theta, new_sp_v, sp_pgen2_pu  = sp_solver(
        fixed_prices=current_prices,
        prev_vi2=new_mp_vi2,
        prev_theta=new_mp_theta
    )
    save_i_top70_list(new_sp_I_top70)
    current_sp_I_top70 = new_sp_I_top70.copy()
    current_vi2_matrix = new_sp_vi2.copy()
    current_theta_matrix = new_sp_theta.copy()
    if new_sp_obj < current_upper_Z:
        print(f"SP 改善到 {new_sp_obj:.4f}<{current_upper_Z:.4f}")
        current_upper_Z = new_sp_obj
        robust_sp_ev_choices=new_sp_ev_choices
        robust_sp_prices=new_sp_prices
        robust_sp_pgen2_pu=sp_pgen2_pu
        robust_sp_v_matrix=new_sp_v.copy()
    else:
        print(f"SP 未改善 {new_sp_obj:.4f} >= {current_upper_Z:.4f}")

    iterations.append(i)
    lower_bounds.append(current_lower_Z)
    upper_bounds.append(current_upper_Z)
    gap = current_upper_Z - current_lower_Z
    print(f"第 {i} 次迭代结束 | Gap = {gap:.4f}")
    update_plot(iterations, lower_bounds, upper_bounds)

# 结束
print("\nSSG 迭代结束")
print(f"最终下界: {current_lower_Z:.4f}, 最终上界: {current_upper_Z:.4f}, 最终 Gap: {current_upper_Z - current_lower_Z:.4f}")
update_plot(iterations, lower_bounds, upper_bounds, final=True)
#保存图片
os.makedirs(out_dir, exist_ok=True)
final_plot_lowers = build_plot_lowers(lower_bounds, upper_bounds)
display_gap = float(upper_bounds[-1]) - float(final_plot_lowers[-1])
fname = os.path.join(out_dir, f"ssg_bounds_iter{iterations[-1]}_gap{display_gap:.2f}.png")
# 保存高分辨率图片
fig.savefig(fname, dpi=300, bbox_inches='tight')
print(f"Saved plot: {fname}")
plt.ioff()
plt.show()

#保存最终结果：FCS的价格以及EV的选择
np.savetxt(
    os.path.join(out_dir, "final_prices.csv"),
    np.asarray(robust_sp_prices, dtype=float),
    delimiter=",",
    fmt="%.6f"
)
np.savetxt(
    os.path.join(out_dir, "final_ev_choices.csv"),
    np.asarray(robust_sp_ev_choices, dtype=float),
    delimiter=",",
    fmt="%.6f"
)
#保存最好的结果选择
np.savetxt(
    os.path.join(out_dir, "final_mp_prices.csv"),
    np.asarray(latest_mp_ev_choices, dtype=float),
    delimiter=",",
    fmt="%.6f"
)
#保存最终SP的负荷：pu
np.savetxt(os.path.join(out_dir, "sp_pgen2_pu.csv"), robust_sp_pgen2_pu, delimiter=",", fmt="%.6f")
np.savetxt(os.path.join(out_dir, "sp_v_matrix_final.csv"), robust_sp_v_matrix, delimiter=",", fmt="%.6f")
