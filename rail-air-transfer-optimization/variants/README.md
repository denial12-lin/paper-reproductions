# 其他算法实现

本目录保留原研究项目中的四份算法。其中三份文件逐字节复制；`newmopso.py` 经授权增加 `Tchebicheff` 导入，并将 MOEA/D 的 `decomposition` 参数改为 `Tchebicheff()` 对象。目标函数、算法参数、惩罚、初始化、绘图和算法切换逻辑保持原样。两个主算法入口在上级项目目录。

所有命令均从项目根目录执行，使用 `python -m`，以便读取根目录的 Excel，并找到 `all_data`、`distribution` 模块。不要直接执行 `python variants/文件名.py`。

| 原文件与当前文件名 | 实现及区别 | 运行命令 |
| --- | --- | --- |
| `functionnsga2.py` | 自行实现的 NSGA-II，同时编码航班调整与旅客分配；默认 200 代、种群 50 | `python -m variants.functionnsga2` |
| `newnsga2.py` | 自行实现的 NSGA-II，调用根目录的分配模型；默认 150 代、种群 75 | `python -m variants.newnsga2` |
| `pynsga2.py` | pymoo NSGA-II，文件内部另含分配函数；默认 200 代、种群 100，传入 `seed=1` | `python -m variants.pynsga2` |
| `newmopso.py` | pymoo 实验实现；依次尝试 MOPSO、AGE-MOEA、MOEA/D，实际算法取决于导入结果；各路径为 150 代，传入 `seed=42` | `python -m variants.newmopso` |

pymoo 变体需要额外依赖。在已配置好的 Python 环境中，从项目根目录安装：

```powershell
python -m pip install -r variants/requirements.txt
```

本次记录的 pymoo 版本为 0.6.1.5。`newmopso.py` 的 MOEA/D 分解对象接口已修复；完整优化尚未重跑。该环境中 MOPSO 模块不可用，AGE-MOEA 可导入，直接运行通常选择 AGE-MOEA。原切换逻辑只捕获 `ImportError`，一般运行异常不会自动触发后备算法。

`pynsga2.py` 没有主入口保护，导入就会开始优化。其他文件也会在导入时读取 Excel。原来的行为保持不变，勿将这些文件当作没有副作用的通用库模块。

不同实现中，目标函数、惩罚项和舒适时间参数的定义存在差异。例如，共用的 `distribution.py` 使用 `[15, 60]` 的舒适时间范围，部分算法文件保留 `[80, 110]` 的定义；调用共用分配器时，分配成本按分配器中的值计算。整理版没有合并这些参数。

`functionnsga2.py`、`newnsga2.py`、`newmopso.py` 向项目根目录写出 `output_*.csv`，其中一些命名相同；运行前另存需要保留的旧输出。`pynsga2.py` 仅将目标值和调整方案打印到终端，不导出 CSV。已有历史结果快照位于 `results/reference/`，不受这些输出文件名影响。

`newnsga2.py` 和 `newmopso.py` 调用共用分配器，需要 Gurobi 命令行求解器；`pynsga2.py` 的内部分配器使用 PuLP 的 `PULP_CBC_CMD`（CBC）；`functionnsga2.py` 自行编码分配方案，不调用外部整数规划求解器。

其余环境、数据和引用要求见 [项目说明](../README.md)。
