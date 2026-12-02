# 数据说明

所有数据均从原研究目录复制，文件内容保持不变。

## 文件来源

| 整理版位置 | 原位置 | 用途 |
| --- | --- | --- |
| `raw/case69.m` | `case69.m` | 69 节点配电网案例文本及来源注释 |
| `raw/case69_arrays.npz` | `case69_arrays.npz` | 固定数据生成脚本使用的配电网数组 |
| `example/ssg_input_data_fixed.npz` | `experiments/exp_001/data/ssg_input_data_fixed.npz` | MP/SP 实际读取的完整默认输入 |
| `example/*.csv` | `experiments/exp_001/data/*.csv` | EV 参数、行驶时间和时间不适感的可读表格 |
| `example/fixed_data_summary.txt` | `experiments/exp_001/data/fixed_data_summary.txt` | 原数据生成摘要 |

`case69.m` 保留了原始来源注释，包括 Baran 与 Wu 的 1989 年论文，
DOI：[10.1109/61.19265](https://doi.org/10.1109/61.19265)。
此处记录原文件中的来源信息；第三方数据的再分发条件尚未另行核验。

## 输入含义

- `bus`、`branch`、`gen`：母线、支路和发电机数组，配套列名保存在 NPZ 中。
- `T`、`N_ev`、`K`：时段数、EV 数和充电站数。
- `price_segments`：电价离散档位。
- `base_load`、`base_q_load`、`pv_power`：节点有功负荷、无功负荷和光伏出力。
- `alpha`、`beta`、`gamma`：EV 的价格、行驶和时间偏好权重。
- `T_tr`、`eta`、`delta_n`：行驶时间、时间不适感和用户选择参数。

默认数据为 24 时段、50 辆 EV、4 个充电站，`baseMVA=10.0`。
功率建模采用标幺值，转为 MW 时乘 `baseMVA`；默认单车充电功率为 0.08 MW。
EV 选择结果中的充电站和时段编号采用 1-based 口径，读取代码保留原处理方式。

## 生成

在仓库根目录执行 `python generate_data.py`。
脚本读取 `raw/case69_arrays.npz`，写入 `example/` 下的 NPZ、CSV 和摘要。
整理时未重生成或覆盖附带的原数据副本。
