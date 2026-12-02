# EV Pricing: SSG and ALNS

## 参考论文与研究背景

本项目参考以下论文，开展考虑用户选择不确定性的电动汽车鲁棒定价研究：

> Weile Kong, Hongxing Ye, and Yinyin Ge. **Robust Price-Based EV Load Management Considering Human-Choice Uncertainty**. *IEEE Transactions on Transportation Electrification*, 2025.
>
> DOI: [10.1109/TTE.2024.3385547](https://doi.org/10.1109/TTE.2024.3385547)

该论文研究如何通过不同充电站、不同时间段的电价引导电动汽车充电，并提出了考虑用户选择不确定性的鲁棒负荷管理模型和 SSG 求解方法。用户在充电费用、出行代价和时间便利性之间权衡时，可能接受多个成本相近的充电方案，因此同一套电价并不能唯一确定用户的实际选择。不同选择会改变充电负荷的时空分布，进而影响城市电网的发电成本。

本项目关注的目标是在用户选择不确定性下，尽量降低城市电网的发电成本：针对每套候选电价评估模型允许的最坏情形，再寻找使这一最坏情形成本尽可能低的鲁棒价格。

## SSG 算法的局限

在本项目对上述论文的 SSG 算法进行复现时，我们观察到，**SSG 的求解表现对输入数据特征具有较强依赖**。因此，论文算例中的求解表现需要在其他数据条件下进一步检验，其适用范围与求解效果仍需结合具体实验评估。

这一复现观察促使我们在保留 SSG 实现的同时，探索面向不同数据特征的鲁棒价格搜索方法。

## 本项目工作：SSG 复现与 ALNS-SP

本项目复现了原论文的 SSG 算法，并在此基础上提出并实现了一种结合自适应大邻域搜索（ALNS）与最坏情形子问题（SP）的算法，称为 **ALNS-SP**。

ALNS-SP 将价格搜索与最坏情形成本评价结合：

- **SP 负责最坏情形评价。** 固定候选价格后，在模型约束允许的用户选择与电网运行方案中，以最大化电网发电成本为目标求解，评价该价格对应的最坏情形成本。
- **ALNS 负责鲁棒价格搜索。** 通过破坏、修复和自适应算子选择生成候选价格，将 SP 返回的发电成本作为评价值，以最小化这一最坏情形成本为目标持续搜索并更新价格方案。

本方法的目标是：**面向不同数据特征，寻找使最坏情形下电网发电成本尽可能低的鲁棒价格。**

SSG 与 ALNS-SP 共用 MP/SP 模型和输入数据。ALNS-SP 采用启发式搜索，返回本次搜索中找到的最优可行方案；具体求解效果和适用范围需要结合实验评估。

使用原论文的模型与方法时，请引用上述论文；使用本项目代码时，还须按“使用与引用”一节注明本项目作者及项目来源。

## 文件结构

```text
run_ssg.py                  SSG 运行入口
run_alns.py                 ALNS-SP 运行入口
generate_data.py            固定 EV 示例数据生成脚本
config.py                   输入和输出路径
CITATION.cff                作者署名及项目引用信息
models/                     MP 与 SP 模型
alns/                       编码、破坏、修复、自适应选择、评价与求解器
data/raw/                   Case 69 原始文件及数组
data/example/               默认示例 NPZ、CSV 和数据说明
scripts/plot_fig5_fig8.py    ALNS 结果的 Fig.5/Fig.8 绘图脚本
docs/file_manifest.json     文件来源和导入调整记录
results/reference/          原项目已有结果的文件快照
outputs/                    本目录运行时生成的结果，Git 忽略
local_audit/                本次整理的本地核验资料，Git 忽略
```



## 环境

整理时核验的本地环境为 Python 3.11.15；依赖版本记录在 `requirements.txt`。
在已创建的 Python 3.11 环境中，可以通过以下命令安装依赖：

```powershell
python -m pip install -r requirements.txt
```

SSG 保留了原代码的 `TkAgg` 后端和交互式绘图，需要可用的 Tk 与桌面显示环境。
Gurobi Optimizer 需要单独配置适用于本模型规模的许可证；本目录不包含求解器安装包或许可文件。
参见 [Gurobi 许可证说明](https://support.gurobi.com/hc/en-us/articles/12684663118993-How-do-I-obtain-a-Gurobi-license)。

## 运行

在此仓库根目录运行以下命令，SSG 与 ALNS 分别执行：

```powershell
python run_ssg.py
python run_alns.py
```

默认直接使用附带的 `data/example/ssg_input_data_fixed.npz`，通常无需重新生成数据。
需要重新生成时运行：

```powershell
python generate_data.py
```

该命令读取 `data/raw/case69_arrays.npz`，更新此整理副本的 `data/example/`。
数据来源、字段和单位说明见 [data/README.md](data/README.md)。

运行 ALNS 得到结果后，可生成 Fig.5/Fig.8：

```powershell
python -m scripts.plot_fig5_fig8
```

SSG 结果位于 `outputs/exp_001/ssg/`，ALNS 主结果位于 `outputs/exp_001/alnsfile/`，
绘图位于 `outputs/exp_001/figures/`，诊断文件位于 `outputs/exp_001/iisfile/`。
保留的 MP/SP 写出逻辑仍使用 `SSG_OUTPUT_DIR`，因此运行 ALNS 时共享模型也可能更新 `ssg/` 子目录。

## 实现与参数

SSG 的原顶层执行方式保留，导入 `run_ssg` 会启动求解，请使用上述运行命令。
ALNS 的配置在 `run_alns.py` 的 `AdaptiveAlnsSolver(...)` 调用处，
原有入口的迭代上限为 250；注释中的历史表述可能与实现存在差异。
修改默认数据和输出位置时编辑 `config.py`；算法参数仍由原算法文件管理。

## 参考结果与验证范围

`results/reference/` 是原 `experiments/exp_001/` 中已有文件的原样快照，
用于查看输出格式。各子目录可能来自不同历史运行，未确认与本次默认数据或当前源码为同次实验，
不可据此直接作同条件性能对比。文件来源见 [文件清单](docs/file_manifest.json)。

本次文件整理的验证记录在 `local_audit/validation_report.json`，未重新运行完整 SSG/ALNS 优化。

## 使用与引用

本项目作者：**苏云帆**。单位：**大连理工大学交通运输系**。

使用本项目的代码、算法实现或实验结果时，必须引用本项目，并注明作者苏云帆及项目来源。
在论文、研究报告或其他公开成果中使用本项目时，请在参考文献或相应说明中保留引用信息。

推荐引用：

> 苏云帆. EV Pricing: SSG and ALNS [计算机软件].

GitHub 仓库链接将在确定后补充。引用元数据见 [CITATION.cff](CITATION.cff)。
本项目不添加开源许可证；Gurobi 的求解器许可证仍需由运行者单独配置。
