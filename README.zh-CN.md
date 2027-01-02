<p><a href="https://byhaochen.github.io/VacancyRank/"><picture><source media="(max-width: 700px) and (prefers-color-scheme: dark)" srcset="https://raw.githubusercontent.com/byhaochen/VacancyRank/main/assets/readme/zh-night-small.webp?v=a0eea25630"><source media="(max-width: 700px)" srcset="https://raw.githubusercontent.com/byhaochen/VacancyRank/main/assets/readme/zh-day-small.webp?v=3b4f531238"><source media="(prefers-color-scheme: dark)" srcset="https://raw.githubusercontent.com/byhaochen/VacancyRank/main/assets/readme/zh-night.webp?v=cdad22768e"><img width="100%" src="https://raw.githubusercontent.com/byhaochen/VacancyRank/main/assets/readme/zh-day.webp?v=a92f83d7f9" alt="VacancyRank · 氧空位排序。橙色标出 ZrO₂ 中的两种氧位点，空着的 O1 与三个锆原子相邻，实心的 O2 与四个锆原子相邻。打开交互演示。"></picture></a></p>

**[打开演示](https://byhaochen.github.io/VacancyRank/)** · [English](README.md) · [方法](METHODS.md) · [逐位点预测](benchmarks/predictions.csv)

给定氧化物晶体结构和空位电荷态，VacancyRank 用小型 PyTorch 模型给不等价氧位点排序。输入 CIF 或 POSCAR，即可在本机 CPU 上生成供密度泛函理论（DFT）计算使用的候选结构。

在有三到四个候选位点的 670 组测试中，每组只选前两名，就有 **565 组（84.3%）** 命中 DFT 最低能位点。

## 电荷态改变，首选位点反转

在 [ZrO₂](examples/ZrO2.cif) 中，O1 有三个近邻锆原子，O2 有四个。主图左侧的橙色标记表示 O1 处的空位，右侧的橙色实心球表示 O2 处的氧原子。在 **O2** 形成中性空位所需的能量更低。电荷变为 +1 或 +2 时，**O1** 的能量更低。

<p><picture><source media="(max-width: 700px) and (prefers-color-scheme: dark)" srcset="https://raw.githubusercontent.com/byhaochen/VacancyRank/main/assets/readme/charge-zh-night-small.svg?v=bc9b41f4f4"><source media="(max-width: 700px)" srcset="https://raw.githubusercontent.com/byhaochen/VacancyRank/main/assets/readme/charge-zh-day-small.svg?v=9be1ae9877"><source media="(prefers-color-scheme: dark)" srcset="https://raw.githubusercontent.com/byhaochen/VacancyRank/main/assets/readme/charge-zh-night.svg?v=67e83b7a68"><img width="100%" src="https://raw.githubusercontent.com/byhaochen/VacancyRank/main/assets/readme/charge-zh-day.svg?v=c835f2a323" alt="ZrO₂ 中 O1 相对 O2 的能量差。电荷为 0、+1、+2 时，DFT 分别得到 +0.088、−0.410、−0.774 eV，模型分别给出 +0.128、−0.248、−0.541 eV。"></picture></p>

在[交互演示](https://byhaochen.github.io/VacancyRank/)里选择 **Charge reversal**，把电荷从 0 切换到 +2。模型在三个电荷态下都排对了次序，但在 +2 时低估了两位点的能量差，预测为 0.541 eV，DFT 参考值为 0.774 eV。

[![在 TiO₂ 的四个不等价氧位点间切换，并对照 DFT 结果。](docs/assets/explorer.png)](https://byhaochen.github.io/VacancyRank/)

<details>
<summary>查看局域结构、一次模型误判和能量参考的影响</summary>

- **TiO₂，+2**　先隐藏 DFT 结果，旋转局域结构，从四个位点里选一个，再揭晓结果。
- **Tl₂Pt₂O₇，中性**　五个网络都选了 O1，实际 O2 低了 1.286 eV。全票通过也会判断失误。
- **Li₂SiO₃，+1**　改变能量参考后，两个位点的排序发生反转。[查看原始记录和逐项核算。](DATA.md#one-ranking-that-changes)

</details>

下载仓库后，直接用浏览器打开 [docs/index.html](docs/index.html) 即可离线查看已保存的折外预测。给自己的结构打分请用下方命令行。

## 输入自己的结构

在仓库根目录使用 Python 3.10 或更新版本创建并激活虚拟环境，运行以下命令。

```bash
python -m pip install .
vacancyrank rank examples/TiO2.cif -q 2
vacancyrank rank examples/TiO2.cif -q 2 --top 2 --export runs/ti-shortlist
vacancyrank replay Li2SiO3 -q 1 --json
```

第一条排序命令使用 C2/m 结构的 TiO₂，输出如下。

```text
O-Ti  q=+2  |  fold 0  |  5 networks
site   index   mult.   relative (eV)   votes
O3        72      24          0.0000       4
O2        60      24          0.3283       1
O1        48      24          0.8389       0
O4        96      24          0.9118       0
```

**O3** 代表由 24 个对称等价氧原子组成的一组位点。代表原子在读入后的结构中编号为 72，从 0 开始计数。调整原子顺序后，组名可能改变。最后一列的 4 表示五个网络中有四个把 O3 排在第一位。

`--export` 会新建目录，写入 JSON 清单和每个候选对应的未弛豫 VASP 结构。每个结构从原始晶胞移除一个氧。**POSCAR 本身不设置空位电荷。** 开始 DFT 计算前，请确认超胞尺寸、电子数、磁构型、泛函和有限尺寸修正。

一次只读入一个有序周期性晶体，所含元素须在[支持清单](vacancyrank/data/elements.json)内。**当前不含 Fe**，不能直接用于 FeO。所有氧位点对称等价时，无需排序。实验坐标存在噪声时，请检查分组是否合理，必要时调整 spglib 的对称性容差 `--symprec`，默认值为 0.001 Å。

## 模型学到了什么

**先确定能量参考。** 对照[两套能量定义](DATA.md#one-ranking-that-changes)后，我发现 774 组带电任务中有 **363 组**的最低能位点会随定义改变，466 组中性任务的首选则全部一致。为比较同一晶体和电荷态下的不同位点，我把形成能、点电荷项和对齐项重新加总，再减去各组最低能量。

**再学习位点之间的能量差。** ASE 读取结构，spglib 识别不等价位点。[PyTorch 网络](vacancyrank/fit.py)从完整晶体的 [55 个特征](vacancyrank/features.py)学习位点对之间的能量差，每个电荷态对应一个输出。命令行使用随仓库提供的五组权重取平均，推理时无需安装 PyTorch。

## 选一个和选两个，差多少？

评测包含 **601 种氧化物、1,240 组排序任务**。按元素集合划分五折，同一化学体系的所有结构、位点和电荷态留在同一折。519 个化学体系各参与一次折外测试。

命中指候选中包含修正后的 DFT 最低能位点。平均能量损失指只选首位时，相比真正最低能位点平均高出的能量。

<p><picture><source media="(max-width: 700px) and (prefers-color-scheme: dark)" srcset="https://raw.githubusercontent.com/byhaochen/VacancyRank/main/assets/readme/benchmark-zh-night-small.svg?v=4008e1cafc"><source media="(max-width: 700px)" srcset="https://raw.githubusercontent.com/byhaochen/VacancyRank/main/assets/readme/benchmark-zh-day-small.svg?v=1f3e95842b"><source media="(prefers-color-scheme: dark)" srcset="https://raw.githubusercontent.com/byhaochen/VacancyRank/main/assets/readme/benchmark-zh-night.svg?v=fcd022023e"><img width="100%" src="https://raw.githubusercontent.com/byhaochen/VacancyRank/main/assets/readme/benchmark-zh-day.svg?v=c9547ecb1b" alt="1,240 组折外氧空位排序任务的命中率与平均能量损失对比：VacancyRank、成对极端随机树、成对岭回归、最低局域势近似值、最低平滑配位数和随机抽取期望。"></picture></p>

| 方法 | 首选命中 | 前两位覆盖 | 平均能量损失 |
|:--|--:|--:|--:|
| 随机抽取的理论期望 | 39.2% | 78.4% | 234.8 meV |
| 最低平滑配位数 | 46.5% | 84.4% | 202.7 meV |
| 最低局域势近似值 | 50.7% | 82.2% | 143.7 meV |
| 成对岭回归 | 60.4% | 87.6% | 96.8 meV |
| 成对极端随机树 | **68.8%** | 90.6% | **67.9 meV** |
| VacancyRank | 66.6% | **91.5%** | 71.8 meV |

**只算一个位点时**，极端随机树的首选命中率最高。神经网络在 1,240 组中命中 826 组。神经网络与树模型首选命中率之差的配对自助法 95% 区间为 −5.1 到 +0.9 个百分点，尚不足以判断谁稳定领先。

**可以算两个位点时**，其中 570 组原本就只有两个选项，必然命中。去掉这些组后，神经网络的覆盖率从 91.5% 降至 **84.3%**。以上为已有数据回测，未测量实际节省的 DFT 机时。

[评测细节](METHODS.md#evaluation-contract) · [逐位点预测](benchmarks/predictions.csv) · [树模型结果](benchmarks/trees.json)

## 复现实验

仓库已包含筛选后的结构、参考标签和各折模型权重。回放无需下载模型、安装 CUDA 或运行 DFT 软件。要使用测试过的 Python 3.12 依赖版本，可在安装命令中加入 `-c constraints.txt`。

```bash
python -m pip install ".[train,dev]"
python -m pytest -q
python -m tools.replay --out runs/replay
python -m tools.train --out runs/new
python -m tools.replay --weights runs/new/weights.json --out runs/new --demo runs/new/data.js
python -m tools.trees --out runs/trees
```

[自动测试](https://github.com/byhaochen/VacancyRank/actions/workflows/test.yml) · [数据审计](DATA.md) · [重建数据集](DATA.md#rebuild-from-source) · [模型与局限](METHODS.md)

## 适用范围与数据来源

本项目只比较同一晶体、同一电荷态下各位点的相对能量，不能跨行判断哪个电荷态更稳定。它无法给出绝对形成能、平衡缺陷浓度、极化子局域态、电荷转变能级或服役稳定性。筛选训练数据时剔除的部分异常重构和浅能级情况，在新计算中仍可能出现。最终结果需要用 DFT 核验。

晶体结构、能量记录和主图中的 ZrO₂ 局域环境改编自 [Kumagai、Tsunoda、Takahashi 和 Oba 的论文](https://doi.org/10.1103/PhysRevMaterials.5.123803)及其[氧空位数据库](https://github.com/kumagai-group/oxygen_vacancies_db)，遵循 [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/)。[处理步骤](DATA.md)包括筛选、重建能量、计算相对值、格式转换与排序。主图沿用体相原子坐标，示意从 O1 位点移除一个氧原子后、结构弛豫前的局域环境。
