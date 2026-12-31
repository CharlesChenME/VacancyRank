# VacancyRank · 氧空位计算先选哪个位点？

一个氧化物里可能有多个不等价氧位点。给定晶体结构和空位电荷态，VacancyRank 用局域环境对这些位点排序，帮助决定下一步优先做哪些 DFT 计算。

**[打开在线演示 →](https://charleschenme.github.io/VacancyRank/)** · [英文主页](README.md) · [标签与数据审计](DATA.md) · [方法、验证与适用范围](METHODS.md)

[![离线浏览器展示 C2/m 二氧化钛中四个不等价氧位点的局域环境与能量对比](docs/assets/explorer.png)](https://charleschenme.github.io/VacancyRank/)

## 一分钟试用

下载整个仓库，直接在本地浏览器打开 `docs/index.html`。演示用的是已经算好的折外预测，完全离线。选择不同的氧位点、切换电荷态、拖动旋转局域结构，或者隐藏 DFT 答案后再比较。

- **TiO₂，+2**　这里是 C2/m 结构。模型和 DFT 都把 O3 排在第一位。
- **ZrO₂**　从中性切换到 +2 时，DFT 最低能位点从 O2 变为 O1。
- **Tl₂Pt₂O₇，中性**　五个模型一致选错，错过最低能位点的代价约 1.286 eV。模型投票不能直接当成置信概率。
- **Li₂SiO₃，+1**　源数据的两种能量参考给出不同排序。这个例子说明了训练之前为什么要先核对标签定义。

## 输入自己的结构

在仓库根目录使用 Python 3.10 或更新版本，建议创建单独的虚拟环境。

```bash
python -m pip install .
vacancyrank rank examples/TiO2.cif -q 2
vacancyrank rank examples/TiO2.cif -q 2 --top 2 --export runs/ti-shortlist
vacancyrank replay Li2SiO3 -q 1 --json
```

`rank` 支持单个有序周期性 CIF 或 POSCAR。`--export` 为每个候选分别从原始晶胞移除一个 O，保存未弛豫的 VASP 结构和清单。编号从 0 开始，针对读入后的原始结构。需自行检查超胞尺寸、磁构型、电子数、泛函和有限尺寸修正。POSCAR 本身不设置电荷态。

## 先看科学问题，再看模型

训练目标是**同一晶体、同一电荷态下不同位点的相对能量**。在 [Kumagai 等人的公开数据库](https://github.com/kumagai-group/oxygen_vacancies_db) 中，机器学习表使用了与氧位点局域势有关的能量参考。这里从缺陷明细中重新加总形成能、点电荷项和对齐项，再减去组内最低能量。两种口径在 774 个带电任务中有 363 个给出不同首选，466 个中性任务全部一致。原始工作与本项目所回答的问题不同。[逐项核算](DATA.md#one-ranking-that-changes)

模型仅用完整晶体几何和元素信息。在 601 种化学式中保留 1,240 个排序任务，按元素集合划分五折，同一化学体系的所有化学计量、位点和电荷态始终在同一折。输入是 55 个特征，训练时学习位点对之间的能量差。工具随附训练好的参数，预测时无需安装 PyTorch。

| 方法 | 首选命中 | 前两位覆盖 | 首选平均能量损失 |
|---|---:|---:|---:|
| 随机抽取的理论期望 | 39.2% | 78.4% | 234.8 meV |
| 岭回归 | 60.4% | 87.6% | 96.8 meV |
| 极端随机树 | **68.8%** | 90.6% | **67.9 meV** |
| 五个随机种子的神经网络集成 | 66.6% | **91.5%** | 71.8 meV |

首选命中即选中 DFT 最低能位点。神经网络和树模型首选命中率差值的配对自助法 95% 区间包含零。另有 570 组本来就只有两个选项。只看至少三个选项的 670 组，神经网络前两位覆盖率为 **84.3%**。这些数字来自公开数据回测，尚无真实算时节省或前瞻实验验证。

## 局限和复现

适用[元素清单](vacancyrank/data/elements.json)里没有 Fe。当前版本不适合直接预测 FeO、极化子局域态、绝对形成能、平衡缺陷浓度或电荷转变能级。训练样本筛掉了缺失记录、浅能级和异常重构等情况，而新结构有哪些异常通常要算完才知道。最终决定仍需要 DFT 核验。

```bash
python -m pip install ".[train,dev]"
python -m pytest -q
python -m tools.train --out runs/new
python -m tools.replay --out runs/new --weights runs/new/weights.json
python -m tools.trees --out runs/trees
```

原始数据来源为 [Kumagai、Tsunoda、Takahashi 和 Oba 的论文](https://doi.org/10.1103/PhysRevMaterials.5.123803)，按 [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/) 使用。项目对数据进行了筛选、重算相对能、格式转换与排序。[完整出处与复现](DATA.md)
