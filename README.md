# OAFES：有机人工场演化系统

[![Python 3.8+](https://img.shields.io/badge/python-3.8+-blue.svg)](https://www.python.org/downloads/)
[![PyTorch 2.0+](https://img.shields.io/badge/pytorch-2.0+-ee4c2c.svg)](https://pytorch.org/)

**OAFES（Organic Artificial Field Evolution System）** 是一个基于 PyTorch 的神经网络框架，用于图像和点云分类。它将视觉理解建模为**偏微分方程（PDE）场演化过程**。

与堆叠离散层的传统 CNN 不同，OAFES 将输入数据表示为四种相互作用的物理场——**几何场 $\Phi_g$、颜色场 $\Phi_c$、特征场 $\Phi_f$、势场 $\Phi_p$**——并通过反应-扩散 PDE 系统驱动其随时间演化。演化完成后，系统将场"坍缩"为紧凑的标记（Token）表示用于分类。
> [!IMPORTANT]
> 本项目的训练速度为普通CNN的5~10倍慢，不要用于生产环境，不然你会被硬控几天。            
> 目前仅建议作为理论原型学习。
---

## 目录

- [核心思想](#核心思想)
- [架构概览](#架构概览)
- [安装](#安装)
- [快速开始](#快速开始)
- [组件详解](#组件详解)
  - [场编码器](#场编码器)
  - [PDE 演化引擎](#pde-演化引擎)
  - [三尺度层次](#三尺度层次)
  - [共振机制](#共振机制)
  - [语义坍缩](#语义坍缩)
  - [训练工具](#训练工具)
- [项目结构](#项目结构)
- [实验结果](#实验结果)
- [引用](#引用)

---

## 核心思想

OAFES 将图像分类重新定义为物理系统的动力学过程。控制方程为耦合一阶 PDE 系统：

$$
\frac{\partial \Phi_i}{\partial t} = \underbrace{\mathcal{D}_i(\Phi_i)}_{\text{各向异性扩散}} + \underbrace{\mathcal{R}_i(\Phi_i, \nabla\Phi_i, \Phi_c)}_{\text{Allen-Cahn 反应}} + \underbrace{\sum_{j \neq i} \mathcal{C}_{ij}(\Phi_i, \Phi_j)}_{\text{场间耦合}} + \underbrace{\mathcal{M}_i(\Psi_{\text{text}})}_{\text{文本驱动}}
$$

其中 $i \in \{g, c, f, p\}$ 依次对应几何、颜色、特征、势场。

演化通过**微观→介观→宏观**三个尺度层次进行，逐步从局部细节过渡到全局语义理解。

---

## 架构概览

```
输入图像
    │
    ▼
┌─────────────────────────────────────┐
│        场初始化（KAN 编码）           │
│  Φ_g  Φ_c  Φ_f  Φ_p                  │
└────────────┬────────────────────────┘
             │
             ▼
┌─────────────────────────────────────┐
│       层次化场演化（PDE 求解）        │
│                                      │
│  微观尺度（6步）：细节保持             │
│  ↓ [共振]                            │
│  介观尺度（4步）：结构传播             │
│  ↓ [共振]                            │
│  宏观尺度（2步）：语义整合             │
└────────────┬────────────────────────┘
             │
             ▼
┌─────────────────────────────────────┐
│     语义坍缩 → 分类头                 │
│  注意力加权聚合 → Token → MLP        │
└─────────────────────────────────────┘
```

---

## 安装

```bash
git clone https://github.com/littlefish1145/OAFES.git
cd OAFES
pip install -r requirements.txt
pip install -e .
```

依赖：`torch>=2.0.0`， `numpy>=1.24.0`， `scipy>=1.10.0`， `torchvision>=0.15.0`， `matplotlib>=3.7.0`， `tqdm>=4.65.0`

---

## 快速开始

### MNIST 分类

```bash
python -m oafes.examples.mnist_example --epochs 10 --batch-size 64 --lr 3e-3
```

### 程序调用

```python
import torch
from oafes.pipeline import OAFESPipeline

model = OAFESPipeline(
    in_channels=1,
    num_classes=10,
    field_channels=6,
    feature_channels=12,
    num_tokens=48,
    llm_hidden_dim=192,
    use_resonance=True,
)

image = torch.randn(4, 1, 28, 28)
output = model(image, return_fields=True)
logits = output["logits"]       # [4, 10]
fields = output["fields"]       # 四个演化后的场
```

---

## 组件详解

### 场编码器

每个场编码器将原始输入映射到连续张量场，核心为 **KAN（Kolmogorov-Arnold Network）**：

$$
y_j = \sum_i W_{ji}^{\text{base}} x_i + 0.1 \cdot \sum_i \phi_{j,i}(x_i)
$$

其中 $\phi_{j,i}$ 为 B-样条插值函数。

| 场 | 符号 | 输入特征 | 通道数 |
|---|---|---|---|
| **几何场** $\Phi_g$ | Sobel 边缘 + 梯度 + 拉普拉斯 + 坐标 | 6 → KAN → $d_g$ |
| **颜色场** $\Phi_c$ | 原始像素 + 局部统计（均值/方差/最大） + 全局标准化 + 坐标 | $(5+C)$ → KAN → $d_c$ |
| **特征场** $\Phi_f$ | 多尺度 CNN（3×3 + 5×5 卷积分支） + 坐标 | $(d_f+2)$ → KAN → $d_f$ |
| **势场** $\Phi_p$ | 文本嵌入投影（可选） + 坐标 + 噪声 | 2 或 18 → KAN → $d_p$ |

### PDE 演化引擎

#### 扩散项

各向异性扩散，含 Perona-Malik 边缘停止：

$$
\mathcal{D}_i(\Phi_i) = K_d^i(\Phi_i) \cdot \Delta \Phi_i
$$

$$
K_d^i = K_{\text{base}} \left[1 - \lambda + \lambda \cdot \exp\left(-\frac{|\nabla\Phi_i|^2}{2\sigma^2}\right)\right]
$$

拉普拉斯算子使用五点差分格式：

$$
\Delta\Phi_{[i,j]} = \frac{\Phi_{[i+1,j]} + \Phi_{[i-1,j]} + \Phi_{[i,j+1]} + \Phi_{[i,j-1]} - 4\Phi_{[i,j]}}{h^2}
$$

#### 反应项

广义 Allen-Cahn 形式：

$$
\mathcal{R}_i(\Phi_i, \nabla\Phi_i, \Phi_c) = K_r^i \cdot |\nabla\Phi_i|^{1.85} \cdot (1 - \Phi_i^2)
$$

#### 耦合项

场间相似度驱动的交叉耦合：

$$
\mathcal{C}_{ij}(\Phi_i, \Phi_j) = \alpha_{ij} \cdot K_c^{ij}(\Phi_i, \Phi_j) \cdot \exp\left(-\frac{\|\Phi_i - \Phi_j\|^2}{\sigma^2}\right)
$$

#### 数值求解

采用 **RK4（四阶 Runge-Kutta）** 积分，配合 **CFL 条件**自适应调整时间步长：

$$
\Delta t = \min\left(0.1,\; \max\left(10^{-6},\; 0.42 \cdot \eta \cdot \frac{h^2}{\max(K_d)}\right)\right)
$$

其中 $\eta = 0.8$ 为安全系数。

### 三尺度层次

| 层次 | 步数 | 扩散 | 反应 | 耦合 | 步长 | 功能 |
|---|---|---|---|---|---|---|
| **微观** | 6 | 低 (0.02) | 高 (0.8) | 无 | 0.010 | 细节保持、边缘增强 |
| **介观** | 4 | 中 (0.05) | 中 (0.5) | 弱 (0.15) | 0.015 | 结构传播 |
| **宏观** | 2 | 高 (0.08) | 低 (0.3) | 强 (0.25) | 0.020 | 语义整合 |

### 共振机制

在每个演化层次之间触发，实现场间双向增强：

$$
\begin{aligned}
\Phi_f' &= \Phi_f + \alpha \cdot \text{MLP}_f([\Phi_f, \Phi_p]) \cdot \text{Sim}(\Phi_f, \Phi_p) \\
\Phi_p' &= \Phi_p + \alpha \cdot \text{MLP}_p([\Phi_p, \Phi_f]) \cdot \text{Sim}(\Phi_f, \Phi_p)
\end{aligned}
$$

对无文本任务（如 MNIST），使用自共振（SelfResonator）做特征自增强。

### 语义坍缩

将四个演化后的场聚合为标记序列：

$$
\mathbf{F}_{\text{agg}} = \bigoplus_i w_i \cdot \Phi_i,\quad \mathbf{w} = [0.25, 0.20, 0.35, 0.20]
$$

通过注意力加权空间聚合和可学习的标记生成器得到 $\mathbf{T} \in \mathbb{R}^{B \times N_t \times d_t}$，最后由 MLP 分类头输出：

$$
\mathbf{z} = \text{MLP}\left(\text{MeanPool}(\mathbf{T})\right) \in \mathbb{R}^{B \times C_{\text{cls}}}
$$

### 训练工具

- **OAFESLoss**：$\mathcal{L}_{\text{total}} = \mathcal{L}_{\text{CE}} + 0.12 \cdot \mathcal{L}_{\text{field}}$，其中场一致性项 $\mathcal{L}_{\text{field}}$ 惩罚梯度粗糙度
- **WarmupScheduler**：渐进式场解锁（几何→颜色→特征→势）+ 余弦退火 LR
- **MetaEvolver**：从场状态学习预测最优 PDE 参数（耦合强度、扩散系数、步长）

---

## 项目结构

```
OAFES/
├── oafes/
│   ├── __init__.py
│   ├── pipeline.py              # OAFESPipeline 顶层编排器
│   ├── core/
│   │   ├── kan_network.py       # KAN 层（B-样条激活）
│   │   ├── model_3d.py          # OAFES3D 点云变体
│   │   ├── fields/              # 四种场编码器
│   │   │   ├── geometry_field.py
│   │   │   ├── color_field.py
│   │   │   ├── feature_field.py
│   │   │   └── potential_field.py
│   │   ├── evolution/           # PDE 演化引擎
│   │   │   ├── pde_solver.py    # RK4 积分器
│   │   │   ├── diffusion.py     # 各向异性扩散
│   │   │   ├── reaction.py      # Allen-Cahn 反应
│   │   │   ├── coupling.py      # 场间耦合
│   │   │   └── text_driver.py   # SSM 文本驱动
│   │   ├── hierarchy/           # 三尺度层次
│   │   │   ├── micro_scale.py
│   │   │   ├── meso_scale.py
│   │   │   └── macro_scale.py
│   │   ├── resonance/
│   │   │   └── field_resonator.py
│   │   └── collapse/
│   │       └── semantic_collapse.py
│   ├── training/
│   │   ├── losses.py
│   │   ├── meta_evolver.py
│   │   └── warmup_scheduler.py
│   ├── utils/
│   │   ├── boundary.py          # 边界条件
│   │   ├── stability.py         # CFL 监测
│   │   ├── discretization.py    # 网格坐标
│   │   └── adaptive_sampling.py
│   └── examples/
│       ├── mnist_example.py
│       ├── mnist_999.py
│       ├── mnist_resume.py
│       ├── mnist_final.py
│       ├── pointcloud_example.py
│       └── pointcloud_dataset.py
├── tests/
├── data/
├── setup.py
├── requirements.txt
└── README.md
```

---

## 实验结果

| 数据集 | 准确率 | 配置 |
|---|---|---|
| MNIST | $>99.5\%$ | 30 epoch， AdamW， 增强， 标签平滑 |
| MNIST | $>99.75\%$ | 50 epoch， AMP， 弹性变换 |
| ModelNet40 | — | 3D 点云分类（开发中） |

---

