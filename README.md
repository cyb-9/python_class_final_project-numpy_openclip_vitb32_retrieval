# NumPy OpenCLIP ViT-B/32 双向图文检索

本项目使用 NumPy 实现 OpenCLIP ViT-B/32 的图像与文本 Transformer 前向推理，并在统一的 512 维特征空间中完成双向图文检索。项目支持根据文字检索图片、根据图片检索 caption，也提供数值正确性检查、完整双向检索和文本改写鲁棒性实验。

实现过程直接展开图像 patch 化、多头自注意力、Transformer Block、CLS/EOT pooling、特征投影、L2 归一化、余弦相似度和对称 CLIP 损失等计算，主要依赖 NumPy，不使用 PyTorch 或 `open_clip` 推理接口。

## 功能概览

- 图像到文本检索：输入本地图片，从候选文本中返回语义最匹配的 caption 和 headline。
- 文本到图像检索：输入自然语言，从候选图片中返回相似度最高的结果。
- 交互式检索：模型和图库加载一次后，可连续输入文字或图片路径。
- 数值正确性检查：将 token、图像特征和文本特征与 FP32 参考结果进行比较。
- 对称对比损失：计算 image-to-text 和 text-to-image 两个方向的交叉熵均值。
- 完整双向评估：计算 10×10 图文相似度矩阵以及 Recall@1、Recall@3、Recall@5、平均排名和中位排名。
- 文本改写鲁棒性评估：比较原始文本、简短描述、同义改写和句式改写下的检索表现。

## 模型流程

图像编码器接收经过缩放、中心裁剪和归一化的 `224×224` RGB 图片。ViT-B/32 将图片划分为 `7×7` 个 patch，每个 patch 经线性投影转换为 768 维视觉 token。加入 CLS token 和位置向量后，序列经过 12 层视觉 Transformer，最终使用 CLS token 生成归一化的 512 维图像特征。

文本编码器使用 OpenCLIP byte-level BPE，将每条文本编码为长度 77 的 token 序列。token embedding 与位置 embedding 相加后，序列经过 12 层带因果掩码的文本 Transformer。模型提取 EOT token 对应的隐藏向量，并将其投影、归一化为 512 维文本特征。

图像特征和文本特征均完成 L2 归一化，因此二者的矩阵乘积即为余弦相似度矩阵。系统按照相似度从高到低排序，实现文字到图片和图片到文本检索。

## 项目结构

```text
.
├─ README.md
├─ requirements.txt
├─ .gitignore
├─ .gitattributes                 # Git LFS 权重跟踪配置
│
├─ clip.py                        # 模型组装、特征编码、相似度、损失和排序
├─ image_encoder.py               # 视觉 Transformer 与图像编码器
├─ text_encoder.py                # 文本 Transformer、EOT pooling 与投影
├─ preprocess_image.py            # 图片缩放、裁剪、归一化和张量转换
├─ preprocess_text.py             # 文本清洗、byte-level BPE 和 token 编码
├─ test.py                        # 检索入口、交互模式和参考结果检查
│
├─ experiment_text_to_image.py    # 文字到图片检索实验
├─ experiment_image_to_text.py    # 图片到文本检索实验
├─ experiment_full_retrieval.py   # 完整 10×10 双向检索实验
├─ experiment_text_robustness.py  # 文本改写鲁棒性实验
│
├─ openclip.npz                   # 模型权重、元数据和 BPE merges
│
├─ demo_data/
│  ├─ cases.json                  # 10 组图文数据及检索案例
│  ├─ reference.npz               # token 和 embedding 的 FP32 参考结果
│  └─ images/                     # 10 张本地测试图片
│
└─ experiment_results/
   ├─ full_retrieval/             # 完整双向检索的表格、日志和热力图
   └─ text_robustness/            # 文本改写实验的表格、日志和统计图
```

## 运行环境与依赖

项目运行环境要求 Python 3.10 或以上，推荐使用 Python 3.11。Python 解释器通过 Conda 或系统安装程序单独安装。依赖版本下限见 `requirements.txt`：

```text
numpy>=2.2.6
Pillow>=11.3.0
matplotlib>=3.8
```

NumPy 和 Pillow 用于模型推理及图片预处理，Matplotlib 用于生成实验图表。

使用 Conda 创建独立环境：

```powershell
conda create -n numpy-openclip python=3.11 -y
conda activate numpy-openclip
python -m pip install -r requirements.txt
```

已有 Python 环境时，确认解释器版本后安装同一份依赖清单：

```powershell
python --version
python -m pip install -r requirements.txt
```

## 必要数据与模型权重

### 演示数据

仓库中的 `demo_data` 包含默认检索和数值检查所需的数据：

- `cases.json`：10 组图片、caption、headline、文章信息及预期匹配关系。
- `images/`：10 张本地测试图片。
- `reference.npz`：FP32 参考 token、图像 embedding 和文本 embedding。

这些文件用于复现默认的 10 候选检索实验。项目的默认运行流程不依赖额外的 `data.csv`。

### 模型权重

`openclip.npz` 包含 OpenCLIP ViT-B/32 的模型参数、模型元数据和 BPE merges，大小约 613 MB。该文件已随本仓库通过 Git LFS 提供，并位于项目根目录：

```text
openclip.npz
```

首次获取项目时，请先安装 Git LFS，再克隆仓库：

```powershell
git lfs install
git clone https://github.com/cyb-9/python_class_final_project-numpy_openclip_vitb32_retrieval.git
cd python_class_final_project-numpy_openclip_vitb32_retrieval
git lfs pull
```

执行 `git lfs pull` 后，可通过以下命令确认权重已经下载：

```powershell
Get-Item openclip.npz
```

完整文件大小约为 613 MB。如果文件内容只是几行 LFS 指针文本，重新执行 `git lfs install` 和 `git lfs pull` 即可。模型初始化时，`clip.py` 默认从源码所在目录读取权重，也可以通过 `CLIP(path=...)` 指定其他权重路径。

## 快速开始

进入项目目录并激活环境：

```powershell
conda activate numpy-openclip
```

### 数值正确性检查

```powershell
python test.py --check
```

检查内容包括：

- BPE token 是否与参考数组一致；
- 图像 embedding 是否通过 FP32 容差检查；
- 文本 embedding 是否通过 FP32 容差检查；
- 对称 CLIP loss 是否为有限非负数；
- 5 个文字到图片和 5 个图片到文本案例是否返回正确结果。

### 根据文字检索图片

```powershell
python test.py --text "a panda relaxing"
```

程序会输出相似度最高的本地图片路径。

### 根据图片检索文本

```powershell
python test.py --image "demo_data/images/n24_017ea726-ccc3-5ace-840d-11dac408bbea.jpg"
```

程序会输出最匹配的 caption 和 headline。

### 交互模式

```powershell
python test.py --interactive
```

在交互模式中，可以直接输入自然语言或粘贴本地图片路径。输入 `q`、`quit` 或 `exit` 结束程序。也可以使用显式前缀：

```text
text:a vintage automobile
image:C:\path\to\image.jpg
```

### 保存检索结果

```powershell
python test.py --text "ice cream dessert" --output retrieval_output
```

输出目录会保存检索到的图片、文本内容和 `results.json`。

## 实验脚本

### 文字到图片检索

```powershell
python experiment_text_to_image.py
```

该脚本使用多条简短文本查询，输出 Top-3 候选、余弦相似度、Top-1/Top-2 margin 和 Top-1 准确率。

### 图片到文本检索

```powershell
python experiment_image_to_text.py
```

该脚本使用本地图片检索候选 caption，输出每张图片的候选排序、相似度、margin 和总体准确率。

### 完整 10×10 双向检索

```powershell
python experiment_full_retrieval.py
```

脚本使用全部 10 组图文对计算完整相似度矩阵，并分别统计两个方向的 Recall@1、Recall@3、Recall@5、平均排名和中位排名。结果默认保存到：

```text
experiment_results/full_retrieval/
```

主要输出包括：

- `metrics.json`：双向检索汇总指标；
- `retrieval_details.csv`：每个查询的目标排名、相似度和 margin；
- `similarity_matrix.csv`：10×10 相似度矩阵；
- `similarity_heatmap.png`：相似度热力图；
- `console_output.txt`：终端输出副本。

### 文本改写鲁棒性

```powershell
python experiment_text_robustness.py
```

脚本比较原始文本、简短描述、同义改写和句式改写四组查询，统计正确图片排名、Recall@K、平均目标相似度和平均 margin。结果默认保存到：

```text
experiment_results/text_robustness/
```

其中 `robustness_summary.png` 展示总体指标对比，`robustness_ranks.png` 展示每条改写查询对应的正确图片排名。

## 当前实验结果

在仓库提供的 10 组图文数据上：

- 图像和文本 embedding 通过 FP32 参考结果检查；
- 对称 CLIP loss 为 `1.2921942248535493e-05`；
- 完整双向检索的两个方向均取得 Recall@1、Recall@3、Recall@5 为 100%；
- 文本改写实验中的原始文本、简短描述、同义改写和句式改写均保持 Recall@1 为 100%。

这些结果对应仓库中的 10 组本地图文数据，用于验证 NumPy 推理实现和检索流程。更大规模的检索评估可以沿用相同的特征编码、相似度矩阵和 Recall@K 计算方式。

## 源码说明

### `image_encoder.py`

实现视觉 Transformer 的主要计算，包括 patch 展平与投影、CLS token、位置编码、多头自注意力、稳定 softmax、Pre-Norm Transformer Block、MLP、残差连接和图像特征归一化。

### `text_encoder.py`

实现文本 token embedding、位置编码、因果注意力、12 层文本 Transformer、EOT pooling、共享空间投影和文本特征归一化。

### `clip.py`

负责读取 `openclip.npz`，组装图像与文本编码器，并提供统一接口：

```python
model.encode_image(image_path)
model.encode_text(text)
model.similarity(image_features, text_features)
model.contrastive_loss(image_features, text_features)
model.rank(scores)
```

### `test.py`

提供命令行检索、交互模式、结果导出和参考数组检查。默认图库包含 `demo_data` 中的 10 组本地图文对。

## 复现说明

模型推理采用 FP32 NumPy 数组。测试入口将 `OPENBLAS_NUM_THREADS` 设置为 4，以控制线性代数线程的资源占用。首次运行时需要读取约 613 MB 的权重，并重新编码 10 张图片和 10 条文本，因此模型加载阶段需要一定时间和内存。
