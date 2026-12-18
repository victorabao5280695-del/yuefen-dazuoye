# 月份大作业

删掉月份之间的直接关联，仅凭 10 个季节词，还能排出日历吗？在英文 Wikipedia 的共现数据上，季节词组找回了 **10 / 12** 条日历邻边，三组数词对照分别找回 3、4、2 条。

## 离线交互演示

[下载交互答辩 HTML](https://github.com/victorabao5280695-del/yuefen-dazuoye/raw/refs/heads/main/月份几何-交互答辩.html)，保存后用 Chrome 或 Edge 打开。也可以通过 **Code → Download ZIP** 下载整个项目，解压后双击 `月份几何-交互答辩.html`。网页已内嵌样例和计算库，可离线使用。

进入「现场实验」，依次选择「保留关联」「删除关联」「数词对照」。悬停在月份投影点上，观察输入矩阵和 Gram 矩阵中对应的行。按 **F** 全屏，按 **N** 查看讲稿，左右方向键翻页。

网页在浏览器中重新计算 22 词样例。完整词表实验使用 [已保存的指标](results/metrics.csv)。Python 桌面版的安装和操作见 [课堂演示说明](大作业演示.md)。

## 从 Wikipedia 共现到月份表征

从 [中文实验报告](report.md) 开始。完整 41 分片的 Figure 4 已在指定云实例运行，可直接查看[全语料对照图](results/figures/figure4_comparison.png) 和[语料统计](results/full.json)。每幅实验图从左到右给出输入统计块、月份在前两个主轴上的位置、月份 Gram 和按绝对值排序的带符号特征值。月份顺序只用于标注、热图排序和评价。训练过程没有使用日历距离作为目标。

## 运行轻量实验

仓库包含课堂样例、实验图表和数值结果。要重新运行轻量实验，请在项目根目录用 PowerShell 创建虚拟环境并下载语料。此复现使用 Python 3.12，作者原始环境要求 Python ≥3.13。

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\python -m pip install -r requirements.txt
$p = ".\.venv\Scripts\python.exe"
$env:OPENBLAS_NUM_THREADS = "4"
& $p -m scripts.figure4 synthetic
& $p -m scripts.download
& $p -m scripts.prepare
& $p -m scripts.figure4 wiki
& $p -m scripts.shard_right
```

下载脚本复用本地 `data/shard.parquet`。首次下载需要约 420 MB，可通过标准 `HTTPS_PROXY` 配置网络。数据集是 `wikimedia/wikipedia` 的 `20231101.en`，固定修订 `b04c8d1ceb2f5cd4588862100d08de323dccfbaa`，取 41 个分片中的第一个。文章使用数据集原始顺序。[Wikipedia 数据集及许可说明](https://huggingface.co/datasets/wikimedia/wikipedia)

- [轻量配置](configs/light.json) 控制读入文章数、词表大小、窗口、截断维度、种子和合成噪声比例。可用 3,000、5,000 或 10,000 词。增大词表会增加密集矩阵内存。传入自定义配置时，对 prepare 和 figure4 都使用 `--config 文件名`。准备脚本会替换本地轻量矩阵和词表，运行同名实验会更新它的图表和指标。
- [扩大样本的右图配置](configs/shard.json) 使用第一整个分片和真正的前 25,000 词。脚本在这个词表上确定每个词的位置，再仅累计目标块。右图谱分解规模始终为 22×22。
- [数据与矩阵](src/stats.py)、[谱分解与指标](src/geometry.py)、[绘图](src/plots.py) 分别实现数据处理、数学变换和出图。脚本复用官方清洗表达式、计数范围、分解与投影算法，在 CPU 上运行。
- [逐次运行指标](results/metrics.csv) 包含语料、上下文、种子、是否消融、维度、相邻边数、相似度相关、与原始 Gram 的相关以及与同条件最大维度 Gram 的相关。`fixed` 表示固定语料和精确矩阵运算。
- [图表](results/figures) 与同名 `results/*.npz` 一一对应。NPZ 含显示的统计块、标签、二维坐标、Gram 和保留的带符号特征值。图取各实验最大维度，CSV 记录所有维度。合成图固定展示种子 42。打开 `results/wiki.json`、`results/shard.json` 可核查语料规模和目标词频。

## 官方项目对照

`upstream/` 保留作者的 Notebook、预处理程序及 [MIT 许可证](upstream/LICENSE)。统计与激活需另行生成。[论文](https://arxiv.org/pdf/2602.15029) · [官方仓库及对应版本](https://github.com/dkarkada/symmetry-stats-repgeom/tree/738ce8aaafbad3a4a63b04c2b7d71973a58de8c2)

| 官方入口 | 输入 | 运算和输出 |
|---|---|---|
| prepare_enwiki.py | HF 20231101.en；可选 substitutions.pickle | 清洗、过滤、词频排序，输出 word_counts、uint16 corpus.bin 与文章边界 |
| compute_cooccurrence.py | 词表、二进制语料、边界、目标词表大小 | 输出原始双向计数与距离加权计数 corpus_stats.pickle |
| fig1.ipynb | 上述统计、Gemma 月份/年份激活 | 对照统计、理论核、词嵌入与真实模型的月份环及年份曲线，月份 Gemma 图取零基 block 4 |
| fig2.ipynb | 年份词嵌入与理论核 | 年份主成分、理论特征函数和按维度的解码误差 |
| fig3.ipynb | 州词表、地理坐标、州界、统计与模型向量 | 比较美国州的理论几何、词向量和模型几何 |
| fig4.ipynb | 全局 M*、月份及十个季节词索引 | 全词表消融与 22 词子问题的谱嵌入、PCA 和 Gram |
| mstar.ipynb | 两套计数与词频 | M*、概率比和 PMI 特征值直方图；PMI 对照用的平滑仅在该对照中使用 |
| lattice.ipynb | 二维格点与核 | 格点上的理论嵌入 |
| llm_activations_extraction.ipynb | Gemma 权重、裸词和上下文提示 | 按层保存最后 token 的 block 输出，并比较有无上下文的月份 PCA |

## Gemma 与 API

授权账户可访问 Gemma 权重后，在有足够内存的环境安装 TransformerLens、PyTorch 与 Hugging Face Hub，并确保这些包和本项目的 NumPy/SciPy/Matplotlib/PyArrow 在同一解释器中可用。作者使用 TransformerLens ≥3.2.1。若需登录，使用 HF 的交互式登录或已授权缓存。

```powershell
& $p -m pip install "transformer-lens>=3.2.1"
& $p -m scripts.gemma
& $p -m scripts.api_geometry
```

Gemma 入口按官方 hook 逐提示一次读取全部 block，保存模型修订、实际 token ID、token 文本、提示、层名、末位位置与逐层激活。各层以相同的 1/20 显示缩放作图，并计算相邻层 Gram 的相关。需要 GPU 的环境应按照具体硬件安装 PyTorch。当前运行状态见报告。

API 参数可放在本地 `.env`，变量名见 [.env.example](.env.example)。端点地址应包含服务要求的 API 前缀（如 /v1）。程序用一个短请求检查 Chat Completions，用十二个月份的提示检查 Embeddings，并仅在收到完整 embedding 数组时出图。独立服务可用 EMBEDDING_BASE_URL、EMBEDDING_API_KEY、EMBEDDING_MODEL。API 输出记录在独立文件中。指定层 hidden states 需要供应商提供非标准接口和层/位置语义，标准 Chat/Embeddings 响应本身不能验证这项能力。`.env` 已加入 Git 忽略列表。

## 运行作者的完整统计路径

在较大内存机器的官方仓库中按其 pyproject.toml 和 uv.lock 建立环境，设置 DATASETPATH。先执行 `uv run python prepare_enwiki.py`，再执行 `uv run python compute_cooccurrence.py min200 25000`，然后运行 fig4.ipynb。第二条命令显式指定 25000 可避免按 65535 个词分配计数矩阵。官方 fig4 分解使用 CUDA。成本估算见报告。


## 在指定云实例运行

云端项目根目录为 `/root/autodl-tmp/representation-geometry`。进入目录后使用 `.venv/bin/python`。轻量配置和命令与 Windows 相同，设置 BLAS 线程可用 `export OPENBLAS_NUM_THREADS=4`。

完整数据流程使用 41 个 Parquet 分片、一个 C++17 编译器、CPU 上的 PyArrow 和 GPU 版 PyTorch。所有命令从云端项目根目录运行，分片文件按 00.parquet 至 40.parquet 命名。数据来源及版本由下载脚本固定。若 HF 无法直连，可把下载的公开分片通过 SFTP 放到 data/full/。数据与结果保存在实例数据盘。

```bash
cd /root/autodl-tmp/representation-geometry
source .venv/bin/activate
export OPENBLAS_NUM_THREADS=1
python -m scripts.fetch_full
python -m scripts.full encode --workers 15
python -m scripts.full count --workers 8
python -m scripts.full analyze
python -m scripts.summary_plot
```

encode 为每篇文章保留边界，生成分片局部编号文件和词频表，能复用已经完成的分片。count 合并所有词频，按官方顺序取前 25,000 词，映射局部编号并过滤 OOV；8 个线程各自累计正向 uint64 计数，最后相加并对称化。8 个工作矩阵加一个归并矩阵约 41.9 GiB，另需分片和词典等空间。输出 data/full/mstar.npy 和 words.json。analyze 读同一 M* 两次，在 CUDA 上执行原始和消融的完整实对称 eigh；只保存绘图所需的行和前 1,000 个模式。右图则取全语料 M* 的精确子块并做全秩 22 维分解。脚本要求完整 41 个分片才运行全语料计数。

