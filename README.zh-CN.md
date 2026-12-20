# seedtrace

[English](README.md) | **简体中文**

`seedtrace` 是一个独立的数据取证与随机数流追踪工具，用于检测表格、电子表格、统计软件包数据文件、矢量科研图表（SVG、PDF）以及位图散点图（PNG、JPEG 等）中是否包含由**固定种子伪随机数生成器（PRNG）**生成的数值序列。

即使原始随机数经过了任意的**线性缩放与平移**（$y = a + b \cdot z$，包括 PDF/SVG 屏幕坐标系常见的 Y 轴反转 $b < 0$）、**整数或小数位舍入与上下界截断（Clipping）**、**叠加在线性/二次趋势或未知平滑物理谱线之上**，或**按大小重新排序**，`seedtrace` 依然能够定位对应的随机数引擎、种子（`seed`）、流偏移（`offset`），并一键导出零依赖的独立复现脚本。

---

## 核心特性

- **11 类 C 级向量化原生随机数引擎（零外部商业软件/二进制依赖）**：
  - `numpy_mt19937`：传统 `np.random.seed(...)` / `RandomState`（标准正态 Marsaglia 极坐标法 & 均匀分布）
  - `numpy_pcg64`：现代 `np.random.default_rng(...)` / `PCG64`（Ziggurat 正态 & 均匀分布）
  - `py_random`：Python 标准库 `random.Random(...)`（`random()`、`gauss()`、`normalvariate()`，直接提取底层 `MT19937` 状态注入 C 层实现比特级精确向量化）
  - `r_mt19937`：原生逐位复现 R 语言 `set.seed(...)`（含 Ripley 50 步 LCG 预热与 `snorm.c` 双采样反演正态分布，**无需安装 R**）
  - `matlab_mt19937`：原生逐位复现 MATLAB `rng(seed, 'twister')` 的 **256 层 Ziggurat `randn` 正态分布**（含楔形区与尾部拒绝采样）、53-bit `rand` 均匀流及 `norminv`（含 `seed=0 -> 5489` 默认映射，**无需安装 MATLAB/Octave**）
  - `stata_mt64`：原生复现 Stata 14+ 默认 64-bit Mersenne Twister（`mt19937-64` `runiform()` 与 `invnormal()`，含启动默认种子 `123456789`）
  - `stata_kiss32`：原生复现 Stata 13 及更早版本的 `kiss32` 四分量组合生成器（含启动初始流与 `set seed` 100 步预热丢弃）
  - `spss_mcg`：复现 IBM SPSS `SET RNG=MC` / SAS `RANUNI` Fishman-Moore 乘同余生成器（含默认种子 `2000000`）
  - `excel_vba`：复现 Excel / VBA `Rnd` 24-bit 线性同余生成器（含默认初始状态 `0x50000`）
  - `excel_atp`：复现 Excel Analysis ToolPak / Wichmann-Hill AS 183 三周期组合生成器
  - `minstd_lcg`：Park-Miller `16807` 最小标准 LCG
  - 自动支持二维数组交错步进子流（`contiguous`、`even`、`odd`），可直接识别 `randn(N, 2)` 散点图的 X/Y 坐标并自动配对。
- **紧凑零冗余的 v2 CSR 指纹索引与多核共享 `mmap` 流水线**：
  - 对连续四元组计算平移、缩放与符号完全不变的交叉差值比 $r_1 = \frac{y_2 - y_0}{y_1 - y_0}$、$r_2 = \frac{y_3 - y_0}{y_1 - y_0}$，经 $\arctan(r)/\pi + 0.5$ 量化为 24-bit 桶键。
  - **v2 零冗余转置存储**：剥离 `even`/`odd` 奇偶子流重复落盘，仅持久化转置连续前缀矩阵（`prefix_T.f32.npy`）、CSR 哈希表与预构建 18-bit 二阶差分（`diff2`）索引，实现 `< 1 ms` 冷启动加载、零拷贝 BLAS `SGEMM` 矩阵相关性预筛，将 `2.92 亿` 指纹的标准库体积压降至 **`1.46 GiB`**。
  - **64 分区并行建库与多进程零拷贝扫描**：支持二维批量指纹提取与 64 分区 `uint64` 原地归并多核建库（`seedtrace index -w 0`）；支持对大规模文件夹、`.zip` 补充材料包或多序列 PDF 执行多进程并行解析与扫描（`seedtrace scan -w 0`），各子进程通过操作系统只读 `mmap` 共享同一份物理内存页，零内存复制且与单核保持完全一致的全批次多重检验（FWER）计分。
  - 支持宽半径微幅量化波纹（如 PDF 矢量图 `0.001 pt` 离散尾波）以及局部编辑/上下界裁剪（clipping）跨点桥接（严格扣除组合子集熵 $\log_2 \binom{N}{K}$）。
- **六通道验证与严格假阳性控制**：
  1. `exact_ordered`：四点仿射不变哈希查找（含自适应宽半径量化波纹检索）+ 64-bit OLS 拟合 + 双向块生长与异常点/裁剪值桥接
  2. `rounded_corr`：面向整数（`d=0`）与 1~2 位小数重度舍入列的首尾双锚点零均值 BLAS 相关性扫描
  3. `linear_trend_residual`：一阶线性与二阶二次曲线趋势（$y = b_0 + b_1 x [+ b_2 x^2] + \sigma z$）及平行重复样列间微差（`R2 - R1`）联合最小二乘（Joint OLS）检测
  4. `smooth_curve_noise`：面向任意未知平滑物理谱线（如介电谱、EPR、KPFM、FTIR）叠加点间随机微扰的 18-bit 二阶差分（$\Delta^2$）符号哈希索引 + Bartlett MA(2) 有效自由度与三路不相交抽样一致性检验
  5. `order_free_sorted`：面向排序与双峰洗牌混合数据的分位数匹配（严格扣除排列熵 $\log_2(n!)$ 防止有序样本假阳性）
  6. `paired_2d_cloud`：面向 PNG/JPEG 位图散点的 L1 缓存距离表毫秒级全库预筛 + 三步 Trimmed-ICP 二维仿射配准 + 严格一对一二项尾概率评分
  - 基于精确尾概率信息量（`raw_bits`）扣除多重假设搜索空间惩罚（`penalty_bits`）得到净证据比特 `net_bits`，默认阈值 `10.0` bits（全批次族错误率 $\text{FWER} \le 2^{-10} < 10^{-3}$）。
- **全模态多格式提取器**：
  - 表格与文档：`.csv`、`.tsv`、`.txt`、`.xlsx`/`.xlsm`（自动按空行、表内局部字符串表头切分堆叠多子表，并自动剥离 `average`/`SD`/`mean` 等末尾统计汇总行）、`.json`、`.html`/`.xml`/`.nxml`、`.md`、`.docx`（同时提取 Word 文本表格与 `word/media/` 内嵌附图）、LaTeX `.tex`（`tabular` 与 `pgfplots` 坐标，自动拆分 `均值 ± 误差` 复合单元格）
  - 统计与科学计算二进制包：Stata `.dta`、SPSS `.sav`/`.zsav`/`.por`、SAS `.sas7bdat`/`.xpt`、R `.rds`/`.rda`/`.RData`、MATLAB `.mat`（同时支持 v4/v5 与 v7.3 HDF5）、NumPy `.npy`/`.npz`
  - 矢量图形：`.svg`（完整 2D CTM 变换栈、`<use>` 标记戳、`<circle>`/`<rect>`/`<path>`/`<polyline>`）与 `.pdf`（纯 Python ISO 32000-1 CTM 内容流解释器 + 按页按需触发的 `pdfplumber` 有框/三线表重建 + PDF `/Image` XObject 头部几何预筛与 `libjpeg` 1/4 DCT 直解回退提取）
  - 位图光栅散点图：`.png`、`.jpg`/`.jpeg`、`.webp`、`.bmp`、`.tif`/`.tiff`（`< 0.2 ms` 画布背景纯净度快筛自动跳过实验照片与显微图像、基于半透明混合不变的色相角分层、形态学去网格轴线、`O(N log N)` 无外部 OCR 文本基线剔除，以及支持重叠 `'x'`/`'+'`/圆点的亚像素高斯峰值提取）
  - 压缩包：自动递归扫描目录及 `.zip`、`.tar`、`.tar.gz`/`.tgz` 归档。

---

## 安装

环境要求：Python 3.11+。

```bash
pip install -e .
# 如需运行测试套件或使用 Matplotlib 生成演示图表：
pip install -e ".[dev]"
```

---

## 快速上手

### 1. 一行命令开箱即扫（首次运行自动建库）

直接传入一个或多个文件、压缩包或目录即可。若本地尚无指纹库，`seedtrace` 会在首次运行时自动在 `~/.cache/seedtrace/index` 构建并缓存标准索引（含终端实时进度提示）：

```bash
# 支持单文件、多个并列文件或整个目录/压缩包联合扫描
seedtrace scan paper.pdf source_data.xlsx supp_info.docx

# 或通过 --out-dir 一键导出完整取证归档包（含 report.md、report.json、hits.csv 及全部命中的复现脚本）
seedtrace scan ./paper_files --out-dir ./audit_report

# 面向大规模文献目录、大型 .zip 补充材料包或多序列 PDF，启用基于共享只读 mmap 的多进程并行提取与扫描（0 = 自动调用全部 CPU 核心）
seedtrace scan ./corpus_folder --workers 0 --out-dir ./corpus_audit
```

### 2. 逐点核验并导出零依赖复现脚本（Python / R / MATLAB）

每次扫描都会自动缓存最新结果，无需手动传 JSON 路径即可直接调用 `seedtrace replay` 查看逐点对比表并导出独立复现代码：

```bash
# 直接复现最近一次扫描的第 0 号命中并导出独立 Python 脚本（无需依赖 seedtrace）
seedtrace replay --hit 0 --out replay_hit0.py
python replay_hit0.py

# 针对 R 或 MATLAB 命中，还可直接导出原生 .R 或 .m 复现脚本
seedtrace replay --hit 0 --lang r --out replay_hit0.R
seedtrace replay --hit 0 --lang matlab --out replay_hit0.m
```

### 3. 可选：内置演示集与索引预设规格

| 预设档位 | 种子覆盖范围（连续区间 + 常用地标种子） | 单流采样长度 | 索引流总数（`39` 规格） | 四点指纹总数 | 磁盘占用（v2） |
| :--- | :--- | ---: | ---: | ---: | ---: |
| `quick` | `0..199` + 地标种子（共 `346` 个） | `1,024` | `13,494` | `~1,180 万` | `~0.15 GiB` |
| `standard` *(默认)* | `0..1999` + 地标种子（共 `2,129` 个） | `4,096` | `83,031` | `~2.92 亿` | `~1.46 GiB` |
| `full` | `0..4999` + 地标种子（共 `5,078` 个） | `4,096` | `198,042` | `~6.96 亿` | `~3.40 GiB` |

> 地标种子（Landmark Seeds）自动涵盖常见教材、竞赛、年份日期、数学常数（$\pi, e, \varphi, \sqrt{2}$）及各统计软件默认启动种子（如 `5489`、`123456789`、`2000000`、`0x50000`、`1337`、`3407`、`20200101`–`20260101` 等）。

```bash
# 生成内置多模态演示集（CSV、Excel、2D SVG 散点图、PDF 矢量图与真随机阴性对照）并快速体验
seedtrace demo ./demo_samples
seedtrace scan ./demo_samples --preset quick

# 手动多核并行预构建或切换指纹索引（quick | standard | full）
seedtrace index --preset standard --workers 0
seedtrace index --info
```

> 默认索引与最近一次扫描缓存保存在 `~/.cache/seedtrace/index`，也可通过环境变量 `SEEDTRACE_INDEX_DIR` 或 `--index-dir` 指定路径。

---

## Python API 示例

```python
from seedtrace import build_fingerprint_index, scan_path, generate_replay_script

# workers=0 表示启用多核并行文件解析与跨进程共享 mmap 序列扫描
result = scan_path("./demo_samples", auto_build_preset="quick", min_net_bits=10.0, workers=0)

for hit in result.hits:
    print(f"[{hit.confidence_tier}] {hit.locator} -> {hit.stream_id} (seed={hit.seed}, bits={hit.net_bits:.1f})")

if result.hits:
    script = generate_replay_script(result.hits[0])
    print(script)
```

---

## 结果解读说明

工具输出的命中（Hit）仅表明观测数值在统计上与特定种子的伪随机数流呈仿射一致，**本身并不等同于学术不端结论**。合法的蒙特卡洛模拟实验、合成基准测试、教学示例或散点图防重叠抖动（jitter）同样会产生固定种子命中，需结合上下文与方法说明综合判断。

---

## 许可协议（非商用）

Copyright (c) 2026 Yotta。本项目基于 [PolyForm Noncommercial License 1.0.0](LICENSE)（`SPDX: PolyForm-Noncommercial-1.0.0`）发布。

允许个人学习、学术研究、高等院校、公共科研机构及非营利组织免费使用、修改与分发；**严禁任何未经授权的商业用途（包括企业内部商用、集成至商业软件或包装为付费服务），商业使用须事先获得作者单独书面授权。**
