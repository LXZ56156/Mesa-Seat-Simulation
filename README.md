# 基于 Mesa 的自习室座位选择行为仿真、占座策略影响与座位利用率系统

本项目为《计算机编程能力实训》项目 112，基于多智能体仿真框架 **Mesa** 与交互式数据应用框架 **Streamlit**，构建高校自习室学生选座、暂离占座、排队等待、预约签到与清场仿真系统，量化比较 4 种管理策略（`P0`～`P3`）在 3 类需求场景（`S1`～`S3`）及极端过载压力下的资源利用率、等待时间、拥堵比例与稳定性。

---

## 1. 开源项目与许可证说明

| 开源项目 | 仓库地址 | 许可证 | 本项目中的用途 |
|---|---|---|---|
| **Mesa** (`3.5.5`) | https://github.com/projectmesa/mesa | Apache-2.0 | 多智能体（Agent/Model）建模、分钟级调度与数据采集 |
| **Streamlit** (`1.69.0`) | https://github.com/streamlit/streamlit | Apache-2.0 | 四区交互式仿真界面、策略对比展示与历史记录回放导出 |

官方示例复现证据（命令、日志与截图）保存在 `docs/framework/` 目录。

---

## 2. 环境安装与运行要求

> **版本与性能说明**：已补全延迟类型注解兼容，支持 **Python 3.12 / 3.13 / 3.14 / 3.15** 全版本稳定运行；`run_batch` 与 `ExperimentStore.save_batch` 已内置多核并行加速与单次规范化 JSON 编解码优化。

```powershell
# 1. 创建虚拟环境（支持 Python 3.12+）
uv venv .venv --python 3.12
# 或 python -m venv .venv

# 2. 安装依赖
.venv\Scripts\python.exe -m pip install -r requirements.txt
```

---

## 3. 快速复现与一键演示流程

### 3.1 运行全部单元测试、集成测试与异常边界测试
```powershell
.venv\Scripts\python.exe -B -m pytest -p no:cacheprovider -q tests
```
当前全量测试 **472 / 472 通过**（含原内核 453 项单元测试 + 新增 19 项端到端、Streamlit 真实点击回归、并行确定性等价、压力测试与 UI 边界校验测试，0 警告）。

### 3.2 运行四套批量仿真实验（共 790 次，支持多核并行与断点续跑）
```powershell
# 一次跑完全部 790 次实验（主实验 240 + 暂离敏感性 240 + P3 二维调优 160 + 极端压力测试 150）
.venv\Scripts\python.exe train.py --mode all --workers 8

# 也可按需单独运行任一子实验：
# --mode main        : 240 次主实验（3 场景 × 4 策略 × 20 种子）
# --mode sensitivity : 240 次暂离保留期限敏感性（S2/S3 × 6 档期限 × 20 种子）
# --mode p3_tuning   : 160 次 P3 二维参数调优（S3 × 4 暂离期限 × 4 签到宽限 × 10 种子）
# --mode stress      : 150 次极端到达率压力测试（0.5×~2.5× × P0/P1/P3 × 10 种子）
```
- 配置文件：`configs/main_experiment.json`
- 落盘结果：`results/main/`、`results/sensitivity/`、`results/p3_tuning/`、`results/stress/`
- 运行日志：`logs/train_*.log`
- 自动导出的样例数据：`data_sample/`（字段与假设见 `data_sample/data_card.md`）

### 3.3 独立统计评估、配对显著性检验与 23 张高清图表生成
```powershell
.venv\Scripts\python.exe evaluate.py --results results
```
- 导出汇总表：`results/summary_descriptive.csv`、`results/summary_paired.csv`、`results/summary_sensitivity.csv`、`results/summary_p3_tuning.csv`、`results/summary_stress.csv`、`results/evaluation_report.json`
- 导出高清图表：`results/charts/`（共 **23 张**高清图：跨场景柱状对比、20 种子箱线图、S3 四态时间序列、座位热力图、暂离敏感性曲线、P3 二维调优热力图、极端到达率抗压曲线）

### 3.4 启动 Streamlit 四区交互可视化系统
```powershell
# 方式一：一键环境自检并启动（推荐）
.\run_demo.ps1

# 方式二：直接启动
.venv\Scripts\streamlit.exe run app.py
```
界面按课程要求严格划分为四大功能区：
- **输入区（左侧边栏）**：配置需求场景（S1/S2/S3）、策略集合（P0～P3）、教室行列、主窗口 $T$ 与清场上限 $L$、暂离限时、预约锁座上限、签到宽限期、各类行为概率与随机种子；内置「**异常输入自检（答辩演示）**」折叠面板，一键触发 5 类非法参数测试。
- **错误提示区（顶部独立容器）**：对空策略、负数、越界尺寸、锁座超容量、概率越界或和超 1 等非法输入实时拦截，给出中文修正提示且不崩溃。
- **结果区（Tab 1 & Tab 2）**：
  - **Tab 1 交互仿真与策略对比**：区分**主观察窗口（0～T）与清场疏散阶段（T～T+L）**独立指标卡，提供多策略并排对照表、四态座位时间序列、座位利用率热力图、以及**分钟级 6×10 座位四态时间轴动态回放（支持双策略同分钟并排对比）**。
  - **Tab 2 批量实验与敏感性仪表盘**：展示 S2/S3 核心增益 KPI 卡（含 $p < 0.001$ 显著性标注）、交互式场景/策略/指标筛选表、23 张高清图浏览（主实验、敏感性、P3 二维调优、极端压力测试），以及**一键打包下载全部 CSV + 图表 ZIP**。
- **历史区（Tab 3）**：自动扫描本地持久化实验库，支持按场景/策略筛选、页面内秒级恢复任意单条历史运行的图表与分钟级座位时间轴，并支持导出 `config.json` 与明细 CSV。

### 3.5 一键打包课程提交压缩包
```powershell
.\scripts\pack_submission.ps1 -Name "张三" -StudentId "20230001"
```
脚本会自动核验必备源码、配置、测试与评估结果完整性，自动排除 `.venv`、`.git`、`__pycache__` 及 GB 级原始单次尝试缓存，在仓库根目录输出轻量规范压缩包 `项目112_张三_20230001.zip`。

---

## 4. 四套实验设计与核心实测结论（共 790 次运行）

| 实验模块 | 运行规模 | 实验目的与自变量 | 核心实测结论（已落盘至 `results/`） |
|---|---|---|---|
| **① 主实验** | 240 次<br>（3 场景 × 4 策略 × 20 种子） | 同种子配对比较 `P0`～`P3` 在低/常/高需求（S1/S2/S3）下的真实净效应 | **S2**：`P1` 利用率 `60.94%` vs `P0` `56.26%`（**+4.68 pp**，$p<10^{-6}$）；`P3` 放弃率降 **-9.63 pp**。<br>**S3**：`P1` `66.85%`（**+10.05 pp**）、`P3` `65.93%`（**+9.13 pp**），两者均将暂离占座闲置压降超 **10 pp**、放弃率压降超 **10 pp**；`P2` 因预约锁座产生 `4.02%` 预留空置，单独使用利用率略降 `-0.69 pp`。 |
| **② 暂离期限敏感性** | 240 次<br>（S2/S3 × 6 档 × 20 种子） | 扫描 `holding_limit_minutes ∈ {0, 10, 20, 30, 45, 60}`，定位效率与失座惩罚的权衡拐点 | S3 场景下将暂离上限从 60m 收紧至 0m，实际利用率由 `56.86%` 升至 `84.93%`，暂离空置由 `31.77%` 降至 `0%`，但暂离失座人数从 `14.35` 激增至 `115.60`；**15～20 分钟**为利用率与体验的最佳折中区间。 |
| **③ P3 二维参数调优** | 160 次<br>（S3 × 4×4 网格 × 10 种子） | 联合优化 `holding_limit (10/15/20/30m)` × `grace_minutes (0/5/10/15m)`，验证 `P3` 能否反超 `P1` | `holding_limit` 为主导因子（30m→10m 利用率 `61.27% → 72.92%`，放弃率 `39.26% → 26.29%`）；压缩 `grace_minutes` 可减少 ~`0.7 pp` 预约空置。取 **暂离 15m + 签到宽限 0～5m** 时，`P3` 利用率达 **68.46%～68.58%**，反超默认 `P1(20m)` 的 `66.85%`。 |
| **④ 极端到达率压力测试** | 150 次<br>（0.5×～2.5× × P0/P1/P3 × 10 种子） | 探测治理策略的承载极限与系统崩溃拐点 | **1.0×**：`P3` 将放弃率由 `14.49%` 压降至 `4.19%`（降幅 >70%）。<br>**2.0×～2.5×**：`P0` 在 `65.03%` 彻底饱和，`P1/P3` 将承载上限推高至 **~72.19%**（+7.2 pp），但 2.5× 下三者放弃率均超 `52%`——定量标定出**纯靠占座治理的理论天花板（~72%）**，超过 2.0× 负荷必须扩容物理座位数。 |

---

## 5. 答辩现场 3 分钟演示动线

1. **启动与首页概览（30s）**：运行 `.\run_demo.ps1`，打开 Streamlit 界面，简述侧边栏输入区与顶部错误提示区结构。
2. **实时多策略对比与分钟级回放（60s）**：保持默认 `S3` + `P0 / P1 / P3` 点击「开始仿真并对比」，展示主窗口（0～180m）与清场阶段（180～540m）独立指标卡、四态时间序列与热力图，拖动分钟滑块演示 `P0` vs `P3` 同分钟 6×10 教室座位状态变化。
3. **异常输入健壮性自检（30s）**：展开左侧「异常输入自检（答辩演示）」，随机点击 1～2 个按钮（如“非法概率 (1.5)”或“越界锁座数 (999>60)”），展示顶部红框友好拦截提示且界面不崩溃。
4. **790 次批量结论与历史追溯（60s）**：切到 Tab 2 展示 S2/S3 核心 KPI 卡、压力测试/P3 调优热力图及一键 ZIP 导出；切到 Tab 3 选择任一条本地历史运行，演示秒级回放与 CSV 下载。

---

## 6. 内核性能优化与 Fork 分支改动对照

本分支（`feat/helper-app-experiments`）在不破坏原内核任何对外契约与原有 453 项单元测试的前提下，对内核做了 4 处定向增强，并新增完整应用/实验/评估层：

### 6.1 对原 `src/seat_sim/` 内核的 4 处定向优化
| 文件 | 优化内容 | 兼容性与实测效果 |
|---|---|---|
| `src/seat_sim/simulation/seat.py` | 补齐 `from __future__ import annotations` | 消除 Python 3.12/3.13 下自引用注解 `-> Seat` 导致的 `NameError`，全版本通用 |
| `src/seat_sim/experiments/_json_codec.py` | `pack()` 改为单次规范序列化；`unpack()` 走单次规范比对快路径 | 输出字节流与 SHA-256 100% 逐字节等价，保留原错误文案，编解码提速约 **2×** |
| `src/seat_sim/experiments/runner.py` | `run_batch(..., workers=1)` 新增按 `pair_key` 分组的多进程并行模式 | 默认 `workers=1` 零破坏；`workers=8` 与 `workers=1` 全部指标 **100% 逐位一致** |
| `src/seat_sim/experiments/persistence.py` | `ExperimentStore.save_batch(..., workers=1)` 新增多进程并行编码落盘 | 24 次运行基准实测 `save_batch` 从 **32.64s → 12.40s（2.63×）**；叠加编码优化后整体落盘较原版提速约 **5×**（150 次 0.5×～2.5× 高压测试含落盘仅需 **112.58s**） |

### 6.2 新增模块清单
- **入口脚本**：`app.py`（四区交互系统）、`train.py`（790 次批量实验 CLI）、`evaluate.py`（快速只读统计评估与图表生成）、`run_demo.ps1`（一键启动）、`scripts/pack_submission.ps1`（一键打包）。
- **分析与实验扩展**：`src/seat_sim/analysis/charts.py`（23 张高清图与单次时间轴/快照绘图）、`src/seat_sim/experiments/sensitivity.py`（暂离敏感性、P3 二维调优与极端压力测试）。
- **配置、样例与测试**：`configs/main_experiment.json`、`data_sample/`、`tests/test_helper_integration.py`、`results/summary_*.csv`、`results/charts/*.png`、`docs/screenshots/01_live_compare.png`。

---

## 7. 目录结构

```text
Mesa-Seat-Simulation/
├── app.py                   # Streamlit 四区交互应用入口（含答辩异常自检与时间轴回放）
├── train.py                 # 四套批量实验运行入口（主实验/敏感性/P3调优/极端压力测试，支持多核）
├── evaluate.py              # 独立统计评估、配对检验与 23 张高清图表生成入口
├── run_demo.ps1             # 一键环境自检与 Streamlit 启动脚本
├── requirements.txt         # Python 依赖清单
├── configs/                 # 正式实验配置（main_experiment.json）
├── scripts/                 # 课程提交一键打包脚本（pack_submission.ps1）
├── data_sample/             # 样例数据与 data_card.md
├── src/seat_sim/
│   ├── config.py            # 配置校验与指纹身份
│   ├── simulation/          # Mesa 模型、学生、座位、自习室、队列、预约
│   ├── strategies/          # P0~P3 策略规则、选座与预约裁决
│   ├── experiments/         # 场景生成、并行批量执行、快速持久化、敏感性/调优/压测
│   └── analysis/            # 采集器、指标、描述统计、配对检验、高清图表
├── results/                 # 汇总表 CSV、evaluation_report.json、23 张高清图与本地实验库
├── logs/                    # 运行日志（运行后生成）
├── tests/                   # 472 项单元测试、集成测试、UI 端到端回归与异常边界测试
└── docs/                    # 任务书、设计报告、阶段验收报告、框架复现证据与界面截图
```

---

## 8. 常见问题

1. **支持哪些 Python 版本？**：支持 **Python 3.12 / 3.13 / 3.14 / 3.15**。若在旧分支遇到 `NameError: name 'Seat' is not defined`，确保已同步本分支的 `seat.py` 修复。
2. **图表中文显示为方块**：`src/seat_sim/analysis/charts.py` 已内置 `Microsoft YaHei` / `SimHei` / `PingFang SC` 字体回退；如在无中文字体的精简 Linux 容器运行，请安装 `fonts-noto-cjk`。
3. **重复运行 `train.py` 是否会覆盖已有实验？**：不会。`ExperimentStore` 默认开启断点续跑与写锁保护，已完成槽位直接跳过；若需从零重跑，请清理对应子目录（如 `results/main/`）后再执行。
4. **为什么 24 次小规模批次开 `--workers 8` 加速比不如大批量明显？**：Windows 进程池采用 `spawn` 模式，启动 8 个子进程存在约 3 秒固定开销；在 150～240 次批量实验（尤其是 5MB/次的 JSON 落盘阶段）并行收益最显著。
