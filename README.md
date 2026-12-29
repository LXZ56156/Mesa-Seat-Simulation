# 基于 Mesa 的自习室座位选择行为仿真、占座策略影响与座位利用率系统

本项目为《计算机编程能力实训》项目 112，基于多智能体仿真框架 **Mesa** 与交互式数据应用框架 **Streamlit**，构建高校自习室学生选座、暂离占座、排队等待、预约签到与清场仿真系统，量化比较 4 种管理策略（P0～P3）在 3 类需求场景（S1～S3）下的资源利用率、等待时间、拥堵比例与稳定性。

## 1. 开源项目与许可证说明

| 开源项目 | 仓库地址 | 许可证 | 本项目中的用途 |
|---|---|---|---|
| **Mesa** (`3.5.5`) | https://github.com/projectmesa/mesa | Apache-2.0 | 多智能体（Agent/Model）建模、分钟级调度与数据采集 |
| **Streamlit** (`1.69.0`) | https://github.com/streamlit/streamlit | Apache-2.0 | 四区交互式仿真界面、策略对比展示与历史记录导出 |

官方示例复现证据（命令、日志与截图）保存在 `docs/framework/` 目录。

## 2. 环境安装与运行要求

> **版本兼容说明**：已补全延迟注解兼容，支持 **Python 3.12 / 3.13 / 3.14 / 3.15** 全版本稳定运行；`run_batch` 与 `ExperimentStore.save_batch` 已内置多核并行加速与单次规范化编码优化。

```powershell
# 1. 创建虚拟环境（支持 Python 3.12+）
uv venv .venv --python 3.12
# 或 python -m venv .venv

# 2. 安装依赖
.venv\Scripts\python.exe -m pip install -r requirements.txt
```

## 3. 快速复现流程

### 3.1 运行全部单元测试与异常边界测试
```powershell
.venv\Scripts\python.exe -B -m pytest -p no:cacheprovider -v tests
```

### 3.2 运行主实验 + 敏感性 + P3 二维调优 + 极端压力测试（支持多核并行）
```powershell
# 完整执行 240 次主实验 + 240 次暂离期限敏感性 + 160 次 P3 二维调优 + 150 次极端压力测试（共 790 次，支持多核并行与断点续跑）
.venv\Scripts\python.exe train.py --mode all --workers 8
# 也可按需单独运行：--mode main | sensitivity | p3_tuning | stress
```
- 配置文件：`configs/main_experiment.json`
- 落盘结果：`results/main/`、`results/sensitivity/`、`results/p3_tuning/`、`results/stress/`
- 运行日志：`logs/train_*.log`
- 自动导出的样例数据：`data_sample/`（数据说明见 `data_sample/data_card.md`）

### 3.3 独立评估、配对检验与图表生成
```powershell
.venv\Scripts\python.exe evaluate.py --results results
```
- 导出汇总表：`results/summary_descriptive.csv`、`results/summary_paired.csv`、`results/summary_sensitivity.csv`、`results/summary_p3_tuning.csv`、`results/summary_stress.csv`、`results/evaluation_report.json`
- 导出高清图表：`results/charts/`（23 张高清图：柱状对比、箱线图、S3 时间序列、座位热力图、敏感性曲线、P3 二维调优热力图、极端压力测试曲线）

### 3.5 一键打包课程提交压缩包
```powershell
.\scripts\pack_submission.ps1 -Name "姓名" -StudentId "学号"
```
自动校验必备目录并剔除 `.venv`、`.git` 及 GB 级原始运行缓存，输出符合任务书规范的 `项目112_姓名_学号.zip`。

### 3.4 启动 Streamlit 可视化交互应用
```powershell
# 方式一：一键环境自检并启动（推荐）
.\run_demo.ps1

# 方式二：直接启动
.venv\Scripts\streamlit.exe run app.py
```
应用包含四个明确分区：
- **输入区**：侧边栏集中配置场景预设、策略集合、布局行列、主窗口/清场时长、暂离期限、预约规则与随机种子，点击提交按钮后统一校验并运行。
- **错误提示区**：对负数、超限、缺失、预约锁座超容量、概率之和超 1 等异常输入提供明确中文报错与修正建议。
- **结果区**：区分**主观察窗口（0~T）与清场疏散阶段（T~T+L）**独立指标卡，支持多策略并排对照表、四态座位时间序列、座位热力图、**分钟级 6×10 座位四态时间轴动态回放（支持双策略同分钟并排对比）**，以及带核心结论 KPI 卡、交互筛选与一键 ZIP 导出的 240 次主实验/敏感性/P3 调优仪表盘。
- **历史区**：自动扫描本地持久化实验库（主实验、交互运行、敏感性与 P3 调优），支持按场景/策略筛选、页面内秒级恢复回放图表与时间轴，以及 `config.json` / 明细 CSV 下载。

## 4. 目录结构

```text
Mesa-Seat-Simulation/
├── app.py                   # Streamlit 四区交互应用入口
├── train.py                 # 240次主实验与敏感性实验运行入口
├── evaluate.py              # 独立统计评估、配对检验与图表生成入口
├── requirements.txt         # Python 依赖清单
├── configs/                 # 正式实验配置（main_experiment.json）
├── data_sample/             # 样例数据与 data_card.md
├── src/seat_sim/
│   ├── config.py            # 配置校验与指纹身份
│   ├── simulation/          # Mesa 模型、学生、座位、自习室、队列、预约
│   ├── strategies/          # P0~P3 策略规则、选座与预约裁决
│   ├── experiments/         # 场景生成、批量执行、持久化、敏感性实验
│   └── analysis/            # 采集器、指标、描述统计、配对检验、图表
├── results/                 # 实验持久化库、汇总表与图表（运行后生成）
├── logs/                    # 运行日志（运行后生成）
├── tests/                   # 单元测试、集成测试与异常边界测试
└── docs/                    # 任务书、设计报告、阶段验收报告与框架复现证据
```

## 5. 常见问题

1. **导入时报 `NameError: name 'Seat' is not defined`**：当前 Python 版本低于 3.14，请切换到 Python 3.14+ 虚拟环境。
2. **图表中文显示为方块**：`src/seat_sim/analysis/charts.py` 已内置 `Microsoft YaHei` / `SimHei` / `PingFang SC` 字体回退；如在无中文字体的精简 Linux 容器运行，请安装 `fonts-noto-cjk`。
3. **重复运行 `train.py` 是否会覆盖已有实验？**：不会。`ExperimentStore` 默认开启断点续跑与写锁保护，已完成槽位直接跳过；若需从零重跑，请清理 `results/main/` 后再执行。
