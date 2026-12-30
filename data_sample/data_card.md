# 数据说明卡片（Data Card）

## 1. 数据来源与属性
- **数据类型**：课程模拟仿真数据（Synthetic Course Simulation Data），不含任何真实学生个人信息。
- **构建依据**：基于高校图书馆/自习室日常运行观察假设，结合《需求分析与系统架构设计报告 V1.2》第 2~3 节规则，由 `src/seat_sim/experiments/scenarios.py` 按固定随机种子可复现生成。
- **配置文件与实验脚本**：`configs/main_experiment.json`（主实验 240 次）与 `src/seat_sim/experiments/sensitivity.py`（暂离期限敏感性 240 次、P3 二维调优 160 次、极端到达率压力测试 150 次，合计 790 次）。

## 2. 场景规模与参数假设

| 场景编号 | 场景名称 | 座位规模 | 主观察窗口 T | 清场上限 L | 到达分布特点 | 学习时长分布 | 暂离概率/时长 | 预约意愿/爽约/迟到 |
|---|---|---|---|---|---|---|---|---|
| **S1** | 低需求场景（非考试周平日） | 6×10 = 60 座 | 180 分钟 | 360 分钟 | 供大于求（0~60m 均值约 0.35 人/m，后段约 0.22 人/m） | 45~120 分钟 | 1.5%/min；15~60m | 35% / 15% / 15% |
| **S2** | 常规需求场景（日常高峰+平稳） | 6×10 = 60 座 | 180 分钟 | 360 分钟 | 早高峰约 0.85 人/m，中段 0.62，后段 0.42，阶段性满座 | 60~120 分钟 | 1.5%/min；15~60m | 35% / 15% / 15% |
| **S3** | 高需求场景（期末考前高峰） | 6×10 = 60 座 | 180 分钟 | 360 分钟 | 持续拥堵（0~60m 约 1.40 人/m，中段 1.00，后段 0.70） | 60~120 分钟 | 1.8%/min；15~60m | 40% / 15% / 15% |

- **策略对照变量**：
  - `P0`：基线策略（随机选座、无预约、暂离无限保留）。
  - `P1`：暂离限时释放（`holding_limit_minutes = 20` 分钟，无预约）。
  - `P2`：预约选座（最大锁座数 `max_locks = 30`，签到宽限 `grace_minutes = 10` 分钟，暂离沿用 P0）。
  - `P3`：综合策略（同时启用 `holding_limit_minutes = 20` 与预约规则 `max_locks = 30, grace_minutes = 10`）。

## 3. 核心数据字段与标签

### 3.1 学生需求样例（`sample_arrivals_S2.csv`）
| 字段名 | 类型 | 说明 |
|---|---|---|
| `student_id` | string | 稳定学生编号（如 `S2-1001-0001`） |
| `arrival_time` | int | 计划到达分钟（`[0, T)`） |
| `study_duration` | int | 计划实际学习总分钟数（暂离期间暂停扣减） |
| `patience_minutes` | int | 单次排队等待耐心上限（分钟） |

### 3.2 分钟级状态时间序列样例（`sample_timeseries_S2_P3.csv`）
| 字段名 | 类型 | 说明 |
|---|---|---|
| `minute` | int | 仿真分钟序号 |
| `phase` | enum | `main`（主观察窗口 `[0, T)`）或 `clearance`（清场阶段） |
| `occupied` | int | 实际在座学习座位数（`O`） |
| `held` | int | 暂离保留座位数（`H`） |
| `reserved` | int | 预约锁定且未签到座位数（`R`） |
| `free` | int | 空闲座位数（`F`，恒满足 `O + H + R + F = C`） |
| `queue_length` | int | 当前 FIFO 等待队列人数（`Q`） |

## 4. 生成、清洗与校验规则
1. **配置强校验**：所有概率必须在 `[0, 1]` 内且 `no_show_probability + delay_probability <= 1`；时间分段必须从 0 连续无重叠覆盖至 `T`；预约最大锁座数不得超过总容量 `rows × columns`。
2. **外生需求复用与随机流隔离**：同一场景、同一种子下，P0～P3 共享完全一致的冻结学生到达序列与潜在暂离/预约意愿，通过 SHA-256 `demand_digest` 校验防止数据串扰。
3. **一致性守恒检查**：每分钟强制校验 `FREE + OCCUPIED + HELD + RESERVED == capacity`，且 `0 <= utilization_rate <= occupancy_rate <= 1`。

## 5. 数据划分方式（共 790 次仿真运行）
- **主实验（240 次）**：20 个固定整数随机种子（`1001`～`1020`），按 `(scenario_id, seed)` 配对，形成 3 场景 × 4 策略 × 20 种子 = 240 次独立运行，保存在 `results/main/`，汇总见 `results/summary_descriptive.csv` 与 `results/summary_paired.csv`。
- **暂离保留期限敏感性实验（240 次）**：在 S2/S3 场景下固定 20 个随机种子，扫描 `holding_limit_minutes ∈ {0, 10, 20, 30, 45, 60}`，保存在 `results/sensitivity/`，汇总见 `results/summary_sensitivity.csv`。
- **P3 组合策略二维参数调优（160 次）**：在 S3 场景下固定 10 个随机种子，联合扫描 `holding_limit_minutes ∈ {10, 15, 20, 30}` × `grace_minutes ∈ {0, 5, 10, 15}`（16 组参数），保存在 `results/p3_tuning/`，汇总见 `results/summary_p3_tuning.csv`。
- **极端到达率压力测试（150 次）**：以 S2 常规高峰到达率为基准缩放 `0.5× / 1.0× / 1.5× / 2.0× / 2.5×`（5 档负荷 × P0/P1/P3 × 10 种子），保存在 `results/stress/`，汇总见 `results/summary_stress.csv`。
- **样例数据**：运行 `train.py` 后自动在 `data_sample/` 生成 `sample_arrivals_S2.csv`、`sample_timeseries_S2_P3.csv` 与 `sample_layout_6x10.json`。

## 6. 隐私与局限性声明
- **隐私合规**：全部数据均为程序生成的匿名模拟编号（如 `S2-1001-0001`），不涉及任何真实个人姓名、学号、校园卡号或轨迹隐私。
- **模型局限**：当前模型采用离散 1 分钟步长与均匀随机选座，未考虑靠窗/插座等空间偏好、结伴选座及物理步行耗时，结论仅反映给定假设下的策略相对规律，不能直接等同于真实校园实测值。


## 7. 样例可视化与界面运行截图
- **交互系统实时对比界面**：`../docs/screenshots/01_live_compare.png`
- **跨场景多策略利用率对比图**：`../results/charts/bar_utilization_rate.png`
- **高需求场景 S3 · P3 时间序列图**：`../results/charts/timeseries_S3_P3.png`
- **暂离保留期限敏感性曲线**：`../results/charts/sensitivity_utilization_rate.png`
- **P3 二维参数调优热力图**：`../results/charts/p3_tuning_utilization_rate.png`
- **极端到达率压力测试曲线**：`../results/charts/stress_utilization_rate.png`
