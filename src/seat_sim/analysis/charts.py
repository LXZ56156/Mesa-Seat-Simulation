"""仿真结果可视化图表模块：时间序列、座位热力图、箱线图、策略对比图与敏感性曲线。"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.figure import Figure

from ..simulation.seat import SeatState
from .collector import RunData
from .descriptive import DescriptiveSummary

STRATEGY_ORDER: tuple[str, ...] = ("P0", "P1", "P2", "P3")
STRATEGY_LABELS: dict[str, str] = {
    "P0": "P0 基线(无限保留)",
    "P1": "P1 暂离限时释放",
    "P2": "P2 预约选座",
    "P3": "P3 预约+限时释放",
}
STRATEGY_COLORS: dict[str, str] = {
    "P0": "#64748b",
    "P1": "#2563eb",
    "P2": "#d97706",
    "P3": "#059669",
}


def configure_chinese_font() -> None:
    """配置跨平台中文字体回退，避免中文方块乱码与负号缺失。"""
    matplotlib.rcParams["font.sans-serif"] = [
        "Microsoft YaHei",
        "SimHei",
        "PingFang SC",
        "Noto Sans CJK SC",
        "DejaVu Sans",
    ]
    matplotlib.rcParams["axes.unicode_minus"] = False


def save_figure(fig: Figure, path: str | Path, *, dpi: int = 160) -> Path:
    """将图表保存为 PNG 并关闭图像句柄以释放内存。"""
    out = Path(path)
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=dpi, facecolor="white")
    plt.close(fig)
    return out


def plot_run_timeseries(run_data: RunData, *, title: str | None = None) -> Figure:
    """绘制单次运行的四态座位数时间序列与等待队列长度曲线（主窗口与清场分界）。"""
    configure_chinese_font()
    minutes: list[int] = []
    occupied: list[int] = []
    held: list[int] = []
    reserved: list[int] = []
    free: list[int] = []
    queue_len: list[int] = []

    for rec in run_data.intervals:
        minutes.append(rec.start)
        counts = {state: 0 for state in SeatState}
        for seat in rec.snapshot.seats:
            counts[seat.state] += 1
        occupied.append(counts[SeatState.OCCUPIED])
        held.append(counts[SeatState.HELD])
        reserved.append(counts[SeatState.RESERVED])
        free.append(counts[SeatState.FREE])
        queue_len.append(len(rec.snapshot.queue))

    fig, (ax1, ax2) = plt.subplots(
        2, 1, figsize=(10, 6.2), sharex=True, gridspec_kw={"height_ratios": [2.2, 1.0]}, layout="constrained"
    )
    if minutes:
        ax1.stackplot(
            minutes,
            occupied,
            held,
            reserved,
            free,
            labels=["实际在座 (OCCUPIED)", "暂离保留 (HELD)", "预约锁定 (RESERVED)", "空闲 (FREE)"],
            colors=["#2563eb", "#f59e0b", "#8b5cf6", "#e2e8f0"],
            alpha=0.88,
        )
        ax2.plot(minutes, queue_len, color="#dc2626", linewidth=1.8, label="等待队列人数 (Q)")
        ax2.fill_between(minutes, queue_len, color="#fca5a5", alpha=0.35)

        if max(minutes) >= run_data.main_minutes:
            for ax in (ax1, ax2):
                ax.axvline(
                    run_data.main_minutes,
                    color="#0f172a",
                    linestyle="--",
                    linewidth=1.3,
                    label="主观察窗口截止 (T)" if ax is ax1 else None,
                )

    ax1.set_ylabel("座位数 (个)")
    ax1.set_ylim(0, max(run_data.capacity, 1))
    ax1.legend(loc="upper right", ncol=2, fontsize=8.5, frameon=True)
    ax1.grid(axis="y", linestyle=":", alpha=0.5)
    ax1.set_title(title or f"单次仿真座位状态与队列时间序列 (容量={run_data.capacity}, T={run_data.main_minutes}min)")

    ax2.set_xlabel("仿真时间 (分钟)")
    ax2.set_ylabel("排队人数")
    ax2.set_ylim(bottom=0)
    ax2.legend(loc="upper right", fontsize=8.5)
    ax2.grid(axis="y", linestyle=":", alpha=0.5)
    return fig


def plot_seat_heatmap(
    run_data: RunData,
    *,
    rows: int,
    columns: int,
    mode: str = "utilization",
    phase: str = "main",
    title: str | None = None,
) -> Figure:
    """绘制二维座位布局热力图，支持实际使用率(utilization)或占座/预约闲置率(idle)。"""
    configure_chinese_font()
    target_states = {SeatState.OCCUPIED} if mode == "utilization" else {SeatState.HELD, SeatState.RESERVED}
    records = [r for r in run_data.intervals if phase == "all" or r.phase == phase]
    denom = max(len(records), 1)
    grid = np.zeros((rows, columns), dtype=float)

    for rec in records:
        for seat in rec.snapshot.seats:
            if seat.state in target_states and 0 <= seat.row < rows and 0 <= seat.column < columns:
                grid[seat.row, seat.column] += 1.0
    grid = (grid / denom) * 100.0

    fig, ax = plt.subplots(figsize=(max(7.2, columns * 0.72), max(4.2, rows * 0.65)), layout="constrained")
    cmap = "YlGnBu" if mode == "utilization" else "YlOrRd"
    im = ax.imshow(grid, cmap=cmap, vmin=0.0, vmax=100.0, aspect="auto")
    cbar = fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    cbar.set_label("时间占比 (%)")

    for r in range(rows):
        for c in range(columns):
            val = grid[r, c]
            text_color = "white" if val > 58 else "#0f172a"
            ax.text(c, r, f"{val:.0f}%", ha="center", va="center", color=text_color, fontsize=8)

    ax.set_xticks(range(columns), [f"C{c + 1}" for c in range(columns)])
    ax.set_yticks(range(rows), [f"R{r + 1}" for r in range(rows)])
    ax.set_xlabel("列号")
    ax.set_ylabel("行号")
    default_label = "实际学习使用率" if mode == "utilization" else "占座/预约闲置占比"
    ax.set_title(title or f"自习室座位空间热力图 — {default_label} ({phase} 阶段)")
    return fig


def plot_strategy_boxplot(
    summaries: Sequence[DescriptiveSummary],
    *,
    scenario_id: str,
    metric_label: str,
    as_percent: bool = False,
    title: str | None = None,
) -> Figure:
    """绘制单场景下 P0~P3 多种子样本分布箱线图。"""
    configure_chinese_font()
    by_strategy = {s.group.strategy_id: s for s in summaries if s.group.scenario_id == scenario_id}
    ordered = [sid for sid in STRATEGY_ORDER if sid in by_strategy]
    scale = 100.0 if as_percent else 1.0

    data = [[pt.value * scale for pt in by_strategy[sid].samples] for sid in ordered]
    labels = [STRATEGY_LABELS.get(sid, sid) for sid in ordered]

    fig, ax = plt.subplots(figsize=(8.6, 4.8), layout="constrained")
    if data:
        bp = ax.boxplot(data, tick_labels=labels, patch_artist=True, widths=0.52)
        for patch, sid in zip(bp["boxes"], ordered):
            patch.set_facecolor(STRATEGY_COLORS.get(sid, "#3b82f6"))
            patch.set_alpha(0.68)
        for median in bp["medians"]:
            median.set_color("#0f172a")
            median.set_linewidth(1.8)
        rng = np.random.default_rng(42)
        for idx, vals in enumerate(data, start=1):
            if vals:
                jitter = rng.uniform(-0.11, 0.11, size=len(vals))
                ax.scatter(np.full(len(vals), idx) + jitter, vals, color="#1e293b", s=18, alpha=0.65, zorder=3)

    ax.set_ylabel(f"{metric_label} (%)" if as_percent else metric_label)
    ax.set_title(title or f"场景 {scenario_id} 多策略分布箱线图 — {metric_label}")
    ax.grid(axis="y", linestyle=":", alpha=0.55)
    return fig


def plot_strategy_comparison_bar(
    summaries: Sequence[DescriptiveSummary],
    *,
    metric_label: str,
    as_percent: bool = False,
    title: str | None = None,
) -> Figure:
    """绘制跨场景（S1/S2/S3）× 多策略（P0~P3）均值与标准差对比柱状图。"""
    configure_chinese_font()
    scenarios = sorted({s.group.scenario_id for s in summaries})
    strategies = [sid for sid in STRATEGY_ORDER if any(s.group.strategy_id == sid for s in summaries)]
    lookup = {(s.group.scenario_id, s.group.strategy_id): s for s in summaries}
    scale = 100.0 if as_percent else 1.0

    fig, ax = plt.subplots(figsize=(9.5, 5.0), layout="constrained")
    x = np.arange(len(scenarios))
    width = 0.76 / max(len(strategies), 1)

    for idx, sid in enumerate(strategies):
        means: list[float] = []
        stds: list[float] = []
        for sc in scenarios:
            item = lookup.get((sc, sid))
            means.append((item.mean * scale) if item and item.mean is not None else 0.0)
            stds.append((item.std * scale) if item and item.std is not None else 0.0)
        offset = (idx - (len(strategies) - 1) / 2.0) * width
        bars = ax.bar(
            x + offset,
            means,
            width=width * 0.92,
            yerr=stds,
            capsize=3.5,
            label=STRATEGY_LABELS.get(sid, sid),
            color=STRATEGY_COLORS.get(sid, "#3b82f6"),
            alpha=0.88,
        )
        for bar, val in zip(bars, means):
            if val > 0:
                ax.text(
                    bar.get_x() + bar.get_width() / 2.0,
                    bar.get_height(),
                    f"{val:.1f}",
                    ha="center",
                    va="bottom",
                    fontsize=7.8,
                )

    ax.set_xticks(x, scenarios)
    ax.set_xlabel("需求场景")
    ax.set_ylabel(f"{metric_label} (%)" if as_percent else metric_label)
    ax.set_title(title or f"多场景策略对比（均值 ± 标准差）— {metric_label}")
    ax.legend(loc="upper left", ncol=2, fontsize=8.5)
    ax.grid(axis="y", linestyle=":", alpha=0.55)
    return fig


def plot_sensitivity_curve(
    levels: Sequence[int],
    series_by_scenario: Mapping[str, tuple[Sequence[float], Sequence[float]]],
    *,
    metric_label: str,
    as_percent: bool = False,
    title: str | None = None,
) -> Figure:
    """绘制暂离保留期限参数敏感性折线图（含 ±1 标准差阴影带）。"""
    configure_chinese_font()
    scale = 100.0 if as_percent else 1.0
    palette = ["#2563eb", "#dc2626", "#059669", "#d97706"]

    fig, ax = plt.subplots(figsize=(8.8, 4.8), layout="constrained")
    x = np.array(levels, dtype=float)
    for idx, (scenario_id, (means, stds)) in enumerate(series_by_scenario.items()):
        color = palette[idx % len(palette)]
        y = np.array(means, dtype=float) * scale
        err = np.array(stds, dtype=float) * scale
        ax.plot(x, y, marker="o", linewidth=2.0, color=color, label=f"场景 {scenario_id}")
        ax.fill_between(x, np.maximum(0.0, y - err), y + err, color=color, alpha=0.16)

    ax.set_xticks(levels)
    ax.set_xlabel("暂离保留期限 holding_limit_minutes (分钟)")
    ax.set_ylabel(f"{metric_label} (%)" if as_percent else metric_label)
    ax.set_title(title or f"暂离保留期限敏感性分析 — {metric_label}")
    ax.legend(loc="best", fontsize=9)
    ax.grid(True, linestyle=":", alpha=0.55)
    return fig


def plot_seat_snapshot(
    run_data: RunData,
    *,
    rows: int,
    columns: int,
    minute: int,
    title: str | None = None,
) -> Figure:
    """绘制指定分钟 t 的自习室二维座位实时四态快照（空闲/在座学习/暂离占座/预约锁定）。"""
    from matplotlib.colors import ListedColormap
    from matplotlib.patches import Patch

    configure_chinese_font()
    if not run_data.intervals:
        fig, ax = plt.subplots(figsize=(7.2, 4.2), layout="constrained")
        ax.text(0.5, 0.5, "无可用时间步快照", ha="center", va="center")
        ax.axis("off")
        return fig

    idx = max(0, min(minute, len(run_data.intervals) - 1))
    rec = run_data.intervals[idx]
    state_to_code = {
        SeatState.FREE: 0,
        SeatState.OCCUPIED: 1,
        SeatState.HELD: 2,
        SeatState.RESERVED: 3,
    }
    short_code = {
        SeatState.FREE: "空",
        SeatState.OCCUPIED: "学",
        SeatState.HELD: "占",
        SeatState.RESERVED: "约",
    }
    counts = {s: 0 for s in SeatState}
    grid = np.zeros((rows, columns), dtype=int)
    labels = [["" for _ in range(columns)] for _ in range(rows)]

    for seat in rec.snapshot.seats:
        counts[seat.state] += 1
        if 0 <= seat.row < rows and 0 <= seat.column < columns:
            grid[seat.row, seat.column] = state_to_code[seat.state]
            labels[seat.row][seat.column] = short_code[seat.state]

    cmap = ListedColormap(["#f1f5f9", "#2563eb", "#f59e0b", "#8b5cf6"])
    fig, ax = plt.subplots(figsize=(max(6.8, columns * 0.68), max(4.2, rows * 0.68)), layout="constrained")
    ax.imshow(grid, cmap=cmap, vmin=0, vmax=3, aspect="equal")

    # 绘制格子边框线
    ax.set_xticks(np.arange(-0.5, columns, 1), minor=True)
    ax.set_yticks(np.arange(-0.5, rows, 1), minor=True)
    ax.grid(which="minor", color="white", linestyle="-", linewidth=1.6)
    ax.tick_params(which="minor", bottom=False, left=False)

    for r in range(rows):
        for c in range(columns):
            code = grid[r, c]
            txt_color = "#475569" if code == 0 else "white"
            ax.text(c, r, labels[r][c], ha="center", va="center", color=txt_color, fontsize=8.5, fontweight="bold")

    ax.set_xticks(range(columns), [f"C{c + 1}" for c in range(columns)])
    ax.set_yticks(range(rows), [f"R{r + 1}" for r in range(rows)])
    phase_label = "主观察期" if rec.phase == "main" else "清场疏散期"
    q_len = len(rec.snapshot.queue)
    cap = max(run_data.capacity, 1)
    util_now = counts[SeatState.OCCUPIED] / cap * 100.0
    ax.set_title(
        title
        or f"t = {rec.start} min ({phase_label}) | 在座 {counts[SeatState.OCCUPIED]} ({util_now:.0f}%) · "
        f"暂离 {counts[SeatState.HELD]} · 预约 {counts[SeatState.RESERVED]} · 排队 {q_len} 人",
        fontsize=10,
    )
    legend_handles = [
        Patch(facecolor="#2563eb", label=f"在座学习 ({counts[SeatState.OCCUPIED]})"),
        Patch(facecolor="#f59e0b", label=f"暂离占座 ({counts[SeatState.HELD]})"),
        Patch(facecolor="#8b5cf6", label=f"预约锁定 ({counts[SeatState.RESERVED]})"),
        Patch(facecolor="#f1f5f9", edgecolor="#cbd5e1", label=f"空闲 ({counts[SeatState.FREE]})"),
    ]
    ax.legend(handles=legend_handles, loc="upper center", bbox_to_anchor=(0.5, -0.08), ncol=4, fontsize=8.2, frameon=False)
    return fig


def plot_p3_tuning_heatmap(
    holding_limits: Sequence[int],
    grace_minutes: Sequence[int],
    matrix: np.ndarray,
    *,
    metric_label: str,
    as_percent: bool = False,
    baseline_value: float | None = None,
    baseline_label: str = "P1 基准",
    title: str | None = None,
) -> Figure:
    """绘制 P3 组合策略二维参数调优热力图（暂离保留期限 × 预约签到宽限期）。"""
    configure_chinese_font()
    scale = 100.0 if as_percent else 1.0
    data = np.asarray(matrix, dtype=float) * scale

    fig, ax = plt.subplots(figsize=(7.6, 5.0), layout="constrained")
    cmap = "YlGnBu" if as_percent else "YlOrRd"
    im = ax.imshow(data, cmap=cmap, aspect="auto")
    cbar = fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    cbar.set_label(f"{metric_label} (%)" if as_percent else metric_label)

    mid = (float(np.nanmin(data)) + float(np.nanmax(data))) / 2.0 if data.size else 0.0
    for r in range(len(holding_limits)):
        for c in range(len(grace_minutes)):
            val = data[r, c]
            txt_color = "white" if val > mid else "#0f172a"
            fmt = f"{val:.1f}%" if as_percent else f"{val:.2f}"
            ax.text(c, r, fmt, ha="center", va="center", color=txt_color, fontsize=9.5, fontweight="bold")

    ax.set_xticks(range(len(grace_minutes)), [f"{g} min" for g in grace_minutes])
    ax.set_yticks(range(len(holding_limits)), [f"{h} min" for h in holding_limits])
    ax.set_xlabel("预约签到宽限期 grace_minutes (分钟)")
    ax.set_ylabel("暂离保留期限 holding_limit_minutes (分钟)")
    suffix = ""
    if baseline_value is not None:
        bval = baseline_value * scale
        bfmt = f"{bval:.2f}%" if as_percent else f"{bval:.2f}"
        suffix = f"（{baseline_label}: {bfmt}）"
    ax.set_title(title or f"场景 S3 · P3 组合策略二维参数调优 — {metric_label}{suffix}")
    return fig


def plot_stress_curve(
    multipliers: Sequence[float],
    series_by_strategy: Mapping[str, tuple[Sequence[float], Sequence[float]]],
    *,
    metric_label: str,
    as_percent: bool = False,
    title: str | None = None,
) -> Figure:
    """绘制极端到达率压力测试曲线（不同负荷倍率下 P0/P1/P3 抗压与崩溃拐点对比）。"""
    configure_chinese_font()
    scale = 100.0 if as_percent else 1.0

    fig, ax = plt.subplots(figsize=(8.8, 4.8), layout="constrained")
    x = np.array(multipliers, dtype=float)
    for sid in STRATEGY_ORDER:
        if sid not in series_by_strategy:
            continue
        means, stds = series_by_strategy[sid]
        color = STRATEGY_COLORS.get(sid, "#2563eb")
        y = np.array(means, dtype=float) * scale
        err = np.array(stds, dtype=float) * scale
        ax.plot(x, y, marker="o", linewidth=2.2, color=color, label=STRATEGY_LABELS.get(sid, sid))
        ax.fill_between(x, np.maximum(0.0, y - err), y + err, color=color, alpha=0.14)

    ax.set_xticks(multipliers, [f"{m:.1f}×" for m in multipliers])
    ax.set_xlabel("到达率负荷倍率 (相对 S2 常规高峰基准)")
    ax.set_ylabel(f"{metric_label} (%)" if as_percent else metric_label)
    ax.set_title(title or f"极端到达率压力测试（抗压拐点分析）— {metric_label}")
    ax.legend(loc="best", fontsize=9)
    ax.grid(True, linestyle=":", alpha=0.55)
    return fig
