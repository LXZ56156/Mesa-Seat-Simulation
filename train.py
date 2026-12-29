"""项目 112 仿真运行与参数实验入口（train.py）。

职责：
1. 加载并校验 configs/main_experiment.json 等实验配置；
2. 通过 ExperimentStore 执行 3 场景 × 4 策略 × 20 种子 = 240 次主实验（支持断点续跑）；
3. 执行暂离保留期限（holding_limit_minutes）参数敏感性实验；
4. 记录运行日志至 logs/，并可导出 data_sample/ 样例数据。
"""

from __future__ import annotations

import argparse
import csv
import json
import logging
import os
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parent
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from seat_sim.config import load_config
from seat_sim.experiments.persistence import ExperimentStore
from seat_sim.experiments.runner import run_batch
from seat_sim.experiments.sensitivity import (
    DEFAULT_HOLDING_LIMITS,
    DEFAULT_P3_GRACE_GRID,
    DEFAULT_P3_HOLDING_GRID,
    DEFAULT_STRESS_MULTIPLIERS,
    run_holding_sensitivity,
    run_p3_2d_tuning,
    run_stress_test,
)


def setup_logger(log_dir: Path) -> tuple[logging.Logger, Path]:
    """初始化控制台与文件双输出日志。"""
    log_dir.mkdir(parents=True, exist_ok=True)
    ts = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    log_file = log_dir / f"train_{ts}.log"

    logger = logging.getLogger("seat_sim.train")
    logger.setLevel(logging.INFO)
    logger.handlers.clear()
    fmt = logging.Formatter("%(asctime)s [%(levelname)s] %(message)s")

    fh = logging.FileHandler(log_file, encoding="utf-8")
    fh.setFormatter(fmt)
    sh = logging.StreamHandler(sys.stdout)
    sh.setFormatter(fmt)
    logger.addHandler(fh)
    logger.addHandler(sh)
    return logger, log_file


def export_data_samples(batch, sample_dir: Path, logger: logging.Logger) -> None:
    """从已完成的主实验批次中抽取典型样例导出到 data_sample/ 供查阅与核验。"""
    sample_dir.mkdir(parents=True, exist_ok=True)
    picked = None
    for out in batch.outcomes:
        ident = out.record.identity
        if ident.scenario_id == "S2" and ident.strategy_id == "P3" and out.data is not None:
            picked = out
            break
    if picked is None:
        picked = next((o for o in batch.outcomes if o.data is not None), None)
    if picked is None or picked.data is None:
        return

    # 1. 导出样例学生到达需求
    arrivals_path = sample_dir / "sample_arrivals_S2.csv"
    if picked.arrivals:
        with arrivals_path.open("w", newline="", encoding="utf-8-sig") as f:
            writer = csv.writer(f)
            writer.writerow(["student_id", "arrival_time", "study_duration", "patience_minutes"])
            for a in picked.arrivals:
                writer.writerow([a.student_id, a.arrival_time, a.study_duration, a.patience_minutes])

    # 2. 导出样例分钟级时间序列
    ts_path = sample_dir / "sample_timeseries_S2_P3.csv"
    with ts_path.open("w", newline="", encoding="utf-8-sig") as f:
        writer = csv.writer(f)
        writer.writerow(["minute", "phase", "occupied", "held", "reserved", "free", "queue_length"])
        for rec in picked.data.intervals:
            counts = {"OCCUPIED": 0, "HELD": 0, "RESERVED": 0, "FREE": 0}
            for s in rec.snapshot.seats:
                counts[s.state.value] += 1
            writer.writerow([
                rec.start,
                rec.phase,
                counts["OCCUPIED"],
                counts["HELD"],
                counts["RESERVED"],
                counts["FREE"],
                len(rec.snapshot.queue),
            ])

    # 3. 导出样例布局信息
    layout_path = sample_dir / "sample_layout_6x10.json"
    seats_meta = [
        {"seat_id": s.seat_id, "row": s.row, "column": s.column}
        for s in (picked.data.initial_snapshot.seats if picked.data.initial_snapshot else ())
    ]
    layout_path.write_text(
        json.dumps(
            {
                "capacity": picked.data.capacity,
                "main_minutes": picked.data.main_minutes,
                "clearance_limit": picked.data.clearance_limit,
                "seats": seats_meta,
            },
            ensure_ascii=False,
            indent=2,
        ),
        encoding="utf-8",
    )
    logger.info("已导出样例数据至 %s", sample_dir)


def run_main_experiment(config_path: Path, out_dir: Path, logger: logging.Logger, *, workers: int = 1):
    """加载主配置并通过 ExperimentStore 运行全部槽位（支持续跑与多核并行）。"""
    cfg = load_config(config_path)
    total_slots = len(cfg.scenarios) * len(cfg.seeds)
    logger.info(
        "开始主实验 %s：场景策略组合=%d，随机种子=%d，总槽位=%d，并行进程=%d",
        cfg.experiment_id,
        len(cfg.scenarios),
        len(cfg.seeds),
        total_slots,
        workers,
    )
    t0 = time.perf_counter()
    if (out_dir / "manifest.json").exists():
        store = ExperimentStore.open(out_dir, expected_config=cfg)
        logger.info("检测到已有实验库，执行断点续跑：%s", out_dir)
        manifest = store.resume()
        batch = store.load_batch()
    else:
        store = ExperimentStore.create(out_dir, cfg)
        logger.info("已创建实验库，开始批量执行 %d 次仿真：%s", total_slots, out_dir)
        batch = run_batch(cfg, workers=workers)
        manifest = store.save_batch(batch, expected_revision=0, workers=workers)
    elapsed = time.perf_counter() - t0
    ok_count = sum(1 for a in manifest.attempts if a.sha256 is not None and a.status in ("SUCCESS", "COMPLETED", "success", "completed"))
    logger.info(
        "主实验完成：revision=%d，成功运行=%d/%d，总耗时=%.2fs",
        manifest.revision,
        ok_count,
        total_slots,
        elapsed,
    )
    return store, batch


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="自习室座位选择行为仿真实验运行入口")
    parser.add_argument(
        "--config",
        type=Path,
        default=ROOT / "configs" / "main_experiment.json",
        help="主实验 JSON 配置文件路径",
    )
    parser.add_argument(
        "--out",
        type=Path,
        default=ROOT / "results",
        help="结果输出根目录（包含 main/ 和 sensitivity/）",
    )
    parser.add_argument(
        "--mode",
        choices=("main", "sensitivity", "p3_tuning", "stress", "all"),
        default="all",
        help="运行模式：main=240次主实验，sensitivity=暂离期限敏感性，p3_tuning=P3二维参数调优，stress=极端压力测试，all=全部运行",
    )
    parser.add_argument(
        "--workers",
        type=int,
        default=max(1, min(os.cpu_count() or 4, 8)),
        help="多进程并行工作进程数（默认自动取 CPU 核数上限 8）",
    )
    parser.add_argument(
        "--holding-limits",
        type=str,
        default=",".join(str(x) for x in DEFAULT_HOLDING_LIMITS),
        help="敏感性实验的暂离保留期限列表（逗号分隔整数分钟）",
    )
    parser.add_argument(
        "--strategy",
        choices=("P1", "P3"),
        default="P1",
        help="暂离保留期限敏感性实验的目标策略",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    logger, log_file = setup_logger(ROOT / "logs")
    logger.info("日志文件：%s", log_file)

    try:
        cfg = load_config(args.config)
    except Exception as exc:
        logger.error("配置加载或校验失败：%s", exc)
        return 1

    if args.mode in ("main", "all"):
        _store, batch = run_main_experiment(args.config, args.out / "main", logger, workers=args.workers)
        export_data_samples(batch, ROOT / "data_sample", logger)

    if args.mode in ("sensitivity", "all"):
        try:
            limits = tuple(int(x.strip()) for x in args.holding_limits.split(",") if x.strip())
            if not limits or any(x < 0 for x in limits):
                raise ValueError("holding-limits 必须为非负整数列表")
        except ValueError as exc:
            logger.error("敏感性参数错误：%s", exc)
            return 1

        logger.info("开始暂离保留期限敏感性实验：策略=%s，水平=%s，并行进程=%d", args.strategy, limits, args.workers)
        t0 = time.perf_counter()
        levels = run_holding_sensitivity(
            cfg,
            args.out / "sensitivity",
            holding_limits=limits,
            scenario_ids=("S2", "S3"),
            strategy_id=args.strategy,
            persist=True,
            workers=args.workers,
        )
        logger.info(
            "敏感性实验完成：共 %d 个水平，耗时=%.2fs",
            len(levels),
            time.perf_counter() - t0,
        )

    if args.mode in ("p3_tuning", "all"):
        logger.info(
            "开始 P3 二维参数调优实验：holding=%s，grace=%s（S3 × 10 种子，并行进程=%d）",
            DEFAULT_P3_HOLDING_GRID,
            DEFAULT_P3_GRACE_GRID,
            args.workers,
        )
        t0 = time.perf_counter()
        cells = run_p3_2d_tuning(
            cfg,
            args.out / "p3_tuning",
            holding_limits=DEFAULT_P3_HOLDING_GRID,
            grace_minutes_list=DEFAULT_P3_GRACE_GRID,
            scenario_id="S3",
            max_seeds=10,
            persist=True,
            workers=args.workers,
        )
        logger.info(
            "P3 二维参数调优完成：共 %d 个网格点，耗时=%.2fs",
            len(cells),
            time.perf_counter() - t0,
        )

    if args.mode in ("stress", "all"):
        logger.info(
            "开始极端到达率压力测试：倍率=%s（P0/P1/P3 × 10 种子，并行进程=%d）",
            DEFAULT_STRESS_MULTIPLIERS,
            args.workers,
        )
        t0 = time.perf_counter()
        stress_levels = run_stress_test(
            cfg,
            args.out / "stress",
            multipliers=DEFAULT_STRESS_MULTIPLIERS,
            strategies=("P0", "P1", "P3"),
            max_seeds=10,
            persist=True,
            workers=args.workers,
        )
        logger.info(
            "极端压力测试完成：共 %d 个负荷水平，耗时=%.2fs",
            len(stress_levels),
            time.perf_counter() - t0,
        )

    logger.info("全部任务执行完毕。")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
