import argparse
import pathlib
import re
from itertools import combinations


RUN_NAMES = ("dp", "fsdp", "tp", "fsdp_tp", "pipeline")
DEFAULT_SINGLE_DIR = pathlib.Path("/tmp/dist_training_eq")
DEFAULT_BASELINE_DIR = pathlib.Path("/tmp/dist_training_eq_naive")
DEFAULT_CANDIDATE_DIR = pathlib.Path("/tmp/dist_training_eq_optimized")

STEP_RE = re.compile(r"step=\d+ loss=([0-9.]+)")
EPOCH_RE = re.compile(r"epoch=\d+ mean_loss=([0-9.]+)")
TRAINING_TIME_RE = re.compile(
    r"training_time_s=([0-9.]+)"
    r"(?: avg_step_time_ms=([0-9.]+) median_step_time_ms=([0-9.]+) "
    r"min_step_time_ms=([0-9.]+) max_step_time_ms=([0-9.]+))? "
    r"num_steps=(\d+)"
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Compare equivalence and timing across distributed training runs.")
    parser.add_argument("--dir", type=pathlib.Path, default=None, help="Compare runs within a single log directory.")
    parser.add_argument("--baseline-dir", type=pathlib.Path, default=None, help="Baseline log directory.")
    parser.add_argument("--candidate-dir", type=pathlib.Path, default=None, help="Candidate log directory.")
    return parser.parse_args()


def parse_training_summary(log_text: str) -> dict[str, float | int] | None:
    match = TRAINING_TIME_RE.search(log_text)
    if match is None:
        return None

    training_time_s, avg_step_time_ms, median_step_time_ms, min_step_time_ms, max_step_time_ms, num_steps = match.groups()
    summary: dict[str, float | int] = {
        "training_time_s": float(training_time_s),
        "num_steps": int(num_steps),
    }
    if avg_step_time_ms is not None:
        summary["avg_step_time_ms"] = float(avg_step_time_ms)
        summary["median_step_time_ms"] = float(median_step_time_ms)
        summary["min_step_time_ms"] = float(min_step_time_ms)
        summary["max_step_time_ms"] = float(max_step_time_ms)
    return summary


def load_run_directory(base: pathlib.Path) -> dict[str, object]:
    logs = {name: (base / f"{name}.log").read_text() for name in RUN_NAMES}
    step_losses = {name: [float(x) for x in STEP_RE.findall(log_text)] for name, log_text in logs.items()}
    epoch_losses = {name: [float(x) for x in EPOCH_RE.findall(log_text)] for name, log_text in logs.items()}
    training_summaries = {
        name: parse_training_summary(log_text)
        for name, log_text in logs.items()
    }
    return {
        "base": base,
        "logs": logs,
        "step_losses": step_losses,
        "epoch_losses": epoch_losses,
        "training_summaries": training_summaries,
    }


def max_or_nan(values: list[float]) -> float:
    return max(values) if values else float("nan")


def print_directory_summary(title: str, run_data: dict[str, object]) -> None:
    step_losses = run_data["step_losses"]
    epoch_losses = run_data["epoch_losses"]
    training_summaries = run_data["training_summaries"]

    print(f"{title} [{run_data['base']}]")
    for name in RUN_NAMES:
        print(f"{name}: steps={len(step_losses[name])}, epochs={len(epoch_losses[name])}")

    print()
    for name in RUN_NAMES:
        summary = training_summaries[name]
        if summary is None:
            print(f"{name} timing: not logged")
            continue

        timing_line = (
            f"{name} timing: training_time_s={summary['training_time_s']:.6f} "
            f"num_steps={summary['num_steps']}"
        )
        if "avg_step_time_ms" in summary:
            timing_line += (
                f" avg_step_time_ms={summary['avg_step_time_ms']:.3f} "
                f"median_step_time_ms={summary['median_step_time_ms']:.3f} "
                f"min_step_time_ms={summary['min_step_time_ms']:.3f} "
                f"max_step_time_ms={summary['max_step_time_ms']:.3f}"
            )
        print(timing_line)

    print()
    for left_name, right_name in combinations(RUN_NAMES, 2):
        step_diffs = [abs(left_value - right_value) for left_value, right_value in zip(step_losses[left_name], step_losses[right_name])]
        epoch_diffs = [abs(left_value - right_value) for left_value, right_value in zip(epoch_losses[left_name], epoch_losses[right_name])]
        print(
            f"{left_name} vs {right_name}: "
            f"max_step_abs_diff={max_or_nan(step_diffs):.8f}, "
            f"mismatches_gt_1e-6={sum(diff > 1e-6 for diff in step_diffs)}, "
            f"mismatches_gt_1e-5={sum(diff > 1e-5 for diff in step_diffs)}, "
            f"max_epoch_abs_diff={max_or_nan(epoch_diffs):.8f}"
        )

    print("epoch_means =", epoch_losses["dp"])
    print("first_5_step_losses =", step_losses["dp"][:5])
    print("last_5_step_losses =", step_losses["dp"][-5:])


def print_candidate_vs_baseline(
    baseline_data: dict[str, object],
    candidate_data: dict[str, object],
) -> None:
    baseline_steps = baseline_data["step_losses"]
    candidate_steps = candidate_data["step_losses"]
    baseline_epochs = baseline_data["epoch_losses"]
    candidate_epochs = candidate_data["epoch_losses"]
    baseline_summaries = baseline_data["training_summaries"]
    candidate_summaries = candidate_data["training_summaries"]

    print()
    print(f"candidate vs baseline [{candidate_data['base']}] vs [{baseline_data['base']}]")
    for name in RUN_NAMES:
        step_diffs = [abs(left_value - right_value) for left_value, right_value in zip(baseline_steps[name], candidate_steps[name])]
        epoch_diffs = [abs(left_value - right_value) for left_value, right_value in zip(baseline_epochs[name], candidate_epochs[name])]
        print(
            f"{name}: "
            f"max_step_abs_diff={max_or_nan(step_diffs):.8f} "
            f"mismatches_gt_1e-6={sum(diff > 1e-6 for diff in step_diffs)} "
            f"mismatches_gt_1e-5={sum(diff > 1e-5 for diff in step_diffs)} "
            f"max_epoch_abs_diff={max_or_nan(epoch_diffs):.8f}"
        )

        baseline_summary = baseline_summaries[name]
        candidate_summary = candidate_summaries[name]
        if baseline_summary is None or candidate_summary is None:
            continue

        training_delta_s = candidate_summary["training_time_s"] - baseline_summary["training_time_s"]
        speedup = baseline_summary["training_time_s"] / candidate_summary["training_time_s"]
        timing_line = (
            f"{name} timing_delta: "
            f"baseline_training_time_s={baseline_summary['training_time_s']:.6f} "
            f"candidate_training_time_s={candidate_summary['training_time_s']:.6f} "
            f"delta_training_time_s={training_delta_s:.6f} "
            f"speedup={speedup:.4f}x"
        )
        if "avg_step_time_ms" in baseline_summary and "avg_step_time_ms" in candidate_summary:
            avg_step_delta_ms = candidate_summary["avg_step_time_ms"] - baseline_summary["avg_step_time_ms"]
            timing_line += (
                f" baseline_avg_step_time_ms={baseline_summary['avg_step_time_ms']:.3f} "
                f"candidate_avg_step_time_ms={candidate_summary['avg_step_time_ms']:.3f} "
                f"delta_avg_step_time_ms={avg_step_delta_ms:.3f}"
            )
        print(timing_line)


def resolve_run_mode(args: argparse.Namespace) -> tuple[pathlib.Path, pathlib.Path | None]:
    if args.dir is not None:
        return args.dir, None
    if args.baseline_dir is not None and args.candidate_dir is not None:
        return args.baseline_dir, args.candidate_dir
    if DEFAULT_BASELINE_DIR.exists() and DEFAULT_CANDIDATE_DIR.exists():
        return DEFAULT_BASELINE_DIR, DEFAULT_CANDIDATE_DIR
    return DEFAULT_SINGLE_DIR, None


def main() -> None:
    args = parse_args()
    baseline_dir, candidate_dir = resolve_run_mode(args)

    baseline_data = load_run_directory(baseline_dir)
    print_directory_summary("baseline", baseline_data)

    if candidate_dir is not None:
        print()
        candidate_data = load_run_directory(candidate_dir)
        print_directory_summary("candidate", candidate_data)
        print_candidate_vs_baseline(baseline_data, candidate_data)


if __name__ == "__main__":
    main()