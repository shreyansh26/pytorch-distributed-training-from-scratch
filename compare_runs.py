import pathlib
import re
from itertools import combinations


RUN_NAMES = ("dp", "fsdp", "tp", "fsdp_tp")


base = pathlib.Path("/tmp/dist_training_eq")
logs = {name: (base / f"{name}.log").read_text() for name in RUN_NAMES}
step_re = re.compile(r"step=\d+ loss=([0-9.]+)")
epoch_re = re.compile(r"epoch=\d+ mean_loss=([0-9.]+)")
training_time_re = re.compile(
    r"training_time_s=([0-9.]+)"
    r"(?: avg_step_time_ms=([0-9.]+) median_step_time_ms=([0-9.]+) "
    r"min_step_time_ms=([0-9.]+) max_step_time_ms=([0-9.]+))? "
    r"num_steps=(\d+)"
)
step_losses = {k: [float(x) for x in step_re.findall(v)] for k, v in logs.items()}
epoch_losses = {k: [float(x) for x in epoch_re.findall(v)] for k, v in logs.items()}


def parse_training_summary(log_text: str) -> dict[str, float | int] | None:
    match = training_time_re.search(log_text)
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


training_summaries = {name: parse_training_summary(log_text) for name, log_text in logs.items()}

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
for a, b in combinations(RUN_NAMES, 2):
    step_diffs = [abs(x - y) for x, y in zip(step_losses[a], step_losses[b])]
    epoch_diffs = [abs(x - y) for x, y in zip(epoch_losses[a], epoch_losses[b])]
    print(
        f"{a} vs {b}: "
        f"max_step_abs_diff={max(step_diffs):.8f}, "
        f"mismatches_gt_1e-6={sum(d > 1e-6 for d in step_diffs)}, "
        f"mismatches_gt_1e-5={sum(d > 1e-5 for d in step_diffs)}, "
        f"max_epoch_abs_diff={max(epoch_diffs):.8f}"
    )
print("epoch_means =", epoch_losses["dp"])
print("first_5_step_losses =", step_losses["dp"][:5])
print("last_5_step_losses =", step_losses["dp"][-5:])