import pathlib
import re
from itertools import combinations


RUN_NAMES = ("dp", "fsdp", "tp", "fsdp_tp")


base = pathlib.Path("/tmp/dist_training_eq")
logs = {name: (base / f"{name}.log").read_text() for name in RUN_NAMES}
step_re = re.compile(r"step=\d+ loss=([0-9.]+)")
epoch_re = re.compile(r"epoch=\d+ mean_loss=([0-9.]+)")
step_losses = {k: [float(x) for x in step_re.findall(v)] for k, v in logs.items()}
epoch_losses = {k: [float(x) for x in epoch_re.findall(v)] for k, v in logs.items()}
for name in RUN_NAMES:
    print(f"{name}: steps={len(step_losses[name])}, epochs={len(epoch_losses[name])}")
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