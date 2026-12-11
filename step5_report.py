import csv
import matplotlib.pyplot as plt

with open("results.csv", newline="") as file:
    rows = list(csv.DictReader(file))

# Print a readable results table
print("\n=== EXPERIMENT RESULTS ===")
print(
    f"{'Mode':<8} {'Batch':>6} {'Avg epoch (s)':>14} "
    f"{'Total (s)':>10} {'Accuracy (%)':>13} {'Peak memory (MB)':>18}"
)
print("-" * 75)

for row in rows:
    print(
        f"{row['mode']:<8} "
        f"{int(row['batch_size']):>6} "
        f"{float(row['avg_epoch_s']):>14.2f} "
        f"{float(row['total_s']):>10.2f} "
        f"{float(row['final_acc']):>13.2f} "
        f"{int(row['peak_mem_mb']):>18}"
    )

# Chart 1: FP32 baseline vs standalone AMP run at batch size 128
baseline = rows[0]
amp_baseline = rows[1]

labels = ["FP32", "AMP"]
times = [float(baseline["total_s"]), float(amp_baseline["total_s"])]
accuracies = [float(baseline["final_acc"]), float(amp_baseline["final_acc"])]

fig, axes = plt.subplots(1, 2, figsize=(10, 4))

axes[0].bar(labels, times)
axes[0].set_title("Total Training Time")
axes[0].set_ylabel("Seconds")

axes[1].bar(labels, accuracies)
axes[1].set_title("Final Test Accuracy")
axes[1].set_ylabel("Accuracy (%)")

fig.suptitle("FP32 vs AMP — Batch Size 128")
fig.tight_layout()
fig.savefig("fp32_vs_amp.png", dpi=150)
plt.close(fig)

# Chart 2: AMP batch-size sweep
sweep = rows[2:]
batch_sizes = [int(row["batch_size"]) for row in sweep]
sweep_times = [float(row["total_s"]) for row in sweep]
sweep_acc = [float(row["final_acc"]) for row in sweep]

fig, axes = plt.subplots(1, 2, figsize=(10, 4))

axes[0].plot(batch_sizes, sweep_times, marker="o")
axes[0].set_title("AMP: Total Training Time")
axes[0].set_xlabel("Batch Size")
axes[0].set_ylabel("Seconds")
axes[0].set_xticks(batch_sizes)

axes[1].plot(batch_sizes, sweep_acc, marker="o")
axes[1].set_title("AMP: Final Test Accuracy")
axes[1].set_xlabel("Batch Size")
axes[1].set_ylabel("Accuracy (%)")
axes[1].set_xticks(batch_sizes)

fig.tight_layout()
fig.savefig("amp_batch_sweep.png", dpi=150)
plt.close(fig)

print("\nSaved charts:")
print("  fp32_vs_amp.png")
print("  amp_batch_sweep.png")