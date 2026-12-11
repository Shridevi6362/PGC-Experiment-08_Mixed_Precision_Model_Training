from lab_common import run_experiment, save_result

# Run standard FP32 training
result = run_experiment(
    use_amp=False,
    batch_size=128
)

print("\nFP32 Results:")
print(result)

# Save the results to CSV
save_result(result)