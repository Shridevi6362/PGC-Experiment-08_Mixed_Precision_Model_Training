from lab_common import run_experiment, save_result

result = run_experiment(use_amp=True, batch_size=128)

print("\nAMP Results:")
print(result)

save_result(result)