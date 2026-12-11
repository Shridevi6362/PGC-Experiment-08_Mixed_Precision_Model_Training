from lab_common import run_experiment, save_result

for batch_size in [32, 64, 128, 256]:
    result = run_experiment(use_amp=True, batch_size=batch_size)

    print(f"\nAMP batch size {batch_size}:")
    print(result)

    save_result(result)