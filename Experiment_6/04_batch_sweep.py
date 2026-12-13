import torch
import csv
import gc

from lab_common import get_data, SimpleCNN, train_model, DEVICE


# Experiment configuration
BATCH_SIZES = [32, 64, 128, 256]
EPOCHS = 5
LEARNING_RATE = 0.001

results = []

print("=" * 60)
print("BATCH SIZE PERFORMANCE EXPERIMENT")
print("=" * 60)

print("GPU:", torch.cuda.get_device_name(0))
print("Batch sizes:", BATCH_SIZES)
print("Epochs:", EPOCHS)
print("Precisions: FP32 and AMP")


# Run experiments for each batch size
for batch_size in BATCH_SIZES:

    train_loader, test_loader = get_data(batch_size)

    for use_amp in [False, True]:

        precision = "AMP" if use_amp else "FP32"

        print("\n" + "-" * 50)
        print("Batch size:", batch_size)
        print("Precision:", precision)
        print("-" * 50)

        model = SimpleCNN().to(DEVICE)

        gc.collect()
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()        # Train model
        training_time, accuracy = train_model(
            model,
            train_loader,
            test_loader,
            epochs=EPOCHS,
            learning_rate=LEARNING_RATE,
            use_amp=use_amp
        )

        torch.cuda.synchronize()

        # Collect GPU memory usage
        peak_memory = (
            torch.cuda.max_memory_allocated() / (1024 ** 2)
        )

        print("Training time:", round(training_time, 2), "seconds")
        print("Test accuracy:", round(accuracy, 2), "%")
        print("Peak GPU memory:", round(peak_memory, 2), "MB")

        # Store results
        results.append({
            "Batch Size": batch_size,
            "Precision": precision,
            "Training Time (s)": round(training_time, 2),
            "Accuracy (%)": round(accuracy, 2),
            "Peak Memory (MB)": round(peak_memory, 2)
        })

        # Release GPU resources
        del model
        gc.collect()
        torch.cuda.empty_cache()


# Save results to CSV
with open("results.csv", "w", newline="") as file:

    writer = csv.DictWriter(
        file,
        fieldnames=[
            "Batch Size",
            "Precision",
            "Training Time (s)",
            "Accuracy (%)",
            "Peak Memory (MB)"
        ]
    )

    writer.writeheader()
    writer.writerows(results)


print("\n" + "=" * 60)
print("BATCH SIZE EXPERIMENT COMPLETED")
print("=" * 60)

print("Results saved to results.csv")