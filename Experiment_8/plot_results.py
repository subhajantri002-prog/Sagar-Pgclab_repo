import csv
import matplotlib.pyplot as plt

# Read experiment results
results = []

with open("results.csv", "r") as file:
    reader = csv.DictReader(file)

    for row in reader:
        results.append(row)


# Separate FP32 and AMP results
fp32 = [
    row for row in results
    if row["Precision"] == "FP32"
]

amp = [
    row for row in results
    if row["Precision"] == "AMP"
]


# Extract values
batch_sizes = [
    int(row["Batch Size"]) for row in fp32
]

fp32_time = [
    float(row["Training Time (s)"]) for row in fp32
]

amp_time = [
    float(row["Training Time (s)"]) for row in amp
]

fp32_accuracy = [
    float(row["Accuracy (%)"]) for row in fp32
]

amp_accuracy = [
    float(row["Accuracy (%)"]) for row in amp
]

fp32_memory = [
    float(row["Peak Memory (MB)"]) for row in fp32
]

amp_memory = [
    float(row["Peak Memory (MB)"]) for row in amp
]# Create comparison figure
plt.figure(figsize=(15, 5))


# Training time comparison
plt.subplot(1, 3, 1)

plt.plot(batch_sizes, fp32_time, marker="o", label="FP32")
plt.plot(batch_sizes, amp_time, marker="s", label="AMP")

plt.xlabel("Batch Size")
plt.ylabel("Training Time (seconds)")
plt.title("Training Time Comparison")
plt.legend()
plt.grid(True)


# Accuracy comparison
plt.subplot(1, 3, 2)

plt.plot(batch_sizes, fp32_accuracy, marker="o", label="FP32")
plt.plot(batch_sizes, amp_accuracy, marker="s", label="AMP")

plt.xlabel("Batch Size")
plt.ylabel("Test Accuracy (%)")
plt.title("Accuracy Comparison")
plt.legend()
plt.grid(True)


# GPU memory comparison
plt.subplot(1, 3, 3)

plt.plot(batch_sizes, fp32_memory, marker="o", label="FP32")
plt.plot(batch_sizes, amp_memory, marker="s", label="AMP")

plt.xlabel("Batch Size")
plt.ylabel("Peak GPU Memory (MB)")
plt.title("GPU Memory Comparison")
plt.legend()
plt.grid(True)


# Save graph
plt.tight_layout()
plt.savefig("comparison.png", dpi=300)

print("Comparison graph saved as comparison.png")

plt.show()