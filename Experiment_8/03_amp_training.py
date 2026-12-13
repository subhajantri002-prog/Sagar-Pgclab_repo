import torch
from lab_common import get_data, SimpleCNN, train_model, DEVICE

# Experiment configuration
BATCH_SIZE = 128
EPOCHS = 5
LEARNING_RATE = 0.001

print("=" * 50)
print("AMP TRAINING")
print("=" * 50)

print("GPU:", torch.cuda.get_device_name(0))
print("Precision: AMP (FP16)")
print("Batch size:", BATCH_SIZE)
print("Epochs:", EPOCHS)

# Load CIFAR-10 dataset
train_loader, test_loader = get_data(BATCH_SIZE)

print("Training samples:", len(train_loader.dataset))
print("Testing samples:", len(test_loader.dataset))# Initialize CNN model
model = SimpleCNN().to(DEVICE)

# Reset GPU memory statistics
torch.cuda.reset_peak_memory_stats()

# Train using Automatic Mixed Precision
training_time, accuracy = train_model(
    model,
    train_loader,
    test_loader,
    epochs=EPOCHS,
    learning_rate=LEARNING_RATE,
    use_amp=True
)

# Synchronize GPU
torch.cuda.synchronize()

# Collect peak GPU memory
peak_memory = torch.cuda.max_memory_allocated() / (1024 ** 2)

print("\n" + "=" * 50)
print("AMP TRAINING RESULTS")
print("=" * 50)

print(f"Training time: {training_time:.2f} seconds")
print(f"Test accuracy: {accuracy:.2f}%")
print(f"Peak GPU memory: {peak_memory:.2f} MB")