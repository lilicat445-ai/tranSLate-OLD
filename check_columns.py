from datasets import load_dataset
print("Loading dataset...")
dataset = load_dataset("Kibalama/wlasl-upper-arm-pose-landmarks")
print("\n--- DATASET STRUCTURE ---")
print(dataset)
print("\n--- COLUMN NAMES IN TRAIN SPLIT ---")
print(dataset['train'].column_names)