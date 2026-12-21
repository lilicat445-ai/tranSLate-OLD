from datasets import load_dataset
print("Loading dataset...")
dataset = load_dataset("Kibalama/wlasl-upper-arm-pose-landmarks")
target_words = ["hello", "thank you", "yes", "no", "please"]
def keep_target_words(example):
    return example['label'].lower() in target_words
filtered_dataset = dataset.filter(keep_target_words)
print("Filtering complete!")
print(filtered_dataset)
print(dataset['train'].column_names)