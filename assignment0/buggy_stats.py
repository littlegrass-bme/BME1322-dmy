import numpy as np

values = [10, 12, 15, 18, 20]

mean_value = np.mean(values)
std_value = np.std(values)

print("Mean:", mean_value)
print("Standard deviation:", std_value)

normalized = values - mean_value
print("Normalized:", normalized)
