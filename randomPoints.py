import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

# Set seed for reproducibility
np.random.seed(42)

# Generate 20 random points
num_points = 40
x = np.random.rand(num_points) * 10
y = np.random.rand(num_points) * 10

# Labeling function
labels = np.where(y > x, 'class1', 'class0')

# Create DataFrame
df = pd.DataFrame({'x': x, 'y': y, 'label': labels})

# Plot
plt.figure(figsize=(8,6))
colors = {'class0':'red', 'class1':'blue'}

for label in df['label'].unique():
    subset = df[df['label'] == label]
    plt.scatter(subset['x'], subset['y'], c=colors[label], label=label, s=100)

plt.xlabel('x')
plt.ylabel('y')
plt.title('Random Points with Labels')
plt.legend()
plt.grid(True)
plt.show()
