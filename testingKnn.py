import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.neighbors import KNeighborsClassifier
from sklearn.preprocessing import LabelEncoder

# Step 1: Training set (20 random points)
np.random.seed(42)
num_train = 40
x_train = np.random.rand(num_train) * 10
y_train = np.random.rand(num_train) * 10
labels_train = np.where(y_train > x_train, 'class1', 'class0')
train_df = pd.DataFrame({'x': x_train, 'y': y_train, 'label': labels_train})

# Encode labels for KNN
le = LabelEncoder()
y_train_encoded = le.fit_transform(train_df['label'])
X_train = train_df[['x','y']].values

# Step 2: Test set (grid of 0-10, increment 0.1)
x_test = np.arange(0, 10.1, 0.1)
y_test = np.arange(0, 10.1, 0.1)
xx, yy = np.meshgrid(x_test, y_test)
X_test = np.c_[xx.ravel(), yy.ravel()]

# Colors for the classes
colors = ['red', 'blue']

# Step 3: Loop over K values
for k in range(1, 11):  # K = 3 to 10
    knn = KNeighborsClassifier(n_neighbors=k)
    knn.fit(X_train, y_train_encoded)
    preds = knn.predict(X_test)
    
    plt.figure(figsize=(8,6))
    
    # Plot predicted classes
    for i, cls in enumerate(le.classes_):
        mask = preds == i
        plt.scatter(X_test[mask,0], X_test[mask,1], color=colors[i], s=10, label=cls)
    
    # Plot training points
    plt.scatter(X_train[:,0], X_train[:,1], color='black', s=100, marker='x', label='Train points')
    
    plt.xlabel('x')
    plt.ylabel('y')
    plt.title(f'KNN Classification with k={k}')
    plt.legend()
    plt.grid(True)
    plt.show()
