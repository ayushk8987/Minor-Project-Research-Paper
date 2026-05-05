import os
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
import tensorflow as tf
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Dense, Dropout
from tensorflow.keras.optimizers import Adam
from sklearn.metrics import confusion_matrix, roc_curve, auc

np.random.seed(42)
tf.random.set_seed(42)

def generate_synthetic_data(num_samples=10000):
    data = {
        'Flow Duration': np.random.exponential(scale=1000, size=num_samples),
        'Total Fwd Packets': np.random.poisson(lam=5, size=num_samples),
        'Average Packet Size': np.random.normal(loc=150, scale=30, size=num_samples),
        'Fwd Packet Length Max': np.random.normal(loc=100, scale=20, size=num_samples),
        'Bwd Packet Length Max': np.random.normal(loc=150, scale=30, size=num_samples),
        'Flow Bytes/s': np.random.uniform(low=1000, high=50000, size=num_samples),
        'Flow Packets/s': np.random.uniform(low=10, high=1000, size=num_samples),
    }
    df = pd.DataFrame(data)
    is_attack = ((df['Total Fwd Packets'] > 6) & (df['Flow Bytes/s'] > 25000)) | (df['Flow Duration'] > 2000)
    noise = np.random.rand(num_samples) > 0.8
    is_attack = is_attack ^ noise
    df['Target'] = np.where(is_attack, 1, 0)
    return df

df = generate_synthetic_data()
X = df.drop('Target', axis=1)
y = df['Target']

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.20, random_state=42, stratify=y)
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

dnn_model = Sequential()
dnn_model.add(Dense(128, input_dim=X_train_scaled.shape[1], activation='relu'))
dnn_model.add(Dense(64, activation='relu'))
dnn_model.add(Dropout(0.3))
dnn_model.add(Dense(1, activation='sigmoid'))
dnn_model.compile(optimizer=Adam(learning_rate=0.001), loss='binary_crossentropy', metrics=['accuracy'])

history = dnn_model.fit(X_train_scaled, y_train, validation_data=(X_test_scaled, y_test), epochs=20, batch_size=32, verbose=0)

# 1. Plot Accuracy & Loss
fig, ax = plt.subplots(1, 2, figsize=(12, 4))
ax[0].plot(history.history['accuracy'], label='Train Accuracy', lw=2)
ax[0].plot(history.history['val_accuracy'], label='Validation Accuracy', lw=2)
ax[0].set_title('Model Accuracy')
ax[0].set_xlabel('Epochs')
ax[0].set_ylabel('Accuracy')
ax[0].legend()
ax[0].grid(True)

ax[1].plot(history.history['loss'], label='Train Loss', lw=2)
ax[1].plot(history.history['val_loss'], label='Validation Loss', lw=2)
ax[1].set_title('Model Loss (Binary Crossentropy)')
ax[1].set_xlabel('Epochs')
ax[1].set_ylabel('Loss')
ax[1].legend()
ax[1].grid(True)

plt.tight_layout()
plt.savefig('training_metrics.png', dpi=300)
plt.close()

# 2. Confusion Matrix
y_pred_prob = dnn_model.predict(X_test_scaled)
y_pred_dnn = (y_pred_prob > 0.5).astype("int32")
cm = confusion_matrix(y_test, y_pred_dnn)

plt.figure(figsize=(6, 5))
sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', xticklabels=['Normal', 'Attack'], yticklabels=['Normal', 'Attack'])
plt.ylabel('Actual Label')
plt.xlabel('Predicted Label')
plt.title('DNN Confusion Matrix')
plt.tight_layout()
plt.savefig('confusion_matrix.png', dpi=300)
plt.close()

# 3. ROC Curve
fpr, tpr, thresholds = roc_curve(y_test, y_pred_prob)
roc_auc = auc(fpr, tpr)
plt.figure(figsize=(6, 5))
plt.plot(fpr, tpr, color='darkorange', lw=2, label=f'ROC curve (area = {roc_auc:.2f})')
plt.plot([0, 1], [0, 1], color='navy', lw=2, linestyle='--')
plt.xlim([0.0, 1.0])
plt.ylim([0.0, 1.05])
plt.xlabel('False Positive Rate')
plt.ylabel('True Positive Rate')
plt.title('Receiver Operating Characteristic (ROC)')
plt.legend(loc="lower right")
plt.tight_layout()
plt.savefig('roc_curve.png', dpi=300)
plt.close()

