import tensorflow as tf
import numpy as np
from sklearn.preprocessing import StandardScaler
from preprocess import load_and_preprocess_data

# Map class label to description
class_labels = {0: "No Thyroid Disease", 1: "Hyperthyroid", 2: "Hypothyroid"}

# Load dataset to get scaler (assuming your preprocess.py also fits scaler)
X_train, X_test, y_train, y_test = load_and_preprocess_data('your_dataset.csv')

# Fit scaler on all data (or better: load the scaler used during training)
scaler = StandardScaler()
scaler.fit(np.vstack([X_train, X_test]))

# Collect user input for each feature
print("Enter your feature values:")

# MANUALLY input features in the order they appear in your dataset
sample = []
sample.append(float(input("Age: ")))
sample.append(int(input("Sex (0=female, 1=male): ")))
sample.append(int(input("On Thyroxine (0/1): ")))
sample.append(int(input("Query on Thyroxine (0/1): ")))
sample.append(int(input("On Anti-Thyroid Medications (0/1): ")))
sample.append(int(input("Sick (0/1): ")))
sample.append(int(input("Query Hypothyroid (0/1): ")))
sample.append(int(input("Query Hyperthyroid (0/1): ")))
sample.append(int(input("Pregnant (0/1): ")))
sample.append(int(input("Thyroid Surgery (0/1): ")))
sample.append(int(input("Query Thyroid Antibodies (0/1): ")))
sample.append(int(input("Goitre (0/1): ")))
sample.append(int(input("Tumor (0/1): ")))
sample.append(int(input("Hypopituitary (0/1): ")))
sample.append(int(input("Psychiatric Treatment (0/1): ")))
sample.append(float(input("TSH value: ")))
sample.append(float(input("T3 value: ")))
sample.append(float(input("TT4 value: ")))
sample.append(float(input("T4U value: ")))
sample.append(float(input("FTI value: ")))
sample.append(float(input("TBG value: ")))
sample.append(int(input("Referral Source (0/1): ")))

# Convert to numpy array and preprocess
sample_np = np.array(sample).reshape(1, -1)
sample_scaled = scaler.transform(sample_np)

# Load the trained model
model = tf.keras.models.load_model('thyroid_model.h5')

# Predict
pred_probs = model.predict(sample_scaled)
pred_class = int(pred_probs.argmax(axis=1)[0])

# Output prediction
print(f"\nYour prediction: {class_labels[pred_class]}")
