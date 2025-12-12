import tensorflow as tf
import numpy as np
from preprocess import load_and_preprocess_data

# Update this mapping based on your dataset classes!
class_labels = {0: "No Thyroid Disease", 1: "Hyperthyroid", 2: "Hypothyroid"}

def preprocess_single(sample):
    # Load dataset to get scalers (assumes preprocess.py uses StandardScaler and LabelEncoder internally)
    X_train, X_test, y_train, y_test = load_and_preprocess_data('your_dataset.csv')
    # Fit scaler on all known data (for demo, ideally use the scaler fitted on training)
    from sklearn.preprocessing import StandardScaler
    scaler = StandardScaler()
    scaler.fit(np.vstack([X_train, X_test]))
    # Transform input
    sample_scaled = scaler.transform(np.array(sample).reshape(1, -1))
    return sample_scaled

if __name__ == "__main__":
    # Example patient, in same order as your features (WITHOUT 'target')
    # e.g. [age, sex, on_thyroxine, ..., TBG, referral_source]
    # Use encoded values if sex or referral_source are categorical!
    sample_patient = [35, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 1.2, 2.5, 115, 1.1, 105, 30.5, 0]

    # Preprocess input
    processed_sample = preprocess_single(sample_patient)

    # Load model
    model = tf.keras.models.load_model('thyroid_model.h5')

    # Predict
    pred_probs = model.predict(processed_sample)
    pred_class = int(pred_probs.argmax(axis=1)[0])

    print(f"Prediction: {class_labels[pred_class]}")
