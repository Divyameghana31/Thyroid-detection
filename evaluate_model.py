import tensorflow as tf
from preprocess import load_and_preprocess_data
from sklearn.metrics import confusion_matrix, classification_report, accuracy_score
import matplotlib.pyplot as plt
import seaborn as sns
import numpy as np

if __name__ == "__main__":
    # Load and preprocess data
    X_train, X_test, y_train, y_test = load_and_preprocess_data('your_dataset.csv')
    
    # Load the trained model
    model = tf.keras.models.load_model('thyroid_model.h5')
    
    # Predict probabilities and convert to class labels
    y_pred_prob = model.predict(X_test)
    y_pred = y_pred_prob.argmax(axis=1)
    
    # Print confusion matrix
    cm = confusion_matrix(y_test, y_pred)
    print("Confusion Matrix:\n", cm)
    
    # Print classification report (Precision, Recall, F1-score)
    print("\nClassification Report:\n", classification_report(y_test, y_pred))
    
    # Print accuracy score
    print("\nAccuracy Score:", accuracy_score(y_test, y_pred))
    
    # Plot confusion matrix heatmap
    plt.figure(figsize=(6,5))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues',
                xticklabels=['No Thyroid', 'Hyperthyroid', 'Hypothyroid'],
                yticklabels=['No Thyroid', 'Hyperthyroid', 'Hypothyroid'])
    plt.xlabel('Predicted Label')
    plt.ylabel('True Label')
    plt.title('Confusion Matrix Heatmap')
    plt.show()
    
    # ---- Prediction demonstration section ----
    class_labels = {0: "No Thyroid Disease", 1: "Hyperthyroid", 2: "Hypothyroid"}

    # Pick a few sample test instances (first three for example)
    sample_data = X_test[:3]
    sample_true = y_test[:3]
    
    # Predict on sample data
    sample_pred_prob = model.predict(sample_data)
    sample_pred_class = sample_pred_prob.argmax(axis=1)
    
    print("\nSample Predictions Demo:")
    for i in range(len(sample_data)):
        print(f"Sample {i+1}: True = {class_labels[sample_true.iloc[i] if hasattr(sample_true, 'iloc') else sample_true[i]]}, Predicted = {class_labels[sample_pred_class[i]]}")
