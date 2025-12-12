import tensorflow as tf
from preprocess import load_and_preprocess_data

def build_model(input_shape):
    model = tf.keras.Sequential([
        tf.keras.layers.Dense(128, activation='relu', input_shape=(input_shape,)),
        tf.keras.layers.Dense(64, activation='relu'),
        tf.keras.layers.Dense(3, activation='softmax')  # Change output units to match # of classes
    ])
    model.compile(optimizer='adam', loss='sparse_categorical_crossentropy', metrics=['accuracy'])
    return model

if __name__ == "__main__":
    # Load and preprocess data
    X_train, X_test, y_train, y_test = load_and_preprocess_data('your_dataset.csv')
    
    # Build model with correct input feature size
    model = build_model(X_train.shape[1])
    
    # Train model
    model.fit(X_train, y_train, epochs=30, batch_size=32, validation_data=(X_test, y_test))
    
    # Save trained model to .h5 file
    model.save('thyroid_model.h5')
    print("Model training complete and saved to 'thyroid_model.h5'")
