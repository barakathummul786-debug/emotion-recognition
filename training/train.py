import os
import numpy as np
from tensorflow.keras.callbacks import EarlyStopping, ModelCheckpoint, ReduceLROnPlateau, TensorBoard
from sklearn.model_selection import train_test_split
from models.architecture import build_hybrid_model
import datetime

def get_callbacks(model_path="saved_models/best_model.h5"):
    os.makedirs(os.path.dirname(model_path), exist_ok=True)
    
    early_stop = EarlyStopping(monitor='val_loss', patience=15, restore_best_weights=True, verbose=1)
    checkpoint = ModelCheckpoint(model_path, monitor='val_accuracy', save_best_only=True, verbose=1)
    reduce_lr = ReduceLROnPlateau(monitor='val_loss', factor=0.2, patience=5, min_lr=0.00001, verbose=1)
    
    log_dir = "logs/fit/" + datetime.datetime.now().strftime("%Y%m%d-%H%M%S")
    tensorboard_callback = TensorBoard(log_dir=log_dir, histogram_freq=1)
    
    return [early_stop, checkpoint, reduce_lr, tensorboard_callback]

def train_model(X, y, epochs=100, batch_size=32):
    """
    Train the model using X (features) and y (one-hot encoded labels).
    """
    # X shape should be (num_samples, num_features, 1) for Conv1D
    if len(X.shape) == 2:
        X = np.expand_dims(X, axis=-1)
        
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)
    
    # Validation split
    X_train, X_val, y_train, y_val = train_test_split(X_train, y_train, test_size=0.1, random_state=42, stratify=y_train)
    
    num_classes = y.shape[1]
    input_shape = (X.shape[1], 1)
    
    model = build_hybrid_model(input_shape=input_shape, num_classes=num_classes)
    
    callbacks = get_callbacks()
    
    history = model.fit(
        X_train, y_train,
        validation_data=(X_val, y_val),
        epochs=epochs,
        batch_size=batch_size,
        callbacks=callbacks
    )
    
    # Evaluate
    test_loss, test_acc = model.evaluate(X_test, y_test)
    print(f"Test Accuracy: {test_acc:.4f}")
    
    # Save final model
    model.save("saved_models/final_model.h5")
    
    return history

if __name__ == "__main__":
    print("Run data prep first to generate X.npy and y.npy, then update this script to load them.")
    # Example placeholder:
    # X = np.load('dataset/X.npy')
    # y = np.load('dataset/y.npy')
    # train_model(X, y)
