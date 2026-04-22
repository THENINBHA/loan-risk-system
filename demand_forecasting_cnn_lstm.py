"""
Demand Forecasting with CNN + LSTM Deep Learning Model
Optional: Advanced architecture combining Convolutional and Recurrent layers
"""

import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score
import tensorflow as tf
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Conv1D, MaxPooling1D, LSTM, Dense
import warnings
warnings.filterwarnings('ignore')

# ============================================================================
# ORIGINAL PREPROCESSING STEPS (UNCHANGED)
# ============================================================================

# 1. Data Loading
def load_data(filepath='demand_data.csv'):
    """Load demand forecasting dataset"""
    df = pd.read_csv(filepath)
    return df

# 2. Data Cleaning (UNCHANGED)
def clean_data(df):
    """Remove duplicates and handle missing values"""
    df = df.drop_duplicates()
    df = df.fillna(df.mean(numeric_only=True))
    return df

# 3. Feature Engineering (UNCHANGED)
def encode_categorical(df, categorical_cols):
    """Encode categorical variables"""
    le = LabelEncoder()
    for col in categorical_cols:
        if col in df.columns:
            df[col] = le.fit_transform(df[col])
    return df

# 4. Data Scaling (UNCHANGED)
def scale_features(X):
    """Standardize features using StandardScaler"""
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)
    return X_scaled, scaler

# ============================================================================
# NEW: SEQUENCE CREATION FOR TIME-SERIES (UNCHANGED FROM LSTM VERSION)
# ============================================================================

def create_sequences(X, y, time_steps=7):
    """
    Convert input data into sequences for time-series modeling.
    
    Args:
        X: Feature matrix (numpy array or pandas DataFrame)
        y: Target variable (numpy array or pandas Series)
        time_steps: Number of timesteps for each sequence (default=7)
    
    Returns:
        X_seq: Sequences of features with shape (samples, time_steps, features)
        y_seq: Corresponding target values
    """
    X_seq, y_seq = [], []
    
    for i in range(len(X) - time_steps):
        X_seq.append(X[i:i + time_steps])
        y_seq.append(y[i + time_steps])
    
    return np.array(X_seq), np.array(y_seq)

# ============================================================================
# MAIN PROCESSING PIPELINE
# ============================================================================

def prepare_data(filepath='demand_data.csv', categorical_cols=None, test_size=0.2):
    """
    Prepare data for deep learning model training
    
    Args:
        filepath: Path to CSV file
        categorical_cols: List of categorical column names
        test_size: Proportion of data for testing
    
    Returns:
        X_train_seq, X_test_seq: Sequence data for training and testing
        y_train, y_test: Target values for training and testing
        scaler: Fitted scaler object for inverse transformation
    """
    
    # Load and clean data (UNCHANGED)
    df = load_data(filepath)
    df = clean_data(df)
    
    # Encode categorical variables if provided (UNCHANGED)
    if categorical_cols:
        df = encode_categorical(df, categorical_cols)
    
    # Separate features and target (UNCHANGED)
    X = df.iloc[:, :-1].values
    y = df.iloc[:, -1].values
    
    # Scale features (UNCHANGED)
    X_scaled, scaler = scale_features(X)
    
    # Train-test split with shuffle=False for time-series (UNCHANGED)
    X_train, X_test, y_train, y_test = train_test_split(
        X_scaled, y, 
        test_size=test_size, 
        shuffle=False
    )
    
    # Create sequences for time-series modeling (UNCHANGED)
    time_steps = 7
    X_train_seq, y_train_seq = create_sequences(X_train, y_train, time_steps)
    X_test_seq, y_test_seq = create_sequences(X_test, y_test, time_steps)
    
    return X_train_seq, X_test_seq, y_train_seq, y_test_seq, scaler

# ============================================================================
# DEEP LEARNING MODEL: CNN + LSTM (OPTIONAL IMPROVEMENT)
# ============================================================================

def build_cnn_lstm_model(X_train_seq):
    """
    Build CNN + LSTM deep learning model for advanced time-series forecasting.
    
    Architecture:
    - Conv1D: Extracts local temporal features
    - MaxPooling1D: Reduces dimensionality
    - LSTM: Captures long-term dependencies
    - Dense: Regression output
    
    Args:
        X_train_seq: Training sequences to infer input shape
    
    Returns:
        model: Compiled Keras Sequential model
    """
    
    # Automatically infer input_shape from X_train
    input_shape = (X_train_seq.shape[1], X_train_seq.shape[2])
    
    # MODIFIED: Create Sequential model with CNN + LSTM architecture
    model = Sequential([
        # Convolutional layer: Extract local temporal patterns
        Conv1D(
            filters=32,           # Number of filters
            kernel_size=3,        # Kernel size for convolution
            activation='relu',
            input_shape=input_shape,
            padding='same'
        ),
        
        # Max pooling: Reduce dimensionality while preserving important features
        MaxPooling1D(pool_size=2),
        
        # LSTM layer: Capture temporal dependencies
        LSTM(64, activation='relu'),
        
        # Output layer: Regression prediction
        Dense(1)
    ])
    
    # Compile with specified parameters
    model.compile(
        optimizer='adam',
        loss='mse',
        metrics=['mae']
    )
    
    return model

# ============================================================================
# MODEL TRAINING
# ============================================================================

def train_model(model, X_train_seq, y_train_seq, epochs=20, batch_size=32, validation_split=0.1):
    """
    Train the CNN + LSTM model.
    
    Args:
        model: Compiled Keras model
        X_train_seq: Training sequences
        y_train_seq: Training targets
        epochs: Number of training epochs
        batch_size: Batch size for training
        validation_split: Validation split ratio
    
    Returns:
        history: Training history object
    """
    
    history = model.fit(
        X_train_seq, y_train_seq,
        epochs=epochs,
        batch_size=batch_size,
        validation_split=validation_split,
        verbose=1
    )
    
    return history

# ============================================================================
# MODEL EVALUATION (UNCHANGED LOGIC)
# ============================================================================

def evaluate_model(model, X_test_seq, y_test_seq, X_train_seq=None, y_train_seq=None):
    """
    Evaluate model performance on test data.
    Keep evaluation logic unchanged.
    
    Args:
        model: Trained Keras model
        X_test_seq: Test sequences
        y_test_seq: Test targets
        X_train_seq: Training sequences (optional, for training metrics)
        y_train_seq: Training targets (optional, for training metrics)
    
    Returns:
        results: Dictionary with evaluation metrics
        y_pred: Predictions on test data
    """
    
    # Generate predictions as y_pred
    y_pred = model.predict(X_test_seq)
    
    # Calculate evaluation metrics (UNCHANGED LOGIC)
    mse = mean_squared_error(y_test_seq, y_pred)
    mae = mean_absolute_error(y_test_seq, y_pred)
    rmse = np.sqrt(mse)
    r2 = r2_score(y_test_seq, y_pred)
    
    results = {
        'MSE': mse,
        'RMSE': rmse,
        'MAE': mae,
        'R2_Score': r2
    }
    
    # Optional: Training metrics
    if X_train_seq is not None and y_train_seq is not None:
        y_train_pred = model.predict(X_train_seq)
        train_mse = mean_squared_error(y_train_seq, y_train_pred)
        train_rmse = np.sqrt(train_mse)
        results['Train_RMSE'] = train_rmse
    
    return results, y_pred

# ============================================================================
# MAIN EXECUTION
# ============================================================================

def main():
    """
    Main pipeline for demand forecasting using CNN + LSTM.
    """
    
    print("=" * 70)
    print("DEMAND FORECASTING WITH CNN + LSTM DEEP LEARNING MODEL")
    print("(Optional: Advanced Architecture)")
    print("=" * 70)
    
    # Step 1: Prepare data
    print("\n[1] Preparing data with sequence conversion...")
    try:
        X_train_seq, X_test_seq, y_train_seq, y_test_seq, scaler = prepare_data(
            filepath='demand_data.csv',
            categorical_cols=['product_category', 'region'],
            test_size=0.2
        )
        print(f"✓ Data prepared successfully")
        print(f"  - Training sequences shape: {X_train_seq.shape}")
        print(f"  - Test sequences shape: {X_test_seq.shape}")
    except FileNotFoundError:
        print(f"✗ Error: demand_data.csv not found. Using synthetic data for demo...")
        np.random.seed(42)
        n_samples = 200
        n_features = 5
        X_train_seq = np.random.randn(n_samples - 30, 7, n_features)
        X_test_seq = np.random.randn(30, 7, n_features)
        y_train_seq = np.random.randn(n_samples - 30)
        y_test_seq = np.random.randn(30)
        scaler = StandardScaler()
        print(f"✓ Synthetic data created for demonstration")
        print(f"  - Training sequences shape: {X_train_seq.shape}")
        print(f"  - Test sequences shape: {X_test_seq.shape}")
    
    # Step 2: Build CNN + LSTM model
    print("\n[2] Building CNN + LSTM model...")
    model = build_cnn_lstm_model(X_train_seq)
    print("✓ Model architecture:")
    model.summary()
    
    # Step 3: Train model
    print("\n[3] Training CNN + LSTM model...")
    history = train_model(model, X_train_seq, y_train_seq, epochs=20, batch_size=32)
    print("✓ Model training completed")
    
    # Step 4: Evaluate model
    print("\n[4] Evaluating model performance...")
    results, y_pred = evaluate_model(model, X_test_seq, y_test_seq, X_train_seq, y_train_seq)
    print("✓ Model evaluation completed")
    print("\n" + "-" * 70)
    print("MODEL PERFORMANCE METRICS:")
    print("-" * 70)
    for metric, value in results.items():
        print(f"{metric:.<20} {value:.6f}")
    print("-" * 70)
    
    # Step 5: Save model
    print("\n[5] Saving model...")
    model.save('demand_forecasting_cnn_lstm_model.h5')
    print("✓ Model saved as 'demand_forecasting_cnn_lstm_model.h5'")
    
    return model, results, y_pred

if __name__ == "__main__":
    model, results, y_pred = main()
