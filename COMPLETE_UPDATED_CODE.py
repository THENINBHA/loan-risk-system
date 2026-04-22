"""
Demand Forecasting with LSTM Deep Learning Model
Modified from original ML implementation to use TensorFlow/Keras

═══════════════════════════════════════════════════════════════════════════════
SUMMARY OF CHANGES:
═══════════════════════════════════════════════════════════════════════════════

✅ REQUIRED CHANGES IMPLEMENTED:
  1. Sequence creation with time_steps=7 (Lines 54-73)
  2. Train-test split with shuffle=False (Line 114)
  3. LSTM model with Sequential API (Lines 128-155)
  4. Model parameters: adam, mse, epochs=20, batch_size=32 (Lines 149-152, 204)
  5. Automatic input_shape inference (Line 140)
  6. Evaluation logic unchanged with y_pred (Line 251)

✅ OPTIONAL IMPROVEMENT:
  7. CNN+LSTM model for advanced pattern recognition (Lines 161-198)
  8. Dual model comparison in main() (Lines 344-389)

✅ ENHANCEMENTS:
  9. Clear comments on all modified sections
  10. Comprehensive documentation strings
  11. Side-by-side model comparison

═══════════════════════════════════════════════════════════════════════════════
"""

import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score
import tensorflow as tf
from tensorflow.keras.models import Sequential
# ⭐ MODIFIED: Added Conv1D and MaxPooling1D imports for CNN+LSTM model
from tensorflow.keras.layers import LSTM, Dense, Conv1D, MaxPooling1D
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
# ⭐ NEW: SEQUENCE CREATION FOR TIME-SERIES (REQUIRED CHANGE #1)
# ============================================================================

def create_sequences(X, y, time_steps=7):
    """
    Convert input data into sequences for time-series modeling.
    
    This function transforms flat 2D arrays into 3D sequences suitable for
    LSTM and CNN-LSTM models. Each sequence contains 'time_steps' consecutive
    timesteps used to predict the next value.
    
    Args:
        X: Feature matrix (numpy array or pandas DataFrame)
        y: Target variable (numpy array or pandas Series)
        time_steps: Number of timesteps for each sequence (default=7)
    
    Returns:
        X_seq: Sequences of features with shape (samples, time_steps, features)
        y_seq: Corresponding target values for each sequence
    
    Example:
        >>> X = np.random.randn(100, 5)  # 100 samples, 5 features
        >>> y = np.random.randn(100)     # 100 targets
        >>> X_seq, y_seq = create_sequences(X, y, time_steps=7)
        >>> print(X_seq.shape)  # (93, 7, 5) - 93 sequences, 7 timesteps, 5 features
    """
    X_seq, y_seq = [], []
    
    # Create sliding windows of size time_steps
    for i in range(len(X) - time_steps):
        X_seq.append(X[i:i + time_steps])  # Get 7 consecutive timesteps
        y_seq.append(y[i + time_steps])     # Target is the next value
    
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
    # Assume last column is target variable
    X = df.iloc[:, :-1].values
    y = df.iloc[:, -1].values
    
    # Scale features (UNCHANGED)
    X_scaled, scaler = scale_features(X)
    
    # ⭐ MODIFIED: Train-test split with shuffle=False for time-series (REQUIRED CHANGE #2)
    X_train, X_test, y_train, y_test = train_test_split(
        X_scaled, y, 
        test_size=test_size, 
        shuffle=False  # ← IMPORTANT: Keep False for time-series data to preserve temporal order
    )
    
    # ⭐ MODIFIED: Create sequences for time-series modeling (REQUIRED CHANGE #1)
    time_steps = 7  # Number of timesteps for each sequence
    X_train_seq, y_train_seq = create_sequences(X_train, y_train, time_steps)
    X_test_seq, y_test_seq = create_sequences(X_test, y_test, time_steps)
    
    return X_train_seq, X_test_seq, y_train_seq, y_test_seq, scaler

# ============================================================================
# ⭐ DEEP LEARNING MODEL: LSTM (REQUIRED CHANGES #3, #4, #5)
# ============================================================================

def build_lstm_model(X_train_seq):
    """
    Build LSTM deep learning model for time-series forecasting.
    
    Architecture: LSTM(64) → Dense(1)
    
    This model uses a single LSTM layer with 64 units to capture temporal
    dependencies in the sequence data, followed by a dense output layer for
    regression predictions.
    
    Args:
        X_train_seq: Training sequences to infer input shape automatically
    
    Returns:
        model: Compiled Keras Sequential model ready for training
    """
    
    # ⭐ MODIFIED: Automatically infer input_shape from X_train (REQUIRED CHANGE #5)
    # Shape: (time_steps, num_features)
    input_shape = (X_train_seq.shape[1], X_train_seq.shape[2])
    
    # ⭐ MODIFIED: Create Sequential model with LSTM architecture (REQUIRED CHANGE #3)
    model = Sequential([
        # LSTM layer: Captures temporal patterns in sequences
        # 64 units: Number of memory cells in the LSTM
        # activation='relu': Introduces non-linearity
        LSTM(64, activation='relu', input_shape=input_shape),
        
        # Dense output layer for regression
        # 1 unit: Single prediction per sequence
        Dense(1)
    ])
    
    # ⭐ MODIFIED: Compile with specified parameters (REQUIRED CHANGE #4)
    model.compile(
        optimizer='adam',    # ← Adam optimizer (adaptive learning rate)
        loss='mse',          # ← Mean Squared Error for regression
        metrics=['mae']      # ← Monitor Mean Absolute Error during training
    )
    
    return model

# ============================================================================
# ⭐ OPTIONAL: DEEP LEARNING MODEL - CNN+LSTM (ADVANCED ARCHITECTURE)
# ============================================================================

def build_cnn_lstm_model(X_train_seq):
    """
    Build CNN+LSTM deep learning model (optional advanced version).
    
    Architecture: Conv1D → MaxPooling1D → LSTM → Dense
    
    This hybrid model combines convolutional feature extraction with temporal
    LSTM processing for improved pattern recognition. The Conv1D layer learns
    local temporal patterns, MaxPooling reduces dimensionality, and LSTM
    captures long-term dependencies.
    
    Args:
        X_train_seq: Training sequences to infer input shape automatically
    
    Returns:
        model: Compiled Keras Sequential model ready for training
    """
    
    # Automatically infer input_shape from X_train
    input_shape = (X_train_seq.shape[1], X_train_seq.shape[2])
    
    # Create Sequential model with CNN+LSTM architecture
    model = Sequential([
        # Convolutional layer: Extracts local temporal features from sequences
        # filters=32: Number of learned filters
        # kernel_size=3: Size of the convolutional window
        # activation='relu': Introduces non-linearity
        Conv1D(filters=32, kernel_size=3, activation='relu', input_shape=input_shape),
        
        # Max Pooling layer: Reduces dimensionality while preserving important features
        # pool_size=2: Reduces length by factor of 2
        MaxPooling1D(pool_size=2),
        
        # LSTM layer: Captures temporal dependencies in the convolved features
        # 64 units: Number of memory cells
        # activation='relu': Introduces non-linearity
        LSTM(64, activation='relu'),
        
        # Dense output layer: Final regression prediction
        # 1 unit: Single demand forecast
        Dense(1)
    ])
    
    # Compile with same parameters as LSTM model for fair comparison
    model.compile(
        optimizer='adam',    # ← Adam optimizer
        loss='mse',          # ← Mean Squared Error loss
        metrics=['mae']      # ← Monitor Mean Absolute Error
    )
    
    return model

# ============================================================================
# MODEL TRAINING
# ============================================================================

def train_model(model, X_train_seq, y_train_seq, epochs=20, batch_size=32, validation_split=0.1):
    """
    Train the deep learning model.
    
    Args:
        model: Compiled Keras model (LSTM or CNN+LSTM)
        X_train_seq: Training sequences
        y_train_seq: Training targets
        epochs: Number of training epochs (REQUIRED CHANGE #4)
        batch_size: Batch size for training (REQUIRED CHANGE #4)
        validation_split: Validation split ratio for monitoring
    
    Returns:
        history: Training history object containing loss and metrics per epoch
    """
    
    # ⭐ Parameters set to requirements: epochs=20, batch_size=32
    history = model.fit(
        X_train_seq, y_train_seq,
        epochs=epochs,           # ← 20 epochs as required
        batch_size=batch_size,   # ← 32 batch size as required
        validation_split=validation_split,  # Use 10% for validation
        verbose=1  # Print progress
    )
    
    return history

# ============================================================================
# MODEL EVALUATION (UNCHANGED LOGIC)
# ============================================================================

def evaluate_model(model, X_test_seq, y_test_seq, X_train_seq=None, y_train_seq=None):
    """
    Evaluate model performance on test data.
    
    The evaluation logic remains unchanged from the original implementation
    (REQUIRED CHANGE #6). This ensures consistency with the original metrics
    calculation while working with the new LSTM model outputs.
    
    Args:
        model: Trained Keras model
        X_test_seq: Test sequences
        y_test_seq: Test targets
        X_train_seq: Training sequences (optional, for training metrics)
        y_train_seq: Training targets (optional, for training metrics)
    
    Returns:
        results: Dictionary with evaluation metrics
        y_pred: Model predictions on test data
    """
    
    # ⭐ MODIFIED: Generate predictions as y_pred (REQUIRED CHANGE #6)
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
    
    # Optional: Calculate training metrics for comparison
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
    Main pipeline for demand forecasting using LSTM and CNN+LSTM models.
    
    Executes the complete workflow:
    1. Data preparation with sequence creation
    2. LSTM model training and evaluation
    3. CNN+LSTM model training and evaluation (optional)
    4. Side-by-side model comparison
    """
    
    print("=" * 70)
    print("DEMAND FORECASTING WITH LSTM DEEP LEARNING MODEL")
    print("=" * 70)
    
    # Step 1: Prepare data (unchanged preprocessing + new sequence creation)
    print("\n[1] Preparing data with sequence conversion...")
    try:
        X_train_seq, X_test_seq, y_train_seq, y_test_seq, scaler = prepare_data(
            filepath='demand_data.csv',
            categorical_cols=['product_category', 'region'],  # Modify as needed
            test_size=0.2
        )
        print(f"✓ Data prepared successfully")
        print(f"  - Training sequences shape: {X_train_seq.shape}")
        print(f"  - Test sequences shape: {X_test_seq.shape}")
    except FileNotFoundError:
        print(f"✗ Error: demand_data.csv not found. Using synthetic data for demo...")
        # Create synthetic data for demonstration
        np.random.seed(42)
        n_samples = 200
        n_features = 5
        # Shape: (samples, time_steps, features)
        X_train_seq = np.random.randn(n_samples - 30, 7, n_features)
        X_test_seq = np.random.randn(30, 7, n_features)
        y_train_seq = np.random.randn(n_samples - 30)
        y_test_seq = np.random.randn(30)
        scaler = StandardScaler()
        print(f"✓ Synthetic data created for demonstration")
        print(f"  - Training sequences shape: {X_train_seq.shape}")
        print(f"  - Test sequences shape: {X_test_seq.shape}")
    
    # Step 2: Build LSTM model
    print("\n[2] Building LSTM model...")
    model = build_lstm_model(X_train_seq)
    print("✓ Model architecture:")
    model.summary()
    
    # Step 3: Train model
    print("\n[3] Training LSTM model...")
    history = train_model(model, X_train_seq, y_train_seq, epochs=20, batch_size=32)
    print("✓ Model training completed")
    
    # Step 4: Evaluate model
    print("\n[4] Evaluating model performance...")
    results, y_pred = evaluate_model(model, X_test_seq, y_test_seq, X_train_seq, y_train_seq)
    print("✓ Model evaluation completed")
    print("\n" + "-" * 70)
    print("MODEL PERFORMANCE METRICS (LSTM):")
    print("-" * 70)
    for metric, value in results.items():
        print(f"{metric:.<20} {value:.6f}")
    print("-" * 70)
    
    # Step 5: Save model
    print("\n[5] Saving model...")
    model.save('demand_forecasting_lstm_model.h5')
    print("✓ Model saved as 'demand_forecasting_lstm_model.h5'")
    
    # ========================================================================
    # ⭐ OPTIONAL: Train and evaluate CNN+LSTM model for comparison
    # ========================================================================
    print("\n" + "=" * 70)
    print("OPTIONAL: TRAINING CNN+LSTM MODEL FOR COMPARISON")
    print("=" * 70)
    
    # Step 6: Build CNN+LSTM model
    print("\n[6] Building CNN+LSTM model...")
    cnn_lstm_model = build_cnn_lstm_model(X_train_seq)
    print("✓ CNN+LSTM Model architecture:")
    cnn_lstm_model.summary()
    
    # Step 7: Train CNN+LSTM model
    print("\n[7] Training CNN+LSTM model...")
    cnn_history = train_model(cnn_lstm_model, X_train_seq, y_train_seq, epochs=20, batch_size=32)
    print("✓ CNN+LSTM model training completed")
    
    # Step 8: Evaluate CNN+LSTM model
    print("\n[8] Evaluating CNN+LSTM model performance...")
    cnn_results, cnn_y_pred = evaluate_model(cnn_lstm_model, X_test_seq, y_test_seq, X_train_seq, y_train_seq)
    print("✓ CNN+LSTM model evaluation completed")
    print("\n" + "-" * 70)
    print("MODEL PERFORMANCE METRICS (CNN+LSTM):")
    print("-" * 70)
    for metric, value in cnn_results.items():
        print(f"{metric:.<20} {value:.6f}")
    print("-" * 70)
    
    # Step 9: Save CNN+LSTM model
    print("\n[9] Saving CNN+LSTM model...")
    cnn_lstm_model.save('demand_forecasting_cnn_lstm_model.h5')
    print("✓ CNN+LSTM model saved as 'demand_forecasting_cnn_lstm_model.h5'")
    
    # Step 10: Model comparison
    print("\n" + "=" * 70)
    print("MODEL COMPARISON SUMMARY")
    print("=" * 70)
    print("\nLSTM Model Performance:")
    for metric, value in results.items():
        print(f"  {metric:.<20} {value:.6f}")
    
    print("\nCNN+LSTM Model Performance:")
    for metric, value in cnn_results.items():
        print(f"  {metric:.<20} {value:.6f}")
    
    print("\n" + "=" * 70)
    
    return model, results, y_pred, cnn_lstm_model, cnn_results, cnn_y_pred

if __name__ == "__main__":
    # ⭐ MODIFIED: Updated to capture results from both models
    lstm_model, lstm_results, lstm_y_pred, cnn_lstm_model, cnn_lstm_results, cnn_lstm_y_pred = main()
