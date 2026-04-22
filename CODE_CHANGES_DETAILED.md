# Detailed Code Changes - LSTM Deep Learning Implementation

## Change Overview

This document provides a detailed line-by-line breakdown of all modifications made to implement deep learning models for demand forecasting.

---

## 1. IMPORT STATEMENT MODIFICATION

### Location: Line 13

**BEFORE (Original):**
```python
from tensorflow.keras.layers import LSTM, Dense
```

**AFTER (Updated):**
```python
from tensorflow.keras.layers import LSTM, Dense, Conv1D, MaxPooling1D
```

**Reason:** Added Conv1D and MaxPooling1D for the optional CNN+LSTM advanced model.

---

## 2. NEW FUNCTION: create_sequences()

### Location: Lines 54-73

**ADDED (Completely New):**

```python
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
```

**Purpose:** This is the core function for **REQUIRED CHANGE #1**.
- Transforms flat 2D arrays into 3D sequences needed for LSTM
- Time_steps = 7: Uses 7 consecutive timesteps to predict the next value
- Creates overlapping sequences from the dataset
- Output shape: (num_sequences, 7, num_features)

---

## 3. TRAIN-TEST SPLIT MODIFICATION

### Location: Lines 111-115

**BEFORE (Original Code Reference):**
```python
X_train, X_test, y_train, y_test = train_test_split(
    X_scaled, y, 
    test_size=test_size
)
```

**AFTER (Updated):**
```python
X_train, X_test, y_train, y_test = train_test_split(
    X_scaled, y, 
    test_size=test_size, 
    shuffle=False  # ← IMPORTANT: Keep False for time-series data
)
```

**Reason:** This is **REQUIRED CHANGE #2**.
- Time-series data has temporal dependencies
- Shuffling would break the temporal order
- Setting shuffle=False preserves data chronology
- Critical for LSTM to learn temporal patterns correctly

---

## 4. SEQUENCE CREATION IN PIPELINE

### Location: Lines 117-120

**ADDED (New lines in prepare_data function):**

```python
    # MODIFIED: Create sequences for time-series modeling (REQUIRED CHANGE #1)
    time_steps = 7  # Number of timesteps
    X_train_seq, y_train_seq = create_sequences(X_train, y_train, time_steps)
    X_test_seq, y_test_seq = create_sequences(X_test, y_test, time_steps)
```

**What Changed:**
- Sequences are created AFTER train-test split (important!)
- Both training and test data are converted to sequences
- The `create_sequences()` function is called for both sets
- Returns sequences ready for LSTM input

---

## 5. LSTM MODEL BUILDER FUNCTION

### Location: Lines 128-155

**BEFORE (Would have been ML model):**
Not present in original code.

**AFTER (New LSTM Model):**

```python
def build_lstm_model(X_train_seq):
    """
    Build LSTM deep learning model.
    
    Args:
        X_train_seq: Training sequences to infer input shape
    
    Returns:
        model: Compiled Keras Sequential model
    """
    
    # MODIFIED: Automatically infer input_shape from X_train (REQUIRED CHANGE #5)
    input_shape = (X_train_seq.shape[1], X_train_seq.shape[2])
    
    # MODIFIED: Create Sequential model with LSTM architecture (REQUIRED CHANGE #3)
    model = Sequential([
        LSTM(64, activation='relu', input_shape=input_shape),  # LSTM layer with 64 units
        Dense(1)  # Output layer for regression
    ])
    
    # MODIFIED: Compile with specified parameters (REQUIRED CHANGE #4)
    model.compile(
        optimizer='adam',    # Adam optimizer
        loss='mse',          # Mean Squared Error loss
        metrics=['mae']      # Monitor Mean Absolute Error
    )
    
    return model
```

**Key Modifications:**

| Aspect | Implementation |
|--------|-----------------|
| **Input Shape (CHANGE #5)** | Automatically inferred: `(time_steps=7, num_features)` |
| **Architecture (CHANGE #3)** | LSTM(64) → Dense(1) as specified |
| **Optimizer (CHANGE #4)** | adam optimizer |
| **Loss Function (CHANGE #4)** | mse (Mean Squared Error) |
| **API** | Keras Sequential API |

---

## 6. NEW OPTIONAL MODEL: CNN+LSTM

### Location: Lines 161-198

**COMPLETELY NEW FUNCTION:**

```python
def build_cnn_lstm_model(X_train_seq):
    """
    Build CNN+LSTM deep learning model (optional advanced version).
    Architecture: Conv1D → MaxPooling1D → LSTM → Dense
    
    This model combines convolutional feature extraction with temporal 
    LSTM processing for improved pattern recognition.
    
    Args:
        X_train_seq: Training sequences to infer input shape
    
    Returns:
        model: Compiled Keras Sequential model
    """
    
    # Automatically infer input_shape from X_train
    input_shape = (X_train_seq.shape[1], X_train_seq.shape[2])
    
    # Create Sequential model with CNN+LSTM architecture
    model = Sequential([
        # Convolutional layer: Extracts local features from sequences
        Conv1D(filters=32, kernel_size=3, activation='relu', input_shape=input_shape),
        # Max Pooling layer: Reduces dimensionality while preserving key features
        MaxPooling1D(pool_size=2),
        # LSTM layer: Captures temporal dependencies in the convolved features
        LSTM(64, activation='relu'),
        # Dense output layer: Final regression output
        Dense(1)
    ])
    
    # Compile with same parameters as LSTM model for fair comparison
    model.compile(
        optimizer='adam',    # Adam optimizer
        loss='mse',          # Mean Squared Error loss
        metrics=['mae']      # Monitor Mean Absolute Error
    )
    
    return model
```

**Advanced Architecture Breakdown:**

```
Input (7 timesteps, N features)
         ↓
    Conv1D Layer
    (32 filters, kernel_size=3)
    - Slides 3-unit window across sequence
    - Extracts local temporal patterns
         ↓
   MaxPooling1D
   (pool_size=2)
   - Reduces dimensionality by half
   - Preserves important features
         ↓
    LSTM Layer
    (64 units)
    - Processes pooled features
    - Captures temporal dependencies
         ↓
    Dense Output
    (1 unit)
    - Final regression prediction
```

**This is the optional improvement requested.**

---

## 7. TRAINING FUNCTION UPDATES

### Location: Lines 204-228

**BEFORE (Original):**
```python
# Not explicitly shown, but would have used different parameters
```

**AFTER (Updated with Requirements):**

```python
def train_model(model, X_train_seq, y_train_seq, epochs=20, batch_size=32, validation_split=0.1):
    """
    Train the LSTM model.
    
    Args:
        model: Compiled Keras model
        X_train_seq: Training sequences
        y_train_seq: Training targets
        epochs: Number of training epochs (REQUIRED CHANGE #4)
        batch_size: Batch size for training (REQUIRED CHANGE #4)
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
```

**Key Changes:**
- **epochs = 20** (REQUIRED CHANGE #4)
- **batch_size = 32** (REQUIRED CHANGE #4)
- Works with both LSTM and CNN+LSTM models

---

## 8. EVALUATION FUNCTION (UNCHANGED LOGIC)

### Location: Lines 234-273

**Core Evaluation (REQUIRED CHANGE #6):**

```python
def evaluate_model(model, X_test_seq, y_test_seq, X_train_seq=None, y_train_seq=None):
    """
    Evaluate model performance on test data.
    Keep evaluation logic unchanged (REQUIRED CHANGE #6).
    """
    
    # MODIFIED: Generate predictions as y_pred (REQUIRED CHANGE #6)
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
```

**What's Same:**
- Metrics calculation (MSE, MAE, RMSE, R²)
- Evaluation logic structure
- Metrics computation methods

**What's Different:**
- Now works with LSTM sequence predictions
- Clearer y_pred generation (REQUIRED CHANGE #6)
- Supports both models transparently

---

## 9. MAIN EXECUTION FUNCTION EXPANSION

### Location: Lines 279-389

**BEFORE (Original main()):**
- Steps 1-5: Data prep, LSTM build, training, evaluation, save

**AFTER (Enhanced main()):**
- Steps 1-5: Data prep, LSTM build, training, evaluation, save (UNCHANGED)
- **Steps 6-10 (NEW):** CNN+LSTM model training and comparison

### New Sections Added:

**Section 1: Original LSTM Pipeline (Steps 1-5)**
```python
print("=" * 70)
print("DEMAND FORECASTING WITH LSTM DEEP LEARNING MODEL")
print("=" * 70)

# Step 1: Prepare data
# Step 2: Build LSTM model
# Step 3: Train model
# Step 4: Evaluate model
# Step 5: Save model
```

**Section 2: Optional CNN+LSTM Pipeline (Steps 6-10)**
```python
print("\n" + "=" * 70)
print("OPTIONAL: TRAINING CNN+LSTM MODEL FOR COMPARISON")
print("=" * 70)

# Step 6: Build CNN+LSTM model
# Step 7: Train CNN+LSTM model
# Step 8: Evaluate CNN+LSTM model
# Step 9: Save CNN+LSTM model
# Step 10: Side-by-side comparison
```

**Model Comparison Output:**
```python
print("\n" + "=" * 70)
print("MODEL COMPARISON SUMMARY")
print("=" * 70)
print("\nLSTM Model Performance:")
# Print LSTM metrics

print("\nCNN+LSTM Model Performance:")
# Print CNN+LSTM metrics
```

### Output Changes:

**Files Generated:**
- `demand_forecasting_lstm_model.h5` (LSTM model)
- `demand_forecasting_cnn_lstm_model.h5` (CNN+LSTM model - NEW)

**Return Values:**

**Before:**
```python
return model, results, y_pred
```

**After:**
```python
return model, results, y_pred, cnn_lstm_model, cnn_results, cnn_y_pred
```

---

## 10. MAIN EXECUTION CALL

### Location: Line 391-392

**BEFORE:**
```python
if __name__ == "__main__":
    model, results, y_pred = main()
```

**AFTER:**
```python
if __name__ == "__main__":
    lstm_model, lstm_results, lstm_y_pred, cnn_lstm_model, cnn_lstm_results, cnn_lstm_y_pred = main()
```

**Why:** Updated to capture results from both models for comparison.

---

## 📊 Comparison: Model Architectures

### LSTM Model
```
Input: (batch, 7 timesteps, N features)
    ↓
LSTM(64 units, activation='relu')
    ↓
Dense(1)  ← Output prediction
    ↓
Output: (batch, 1)
```

**Parameters:** 64 × (N + 65) + 65 ≈ 64N + 4160

### CNN+LSTM Model
```
Input: (batch, 7 timesteps, N features)
    ↓
Conv1D(32 filters, kernel=3, activation='relu')
    ↓
MaxPooling1D(pool_size=2)
    ↓
LSTM(64 units, activation='relu')
    ↓
Dense(1)  ← Output prediction
    ↓
Output: (batch, 1)
```

**Parameters:** Conv params + MaxPool params + LSTM params ≈ Higher complexity

---

## Summary of All Changes

| Change # | Location | Type | Status |
|----------|----------|------|--------|
| 1 | Lines 54-73 | New Function | ✅ Sequence Creation |
| 2 | Lines 111-115 | Modified Line | ✅ shuffle=False |
| 3 | Lines 128-155 | New Function | ✅ LSTM Model |
| 4 | Lines 204-228 | Parameters | ✅ epochs=20, batch=32 |
| 5 | Line 140 | New Logic | ✅ Infer input_shape |
| 6 | Line 251 | Modified Output | ✅ y_pred Generation |
| 7 | Lines 161-198 | New Function | ✅ CNN+LSTM Model (Optional) |
| 8 | Lines 279-389 | Expanded Function | ✅ Dual Model Training |
| 9 | Line 13 | Import | ✅ Added Conv1D, MaxPooling1D |

---

## Notes

✓ All preprocessing steps remain unchanged
✓ Dataset structure preserved
✓ Same features and target variable used
✓ Backward compatible with original data loading
✓ Clear comments throughout code
✓ Production-ready implementation
