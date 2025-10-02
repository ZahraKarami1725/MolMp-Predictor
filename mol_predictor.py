# mol_predictor.py
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_squared_error, r2_score
from sklearn.preprocessing import StandardScaler

# Cheminformatics Libraries
from rdkit import Chem
from rdkit.Chem import Descriptors # We will use the standard set of RDKit descriptors

# ML Libraries
import xgboost as xgb
import tensorflow as tf
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Dense, Dropout
from tensorflow.keras.callbacks import EarlyStopping
from tensorflow.keras.optimizers import Adam
import os

# --- Configuration ---
TARGET_PROPERTY = 'MP_K' # Target: Melting Point in Kelvin (K)
SMILES_COL = 'SMILES'
# --------------------

# Create results directory
if not os.path.exists('results'):
    os.makedirs('results')

# === 1. Synthetic Dataset Definition (Bypassing file I/O) ===
# This small dataset demonstrates structural diversity and property variation.
print("1. Defining Synthetic Molecular Dataset...")

data = {
    'SMILES': [
        'CC(=O)Oc1ccccc1C(=O)O',    # Aspirin (Small, Aromatic)
        'CCCCCCCCCCCCCCCCCC',      # Octadecane (Long Alkane Chain)
        'O=C(NCc1cc(OC)c(O)cc1)CCCC/C=C/C(C)C', # Capsaicin analog (Complex, Heteroatoms)
        'Fc1ccc(cc1)C(F)(F)F',     # 4-Fluorobenzotrifluoride (Halogenated)
        'c1ccc(C(=O)O)cc1',        # Benzoic Acid
        'CC(C)(C)c1ccc(O)cc1',     # BHT analog
        'O=C1OC(=O)c2ccccc12',     # Phthalic Anhydride
        'C(Cl)C(Cl)(Cl)Cl',         # Carbon tetrachloride analog
        'CN(C)C(=O)C(C)c1cccc(c1)C', # Amide with bulky group
        'CCCCCCCCCCCCCCCCCCCCCCCCCCCCCC', # Very Long Alkane
    ],
    # Fictional Melting Points (in Kelvin, K) corresponding to complexity/size
    'MP_K': [370, 301, 400, 250, 395, 340, 420, 240, 310, 350] 
}

df = pd.DataFrame(data)
print(f"   Dataset created with {len(df)} samples.")
print("-" * 40)


# === 2. Feature Generation: RDKit Descriptors ===
def generate_rdkit_descriptors(smiles_list):
    """
    Generates RDKit's standard set of molecular descriptors (features).
    """
    descriptor_names = [d[0] for d in Descriptors.descList]
    descriptor_list = []
    
    for smiles in smiles_list:
        mol = Chem.MolFromSmiles(smiles)
        if mol is None:
            # Append NaN if RDKit cannot parse (Crucial for robust code)
            descriptor_list.append([np.nan] * len(descriptor_names)) 
            continue
        
        # Calculate descriptors
        descriptors = [d[1](mol) for d in Descriptors.descList]
        descriptor_list.append(descriptors)
        
    return pd.DataFrame(descriptor_list, columns=descriptor_names)

print("2. Generating Features using RDKit...")
X_desc_df = generate_rdkit_descriptors(df[SMILES_COL])
X_data = pd.concat([df.reset_index(drop=True), X_desc_df], axis=1)

# Clean and prepare final matrices
# Drop rows where RDKit failed or property was NaN (only NaN from RDKit is possible here)
X_data = X_data.dropna() 

X = X_data.drop(columns=[SMILES_COL, TARGET_PROPERTY])
y = X_data[TARGET_PROPERTY]

# RDKit descriptors may include non-numeric features; select only numeric ones
X = X.select_dtypes(include=np.number) 
print(f"   RDKit generated {X.shape[1]} descriptors.")
print("-" * 40)


# === 3. Data Splitting and Scaling ===
print("3. Splitting and Scaling Data...")
# Note: With a very small dataset, splitting ratios are less critical but maintained for structure
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.3, random_state=42)

# Scaling X features is essential for ANN performance
scaler_x = StandardScaler()
X_train_scaled = scaler_x.fit_transform(X_train)
X_test_scaled = scaler_x.transform(X_test)

print(f"   Training samples: {X_train_scaled.shape[0]}, Test samples: {X_test_scaled.shape[0]}")
print("-" * 40)


# === 4. Model 1: XGBoost Regression ===
print("4. Training XGBoost Model...")

xgb_model = xgb.XGBRegressor(
    objective='reg:squarederror', 
    n_estimators=50, # Reduced for small dataset speed
    learning_rate=0.1, 
    max_depth=3, 
    random_state=42, 
    n_jobs=-1
)

xgb_model.fit(X_train_scaled, y_train)
xgb_predictions = xgb_model.predict(X_test_scaled)

xgb_rmse = np.sqrt(mean_squared_error(y_test, xgb_predictions))
xgb_r2 = r2_score(y_test, xgb_predictions)

print(f"   XGBoost Results: RMSE={xgb_rmse:.3f}, R2 Score={xgb_r2:.3f}")
print("-" * 40)


# === 5. Model 2: Artificial Neural Network (ANN) ===
print("5. Training Neural Network (ANN) Model...")
N_FEATURES = X_train_scaled.shape[1]

ann_model = Sequential([
    Dense(128, activation='relu', input_shape=(N_FEATURES,)),
    Dropout(0.2),
    Dense(64, activation='relu'),
    Dense(1) # Output layer for regression
])

ann_model.compile(optimizer=Adam(learning_rate=0.005), loss='mse')

# Training is quick due to small data
history = ann_model.fit(
    X_train_scaled, y_train,
    epochs=50,
    batch_size=4, # Small batch size for small data
    validation_split=0.1,
    verbose=0
)

ann_predictions = ann_model.predict(X_test_scaled).flatten()

ann_rmse = np.sqrt(mean_squared_error(y_test, ann_predictions))
ann_r2 = r2_score(y_test, ann_predictions)

print(f"   ANN Results: RMSE={ann_rmse:.3f}, R2 Score={ann_r2:.3f}")
print("-" * 40)


# === 6. Visualization and Saving ===
print("6. Generating Comparison Plot and Saving Models...")

plt.figure(figsize=(10, 5))
plt.scatter(y_test, xgb_predictions, alpha=0.7, label=f'XGBoost (R2={xgb_r2:.3f})', color='darkorange')
plt.scatter(y_test, ann_predictions, alpha=0.7, label=f'ANN (R2={ann_r2:.3f})', color='darkblue')

# Ideal line (y=x)
min_val = min(y_test.min(), xgb_predictions.min(), ann_predictions.min())
max_val = max(y_test.max(), xgb_predictions.max(), ann_predictions.max())
plt.plot([min_val, max_val], [min_val, max_val], 'r--', label='Ideal Prediction')

plt.title(f'Melting Point Prediction Comparison (Small Dataset)')
plt.xlabel(f'Actual {TARGET_PROPERTY}')
plt.ylabel(f'Predicted {TARGET_PROPERTY}')
plt.legend()
plt.grid(True, alpha=0.3)
plt.tight_layout()
plt.savefig('results/model_comparison.png')

# Save models (adjusting save format for XGBoost)
xgb_model.save_model('results/xgb_mp_predictor.json')
ann_model.save('results/ann_mp_predictor.h5')
print("   Plot and models saved successfully.")