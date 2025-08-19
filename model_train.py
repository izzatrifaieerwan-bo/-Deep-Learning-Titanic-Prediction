import pandas as pd
import seaborn as sns
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
import tensorflow as tf
from keras import layers, models
from keras.callbacks import EarlyStopping
import joblib
import os

os.makedirs('model', exist_ok=True)

titanic = sns.load_dataset('titanic')
features = ['pclass','sex','age','sibsp','parch','fare','embarked']
X = titanic[features]
y = titanic['survived']

numerical_features = ['age','sibsp','parch','fare']
categorical_features = ['pclass','sex','embarked']

preprocessor = ColumnTransformer([
    ('num', Pipeline([('imputer', SimpleImputer(strategy='median')),
    ('scaler', StandardScaler())
    ]), numerical_features),
    ('cat', Pipeline([
        ('imputer', SimpleImputer(strategy='most_frequent')),
        ('onehot', OneHotEncoder(handle_unknown='ignore'))
    ]), categorical_features)
])

X_processed = preprocessor.fit_transform(X)

joblib.dump(preprocessor, '/mnt/data/Desktop/Final Mission Deep Learning/model/titanic_preprocessor.joblib')

X_train, X_test, y_train, y_test = train_test_split(X_processed, y, test_size=0.2, random_state=42)

model = models.Sequential([
    layers.Input(shape=(X_processed.shape[1],)),
    layers.Dense(64, activation='relu'),
    layers.Dropout(0.3),
    layers.Dense(32, activation='relu'),
    layers.Dense(1, activation='sigmoid')
])

model.compile(optimizer='adam', loss='binary_crossentropy', metrics=['accuracy'])

early_stop = EarlyStopping(monitor='val_loss', patience=5, restore_best_weights=True)

model.fit(X_train, y_train, validation_split=0.2, epochs=50, batch_size=32, callbacks=[early_stop])

model.save('/mnt/data/Desktop/Final Mission Deep Learning/model/titanic_model.keras')
