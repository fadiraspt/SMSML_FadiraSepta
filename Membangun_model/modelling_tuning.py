import os
import dagshub
import numpy as np
import pandas as pd
import mlflow
import mlflow.sklearn
from sklearn.model_selection import train_test_split, GridSearchCV
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_squared_error, r2_score

dagshub.init(repo_owner='fadiraspt', repo_name='SMSML_FadiraSepta', mlflow=True)

X, y = np.random.rand(100, 5), np.random.rand(100)
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

mlflow.sklearn.autolog(log_models=True)

param_grid = {
    'n_estimators': [50, 100],
    'max_depth': [10, 20, None]
}

base_model = RandomForestRegressor(random_state=42)
grid_search = GridSearchCV(estimator=base_model, param_grid=param_grid, cv=3, scoring='neg_mean_squared_error')

with mlflow.start_run(run_name="Eksperimen_RF_Tuning_DagsHub"):
    
    grid_search.fit(X_train, y_train)
    
    best_model = grid_search.best_estimator_
    y_pred = best_model.predict(X_test)
    mse = mean_squared_error(y_test, y_pred)
    r2 = r2_score(y_test, y_pred)
    
    print(f"Proses Tuning Selesai! Model Tuning sukses terkirim ke DagsHub!")