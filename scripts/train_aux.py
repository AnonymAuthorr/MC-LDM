import joblib
import argparse
import pandas as pd

from sklearn.model_selection import cross_validate
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.svm import SVR

# ...
# ...

def run_cv_evaluation(df, target, predictors, model):
    
    df_clean = df[predictors + [target]].dropna()
    X = df_clean[predictors]
    y = df_clean[target]
    
    scoring = {
        'r2': 'r2', 
        'neg_rmse': 'neg_root_mean_squared_error',
        'neg_mae': 'neg_mean_absolute_error'
    }

    cv_results = cross_validate(model, X, y, cv=5, scoring=scoring, n_jobs=-1)
    r2_mean, r2_std = cv_results['test_r2'].mean(), cv_results['test_r2'].std()
    rmse_mean, rmse_std = -cv_results['test_neg_rmse'].mean(), cv_results['test_neg_rmse'].std()
    mae_mean, mae_std = -cv_results['test_neg_mae'].mean(), cv_results['test_neg_mae'].std()

    print(f"R2:   {r2_mean:.4f} (± {r2_std:.4f})")
    print(f"RMSE: {rmse_mean:.4f} (± {rmse_std:.4f})")
    print(f"MAE:  {mae_mean:.4f} (± {mae_std:.4f})")

# ...
# ...

def train_and_save(df, target, predictors, model, filename):
    
    df_clean = df[predictors + [target]].dropna()
    X = df_clean[predictors]
    y = df_clean[target]
    model.fit(X, y)
    artifact = { 'model_pipeline': model, 'features': predictors }
    joblib.dump(artifact, filename)

# ...
# ...

def load_and_infer(filename, new_data):
    input_df = pd.DataFrame([new_data])
    artifact = joblib.load(filename)
    features = artifact['features']
    model = artifact['model_pipeline']
    X_new = input_df[features]
    return model.predict(X_new)[0]

# ...
# ...

if __name__ == '__main__':

    parser = argparse.ArgumentParser()
    parser.add_argument('--dataset_csv', type=str, required=True)
    args = parser.parse_args()

    df = pd.read_csv(args.dataset_csv)
    df['sex'] = df['sex'].map({'M': 0.0, 'F': 1.0})
    df['diagnosis'] = df['diagnosis'].map({'CN': 0.0, 'MCI': 1.0, 'AD': 2.0})

    svr_features = [
        'diagnosis', 
        'hippocampus_volume', 
        'amygdala_volume', 
        'total_intracranial_volume', 
        'apoe4_dose',
        'leaspy_xi',
        'leaspy_relative_stage'
    ]

    svr_model = make_pipeline(StandardScaler(), SVR(C=0.1, epsilon=0.1, kernel='rbf'))
    run_cv_evaluation(df, 'amygdala_mean_uptake', svr_features, svr_model)
    train_and_save(df, 'amygdala_mean_uptake', svr_features, svr_model, './models/svr_amygdala.pkl')
    run_cv_evaluation(df, 'hippocampus_mean_uptake', svr_features, svr_model)
    train_and_save(df, 'hippocampus_mean_uptake', svr_features, svr_model, './models/svr_hippocampus.pkl')

    cdr_features = [
        'age', 
        'diagnosis', 
        'sex', 
        'hippocampus_volume', 
        'amygdala_volume', 
        'cerebral_cortex_volume',
        'lateral_ventricle_volume', 
        'total_intracranial_volume', 
        'apoe4_dose'
    ]
    
    hgb_model = HistGradientBoostingRegressor(
        learning_rate=0.01, 
        max_iter=200, 
        l2_regularization=0.0,
        monotonic_cst=[1, 1, 0, -1, -1, -1, 1, 0, 1], 
        random_state=42
    )
    
    run_cv_evaluation(df, 'cdr_global', cdr_features, hgb_model)
    train_and_save(df, 'cdr_global', cdr_features, hgb_model, './models/hgb_cdr_global.pkl')