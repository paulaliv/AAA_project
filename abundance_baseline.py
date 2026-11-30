import pandas as pd
import torch


from torch.utils.data import Dataset, DataLoader
import matplotlib.pyplot as plt
import numpy as np
import json
from sklearn.base import clone
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.compose import TransformedTargetRegressor

from sklearn.linear_model import Ridge, ElasticNet
from sklearn.cross_decomposition import PLSRegression
from sklearn.multioutput import MultiOutputRegressor
from sklearn.dummy import DummyRegressor
from sklearn.model_selection import KFold, GridSearchCV

from sklearn.metrics import (
    r2_score,
    mean_squared_error,
    mean_absolute_error
)

from scipy.stats import pearsonr, spearmanr

from pathway_prediction import tissue_pathway_scores

tissue_data = pd.read_excel('PR80_30/tissue_data_imputed_30.xlsx')
plasma_data = pd.read_excel('PR80_30/plasma_data_imputed_30.xlsx')

plasma_expression = plasma_data.set_index("Genes")
# plasma_z = (
#     plasma_expression
#     .sub(plasma_expression.mean(axis=1), axis=0)
#     .div(plasma_expression.std(axis=1), axis=0)
# )

tissue_expression = tissue_data.set_index("Genes")
# tissue_z = (
#     tissue_expression
#     .sub(tissue_expression.mean(axis=1), axis=0)
#     .div(tissue_expression.std(axis=1), axis=0)
# )
# print(f'Plasma shape: {plasma_data.shape}')
# print(f'Tissue shape: {tissue_data.shape}')
#
# print(f'Plasma shape: {plasma_z.shape}')
# print(f'Tissue shape: {tissue_z.shape}')
# patients = plasma_data.columns[1:]
# print(patients)
# tissue_dict = {
#     patient: torch.tensor(
#         tissue_z[patient].values,
#         dtype=torch.float32
#     )
#     for patient in patients
# }
#
# plasma_dict = {
#     patient: torch.tensor(
#         plasma_z[patient].values,
#         dtype=torch.float32
#     )
#     for patient in patients
# }
##Load tissue pathway scores and select targets
tissue_pathway_scores = pd.read_csv('PR80_30/tissue_pathway_scores.csv')
target_pathway_names = ['REACTOME_EXTRACELLULAR_MATRIX_ORGANIZATION', 'REACTOME_DEGRADATION_OF_THE_EXTRACELLULAR_MATRIX', 'REACTOME_INTEGRIN_CELL_SURFACE_INTERACTIONS',
                   'REACTOME_NON_INTEGRIN_MEMBRANE_ECM_INTERACTIONS']
# target_pathway_names = ['REACTOME_INTEGRIN_CELL_SURFACE_INTERACTIONS']

tissue_pathway_scores = tissue_pathway_scores.set_index('Name')
tissue_pathway_scores = tissue_pathway_scores[target_pathway_names]



# Find patients present in all three datasets
patients = [
    p for p in plasma_expression.columns
    if (
        p in tissue_expression.columns
        and p in tissue_pathway_scores.index
    )
]

print(f"Number of matched patients: {len(patients)}")

# Input matrices: patients × genes
X_tissue = tissue_expression[patients].T
X_plasma = plasma_expression[patients].T

# # Target matrix: patients × pathways
Y = tissue_pathway_scores.loc[patients]

# Check alignment
assert X_tissue.index.equals(X_plasma.index)
assert X_tissue.index.equals(Y.index)

print("Tissue input:", X_tissue.shape)
print("Plasma input:", X_plasma.shape)
print("Targets:", Y.shape)

with open("pretraining_fold_splits.json", "r") as f:
    fold_splits = json.load(f)

n_folds = len(fold_splits)

print(f"Number of folds: {n_folds}")


class GetData(Dataset):
    def __init__(
            self,
            patients,
            tissue_data,
            pathways
    ):
        self.patients = list(patients)
        self.tissue_data = tissue_data
        self.pathways = pathways

    def __len__(self):
        return len(self.patients)

    def __getitem__(self, idx):
        patient = self.patients[idx]

        tissue = self.tissue_data[patient]

        target = self.pathways.loc[
            patient, target_pathway_names
        ].to_numpy(dtype=np.float32)

        return tissue, patient, torch.tensor(target)


#%% 2. DEFINE MODELS AND SEARCH SPACES

def get_models(max_pls_components):
    pls_components = [
        c for c in [1, 2, 3, 5, 8, 10]
        if c <= max_pls_components
    ]
    models = {}

    # --------------------------------------------------------
    # RIDGE REGRESSION
    # --------------------------------------------------------

    ridge_pipeline = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler()),
        ("model", Ridge())
    ])

    ridge = TransformedTargetRegressor(
        regressor=ridge_pipeline,
        transformer=StandardScaler()
    )

    models["Ridge"] = (
        ridge,
        {
            "regressor__model__alpha":
                np.logspace(-3, 4, 15)
        }
    )

    # --------------------------------------------------------
    # PARTIAL LEAST SQUARES REGRESSION
    # --------------------------------------------------------

    pls_pipeline = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("model", PLSRegression(
            scale=True,
            max_iter=1000
        ))
    ])

    models["PLS"] = (
        pls_pipeline,
        {
            "model__n_components": pls_components
        }
    )

    # --------------------------------------------------------
    # ELASTIC NET REGRESSION
    # Independent Elastic Net model for each pathway
    # --------------------------------------------------------

    elastic_pipeline = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler()),
        ("model", MultiOutputRegressor(
            ElasticNet(
                max_iter=50000,
                tol=1e-4
            )
        ))
    ])

    elastic = TransformedTargetRegressor(
        regressor=elastic_pipeline,
        transformer=StandardScaler()
    )

    models["ElasticNet"] = (
        elastic,
        {
            "regressor__model__estimator__alpha":
                np.logspace(-3, 2, 10),

            "regressor__model__estimator__l1_ratio":
                [0.1, 0.3, 0.5, 0.7, 0.9, 1.0]
        }
    )


    # --------------------------------------------------------
    # MEAN BASELINE
    # --------------------------------------------------------

    dummy_pipeline = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("model", DummyRegressor(strategy="mean"))
    ])

    models["Mean baseline"] = (
        dummy_pipeline,
        {}
    )


    return models


#%% 3. EVALUATION METRICS

def calculate_metrics(y_true, y_pred):

    results = {}

    results["R2"] = r2_score(
        y_true, y_pred, multioutput="raw_values"
    )

    results["RMSE"] = np.sqrt(
        mean_squared_error(
            y_true, y_pred, multioutput="raw_values"
        )
    )

    results["MAE"] = mean_absolute_error(
        y_true, y_pred, multioutput="raw_values"
    )

    pearson = []
    spearman = []

    for i in range(y_true.shape[1]):

        if np.std(y_true[:, i]) == 0 or np.std(y_pred[:, i]) == 0:
            pearson.append(np.nan)
            spearman.append(np.nan)
        else:
            pearson.append(
                pearsonr(y_true[:, i], y_pred[:, i])[0]
            )

            spearman.append(
                spearmanr(y_true[:, i], y_pred[:, i])[0]
            )

    results["Pearson"] = np.array(pearson)
    results["Spearman"] = np.array(spearman)

    return results

X = X_tissue  # Change to X_plasma for plasma -> tissue

all_predictions = []
all_metrics = []
all_best_params = []
#%% 4. REPEATED NESTED CROSS-VALIDATION
for pathway_name in target_pathway_names:
    print(f"\n{'#' * 70}")
    print(f"TARGET PATHWAY: {pathway_name}")
    print(f"{'#' * 70}")
    Y = tissue_pathway_scores[pathway_name]


    # Inner CV is used only for hyperparameter tuning
    n_inner_folds = 4


    # --------------------------------------------------------
    # OUTER CROSS-VALIDATION
    # --------------------------------------------------------

    for fold in range(n_folds):

        print(f"\n{'='*60}")
        print(f"FOLD {fold}")
        print(f"{'='*60}")

        split = fold_splits[str(fold)]

        train_patients = [
            p for p in split["train_patients"]
            if p in X.index and p in Y.index
        ]

        val_patients = [
            p for p in split["val_patients"]
            if p in X.index and p in Y.index
        ]

        # Check that there is no overlap
        assert not set(train_patients).intersection(val_patients)

        # Extract data in the correct patient order
        X_train = X.loc[train_patients]
        X_val = X.loc[val_patients]

        Y_train = Y.loc[train_patients]
        Y_val = Y.loc[val_patients]

        # Convert to NumPy arrays
        X_train = X_train.to_numpy(dtype=np.float32)
        X_val = X_val.to_numpy(dtype=np.float32)

        Y_train = Y_train.to_numpy(dtype=np.float32)
        Y_val = Y_val.to_numpy(dtype=np.float32)

        print(f"Training patients: {len(train_patients)}")
        print(f"Validation patients: {len(val_patients)}")

        # ----------------------------------------------------
        # INNER CV
        # ----------------------------------------------------

        inner_cv = KFold(
            n_splits=n_inner_folds,
            shuffle=True,
            random_state=42 + fold
        )

        # Maximum PLS components supported by the smallest
        # inner training set
        smallest_inner_train = int(
            np.floor(
                len(train_patients) *
                (n_inner_folds - 1) / n_inner_folds
            )
        )

        max_pls_components = min(
            X_train.shape[1],
            smallest_inner_train - 1,
            10
        )

        models = get_models(max_pls_components)

        # ----------------------------------------------------
        # TRAIN AND EVALUATE EACH MODEL
        # ----------------------------------------------------

        for model_name, (estimator, param_grid) in models.items():

            print(f"\nModel: {model_name}")

            if model_name == "Mean baseline":

                # No hyperparameter tuning needed
                best_model = clone(estimator)
                best_model.fit(X_train, Y_train)

                best_params = {}
                best_score = np.nan

            else:

                search = GridSearchCV(
                    estimator=clone(estimator),
                    param_grid=param_grid,
                    scoring="r2",
                    cv=inner_cv,
                    refit=True,
                    n_jobs=-1
                )

                search.fit(X_train, Y_train)

                best_model = search.best_estimator_
                best_params = search.best_params_
                best_score = search.best_score_

            # ------------------------------------------------
            # PREDICT HELD-OUT PATIENTS
            # ------------------------------------------------

            predictions = best_model.predict(X_val)

            predictions = np.asarray(predictions).reshape(
                len(val_patients),
                Y.shape[1]
            )

            # ------------------------------------------------
            # STORE PREDICTIONS
            # ------------------------------------------------

            for i, patient_id in enumerate(val_patients):

                for j, pathway in enumerate(Y.columns):

                    all_predictions.append({
                        "model": model_name,
                        "fold": fold,
                        "patient_id": patient_id,
                        "pathway": pathway,
                        "y_true": Y_val[i, j],
                        "y_pred": predictions[i, j]
                    })

            # ------------------------------------------------
            # CALCULATE FOLD METRICS
            # ------------------------------------------------

            metrics = calculate_metrics(
                Y_val,
                predictions
            )



            all_metrics.append({
                "model": model_name,
                "fold": fold,
                "pathway": pathway_name,
                "R2": metrics["R2"][j],
                "RMSE": metrics["RMSE"][j],
                "MAE": metrics["MAE"][j],
                "Pearson": metrics["Pearson"][j],
                "Spearman": metrics["Spearman"][j]
            })

            # ------------------------------------------------
            # STORE OPTIMAL HYPERPARAMETERS
            # ------------------------------------------------

            all_best_params.append({
                "model": model_name,
                "fold": fold,
                "pathway": pathway_name,
                "best_params": best_params,
                "inner_cv_score": best_score
            })

            print(
                f"Best inner R2: {best_score:.3f}"
                if not np.isnan(best_score)
                else "Mean baseline fitted"
            )
#%% 5. CONVERT RESULTS TO DATAFRAMES

predictions_df = pd.DataFrame(all_predictions)
metrics_df = pd.DataFrame(all_metrics)
best_params_df = pd.DataFrame(all_best_params)


#%% 6. SUMMARIZE PERFORMANCE

summary = (
    metrics_df
    .groupby(["model", "pathway"])
    [["R2", "RMSE", "MAE", "Pearson", "Spearman"]]
    .agg(["mean", "std"])
)

print("\nPERFORMANCE SUMMARY")
print(summary.round(3))


# --------------------------------------------------------
# POOLED OUT-OF-FOLD PERFORMANCE
# --------------------------------------------------------

pooled_results = []

for (model_name, pathway), group in predictions_df.groupby(
    ["model", "pathway"]
):

    y_true = group["y_true"].to_numpy()
    y_pred = group["y_pred"].to_numpy()

    pooled_results.append({
        "model": model_name,
        "pathway": pathway,
        "R2": r2_score(y_true, y_pred),
        "RMSE": np.sqrt(mean_squared_error(y_true, y_pred)),
        "MAE": mean_absolute_error(y_true, y_pred),
        "Pearson": pearsonr(y_true, y_pred)[0],
        "Spearman": spearmanr(y_true, y_pred)[0]
    })

pooled_metrics_df = pd.DataFrame(pooled_results)

print("\nPOOLED OUT-OF-FOLD PERFORMANCE")
print(pooled_metrics_df.round(3))


# --------------------------------------------------------
# SAVE RESULTS
# --------------------------------------------------------

predictions_df.to_csv(
    "tissue_pathway_oof_predictions.csv",
    index=False
)

metrics_df.to_csv(
    "tissue_pathway_fold_metrics.csv",
    index=False
)

best_params_df.to_csv(
    "tissue_pathway_best_parameters.csv",
    index=False
)

summary.to_csv(
    "tissue_pathway_performance_summary.csv"
)

pooled_metrics_df.to_csv(
    "tissue_pathway_pooled_metrics.csv",
    index=False
)

print("\nFinished!")