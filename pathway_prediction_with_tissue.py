import copy

import pandas as pd
import torch
import matplotlib.pyplot as plt
import torch.nn as nn
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score
from torch.utils.data import Dataset

from torch_geometric.nn import SAGEConv, global_mean_pool
from torch_geometric.nn import GlobalAttention

from torch_geometric.loader import DataLoader
import numpy as np
import json

with open("pretraining_fold_splits.json", "r") as f:
    fold_splits = json.load(f)

gene_to_idx_plasma = pd.read_csv('PR80_30/gene_to_idx_400_plasma.csv')
gene_to_idx_tissue = pd.read_csv('PR80_30/gene_to_idx_400_tissue.csv')


graphs_plasma = torch.load("PR80_30/proteins_graphs_400_plasma.pt", weights_only=False)
graphs_tissue = torch.load("PR80_30/proteins_graphs_400_tissue.pt", weights_only=False)

tissue_dict = {
    g.patient_id:g
    for g in graphs_tissue
}


#graphs_tissue = torch.load("PR80_30/proteins_graphs_400_tissue.pt", weights_only=False)

##Load tissue pathway scores and select targets
tissue_pathway_scores = pd.read_csv('PR80_30/tissue_pathway_scores.csv')
target_pathway_names = ['REACTOME_EXTRACELLULAR_MATRIX_ORGANIZATION', 'REACTOME_DEGRADATION_OF_THE_EXTRACELLULAR_MATRIX', 'REACTOME_INTEGRIN_CELL_SURFACE_INTERACTIONS',
                   'REACTOME_NON_INTEGRIN_MEMBRANE_ECM_INTERACTIONS']
#target_pathway_names = ['REACTOME_INTEGRIN_CELL_SURFACE_INTERACTIONS']

tissue_pathway_scores = tissue_pathway_scores.set_index('Name')
target_pathway_scores = tissue_pathway_scores[target_pathway_names]
import seaborn as sns
import matplotlib.pyplot as plt
import numpy as np

# # Calculate correlations
# correlation_matrix = target_pathway_scores.corr(method='pearson')
#
# # Plot
# plt.figure(figsize=(9, 7))
#
# sns.heatmap(
#     correlation_matrix,
#     annot=True,
#     fmt='.2f',
#     cmap='coolwarm',
#     vmin=-1,
#     vmax=1,
#     center=0,
#     square=True,
#     linewidths=0.5
# )
#
# plt.title('Correlation between tissue pathway scores')
# plt.xticks(rotation=45, ha='right')
# plt.yticks(rotation=0)
# plt.tight_layout()
# plt.show()

patients = np.array(sorted(
    set(tissue_dict.keys()) &
    set(target_pathway_scores.index)
))
print("Number of patients:", len(patients))
print("Unique patients:", len(set(patients)))

print(
    "Missing target values:",
    target_pathway_scores.loc[
        patients, target_pathway_names
    ].isna().sum()
)
print(target_pathway_scores.head())
print(target_pathway_scores.shape)

dataframe = []
print(len(patients))
for patient in patients:

    graph = tissue_dict[patient]

    target = tissue_pathway_scores.loc[patient, target_pathway_names].values
    dataframe.append({
        'patient': patient,
        'tissue': graph,
        'target': target,
    })

print(dataframe)

# for pathway in target_pathway_scores:
#     plt.hist(target_pathway_scores[pathway])
#     plt.title(pathway)
#     plt.xlabel('Pathway score')
#     plt.ylabel('Frequency')
#     plt.show()



class GetData(Dataset):
    def __init__(
        self,
        patients,
        tissue_graphs,
        pathways
    ):

        self.patients = list(patients)
        self.tissue_graphs = tissue_graphs
        self.pathways = pathways


    def __len__(self):

        return len(self.patients)


    def __getitem__(self, idx):

        patient = self.patients[idx]

        tissue = self.tissue_graphs[patient]

        target = self.pathways.loc[
            patient, target_pathway_names
        ].to_numpy(dtype=np.float32)

        return tissue, patient, torch.tensor(target)



class GraphEncoder_Tissue(nn.Module):

    def __init__(self, hidden_dim=64):

        super().__init__()

        self.conv1 = SAGEConv(
                        1,
                        hidden_dim
                    )

        self.conv2 = SAGEConv(
                        hidden_dim,
                        hidden_dim
                    )



        # self.pool = GlobalAttention(
        #     gate_nn=nn.Sequential(
        #         nn.Linear(hidden_dim,32),
        #         nn.ReLU(),
        #         nn.Linear(32,1)
        #     )
        # )



    def forward(self,x,edge_index,batch):

        x= self.conv1(
            x,
            edge_index
        )

        x = torch.relu(x)


        x = self.conv2(
            x,
            edge_index
        )

        x = torch.relu(x)

        # x = self.pool(x, batch)

        x = global_mean_pool(
            x,
            batch
        )
        # x= self.mlp(x)

        return x

class Tissue_Pathway_Predictor(nn.Module):
    def __init__(self,
                 encoder):
        super().__init__()

        self.encoder = encoder
        # self.projector = projector

        # Freeze pretrained modules
        self.encoder.requires_grad_(False)
        self.encoder.conv2.requires_grad_(True)

        # self.projector.requires_grad_(False)

        self.predictor = nn.Sequential(
            nn.Linear(64, 64),
            nn.ReLU(),
            nn.Dropout(0.2),
            nn.Linear(64, 1)
        )

    def forward(self,tissue):
        # with torch.no_grad():
        x = self.encoder(tissue.x, tissue.edge_index,tissue.batch)
        # z = self.projector(x)
        return self.predictor(x)

    def train(self, mode=True):
        # Prevent parent train() calls from enabling training mode
        # in the frozen pretrained modules.
        super().train(mode)
        #Keep frozen layers in evaluation mode
        self.encoder.conv1.eval()
        # self.encoder.pool.eval()

        #Allow conv2 to follow training mode
        self.encoder.conv2.train(mode)
        # self.encoder.train(mode)
        # self.encoder.eval()
        # self.projector.eval()
        return self
def extract_embeddings(encoder, loader, device):

    encoder.eval()

    all_embeddings = []
    all_targets = []
    all_patient_ids = []

    with torch.no_grad():

        for tissue, patient_ids, targets in loader:

            tissue = tissue.to(device)

            embeddings = encoder(
                tissue.x,
                tissue.edge_index,
                tissue.batch
            )

            all_embeddings.append(embeddings.cpu().numpy())
            all_targets.append(targets.numpy())
            all_patient_ids.extend(list(patient_ids))

    X = np.concatenate(all_embeddings, axis=0)
    y = np.concatenate(all_targets, axis=0)

    return X, y, all_patient_ids

def get_regression_models():

    # Ridge regression
    ridge = TransformedTargetRegressor(
        regressor=Pipeline([
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
            ("model", Ridge(solver="svd"))
        ]),
        transformer=StandardScaler()
    )

    ridge_params = {
        "regressor__model__alpha": np.logspace(0, 5, 15)
    }

    # Elastic Net
    elastic_net = TransformedTargetRegressor(
        regressor=Pipeline([
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
            ("model", MultiOutputRegressor(
                ElasticNet(max_iter=50000, tol=1e-4)
            ))
        ]),
        transformer=StandardScaler()
    )

    elastic_net_params = {
        "regressor__model__estimator__alpha": np.logspace(-3, 2, 10),
        "regressor__model__estimator__l1_ratio": [
            0.1, 0.3, 0.5, 0.7, 0.9, 1.0
        ]
    }

    return {
        "Ridge": (ridge, ridge_params),
        "ElasticNet": (elastic_net, elastic_net_params)
    }
def calculate_metrics(y_true, y_pred):

    metrics = {
        "MAE": mean_absolute_error(y_true, y_pred),
        "RMSE": np.sqrt(mean_squared_error(y_true, y_pred)),
        "R2": r2_score(y_true, y_pred)
    }

    # Correlations are undefined for constant arrays
    if np.std(y_true) > 0 and np.std(y_pred) > 0:
        metrics["Pearson"] = pearsonr(y_true, y_pred)[0]
        metrics["Spearman"] = spearmanr(y_true, y_pred).statistic
    else:
        metrics["Pearson"] = np.nan
        metrics["Spearman"] = np.nan

    return metrics

def training_loop_1():

    device = "cuda" if torch.cuda.is_available() else "cpu"

    # Store out-of-fold predictions separately for each model
    model_names = ["Ridge", "ElasticNet", "Mean baseline"]

    oof_predictions = {
        model: {} for model in model_names
    }

    oof_actuals = {}

    fold_metrics = []
    best_params = []

    regression_models = get_regression_models()

    # --------------------------------------------------
    # OUTER CROSS-VALIDATION
    # --------------------------------------------------

    for fold in range(5):

        split = fold_splits[str(fold)]

        print(f"\n{'=' * 60}")
        print(f"Fold {fold + 1}/5")
        print(f"{'=' * 60}")

        train_patients = [
            p for p in split["train_patients"]
            if p in patients
        ]

        val_patients = [
            p for p in split["val_patients"]
            if p in patients
        ]

        print(
            f"Train patients: {len(train_patients)} | "
            f"Validation patients: {len(val_patients)}"
        )

        # --------------------------------------------------
        # LOAD THE FOLD-SPECIFIC PRETRAINED ENCODER
        # --------------------------------------------------

        tissue_encoder = GraphEncoder_Tissue()

        tissue_encoder.load_state_dict(
            torch.load(
                f"best_plasma_encoder_{fold}.pt",
                map_location=device,
                weights_only=True
            )
        )

        tissue_encoder = tissue_encoder.to(device)

        # Freeze the entire encoder
        tissue_encoder.requires_grad_(False)
        tissue_encoder.eval()

        # --------------------------------------------------
        # CREATE DATA LOADERS
        # --------------------------------------------------

        train_dataset = GetData(
            train_patients,
            tissue_dict,
            target_pathway_scores
        )

        val_dataset = GetData(
            val_patients,
            tissue_dict,
            target_pathway_scores
        )

        # No shuffling: preserve patient order
        train_loader = DataLoader(
            train_dataset,
            batch_size=16,
            shuffle=False,
            drop_last=False
        )

        val_loader = DataLoader(
            val_dataset,
            batch_size=16,
            shuffle=False,
            drop_last=False
        )

        # --------------------------------------------------
        # EXTRACT FROZEN EMBEDDINGS
        # --------------------------------------------------

        X_train, y_train, train_ids = extract_embeddings(
            tissue_encoder,
            train_loader,
            device
        )

        X_val, y_val, val_ids = extract_embeddings(
            tissue_encoder,
            val_loader,
            device
        )

        print("Training embedding shape:", X_train.shape)
        print("Validation embedding shape:", X_val.shape)

        # Check that the extracted patient order is correct
        assert train_ids == train_patients
        assert val_ids == val_patients

        # Store actual validation targets
        for patient, actual in zip(val_ids, y_val):
            oof_actuals[str(patient)] = actual

        # --------------------------------------------------
        # INNER CROSS-VALIDATION
        # --------------------------------------------------

        inner_cv = KFold(
            n_splits=4,
            shuffle=True,
            random_state=42 + fold
        )

        inner_splits = list(inner_cv.split(X_train))

        # --------------------------------------------------
        # RIDGE AND ELASTIC NET
        # --------------------------------------------------

        for model_name, (model, param_grid) in regression_models.items():

            print(f"\nTraining {model_name}...")

            search = GridSearchCV(
                estimator=model,
                param_grid=param_grid,
                scoring="r2",
                cv=inner_splits,
                refit=True,
                n_jobs=-1
            )

            search.fit(X_train, y_train)

            val_predictions = search.predict(X_val)

            # Ensure predictions have shape (n_patients, n_pathways)
            val_predictions = np.asarray(val_predictions).reshape(
                len(val_patients),
                len(target_pathway_names)
            )

            print("Best parameters:", search.best_params_)

            best_params.append({
                "fold": fold,
                "model": model_name,
                "best_params": search.best_params_,
                "inner_cv_R2": search.best_score_
            })

            # Store OOF predictions
            for patient, prediction in zip(val_ids, val_predictions):
                oof_predictions[model_name][str(patient)] = prediction

            # Fold-level metrics
            for j, pathway in enumerate(target_pathway_names):

                metrics = calculate_metrics(
                    y_val[:, j],
                    val_predictions[:, j]
                )

                fold_metrics.append({
                    "fold": fold,
                    "model": model_name,
                    "pathway": pathway,
                    **metrics
                })

                print(
                    f"{pathway} | "
                    f"R2: {metrics['R2']:.3f} | "
                    f"RMSE: {metrics['RMSE']:.4f} | "
                    f"MAE: {metrics['MAE']:.4f}"
                )

        # --------------------------------------------------
        # MEAN BASELINE
        # --------------------------------------------------

        print("\nCalculating mean baseline...")

        # Predict the training-fold mean for each pathway
        baseline_mean = np.mean(y_train, axis=0)

        baseline_predictions = np.tile(
            baseline_mean,
            (len(val_patients), 1)
        )

        for patient, prediction in zip(val_ids, baseline_predictions):
            oof_predictions["Mean baseline"][str(patient)] = prediction

        for j, pathway in enumerate(target_pathway_names):

            metrics = calculate_metrics(
                y_val[:, j],
                baseline_predictions[:, j]
            )

            fold_metrics.append({
                "fold": fold,
                "model": "Mean baseline",
                "pathway": pathway,
                **metrics
            })

            print(
                f"{pathway} | "
                f"R2: {metrics['R2']:.3f} | "
                f"RMSE: {metrics['RMSE']:.4f} | "
                f"MAE: {metrics['MAE']:.4f}"
            )

    # --------------------------------------------------
    # OVERALL OUT-OF-FOLD METRICS
    # --------------------------------------------------

    metrics = []

    for model_name in model_names:

        for j, pathway in enumerate(target_pathway_names):

            actual = np.array([
                oof_actuals[str(p)][j]
                for p in patients
            ])

            predicted = np.array([
                oof_predictions[model_name][str(p)][j]
                for p in patients
            ])

            model_metrics = calculate_metrics(actual, predicted)

            metrics.append({
                "model": model_name,
                "pathway": pathway,
                **model_metrics
            })

    metrics_df = pd.DataFrame(metrics)
    fold_metrics_df = pd.DataFrame(fold_metrics)
    best_params_df = pd.DataFrame(best_params)

    # --------------------------------------------------
    # COLLECT PREDICTIONS
    # --------------------------------------------------

    predictions_df = pd.DataFrame({
        "patient": patients
    })

    for j, pathway in enumerate(target_pathway_names):

        predictions_df[f"{pathway}_actual"] = [
            oof_actuals[str(p)][j]
            for p in patients
        ]

        for model_name in model_names:

            predictions_df[
                f"{pathway}_{model_name}_predicted"
            ] = [
                oof_predictions[model_name][str(p)][j]
                for p in patients
            ]

    # --------------------------------------------------
    # PRINT RESULTS
    # --------------------------------------------------

    print("\nOverall out-of-fold metrics:")
    print(metrics_df.to_string(index=False))

    print("\nMetrics by fold:")
    print(fold_metrics_df.to_string(index=False))

    print("\nBest hyperparameters:")
    print(best_params_df.to_string(index=False))

    # --------------------------------------------------
    # PLOT PREDICTIONS
    # --------------------------------------------------

    n_pathways = len(target_pathway_names)

    fig, axes = plt.subplots(
        len(model_names),
        n_pathways,
        figsize=(5 * n_pathways, 4 * len(model_names)),
        squeeze=False
    )

    for row, model_name in enumerate(model_names):

        for j, pathway in enumerate(target_pathway_names):

            actual = np.array([
                oof_actuals[str(p)][j]
                for p in patients
            ])

            predicted = np.array([
                oof_predictions[model_name][str(p)][j]
                for p in patients
            ])

            ax = axes[row, j]

            ax.scatter(actual, predicted, alpha=0.8)

            low = min(actual.min(), predicted.min())
            high = max(actual.max(), predicted.max())

            ax.plot(
                [low, high],
                [low, high],
                linestyle="--"
            )

            result = metrics_df[
                (metrics_df["model"] == model_name) &
                (metrics_df["pathway"] == pathway)
            ].iloc[0]

            ax.set_title(
                f"{model_name}\n"
                f"{pathway.replace('REACTOME_', '').replace('_', ' ')}"
            )

            ax.set_xlabel("Actual tissue pathway score")
            ax.set_ylabel("Predicted tissue pathway score")

            ax.text(
                0.05, 0.95,
                f"MAE = {result['MAE']:.3f}\n"
                f"RMSE = {result['RMSE']:.3f}\n"
                f"R² = {result['R2']:.3f}",
                transform=ax.transAxes,
                va="top"
            )

    plt.tight_layout()
    plt.show()

    return (
        metrics_df,
        fold_metrics_df,
        predictions_df,
        best_params_df
    )
def training_loop():
    device = "cuda" if torch.cuda.is_available() else "cpu"
    all_metrics = []
    all_fold_metrics = []
    all_history = []

    # Store predictions for all pathways
    predictions_df = pd.DataFrame({
        "patient": patients
    })

    for pathway_name in target_pathway_names:
        print(f"\n{'#' * 70}")
        print(f"TARGET PATHWAY: {pathway_name}")
        print(f"{'#' * 70}")
        # Collect predictions once per patient, out of fold
        oof_predictions = {}
        oof_actuals = {}
        fold_metrics = []
        history = []

        for fold in range(5):
            split = fold_splits[str(fold)]

            print(f"\nFold {fold}/5")

            train_losses = []
            val_losses = []
            train_patients = [
                p for p in split["train_patients"]
                if p in patients
            ]

            val_patients = [
                p for p in split["val_patients"]
                if p in patients
            ]
            print(
                f"Fold {fold}: train={len(train_patients)}, "
                f"val={len(val_patients)}"
            )

            train_dataset = GetData(
                train_patients,
                tissue_dict,
                target_pathway_scores[[pathway_name]]
            )

            val_dataset = GetData(
                val_patients,
                tissue_dict,
               target_pathway_scores[[pathway_name]]
            )

            train_loader = DataLoader(
                train_dataset,
                batch_size=16,
                shuffle=True,
                drop_last=False
            )

            val_loader = DataLoader(
                val_dataset,
                batch_size=16,
                shuffle=False,
                drop_last=False
            )
            tissue_encoder = GraphEncoder_Tissue()
            tissue_encoder.load_state_dict(
                torch.load(
                    f'best_tissue_encoder_{fold}.pt',
                    map_location=device,
                    weights_only=True
                )
            )

            # projector = ProjectionHead_Shared()
            # projector.load_state_dict(
            #     torch.load(
            #         f'best_shared_projector_{fold}.pt',
            #         map_location=device,
            #         weights_only=True
            #     )
            # )

            predictor = Tissue_Pathway_Predictor(tissue_encoder).to(device)

            criterion = nn.MSELoss()

            # optimizer = torch.optim.Adam(predictor.predictor.parameters(), lr=1e-4)
            optimizer = torch.optim.AdamW([
                {
                    "params": predictor.encoder.conv2.parameters(),
                    "lr": 1e-5
                },
                {
                    "params": predictor.predictor.parameters(),
                    "lr": 1e-4
                }
            ], weight_decay=3e-5)
            scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
                optimizer,
                mode="min",
                factor=0.5,
                patience=3
            )

            epochs = 60
            best_val_loss = float("inf")
            best_val_preds = None
            best_val_targets = None
            best_val_ids = None

            for epoch in range(epochs):
                train_batch_losses = []
                predictor.train()
                for tissue, patient, target in train_loader:
                    optimizer.zero_grad()

                    pred = predictor(tissue)

                    pred = pred.reshape_as(target)


                    loss = criterion(pred, target)
                    loss.backward()

                    optimizer.step()
                    train_batch_losses.append(loss.item())

                epoch_train_loss = float(np.mean(train_batch_losses))
                train_losses.append(epoch_train_loss)


                ##### Validation

                predictor.eval()
                val_batch_losses = []
                val_preds = []
                val_targets = []
                val_ids = []
                with torch.no_grad():
                    for tissue, patient_ids, target in val_loader:
                        pred = predictor(tissue).reshape_as(target)
                        # print(f'Val Pred shape: {pred.shape}')
                        # print(f'Val Target shape: {target.shape}')

                        val_batch_losses.append(
                            criterion(pred, target).item()
                        )

                        val_preds.append(pred.cpu().numpy())
                        val_targets.append(target.cpu().numpy())
                        val_ids.extend(list(patient_ids))

                    val_preds_np = np.concatenate(val_preds, axis=0)
                    val_targets_np = np.concatenate(val_targets, axis=0)
                    epoch_val_loss = float(np.mean(val_batch_losses))

                    scheduler.step(epoch_val_loss)

                    # Save best model using validation loss
                    if epoch_val_loss < best_val_loss:
                        best_val_loss = epoch_val_loss

                        # Save validation predictions from this best epoch
                        best_val_preds = np.concatenate(val_preds, axis=0)
                        best_val_targets = np.concatenate(val_targets, axis=0)
                        best_val_ids = list(val_ids)

                    history.append({
                        "pathway": pathway_name,
                        "fold": fold,
                        "epoch": epoch + 1,
                        "train_loss": epoch_train_loss,
                        "val_loss": epoch_val_loss,
                        "lr": optimizer.param_groups[0]["lr"]
                    })

                    if (epoch + 1) % 10 == 0 or epoch == 0:
                        print(
                            f"Epoch {epoch + 1:03d}/{epochs} | "
                            f"Train MSE: {epoch_train_loss:.4f} | "
                            f"Val MSE: {epoch_val_loss:.4f} | "
                            f"LR: {optimizer.param_groups[0]['lr']:.2e}"

                            )
                        # val_targets_np = np.concatenate(val_targets, axis=0)
                        # val_preds_np = np.concatenate(val_preds, axis=0)


            print(f"Best validation MSE: {best_val_loss:.4f}")
            #

            for patient, actual, prediction in zip(
                    best_val_ids,
                    best_val_targets,
                    best_val_preds
            ):
                key = str(patient)

                oof_actuals[key] = float(actual[0])
                oof_predictions[key] = float(prediction[0])

                # --------------------------------------------------
                # FOLD-LEVEL METRICS
                # --------------------------------------------------

            y_true = best_val_targets[:, 0]
            y_pred = best_val_preds[:, 0]

            fold_result = {
                "pathway": pathway_name,
                "fold": fold,
                "MAE": mean_absolute_error(y_true, y_pred),
                "RMSE": np.sqrt(
                    mean_squared_error(y_true, y_pred)
                ),
                "MSE": mean_squared_error(y_true, y_pred),
                "R2": r2_score(y_true, y_pred)
            }

            fold_metrics.append(fold_result)

            print(
                f"Fold {fold} | "
                f"MAE: {fold_result['MAE']:.4f} | "
                f"RMSE: {fold_result['RMSE']:.4f} | "
                f"R2: {fold_result['R2']:.4f}"
            )

            # ==================================================
            # OVERALL OUT-OF-FOLD METRICS
            # ==================================================

        actual = np.array([
            oof_actuals[str(p)]
            for p in patients
        ])

        predicted = np.array([
            oof_predictions[str(p)]
            for p in patients
        ])

        overall_result = {
            "pathway": pathway_name,
            "MAE": mean_absolute_error(actual, predicted),
            "RMSE": np.sqrt(
                mean_squared_error(actual, predicted)
            ),
            "MSE": mean_squared_error(actual, predicted),
            "R2": r2_score(actual, predicted)
        }

        all_metrics.append(overall_result)
        all_fold_metrics.extend(fold_metrics)
        all_history.extend(history)

        # --------------------------------------------------
        # STORE PREDICTIONS
        # --------------------------------------------------

        predictions_df[f"{pathway_name}_actual"] = [
            oof_actuals[str(p)]
            for p in patients
        ]

        predictions_df[f"{pathway_name}_predicted"] = [
            oof_predictions[str(p)]
            for p in patients
        ]

        # --------------------------------------------------
        # PRINT RESULTS
        # --------------------------------------------------

        print("\nOverall OOF results:")
        print(pd.DataFrame([overall_result]).to_string(index=False))

        print("\nMetrics by fold:")
        print(pd.DataFrame(fold_metrics).to_string(index=False))

        # --------------------------------------------------
        # PLOT PREDICTIONS
        # --------------------------------------------------

        plt.figure(figsize=(6, 6))

        plt.scatter(actual, predicted, alpha=0.8)

        low = min(actual.min(), predicted.min())
        high = max(actual.max(), predicted.max())

        plt.plot(
            [low, high],
            [low, high],
            linestyle="--"
        )

        plt.xlabel("Actual tissue pathway score")
        plt.ylabel("Predicted tissue pathway score")

        plt.title(
            pathway_name.replace("REACTOME_", "").replace("_", " ")
        )

        plt.text(
            0.05, 0.95,
            f"MAE = {overall_result['MAE']:.3f}\n"
            f"RMSE = {overall_result['RMSE']:.3f}\n"
            f"R² = {overall_result['R2']:.3f}",
            transform=plt.gca().transAxes,
            va="top"
        )

        plt.tight_layout()
        plt.show()

        print(f"\nFinished pathway: {pathway_name}")

        # ==================================================
        # COMBINE RESULTS FROM ALL PATHWAYS
        # ==================================================

    metrics_df = pd.DataFrame(all_metrics)
    fold_metrics_df = pd.DataFrame(all_fold_metrics)
    history_df = pd.DataFrame(all_history)

    print("\n" + "=" * 70)
    print("FINAL RESULTS: ALL PATHWAYS")
    print("=" * 70)

    print(metrics_df.to_string(index=False))

    return (
        metrics_df,
        fold_metrics_df,
        predictions_df,
        history_df
    )


metrics_df, fold_metrics_df, predictions_df, history_df = training_loop()
#
