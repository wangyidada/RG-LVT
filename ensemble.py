import os

import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler


def merge_prediction_csvs(csv_files, id_column="ID", label_column="label"):
    if len(csv_files) != 3:
        raise ValueError("Exactly three prediction CSV files are required.")

    pred_columns = ["pred_main", "pred_pos", "pred_neg"]
    merged = pd.read_csv(csv_files[0]).rename(columns={"pred": pred_columns[0]})

    for csv_file, pred_column in zip(csv_files[1:], pred_columns[1:]):
        current = pd.read_csv(csv_file)[[id_column, label_column, "pred"]]
        current = current.rename(columns={"pred": pred_column})
        merged = merged.merge(current[[id_column, pred_column]], on=id_column, how="inner")

    ids = merged[id_column].values.tolist()
    features = merged[pred_columns].values
    labels = merged[label_column].values.tolist()
    return ids, features, labels


def build_lr_model(features, labels, random_state=42):
    model = Pipeline([
        ("scaler", StandardScaler()),
        ("classifier", LogisticRegression(
            C=1.0,
            penalty="l2",
            solver="liblinear",
            class_weight="balanced",
            random_state=random_state,
            max_iter=1000,
        )),
    ])

    model.fit(features, labels)
    pred_prob = model.predict_proba(features)[:, 1]
    auc = roc_auc_score(labels, pred_prob)

    classifier = model.named_steps["classifier"]
    print("LR ensemble coefficients:", classifier.coef_)
    print("LR ensemble intercept:", classifier.intercept_)
    print("Training AUC:", auc)
    return model


def predict_with_lr_model(csv_files, model):
    ids, features, labels = merge_prediction_csvs(csv_files)
    pred_prob = model.predict_proba(features)[:, 1]
    return ids, labels, pred_prob


def find_branch_prediction_files(folder, key):
    names = [name for name in os.listdir(folder) if key in name and name.endswith(".csv")]
    main_file = [name for name in names if "pos" not in name and "neg" not in name][0]
    pos_file = [name for name in names if "pos" in name][0]
    neg_file = [name for name in names if "neg" in name][0]
    return [os.path.join(folder, name) for name in [main_file, pos_file, neg_file]]


def save_predictions(result, output_path):
    ids, labels, pred_prob = result
    output = pd.DataFrame({"ID": ids, "label": labels, "pred": pred_prob})
    output.drop_duplicates(subset=["ID"], keep="first", inplace=True)
    output.to_csv(output_path, index=False)
    print(f"Saved ensemble predictions to: {output_path}")


def run():
    prediction_folder = r"./outputs/predictions"
    output_folder = r"./outputs/ensemble"
    os.makedirs(output_folder, exist_ok=True)

    train_files = find_branch_prediction_files(prediction_folder, "Internal_test")
    _, train_features, train_labels = merge_prediction_csvs(train_files)
    lr_model = build_lr_model(train_features, train_labels)

    dataset_keys = ["cv", "Internal_test"]
    output_names = ["Training", "Internal_test"]

    for key, output_name in zip(dataset_keys, output_names):
        csv_files = find_branch_prediction_files(prediction_folder, key)
        result = predict_with_lr_model(csv_files, lr_model)
        save_predictions(result, os.path.join(output_folder, output_name + ".csv"))


if __name__ == "__main__":
    run()
