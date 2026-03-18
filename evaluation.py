# evaluation.py (GRU + CIC-IDS2017)
import numpy as np
import matplotlib.pyplot as plt
import os
import pickle

from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score
from tensorflow.keras.models import load_model

from preprocess_custom import load_dataset, clean_data, normalize_data, encode_labels, split_data
from sklearn.preprocessing import LabelEncoder
from tensorflow.keras.utils import to_categorical

# ---------------------------------------------------------
# Create folders for saving graphs
# ---------------------------------------------------------
os.makedirs("graphs/evaluation", exist_ok=True)


# ---------------------------------------------------------
# Evaluate Model
# ---------------------------------------------------------
def evaluate_model(model, X_test, y_test):
    """Evaluate model using accuracy, precision, recall, F1."""
    y_pred = model.predict(X_test, verbose=0)
    y_pred_cls = np.argmax(y_pred, axis=1)
    y_true = np.argmax(y_test, axis=1)

    return {
        "accuracy": accuracy_score(y_true, y_pred_cls),
        "precision": precision_score(y_true, y_pred_cls, average="weighted", zero_division=0),
        "recall": recall_score(y_true, y_pred_cls, average="weighted", zero_division=0),
        "f1_score": f1_score(y_true, y_pred_cls, average="weighted", zero_division=0),
    }


# ---------------------------------------------------------
# MAIN EXECUTION
# ---------------------------------------------------------
if __name__ == "__main__":

    print("\n🚀 Starting CIC-IDS2017 Evaluation for GRU Models...\n")

    # ---------------------------------------------------------
    # LOAD DATASET
    # ---------------------------------------------------------
    file_path = r"C:\Users\Ishita\OneDrive\Desktop\MAJOR-1\GRU-CIC-IDS2017\data\CICIDS2017_merged.csv"

    df = load_dataset(file_path)
    df = clean_data(df)
    df, target_column = encode_labels(df)   # 0=benign, 1=attack
    df = normalize_data(df)

    X_train_df, X_test_df, y_train_ser, y_test_ser = split_data(df, target_column)

    # Encode → One Hot
    le = LabelEncoder()
    y_test_int = le.fit_transform(y_test_ser)
    num_classes = len(le.classes_)
    y_test = to_categorical(y_test_int, num_classes)

    # GRU input shape
    X_test = X_test_df.values.astype(np.float32)
    X_test = X_test.reshape((X_test.shape[0], 1, X_test.shape[1]))

    # ---------------------------------------------------------
    # LOAD TRAINED MODELS
    # ---------------------------------------------------------
    centralized_model = load_model("output_files/centralized_model.h5")
    federated_model = load_model("output_files/global_federated_model.h5")

    print("✔ Loaded GRU Centralized & Federated Models\n")

    # ---------------------------------------------------------
    # EVALUATE MODELS
    # ---------------------------------------------------------
    central_eval = evaluate_model(centralized_model, X_test, y_test)
    fed_eval = evaluate_model(federated_model, X_test, y_test)

    # ---------------------------------------------------------
    # LOAD CENTRALIZED TRAINING HISTORY
    # ---------------------------------------------------------
    with open("output_files/centralized_history.pkl", "rb") as f:
        central_history = pickle.load(f)

    central_acc_epochs = central_history["accuracy"]A

    # ---------------------------------------------------------
    # LOAD FEDERATED HISTORY (from federated_history.pkl)
    # ---------------------------------------------------------
    with open("output_files/federated_history.pkl", "rb") as f:
        federated_history = pickle.load(f)

    # Extract round-wise accuracy
    round_acc = [entry["accuracy"] for entry in federated_history]

    print(f"✔ Loaded Federated Accuracy for {len(round_acc)} rounds\n")

    # ---------------------------------------------------------
    # 1. Centralized Accuracy Line Graph
    # ---------------------------------------------------------
    plt.figure(figsize=(8, 6))
    plt.plot(central_acc_epochs, marker="o", linewidth=2)
    plt.title("GRU Centralized Accuracy per Epoch (CIC-IDS2017)")
    plt.xlabel("Epoch")
    plt.ylabel("Accuracy")
    plt.grid(True)
    plt.text(len(central_acc_epochs)-1, central_acc_epochs[-1],
             f"{central_acc_epochs[-1]:.4f}", ha="center")
    plt.savefig("graphs/evaluation/centralized_accuracy.png")
    plt.close()

    # ---------------------------------------------------------
    # 2. Federated Accuracy Line Graph
    # ---------------------------------------------------------
    plt.figure(figsize=(8, 6))
    plt.plot(range(1, len(round_acc) + 1), round_acc, marker="o", linewidth=2)
    plt.title("Federated GRU Accuracy per Round (CIC-IDS2017)")
    plt.xlabel("Round")
    plt.ylabel("Accuracy")
    plt.grid(True)
    plt.text(len(round_acc), round_acc[-1], f"{round_acc[-1]:.4f}", ha="center")
    plt.savefig("graphs/evaluation/federated_accuracy.png")
    plt.close()

    # ---------------------------------------------------------
    # 3. Centralized PRF Bar Chart
    # ---------------------------------------------------------
    metrics = ["Precision", "Recall", "F1-Score"]
    central_values = [central_eval["precision"], central_eval["recall"], central_eval["f1_score"]]

    plt.figure(figsize=(10, 6))
    bars = plt.bar(metrics, central_values, color=["skyblue", "lightgreen", "salmon"])
    for bar, value in zip(bars, central_values):
        plt.text(bar.get_x()+bar.get_width()/2, value+0.005, f"{value:.4f}", ha="center")
    plt.title("Centralized GRU Precision, Recall & F1 (CIC-IDS2017)")
    plt.ylabel("Score")
    plt.savefig("graphs/evaluation/centralized_prf.png")
    plt.close()

    # ---------------------------------------------------------
    # 4. Federated PRF Bar Chart
    # ---------------------------------------------------------
    federated_values = [fed_eval["precision"], fed_eval["recall"], fed_eval["f1_score"]]

    plt.figure(figsize=(10, 6))
    bars = plt.bar(metrics, federated_values, color=["skyblue", "lightgreen", "salmon"])
    for bar, value in zip(bars, federated_values):
        plt.text(bar.get_x()+bar.get_width()/2, value+0.005, f"{value:.4f}", ha="center")
    plt.title("Federated GRU Precision, Recall & F1 (CIC-IDS2017)")
    plt.ylabel("Score")
    plt.savefig("graphs/evaluation/federated_prf.png")
    plt.close()

    # ---------------------------------------------------------
    # 5. Save evaluation_results.txt
    # ---------------------------------------------------------
    with open("evaluation_results.txt", "w") as f:
        f.write("CENTRALIZED GRU MODEL RESULTS:\n")
        f.write("-----------------------------------\n")
        for i, acc in enumerate(central_acc_epochs, 1):
            f.write(f"Epoch {i}: {acc:.4f}\n")
        f.write(f"\nFinal Centralized Accuracy = {central_acc_epochs[-1]:.4f}\n\n")

        f.write("FEDERATED GRU MODEL RESULTS:\n")
        f.write("-----------------------------------\n")
        for i, acc in enumerate(round_acc, 1):
            f.write(f"Round {i}: {acc:.4f}\n")
        f.write(f"\nFinal Federated Accuracy = {round_acc[-1]:.4f}\n")

    print("\n🎉 All CIC-IDS2017 GRU evaluation graphs & evaluation_results.txt generated successfully!\n")
