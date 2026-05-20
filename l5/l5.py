from __future__ import annotations
from pathlib import Path
import pickle

import numpy as np
import pandas as pd
from matplotlib import pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier, plot_tree

np.random.seed(1)

FEATURE_COLUMNS = ["pclass","gender","age","sibsp","parch","fare","embarked_C","embarked_Q","embarked_S"]
TARGET_COLUMN = "survived"


# Q1
def load_titanic_data(data_path: str):
    return pd.read_csv(data_path)


def preprocess_data(df):
    X = df[FEATURE_COLUMNS]
    y = df[TARGET_COLUMN]
    return X,y


# Q2
def create_train_test_split(X,y,test_size=0.2):
    return train_test_split(X,y,test_size=test_size,stratify=y,random_state=1)


# Q3 & Q4
def train_decision_tree(X_train,y_train,max_depth=None):
    model = DecisionTreeClassifier(max_depth=max_depth,random_state=1)
    model.fit(X_train,y_train)
    return model


def plot_decision_tree(model,feature_names,class_names=None,save_path="plots/tree_depth3.png"):
    plt.figure(figsize=(20,10))
    plot_tree(model,feature_names=feature_names,class_names=class_names,filled=True)
    plt.title("Decision Tree Visualization")

    save_path = Path(save_path)
    save_path.parent.mkdir(parents=True,exist_ok=True)

    plt.savefig(save_path)
    plt.close()


def top_k_features(model,feature_names,k=2):
    imp = model.feature_importances_
    feats = list(zip(feature_names,imp))
    feats.sort(key=lambda x:(-x[1],x[0]))
    return feats[:k]


def evaluate_model(model,X_train,y_train,X_test,y_test,feature_names):
    train_acc = model.score(X_train,y_train)
    test_acc = model.score(X_test,y_test)
    depth = model.get_depth()
    top_feats = top_k_features(model,feature_names,2)

    return {
        "model":model,
        "train_accuracy":train_acc,
        "test_accuracy":test_acc,
        "depth":depth,
        "top_2_features":top_feats
    }


# Q5
def flip_label(lab,p_noise,rng):
    if rng.random() < p_noise:
        return 1 - lab
    return lab


def add_label_noise(y_train,p_noise=0.1,seed=42):
    rng = np.random.default_rng(seed)
    return y_train.apply(lambda x:flip_label(x,p_noise,rng))


# Q6
def run_noise_experiment(X_train,y_train,X_test,y_test,feature_names,p_noise=0.1,seed=42):
    noisy = add_label_noise(y_train,p_noise,seed)
    model = train_decision_tree(X_train,noisy)

    summary = evaluate_model(model,X_train,noisy,X_test,y_test,feature_names)
    summary["noisy_labels"] = noisy
    summary["model"] = model
    return summary


# Q8
def depth_accuracy_curve(X_train,y_train,X_test,y_test,depth_values):
    train_accs = []
    test_accs = []

    for d in depth_values:
        model = train_decision_tree(X_train,y_train,max_depth=d)
        train_accs.append(model.score(X_train,y_train))
        test_accs.append(model.score(X_test,y_test))

    return depth_values,train_accs,test_accs


def save_model(model,model_path):
    model_path = Path(model_path)
    model_path.parent.mkdir(parents=True,exist_ok=True)
    with model_path.open("wb") as f:
        pickle.dump(model,f)


def print_summary_block(title,summary):
    print("\n"+"="*60)
    print(title)
    print("="*60)
    for k,v in summary.items():
        if k not in {"model","noisy_labels"}:
            print(f"{k}: {v}")


def main():
    dataset_path = Path(__file__).parent / "Titanic.csv"
    model_dir = Path(__file__).parent / "saved_models"
    plot_dir = Path(__file__).parent / "plots"

    try:
        model_dir.mkdir(parents=True,exist_ok=True)
        plot_dir.mkdir(parents=True,exist_ok=True)

        df = load_titanic_data(str(dataset_path))
        X,y = preprocess_data(df)

        X_train,X_test,y_train,y_test = create_train_test_split(X,y)

        # Q3
        base_model = train_decision_tree(X_train,y_train)
        save_model(base_model,model_dir/"decision_tree_baseline.pkl")

        base_summary = evaluate_model(base_model,X_train,y_train,X_test,y_test,list(X.columns))
        print_summary_block("Baseline Decision Tree",base_summary)

        # Q4
        depth3_model = train_decision_tree(X_train,y_train,max_depth=3)
        save_model(depth3_model,model_dir/"decision_tree_depth3.pkl")

        depth3_summary = evaluate_model(depth3_model,X_train,y_train,X_test,y_test,list(X.columns))
        print_summary_block("Decision Tree with max_depth=3",depth3_summary)

        plot_decision_tree(depth3_model,list(X.columns),["Not Survived","Survived"],plot_dir/"tree_depth3.png")

        # Q6
        noisy_summary = run_noise_experiment(X_train,y_train,X_test,y_test,list(X.columns),0.1,1)
        save_model(noisy_summary["model"],model_dir/"clf_noisy.pkl")

        print_summary_block("Decision Tree on Noisy Labels",
            {k:v for k,v in noisy_summary.items() if k not in {"model","noisy_labels"}})

        # Q7 print
        print("\n"+"="*80)
        print("Q7 Repeated Noise Experiments")
        print("="*80)
        print("Seed | Train Accuracy | Test Accuracy | Depth | Top Feature 1 | Top Feature 2")
        print("-"*80)

        for seed in range(5):
            s = run_noise_experiment(X_train,y_train,X_test,y_test,list(X.columns),0.1,seed)
            print(f"{seed:^4} | {s['train_accuracy']:^14.4f} | {s['test_accuracy']:^13.4f} | {s['depth']:^5} | {s['top_2_features'][0][0]:^13} | {s['top_2_features'][1][0]:^13}")

        # Q8
        depths = list(range(3,11))
        d,tr,te = depth_accuracy_curve(X_train,y_train,X_test,y_test,depths)

        plt.figure(figsize=(10,5))
        plt.plot(d,tr,marker="o",label="Train Accuracy")
        plt.plot(d,te,marker="s",label="Test Accuracy")
        plt.xlabel("max_depth")
        plt.ylabel("Accuracy")
        plt.title("Decision Tree Accuracy vs max_depth")
        plt.xticks(d)
        plt.grid(alpha=0.3)
        plt.legend()
        plt.tight_layout()
        plt.savefig(plot_dir/"accuracy_vs_depth.png")
        plt.close()

        print("\nscript executed successfully.")

    except FileNotFoundError:
        print("Dataset not found")


if __name__ == "__main__":
    main()