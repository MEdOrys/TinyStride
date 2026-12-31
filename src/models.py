"""The 1D-CNN and the classical baselines."""
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler


def build_cnn(timesteps, channels, classes):
    from keras import layers, Sequential
    return Sequential([
        layers.Input((timesteps, channels)),
        layers.Conv1D(16, 5, padding="same"),
        layers.BatchNormalization(),
        layers.ReLU(),
        layers.MaxPooling1D(2),
        layers.Conv1D(32, 3, padding="same", activation="relu"),
        layers.GlobalAveragePooling1D(),
        layers.Dense(16, activation="relu"),
        layers.Dense(classes, activation="softmax"),
    ])


def cnn_macs(timesteps, channels, classes):
    """Multiply-accumulates for one inference (batch norm is folded into conv 1)."""
    return (timesteps * 5 * channels * 16 + (timesteps // 2) * 3 * 16 * 32
            + 32 * 16 + 16 * classes)


def baselines(seed):
    return {
        "Logistic Regression": make_pipeline(StandardScaler(), LogisticRegression(max_iter=5000)),
        "Random Forest": RandomForestClassifier(200, random_state=seed, n_jobs=1),
        "MLP": make_pipeline(StandardScaler(), MLPClassifier((32, 16), early_stopping=False,
                                                             max_iter=200, random_state=seed)),
    }


def baseline_parameters(model):
    m = model[-1] if hasattr(model, "steps") else model
    if hasattr(m, "estimators_"):
        return int(sum(t.tree_.node_count for t in m.estimators_))   # nodes, not weights
    if hasattr(m, "coefs_"):
        return int(sum(w.size for w in m.coefs_ + m.intercepts_))
    return int(m.coef_.size + m.intercept_.size)
