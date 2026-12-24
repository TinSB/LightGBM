import sys

import lightgbm as lgb
import numpy as np
from sklearn.metrics import roc_auc_score


def make_data(seed, n=200_000):
    rng = np.random.default_rng(seed)
    X = rng.normal(size=(n, 10))
    p = 1 / (1 + np.exp(-(-6.5 + X[:, 0] + 0.7 * X[:, 1] * X[:, 2])))
    return X, (rng.random(n) < p).astype(int)


for i in range(int(sys.argv[2])):
    X, y = make_data(100 + i)
    X_test, y_test = make_data(200 + i)
    train = lgb.Dataset(X, y)
    params = {
        "objective": "binary",
        "device_type": sys.argv[1],
        "max_delta_step": 1.0,
        "learning_rate": 0.1,
        "num_threads": 4,
        "verbose": -1,
    }
    history = {}
    bst = lgb.train(
        params,
        train,
        num_boost_round=100,
        valid_sets=[lgb.Dataset(X_test, y_test, reference=train)],
        callbacks=[lgb.record_evaluation(history)],
    )
    log_loss = history["valid_0"]["binary_logloss"][-1]
    print(f"dataset {i}: log loss {log_loss:.4f}, AUC {roc_auc_score(y_test, bst.predict(X_test)):.3f}")
