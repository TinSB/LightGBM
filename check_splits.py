import itertools

import lightgbm as lgb
import numpy as np

rng = np.random.default_rng(7)
# few distinct values, so that every value gets its own bin
X = np.round(rng.normal(size=(5_000, 6)), 1)
y = 3 * X[:, 0] + 2 * X[:, 1] * X[:, 2] + rng.normal(size=len(X))
MIN_DATA = 20


def leaf_output(G, H, l1, l2, limit, smooth=0.0, parent=0.0):
    out = -np.sign(G) * np.maximum(np.abs(G) - l1, 0) / (H + l2)
    if limit > 0:
        out = np.clip(out, -limit, limit)
    return (out * H / smooth + parent) / (H / smooth + 1) if smooth > 0 else out


def leaf_gain(G, H, l1, l2, out):
    return -(2 * np.sign(G) * np.maximum(np.abs(G) - l1, 0) * out + (H + l2) * out**2)


def tree_error(node, idx, out, reg):
    """Largest error below this node: split not optimal, wrong gain, or wrong leaf value."""
    l1, l2, limit, smooth = reg
    g = -y[idx]
    G, H = g.sum(), len(idx)
    if "split_index" not in node:
        return abs(node["leaf_value"] - out)

    def children_gain(GL, HL):
        left = leaf_output(GL, HL, l1, l2, limit, smooth, out)
        right = leaf_output(G - GL, H - HL, l1, l2, limit, smooth, out)
        return leaf_gain(GL, HL, l1, l2, left) + leaf_gain(G - GL, H - HL, l1, l2, right), left, right

    best = -np.inf
    for j in range(X.shape[1]):
        order = np.argsort(X[idx, j], kind="stable")
        x, GL, HL = X[idx, j][order], np.cumsum(g[order]), np.arange(1, H + 1)
        ok = np.append(x[1:] != x[:-1], False) & (HL >= MIN_DATA) & (H - HL >= MIN_DATA)
        if ok.any():
            best = max(best, children_gain(GL[ok], HL[ok])[0].max())

    goes_left = X[idx, node["split_feature"]] <= node["threshold"]
    chosen, left, right = children_gain(g[goes_left].sum(), goes_left.sum())
    parent = leaf_gain(G, H, l1, l2, out)
    scale = abs(parent) + abs(chosen) + 1
    return max(
        (best - chosen) / scale,
        abs(chosen - parent - node["split_gain"]) / scale,
        tree_error(node["left_child"], idx[goes_left], left, reg),
        tree_error(node["right_child"], idx[~goes_left], right, reg),
    )


errors = []
for limit, l1, l2, smooth in itertools.product((0, 0.1, 0.3, 0.5, 1, 2, 5), (0, 30), (0, 10), (0, 5, 200)):
    params = {
        "objective": "regression",
        "device_type": "cuda",
        "max_delta_step": limit,
        "lambda_l1": l1,
        "lambda_l2": l2,
        "path_smooth": smooth,
        "learning_rate": 1.0,
        "boost_from_average": False,
        "min_data_in_leaf": MIN_DATA,
        "min_data_in_bin": 1,
        "verbose": -1,
    }
    tree = lgb.train(params, lgb.Dataset(X, y), num_boost_round=1).dump_model()["tree_info"][0]["tree_structure"]
    root_output = leaf_output(-y.sum(), len(y), l1, l2, limit)
    errors.append(tree_error(tree, np.arange(len(y)), root_output, (l1, l2, limit, smooth)))
print(
    f"{sum(e > 1e-5 for e in errors)} of {len(errors)} parameter combinations do not match, largest error {max(errors):.1e}"
)
