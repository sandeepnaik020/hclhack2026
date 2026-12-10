"""Save the noisy-type training sets used for bge fine-tuning.

Same procedure as noise_final.py (seed 42): flip RATE of `type` labels in TRAIN_POOL,
out-of-fold SHAP on the noisy labels, Set A = all noisy rows, Set B = shap_true > 0.
"""
import numpy as np
import pandas as pd

import config as C
from noise_experiment import LABEL, oof_shap

RATE = 0.3


def main():
    tr = pd.read_csv(C.TRAIN_POOL_CSV)
    rng = np.random.default_rng(C.SEED)
    y_clean = tr[LABEL].to_numpy()
    classes = np.unique(y_clean)
    flip = rng.random(len(y_clean)) < RATE
    y = y_clean.copy()
    y[flip] = [rng.choice(classes[classes != c]) for c in y_clean[flip]]
    tr["type_clean"], tr["type"], tr["flipped"] = y_clean, y, flip
    tr["shap_true"] = oof_shap(tr.text.tolist(), y, tr.family_id.to_numpy())
    tag = f"noise{int(RATE * 100)}"
    tr.to_csv(C.DATA / f"{tag}_A_all.csv", index=False)
    b = tr[tr.shap_true > 0]
    b.to_csv(C.DATA / f"{tag}_B_shap.csv", index=False)
    print(f"{tag}: A={len(tr)} rows ({flip.sum()} flipped) | B={len(b)} rows "
          f"({b.flipped.sum()} flipped left, {b.flipped.mean():.1%} noise)")


if __name__ == "__main__":
    main()
