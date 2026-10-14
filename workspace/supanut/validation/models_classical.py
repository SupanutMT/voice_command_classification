"""
models_classical.py - Method 1: classical machine learning on 52 MFCC statistics per clip

Input of both models: features.mfcc_stats(x) = for 13 MFCC coefficients and their 13 deltas, the mean
and the std over time -> 52 numbers. The ORDER of the sounds in time is lost (only averages remain).

    make_svm()        StandardScaler -> SVC with an RBF kernel
    make_rf()         Random Forest of 300 decision trees
    describe(model)   numbers that show what the trained model looks like / how big it is
"""
import pickle

import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

SVM_C = 10            # higher = fewer training mistakes allowed (more complex boundary)
SVM_GAMMA = "scale"   # width of the RBF kernel ("scale" = 1 / (n_features * variance))
RF_TREES = 300
SEED = 0


def make_svm():
    """
    Support Vector Machine. The RBF kernel lets it draw curved boundaries between the 22 classes;
    22 classes are handled as one-vs-one (a small SVM for every pair of classes, then a vote).
    StandardScaler first: SVMs need every feature on the same scale. Inside the pipeline, the scaler
    learns its mean / std from the training folds only.
    """
    return make_pipeline(StandardScaler(),
                         SVC(C=SVM_C, gamma=SVM_GAMMA, class_weight="balanced", random_state=SEED))


def make_rf():
    """
    Random Forest: 300 decision trees, each trained on a random resample of the clips and asking
    yes/no questions about random features ("is MFCC 2 mean > 0.3?"). The trees vote.
    No scaling needed. class_weight="balanced" = rare classes like grab count more.
    """
    return RandomForestClassifier(n_estimators=RF_TREES, class_weight="balanced", n_jobs=-1, random_state=SEED)


def describe(model):
    """a few numbers about a trained model (size on disk = pickled model)"""
    info = {"size_kb": len(pickle.dumps(model)) / 1024}
    if hasattr(model, "named_steps"):                      # SVM pipeline
        svc = model.named_steps["svc"]
        info.update(support_vectors=int(svc.n_support_.sum()),
                    stored_numbers=int(svc.support_vectors_.size + svc.dual_coef_.size))
    else:                                                  # Random Forest
        info.update(trees=len(model.estimators_),
                    mean_depth=float(np.mean([t.get_depth() for t in model.estimators_])),
                    total_nodes=int(sum(t.tree_.node_count for t in model.estimators_)))
    return info
