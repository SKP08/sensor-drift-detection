"""
retraining.py - simulate keeping a model accurate on a drifting sensor stream.

Strategies (how we decide WHEN to retrain):
    frozen    : never retrain
    schedule  : retrain every `every` readings, no matter what
    detector  : retrain only after a drift alarm (2 windows in a row)
    always    : retrain after every window (needs a label for every reading)

Retraining is realistic: when we decide to retrain at reading t, we ask for the true
labels of the NEXT `n_labels` readings (e.g. a lab tests those samples). Until they
arrive, the old model keeps predicting. Then the model is retrained on those labelled
readings only, and (for the detector strategy) the detector learns them as its new
"normal".
"""
import numpy as np


def simulate(strategy, X, y, X_ref, y_ref, make_model, make_detector, window=100,
             n_labels=200, every=1000):
    model = make_model().fit(X_ref, y_ref)
    detector = make_detector(X_ref) if strategy == "detector" else None
    preds = np.empty(len(y), dtype=y.dtype)
    labels_used = len(y_ref)
    retrain_at, alarm_at = [], []
    pending = None              # reading index at which the requested labels will be complete
    last_alarm = False

    for start in range(0, len(y), window):
        end = min(start + window, len(y))
        preds[start:end] = model.predict(X[start:end])

        if pending is not None and end >= pending:            # requested labels have arrived
            lo = pending - n_labels
            model = make_model().fit(X[lo:pending], y[lo:pending])
            labels_used += n_labels
            retrain_at.append(pending)
            if detector is not None:
                detector = make_detector(X[lo:pending])        # new "normal" = the recent data
            pending, last_alarm = None, False

        if pending is None:
            if strategy == "detector":
                alarm = detector.alarm(X[start:end])
                if alarm and last_alarm:                       # 2 windows in a row
                    pending = end + n_labels
                    alarm_at.append(end)
                last_alarm = alarm
            elif strategy == "schedule" and end % every == 0:
                pending = end + n_labels
            elif strategy == "always":
                pending = end + n_labels

    return {"preds": preds, "accuracy": float((preds == y).mean()), "labels_used": labels_used,
            "retrains": len(retrain_at), "retrain_at": retrain_at, "alarm_at": alarm_at}
