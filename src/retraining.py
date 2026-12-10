"""
Simulation of retraining policies on a drifting stream.

Strategies:
    frozen    : never retrain
    schedule  : retrain every `every` readings, no matter what
    detector  : retrain only after a drift alarm (2 windows in a row)
    always    : retrain after every window (needs a label for every reading)

A retraining decision at reading t requests the labels of the next `n_labels` readings.
The current model keeps predicting until they arrive; the model is then retrained on
those readings only, and in the detector strategy the detector is refitted on them.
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
                detector = make_detector(X[lo:pending])        # refit detector on the new data
            pending, last_alarm = None, False

        if pending is None:
            if strategy == "detector":
                alarm = detector.alarm(X[start:end])
                if alarm and last_alarm:                       # two consecutive windows
                    pending = end + n_labels
                    alarm_at.append(end)
                last_alarm = alarm
            elif strategy == "schedule" and end % every == 0:
                pending = end + n_labels
            elif strategy == "always":
                pending = end + n_labels

    return {"preds": preds, "accuracy": float((preds == y).mean()), "labels_used": labels_used,
            "retrains": len(retrain_at), "retrain_at": retrain_at, "alarm_at": alarm_at}
