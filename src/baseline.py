"""Optional baseline module: Rajotte replication from notebookb8b2e5fc9a__2.

Plain CNN classifier (128/256/128 x2, kernel 5, GAP, per-task
Dense(n,relu)->Dense(n,sigmoid), focal BCE no smoothing, gradient
accumulation effective batch 128, 30 ep patience 5) and CNN-LSTM
reconstructor (2x Conv64 k5 BN/ReLU/dropout0.3, 2x BiLSTM64,
Dense128 head; Adam 1e-3 MSE, 40 ep patience 8, folds 7-8).
Recorded results: clf AUC 0.906/0.843/0.872; recon R2 0.853/0.858/0.857.
These are Aditya's own replication numbers — the manuscript baseline rows.
They are NOT Rajotte et al.'s published values (R2 0.835, avg AUC
0.903/0.905). Same 5/19/12 label task as the main pipeline.

Usage: python scripts/run_baseline.py [--force] [--debug]
"""
from __future__ import annotations

import numpy as np
import tensorflow as tf
from tensorflow.keras import Input, Model, layers
from tensorflow.keras.callbacks import EarlyStopping
from tensorflow.keras.optimizers import Adam

import ecg_pipeline as P

ACCUM_STEPS = 16


def focal_bce_baseline(gamma=2.0, alpha=0.25):
    def loss_fn(y_true, y_pred):
        y_pred = tf.clip_by_value(y_pred, 1e-7, 1.0 - 1e-7)
        bce = -(y_true * tf.math.log(y_pred)
                + (1 - y_true) * tf.math.log(1 - y_pred))
        p_t = y_true * y_pred + (1 - y_true) * (1 - y_pred)
        return tf.reduce_mean(alpha * tf.pow(1.0 - p_t, gamma) * bce)
    return loss_fn


def build_cnn_classifier(n_leads=12, task_classes=None, kernel=5):
    inp = Input(shape=(P.SEQ_LEN, n_leads), name="ecg")
    x = inp
    for filters, reps in [(128, 2), (256, 2), (128, 2)]:
        for _ in range(reps):
            x = layers.Conv1D(filters, kernel, padding="same")(x)
            x = layers.BatchNormalization()(x)
            x = layers.Activation("relu")(x)
    x = layers.GlobalAveragePooling1D()(x)
    outputs = {}
    for task, n_cls in task_classes.items():
        h = layers.Dense(n_cls, activation="relu", name=f"{task}_fc1")(x)
        h = layers.Activation("linear", dtype="float32")(h)
        outputs[task] = layers.Dense(n_cls, activation="sigmoid",
                                     dtype="float32", name=task)(h)
    return Model(inp, outputs, name=f"CNN_Classifier_{n_leads}lead")


def build_cnn_lstm_reconstructor(n_input_leads, n_output_leads,
                                 seq_len=P.SEQ_LEN):
    inp = Input(shape=(seq_len, n_input_leads))
    x = inp
    for _ in range(2):
        x = layers.Conv1D(64, 5, padding="same")(x)
        x = layers.BatchNormalization()(x)
        x = layers.Activation("relu")(x)
        x = layers.Dropout(0.3)(x)
    x = layers.Bidirectional(layers.LSTM(64, return_sequences=True))(x)
    x = layers.Bidirectional(layers.LSTM(64, return_sequences=True))(x)
    x = layers.Dense(128, activation="relu")(x)
    out = layers.Dense(n_output_leads, activation="linear", name="recon")(x)
    return Model(inp, out,
                 name=f"CNN_LSTM_Rec_{n_input_leads}in_{n_output_leads}out")


def train_classifier_accum(model, ds_tr, ds_v, epochs=30, lr=0.001):
    """Gradient accumulation, effective batch 128 (b8__2 cell 9).
    FIX: leftover gradients applied at epoch end; val iterated once."""
    loss_fns = {t: focal_bce_baseline() for t in P.TASKS}
    optimizer = Adam(lr)
    accum_grads = [tf.Variable(tf.zeros_like(v), trainable=False)
                   for v in model.trainable_variables]

    @tf.function
    def train_step(x, y):
        with tf.GradientTape() as tape:
            preds = model(x, training=True)
            loss = tf.add_n([loss_fns[t](y[t], preds[t])
                             for t in P.TASKS]) / ACCUM_STEPS
        grads = tape.gradient(loss, model.trainable_variables)
        for i, g in enumerate(grads):
            if g is not None:
                accum_grads[i].assign_add(g)
        return loss

    def apply_accum():
        optimizer.apply_gradients(
            [(g, v) for g, v in zip(accum_grads, model.trainable_variables)])
        for g in accum_grads:
            g.assign(tf.zeros_like(g))

    best_val, best_weights, patience_count = np.inf, None, 0
    for epoch in range(epochs):
        train_loss, step = 0.0, 0
        for batch_idx, (x, y) in enumerate(ds_tr):
            train_loss += train_step(x, y).numpy()
            step += 1
            if (batch_idx + 1) % ACCUM_STEPS == 0:
                apply_accum()
        if step % ACCUM_STEPS != 0:
            apply_accum()
        val_losses = [sum(loss_fns[t](y[t], model(x, training=False)[t])
                          .numpy() for t in P.TASKS) for x, y in ds_v]
        val_loss = float(np.mean(val_losses)) if val_losses else np.inf
        print(f"Epoch {epoch + 1}/{epochs} — loss:"
              f"{train_loss * ACCUM_STEPS / max(step, 1):.4f} "
              f"val_loss:{val_loss:.4f}")
        if val_loss < best_val:
            best_val, best_weights, patience_count = \
                val_loss, model.get_weights(), 0
        else:
            patience_count += 1
            if patience_count >= 5:
                print(f"Early stopping at epoch {epoch + 1}")
                break
    if best_weights is not None:
        model.set_weights(best_weights)
    return model
