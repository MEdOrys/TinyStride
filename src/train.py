"""Train one CNN with early stopping on the validation participants."""
import keras
import tensorflow as tf
from .models import build_cnn


def train_cnn(parts, classes, seed, cfg):
    t = cfg["training"]
    keras.backend.clear_session()
    keras.utils.set_random_seed(seed)
    tf.config.experimental.enable_op_determinism()
    (Xtr, ytr, _), (Xva, yva, _) = parts["train"], parts["val"]
    model = build_cnn(Xtr.shape[1], Xtr.shape[2], classes)
    model.compile(keras.optimizers.Adam(t["learning_rate"]), "sparse_categorical_crossentropy")
    h = model.fit(Xtr, ytr, validation_data=(Xva, yva), epochs=t["epochs"],
                  batch_size=t["batch_size"], verbose=0,
                  callbacks=[keras.callbacks.EarlyStopping("val_loss", patience=t["patience"],
                                                           restore_best_weights=True)])
    return model, len(h.history["loss"])
