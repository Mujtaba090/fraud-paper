"""Baseline Transformer (Assignment 02) and the improved version with a feature tokenizer."""
import keras
from keras import layers, ops


class FixedPosition(layers.Layer):
    """Baseline: random feature offset that is never trained."""
    def build(self, s):
        self.pos = self.add_weight(name="pos", shape=(s[1], s[2]),
                                   initializer=keras.initializers.RandomNormal(stddev=0.05), trainable=False)

    def call(self, x):
        return x + self.pos


class FeatureTokenizer(layers.Layer):
    """Improved: every feature has its own trainable weight and bias vector (as in FT-Transformer)."""
    def __init__(self, dim=32, **kw):
        super().__init__(**kw)
        self.dim = dim

    def build(self, s):
        init = keras.initializers.RandomUniform(-self.dim ** -0.5, self.dim ** -0.5)
        self.w = self.add_weight(name="w", shape=(s[1], self.dim), initializer=init)
        self.b = self.add_weight(name="b", shape=(s[1], self.dim), initializer=init)

    def call(self, x):
        return x * self.w + self.b

    def get_config(self):
        return {**super().get_config(), "dim": self.dim}


def build_model(tokenizer=False, n_features=30, d=32, heads=4, ff=64, blocks=2, drop=0.1, lr=1e-3):
    inp = keras.Input((n_features, 1))
    x = FeatureTokenizer(d)(inp) if tokenizer else FixedPosition()(layers.Dense(d)(inp))
    for _ in range(blocks):
        a = layers.MultiHeadAttention(heads, d // heads, dropout=drop)(x, x)
        x = layers.LayerNormalization(epsilon=1e-6)(x + layers.Dropout(drop)(a))
        f = layers.Dense(d)(layers.Dense(ff, activation="relu")(x))
        x = layers.LayerNormalization(epsilon=1e-6)(x + layers.Dropout(drop)(f))
    x = layers.GlobalAveragePooling1D()(x)
    x = layers.Dropout(drop)(layers.Dense(32, activation="relu")(x))
    m = keras.Model(inp, layers.Dense(1, activation="sigmoid")(x))
    m.compile(keras.optimizers.Adam(lr), "binary_crossentropy", metrics=["accuracy"])
    return m
