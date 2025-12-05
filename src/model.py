import tensorflow as tf
from tensorflow.keras import layers, models


def build_model(input_shape: int):
    """Construye un modelo de red neuronal para regresión."""
    
    model = models.Sequential([
        layers.Dense(64, activation="relu", input_shape=(input_shape,)),
        layers.Dense(32, activation="relu"),
        layers.Dense(1)  # salida para regresión
    ])

    model.compile(
        optimizer="adam",
        loss="mse",
        metrics=["mae"]  # Error absoluto medio
    )

    return model


if __name__ == "__main__":
    model = build_model(input_shape=8)
    model.summary()
