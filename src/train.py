import matplotlib.pyplot as plt
from preprocess import load_data, preprocess_data
from model import build_model
import joblib


def plot_history(history):
    """Genera gráficos de pérdida y MAE durante el entrenamiento."""
    
    plt.figure(figsize=(14, 5))

    # Loss
    plt.subplot(1, 2, 1)
    plt.plot(history.history["loss"], label="loss")
    plt.plot(history.history["val_loss"], label="val_loss")
    plt.title("Loss durante entrenamiento")
    plt.xlabel("Épocas")
    plt.ylabel("Loss (MSE)")
    plt.legend()

    # MAE
    plt.subplot(1, 2, 2)
    plt.plot(history.history["mae"], label="mae")
    plt.plot(history.history["val_mae"], label="val_mae")
    plt.title("Error Absoluto Medio (MAE)")
    plt.xlabel("Épocas")
    plt.ylabel("MAE")
    plt.legend()

    plt.tight_layout()
    plt.savefig("training_history.png")
    plt.show()


def train_model():
    """Función principal de entrenamiento del modelo con TensorFlow."""

    print("🔄 Cargando datos...")
    df = load_data()

    print("🔄 Preprocesando datos...")
    X_train, X_test, y_train, y_test, scaler = preprocess_data(df)

    print("🔧 Construyendo modelo...")
    model = build_model(input_shape=X_train.shape[1])

    print("🚀 Entrenando modelo...")
    history = model.fit(
        X_train, y_train,
        validation_data=(X_test, y_test),
        epochs=20,
        batch_size=32
    )

    print("🧪 Evaluando modelo...")
    loss, mae = model.evaluate(X_test, y_test)
    print(f"📉 Loss: {loss:.4f}")
    print(f"📈 MAE:  {mae:.4f}")

    print("💾 Guardando modelo...")
    model.save("trained_model.h5")

    print("💾 Guardando scaler...")
    joblib.dump(scaler, "scaler.pkl")

    print("📊 Generando gráficos...")
    plot_history(history)

    print("✅ Entrenamiento completado.")


if __name__ == "__main__":
    train_model()
