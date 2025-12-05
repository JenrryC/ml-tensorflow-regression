import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler


def load_data(path: str = "data/housing.csv"):
    """Carga el dataset desde un archivo CSV."""
    df = pd.read_csv(path)
    return df


def preprocess_data(df: pd.DataFrame):
    """Realiza el preprocesamiento del dataset."""
    
    # Variable objetivo
    target = "MedHouseVal" if "MedHouseVal" in df.columns else "median_house_value"
    
    # Separar características (X) y etiqueta (y)
    X = df.drop(columns=[target])
    y = df[target]
    
    # Dividir datos
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )
    
    # Escalar datos (muy importante para redes neuronales)
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)
    
    return X_train_scaled, X_test_scaled, y_train.values, y_test.values, scaler


if __name__ == "__main__":
    df = load_data()
    X_train, X_test, y_train, y_test, scaler = preprocess_data(df)
    print("Datos procesados correctamente.")
