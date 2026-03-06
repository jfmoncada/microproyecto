import joblib
import pandas as pd

# =====================================================
# CARGAR MODELO ENTRENADO
# =====================================================

MODEL_PATH = "models/subscription_model.pkl"
print("Cargando modelo entrenado...")
model = joblib.load(MODEL_PATH)
print("Modelo cargado correctamente")


# =====================================================
# FUNCIÓN DE PREDICCIÓN
# =====================================================

def predict_subscription(input_data: dict):
    """
    Recibe un diccionario con las características de un cliente
    y devuelve:

    - Probabilidad de suscripción
    - Predicción final (0 = No, 1 = Sí)
    """

    try:

        # Convertir entrada a DataFrame
        df_input = pd.DataFrame([input_data])

        print("\n Datos recibidos para predicción:")
        print(df_input)

        # Probabilidad
        prob = model.predict_proba(df_input)[0][1]

        # Predicción
        pred = model.predict(df_input)[0]

        print(f"\n Probabilidad de suscripción: {prob:.4f}")

        if pred == 1:
            print("Predicción final: CLIENTE SE SUSCRIBIRÁ")
        else:
            print("Predicción final: CLIENTE NO SE SUSCRIBIRÁ")

        return prob, pred

    except Exception as e:

        print("Error durante la predicción:")
        print(e)

        return None, None