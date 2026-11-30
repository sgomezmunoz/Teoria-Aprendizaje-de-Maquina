"""Pestañas de Regresión y Series de tiempo para la interfaz local (PROYECTO_LOCAL.py).

Trae a la interfaz las secciones "REGRESION" y "Series de tiempo" del cuaderno
RED_DENSA_CONVOLUCIONAL_SERIES_TIEMPO.ipynb. Los modelos se guardan en disco
(.keras) en la carpeta modelos/: si existen se cargan; con el botón se reentrenan.
"""
import os
import time
import traceback

import numpy as np
import tensorflow as tf
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import gradio as gr
from sklearn.model_selection import train_test_split

CARPETA_MODELOS = os.path.join(os.path.dirname(os.path.abspath(__file__)), "modelos")


def ruta_modelo(nombre):
    os.makedirs(CARPETA_MODELOS, exist_ok=True)
    return os.path.join(CARPETA_MODELOS, f"{nombre}.keras")


def cargar_si_existe(nombre):
    ruta = ruta_modelo(nombre)
    return tf.keras.models.load_model(ruta) if os.path.exists(ruta) else None


def con_errores(fn):
    """Muestra en la web cualquier error del manejador en vez de romper la app."""
    def envoltura(*args):
        try:
            return fn(*args)
        except gr.Error:
            raise
        except Exception as e:
            traceback.print_exc()
            raise gr.Error(f"{type(e).__name__}: {e}")
    return envoltura


# ============================================================
# 1. REGRESIÓN: aproximar un coseno a partir del tiempo
# ============================================================
F_REG = 2      # frecuencia de la señal (Hz)
FS_REG = 1000  # frecuencia de muestreo (Hz)
EPOCAS_REG = {"lineal": 100, "densa": 500}


def datos_regresion():
    x = np.arange(-2, 2, 1 / FS_REG).reshape(-1, 1)
    y = np.cos(2 * np.pi * F_REG * x)
    # 80% entrenamiento / 20% prueba, como en el cuaderno
    return train_test_split(x, y, test_size=0.20, random_state=42)


def crear_regresion_lineal():
    # y = w*x + b: una recta no puede seguir un coseno (subajuste)
    entrada = tf.keras.layers.Input(shape=(1,))
    salida = tf.keras.layers.Dense(1, activation="linear")(entrada)
    return tf.keras.Model(entrada, salida, name="lineal")


def crear_regresion_densa():
    # Capas ocultas con ReLU: aproximan el coseno por tramos
    entrada = tf.keras.layers.Input(shape=(1,))
    capa = tf.keras.layers.Dense(64, activation="relu")(entrada)
    capa = tf.keras.layers.Dense(64, activation="relu")(capa)
    capa = tf.keras.layers.Dense(64, activation="relu")(capa)
    salida = tf.keras.layers.Dense(1, activation="linear")(capa)
    return tf.keras.Model(entrada, salida, name="densa")


MODELOS_REG = {"lineal": crear_regresion_lineal, "densa": crear_regresion_densa}


def entrenar_regresion(epocas_lineal, epocas_densa):
    x_train, _, y_train, _ = datos_regresion()
    epocas = {"lineal": int(epocas_lineal), "densa": int(epocas_densa)}
    for nombre, crear in MODELOS_REG.items():
        modelo = crear()
        modelo.compile(optimizer="adam", loss="mse", metrics=["mae"])
        modelo.fit(x_train, y_train, epochs=epocas[nombre], batch_size=32,
                   validation_split=0.2, verbose=0)
        modelo.save(ruta_modelo(f"modelo_reg_{nombre}"))


def resultados_regresion():
    """Gráfica real vs. predicción y tabla de errores sobre el conjunto de prueba."""
    modelos = {n: cargar_si_existe(f"modelo_reg_{n}") for n in MODELOS_REG}
    if any(m is None for m in modelos.values()):
        return None, ("⚠️ Aún no hay modelos de regresión guardados. "
                      "Presioná **Entrenar** (la red densa con 500 épocas tarda varios minutos en CPU).")

    _, x_test, _, y_test = datos_regresion()
    orden = np.argsort(x_test[:, 0])  # train_test_split desordena: ordenar por tiempo
    x_test, y_test = x_test[orden], y_test[orden]

    fig, eje = plt.subplots(figsize=(9, 4))
    eje.plot(x_test, y_test, color="black", linewidth=2, label="Real")
    filas = []
    for nombre, modelo in modelos.items():
        pred = modelo.predict(x_test, verbose=0)
        eje.plot(x_test, pred, linestyle="--", label=f"Predicción {nombre}")
        mse = float(np.mean((pred - y_test) ** 2))
        mae = float(np.mean(np.abs(pred - y_test)))
        filas.append(f"| {nombre} | {modelo.count_params():,} | {mse:.5f} | {mae:.5f} |")
    eje.set_title(f"Regresión del coseno de {F_REG} Hz (conjunto de prueba)")
    eje.set_xlabel("Tiempo (s)")
    eje.set_ylabel("Amplitud")
    eje.grid(True)
    eje.legend()
    fig.tight_layout()
    plt.close(fig)

    tabla = (
        "| Modelo | Parámetros | MSE prueba | MAE prueba |\n|---|---|---|---|\n"
        + "\n".join(filas)
        + "\n\nReferencia: predecir siempre 0 da un MSE ≈ 0.5 (la varianza del coseno). "
        "El modelo **lineal** queda en ese valor (subajuste); la red **densa con ReLU** "
        "baja casi a 0."
    )
    return fig, tabla


# ============================================================
# 2. SERIES DE TIEMPO: predecir los valores futuros de la señal
# ============================================================
F_SERIE = 2        # frecuencia del coseno (Hz), como en clase
FS_SERIE = 10000   # frecuencia de muestreo original de clase (Hz)
# Submuestreo: con fs=10000 en 200 muestras la señal casi no cambia y las recurrentes
# tienen que recorrer 1000 pasos, por eso en el cuaderno predicen casi una línea.
# Tomando 1 de cada 50 muestras (200 Hz efectivos) un periodo son 100 muestras.
SUBMUESTREO = 50
FS_EFECTIVA = FS_SERIE // SUBMUESTREO
W = 50       # ventana de entrada: 50 muestras = 0.25 s = medio periodo
P = 20       # horizonte: 20 muestras siguientes = 0.1 s
PASO = 2     # desplazamiento entre ventanas consecutivas
VALIDACION = 0.15
EPOCAS_SERIE = 40
NOMBRES_SERIE = ["DNN", "RNN", "LSTM", "GRU"]


def datos_serie():
    """Ventanas deslizantes: entrada = W valores pasados de la señal,
    salida = P valores siguientes. Partición cronológica (sin mezclar)."""
    t = np.arange(-2, 2, 1 / FS_SERIE)[::SUBMUESTREO]
    y = np.cos(2 * np.pi * F_SERIE * t)
    entradas, salidas, t_entradas, t_salidas = [], [], [], []
    for i in range(0, len(y) - W - P + 1, PASO):
        entradas.append(y[i:i + W])
        salidas.append(y[i + W:i + W + P])
        t_entradas.append(t[i:i + W])
        t_salidas.append(t[i + W:i + W + P])
    entradas, salidas = np.array(entradas), np.array(salidas)
    corte = len(entradas) - int(VALIDACION * len(entradas))
    return {
        "train": (entradas[:corte], salidas[:corte]),
        "val": (entradas[corte:], salidas[corte:]),
        "t_val": (np.array(t_entradas)[corte:], np.array(t_salidas)[corte:]),
    }


def crear_modelo_serie(nombre):
    if nombre == "DNN":
        entrada = tf.keras.layers.Input(shape=(W,))
        capa = tf.keras.layers.Dense(128, activation="relu")(entrada)
        capa = tf.keras.layers.Dense(64, activation="relu")(capa)
    else:
        entrada = tf.keras.layers.Input(shape=(W, 1))  # (pasos de tiempo, 1 valor)
        recurrente = {
            "RNN": lambda: tf.keras.layers.SimpleRNN(64, activation="tanh"),
            "LSTM": lambda: tf.keras.layers.LSTM(64),
            "GRU": lambda: tf.keras.layers.GRU(64),
        }[nombre]()
        capa = recurrente(entrada)
    salida = tf.keras.layers.Dense(P, activation="linear")(capa)
    return tf.keras.Model(entrada, salida, name=nombre)


def formato_entrada(nombre, x):
    # La densa recibe el vector plano; las recurrentes una secuencia con 1 canal
    return x if nombre == "DNN" else x[..., np.newaxis]


def entrenar_series(epocas):
    datos = datos_serie()
    (x_tr, y_tr), (x_val, y_val) = datos["train"], datos["val"]
    tiempos = []
    for nombre in NOMBRES_SERIE:
        inicio = time.time()
        modelo = crear_modelo_serie(nombre)
        modelo.compile(optimizer="adam", loss="mse")
        modelo.fit(formato_entrada(nombre, x_tr), y_tr, epochs=int(epocas), batch_size=16,
                   validation_data=(formato_entrada(nombre, x_val), y_val), verbose=0)
        modelo.save(ruta_modelo(f"modelo_serie_{nombre.lower()}"))
        tiempos.append(f"{nombre}: {time.time() - inicio:.0f} s")
    return "Entrenamiento terminado (" + ", ".join(tiempos) + ")."


def cargar_modelos_serie():
    modelos = {n: cargar_si_existe(f"modelo_serie_{n.lower()}") for n in NOMBRES_SERIE}
    return None if any(m is None for m in modelos.values()) else modelos


def tabla_series(modelos, datos):
    x_val, y_val = datos["val"]
    filas = []
    for nombre, modelo in modelos.items():
        pred = modelo.predict(formato_entrada(nombre, x_val), verbose=0)
        filas.append(f"| {nombre} | {modelo.count_params():,} | {np.mean((pred - y_val) ** 2):.6f} |")
    return (
        "| Modelo | Parámetros | MSE validación |\n|---|---|---|\n" + "\n".join(filas)
        + f"\n| *Referencia: predecir siempre 0* | — | {np.mean(y_val ** 2):.6f} |"
    )


def grafica_series(modelos, datos, indice, bloques):
    x_val, y_val = datos["val"]
    t_ent, t_sal = datos["t_val"]
    indice = min(int(indice), len(x_val) - 1)
    bloques = int(bloques)
    fig, ejes = plt.subplots(1, 2, figsize=(15, 5))

    # Panel 1: predicción directa de P valores
    ejes[0].plot(t_ent[indice], x_val[indice], color="gray", label=f"Ventana de entrada ({W} datos)")
    ejes[0].plot(t_sal[indice], y_val[indice], color="black", linewidth=2.5, label=f"Real siguiente ({P} datos)")
    for nombre, modelo in modelos.items():
        entrada = formato_entrada(nombre, x_val[indice:indice + 1])
        ejes[0].plot(t_sal[indice], modelo.predict(entrada, verbose=0)[0], "--", label=nombre)
    ejes[0].set_title("Predicción directa")

    # Panel 2: predicción iterativa (autorregresiva): cada bloque predicho se agrega a la
    # ventana y se vuelve a predecir. Llega más lejos, pero el error se acumula.
    horizonte = bloques * P
    t_futuro = t_sal[indice][0] + np.arange(horizonte) / FS_EFECTIVA
    real_futuro = np.cos(2 * np.pi * F_SERIE * t_futuro)
    ejes[1].plot(t_ent[indice], x_val[indice], color="gray", label=f"Ventana de entrada ({W} datos)")
    ejes[1].plot(t_futuro, real_futuro, color="black", linewidth=2.5, label=f"Real ({horizonte} datos)")
    for nombre, modelo in modelos.items():
        ventana, predicho = x_val[indice].copy(), []
        for _ in range(bloques):
            bloque = modelo.predict(formato_entrada(nombre, ventana[np.newaxis]), verbose=0)[0]
            predicho.append(bloque)
            ventana = np.concatenate([ventana[P:], bloque])
        predicho = np.concatenate(predicho)
        mse = np.mean((predicho - real_futuro) ** 2)
        ejes[1].plot(t_futuro, predicho, "--", label=f"{nombre} (MSE={mse:.4f})")
    ejes[1].set_title(f"Predicción iterativa: {bloques} bloques de {P} (error acumulado)")

    for eje in ejes:
        eje.set_xlabel("Tiempo (s)")
        eje.set_ylabel("Amplitud")
        eje.grid(True)
        eje.legend(fontsize=8)
    fig.tight_layout()
    plt.close(fig)
    return fig


def resultados_series(indice, bloques):
    modelos = cargar_modelos_serie()
    if modelos is None:
        return None, ("⚠️ Aún no hay modelos de series guardados. Elegí las épocas y "
                      "presioná **Entrenar / reentrenar**.")
    datos = datos_serie()
    return grafica_series(modelos, datos, indice, bloques), tabla_series(modelos, datos)


# ============================================================
# 3. Interfaz
# ============================================================
def construir_pestanas_regresion_series():
    """Crea las pestañas "Regresión" y "Series de tiempo".
    Debe llamarse dentro de un bloque `with gr.Tabs():`. No entrena nada al iniciar."""
    n_val = len(datos_serie()["val"][0])

    with gr.Tab("Regresión"):
        gr.Markdown(
            f"## Regresión: aproximar un coseno de {F_REG} Hz\n"
            f"Entrada: el tiempo *x* (muestreado a {FS_REG} Hz entre -2 y 2 s). "
            "Salida: la amplitud *y = cos(2π·f·x)*. Partición aleatoria 80/20.\n\n"
            "- **Lineal**: una sola neurona sin activación → una recta.\n"
            "- **Densa**: 3 capas ocultas de 64 neuronas con ReLU."
        )
        with gr.Row():
            ep_lineal = gr.Number(value=EPOCAS_REG["lineal"], precision=0, label="Épocas modelo lineal")
            ep_densa = gr.Number(value=EPOCAS_REG["densa"], precision=0, label="Épocas red densa")
            btn_reg = gr.Button("Entrenar / reentrenar", variant="primary")
        tabla_reg = gr.Markdown()
        graf_reg = gr.Plot(label="Real vs. predicción (prueba)")

        @con_errores
        def al_entrenar_regresion(e_lineal, e_densa):
            entrenar_regresion(e_lineal, e_densa)
            return resultados_regresion()

        btn_reg.click(al_entrenar_regresion, [ep_lineal, ep_densa], [graf_reg, tabla_reg])

    with gr.Tab("Series de tiempo"):
        gr.Markdown(
            f"## Series de tiempo: predecir lo que sigue de la señal\n"
            f"Coseno de {F_SERIE} Hz. Cada ejemplo usa los **{W} valores pasados** de la señal "
            f"para predecir los **{P} siguientes**. Partición **cronológica**: se entrena con "
            f"el pasado y se valida con el {VALIDACION:.0%} final.\n\n"
            f"> El cuaderno usa fs = {FS_SERIE} Hz sin submuestreo: en 200 muestras la señal "
            "casi no cambia y las recurrentes predicen casi una línea. Aquí se toma 1 de cada "
            f"{SUBMUESTREO} muestras ({FS_EFECTIVA} Hz efectivos) para que las recurrentes aprendan."
        )
        with gr.Row():
            ep_serie = gr.Number(value=EPOCAS_SERIE, precision=0, label="Épocas")
            btn_serie = gr.Button("Entrenar / reentrenar", variant="primary")
        estado_serie = gr.Markdown()
        with gr.Row():
            indice_serie = gr.Slider(0, n_val - 1, value=0, step=1, label="Ventana de validación")
            bloques_serie = gr.Slider(1, 10, value=5, step=1, label="Bloques de predicción iterativa")
        tabla_serie = gr.Markdown()
        graf_serie = gr.Plot(label="Predicción directa e iterativa")

        @con_errores
        def al_entrenar_series(epocas, indice, bloques):
            mensaje = entrenar_series(epocas)
            grafica, tabla = resultados_series(indice, bloques)
            return mensaje, grafica, tabla

        btn_serie.click(al_entrenar_series, [ep_serie, indice_serie, bloques_serie],
                        [estado_serie, graf_serie, tabla_serie])
        for control in (indice_serie, bloques_serie):
            control.release(con_errores(resultados_series), [indice_serie, bloques_serie],
                            [graf_serie, tabla_serie])

    return {
        "regresion": (con_errores(resultados_regresion), [], [graf_reg, tabla_reg]),
        "series": (con_errores(resultados_series), [indice_serie, bloques_serie],
                   [graf_serie, tabla_serie]),
    }
