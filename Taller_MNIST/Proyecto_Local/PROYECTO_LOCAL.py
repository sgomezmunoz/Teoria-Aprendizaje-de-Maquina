import os
import traceback

import numpy as np
import tensorflow as tf
import matplotlib

matplotlib.use("Agg")  # guardar la figura en un archivo, sin abrir ventanas
import matplotlib.pyplot as plt
import gradio as gr
from PIL import Image
from scipy import ndimage

from regresion_series import construir_pestanas_regresion_series
from agentes import construir_pestana_agentes

# Rutas relativas a este archivo: funciona igual sin importar desde qué carpeta se ejecute
CARPETA_PROYECTO = os.path.dirname(os.path.abspath(__file__))
CARPETA_MODELOS = os.path.join(CARPETA_PROYECTO, "modelos")
RUTA_MODELO_DENSO = os.path.join(CARPETA_MODELOS, "modelo_mnist.keras")
RUTA_MODELO_CNN = os.path.join(CARPETA_MODELOS, "modelo_mnist_cnn.keras")
EPOCAS = 30
BATCH_SIZE = 32
VALIDACION = 0.2  # 20% del entrenamiento se reserva para validar (como en el Colab)


# ------------------------------------------------------------
# 1. Datos
# ------------------------------------------------------------
def cargar_datos():
    """Devuelve MNIST con las imágenes en 28x28 (valores 0-255, sin normalizar).
    Cada modelo les da luego la forma que necesita."""
    (x_train, y_train), (x_test, y_test) = tf.keras.datasets.mnist.load_data()

    # Guardar un ejemplo del dataset como imagen
    plt.imshow(x_train[0], cmap="gray")
    plt.title(f"Ejemplo de MNIST (etiqueta: {y_train[0]})")
    plt.savefig(os.path.join(CARPETA_PROYECTO, "ejemplo_mnist.png"))
    plt.close()

    return (x_train, y_train), (x_test, y_test)


def formato_denso(x):
    # La red densa recibe cada imagen aplanada: vector de 784 valores
    return x.reshape(x.shape[0], 28 * 28).astype("float32")


def formato_cnn(x):
    # La red convolucional recibe la imagen 2D con un canal (escala de grises)
    return np.expand_dims(x, axis=-1).astype("float32")


# ------------------------------------------------------------
# 2. Modelos
# ------------------------------------------------------------
def crear_modelo_denso():
    entrada = tf.keras.layers.Input(shape=(784,))
    capa1 = tf.keras.layers.Dense(64, activation="relu")(entrada)
    # ReLU: deja en 0 los valores negativos
    capa2 = tf.keras.layers.Dense(16, activation="relu")(capa1)
    # Softmax: devuelve un vector de 10 probabilidades (una por dígito).
    # Muestra la "seguridad" del modelo, pero eso no garantiza que sea confiable.
    salida = tf.keras.layers.Dense(10, activation="softmax")(capa2)
    return tf.keras.Model(inputs=entrada, outputs=salida)


def crear_modelo_cnn():
    entrada = tf.keras.layers.Input(shape=(28, 28, 1))
    # 32 filtros de 3x3: cada uno aprende a detectar un patrón local (bordes, curvas...)
    conv1 = tf.keras.layers.Conv2D(
        32, (3, 3), activation="relu", strides=1, padding="same", name="Convolucion_1"
    )(entrada)
    # MaxPooling 2x2: reduce la imagen a la mitad quedándose con el valor máximo
    pool1 = tf.keras.layers.MaxPooling2D((2, 2))(conv1)
    conv2 = tf.keras.layers.Conv2D(
        64, (3, 3), activation="relu", strides=1, padding="same", name="Convolucion_2"
    )(pool1)
    pool2 = tf.keras.layers.MaxPooling2D((2, 2))(conv2)
    plano = tf.keras.layers.Flatten()(pool2)
    salida = tf.keras.layers.Dense(10, activation="softmax")(plano)
    return tf.keras.Model(inputs=entrada, outputs=salida)


def obtener_modelo(nombre, ruta, crear, x_train, y_train, x_test, y_test):
    """Carga el modelo si ya está guardado; si no, lo entrena y lo guarda.
    Devuelve el modelo y su precisión sobre el conjunto de prueba."""
    if os.path.exists(ruta):
        print(f"[{nombre}] Cargando modelo guardado: {ruta}")
        modelo = tf.keras.models.load_model(ruta)
    else:
        modelo = crear()
        modelo.summary()
        modelo.compile(
            optimizer="adam",
            loss="sparse_categorical_crossentropy",
            metrics=["accuracy"],
        )
        modelo.fit(
            x_train, y_train,
            epochs=EPOCAS, batch_size=BATCH_SIZE, validation_split=VALIDACION,
        )
        os.makedirs(CARPETA_MODELOS, exist_ok=True)
        modelo.save(ruta)
        print(f"[{nombre}] Modelo guardado en {ruta}")

    # Evaluación sobre datos que el modelo nunca vio durante el entrenamiento
    perdida, precision = modelo.evaluate(x_test, y_test, verbose=0)
    print(f"[{nombre}] Precisión en prueba: {precision:.4f}  (loss: {perdida:.4f})")
    return modelo, precision


def obtener_modelos():
    (x_train, y_train), (x_test, y_test) = cargar_datos()
    denso, prec_denso = obtener_modelo(
        "Densa", RUTA_MODELO_DENSO, crear_modelo_denso,
        formato_denso(x_train), y_train, formato_denso(x_test), y_test,
    )
    cnn, prec_cnn = obtener_modelo(
        "Convolucional", RUTA_MODELO_CNN, crear_modelo_cnn,
        formato_cnn(x_train), y_train, formato_cnn(x_test), y_test,
    )
    return {
        "denso": {"modelo": denso, "precision": prec_denso, "parametros": denso.count_params()},
        "cnn": {"modelo": cnn, "precision": prec_cnn, "parametros": cnn.count_params()},
        "test": (x_test, y_test),
    }


# ------------------------------------------------------------
# 3. Preprocesamiento de la imagen del usuario
# ------------------------------------------------------------
def preprocesar(imagen):
    """Convierte una foto/imagen de un dígito al formato de MNIST:
    28x28, fondo negro, trazo blanco, dígito en una caja de 20x20
    y centrado por centro de masa. Devuelve un array 28x28 con valores 0-255."""

    # Gradio puede entregar un dict (editor) o un array numpy
    if isinstance(imagen, dict):
        imagen = imagen.get("composite", imagen.get("background"))

    img = Image.fromarray(np.asarray(imagen).astype("uint8"))

    # Si tiene transparencia, ponerla sobre fondo blanco
    if img.mode in ("RGBA", "LA"):
        fondo = Image.new("RGB", img.size, (255, 255, 255))
        fondo.paste(img, mask=img.split()[-1])
        img = fondo

    arr = np.asarray(img.convert("L")).astype("float32")

    # Si el fondo es claro (hoja blanca), invertir: MNIST es trazo blanco sobre negro
    borde = np.concatenate([arr[0, :], arr[-1, :], arr[:, 0], arr[:, -1]])
    if np.median(borde) > 127:
        arr = 255 - arr

    # Quitar el fondo (papel, cuadrícula, sombras suaves)
    arr = arr - np.percentile(arr, 50)
    arr[arr < 0] = 0
    if arr.max() > 0:
        arr = arr / arr.max() * 255
    arr[arr < 60] = 0  # elimina cuadrícula y ruido débil

    # Recortar al rectángulo que contiene el dígito
    ys, xs = np.where(arr > 0)
    if len(ys) == 0:
        return np.zeros((28, 28), dtype="uint8")
    arr = arr[ys.min():ys.max() + 1, xs.min():xs.max() + 1]

    # Escalar para que el lado mayor mida 20 px (como en MNIST)
    h, w = arr.shape
    escala = 20.0 / max(h, w)
    nuevo_w, nuevo_h = max(1, int(round(w * escala))), max(1, int(round(h * escala)))
    arr = np.asarray(
        Image.fromarray(arr.astype("uint8")).resize((nuevo_w, nuevo_h), Image.LANCZOS)
    ).astype("float32")

    # Al reducir, el trazo se vuelve tenue: volver a llevarlo a 0-255
    if arr.max() > 0:
        arr = arr / arr.max() * 255

    # Si el trazo quedó muy fino (< ~2.5 px), engrosarlo como en MNIST
    mascara = arr > 127
    if mascara.any():
        dist = ndimage.distance_transform_edt(mascara)
        grosor = 2 * np.percentile(dist[mascara], 95)
        if grosor < 2.5:
            arr = ndimage.grey_dilation(arr, size=(3, 3))
            arr = ndimage.gaussian_filter(arr, 0.6)
            arr = arr / arr.max() * 255

    # Pegar en un lienzo 28x28
    lienzo = np.zeros((28, 28), dtype="float32")
    y0, x0 = (28 - nuevo_h) // 2, (28 - nuevo_w) // 2
    lienzo[y0:y0 + nuevo_h, x0:x0 + nuevo_w] = arr

    # Centrar por centro de masa (así están centrados los dígitos de MNIST)
    cy, cx = ndimage.center_of_mass(lienzo)
    lienzo = ndimage.shift(lienzo, (14 - cy, 14 - cx), order=1, mode="constant")

    return np.clip(lienzo, 0, 255).astype("uint8")


# ------------------------------------------------------------
# 4. Predicción
# ------------------------------------------------------------
# Ambos modelos se entrenaron SIN dividir entre 255,
# así que la entrada se queda en el rango 0-255.
def predecir_denso(modelo, img28):
    probs = modelo.predict(img28.reshape(1, 784).astype("float32"), verbose=0)[0]
    return {str(i): float(probs[i]) for i in range(10)}


def predecir_cnn(modelo, img28):
    probs = modelo.predict(img28.reshape(1, 28, 28, 1).astype("float32"), verbose=0)[0]
    return {str(i): float(probs[i]) for i in range(10)}


def ampliar(img28):
    # Ampliar 10x solo para verlo mejor (el modelo recibe el de 28x28)
    return np.kron(img28, np.ones((10, 10), dtype="uint8"))


FILAS, COLUMNAS = 8, 4  # cuadrícula para graficar los 32 filtros / mapas


def submodelo_convolucion_1(modelo_cnn):
    """Submodelo con la MISMA entrada del modelo entrenado y cuya salida es la
    primera convolución. No se entrena: comparte los pesos del modelo original."""
    return tf.keras.Model(
        inputs=modelo_cnn.inputs, outputs=modelo_cnn.get_layer("Convolucion_1").output
    )


def kernels_convolucion_1(modelo_cnn):
    """Matriz de filtros (kernels) aprendidos por la primera convolución.
    Forma (3, 3, 1, 32): 32 filtros de 3x3 sobre 1 canal (escala de grises).
    get_weights()[0] son los kernels; get_weights()[1] serían los sesgos."""
    return modelo_cnn.get_layer("Convolucion_1").get_weights()[0]


def mapas_convolucion_1(submodelo, img28):
    """Salida de la primera convolución: un mapa 28x28 por cada uno de los 32 filtros,
    acomodados en una cuadrícula de 8 filas x 4 columnas."""
    mapas = submodelo.predict(img28.reshape(1, 28, 28, 1).astype("float32"), verbose=0)[0]
    sep = 2
    mosaico = np.full((FILAS * (28 + sep) - sep, COLUMNAS * (28 + sep) - sep), 255, "uint8")
    for k in range(mapas.shape[-1]):
        m = mapas[:, :, k]
        m = (m / m.max() * 255) if m.max() > 0 else m
        f, c = divmod(k, COLUMNAS)
        y, x = f * (28 + sep), c * (28 + sep)
        mosaico[y:y + 28, x:x + 28] = m.astype("uint8")
    return np.kron(mosaico, np.ones((3, 3), dtype="uint8"))


def figura_8x4(arreglos, titulo):
    """Grafica 32 matrices 2D en 8 filas x 4 columnas (32 gráficas).
    `arreglos` tiene forma (alto, ancho, 32)."""
    fig, ejes = plt.subplots(FILAS, COLUMNAS, figsize=(4, 8))
    for k, eje in enumerate(ejes.flat):
        eje.imshow(arreglos[:, :, k], cmap="gray")
        eje.set_title(f"{k + 1}", fontsize=7)
        eje.axis("off")
    fig.suptitle(titulo, fontsize=9)
    fig.tight_layout()
    plt.close(fig)  # gradio la dibuja; se cierra para no acumular figuras abiertas
    return fig


def ganador(conf):
    digito = max(conf, key=conf.get)
    return digito, conf[digito]


# ------------------------------------------------------------
# 5. Interfaz
# ------------------------------------------------------------
def con_errores(n_salidas):
    """Si se borra la imagen, limpia las salidas; si algo falla, lo muestra en la web."""
    def decorador(fn):
        def envoltura(imagen):
            if imagen is None:
                return (None,) * n_salidas
            try:
                return fn(imagen)
            except Exception as e:
                traceback.print_exc()
                raise gr.Error(f"{type(e).__name__}: {e}")
        return envoltura
    return decorador


def crear_interfaz(modelos):
    denso, cnn = modelos["denso"], modelos["cnn"]
    x_test, y_test = modelos["test"]
    submodelo = submodelo_convolucion_1(cnn["modelo"])
    kernels = kernels_convolucion_1(cnn["modelo"])  # matriz de filtros (3, 3, 1, 32)
    figura_kernels = figura_8x4(kernels[:, :, 0, :], "Kernels 3x3 de Convolucion_1")

    @con_errores(2)
    def pestana_densa(imagen):
        img28 = preprocesar(imagen)
        return predecir_denso(denso["modelo"], img28), ampliar(img28)

    @con_errores(3)
    def pestana_cnn(imagen):
        img28 = preprocesar(imagen)
        return (
            predecir_cnn(cnn["modelo"], img28),
            ampliar(img28),
            mapas_convolucion_1(submodelo, img28),
        )

    def pestana_submodelo(indice):
        indice = int(indice)
        img28 = x_test[indice]
        salida = submodelo.predict(
            img28.reshape(1, 28, 28, 1).astype("float32"), verbose=0
        )
        digito, prob = ganador(predecir_cnn(cnn["modelo"], img28))
        info = (
            f"Imagen de test **#{indice}** · etiqueta real: **{y_test[indice]}** · "
            f"la CNN predice: **{digito}** ({prob:.1%})\n\n"
            f"- Forma de la salida del submodelo: `{salida.shape}`\n"
            f"- Forma de la matriz de kernels: `{kernels.shape}`"
        )
        return (
            ampliar(img28),
            info,
            figura_8x4(salida[0], f"Salida de Convolucion_1 (test #{indice})"),
        )

    @con_errores(4)
    def pestana_comparativa(imagen):
        img28 = preprocesar(imagen)
        conf_d = predecir_denso(denso["modelo"], img28)
        conf_c = predecir_cnn(cnn["modelo"], img28)
        dig_d, p_d = ganador(conf_d)
        dig_c, p_c = ganador(conf_c)
        if dig_d == dig_c:
            veredicto = f"✅ **Ambas redes coinciden: es un {dig_d}.**"
        else:
            veredicto = (
                f"⚠️ **Las redes no coinciden:** la densa dice **{dig_d}** "
                f"y la convolucional dice **{dig_c}**."
            )
        resumen = (
            f"{veredicto}\n\n"
            "| Red | Predicción | Seguridad |\n|---|---|---|\n"
            f"| Densa | {dig_d} | {p_d:.1%} |\n"
            f"| Convolucional | {dig_c} | {p_c:.1%} |"
        )
        return conf_d, conf_c, ampliar(img28), resumen

    def entrada():
        return gr.Image(label="Sube la imagen de tu número escrito a mano", type="numpy")

    tabla_modelos = (
        "| | Red densa | Red convolucional |\n|---|---|---|\n"
        "| Arquitectura | 784 → 64 → 16 → 10 | Conv(32) → Pool → Conv(64) → Pool → 10 |\n"
        f"| Parámetros | {denso['parametros']:,} | {cnn['parametros']:,} |\n"
        f"| Precisión en prueba (10.000 imágenes) | {denso['precision']:.2%} | {cnn['precision']:.2%} |"
    )

    with gr.Blocks(title="Teoría de Aprendizaje de Máquina", **opciones_tema(gr.Blocks)) as interfaz:
        gr.Markdown(
            "# Proyecto local\n"
            "Sube una foto de un solo dígito, preferiblemente con trazo grueso "
            "y oscuro sobre fondo claro."
        )
        with gr.Tabs():
            with gr.Tab("Red densa"):
                gr.Markdown(
                    "Red densa **784 → 64 → 16 → 10**: aplana la imagen en un vector "
                    "de 784 píxeles, así que pierde la estructura espacial.\n\n"
                    f"Precisión en prueba: **{denso['precision']:.2%}**"
                )
                with gr.Row():
                    img_d = entrada()
                    with gr.Column():
                        lbl_d = gr.Label(num_top_classes=10, label="Predicción (probabilidad por clase)")
                        vista_d = gr.Image(label="Lo que ve el modelo (28x28, ampliado)")
                img_d.change(pestana_densa, img_d, [lbl_d, vista_d])

            with gr.Tab("Red convolucional"):
                gr.Markdown(
                    "Red convolucional **Conv(32, 3x3) → MaxPool → Conv(64, 3x3) → MaxPool → "
                    "Dense(10)**: recorre la imagen con filtros que detectan patrones locales.\n\n"
                    f"Precisión en prueba: **{cnn['precision']:.2%}**"
                )
                with gr.Row():
                    img_c = entrada()
                    with gr.Column():
                        lbl_c = gr.Label(num_top_classes=10, label="Predicción (probabilidad por clase)")
                        vista_c = gr.Image(label="Lo que ve el modelo (28x28, ampliado)")
                mapas_c = gr.Image(label="Salida de Convolucion_1: los 32 mapas de características")
                img_c.change(pestana_cnn, img_c, [lbl_c, vista_c, mapas_c])

            with gr.Tab("Comparativa"):
                gr.Markdown("Una sola imagen, evaluada por las dos redes.\n\n" + tabla_modelos)
                with gr.Row():
                    img_k = entrada()
                    with gr.Column():
                        vista_k = gr.Image(label="Lo que ven ambos modelos (28x28, ampliado)")
                        resumen_k = gr.Markdown()
                with gr.Row():
                    lbl_kd = gr.Label(num_top_classes=10, label="Red densa")
                    lbl_kc = gr.Label(num_top_classes=10, label="Red convolucional")
                img_k.change(pestana_comparativa, img_k, [lbl_kd, lbl_kc, vista_k, resumen_k])

            with gr.Tab("Submodelo y filtros"):
                gr.Markdown(
                    "Submodelo con la **misma entrada** de la red convolucional entrenada y "
                    "cuya **salida es la primera convolución** (`Convolucion_1`).\n\n"
                    "- **Mapas de características**: lo que produce cada uno de los 32 filtros "
                    "al aplicarse a una imagen de test (cambian con la imagen).\n"
                    "- **Kernels**: los 32 filtros 3x3 que aprendió la red (fijos tras entrenar)."
                )
                indice_s = gr.Slider(
                    0, len(x_test) - 1, value=0, step=1, label="Índice de la imagen de test"
                )
                with gr.Row():
                    vista_s = gr.Image(label="Imagen de test (28x28, ampliada)")
                    info_s = gr.Markdown()
                with gr.Row():
                    mapas_s = gr.Plot(label="Salida de Convolucion_1: 32 mapas (8x4)")
                    gr.Plot(value=figura_kernels, label="Kernels de Convolucion_1: 32 filtros (8x4)")
                salidas_s = [vista_s, info_s, mapas_s]
                indice_s.release(pestana_submodelo, indice_s, salidas_s)

            # Pestañas de las últimas clases (módulos aparte)
            cargadores = construir_pestanas_regresion_series()
            construir_pestana_agentes()

        interfaz.load(pestana_submodelo, indice_s, salidas_s)
        # Si ya hay modelos de regresión/series guardados, mostrar sus resultados al abrir
        for funcion, entradas, salidas in cargadores.values():
            interfaz.load(funcion, entradas, salidas)

    return interfaz


# ------------------------------------------------------------
# 6. Programa principal
# ------------------------------------------------------------
# Gradio sigue el modo oscuro del sistema; este script fuerza el tema claro
# recargando la página con ?__theme=light.
JS_TEMA_CLARO = """
function temaClaro() {
    const url = new URL(window.location);
    if (url.searchParams.get('__theme') !== 'light') {
        url.searchParams.set('__theme', 'light');
        window.location.href = url.href;
    }
}
"""


def tema_claro():
    """Tema claro con letra grande y contraste entre el fondo de la página
    (gris azulado), los recuadros (blanco con borde y sombra), sus etiquetas
    (azul suave) y las entradas (gris muy claro)."""
    return gr.themes.Default(
        primary_hue="blue", neutral_hue="slate", text_size=gr.themes.sizes.text_lg
    ).set(
        body_background_fill="*neutral_200",
        background_fill_secondary="*neutral_100",
        block_background_fill="white",
        block_border_color="*neutral_300",
        block_border_width="1px",
        block_shadow="0 2px 6px rgba(15, 23, 42, 0.12)",
        block_label_background_fill="*primary_100",
        block_label_text_color="*primary_800",
        block_title_text_color="*primary_800",
        input_background_fill="*neutral_50",
        input_border_color="*neutral_300",
    )


def opciones_tema(funcion):
    """Tema claro y JS para Blocks (Gradio 4/5) o launch (Gradio 6+),
    según cuál de los dos acepte esos parámetros."""
    import inspect
    parametros = inspect.signature(funcion).parameters
    if "js" in parametros and "theme" in parametros:
        return {"theme": tema_claro(), "js": JS_TEMA_CLARO}
    return {}


if __name__ == "__main__":
    modelos = obtener_modelos()
    interfaz = crear_interfaz(modelos)
    # En Gradio 6 el tema va en launch; en versiones anteriores ya quedó en Blocks
    opciones = {} if opciones_tema(gr.Blocks) else opciones_tema(interfaz.launch)
    interfaz.launch(inbrowser=True, **opciones)  # abre http://127.0.0.1:7860 en el navegador
