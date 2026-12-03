# Taller MNIST — Teoría de Aprendizaje de Máquina

Esta carpeta tiene dos partes separadas:

| Carpeta | Qué contiene |
|---|---|
| [`Cuadernos/`](Cuadernos/) | Los cuadernos de clase (Colab), tal como se trabajaron en el curso. |
| [`Proyecto_Local/`](Proyecto_Local/) | La interfaz local (Gradio) que reúne todos los temas en una sola aplicación. |

## Cuadernos de clase

| Cuaderno | Tema |
|---|---|
| `COLAB_MNIST.ipynb` | Red densa para reconocer dígitos de MNIST. |
| `RED_DENSA_CONVOLUCIONAL.ipynb` | Red densa vs. red convolucional, submodelo de la primera convolución y sus filtros. |
| `RED_DENSA_CONVOLUCIONAL_SERIES_TIEMPO.ipynb` | Lo anterior más regresión de un coseno y predicción de series de tiempo (DNN, RNN, LSTM, GRU). |
| `Agentes_local_TAM_Ultima_Clase.ipynb` | Agentes con LangChain y Ollama: agente clásico, RAG, Agentic RAG. |

## Proyecto local

`Proyecto_Local/PROYECTO_LOCAL.py` abre en el navegador una interfaz con estas pestañas:

- **Red densa**, **Red convolucional** y **Comparativa**: reconocen un dígito subido como imagen.
  La pestaña **Red convolucional** también muestra, para ese dígito, los 32 mapas de
  características de `Convolucion_1` y los 32 filtros usados (8 filas × 4 columnas).
- **Submodelo y filtros**: salida de `Convolucion_1` y sus 32 kernels (8 filas × 4 columnas).
- **Regresión** y **Series de tiempo**: los modelos de la clase, con botón para reentrenar.
- **Agentes**: preguntas sobre un PDF con un RAG con arnés (responde solo con lo que dice el documento; si no está, dice que no tiene información) y agente de pandas.

| Archivo | Función |
|---|---|
| `PROYECTO_LOCAL.py` | Programa principal: redes MNIST e interfaz. |
| `regresion_series.py` | Pestañas de Regresión y Series de tiempo. |
| `agentes.py` | Pestaña de Agentes. |
| `modelos/` | Modelos ya entrenados (`.keras`). Si faltan, las redes MNIST se entrenan al abrir y los de regresión/series con el botón "Entrenar / reentrenar". |
| `requirements.txt` | Dependencias. |

### Cómo ejecutarlo (Windows, Python 3.12)

```bash
cd Taller_MNIST/Proyecto_Local
py -3.12 -m pip install -r requirements.txt
py -3.12 PROYECTO_LOCAL.py
```

Se abre en `http://127.0.0.1:7860`. La pestaña **Agentes** necesita [Ollama](https://ollama.com)
corriendo con los modelos `llama3.2:1b` y `nomic-embed-text`
(`ollama pull llama3.2:1b` y `ollama pull nomic-embed-text`).

### Diferencias con los cuadernos

- **Series de tiempo**: la interfaz submuestrea la señal a 200 Hz (ventana de 50 muestras,
  horizonte de 20) para que las redes recurrentes aprendan y el entrenamiento tarde unos
  segundos; el cuaderno conserva los parámetros de clase (10 000 Hz, ventana 1000, horizonte 200).
- **Agentes**: usa LangChain 0.3 (la 0.2 del cuaderno no se instala en Python 3.12 o superior)
  y permite subir cualquier PDF con su descripción.
