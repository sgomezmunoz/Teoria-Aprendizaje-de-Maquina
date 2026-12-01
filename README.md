# Teoría de Aprendizaje de Máquina

Trabajos del curso **Teoría de Aprendizaje de Máquina** (2026-2): parcial, talleres y un
proyecto local que reúne en una sola interfaz los modelos vistos en clase.

## Contenido

| Carpeta | Qué contiene |
|---|---|
| [`PARCIAL 1/`](PARCIAL%201/) | Parcial 1: desarrollo matemático completo (PDF) y cuaderno con la parte práctica. Regresión en espacios de características (mínimos cuadrados, ridge y sus variantes kernel), RKHS, MMD² entre MNIST y Fashion-MNIST con kernel RBF y correlación de Pearson. |
| [`Taller Alternativo/`](Taller%20Alternativo/) | Solución del taller alternativo (PDF y cuaderno): clasificación lineal con el perceptrón (regla de actualización, márgenes funcional y geométrico), k vecinos más cercanos (k-NN, compromiso sesgo-varianza) y métricas de clasificación (matriz de confusión, precisión, exhaustividad, F1). |
| [`Taller_MNIST/`](Taller_MNIST/) | Cuadernos de clase y proyecto local. Red densa y red convolucional sobre MNIST, submodelo de la primera convolución y sus filtros, regresión, series de tiempo (DNN, RNN, LSTM, GRU) y agentes con LangChain y Ollama (RAG, Agentic RAG, agente de pandas). Detalles en su [README](Taller_MNIST/README.md). |

## Proyecto local

`Taller_MNIST/Proyecto_Local/PROYECTO_LOCAL.py` abre en el navegador una interfaz Gradio con
todos los temas del taller. Los modelos ya entrenados están en `Taller_MNIST/Proyecto_Local/modelos/`,
así que la aplicación arranca sin reentrenar.

```bash
cd Taller_MNIST/Proyecto_Local
py -3.12 -m pip install -r requirements.txt
py -3.12 PROYECTO_LOCAL.py
```

Requisitos, pestañas y diferencias con los cuadernos: ver
[`Taller_MNIST/README.md`](Taller_MNIST/README.md).

## Autores

- Samuel Elias Gómez Muñoz
- Sebastián Tovar (Parcial 1)
