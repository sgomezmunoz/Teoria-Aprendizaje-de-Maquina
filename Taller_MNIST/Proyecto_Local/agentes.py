"""Pestaña de Agentes para la interfaz local (PROYECTO_LOCAL.py).

Trae a la interfaz el cuaderno Agentes_local_TAM_Ultima_Clase.ipynb: LangChain con
modelos locales de Ollama. Responde preguntas sobre un PDF que sube el usuario con un
arnés (filtros deterministas) que obliga al modelo a contestar solo con el contenido del PDF.

Requisitos (el cuaderno usa LangChain 0.2; aquí 0.3, que también instala en Python 3.13+):
    pip install "langchain>=0.3,<0.4" "langchain-community>=0.3,<0.4" \
        "langchain-ollama>=0.2,<0.4" chromadb pypdf
y Ollama corriendo (por defecto en http://localhost:11434) con los modelos:
    ollama pull qwen2.5:1.5b
    ollama pull nomic-embed-text
"""
import functools
import hashlib
import json
import os
import re
import shutil
import traceback
import unicodedata
import urllib.request

import gradio as gr


def _url_ollama():
    url = os.environ.get("OLLAMA_BASE_URL") or os.environ.get("OLLAMA_HOST") or "localhost:11434"
    if url.startswith("0.0.0.0"):
        url = url.replace("0.0.0.0", "localhost", 1)  # OLLAMA_HOST suele ser la IP de escucha
    return url if url.startswith("http") else f"http://{url}"


OLLAMA_URL = _url_ollama()
MODELO_EMBEDDINGS = "nomic-embed-text"
CARPETA_INDICES = os.path.join(os.path.dirname(os.path.abspath(__file__)), "indices_rag")
MODELO_RAG = "qwen2.5:1.5b"  # llama3.2:1b responde "no hay información" a todo con este arnés
K_FRAGMENTOS = 4       # fragmentos que recupera el RAG
# Arnés (harness) del RAG: umbrales calibrados con nomic-embed-text y distancia coseno
UMBRAL_DISTANCIA = 0.46   # fragmento más cercano más lejos que esto => fuera del tema
MIN_TERMINOS = 0.5        # fracción de términos de la pregunta que deben aparecer en el contexto
MIN_SOPORTE = 0.7         # fracción de términos de la respuesta respaldados por el contexto
SIN_INFORMACION = "No tengo información sobre esto en el documento cargado."
PAQUETES = ('python -m pip install "langchain>=0.3,<0.4" "langchain-community>=0.3,<0.4" '
            '"langchain-ollama>=0.2,<0.4" chromadb pypdf')

# Documento cargado (la app es local y de un solo usuario)
_documento = {"chroma": None, "fragmentos": [], "descripcion": "", "nombre": ""}


def con_errores(fn):
    """Convierte cualquier error en un mensaje visible en la web."""
    @functools.wraps(fn)  # conserva la firma para que Gradio inyecte gr.Progress
    def envoltura(*args):
        try:
            return fn(*args)
        except gr.Error:
            raise
        except ImportError as e:
            raise gr.Error(f"Falta instalar paquetes de LangChain ({e.name}). Ejecutá: {PAQUETES}")
        except Exception as e:
            traceback.print_exc()
            raise gr.Error(f"{type(e).__name__}: {e}")
    return envoltura


# ------------------------------------------------------------
# 1. Conexión con Ollama
# ------------------------------------------------------------
def modelos_ollama(timeout=3):
    """Lista los modelos instalados en Ollama (falla si Ollama no responde)."""
    with urllib.request.urlopen(f"{OLLAMA_URL}/api/tags", timeout=timeout) as respuesta:
        return [m["name"] for m in json.load(respuesta)["models"]]


def verificar_conexion():
    try:
        modelos = modelos_ollama()
    except Exception as e:
        return (f"❌ No se pudo conectar con Ollama en `{OLLAMA_URL}` ({e}). "
                "Abrí una terminal y ejecutá `ollama serve`.", gr.update())
    chat = [m for m in modelos if "embed" not in m]
    faltan = [m for m in (MODELO_RAG, MODELO_EMBEDDINGS)
              if m not in modelos and f"{m}:latest" not in modelos]
    aviso = f"\n\n⚠️ Faltan modelos: {', '.join(f'`ollama pull {m}`' for m in faltan)}" if faltan else ""
    valor = MODELO_RAG if MODELO_RAG in chat else (chat[0] if chat else None)
    return (f"✅ Ollama conectado en `{OLLAMA_URL}`. Modelos: {', '.join(modelos)}{aviso}",
            gr.update(choices=chat, value=valor))


def crear_llm(modelo, temperatura=0.1):
    from langchain_ollama import ChatOllama
    return ChatOllama(model=modelo or MODELO_RAG, temperature=temperatura, base_url=OLLAMA_URL)


def crear_embeddings():
    from langchain_ollama import OllamaEmbeddings
    return OllamaEmbeddings(model=MODELO_EMBEDDINGS, base_url=OLLAMA_URL)


# ------------------------------------------------------------
# 2. Cargar el PDF con su descripción (último bloque del cuaderno)
# ------------------------------------------------------------
def cargar_pdf(archivo, descripcion, progreso=gr.Progress()):
    if not descripcion or not descripcion.strip():
        raise gr.Error("La descripción no puede estar vacía: escribí para qué sirve el documento.")
    if archivo is None:
        raise gr.Error("Subí un archivo PDF.")
    ruta = archivo if isinstance(archivo, str) else archivo.name
    if not ruta.lower().endswith(".pdf"):
        raise gr.Error("El archivo no es un PDF válido. Subí solo archivos .pdf.")

    from langchain_community.document_loaders import PyPDFLoader
    from langchain.text_splitter import RecursiveCharacterTextSplitter
    from langchain_community.vectorstores import Chroma

    paginas = PyPDFLoader(ruta).load()  # un Document por página
    fragmentos = RecursiveCharacterTextSplitter(
        chunk_size=1000, chunk_overlap=150
    ).split_documents(paginas)
    if not fragmentos:
        raise gr.Error("No se pudo extraer texto del PDF (¿es una imagen escaneada?).")

    # Base vectorial: cada fragmento se convierte en un embedding (en CPU tarda ~0,6 s por
    # fragmento). Se procesa por lotes con barra de progreso y se guarda en disco por hash
    # del PDF, así la segunda vez que se carga el mismo documento es instantáneo.
    with open(ruta, "rb") as f:
        huella = hashlib.sha256(f.read()).hexdigest()[:16]
    carpeta = os.path.join(CARPETA_INDICES, f"v2_{huella}_{len(fragmentos)}")  # v2: distancia coseno
    nombre_coleccion = f"doc_{huella}"
    emb = crear_embeddings()
    marca = os.path.join(carpeta, "COMPLETO")  # evita reutilizar un índice a medio calcular
    if os.path.exists(marca):
        progreso(0.9, desc="Índice ya calculado: cargándolo del disco")
        chroma = Chroma(collection_name=nombre_coleccion, embedding_function=emb,
                        persist_directory=carpeta, collection_metadata={"hnsw:space": "cosine"})
    else:
        shutil.rmtree(carpeta, ignore_errors=True)
        chroma = Chroma(collection_name=nombre_coleccion, embedding_function=emb,
                        persist_directory=carpeta, collection_metadata={"hnsw:space": "cosine"})
        lote = 16
        for i in range(0, len(fragmentos), lote):
            progreso(i / len(fragmentos),
                     desc=f"Calculando embeddings: {i}/{len(fragmentos)} fragmentos")
            chroma.add_documents(fragmentos[i:i + lote])
        with open(marca, "w") as f:
            f.write("ok")
    _documento.update(chroma=chroma, fragmentos=fragmentos,
                      descripcion=descripcion.strip(), nombre=os.path.basename(ruta))
    return (f"✅ **{_documento['nombre']}** cargado: {len(paginas)} páginas → "
            f"{len(fragmentos)} fragmentos.\n\nDescripción: *{_documento['descripcion']}*")


def buscar_documentos(consulta: str) -> str:
    """Busca en Chroma los fragmentos más parecidos a la consulta (herramienta del agente)."""
    docs = _documento["chroma"].similarity_search(consulta, k=K_FRAGMENTOS)
    return "\n\n".join(f"[Página {d.metadata.get('page', 0) + 1}] {d.page_content}" for d in docs)


def mostrar_fragmentos(docs):
    return "\n\n".join(
        f"**[Página {d.metadata.get('page', 0) + 1}]** {d.page_content[:500]}…" for d in docs
    )


# ------------------------------------------------------------
# 3. RAG con arnés: solo responde lo que está en el PDF
# ------------------------------------------------------------
# Un modelo pequeño no obedece de forma fiable "responde solo con el documento". Por eso el
# arnés no depende del prompt: tres filtros deterministas rodean al modelo.
#   1. Distancia: si ni el fragmento más cercano se parece a la pregunta, se rechaza.
#   2. Términos: los términos clave de la pregunta deben aparecer en los fragmentos
#      recuperados (rechaza temas cercanos pero ausentes, p. ej. "MOSFET" si el PDF no lo trae).
#   3. Soporte: los términos de la respuesta deben estar en los fragmentos; si el modelo
#      agregó datos propios, se descarta su respuesta.
PALABRAS_VACIAS = set(
    "que es un una el la los las de del en y a para por con como cual cuales cuanto cuantos "
    "cuantas quien quienes se su sus lo al o e son tiene tienen hay dice dicen sobre acerca "
    "funciona sirve significa define establece segun ser esta este esto estos estas".split()
)
PROMPT_RAG = """Responde la PREGUNTA usando SOLO el CONTEXTO. No agregues datos que no estén en el contexto.
Si el contexto no contiene la respuesta, responde exactamente: NO_HAY_INFORMACION

CONTEXTO:
{contexto}

PREGUNTA: {pregunta}

RESPUESTA:"""


def _normalizar(texto):
    """Minúsculas, sin tildes ni signos: para comparar texto de forma tolerante."""
    texto = unicodedata.normalize("NFD", texto.lower())
    texto = "".join(c for c in texto if unicodedata.category(c) != "Mn")
    return re.sub(r"[^a-z0-9]+", " ", texto).strip()


def _terminos(texto, min_largo=3):
    return [w for w in _normalizar(texto).split() if w not in PALABRAS_VACIAS and len(w) >= min_largo]


def _fraccion_en_contexto(texto, contexto, min_largo=3):
    """Fracción de términos de `texto` que aparecen (por raíz de 5 letras) en `contexto`."""
    terminos, base = _terminos(texto, min_largo), _normalizar(contexto)
    if not terminos:
        return None
    return sum(1 for w in terminos if w[:5] in base) / len(terminos)


def rag_con_arnes(pregunta, llm, chroma, umbral=UMBRAL_DISTANCIA):
    """Devuelve (respuesta, detalle, aceptada). Pura lógica: no depende de Gradio."""
    encontrados = chroma.similarity_search_with_score(pregunta, k=K_FRAGMENTOS)
    distancia = encontrados[0][1]
    fuentes = mostrar_fragmentos([d for d, _ in encontrados])
    if distancia > umbral:
        return SIN_INFORMACION, (f"🛑 Filtro 1 (distancia): el fragmento más cercano está a "
                                 f"{distancia:.2f} > {umbral:.2f}; la pregunta no trata del documento."), False
    contexto = "\n\n".join(d.page_content for d, _ in encontrados)

    cobertura = _fraccion_en_contexto(pregunta, contexto)
    if cobertura is not None and cobertura < MIN_TERMINOS:
        return SIN_INFORMACION, (f"🛑 Filtro 2 (términos): solo {cobertura:.0%} de los términos de la "
                                 f"pregunta aparecen en los fragmentos recuperados.\n\n{fuentes}"), False

    crudo = llm.invoke(PROMPT_RAG.format(contexto=contexto, pregunta=pregunta)).content.strip()
    if "NO_HAY_INFORMACION" in crudo.upper().replace(" ", "_") or not crudo:
        return SIN_INFORMACION, (f"🛑 El modelo indicó que el contexto no contiene la respuesta. Si el dato sí está en el PDF, "
                                 f"el modelo es demasiado pequeño para el arnés (`llama3.2:1b` lo hace siempre): "
                                 f"probá `{MODELO_RAG}`.\n\n{fuentes}"), False

    # Respuestas cortas o simbólicas (p. ej. "-Rf/R1"): términos de 2 letras; sin términos, se
    # exige que el texto completo aparezca en el contexto.
    soporte = _fraccion_en_contexto(crudo, contexto, min_largo=2)
    if soporte is None:
        soporte = 1.0 if _normalizar(crudo) in _normalizar(contexto) else 0.0
    if soporte < MIN_SOPORTE:
        return SIN_INFORMACION, (f"🛑 Filtro 3 (soporte): solo {soporte:.0%} de los términos de la respuesta "
                                 f"del modelo están en el documento, así que se descartó.\n\n{fuentes}"), False
    return crudo, (f"✅ Distancia {distancia:.2f} · términos {cobertura if cobertura is not None else 1:.0%} · "
                   f"soporte {soporte:.0%}\n\n{fuentes}"), True


def responder(pregunta, modelo):
    if not pregunta or not pregunta.strip():
        raise gr.Error("Escribí una pregunta.")
    if _documento["chroma"] is None:
        raise gr.Error("Primero cargá un PDF con su descripción.")
    llm = crear_llm(modelo or MODELO_RAG, temperatura=0)
    respuesta, detalle, _ = rag_con_arnes(pregunta.strip(), llm, _documento["chroma"])
    return respuesta, detalle


# ------------------------------------------------------------
# 4. Interfaz
# ------------------------------------------------------------
def construir_pestana_agentes():
    """Crea la pestaña "Agentes". Debe llamarse dentro de un bloque `with gr.Tabs():`.
    No importa LangChain ni bloquea al iniciar: todo se carga al usarlo."""
    with gr.Tab("Agentes"):
        gr.Markdown(
            "## Agentes con modelos de lenguaje locales (Ollama + LangChain)\n"
            "1. **Verificá la conexión** con Ollama.\n"
            "2. **Subí un PDF** y escribí su descripción (obligatoria).\n"
            "3. **Preguntá**: el asistente responde **solo** con lo que dice el documento; si la "
            "respuesta no está, contesta que no tiene información."
        )
        btn_conexion = gr.Button("Verificar conexión")
        estado_conexion = gr.Markdown()

        with gr.Row():
            pdf = gr.File(label="PDF", file_types=[".pdf"])
            with gr.Column():
                descripcion = gr.Textbox(label="Descripción del documento (obligatoria)",
                                         placeholder="Ej.: reglamento técnico de instalaciones eléctricas (RETIE)")
                btn_pdf = gr.Button("Cargar documento", variant="primary")
        estado_pdf = gr.Markdown()
        modelo_rag = gr.Dropdown([MODELO_RAG], value=MODELO_RAG,
                                 label="Modelo para el documento (recomendado: qwen2.5:1.5b)",
                                 allow_custom_value=True)
        pregunta = gr.Textbox(label="Pregunta sobre el documento")
        btn_preguntar = gr.Button("Preguntar", variant="primary")
        respuesta = gr.Markdown(label="Respuesta")
        with gr.Accordion("Verificación del arnés y fragmentos usados", open=False):
            contexto = gr.Markdown()

        btn_conexion.click(verificar_conexion, None, [estado_conexion, modelo_rag])
        btn_pdf.click(con_errores(cargar_pdf), [pdf, descripcion], estado_pdf)
        btn_preguntar.click(con_errores(responder), [pregunta, modelo_rag], [respuesta, contexto])
