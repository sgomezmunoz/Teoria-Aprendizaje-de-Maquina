"""Pestaña de Agentes para la interfaz local (PROYECTO_LOCAL.py).

Trae a la interfaz el cuaderno Agentes_local_TAM_Ultima_Clase.ipynb: LangChain con
modelos locales de Ollama. Compara cuatro formas de responder sobre un PDF que sube el
usuario (LLM solo, agente clásico, RAG y Agentic RAG) y un agente de Pandas.

Requisitos (el cuaderno usa LangChain 0.2; aquí 0.3, que también instala en Python 3.13+):
    pip install "langchain>=0.3,<0.4" "langchain-community>=0.3,<0.4" \
        "langchain-experimental>=0.3,<0.4" "langchain-ollama>=0.2,<0.4" chromadb pypdf pandas tabulate
y Ollama corriendo (por defecto en http://localhost:11434) con los modelos:
    ollama pull llama3.2:1b
    ollama pull nomic-embed-text
"""
import functools
import hashlib
import json
import os
import shutil
import traceback
import urllib.request
import uuid

import gradio as gr


def _url_ollama():
    url = os.environ.get("OLLAMA_BASE_URL") or os.environ.get("OLLAMA_HOST") or "localhost:11434"
    if url.startswith("0.0.0.0"):
        url = url.replace("0.0.0.0", "localhost", 1)  # OLLAMA_HOST suele ser la IP de escucha
    return url if url.startswith("http") else f"http://{url}"


OLLAMA_URL = _url_ollama()
MODELO_CHAT = "llama3.2:1b"
MODELO_EMBEDDINGS = "nomic-embed-text"
CARPETA_INDICES = os.path.join(os.path.dirname(os.path.abspath(__file__)), "indices_rag")
N_CHUNKS_CLASICO = 4   # el agente clásico solo ve los primeros fragmentos
K_FRAGMENTOS = 4       # fragmentos que recupera el RAG
MODOS = ["LLM solo", "Agente clásico", "RAG", "Agentic RAG"]
PAQUETES = ('python -m pip install "langchain>=0.3,<0.4" "langchain-community>=0.3,<0.4" '
            '"langchain-experimental>=0.3,<0.4" "langchain-ollama>=0.2,<0.4" chromadb pypdf pandas tabulate')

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
    faltan = [m for m in (MODELO_CHAT, MODELO_EMBEDDINGS)
              if m not in modelos and f"{m}:latest" not in modelos]
    aviso = f"\n\n⚠️ Faltan modelos: {', '.join(f'`ollama pull {m}`' for m in faltan)}" if faltan else ""
    valor = MODELO_CHAT if MODELO_CHAT in chat else (chat[0] if chat else None)
    return (f"✅ Ollama conectado en `{OLLAMA_URL}`. Modelos: {', '.join(modelos)}{aviso}",
            gr.update(choices=chat, value=valor))


def crear_llm(modelo):
    from langchain_ollama import ChatOllama
    return ChatOllama(model=modelo or MODELO_CHAT, temperature=0.1, base_url=OLLAMA_URL)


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
    carpeta = os.path.join(CARPETA_INDICES, f"{huella}_{len(fragmentos)}")
    nombre_coleccion = f"doc_{huella}"
    emb = crear_embeddings()
    marca = os.path.join(carpeta, "COMPLETO")  # evita reutilizar un índice a medio calcular
    if os.path.exists(marca):
        progreso(0.9, desc="Índice ya calculado: cargándolo del disco")
        chroma = Chroma(collection_name=nombre_coleccion, embedding_function=emb,
                        persist_directory=carpeta)
    else:
        shutil.rmtree(carpeta, ignore_errors=True)
        chroma = Chroma(collection_name=nombre_coleccion, embedding_function=emb,
                        persist_directory=carpeta)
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
# 3. Las cuatro formas de responder
# ------------------------------------------------------------
def responder(pregunta, modo, modelo):
    if not pregunta or not pregunta.strip():
        raise gr.Error("Escribí una pregunta.")
    if modo != "LLM solo" and _documento["chroma"] is None:
        raise gr.Error("Primero cargá un PDF con su descripción.")
    llm = crear_llm(modelo)

    if modo == "LLM solo":
        # Solo el conocimiento interno del modelo (sus embeddings internos)
        return llm.invoke(pregunta).content, "*(no usa el documento)*"

    if modo == "Agente clásico":
        # Sin búsqueda vectorial: se le pasan directamente los primeros fragmentos
        from langchain.chains.question_answering import load_qa_chain
        docs = _documento["fragmentos"][:N_CHUNKS_CLASICO]
        cadena = load_qa_chain(llm=llm, chain_type="stuff")
        respuesta = cadena.invoke({"input_documents": docs, "question": pregunta})["output_text"]
        return respuesta, mostrar_fragmentos(docs)

    if modo == "RAG":
        # Recupera los K fragmentos más parecidos a la pregunta y responde con ellos
        from langchain.chains import RetrievalQA
        cadena = RetrievalQA.from_chain_type(
            llm=llm, chain_type="stuff",
            retriever=_documento["chroma"].as_retriever(search_kwargs={"k": K_FRAGMENTOS}),
            return_source_documents=True,
        )
        resultado = cadena.invoke({"query": pregunta})
        return resultado["result"], mostrar_fragmentos(resultado["source_documents"])

    # Agentic RAG: el modelo DECIDE si usa la herramienta de búsqueda y con qué consulta
    from langchain.agents import AgentExecutor, create_tool_calling_agent
    from langchain_core.prompts import ChatPromptTemplate
    from langchain_core.tools import StructuredTool

    # StructuredTool: el modelo ve un parámetro con nombre ("consulta"), más fácil de
    # usar para los modelos pequeños que el genérico "__arg1" de Tool
    # Los modelos pequeños a veces llaman a la herramienta con argumentos mal formados
    # (p. ej. {'function': ...} en vez de {'consulta': ...}). Se tolera: sin consulta
    # válida se busca con la pregunta del usuario, y si aun así falla el error vuelve al
    # modelo como texto en vez de romper la interfaz.
    def buscar(consulta: str = "") -> str:
        return buscar_documentos(consulta.strip() if isinstance(consulta, str) and consulta.strip()
                                 else pregunta)

    herramienta = StructuredTool.from_function(
        func=buscar, handle_validation_error=True, handle_tool_error=True,
        name="BUSCADOR_DOCUMENTO",
        description=f" usa este documento para: {_documento['descripcion']} ",
    )
    prompt = ChatPromptTemplate.from_messages([
        ("system", "Responde en español. Usa las herramientas cuando necesites información del documento. "
                   f"El documento disponible trata de: {_documento['descripcion']}."),
        ("human", "{input}"), ("placeholder", "{agent_scratchpad}"),
    ])
    agente = create_tool_calling_agent(llm, [herramienta], prompt)
    ejecutor = AgentExecutor(agent=agente, tools=[herramienta], max_iterations=4,
                             handle_parsing_errors=True, return_intermediate_steps=True)
    resultado = ejecutor.invoke({"input": pregunta})
    pasos = [
        f"**Paso {i}:** herramienta `{accion.tool}` con la consulta *{accion.tool_input}*\n\n{obs[:800]}…"
        for i, (accion, obs) in enumerate(resultado["intermediate_steps"], 1)
    ]
    if pasos:
        return resultado["output"], "\n\n---\n\n".join(pasos)

    # El modelo no ejecutó la herramienta (los modelos pequeños suelen escribir la llamada
    # como texto). Se hace una búsqueda de respaldo con la pregunta para no responder a ciegas.
    fragmentos = buscar_documentos(pregunta)
    final = llm.invoke(
        f"Responde en español usando solo este contexto del documento "
        f"({_documento['descripcion']}).\n\nContexto:\n{fragmentos}\n\nPregunta: {pregunta}"
    ).content
    aviso = ("⚠️ **El modelo no llamó a la herramienta** (los modelos pequeños suelen escribir la "
             "llamada como texto en vez de ejecutarla), así que se hizo una búsqueda de respaldo "
             "con tu pregunta: en este caso el resultado equivale a RAG, no es agéntico. "
             "Para ver el comportamiento agéntico real probá un modelo más grande, por ejemplo "
             "`llama3.2:3b`.\n\n---\n\n")
    return final, aviso + fragmentos[:2000] + "…"


# ------------------------------------------------------------
# 4. Agente de Pandas
# ------------------------------------------------------------
def tabla_ejemplo():
    import pandas as pd
    return pd.DataFrame({
        "producto": ["A", "B", "C", "D"],
        "ventas": [120, 340, 230, 410],
        "costos": [60, 200, 120, 300],
    })


def leer_tabla(archivo_csv):
    import pandas as pd
    if archivo_csv is None:
        return tabla_ejemplo()
    return pd.read_csv(archivo_csv if isinstance(archivo_csv, str) else archivo_csv.name)


def preguntar_pandas(pregunta, archivo_csv, modelo):
    if not pregunta or not pregunta.strip():
        raise gr.Error("Escribí una pregunta sobre la tabla.")
    from langchain_experimental.agents import create_pandas_dataframe_agent

    tabla = leer_tabla(archivo_csv)
    agente = create_pandas_dataframe_agent(
        crear_llm(modelo), tabla,
        agent_type="tool-calling",
        allow_dangerous_code=True,   # ejecuta el Python que genera el modelo
        include_df_in_prompt=True,
        number_of_head_rows=5,
        max_iterations=5,
        return_intermediate_steps=True,
        agent_executor_kwargs={"handle_parsing_errors": True},
    )
    resultado = agente.invoke({"input": pregunta})
    codigo = [
        f"```python\n{accion.tool_input.get('query', accion.tool_input) if isinstance(accion.tool_input, dict) else accion.tool_input}\n```\nResultado: `{str(obs)[:300]}`"
        for accion, obs in resultado.get("intermediate_steps", [])
    ]
    return resultado["output"], "\n\n".join(codigo) or "*(el agente no ejecutó código)*"


# ------------------------------------------------------------
# 5. Interfaz
# ------------------------------------------------------------
def construir_pestana_agentes():
    """Crea la pestaña "Agentes". Debe llamarse dentro de un bloque `with gr.Tabs():`.
    No importa LangChain ni bloquea al iniciar: todo se carga al usarlo."""
    with gr.Tab("Agentes"):
        gr.Markdown(
            "## Agentes con modelos de lenguaje locales (Ollama + LangChain)\n"
            "1. **Verificá la conexión** con Ollama y elegí el modelo.\n"
            "2. **Subí un PDF** y escribí su descripción (obligatoria): el Agentic RAG la usa "
            "para decidir cuándo consultar el documento.\n"
            "3. **Preguntá** y compará las cuatro formas de responder: *LLM solo* (sin documento), "
            "*Agente clásico* (primeros fragmentos, sin búsqueda), *RAG* (búsqueda por embeddings "
            "en Chroma) y *Agentic RAG* (el modelo decide si usa la herramienta de búsqueda)."
        )
        with gr.Row():
            btn_conexion = gr.Button("Verificar conexión")
            modelo = gr.Dropdown([MODELO_CHAT], value=MODELO_CHAT, label="Modelo de chat",
                                 allow_custom_value=True)
        estado_conexion = gr.Markdown()

        with gr.Tab("Documento (RAG)"):
            with gr.Row():
                pdf = gr.File(label="PDF", file_types=[".pdf"])
                with gr.Column():
                    descripcion = gr.Textbox(label="Descripción del documento (obligatoria)",
                                             placeholder="Ej.: reglamento técnico de instalaciones eléctricas (RETIE)")
                    btn_pdf = gr.Button("Cargar documento", variant="primary")
            estado_pdf = gr.Markdown()
            pregunta = gr.Textbox(label="Pregunta")
            modo = gr.Radio(MODOS, value="RAG", label="Forma de responder")
            btn_preguntar = gr.Button("Preguntar", variant="primary")
            respuesta = gr.Markdown(label="Respuesta")
            with gr.Accordion("Fragmentos / pasos que usó", open=False):
                contexto = gr.Markdown()

        with gr.Tab("Agente de Pandas"):
            gr.Markdown(
                "⚠️ **El agente ejecuta código Python generado por el modelo.** Usalo solo con "
                "datos de prueba, sin credenciales ni archivos personales. Los modelos pequeños "
                "pueden fallar al llamar herramientas; para comparar probá otro modelo local "
                "compatible con *tools* (por ejemplo `ollama pull llama3.2:3b`)."
            )
            csv = gr.File(label="CSV (opcional; si no subís nada se usa la tabla de ejemplo)",
                          file_types=[".csv"])
            vista_tabla = gr.Dataframe(value=tabla_ejemplo, label="Tabla", interactive=False)
            pregunta_p = gr.Textbox(label="Pregunta sobre la tabla",
                                    value="¿Qué producto tiene el mayor margen (ventas - costos) y cuánto es?")
            btn_pandas = gr.Button("Preguntar al agente", variant="primary")
            respuesta_p = gr.Markdown()
            with gr.Accordion("Código que ejecutó el agente", open=False):
                codigo_p = gr.Markdown()

        btn_conexion.click(verificar_conexion, None, [estado_conexion, modelo])
        btn_pdf.click(con_errores(cargar_pdf), [pdf, descripcion], estado_pdf)
        btn_preguntar.click(con_errores(responder), [pregunta, modo, modelo], [respuesta, contexto])
        csv.change(con_errores(leer_tabla), csv, vista_tabla)
        btn_pandas.click(con_errores(preguntar_pandas), [pregunta_p, csv, modelo],
                         [respuesta_p, codigo_p])
