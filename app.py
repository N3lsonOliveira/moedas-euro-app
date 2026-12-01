"""App de classificação de moedas de euro (IC - Fase III).
Executar:  streamlit run app.py
Procura o modelo em (por ordem): variável IC_MODEL_DIR, ./modelo, ../models/final.
A pasta do modelo tem de conter: modelo_final.keras, classes.json, config_preproc.json.
Parâmetros: LIMIAR_CONFIANCA (prob. máxima abaixo da qual se avisa o utilizador)."""
import io, json, os, time
from pathlib import Path

import numpy as np
import pandas as pd
import streamlit as st
from PIL import Image, ImageOps

from recorte import balanco_brancos, recortar

LIMIAR_CONFIANCA = 0.50
AQUI = Path(__file__).resolve().parent
NOMES = {"1cent": "1 cêntimo", "2cents": "2 cêntimos", "5cents": "5 cêntimos", "10cents": "10 cêntimos",
         "20cents": "20 cêntimos", "50cents": "50 cêntimos", "1euro": "1 euro", "2euro": "2 euros"}

st.set_page_config(page_title="Classificador de moedas de euro", page_icon="🪙", layout="centered")


def _model_dir() -> Path:
    for c in (os.environ.get("IC_MODEL_DIR"), AQUI / "modelo", AQUI.parent / "models" / "final"):
        if c and (Path(c) / "modelo_final.keras").exists():
            return Path(c)
    raise FileNotFoundError("modelo_final.keras não encontrado (ver docstring de app.py).")


@st.cache_resource(show_spinner="A carregar o modelo…")
def carregar():
    import tensorflow as tf
    d = _model_dir()
    pp = json.loads((d / "config_preproc.json").read_text(encoding="utf-8"))
    classes = json.loads((d / "classes.json").read_text(encoding="utf-8"))["classes"]
    return tf.keras.models.load_model(d / "modelo_final.keras", compile=False), classes, pp


def preparar(img: Image.Image, size: int) -> np.ndarray:
    """Mesmo pré-processamento do treino: RGB, 0-255, resize bilinear SEM manter proporção; normalização está no modelo."""
    import tensorflow as tf
    img = ImageOps.exif_transpose(img).convert("RGB")
    x = tf.image.resize(np.asarray(img, dtype="float32"), (size, size), method="bilinear").numpy()
    return x[None].astype("float32")


def prever(img: Image.Image, usar_recorte=True, usar_wb=False, usar_tta=True):
    """Devolve (classes, probabilidades, imagem usada, moeda_detetada). TTA = média sobre rotações de 0/90/180/270°."""
    model, classes, pp = carregar()
    img = ImageOps.exif_transpose(img).convert("RGB")
    detetada = None
    if usar_recorte:
        img, detetada = recortar(img)
    if usar_wb:
        img = balanco_brancos(img)
    rots = (0, 90, 180, 270) if usar_tta else (0,)
    lote = np.concatenate([preparar(img.rotate(a, expand=True), pp["img_size"]) for a in rots])
    return classes, model.predict(lote, verbose=0).mean(0), img, detetada


st.title("🪙 Classificador de moedas de euro")
st.caption("Transfer learning (EfficientNetB0). Envia uma foto ou tira uma com a câmara. "
           "Funciona melhor com a moeda centrada, **face comum (valor)** visível e fundo simples.")

if "hist" not in st.session_state:
    st.session_state.hist = []

with st.sidebar:
    st.header("Pré-processamento")
    usar_recorte = st.checkbox("Recortar moeda automaticamente", True, help="Deteta o círculo da moeda e recorta um quadrado à volta.")
    usar_wb = st.checkbox("Corrigir cor da luz (balanço de brancos)", False)
    usar_tta = st.checkbox("Média de 4 rotações (mais robusto)", True)
    st.caption("Compara com/sem cada opção nas tuas fotos e usa a melhor combinação.")

modo = st.radio("Origem da imagem", ["Carregar ficheiro", "Câmara"], horizontal=True)
imagens = []
if modo == "Carregar ficheiro":
    for f in st.file_uploader("Imagens (JPG/PNG)", type=["jpg", "jpeg", "png", "webp"], accept_multiple_files=True) or []:
        imagens.append((f.name, f.getvalue()))
else:
    c = st.camera_input("Tira uma foto à moeda")
    if c is not None:
        imagens.append((f"camara_{int(time.time())}.jpg", c.getvalue()))

for nome, raw in imagens:
    try:
        img = Image.open(io.BytesIO(raw))
        classes, p, usada, detetada = prever(img, usar_recorte, usar_wb, usar_tta)
    except Exception as e:
        st.error(f"Não foi possível processar «{nome}»: {e}")
        continue
    i = int(np.argmax(p)); conf = float(p[i])
    st.divider()
    col1, col2 = st.columns([1, 1])
    col1.image(usada, caption=nome + (" (recortada)" if detetada else ""), use_container_width=True)
    if usar_recorte and not detetada:
        col1.warning("Moeda não detetada: a usar a imagem inteira. Aproxima-te e usa fundo liso.")
    col2.metric("Classe prevista", NOMES.get(classes[i], classes[i]), f"{conf:.1%} de confiança", delta_color="off")
    if conf < LIMIAR_CONFIANCA:
        col2.warning(f"Confiança baixa (< {LIMIAR_CONFIANCA:.0%}). Tenta outra foto: moeda centrada, boa luz, fundo liso.")
    top2 = np.argsort(p)[::-1][:2]
    col2.caption("2.ª hipótese: " + f"{NOMES.get(classes[top2[1]], classes[top2[1]])} ({p[top2[1]]:.1%})")
    df = pd.DataFrame({"classe": [NOMES.get(c, c) for c in classes], "probabilidade": p}).set_index("classe")
    st.bar_chart(df, y="probabilidade", horizontal=True)
    chave = (nome, len(raw))
    if chave not in {h["_k"] for h in st.session_state.hist}:
        st.session_state.hist.append(dict(_k=chave, hora=time.strftime("%H:%M:%S"), imagem=nome,
                                          previsao=NOMES.get(classes[i], classes[i]), confianca=round(conf, 3)))

if st.session_state.hist:
    st.divider(); st.subheader("Testes anteriores (esta sessão)")
    st.dataframe(pd.DataFrame(st.session_state.hist).drop(columns="_k").iloc[::-1], use_container_width=True, hide_index=True)
    if st.button("Limpar histórico"):
        st.session_state.hist = []; st.rerun()
