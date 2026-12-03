import hashlib
import os
import shutil
import ssl
import tempfile
import urllib.request

import certifi
import streamlit as st

from ysum_predict import tahmin_yap

MODEL_URL = "https://github.com/deryabilir/ysum-simetri/releases/download/model-v1/ysum_resnet18_AE_calibrated_svm_v1.joblib"
MODEL_DOSYA_ADI = "ysum_resnet18_AE_calibrated_svm_v1.joblib"
MODEL_SHA256 = "cd7745891a1caaa2f240e74bc3ab38aa96e1bd97b3dea5542300b56e991ccb3c"


def _dosya_sha256(yol):
    h = hashlib.sha256()
    with open(yol, "rb") as f:
        for parca in iter(lambda: f.read(1 << 20), b""):
            h.update(parca)
    return h.hexdigest()


@st.cache_resource(show_spinner="Model Release'ten indiriliyor ve doğrulanıyor...")
def ysum_model_yolu():
    hedef_dir = os.path.join(tempfile.gettempdir(), "ysum_model_v1")
    os.makedirs(hedef_dir, exist_ok=True)
    hedef = os.path.join(hedef_dir, MODEL_DOSYA_ADI)
    if os.path.exists(hedef) and _dosya_sha256(hedef) == MODEL_SHA256:
        return hedef
    gecici = hedef + ".part"
    baglam = ssl.create_default_context(cafile=certifi.where())
    with urllib.request.urlopen(MODEL_URL, context=baglam, timeout=120) as yanit:
        with open(gecici, "wb") as dosya:
            shutil.copyfileobj(yanit, dosya)
    if _dosya_sha256(gecici) != MODEL_SHA256:
        os.remove(gecici)
        raise RuntimeError("Model SHA256 doğrulaması başarısız; model yüklenmedi.")
    os.replace(gecici, hedef)
    return hedef


def model_tahmini_goster(raw, baslik):
    try:
        tahmin = tahmin_yap(raw, ysum_model_yolu())
    except Exception as exc:
        st.error(f"{baslik}: model tahmini yapılamadı. {exc}")
        return
    p_nv = 100.0 * float(tahmin["p_nv"])
    p_mel = 100.0 * float(tahmin["p_mel"])
    st.markdown(f"**{baslik} — model tahmini (yüzde)**")
    c1, c2 = st.columns(2)
    c1.metric("Nevüs (nv)", f"%{p_nv:.1f}")
    c2.metric("Melanom (mel)", f"%{p_mel:.1f}")
    st.warning(
        "Araştırma amaçlı, klinik değil. Bu yüzdeler yalnızca bu veri kümesinde "
        "kalibre edilmiş model çıktılarıdır; tanı veya risk değildir. "
        "Bağımsız test yapılmamıştır."
    )
