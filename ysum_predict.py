import io
from pathlib import Path

import numpy as np
from PIL import Image
import joblib
import torch
from torchvision.models import resnet18, ResNet18_Weights

import ysum_core_v2 as core

AE_SUTUNLAR = [
    "A_U", "A_S", "A_B_chance", "A_open_pixel_fraction_p",
    "A_threshold_mean", "A_coverage", "segmentation_valid",
    "mask_area_fraction", "B_edge", "C_colors",
    "D_entropy_bits", "E_spatial_color_tv",
]

UYARI = ("Arastirma amacli model tahmini; klinik tani veya risk degildir. "
         "Bagimsiz test yapilmamistir.")

_onbellek = {}


def _yukle(model_yolu):
    if "bundle" not in _onbellek:
        bundle = joblib.load(model_yolu)
        if list(bundle["ae_features"]) != AE_SUTUNLAR:
            raise ValueError("Model A-E sutun sirasi beklenenden farkli.")
        agirliklar = ResNet18_Weights.DEFAULT
        r_model = resnet18(weights=agirliklar)
        r_model.fc = torch.nn.Identity()
        r_model.eval().requires_grad_(False)
        _onbellek["bundle"] = bundle
        _onbellek["prep"] = agirliklar.transforms()
        _onbellek["r_model"] = r_model
    return _onbellek


def _ae_vektor(raw):
    image = core.image_from_bytes(raw)
    analiz = core.gorsel_analiz(
        image, k=2, n_angles=180, step_px=4,
        center_adjust=False, with_heat=False,
    )
    seg = core.segment_lesion(analiz["rgb"])
    feat = core.lesion_features(analiz["rgb"], seg)
    detay = {
        "A_U": analiz["U"], "A_S": analiz["S"],
        "A_B_chance": analiz["B_chance"],
        "A_open_pixel_fraction_p": analiz["p"],
        "A_threshold_mean": analiz["threshold"],
        "A_coverage": analiz["coverage"],
        "segmentation_valid": float(feat["segmentation_valid"]),
        "mask_area_fraction": feat["area_fraction"],
        "B_edge": feat["B_edge"], "C_colors": feat["C_colors"],
        "D_entropy_bits": feat["D_entropy_bits"],
        "E_spatial_color_tv": feat["E_spatial_color_tv"],
    }
    vektor = [float(detay[c]) for c in AE_SUTUNLAR]
    return vektor, detay


def tahmin_yap(raw, model_yolu):
    """raw: gorselin ham baytlari. Donus: nv/mel yuzdeleri ve uyari."""
    c = _yukle(model_yolu)
    img = Image.open(io.BytesIO(raw)).convert("RGB")
    with torch.no_grad():
        r_vec = c["r_model"](c["prep"](img).unsqueeze(0)).cpu().numpy()[0]
    ae_vec, ae_detay = _ae_vektor(raw)
    X = np.hstack([r_vec.astype(np.float64),
                   np.asarray(ae_vec, dtype=np.float64)]).reshape(1, -1)
    p_nv, p_mel = c["bundle"]["model"].predict_proba(X)[0]
    return {
        "p_nv": float(p_nv),
        "p_mel": float(p_mel),
        "uyari": UYARI,
        "ae": ae_detay,
    }
