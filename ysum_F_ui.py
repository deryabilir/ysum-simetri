# ysum_F_ui.py
# Ayrintili Lezyon Inceleme paneli.
# Bolumler: gorsel ve sinir, sinir acilimi, kutu sayma, log-log dogrusu,
# veri kumesi dagilimi, ozet ve analiz sonucu (JSON'dan).
# Arastirma amacli. Tani, risk, evre veya derinlik bilgisi vermez.
# Kullanim (github_app.py icinde): import ysum_F_ui  ->  ysum_F_ui.goster(core)

import json
import os

import matplotlib.pyplot as plt
import numpy as np
import streamlit as st
from scipy import ndimage

EPS = [2, 4, 8, 16, 32, 64]
ACI_KUTU = 360
KOMSU = 5
RENK_MAX = 60.0
KESKIN_ESIK = 30.0
BOS_UYARI_ORAN = 0.20
GORSEL_BOYUT = 200

F_OZET_YOL = os.path.join(
    os.path.dirname(os.path.abspath(__file__)), "ysum_F_ozet_v1.json")


# ---------------- Fraktal (F) hesabi: ysum_F_5919_v1.py ile birebir ----------------

def sinir(mask):
    return mask & ~ndimage.binary_erosion(mask)


def kutu_blok(bnd, e):
    h, w = bnd.shape
    H = -(-h // e) * e
    W = -(-w // e) * e
    pad = np.zeros((H, W), dtype=bool)
    pad[:h, :w] = bnd
    return pad.reshape(H // e, e, W // e, e).any(axis=(1, 3))


def fraktal(bnd):
    if not bnd.any():
        return float("nan"), [0] * len(EPS), float("nan"), None, None, float("nan")
    ns = [int(kutu_blok(bnd, e).sum()) for e in EPS]
    x = np.log(1.0 / np.array(EPS, dtype=float))
    y = np.log(np.array(ns, dtype=float))
    d, b = np.polyfit(x, y, 1)
    yhat = d * x + b
    ss_tot = float(np.sum((y - y.mean()) ** 2))
    r2 = float(1.0 - np.sum((y - yhat) ** 2) / ss_tot) if ss_tot > 0 else float("nan")
    return float(d), ns, r2, x, y, float(b)


def kontrol_degerleri():
    b = 200
    yy, xx = np.mgrid[0:b, 0:b].astype(float)
    c = (b - 1) / 2.0
    rr = np.sqrt((yy - c) ** 2 + (xx - c) ** 2)
    daire = sinir(rr <= 80)
    rnd = np.random.default_rng(7)
    duzensiz = sinir(rr <= 80 + rnd.uniform(-3, 3, size=(b, b)))
    return fraktal(daire)[0], fraktal(duzensiz)[0]


# ---------------- Sinir acilimi ve yon degisimi ----------------

def acilim(mask, bnd):
    cy, cx = ndimage.center_of_mass(mask)
    r_es = float(np.sqrt(mask.sum() / np.pi))
    by, bx = np.nonzero(bnd)
    dy = by - cy
    dx = bx - cx
    th = np.degrees(np.arctan2(dy, dx)) % 360.0
    rr = np.hypot(dy, dx)
    kutu = np.minimum(np.floor(th).astype(int), ACI_KUTU - 1)

    rmax = np.full(ACI_KUTU, -np.inf)
    np.maximum.at(rmax, kutu, rr)
    dolu = np.isfinite(rmax)
    if dolu.sum() < 3:
        return None

    idx = np.arange(ACI_KUTU)
    rf = np.interp(idx, idx[dolu], rmax[dolu], period=ACI_KUTU)
    t = np.radians(idx)
    px = cx + rf * np.cos(t)
    py = cy + rf * np.sin(t)

    turn = np.zeros(ACI_KUTU)
    for i in range(ACI_KUTU):
        i_geri = (i - KOMSU) % ACI_KUTU
        i_ileri = (i + KOMSU) % ACI_KUTU
        v1 = np.array([px[i] - px[i_geri], py[i] - py[i_geri]])
        v2 = np.array([px[i_ileri] - px[i], py[i_ileri] - py[i]])
        n1, n2 = np.linalg.norm(v1), np.linalg.norm(v2)
        if n1 > 0 and n2 > 0:
            turn[i] = np.degrees(np.arccos(np.clip(np.dot(v1, v2) / (n1 * n2), -1.0, 1.0)))

    return {
        "rf_norm": rf / r_es,
        "turn": turn,
        "bos_oran": float(1.0 - dolu.mean()),
        "bnd_y": by,
        "bnd_x": bx,
        "bnd_turn": turn[kutu],
        "keskin_pay": float(np.mean(turn >= KESKIN_ESIK)),
        "cx": float(cx),
        "cy": float(cy),
    }


# ---------------- Analiz (onbellekli) ----------------

@st.cache_data(show_spinner="Sınır ve ölçümler hesaplanıyor...")
def _analiz(raw, _core):
    image = _core.image_from_bytes(raw)
    analiz = _core.gorsel_analiz(image, k=2, n_angles=180, step_px=4,
                                 center_adjust=False, with_heat=False)
    rgb = np.asarray(analiz["rgb"])
    seg = _core.segment_lesion(analiz["rgb"])
    mask = np.asarray(seg["mask"], dtype=bool)
    if mask.shape != (GORSEL_BOYUT, GORSEL_BOYUT):
        raise ValueError("Maske boyutu beklenenden farkli: %s" % (mask.shape,))
    bnd = sinir(mask)
    d, ns, r2, x, y, b = fraktal(bnd)
    kenara = bool(mask[0, :].any() or mask[-1, :].any()
                  or mask[:, 0].any() or mask[:, -1].any())
    return {
        "rgb": rgb,
        "mask": mask,
        "bnd": bnd,
        "seg_valid": bool(seg["valid"]),
        "alan": float(mask.mean()),
        "kenara": kenara,
        "d": d, "ns": ns, "r2": r2, "x": x, "y": y, "b": b,
        "ac": acilim(mask, bnd),
    }


# ---------------- Veri kumesi ozeti (kimliksiz JSON) ----------------

def ozet_oku():
    if not os.path.exists(F_OZET_YOL):
        return None
    with open(F_OZET_YOL, encoding="utf-8") as f:
        return json.load(f)


def yuzde_alt(edges, hist, d):
    edges = np.asarray(edges, dtype=float)
    h = np.asarray(hist, dtype=float)
    toplam = h.sum()
    if toplam <= 0:
        return float("nan")
    if d <= edges[0]:
        return 0.0
    if d >= edges[-1]:
        return 100.0
    cum = np.concatenate([[0.0], np.cumsum(h)])
    i = int(np.searchsorted(edges, d, side="right") - 1)
    frac = (d - edges[i]) / (edges[i + 1] - edges[i])
    return float(100.0 * (cum[i] + frac * h[i]) / toplam)


def bant(yuzde):
    if yuzde < 25:
        return "alt çeyrek: düz / düşük sınır karmaşıklığı"
    if yuzde <= 75:
        return "orta düzey sınır karmaşıklığı"
    return "üst çeyrek: yüksek sınır karmaşıklığı"


def fm(v, n=3):
    return f"{v:.{n}f}" if isinstance(v, (int, float)) and np.isfinite(v) else "–"


def aralik(v):
    try:
        return f"[{v[0]:.3f}, {v[1]:.3f}]"
    except (TypeError, IndexError, KeyError):
        return "–"


# ---------------- Figurler ----------------

def fig_gorsel(s):
    fig, ax = plt.subplots(figsize=(4.2, 4.2))
    ax.imshow(s["rgb"])
    by, bx = np.nonzero(s["bnd"])
    ax.scatter(bx, by, s=1.5, c="yellow", marker="s", linewidths=0)
    ac = s["ac"]
    if ac is not None:
        sert = ac["bnd_turn"] >= KESKIN_ESIK
        ax.scatter(ac["bnd_x"][sert], ac["bnd_y"][sert], s=3,
                   c="magenta", marker="s", linewidths=0)
        ax.plot(ac["cx"], ac["cy"], marker="+", color="cyan",
                markersize=10, mew=1.5)
    ax.set_axis_off()
    return fig


def fig_acilim(ac):
    th = np.arange(ACI_KUTU)
    fig, ax = plt.subplots(figsize=(6, 4.2))
    ax.plot(th, ac["rf_norm"], color="0.6", lw=0.8)
    sc = ax.scatter(th, ac["rf_norm"], c=ac["turn"], cmap="magma",
                    vmin=0, vmax=RENK_MAX, s=6)
    ax.axhline(1.0, color="black", ls=":", lw=0.8)
    ax.set_xlim(0, ACI_KUTU)
    ax.set_xlabel("açı (°)")
    ax.set_ylabel("r / r_eş")
    fig.colorbar(sc, ax=ax, label="yön değişimi (°)")
    return fig


def fig_izgara(s, e):
    rgb = s["rgb"]
    bnd = s["bnd"]
    h, w = bnd.shape
    tam = np.kron(kutu_blok(bnd, e), np.ones((e, e), dtype=bool)).astype(bool)[:h, :w]
    ov = np.zeros((h, w, 4))
    ov[tam] = [0.0, 0.8, 1.0, 0.35]
    ov[bnd] = [1.0, 1.0, 0.0, 1.0]
    fig, ax = plt.subplots(figsize=(4.2, 4.2))
    ax.imshow(rgb)
    ax.imshow(ov)
    ax.vlines(np.arange(0, w + 1, e) - 0.5, -0.5, h - 0.5,
              colors="white", linewidth=0.25, alpha=0.5)
    ax.hlines(np.arange(0, h + 1, e) - 0.5, -0.5, w - 0.5,
              colors="white", linewidth=0.25, alpha=0.5)
    ax.set_axis_off()
    ax.set_title("ε = %d   |   N = %d" % (e, s["ns"][EPS.index(e)]))
    return fig


def fig_loglog(s):
    x, y, d, b, r2 = s["x"], s["y"], s["d"], s["b"], s["r2"]
    fig, ax = plt.subplots(figsize=(5, 4.2))
    ax.plot(x, y, "o", color="tab:purple", label="ölçülen")
    for e, xi, yi in zip(EPS, x, y):
        ax.annotate("ε=%d" % e, (xi, yi), fontsize=7,
                    xytext=(4, 4), textcoords="offset points")
    xx = np.linspace(x.min(), x.max(), 50)
    ax.plot(xx, d * xx + b, "-", color="black", lw=1, label="en küçük kareler")
    ax.set_xlabel("log(1/ε)")
    ax.set_ylabel("log N")
    ax.set_title("D = %.3f   R² = %.3f" % (d, r2))
    ax.legend(loc="upper left", fontsize=8)
    return fig


def fig_dagilim(oz, d):
    edges = np.asarray(oz["bin_kenarlari"], dtype=float)
    orta = (edges[:-1] + edges[1:]) / 2.0
    fig, ax = plt.subplots(figsize=(5, 3.4))
    for grup, ad, renk in (("nv", "nevüs", "tab:blue"), ("mel", "melanom", "tab:red")):
        h = np.asarray(oz["ana"][grup]["hist_sayim"], dtype=float)
        ax.step(orta, h / h.sum(), where="mid", color=renk, label=ad)
    ax.axvline(d, color="black", ls="--", lw=1, label="bu görsel (D=%.3f)" % d)
    ax.set_xlabel("F (D)")
    ax.set_ylabel("oran (grup içi)")
    ax.legend(fontsize=8)
    return fig


# ---------------- Metin bloklari ----------------

def ozet_panel(s, oz):
    ac = s["ac"]
    d = s["d"]
    satirlar = [
        f"- **F (D):** {fm(d)}",
        f"- **log-log uyumu (R²):** {fm(s['r2'])}",
    ]
    if ac is not None:
        satirlar.append(f"- **Keskin dönüş payı (≥ 30°):** %{100 * ac['keskin_pay']:.0f}")
    if oz is not None and np.isfinite(d):
        birlesik = (np.asarray(oz["ana"]["nv"]["hist_sayim"], dtype=float)
                    + np.asarray(oz["ana"]["mel"]["hist_sayim"], dtype=float))
        y = yuzde_alt(oz["bin_kenarlari"], birlesik, d)
        satirlar.append(f"- **Veri kümesindeki yeri:** görsellerin yaklaşık %{y:.0f}'i bu değerin altında (histogramdan)")
        satirlar.append(f"- **Geometrik bant:** {bant(y)}")
        satirlar.append(
            f"- **Medyanlar (seg_valid=1):** nevüs {oz['ana']['nv']['medyan']:.3f}, "
            f"melanom {oz['ana']['mel']['medyan']:.3f}")
    st.markdown("\n".join(satirlar))


def ayirt_panel(oz):
    ay = (oz or {}).get("ayirt")
    if not ay:
        st.info("Ayrım analizi sonucu henüz hazır değil (ysum_F_ayirt_v1.py çıktısı bekleniyor).")
        return
    st.markdown(
        f"- **F tek başına AUC:** {fm(ay.get('auc_F'))} {aralik(ay.get('auc_F_ci95'))}\n"
        f"- **B ve alanın üstüne F katkısı (ΔAUC):** {fm(ay.get('delta_auc'))} {aralik(ay.get('delta_auc_ci95'))}"
    )
    if ay.get("karar"):
        st.info(ay["karar"])


# ---------------- Ana fonksiyon ----------------
def fig_3b_sinir(s):
    fig = plt.figure(figsize=(4.2, 4.2))
    ax = fig.add_subplot(projection="3d")
    ac = s["ac"]
    if ac is None or len(ac["bnd_turn"]) == 0:
        ax.text2D(0.1, 0.5, "Veri yetersiz")
        return fig
    n = s["mask"].shape[0]
    ax.scatter(ac["bnd_x"], ac["bnd_y"], ac["bnd_turn"],
               c=ac["bnd_turn"], cmap="viridis", s=2, vmin=0, vmax=60)
    ax.set_xlim(0, n)
    ax.set_ylim(n, 0)
    ax.set_xlabel("x (piksel)", fontsize=7)
    ax.set_ylabel("y (piksel)", fontsize=7)
    ax.set_zlabel("yön değişimi (°)", fontsize=7)
    ax.tick_params(labelsize=6)
    return fig


def fig_3b_yuzey(s):
    import matplotlib.pyplot as plt
    from scipy import ndimage

    m = np.asarray(s["mask"]).astype(bool)
    bnd = np.asarray(s["bnd"]).astype(bool)

    # Z: maske içinde sınıra uzaklık (piksel). Sınırda 0, merkezde en yüksek.
    z = ndimage.distance_transform_edt(m).astype(float)
    z[~m] = 0.0

    h, w = z.shape
    yy, xx = np.mgrid[0:h, 0:w]

    fig = plt.figure(figsize=(5.2, 4.6))
    ax = fig.add_subplot(projection="3d")
    ax.plot_surface(
        xx, yy, z,
        cmap="plasma", linewidth=0, antialiased=True,
        rstride=2, cstride=2, alpha=0.95,
    )

    # Taban: lezyon sınırı (Z = 0)
    by, bx = np.nonzero(bnd)
    ax.scatter(bx, by, z[by, bx], s=6, depthshade=False, c="gold")

    ax.set_xlabel("x (piksel)")
    ax.set_ylabel("y (piksel)")
    ax.set_zlabel("sınıra uzaklık (piksel)")
    ax.set_xlim(0, w)
    ax.set_ylim(h, 0)
    ax.set_zlim(0, max(float(z.max()), 1.0))
    ax.view_init(elev=35, azim=-65)
    fig.tight_layout()
    return fig
def goster(core):
    st.header("Ayrıntılı Lezyon İnceleme")
    st.caption("Araştırma amaçlı.")

    dosya = st.file_uploader("Lezyon görseli (JPG veya PNG)",
                             type=["jpg", "jpeg", "png"], key=f"f_panel_yukle_{st.session_state.get('f_sayac', 0)}")
    if dosya is None:
        st.info("Ayrıntılı inceleme için bir lezyon görseli yükleyin.")
        return

    try:
        s = _analiz(dosya.getvalue(), core)
    except Exception as hata:
        st.error("Görsel işlenemedi: %s" % hata)
        return

    oz = ozet_oku()
    kd, ku = kontrol_degerleri()
    ac = s["ac"]

    # Satir 1: gorsel ve acilim
    c1, c2 = st.columns(2)
    with c1:
        st.markdown("**1. Görsel ve sınır**")
        fig = fig_gorsel(s)
        st.pyplot(fig)
        plt.close(fig)
        st.caption("Sarı: sınır. Macenta: keskin dönüş (≥ 30°). Artı: merkez.")
        fig3 = fig_3b_yuzey(s)
        st.pyplot(fig3)
        plt.close(fig3)
        st.caption(
                "3B yüzey: her pikselin lezyon sınırına uzaklığı (piksel). "
                "Dikey eksen derinlik değildir; tepeler sınırdan en uzak noktaları gösterir."
            )
    with c2:
        st.markdown("**2. Sınır açılımı**")
        if ac is None:
            st.warning("Sınır açılımı için yeterli açı kutusu yok.")
        else:
            fig = fig_acilim(ac)
            st.pyplot(fig)
            plt.close(fig)
        st.caption("Yatay: açı. Dikey: merkeze uzaklık / eşdeğer yarıçap. "
                   "Renk: yerel yön değişimi (sabit ölçek 0–60°).")

    # Satir 2: kutu sayma ve log-log
    e = st.select_slider("Kutu boyutu (ε)", options=EPS, value=8, key="f_eps")
    c3, c4 = st.columns(2)
    with c3:
        st.markdown("**3. Kutu sayma**")
        fig = fig_izgara(s, e)
        st.pyplot(fig)
        plt.close(fig)
        st.caption("Mavi kutular sınırın değdiği kutulardır. Kaydırıcı yalnızca bu görüntüyü değiştirir; D değeri değişmez.")
    with c4:
        st.markdown("**4. log(1/ε) – log(N)**")
        fig = fig_loglog(s)
        st.pyplot(fig)
        plt.close(fig)
        st.caption(f"Eğim D değeridir. Kontrol: tam daire D = {kd:.3f}, düzensiz kontrol D = {ku:.3f}.")

    # Satir 3: veri kumesi ve sonuc
    st.markdown("**5. Veri kümesi ve analiz sonucu**")
    c5, c6 = st.columns(2)
    with c5:
        if oz is None:
            st.warning("Veri kümesi özeti bulunamadı (ysum_F_ozet_v1.json). Dağılım gösterilemiyor.")
        elif np.isfinite(s["d"]):
            fig = fig_dagilim(oz, s["d"])
            st.pyplot(fig)
            plt.close(fig)
            st.caption("Grafik veri kümesinin kimliksiz özetidir. Yüklediğiniz görsel bu özete dahil değildir.")
    with c6:
        ozet_panel(s, oz)
         # ayirt_panel(oz)

    # Uyarilar
    if not s["seg_valid"]:
        st.warning("Bu görselde otomatik sınır ölçümü güvenilir değil. D değeri bu görsel için yorumlanmamalı.")
    if s["kenara"]:
        st.warning("Lezyon maskesi görüntü kenarına değiyor. Sınırın bir kısmı kenardan kaynaklanabilir.")
    if ac is not None and ac["bos_oran"] > BOS_UYARI_ORAN:
        st.warning(f"Açı kapsamı düşük (boş açı oranı %{100 * ac['bos_oran']:.0f}). Açılım tahmini zayıf.")

    st.caption("Bu görsel tanı yerine geçmez.")