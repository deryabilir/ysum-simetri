# ysum_F_ek.py
# Veri kümesi karşılaştırması, ayırt analizi sonucu ve F–B ilişkisi.
# Tüm sayılar ysum_F_ozet_v1.json ve ysum_F_nokta_v1.csv dosyalarından okunur.

import json
import os

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

JSON_YOL = os.path.join(os.path.dirname(os.path.abspath(__file__)), "ysum_F_ozet_v1.json")
NOKTA_YOL = os.path.join(os.path.dirname(os.path.abspath(__file__)), "ysum_F_nokta_v1.csv")

VERI_UYARI = (
    "Aşağıdaki değerler tüm veri kümesinden hesaplanmıştır. "
    "Yüklediğiniz görsele göre değişmez. Araştırma amaçlıdır, tanı yerine geçmez."
)
MODEL_DISI = (
    "Bu F değeri sınıflandırma modeline girmez ve model yüzdesine dahil değildir. "
    "Yalnızca sınırın karmaşıklığını gösterir."
)
ORTUSME = (
    "Nevüs ve melanom dağılımları büyük ölçüde örtüşür. Bu görselin değeri iki grubun "
    "ortasında olabilir ve tek başına sınıf kararı vermez. 'Alt çeyrek / orta / üst "
    "çeyrek' bantları veri kümesindeki konumu gösterir, sınıfı göstermez."
)
SINIRLILIK = (
    "Ölçek aralığı 2–64 piksel, görsel 200×200'dür. Bu değer bir sınır karmaşıklığı "
    "ölçüsüdür, gerçek fraktal yapıyı kanıtlamaz. R², ölçümün kararlı çalıştığını "
    "gösterir; doğruluğunu göstermez. Sonuçlar bağımsız test değildir."
)


@st.cache_data
def _json_oku():
    with open(JSON_YOL, "r", encoding="utf-8") as fh:
        return json.load(fh)


@st.cache_data
def _nokta_oku():
    return pd.read_csv(NOKTA_YOL)


def _ayirt_blok(baslik, ay):
    st.markdown(f"**{baslik}**")
    a, b, c = st.columns(3)
    a.metric("AUC: B + alan", f"{ay['auc_B_alan']:.3f}")
    b.metric("AUC: B + alan + F", f"{ay['auc_B_alan_F']:.3f}")
    lo, hi = ay["delta_auc_ci95"]
    c.metric(
        "ΔAUC (F katkısı)",
        f"{ay['delta_auc']:+.3f}",
        help=f"%95 aralık (hasta kümeli bootstrap): {lo:+.3f} ile {hi:+.3f}",
    )
    st.info(ay["karar"])
    flo, fhi = ay["auc_F_ci95"]
    st.caption(
        f"Tek başına F'nin AUC'si: {ay['auc_F']:.3f} "
        f"(%95 aralık: {flo:.3f} – {fhi:.3f}). "
        "Bu sonuç model yüzdesine dahil değildir."
    )


def _goster_sonuc(oz):
    ay = oz.get("ayirt")
    if not ay:
        return
    st.markdown("---")
    st.subheader("Araştırma Sonuçları")
    st.caption(
        "Bu değerler model yüzdesine dahil değildir. "
        "Bağımsız test değildir; yalnızca bu veri kümesinde ölçülmüştür."
    )
    _ayirt_blok("Tüm görseller (seg_valid=1)", ay)
    ay0 = oz.get("ayirt_kenara0")
    if ay0:
        _ayirt_blok("Kenara değmeyen görseller", ay0)
    st.caption(SINIRLILIK)


def goster_ek():
    oz = _json_oku()
    nk = _nokta_oku()
    ana = oz["ana"]
    k0 = oz["kenara0"]

    st.markdown("**Veri kümesiyle karşılaştırma**")
    st.caption(VERI_UYARI)
    st.caption(MODEL_DISI)

    c1, c2, c3 = st.columns(3)
    c1.metric(f"Nevüs medyanı (n={ana['nv']['n']})", f"{ana['nv']['medyan']:.3f}")
    c2.metric(f"Melanom medyanı (n={ana['mel']['n']})", f"{ana['mel']['medyan']:.3f}")
    ci = ana["ci95_hasta_bootstrap"]
    c3.metric(
        "Medyan farkı",
        f"{ana['fark_medyan']:.3f}",
        help=f"Hasta bazlı %95 aralık: {ci[0]:.3f} ile {ci[1]:.3f}",
    )

    st.markdown("**Kenar etkisi**")
    tablo = pd.DataFrame({
        "Alt grup": ["Tümü (seg_valid=1)", "Kenara değmeyen"],
        "Nevüs n": [ana["nv"]["n"], k0["nv"]["n"]],
        "Nevüs medyanı": [ana["nv"]["medyan"], k0["nv"]["medyan"]],
        "Melanom n": [ana["mel"]["n"], k0["mel"]["n"]],
        "Melanom medyanı": [ana["mel"]["medyan"], k0["mel"]["medyan"]],
        "Fark": [ana["fark_medyan"], k0["fark_medyan"]],
    })
    st.dataframe(tablo, hide_index=True)
    st.caption(
        "Nevüslerin %49,7'si ve melanomların %62,8'i kenara değiyor. "
        f"Kenara değmeyen görsellerde fark ({k0['fark_medyan']:.3f}) yine de sürüyor. "
        "Yani fark yalnızca kenar kesişiminden gelmiyor görünüyor."
    )
    st.caption(ORTUSME)

    st.markdown("**F ve B ilişkisi**")
    st.caption(
        "Her nokta bir görsel. Yatay eksen B (sınır ölçüsü), dikey eksen F (fraktal boyut). "
        "Yüksek korelasyon, F'nin B'nin tekrarı olabileceğini gösterir."
    )
    rho = nk[["F_D", "B_edge"]].corr(method="spearman").iloc[0, 1]
    st.write(f"Spearman korelasyonu (F, B): **{rho:.3f}**")

    ornek = nk.sample(min(3000, len(nk)), random_state=42)
    fig = go.Figure()
    for lab, ad in [(0, "Nevüs"), (1, "Melanom")]:
        s = ornek[ornek["label_mel"] == lab]
        fig.add_trace(go.Scattergl(
            x=s["B_edge"], y=s["F_D"], mode="markers",
            name=ad, opacity=0.4, marker=dict(size=4),
        ))
    fig.update_layout(
        template="plotly_white",
        height=380,
        margin=dict(l=10, r=10, t=15, b=10),
        xaxis_title="B (sınır ölçüsü)",
        yaxis_title="F (fraktal boyut)",
    )
    st.plotly_chart(fig, use_container_width=True)

    _goster_sonuc(oz)