"""Rapor şekilleri. Kullanım: python sekil_ciz.py [canli_gunluk]   (gerekli: matplotlib, opencv, numpy)"""
import csv
import os
import re

import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

BURASI = os.path.dirname(os.path.abspath(__file__))
KOK = os.path.dirname(BURASI)
CIKTI = os.path.join(BURASI, "sekiller")
MAVI, GRI, KOYU = "#2a6fdb", "#8a929c", "#1d2430"
plt.rcParams.update({"font.family": "Helvetica", "font.size": 8, "axes.edgecolor": "#c3c8ce", "axes.linewidth": 0.8,
                     "axes.spines.top": False, "axes.spines.right": False, "text.color": KOYU, "axes.labelcolor": KOYU,
                     "xtick.color": KOYU, "ytick.color": KOYU, "xtick.major.size": 0, "ytick.major.size": 0})


def ornekler():
    secim = {"fare": ("t1_01", "t2_01", "t3_05", "t4_15"), "saat": ("t1_09", "t2_04", "t3_01", "t4_09"),
             "kalem": ("t1_01", "t2_11", "t3_07", "t4_07"), "diger": ("t1_13", "t2_12", "t3_06", "t4_09")}
    fig, ek = plt.subplots(4, 4, figsize=(3.45, 3.55), gridspec_kw={"wspace": 0.04, "hspace": 0.04})
    for i, (sinif, adlar) in enumerate(secim.items()):
        for j, ad in enumerate(adlar):
            k = cv2.imread(os.path.join(KOK, "veri", sinif, ad + ".jpg"))[30:450, 110:530, ::-1]
            ek[i, j].imshow(cv2.resize(k, (300, 300), interpolation=cv2.INTER_AREA))
            ek[i, j].set_xticks([]), ek[i, j].set_yticks([])
            for c in ek[i, j].spines.values():
                c.set_visible(False)
            if i == 0:
                ek[i, j].set_title(f"tur {j + 1}", fontsize=8, pad=3)
        ek[i, 0].set_ylabel({"diger": "diğer"}.get(sinif, sinif), fontsize=8)
    fig.savefig(os.path.join(CIKTI, "ornekler.pdf"), bbox_inches="tight", pad_inches=0.02, dpi=250)


def canli():
    """deney/canli_iz.csv: canlı denemede her karenin fare olasılığı ve LED durumu"""
    with open(os.path.join(KOK, "deney", "canli_iz.csv"), encoding="utf-8") as f:
        v = np.array([[float(x) for x in s] for s in list(csv.reader(f))[1:]])
    v = v[(v[:, 0] > 5) & (v[:, 0] < 45)]
    t = v[:, 0] - 5
    fig, (a, b) = plt.subplots(2, 1, figsize=(3.45, 2.3), sharex=True, gridspec_kw={"height_ratios": [4, 1], "hspace": 0.12})
    a.axhline(0.8, color=GRI, lw=0.8, ls=(0, (4, 3)))
    a.axhline(0.5, color=GRI, lw=0.8, ls=(0, (4, 3)))
    a.text(40.2, 0.8, "yanma\neşiği", va="center", fontsize=7)
    a.text(40.2, 0.5, "sönme\neşiği", va="center", fontsize=7)
    a.plot(t, v[:, 1], color=MAVI, lw=1.1)
    a.set_ylim(-0.03, 1.05), a.set_yticks([0, 0.5, 1], ["0", "0,5", "1"]), a.set_ylabel("fare olasılığı")
    b.fill_between(t, 0, v[:, 2], step="post", color=MAVI, lw=0)
    b.set_ylim(0, 1.1), b.set_yticks([]), b.set_ylabel("LED", rotation=0, ha="right", va="center"), b.set_xlabel("süre (s)")
    b.set_xlim(0, 40)
    fig.savefig(os.path.join(CIKTI, "canli.pdf"), bbox_inches="tight", pad_inches=0.02)


def canli_sunum():
    """canli() ile aynı veri; sunum için açıklamalı ve büyük yazılı"""
    with open(os.path.join(KOK, "deney", "canli_iz.csv"), encoding="utf-8") as f:
        v = np.array([[float(x) for x in s] for s in list(csv.reader(f))[1:]])
    v = v[(v[:, 0] > 7) & (v[:, 0] < 40)]
    t = v[:, 0] - 7
    fig, (a, b) = plt.subplots(2, 1, figsize=(12, 2.7), sharex=True, gridspec_kw={"height_ratios": [5, 1], "hspace": 0.42})
    fig.subplots_adjust(left=0.112, right=0.868, top=0.885, bottom=0.115)
    for y, yazi in ((0.8, "%80 yanma eşiği"), (0.5, "%50 sönme eşiği")):
        a.axhline(y, color=GRI, lw=1.2, ls=(0, (4, 3)))
        a.text(33.3, y, yazi, va="center", fontsize=14)
    a.plot(t, v[:, 1], color=MAVI, lw=2.2)
    for x, yazi in ((4.1, "fare göründü"), (21.6, "elle çevrildi"), (28.8, "fare çekildi")):
        a.text(x, 1.08, yazi, ha="center", va="bottom", fontsize=14)
    a.set_ylim(-0.03, 1.05), a.set_yticks([0, 0.5, 1], ["%0", "%50", "%100"])
    a.text(-0.148, 0.5, "fare\nolasılığı", transform=a.transAxes, va="center", fontsize=15)
    b.fill_between(t, 0, v[:, 2], step="post", color="#d6322f", lw=0)
    degisim = [0, *(np.flatnonzero(np.diff(v[:, 2])) + 1), len(t) - 1]
    for i, j in zip(degisim, degisim[1:]):            # her aralığın ortasına LED'in durumu
        yanik = v[i, 2] == 1
        b.text((t[i] + t[j]) / 2, 0.5, "yanık" if yanik else "sönük", ha="center", va="center", fontsize=14,
               color="white" if yanik else KOYU, fontweight="bold" if yanik else "normal")
    i, j = max(((i, j) for i, j in zip(degisim, degisim[1:]) if v[i, 2] == 1), key=lambda k: t[k[1]] - t[k[0]])
    b.annotate("", (t[i], 1.62), (t[j], 1.62), annotation_clip=False,      # en uzun kesintisiz yanma süresi
               arrowprops={"arrowstyle": "<|-|>", "color": KOYU, "lw": 1.6, "shrinkA": 0, "shrinkB": 0, "mutation_scale": 16})
    b.text((t[i] + t[j]) / 2, 1.62, f"{t[j] - t[i]:.0f} saniye", ha="center", va="center", fontsize=14,
           fontweight="bold", bbox={"facecolor": "white", "edgecolor": "none", "pad": 4})
    b.set_ylim(0, 1.1), b.set_yticks([]), b.text(-0.148, 0.5, "LED", transform=b.transAxes, va="center", fontsize=15)
    b.set_xlim(0, 33), b.set_xticks(range(0, 31, 5), [f"{s} s" for s in range(0, 31, 5)])
    a.tick_params(labelsize=14), b.tick_params(labelsize=14)
    fig.savefig(os.path.join(CIKTI, "canli_sunum.png"), dpi=200)
    plt.close(fig)


def odunlesim():
    with open(os.path.join(KOK, "deney", "odunlesim.csv"), encoding="utf-8") as f:
        s = list(csv.DictReader(f))
    ms, dogru = [float(r["medyan_ms"]) for r in s], [round(float(r["dogruluk"]) * 80) for r in s]
    fig, a = plt.subplots(figsize=(3.45, 1.75))
    a.barh(range(len(s)), ms, height=0.55, color=MAVI)
    for i, (m, d) in enumerate(zip(ms, dogru)):
        a.text(m + 0.8, i, f"{m:.1f} ms".replace(".", ",") + f"   doğru {d}/80", va="center", fontsize=8)
    a.set_yticks(range(len(s)), [f"{r['giris_boyutu']}×{r['giris_boyutu']}" for r in s])
    a.set_xlim(0, 78), a.set_xticks([0, 20, 40, 60]), a.set_xlabel("çıkarım süresi, ortanca (ms)"), a.spines["left"].set_visible(False)
    fig.savefig(os.path.join(CIKTI, "odunlesim.pdf"), bbox_inches="tight", pad_inches=0.02)


ornekler(), canli(), canli_sunum(), odunlesim()
