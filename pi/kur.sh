#!/usr/bin/env bash
# Servisi kurar, açılışta başlatır ve durumunu gösterir.
# Kullanım: ./kur.sh            görüntü yayını kapalı
#           ./kur.sh --yayin    kamera görüntüsü aynı ağdaki herkese açık: http://rpi.local:8080
set -euo pipefail
cd "$(dirname "$0")"
klasor=$(sed -n 's/^WorkingDirectory=//p' yz.service)
[ "$PWD" = "$klasor" ] || { echo "Depo $klasor konumunda olmalı (şu an: $PWD)"; exit 1; }
[ "${1:-}" = "" ] || [ "$1" = "--yayin" ] || { echo "Bilinmeyen seçenek: $1"; exit 1; }
sed "s|cikarim.py\$|cikarim.py ${1:-}|" yz.service | sudo tee /etc/systemd/system/yz.service > /dev/null
sudo systemctl daemon-reload
sudo systemctl enable yz
sudo systemctl restart yz
sleep 8
echo; echo "Açılışta başlama: $(systemctl is-enabled yz)"
echo "Şu anki durum:    $(systemctl is-active yz)"
echo; tail -n 6 ../yz.log
