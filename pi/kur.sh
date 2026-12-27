#!/usr/bin/env bash
# Servisi kurar, açılışta başlatır ve durumunu gösterir. Kullanım: ./kur.sh
set -euo pipefail
cd "$(dirname "$0")"
klasor=$(sed -n 's/^WorkingDirectory=//p' yz.service)
[ "$PWD" = "$klasor" ] || { echo "Depo $klasor konumunda olmalı (şu an: $PWD)"; exit 1; }
sudo cp yz.service /etc/systemd/system/yz.service
sudo systemctl daemon-reload
sudo systemctl enable yz
sudo systemctl restart yz
sleep 8
echo; echo "Açılışta başlama: $(systemctl is-enabled yz)"
echo "Şu anki durum:    $(systemctl is-active yz)"
echo; tail -n 6 ../yz.log
