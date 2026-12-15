#!/bin/zsh
# Запуск сайта сортировки. Двойной клик по этому файлу или: ./start_site.command
# Терминалу разрешён доступ к камере, поэтому кнопка «Снимок с камеры Mac» работает.
cd "$(dirname "$0")"
export SORTER_HOST="${SORTER_HOST:-trash-sorter.local}"
echo "Сайт: http://localhost:8501   (второй ноутбук: http://$(ipconfig getifaddr en0):8501/?mode=monitor)"
(sleep 6; open http://localhost:8501) &
.venv/bin/streamlit run app.py --server.port 8501 --server.headless true
