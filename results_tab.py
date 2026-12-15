from pathlib import Path

import pandas as pd
import streamlit as st

ROOT = Path(__file__).resolve().parent
DOCS = ROOT / "docs"
LOGS = ROOT / "logs"


def _section(title, sub=""):
    st.markdown(f'<div class="label">{title}</div>', unsafe_allow_html=True)
    if sub:
        st.caption(sub)


def _missing(path, hint):
    st.info(f"Файл `{path.relative_to(ROOT)}` не найден. {hint}")


def _parse_summary(text):
    """Достаёт числа из блока ИТОГО в protocol_demo.txt."""
    result = {}
    if "ИТОГО" not in text:
        return result
    block = text.split("ИТОГО", 1)[1]
    for line in block.splitlines():
        if ":" in line:
            key, val = line.rsplit(":", 1)
            val = val.strip()
            if val.isdigit():
                result[key.strip()] = int(val)
    return result


def render_experiments():
    _section("Журнал версий модели",
             "Каждая строка — отдельный замер. Новые версии добавляются скриптом log_experiment.py.")
    path = DOCS / "experiments.csv"
    if not path.exists():
        _missing(path, "Запусти: python src/log_experiment.py")
        return
    df = pd.read_csv(path)
    st.dataframe(df, width="stretch", hide_index=True)
    st.download_button("Скачать журнал (CSV)", path.read_bytes(),
                       file_name="experiments.csv", mime="text/csv")


def render_protocol():
    _section("Протокол Mac ↔ Arduino",
             "Тестовые фото прогнаны через настоящую логику ArduinoBridge с виртуальной платой.")
    path = LOGS / "protocol_demo.txt"
    if not path.exists():
        _missing(path, "Запусти: python src/protocol_demo.py")
        return
    text = path.read_text(encoding="utf-8")
    s = _parse_summary(text)
    if s:
        c1, c2, c3, c4 = st.columns(4)
        c1.metric("Фото в тесте", s.get("Всего фото в тесте", "—"))
        c2.metric("Отправлено в контейнер", s.get("Отправлено в контейнер", "—"))
        c3.metric("Верный контейнер", s.get("из них в верный контейнер", "—"))
        c4.metric("Ошибочный контейнер", s.get("из них в ошибочный контейнер", "—"))
    with st.expander("Подробный лог: каждое фото и команда"):
        st.code(text, language="text")


def render_threshold():
    _section("Порог уверенности",
             "Доля ответов модели и точность на ответах при разных порогах.")
    png = DOCS / "threshold.png"
    if png.exists():
        st.image(png, width="stretch")
    else:
        _missing(png, "Запусти: python src/threshold_analysis.py")
    md = DOCS / "threshold.md"
    if md.exists():
        with st.expander("Таблица по всем порогам"):
            st.markdown(md.read_text(encoding="utf-8"))


def render_gradcam():
    _section("Где модель смотрит",
             "Карты активаций класса (CAM): красное и жёлтое — области, важные для решения.")
    img = DOCS / "gradcam.png"
    if img.exists():
        st.image(img, width="stretch")
    else:
        _missing(img, "Запусти: python src/gradcam.py")


def render_results_tab():
    st.markdown(
        '<div class="card"><div class="label">Результаты проекта</div>'
        '<div class="muted">Цифры и графики собраны скриптами из папки src. '
        'Обновляются, когда ты перезапускаешь эти скрипты.</div></div>',
        unsafe_allow_html=True,
    )
    render_experiments()
    st.divider()
    render_protocol()
    st.divider()
    render_threshold()
    st.divider()
    render_gradcam()
    st.divider()
    with st.expander("Как обновить результаты после переобучения"):
        st.code(
            "python src/evaluate.py\n"
            "python src/log_experiment.py --name v4 --note \"что изменил\"\n"
            "python src/protocol_demo.py\n"
            "python src/threshold_analysis.py\n"
            "python src/gradcam.py",
            language="bash",
        )
