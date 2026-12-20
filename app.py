from pathlib import Path

import altair as alt
import pandas as pd
import streamlit as st
from scipy.stats import ks_2samp

SAMPLE_DIR = Path(__file__).parent / "sample_data"
BASE_SAMPLE = SAMPLE_DIR / "predictions_base.csv"
NEW_SAMPLE = SAMPLE_DIR / "predictions_new.csv"
DEFAULT_COLUMN = "prediction"

st.set_page_config(page_title="Анализ предсказаний", layout="wide")
st.title("Анализ предсказаний модели")
st.write(
    "Приложение показывает, как распределены предсказания модели, "
    "и сравнивает базовую выборку с новой."
)

st.sidebar.header("Данные")
source = st.sidebar.radio(
    "Откуда взять данные",
    ["Примеры из репозитория", "Загрузить свои CSV"],
)

if source == "Загрузить свои CSV":
    base_file = st.sidebar.file_uploader("Базовая выборка (CSV)", type="csv", key="base")
    new_file = st.sidebar.file_uploader("Новая выборка (CSV)", type="csv", key="new")
    if base_file is None or new_file is None:
        st.info("Загрузите оба CSV-файла в боковой панели, чтобы увидеть анализ.")
        st.stop()
    base_df = pd.read_csv(base_file)
    new_df = pd.read_csv(new_file)
else:
    if not (BASE_SAMPLE.exists() and NEW_SAMPLE.exists()):
        st.error(
            "Не найдены файлы sample_data/predictions_base.csv и "
            "sample_data/predictions_new.csv. Добавьте их или загрузите свои CSV."
        )
        st.stop()
    base_df = pd.read_csv(BASE_SAMPLE)
    new_df = pd.read_csv(NEW_SAMPLE)

numeric_cols = [
    col for col in base_df.columns
    if col in new_df.columns
    and pd.api.types.is_numeric_dtype(base_df[col])
    and pd.api.types.is_numeric_dtype(new_df[col])
]
if not numeric_cols:
    st.error("В обоих файлах нет общих числовых столбцов.")
    st.stop()

default_index = numeric_cols.index(DEFAULT_COLUMN) if DEFAULT_COLUMN in numeric_cols else 0
pred_col = st.sidebar.selectbox(
    "Столбец для анализа (обычно prediction)", numeric_cols, index=default_index
)

base = base_df[pred_col].dropna()
new = new_df[pred_col].dropna()
if base.empty or new.empty:
    st.error("В выбранном столбце нет значений хотя бы в одном из файлов.")
    st.stop()

def show_chart(chart: alt.Chart) -> None:
    try:
        st.altair_chart(chart, width="stretch")
    except TypeError:
        st.altair_chart(chart, use_container_width=True)


def summarize(series: pd.Series) -> dict:
    return {
        "Число объектов": int(series.count()),
        "Среднее": series.mean(),
        "Медиана": series.median(),
        "Стандартное отклонение": series.std(),
        "Минимум": series.min(),
        "25-й процентиль": series.quantile(0.25),
        "75-й процентиль": series.quantile(0.75),
        "95-й процентиль": series.quantile(0.95),
        "Максимум": series.max(),
    }


def histogram(series: pd.Series, title: str) -> alt.Chart:
    data = pd.DataFrame({"value": series})
    return (
        alt.Chart(data)
        .mark_bar()
        .encode(
            x=alt.X("value:Q", bin=alt.Bin(maxbins=30), title=pred_col),
            y=alt.Y("count()", title="Число объектов"),
        )
        .properties(title=title, height=300)
    )


def show_sample(title: str, df: pd.DataFrame, series: pd.Series) -> None:
    st.subheader(title)
    stats = summarize(series)
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Число объектов", stats["Число объектов"])
    c2.metric("Среднее", f"{stats['Среднее']:.2f}")
    c3.metric("Медиана", f"{stats['Медиана']:.2f}")
    c4.metric("Стандартное отклонение", f"{stats['Стандартное отклонение']:.2f}")

    missing = len(df) - len(series)
    if missing:
        st.caption(f"Пропущенных значений в столбце: {missing} (они не учитываются).")

    show_chart(histogram(series, f"Распределение: {title.lower()}"))
    with st.expander("Все статистики и первые строки файла"):
        st.dataframe(pd.Series(stats, name="значение").to_frame().style.format("{:.2f}"))
        st.dataframe(df.head(20))


col_left, col_right = st.columns(2)
with col_left:
    show_sample("Базовая выборка", base_df, base)
with col_right:
    show_sample("Новая выборка", new_df, new)

st.header("Сравнение базовой и новой выборок")

comparison = pd.DataFrame(
    {"Базовая": summarize(base), "Новая": summarize(new)}
).drop(index="Число объектов")
comparison["Разница"] = comparison["Новая"] - comparison["Базовая"]
st.dataframe(comparison.style.format("{:.2f}"))

combined = pd.concat([
    pd.DataFrame({"value": base, "sample": "Базовая"}),
    pd.DataFrame({"value": new, "sample": "Новая"}),
])

chart_left, chart_right = st.columns(2)
with chart_left:
    density = (
        alt.Chart(combined)
        .transform_density("value", groupby=["sample"], as_=["value", "density"])
        .mark_area(opacity=0.45)
        .encode(
            x=alt.X("value:Q", title=pred_col),
            y=alt.Y("density:Q", stack=None, title="Плотность"),
            color=alt.Color("sample:N", title="Выборка"),
        )
        .properties(title="Плотность распределения (размер выборок не влияет)", height=300)
    )
    show_chart(density)
with chart_right:
    boxplot = (
        alt.Chart(combined)
        .mark_boxplot()
        .encode(
            x=alt.X("sample:N", title="Выборка"),
            y=alt.Y("value:Q", title=pred_col),
            color=alt.Color("sample:N", legend=None),
        )
        .properties(title="Ящик с усами: медиана, квартили и выбросы", height=300)
    )
    show_chart(boxplot)

ks_stat, p_value = ks_2samp(base, new)
mean_change = (new.mean() / base.mean() - 1) * 100 if base.mean() else float("nan")

st.subheader("Различаются ли распределения?")
st.write(
    f"Среднее в новой выборке отличается от базовой на **{mean_change:+.1f}%**. "
    f"Тест Колмогорова-Смирнова: статистика {ks_stat:.3f}, p-value {p_value:.4f}."
)
if p_value < 0.05:
    st.warning(
        "p-value меньше 0,05: распределения предсказаний различаются статистически значимо. "
        "Возможно, новые данные отличаются от тех, на которых строилась база."
    )
else:
    st.success(
        "p-value не меньше 0,05: нет оснований считать, что распределения предсказаний различаются."
    )
