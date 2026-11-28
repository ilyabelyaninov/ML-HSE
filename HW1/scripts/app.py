from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import streamlit as st
from matplotlib.ticker import StrMethodFormatter

from .inference import load_model


EDA_PATH = Path(__file__).resolve().parents[1] / "data" / "eda_train.csv"
SAMPLE_CAR = {
    "name": "Maruti Swift Dzire VDI",
    "year": 2014,
    "km_driven": 145_500,
    "fuel": "Diesel",
    "seller_type": "Individual",
    "transmission": "Manual",
    "owner": "First Owner",
    "mileage": 23.4,
    "engine": 1248,
    "max_power": 74.0,
    "torque": 190.0,
    "seats": 5,
    "max_torque_rpm": 2_000,
}
SAMPLE_CSV = pd.DataFrame([SAMPLE_CAR]).to_csv(index=False)
BLUE = "#2563a6"
RED = "#bd5144"


@st.cache_resource
def get_model():
    return load_model()


@st.cache_data
def get_eda_data():
    return pd.read_csv(EDA_PATH)


def format_price(value: float, *, signed: bool = False) -> str:
    spec = "+," if signed else ","
    return format(round(value), spec).replace(",", " ")


def manual_input(predictor):
    saved = st.session_state.get("manual_car")
    defaults = saved or SAMPLE_CAR
    preprocessor = predictor.model.regressor_.named_steps["columntransformer"]
    encoder = preprocessor.named_transformers_["cat"]
    categories = dict(zip(encoder.feature_names_in_, encoder.categories_, strict=True))

    with st.form("manual_forecast"):
        left, middle, right = st.columns(3)
        car = {
            "name": left.text_input("Марка и модель `name`", defaults["name"]).strip(),
        }
        fields = (
            (left, "year", "Год выпуска", 1886),
            (left, "km_driven", "Пробег, км", 0),
            (left, "seats", "Кол-во мест", 1),
            (middle, "mileage", "Км на л или кг топлива", 0.0),
            (middle, "engine", "Объем двигателя, см³", 0),
            (middle, "max_power", "Макс. мощность, л. с.", 0.0),
            (middle, "torque", "Крутящий момент, Н·м", 0.0),
            (middle, "max_torque_rpm", "Обороты при макс. моменте, об/мин", 0),
        )
        for column, field, label, minimum in fields:
            car[field] = column.number_input(
                f"{label} `{field}`", min_value=minimum, value=defaults[field],
            )

        for field, label in (
            ("fuel", "Топливо"),
            ("seller_type", "Тип продавца"),
            ("transmission", "Коробка передач"),
            ("owner", "Владелец"),
        ):
            options = categories[field].tolist()
            default = defaults[field]
            index = options.index(default) if default in options else 0
            car[field] = right.selectbox(f"{label} `{field}`", options, index=index)

        submitted = st.form_submit_button("Рассчитать цену", type="primary")

    if submitted:
        if not car["name"]:
            st.session_state.pop("manual_car", None)
            st.error("Введите марку и модель авто.")
            return None
        st.session_state["manual_car"] = car
        saved = car
    return pd.DataFrame([saved]) if saved else None


def csv_input(predictor):
    st.write("Загрузите CSV с признаками авто. Поддерживаются запятая и точка с запятой.")
    with st.expander("Формат CSV"):
        required = [col for col in predictor.feature_columns if col != "max_torque_rpm"]
        st.write(", ".join(required))
        st.caption("Обороты можно указать в torque или отдельно в max_torque_rpm.")
        st.download_button(
            "Скачать пример CSV", SAMPLE_CSV, "cars_example.csv", "text/csv",
            on_click="ignore",
        )

    uploaded = st.file_uploader("Файл CSV", type="csv", max_upload_size=10)
    if uploaded is None:
        return

    try:
        uploaded.seek(0)
        header = next((line for line in uploaded if line.strip()), b"")
        uploaded.seek(0)
        separator = ";" if header.count(b";") > header.count(b",") else ","
        cars = pd.read_csv(uploaded, sep=separator, encoding="utf-8-sig")
        if cars.empty:
            st.error("Добавьте в CSV хотя бы одну строку с авто.")
            return
        if not isinstance(cars.index, pd.RangeIndex):
            st.error("Проверьте кол-во полей в строках CSV.")
            return
    except pd.errors.EmptyDataError:
        st.error("CSV пуст.")
        return
    except UnicodeDecodeError:
        st.error("Сохраните CSV в кодировке UTF-8.")
        return
    except pd.errors.ParserError:
        st.error("Проверьте разделитель, кавычки и кол-во полей в строках CSV.")
        return
    return cars


def show_csv_results(cars, prices):
    result = cars.assign(predicted_price=prices)
    result.index = pd.RangeIndex(1, len(result) + 1, name="Строка")
    st.write(f"Прогноз рассчитан для {len(result)} авто.")
    other_cols = cars.columns.drop("predicted_price", errors="ignore")
    st.dataframe(
        result,
        column_order=["predicted_price", *other_cols],
        column_config={
            "predicted_price": st.column_config.NumberColumn(
                "Прогноз цены", format="%.0f",
            ),
        },
    )
    st.download_button(
        "Скачать прогнозы CSV",
        result.to_csv(index=False).encode("utf-8-sig"),
        "car_price_predictions.csv",
        "text/csv",
        on_click="ignore",
    )


def show_explanation(predictor, cars, prices):
    st.subheader("Разбор цены авто")
    row = 0
    if len(cars) > 1:
        row = st.number_input(
            "Строка для разбора", min_value=1, max_value=len(cars), value=1,
            help="Номер строки в таблице прогнозов.",
        ) - 1

    car = cars.iloc[[row]]
    name = car["name"].iloc[0]
    if pd.notna(name):
        st.text(str(name))
    baseline, details = predictor.explain_price(car)
    price = prices[row]

    left, right = st.columns(2)
    left.metric("Базовая цена", format_price(baseline))
    right.metric("Прогноз цены", format_price(price))

    effects = details["Вклад в цену"].sort_values(key=np.abs, ascending=False)
    effects = effects[effects.ne(0)]
    levels = np.arange(len(effects) + 1)
    endpoints = np.r_[baseline, baseline + effects.cumsum()]
    starts = np.r_[0, endpoints[:-1], 0]
    amounts = np.r_[baseline, effects, price]
    labels = ["Базовая цена", *effects.index, "Прогноз цены"]
    colors = ["#526071", *np.where(effects > 0, BLUE, RED), "#526071"]

    fig, ax = plt.subplots(figsize=(9, 3 + 0.19 * len(effects)), layout="constrained")
    bars = ax.barh(labels, amounts, left=starts, color=colors, height=0.64)
    bar_labels = ["", *(format_price(value, signed=True) for value in effects), ""]
    ax.bar_label(bars, labels=bar_labels, padding=4, fontsize=9)
    ax.vlines(endpoints, levels + 0.32, levels + 0.68, color="gray", linewidth=0.8)
    ax.invert_yaxis()
    ax.set_xlabel("Цена")
    ax.margins(x=0.15)
    ax.xaxis.set_major_formatter(lambda value, _: format_price(value))
    st.pyplot(fig, width=900)
    plt.close(fig)

    st.caption(
        "Синий цвет показывает прибавку к базовой цене, красный показывает снижение. "
        "База соответствует ср. числовым значениям и базовым категориям. "
        "Разница между базой и прогнозом распределена пропорционально вкладам в log1p цены."
    )
    with st.expander("Вклады и значения по всем признакам"):
        st.caption("Значения после обработки. Числовые пропуски заполнены медианами train.")
        st.dataframe(
            details,
            column_config={
                "Вклад в log1p": st.column_config.NumberColumn(format="%.5f"),
                "Вклад в цену": st.column_config.NumberColumn(format="%.2f"),
            },
        )


def show_forecast(predictor):
    is_csv = st.radio("Способ ввода", ["Вручную", "CSV"], horizontal=True) == "CSV"
    cars = csv_input(predictor) if is_csv else manual_input(predictor)
    if cars is None:
        return
    try:
        with np.errstate(over="ignore", invalid="ignore"):
            prices = predictor.predict(cars)
    except (ValueError, OverflowError) as error:
        st.error(str(error))
        return
    if not np.isfinite(prices).all():
        st.error("Проверьте числовые значения. Прогноз вышел за допустимый диапазон.")
        return

    if is_csv:
        show_csv_results(cars, prices)
    show_explanation(predictor, cars, prices)


def show_eda(data):
    st.caption(f"Очищенная train-выборка, {len(data)} авто.")
    price = data["selling_price"] / 1_000_000
    left, right = st.columns(2)

    with left:
        st.subheader("Распределение цены")
        fig, ax = plt.subplots(figsize=(6, 3.5), layout="constrained")
        bins = np.geomspace(price.min(), price.max(), 35)
        ax.hist(price, bins=bins, color=BLUE)
        ax.set(xscale="log", xlabel="selling_price, млн", ylabel="Кол-во авто")
        ax.xaxis.set_major_formatter(StrMethodFormatter("{x:g}"))
        st.pyplot(fig)
        plt.close(fig)
        st.caption("Шкала цены логарифмическая.")

    with right:
        st.subheader("Цена и мощность")
        fig, ax = plt.subplots(figsize=(6, 3.5), layout="constrained")
        ax.scatter(data["max_power"], price, s=8, alpha=0.2, color=BLUE)
        ax.set(xlabel="max_power", ylabel="selling_price, млн")
        st.pyplot(fig)
        plt.close(fig)

    st.subheader("Медиана цены по коробке передач")
    medians = data.groupby("transmission")["selling_price"].median() / 1_000_000
    fig, ax = plt.subplots(figsize=(8, 2.2), layout="constrained")
    bars = ax.barh(medians.index, medians, color=BLUE)
    ax.bar_label(bars, fmt="%.2f", padding=4)
    ax.set(
        xlabel="selling_price, млн", ylabel="transmission",
        xlim=(0, 1.15 * medians.max()),
    )
    st.pyplot(fig, width=650)
    plt.close(fig)


def show_coefficients(predictor):
    pipeline = predictor.model.regressor_
    preprocessor = pipeline.named_steps["columntransformer"]
    names = [name.split("__", 1)[-1] for name in preprocessor.get_feature_names_out()]
    weights = pd.Series(
        pipeline.named_steps["ridge"].coef_, index=names, name="Коэф.",
    )
    ordered = weights.loc[weights.abs().sort_values(ascending=False).index]

    st.subheader("Коэффициенты модели")
    st.caption(f"Прокрутите график, чтобы увидеть все {len(ordered)} коэф.")
    plot_data = ordered.rename("Коэффициент").rename_axis("Признак").reset_index()
    plot_data["Цвет"] = np.where(plot_data["Коэффициент"] >= 0, BLUE, RED)
    with st.container(height=450, key="model_coefficients", autoscroll=False):
        st.bar_chart(
            plot_data, x="Признак", y="Коэффициент", color="Цвет",
            horizontal=True, sort=False, height=22 * len(plot_data),
            x_label="", alt="Коэффициенты модели по убыванию модуля",
        )
    st.caption(
        "Коэф. для log1p цены отсортированы по модулю. Числовые признаки стандартизованы, "
        "категории сравниваются с базовыми."
    )
    with st.expander("Все коэф."):
        st.dataframe(
            ordered.to_frame(),
            column_config={"Коэф.": st.column_config.NumberColumn(format="%.4f")},
        )


def main():
    st.set_page_config(page_title="Прогноз цены авто", layout="wide")
    st.title("Прогноз цены авто")
    predictor = get_model()
    show_forecast(predictor)
    st.header("Информация о модели", divider="gray")
    show_eda(get_eda_data())
    show_coefficients(predictor)
