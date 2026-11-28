import pickle
from pathlib import Path
from tempfile import NamedTemporaryFile

import numpy as np
import pandas as pd


MODEL_PATH = Path(__file__).resolve().parents[1] / "models" / "car_price_model.pickle"
NUMBER = r"\d+(?:\.\d+)?"
MEASUREMENT_COLS = ("mileage", "engine", "max_power")
INTEGER_TYPES = {"engine": int, "seats": int}


def _measurement(values: pd.Series) -> pd.Series:
    leading = values.astype("string").str.extract(
        rf"^\s*({NUMBER})", expand=False,
    )
    numeric = pd.to_numeric(values, errors="coerce")
    return numeric.fillna(pd.to_numeric(leading, errors="coerce")).astype(float)


def parse_measurements(cars: pd.DataFrame) -> pd.DataFrame:
    """Извлечь числа из строк с ед. изм. и разделить torque."""
    data = cars.copy()
    for col in MEASUREMENT_COLS:
        data[col] = _measurement(data[col])

    raw_torque = data["torque"].astype("string").str.lower().str.replace(
        ",", "", regex=False,
    )
    torque = _measurement(raw_torque)
    in_kgm = raw_torque.str.contains(
        rf"^\s*{NUMBER}\s*kgm\b|\(kgm\s*@", na=False,
    )
    data["torque"] = torque.mask(in_kgm, torque * 9.80665)

    # Для диапазона берем верхнюю границу, для допуска - номинал.
    rpm = raw_torque.str.extract(r"(?:@|\bat\b|/)\s*(\d+)(?:\s*[-~]\s*(\d+))?")
    rpm = rpm[1].fillna(rpm[0])
    if "max_torque_rpm" in data:
        supplied_rpm = pd.to_numeric(data["max_torque_rpm"], errors="coerce")
        rpm = supplied_rpm.fillna(pd.to_numeric(rpm, errors="coerce"))
    data["max_torque_rpm"] = rpm.astype(float)
    return data


def shorten_name(values: pd.Series) -> pd.Series:
    """Оставить первые два слова названия в нижнем регистре."""
    names = values.fillna("").astype(str).str.lower()
    return names.str.split().str[:2].str.join(" ")


class CarPricePredictor:
    """Прогноз цены по исходным полям CSV или обработанным признакам."""

    def __init__(self, model, medians: pd.Series):
        self.model = model
        self.medians = medians.copy()
        self.feature_columns = model.feature_names_in_.tolist()

    def prepare(self, cars: pd.DataFrame) -> pd.DataFrame:
        required = set(self.feature_columns) - {"max_torque_rpm"}
        missing = sorted(required - set(cars.columns))
        if missing:
            raise ValueError(f"Не хватает столбцов {', '.join(missing)}")

        data = parse_measurements(cars)[self.feature_columns].copy()
        data["name"] = shorten_name(data["name"])
        for col in self.medians.index:
            data[col] = pd.to_numeric(data[col], errors="coerce").replace(
                [np.inf, -np.inf], np.nan,
            )
        for col in data.columns.difference(self.medians.index):
            data[col] = data[col].fillna("").astype(str)
        return data.fillna(self.medians).astype(INTEGER_TYPES)

    def predict(self, cars: pd.DataFrame) -> np.ndarray:
        return self.model.predict(self.prepare(cars))

    def explain_price(self, car: pd.DataFrame) -> tuple[float, pd.DataFrame]:
        """Разложить прогноз одного авто относительно базовой цены."""
        if len(car) != 1:
            raise ValueError("Для разбора нужна одна строка.")

        values = self.prepare(car)
        pipeline = self.model.regressor_
        preprocessor = pipeline.named_steps["columntransformer"]
        scaler = preprocessor.named_transformers_["num"]
        encoder = preprocessor.named_transformers_["cat"]
        ridge = pipeline.named_steps["ridge"]

        encoded = preprocessor.transform(values)
        if hasattr(encoded, "toarray"):
            encoded = encoded.toarray()
        counts = [
            len(categories) - int(dropped is not None)
            for categories, dropped in zip(encoder.categories_, encoder.drop_idx_, strict=True)
        ]
        groups = [*scaler.feature_names_in_, *np.repeat(encoder.feature_names_in_, counts)]
        log_effects = (
            pd.Series(encoded[0] * ridge.coef_, index=groups)
            .groupby(level=0, sort=False).sum()
            .reindex(self.feature_columns)
        )

        base_log = float(ridge.intercept_)
        total_log = float(log_effects.sum())
        factor = np.exp(base_log)
        if total_log != 0:
            # Разница цен равна exp(base_log) * expm1(total_log).
            factor *= np.expm1(total_log) / total_log

        details = pd.DataFrame({
            "Значение": values.iloc[0].astype(str),
            "Вклад в log1p": log_effects,
            "Вклад в цену": log_effects * factor,
        })
        return float(np.expm1(base_log)), details


def save_model(
    predictor: CarPricePredictor, path: str | Path = MODEL_PATH,
) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    file = NamedTemporaryFile(dir=path.parent, delete=False)
    temporary_path = Path(file.name)
    try:
        with file:
            pickle.dump(predictor, file, protocol=pickle.HIGHEST_PROTOCOL)
        temporary_path.replace(path)
    finally:
        temporary_path.unlink(missing_ok=True)
    return path


def load_model(path: str | Path = MODEL_PATH) -> CarPricePredictor:
    with Path(path).open("rb") as file:
        return pickle.load(file)
