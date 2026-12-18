"""Train and compare daily temperature forecasts for Sochi."""

import argparse
import calendar
from dataclasses import asdict, dataclass, replace
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.preprocessing import StandardScaler
from torch import nn
from torch.utils.data import DataLoader, TensorDataset


ROOT = Path(__file__).resolve().parent
START, END = "2015-01-01", "2024-12-31"
SEED = 42
LEARNING_RATE = 0.001
BATCH_SIZE = 64
MAX_EPOCHS = 35
PATIENCE = 6
HORIZONS = {"tomorrow": 1, "week": 7}
ARCHITECTURES = ("MLP", "SimpleRNN", "LSTM", "Stacked LSTM")


@dataclass(frozen=True)
class Config:
    variant: str = "base"
    window: int = 14
    units: int = 32
    optimizer: str = "Adam"
    dropout: float = 0.0


BASE = Config()
CONFIGS = (
    BASE,
    replace(BASE, variant="window30", window=30),
    replace(BASE, variant="units64", units=64),
    replace(BASE, variant="rmsprop", optimizer="RMSprop"),
    replace(BASE, variant="dropout", dropout=0.2),
)


def load_series(path):
    raw = pd.read_csv(path, dtype={"STATION": str}, usecols=["STATION", "DATE", "TEMP"])
    if set(raw["STATION"]) != {"37171099999"}:
        raise ValueError("Expected only the NOAA Sochi station 37171099999")
    raw["DATE"] = pd.to_datetime(raw["DATE"])
    if raw["DATE"].duplicated().any() or not raw["DATE"].between(START, END).all():
        raise ValueError("Duplicate dates or observations outside the study period")
    temperature_f = pd.to_numeric(raw.set_index("DATE")["TEMP"], errors="raise")
    temperature_c = (temperature_f.replace(9999.9, np.nan) - 32) * 5 / 9
    dates = pd.date_range(START, END, name="date_utc")
    observed = temperature_c.reindex(dates)
    return pd.DataFrame({
        "temp_c_observed": observed,
        "temp_c_input": observed.ffill(),
        "input_imputed": observed.isna() & observed.ffill().notna(),
    })


def make_splits(size):
    train_end = int(size * 0.70)
    val_end = int(size * 0.85)
    return {"train": (0, train_end), "validation": (train_end, val_end), "test": (val_end, size)}


def target_positions(series, horizon, bounds):
    start, end = bounds
    first = max(start, max(config.window for config in CONFIGS))
    positions = np.arange(first, end - horizon + 1)
    observed = series["temp_c_observed"].to_numpy()
    filled = series["temp_c_input"].to_numpy()
    max_window = max(config.window for config in CONFIGS)
    valid = [
        np.isfinite(observed[pos:pos + horizon]).all()
        and np.isfinite(filled[pos - max_window:pos]).all()
        for pos in positions
    ]
    return positions[np.asarray(valid, dtype=bool)]


def make_examples(series, positions, config, horizon, scaler):
    observed = series["temp_c_observed"].to_numpy()
    inputs = series["temp_c_input"].to_numpy()
    features = np.stack([inputs[pos - config.window:pos] for pos in positions])
    targets = np.array([observed[pos:pos + horizon].mean() for pos in positions])
    center, scale = scaler.mean_[0], scaler.scale_[0]
    x = torch.tensor((features[..., None] - center) / scale, dtype=torch.float32)
    y = torch.tensor(((targets - center) / scale)[:, None], dtype=torch.float32)
    return x, y, targets


class Forecaster(nn.Module):
    def __init__(self, architecture, config):
        super().__init__()
        if architecture == "MLP":
            self.encoder = nn.Sequential(nn.Flatten(), nn.Linear(config.window, config.units), nn.ReLU())
        elif architecture == "SimpleRNN":
            self.encoder = nn.RNN(1, config.units, batch_first=True)
        else:
            layers = 2 if architecture == "Stacked LSTM" else 1
            self.encoder = nn.LSTM(1, config.units, num_layers=layers, batch_first=True)
        self.recurrent = architecture != "MLP"
        self.output = nn.Sequential(nn.Dropout(config.dropout), nn.Linear(config.units, 1))

    def forward(self, x):
        if self.recurrent:
            sequence, _ = self.encoder(x)
            return self.output(sequence[:, -1])
        return self.output(self.encoder(x))


def fit(architecture, config, train, validation):
    torch.manual_seed(SEED)
    model = Forecaster(architecture, config)
    optimizer_type = {"Adam": torch.optim.Adam, "RMSprop": torch.optim.RMSprop}[config.optimizer]
    optimizer = optimizer_type(model.parameters(), lr=LEARNING_RATE)
    criterion = nn.MSELoss()
    loader = DataLoader(
        TensorDataset(train[0], train[1]), batch_size=BATCH_SIZE, shuffle=True,
        generator=torch.Generator().manual_seed(SEED),
    )
    history = []
    best_loss = float("inf")
    for epoch in range(1, MAX_EPOCHS + 1):
        model.train()
        train_loss = 0.0
        for x, y in loader:
            optimizer.zero_grad()
            loss = criterion(model(x), y)
            loss.backward()
            optimizer.step()
            train_loss += loss.item() * len(x)

        model.eval()
        with torch.inference_mode():
            val_loss = criterion(model(validation[0]), validation[1]).item()
        history.append({"epoch": epoch, "train_loss": train_loss / len(train[0]), "val_loss": val_loss})
        if val_loss < best_loss:
            best_loss = val_loss
            best_epoch = epoch
            best_state = {name: value.detach().clone() for name, value in model.state_dict().items()}
        if epoch - best_epoch >= PATIENCE:
            break
    model.load_state_dict(best_state)
    return model, history, best_epoch


def predict(model, x, scaler):
    with torch.inference_mode():
        predictions = model(x).numpy()
    return scaler.inverse_transform(predictions).ravel()


def metrics(actual, predicted):
    mse = mean_squared_error(actual, predicted)
    return {
        "mae": mean_absolute_error(actual, predicted),
        "mse": mse,
        "rmse": np.sqrt(mse),
        "r2": r2_score(actual, predicted),
    }


def year_ago(day):
    year = day.year - 1
    last_day = calendar.monthrange(year, day.month)[1]
    return day.replace(year=year, day=min(day.day, last_day))


def baselines(series, positions, horizon):
    inputs = series["temp_c_input"]
    persistence = []
    seasonal = []
    for pos in positions:
        persistence.append(inputs.iloc[pos - horizon:pos].mean())
        last_year = [year_ago(day) for day in series.index[pos:pos + horizon]]
        seasonal.append(inputs.loc[last_year].mean(skipna=False))
    if not np.isfinite([persistence, seasonal]).all():
        raise ValueError("A baseline is unavailable on at least one test date")
    return {"Naive": persistence, "Seasonal naive": seasonal}


def save_plot(fig, path):
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)


def plot_windows(output):
    days = ["t−L", "…", "t−2", "t−1", "t", "t+1", "t+2", "t+3", "t+4", "t+5", "t+6"]
    fig, ax = plt.subplots(figsize=(9, 2))
    for row, target_size in enumerate((7, 1)):
        ax.barh(row, 4, left=-0.5, height=0.56, color="#c4e0f2")
        ax.barh(row, target_size, left=3.5, height=0.56, color="#f6d5a3")
    ax.axvline(3.5, color="#555555", lw=0.9, ls=":")
    ax.set(xticks=range(len(days)), xticklabels=days, yticks=(0, 1),
           yticklabels=("B · seven-day mean", "A · next day"), xlim=(-0.5, 10.5))
    ax.set_title("Input window (blue) and target dates (orange)")
    ax.tick_params(length=0)
    ax.spines[["left", "bottom"]].set_visible(False)
    save_plot(fig, output / "sliding_windows.png")


def plot_series(series, splits, output):
    fig, ax = plt.subplots(figsize=(12, 3.8))
    ax.plot(series.index, series["temp_c_observed"], color="#3a6b99", lw=0.6, label="Observed daily mean")
    yearly = series["temp_c_observed"].resample("YS").mean()
    ax.plot(yearly.index + pd.Timedelta(days=182), yearly, "o-", color="#a44b20", label="Annual mean")
    for name, (start, end) in splits.items():
        ax.axvspan(series.index[start], series.index[end - 1], alpha=0.12,
                    color={"train": "#3a6b99", "validation": "#e9a936", "test": "#319b6a"}[name])
        ax.text(series.index[(start + end) // 2], 0.96, name,
                transform=ax.get_xaxis_transform(), ha="center", va="top")
    ax.set(title="Sochi daily temperature · NOAA GSOD", ylabel="Temperature (°C)")
    ax.legend(loc="lower left", ncol=2)
    save_plot(fig, output / "temperature_series.png")


def plot_experiments(records, stem, output):
    variants = [config.variant for config in CONFIGS]
    ticks = ["Base\n14 / 32 / Adam / 0", "Window 30", "Units 64", "RMSprop", "Dropout 0.2"]
    fig, ax = plt.subplots(figsize=(9, 3.7))
    for architecture in ARCHITECTURES:
        rows = records.loc[records["model"] == architecture].set_index("variant")
        ax.plot(ticks, rows.loc[variants, "val_mae"], "o-", label=architecture)
    ax.set(ylabel="Validation MAE (°C)", title="One configuration change at a time")
    ax.grid(axis="y", alpha=0.25)
    ax.legend()
    save_plot(fig, output / f"{stem}_experiments.png")


def plot_loss(winners, histories, stem, output):
    fig, axes = plt.subplots(2, 2, figsize=(10, 6), layout="constrained")
    for ax, record in zip(axes.flat, winners):
        run_id = (record["model"], record["variant"])
        history = pd.DataFrame(histories[run_id])
        ax.plot(history["epoch"], history["train_loss"], label="Train")
        ax.plot(history["epoch"], history["val_loss"], label="Validation")
        ax.axvline(record["best_epoch"], color="#646464", ls=":", label="Best epoch")
        ax.set(title=f"{run_id[0]} · {run_id[1]}", xlabel="Epoch", ylabel="Scaled MSE")
        ax.legend(fontsize=8)
    save_plot(fig, output / f"{stem}_loss.png")


def plot_test(frame, best_name, stem, horizon, output):
    calendar_frame = frame.asfreq("D")
    view = calendar_frame.iloc[-90:]
    first_month = view.index[0]
    heading = "Next day" if horizon == 1 else "Mean of the next seven days"
    colors = {"Actual": "#222222", best_name: "#1558ab", "Naive": "#cb6600", "Seasonal naive": "#16805b"}
    fig, axes = plt.subplots(2, 1, figsize=(11, 6), layout="constrained")
    for ax, data, title in zip(axes, (calendar_frame, view), ("Full test interval", f"Last 90 days · from {first_month:%Y-%m-%d}")):
        for label, color in colors.items():
            ax.plot(data.index, data[label], label=label, color=color, lw=1.1, alpha=0.85)
        ax.set(title=title, ylabel="Temperature (°C)")
    axes[0].legend(ncol=4, loc="upper center", fontsize=8)
    fig.suptitle(heading)
    save_plot(fig, output / f"{stem}_forecast.png")

    fig, ax = plt.subplots(figsize=(11, 3))
    ax.axhline(0, color="#666666", lw=0.8)
    ax.plot(calendar_frame.index, calendar_frame[best_name] - calendar_frame["Actual"],
            color=colors[best_name], lw=0.9)
    ax.set(title=f"{heading} · {best_name}", ylabel="Forecast minus actual (°C)")
    save_plot(fig, output / f"{stem}_residuals.png")


def run_horizon(series, splits, scaler, stem, horizon, output):
    positions = {name: target_positions(series, horizon, bounds) for name, bounds in splits.items()}
    examples = {
        window: {
            name: make_examples(series, split_positions, Config(window=window), horizon, scaler)
            for name, split_positions in positions.items()
        }
        for window in sorted({config.window for config in CONFIGS})
    }
    records = []
    histories = {}
    models = {}
    for architecture in ARCHITECTURES:
        for config in CONFIGS:
            datasets = examples[config.window]
            model, history, best_epoch = fit(architecture, config, datasets["train"], datasets["validation"])
            val_x, _, val_actual = datasets["validation"]
            val_scores = metrics(val_actual, predict(model, val_x, scaler))
            record = {
                "model": architecture, **asdict(config), "layers": 2 if architecture == "Stacked LSTM" else 1,
                "parameters": sum(parameter.numel() for parameter in model.parameters()),
                "epochs_run": len(history), "best_epoch": best_epoch,
                **{f"val_{name}": score for name, score in val_scores.items()},
            }
            run_id = (architecture, config.variant)
            models[run_id] = model
            histories[run_id] = history
            records.append(record)
            print(f"{stem:8s} {architecture:12s} {config.variant:9s} val MAE={val_scores['mae']:.3f}", flush=True)

    winners = [
        min((record for record in records if record["model"] == architecture), key=lambda record: record["val_mae"])
        for architecture in ARCHITECTURES
    ]
    best = min(winners, key=lambda record: record["val_mae"])

    test_positions = positions["test"]
    test_actual = examples[BASE.window]["test"][2]
    frame = pd.DataFrame({"Actual": test_actual}, index=series.index[test_positions])
    baseline_rows = []
    for label, forecast in baselines(series, test_positions, horizon).items():
        frame[label] = forecast
        baseline_rows.append({"model": label, **{f"test_{name}": score for name, score in metrics(test_actual, forecast).items()}})
    for record in records:
        run_id = (record["model"], record["variant"])
        test_x = examples[record["window"]]["test"][0]
        forecast = predict(models[run_id], test_x, scaler)
        record.update({f"test_{name}": score for name, score in metrics(test_actual, forecast).items()})
        if record in winners:
            frame[record["model"]] = forecast

    results = pd.DataFrame(records + baseline_rows)
    results.to_csv(output / f"{stem}_all_metrics.csv", index=False, float_format="%.8f")
    pd.DataFrame(winners + baseline_rows).to_csv(output / f"{stem}_selected_metrics.csv", index=False, float_format="%.8f")
    frame.to_csv(output / f"{stem}_test_forecasts.csv", float_format="%.6f")
    pd.DataFrame([
        {"model": architecture, "variant": variant, **step}
        for (architecture, variant), history in histories.items()
        for step in history
    ]).to_csv(output / f"{stem}_history.csv", index=False)
    plot_experiments(results, stem, output)
    plot_loss(winners, histories, stem, output)
    plot_test(frame, best["model"], stem, horizon, output)
    print(f"{stem} selected by validation: {best['model']} / {best['variant']}; "
          f"sample counts: { {name: len(indices) for name, indices in positions.items()} }", flush=True)
    return {name: len(indices) for name, indices in positions.items()}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, default=ROOT / "noaa_gsod_sochi_2015-2024.csv")
    parser.add_argument("--output", type=Path, default=ROOT / "results")
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update({"axes.spines.top": False, "axes.spines.right": False})
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)

    series = load_series(args.input)
    splits = make_splits(len(series))
    train_end = splits["train"][1]
    train_observed = series["temp_c_observed"].iloc[:train_end].dropna()
    scaler = StandardScaler().fit(train_observed.to_numpy().reshape(-1, 1))
    series.to_csv(args.output / "daily_temperature_c.csv", float_format="%.6f")
    series["temp_c_observed"].describe().to_csv(args.output / "temperature_statistics.csv")
    plot_series(series, splits, args.output)
    plot_windows(args.output)
    counts = {stem: run_horizon(series, splits, scaler, stem, horizon, args.output)
              for stem, horizon in HORIZONS.items()}
    pd.DataFrame([
        {"split": name, "start": series.index[start].date(), "end": series.index[end - 1].date(),
         "calendar_days": end - start, "missing_observations": series["temp_c_observed"].iloc[start:end].isna().sum(),
         **{f"{stem}_examples": count[name] for stem, count in counts.items()}}
        for name, (start, end) in splits.items()
    ]).to_csv(args.output / "splits.csv", index=False)


if __name__ == "__main__":
    main()
