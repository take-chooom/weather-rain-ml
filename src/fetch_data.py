from datetime import date, datetime
from pathlib import Path
import pandas as pd
import meteostat as ms


def fetch_daily_weather(
    lat: float,
    lon: float,
    start: str = "2018-01-01",
    end: str | None = None,
) -> pd.DataFrame:
    """
    Meteostat(v2) 推奨ルート:
    Point -> nearby stations -> daily -> interpolate -> fetch
    """
    if end is None:
        end = datetime.now().strftime("%Y-%m-%d")

    start_d = date.fromisoformat(start)
    end_d = date.fromisoformat(end)

    point = ms.Point(lat, lon,10)

    # 近くの観測所を探す（まずは4つ）
    stations = ms.stations.nearby(point, limit=4)

    # 日次データ取得 → 地点に補間
    ts = ms.daily(stations, start_d, end_d)
    df = ms.interpolate(ts, point).fetch()

    if df is None or len(df) == 0:
        raise RuntimeError("この地点/期間でデータが取得できませんでした（観測所が見つからない/欠損が多い可能性）")

    # 必要列だけ（存在するものだけ）残す
    keep = [c for c in ["tavg", "tmin", "tmax", "prcp", "snow", "wspd", "pres", "rhum"] if c in df.columns]
    df = df[keep].copy()

    # index(日付)を列に
    df.reset_index(inplace=True)
    df.rename(columns={"time": "date"}, inplace=True)
    df["date"] = pd.to_datetime(df["date"]).dt.date

    return df


def make_label_nextday_rain(df: pd.DataFrame, threshold_mm: float = 0.1) -> pd.DataFrame:
    """
    翌日が雨か(1/0) を作る。
    prcp(降水量mm)が threshold_mm 以上なら雨扱い。
    """
    if "prcp" not in df.columns:
        raise ValueError("この地点データに prcp 列がありません（降水量が取れていない）")

    df = df.sort_values("date").reset_index(drop=True)

    # 翌日の降水量
    df["prcp_next"] = df["prcp"].shift(-1)

    # 翌日雨ラベル
    df["y_nextday_rain"] = (df["prcp_next"].fillna(0) >= threshold_mm).astype(int)

    # 最終日は翌日が無いので落とす（学習用）
    df = df.iloc[:-1].copy()

    return df


def main() -> None:
    # ★ デフォルトは東京駅付近 必要に応じて変える
    lat, lon = 35.681236, 139.767125

    out_dir = Path("data")
    out_dir.mkdir(exist_ok=True)

    df = fetch_daily_weather(lat, lon, start="2018-01-01")
    df = make_label_nextday_rain(df, threshold_mm=0.1)

    csv_path = out_dir / "daily_weather_tokyo.csv"
    xlsx_path = out_dir / "daily_weather_tokyo.xlsx"

    df.to_csv(csv_path, index=False)
    df.to_excel(xlsx_path, index=False)

    print(f"Saved: {csv_path}")
    print(f"Saved: {xlsx_path}")


if __name__ == "__main__":
    main()
