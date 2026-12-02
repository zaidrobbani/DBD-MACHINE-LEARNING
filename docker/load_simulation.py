"""Simulasi beban kerja ke serving-lb untuk dashboard Grafana (LK-11).

Berbeda dengan docker/load_test.sh yang mengirim satu contoh input yang sama,
skrip ini mengirim baris fitur sungguhan dari data/processed/features.csv
(90 hari terakhir), sehingga panel skor prediksi dan data drift punya variasi.

Fase:
  normal : baris apa adanya, dengan laju tetap (--rps)
  spike  : tanpa jeda, sebanyak --concurrency request paralel (uji beban tinggi)
  drift  : baris yang sengaja digeser untuk mensimulasikan data drift:
           fitur page_views x3 (lonjakan pencarian DBD) dan curah hujan x2.5

Contoh:
  python docker/load_simulation.py --phase normal --duration 300 --rps 40
  python docker/load_simulation.py --phase spike --duration 120 --concurrency 30
  python docker/load_simulation.py --phase drift --duration 240 --rps 40
"""

import argparse
import random
import threading
import time
from collections import Counter
from concurrent.futures import ThreadPoolExecutor

import pandas as pd
import requests

FEATURES = [
    "day_of_week", "month", "is_weekend", "pv_today", "pv_lag_1", "pv_lag_2", "pv_lag_3", "pv_lag_7",
    "pv_lag_14", "pv_mean_7", "pv_mean_14", "pv_mean_28", "pv_std_7", "pv_trend", "precip_sum_7",
    "temp_mean_7", "humidity_mean_7", "precip_sum_14", "temp_mean_14", "humidity_mean_14", "precip_sum_28",
    "temp_mean_28", "humidity_mean_28", "precip_sum_14_lag_7", "humidity_mean_14_lag_7",
    "precip_sum_14_lag_14", "humidity_mean_14_lag_14",
]
INT_COLS = ["day_of_week", "month", "is_weekend"]


def load_rows(path: str, days: int, phase: str) -> list[dict]:
    df = pd.read_csv(path, parse_dates=["date"])
    df = df[df["date"] > df["date"].max() - pd.Timedelta(days=days)][FEATURES].copy()
    if phase == "drift":
        pv = [c for c in FEATURES if c.startswith("pv_") and c != "pv_trend"]
        df[pv] = df[pv] * 3
        df["pv_trend"] = df["pv_trend"] * 3
        rain = [c for c in FEATURES if c.startswith("precip_")]
        df[rain] = df[rain] * 2.5
    df[INT_COLS] = df[INT_COLS].astype(int)
    return df.to_dict(orient="records")


def main() -> None:
    p = argparse.ArgumentParser(description="Simulasi beban kerja ke serving-lb")
    p.add_argument("--phase", choices=["normal", "spike", "drift"], default="normal")
    p.add_argument("--duration", type=float, default=60, help="detik")
    p.add_argument("--rps", type=float, default=40, help="laju target untuk normal/drift")
    p.add_argument("--concurrency", type=int, default=30)
    p.add_argument("--url", default="http://localhost:8090/invocations")
    p.add_argument("--data", default="data/processed/features.csv")
    p.add_argument("--days", type=int, default=90, help="ambil baris N hari terakhir")
    args = p.parse_args()

    rows = load_rows(args.data, args.days, args.phase)
    session = requests.Session()
    session.mount("http://", requests.adapters.HTTPAdapter(pool_maxsize=args.concurrency))
    codes, served, lock = Counter(), Counter(), threading.Lock()
    deadline = time.time() + args.duration

    def send() -> None:
        try:
            r = session.post(args.url, json={"dataframe_records": [random.choice(rows)]}, timeout=10)
            key, rep = r.status_code, r.headers.get("X-Served-By", "?")
        except requests.RequestException as exc:
            key, rep = type(exc).__name__, "-"
        with lock:
            codes[key] += 1
            served[rep] += 1

    start = time.time()
    print(f"[sim] {time.strftime('%H:%M:%S')} mulai fase {args.phase}, {len(rows)} baris, {args.duration:.0f} s", flush=True)
    with ThreadPoolExecutor(max_workers=args.concurrency) as pool:
        if args.phase == "spike":
            def worker():
                while time.time() < deadline:
                    send()
            for _ in range(args.concurrency):
                pool.submit(worker)
        else:
            interval, nxt = 1.0 / args.rps, time.time()
            while time.time() < deadline:
                pool.submit(send)
                nxt += interval
                time.sleep(max(0.0, nxt - time.time()))
    elapsed = time.time() - start
    total = sum(codes.values())
    print(f"[sim] {time.strftime('%H:%M:%S')} selesai fase {args.phase}: {total} request dalam {elapsed:.1f} s "
          f"({total / elapsed:.1f} req/s), status {dict(codes)}")
    for rep, n in sorted(served.items()):
        print(f"[sim]   {rep}: {n} request")


if __name__ == "__main__":
    main()
