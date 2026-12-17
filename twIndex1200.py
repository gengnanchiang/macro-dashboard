# -*- coding: utf-8 -*-
"""
Created on Tue Nov 03 23:30:00 2026

@author: James Chiang
"""

from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor, as_completed
import datetime
import gc
import hashlib
import inspect
import io
import json
import math
import os
import pickle
import time
from typing import Dict, Tuple, Optional, List, Union
import numpy as np
import pandas as pd
import plotly.graph_objects as go
import requests
from sklearn.linear_model import LogisticRegression
import streamlit as st
import yfinance as yf

TZ_TW = datetime.timezone(datetime.timedelta(hours=8))


def get_tw_now() -> datetime.datetime:
    """強制取得台灣時間 (UTC+8)，避免 Streamlit Cloud (UTC+0) 誤判盤後公告時點"""
    return datetime.datetime.now(TZ_TW)

try:
    from numba import njit as _numba_njit
    HAS_NUMBA = True
except Exception:
    HAS_NUMBA = False
    _numba_njit = None

# -----------------------------------------------------------------------------
# 模型訓練與尋優結果本地磁碟快取 (Disk Cache)
# -----------------------------------------------------------------------------
MODEL_DISK_CACHE_PATH = "model_opt_cache_1200d.pkl"
MODEL_DISK_CACHE_VERSION = "v2026_12_1200d_ortho11_vif_purged_cv_oof_pf_v4"
MODEL_DISK_CACHE_LATEST_KEY = "__latest_model_and_opt_settings__"


def _df_fingerprint(df: Optional[pd.DataFrame]) -> str:
    """快速計算 DataFrame 內容指紋，確保底層行情/籌碼有任一變動時自動失效重算"""
    if df is None or not isinstance(df, pd.DataFrame) or df.empty:
        return "empty"
    h = hashlib.sha256()
    h.update(f"{df.shape}|{list(df.columns)}".encode("utf-8"))
    try:
        hashed = pd.util.hash_pandas_object(df, index=True).to_numpy(dtype=np.uint64, copy=False)
        h.update(hashed.tobytes())
    except Exception:
        h.update(str(df.index.min()).encode("utf-8"))
        h.update(str(df.index.max()).encode("utf-8"))
        h.update(str(df.iloc[-1].to_dict()).encode("utf-8"))
    return h.hexdigest()[:24]


def _build_disk_cache_key(namespace: str, payload: Dict[str, object]) -> str:
    raw = json.dumps(
        {"v": MODEL_DISK_CACHE_VERSION, "ns": namespace, "p": payload},
        sort_keys=True,
        ensure_ascii=False,
        default=str,
    )
    return hashlib.sha256(raw.encode("utf-8")).hexdigest()


def _load_disk_cache_entry(
    cache_key: str, cache_path: str = MODEL_DISK_CACHE_PATH
) -> Optional[object]:
    if not os.path.exists(cache_path) or os.path.getsize(cache_path) == 0:
        return None
    try:
        with open(cache_path, "rb") as f:
            store = pickle.load(f)
        if isinstance(store, dict) and cache_key in store:
            return store[cache_key]
    except Exception:
        return None
    return None


def _save_disk_cache_entry(
    cache_key: str,
    value: object,
    cache_path: str = MODEL_DISK_CACHE_PATH,
    max_entries: int = 24,
) -> None:
    store = {}
    if os.path.exists(cache_path) and os.path.getsize(cache_path) > 0:
        try:
            with open(cache_path, "rb") as f:
                loaded = pickle.load(f)
            if isinstance(loaded, dict):
                store = loaded
        except Exception:
            store = {}
    if cache_key in store:
        store.pop(cache_key, None)
    store[cache_key] = value
    # 淘汰最舊項目時永久保留最近一次尋優快照 (MODEL_DISK_CACHE_LATEST_KEY)
    regular_keys = [k for k in store.keys() if k != MODEL_DISK_CACHE_LATEST_KEY]
    while len(regular_keys) > max_entries:
        oldest_k = regular_keys.pop(0)
        store.pop(oldest_k, None)
    tmp_path = f"{cache_path}.tmp"
    try:
        with open(tmp_path, "wb") as f:
            pickle.dump(store, f, protocol=pickle.HIGHEST_PROTOCOL)
        os.replace(tmp_path, cache_path)
    except Exception:
        try:
            if os.path.exists(tmp_path):
                os.remove(tmp_path)
        except Exception:
            pass
        try:
            with open(cache_path, "wb") as f:
                pickle.dump(store, f, protocol=pickle.HIGHEST_PROTOCOL)
        except Exception:
            pass


def _save_latest_opt_snapshot(
    opt_res: Dict[str, object],
    meta: Dict[str, object],
    cache_path: str = MODEL_DISK_CACHE_PATH,
) -> None:
    """將最近一次手動尋優之完整模型與九宮格結果永久保留於 Model and Optimal Cache Settings，供下次開啟 APP 秒載"""
    payload = {
        "version": MODEL_DISK_CACHE_VERSION,
        "saved_at": get_tw_now().strftime("%Y-%m-%d %H:%M:%S"),
        "meta": dict(meta),
        "result": dict(opt_res),
    }
    _save_disk_cache_entry(MODEL_DISK_CACHE_LATEST_KEY, payload, cache_path=cache_path)


def _load_latest_opt_snapshot(
    cache_path: str = MODEL_DISK_CACHE_PATH,
) -> Optional[Dict[str, object]]:
    """讀取上次保存於 Model and Optimal Cache Settings 之同版本尋優結果（版本不符時自動忽略，避免載入舊版過擬合快取）"""
    if not os.path.exists(cache_path) or os.path.getsize(cache_path) == 0:
        return None
    try:
        with open(cache_path, "rb") as f:
            store = pickle.load(f)
        if not isinstance(store, dict):
            return None
        latest = store.get(MODEL_DISK_CACHE_LATEST_KEY)
        if (
            isinstance(latest, dict)
            and latest.get("version") == MODEL_DISK_CACHE_VERSION
            and isinstance(latest.get("result"), dict)
        ):
            res_dict = latest["result"]
            if "best_engine_state" in res_dict and "best_bull" in res_dict:
                return latest
    except Exception:
        return None
    return None


def get_model_disk_cache_info(cache_path: str = MODEL_DISK_CACHE_PATH) -> Dict[str, object]:
    if not os.path.exists(cache_path) or os.path.getsize(cache_path) == 0:
        return {
            "exists": False,
            "size_str": "未建立",
            "mtime_str": "無記錄",
            "entries_str": "0 組",
            "latest_summary": "",
        }
    size_kb = os.path.getsize(cache_path) / 1024.0
    mtime_str = datetime.datetime.fromtimestamp(os.path.getmtime(cache_path), tz=TZ_TW).strftime("%Y-%m-%d %H:%M:%S")
    entries_cnt = 0
    latest_summary = ""
    try:
        with open(cache_path, "rb") as f:
            store = pickle.load(f)
        if isinstance(store, dict):
            entries_cnt = sum(1 for k in store.keys() if k != MODEL_DISK_CACHE_LATEST_KEY)
            snap = store.get(MODEL_DISK_CACHE_LATEST_KEY)
            if isinstance(snap, dict) and isinstance(snap.get("result"), dict):
                r = snap["result"]
                m = snap.get("meta", {}) or {}
                sl_v = float(r.get("best_stop_loss_pct", 0.0))
                sl_s = f"-{sl_v:.1f}%" if sl_v > 0 else "無停損"
                t_date_s = m.get("target_date", "-")
                latest_summary = (
                    f"上次尋優 ({snap.get('saved_at', mtime_str)})｜目標日 `{t_date_s}`｜"
                    f"多≥{r.get('best_bull', '-')}% / 空≤{r.get('best_bear', '-')}%｜停損 `{sl_s}`｜"
                    f"波段 `{r.get('best_label_horizon', '-')}日`"
                )
    except Exception:
        entries_cnt = 0
    return {
        "exists": True,
        "size_str": f"{size_kb:.1f} KB",
        "mtime_str": mtime_str,
        "entries_str": f"{entries_cnt} 組快取",
        "latest_summary": latest_summary,
    }

# -----------------------------------------------------------------------------
# 台灣市場休市日、國定假日與國安基金護盤期間配置表
# -----------------------------------------------------------------------------
TW_HOLIDAYS_MAP = {
    datetime.date(2023, 9, 29): "中秋節",
    datetime.date(2023, 10, 9): "國慶日彈性放假",
    datetime.date(2023, 10, 10): "國慶日",
    datetime.date(2024, 1, 1): "元旦開國紀念日",
    datetime.date(2024, 2, 6): "農曆春節前封關休市",
    datetime.date(2024, 2, 7): "農曆春節前休市",
    datetime.date(2024, 2, 8): "農曆小年夜調整放假",
    datetime.date(2024, 2, 9): "農曆除夕",
    datetime.date(2024, 2, 12): "春節初三",
    datetime.date(2024, 2, 13): "春節初四補假",
    datetime.date(2024, 2, 14): "春節初五調整放假",
    datetime.date(2024, 2, 28): "二二八和平紀念日",
    datetime.date(2024, 4, 4): "兒童節與清明節",
    datetime.date(2024, 4, 5): "清明節調整放假",
    datetime.date(2024, 5, 1): "勞動節",
    datetime.date(2024, 6, 10): "端午節",
    datetime.date(2024, 7, 24): "凱米颱風停班停課休市",
    datetime.date(2024, 7, 25): "凱米颱風停班停課休市",
    datetime.date(2024, 9, 17): "中秋節",
    datetime.date(2024, 10, 2): "山陀兒颱風停班停課休市",
    datetime.date(2024, 10, 3): "山陀兒颱風停班停課休市",
    datetime.date(2024, 10, 10): "國慶日",
    datetime.date(2024, 10, 31): "康芮颱風停班停課休市",
    datetime.date(2025, 1, 1): "元旦開國紀念日",
    datetime.date(2025, 1, 23): "農曆春節前封關休市",
    datetime.date(2025, 1, 24): "農曆春節前休市",
    datetime.date(2025, 1, 27): "農曆小年夜調整放假",
    datetime.date(2025, 1, 28): "農曆除夕",
    datetime.date(2025, 1, 29): "春節初一",
    datetime.date(2025, 1, 30): "春節初二",
    datetime.date(2025, 1, 31): "春節初三",
    datetime.date(2025, 2, 28): "二二八和平紀念日",
    datetime.date(2025, 4, 3): "兒童節前一日調整放假",
    datetime.date(2025, 4, 4): "兒童節與清明節",
    datetime.date(2025, 5, 1): "勞動節",
    datetime.date(2025, 5, 30): "端午節補假",
    datetime.date(2025, 10, 6): "中秋節",
    datetime.date(2025, 10, 10): "國慶日",
    datetime.date(2026, 1, 1): "元旦開國紀念日",
    datetime.date(2026, 2, 16): "農曆除夕前封關/春節調整",
    datetime.date(2026, 2, 17): "農曆除夕",
    datetime.date(2026, 2, 18): "春節初一",
    datetime.date(2026, 2, 19): "春節初二",
    datetime.date(2026, 2, 20): "春節初三",
    datetime.date(2026, 2, 27): "和平紀念日補假",
    datetime.date(2026, 2, 28): "二二八和平紀念日",
    datetime.date(2026, 4, 3): "兒童節補假",
    datetime.date(2026, 4, 6): "清明節補假",
    datetime.date(2026, 5, 1): "勞動節",
    datetime.date(2026, 6, 19): "端午節",
    datetime.date(2026, 9, 25): "中秋節",
    datetime.date(2026, 10, 9): "國慶日補假",
    datetime.date(2026, 10, 10): "國慶日",
    datetime.date(2026, 10, 23): "天然災害停止上班上課（颱風假休市）",
    datetime.date(2026, 10, 26): "光復節/國慶調移補假",
}

US_MACRO_EVENTS_MAP = {
    # 2025 年 FOMC 利率決策會議發布日
    datetime.date(2025, 1, 29): "⚡ FOMC 利率決策公布",
    datetime.date(2025, 3, 19): "⚡ FOMC 利率決策與經濟展望",
    datetime.date(2025, 5, 7): "⚡ FOMC 利率決策公布",
    datetime.date(2025, 6, 18): "⚡ FOMC 利率決策與點陣圖",
    datetime.date(2025, 7, 30): "⚡ FOMC 利率決策公布",
    datetime.date(2025, 9, 17): "⚡ FOMC 利率決策與點陣圖",
    datetime.date(2025, 10, 29): "⚡ FOMC 利率決策公布",
    datetime.date(2025, 12, 10): "⚡ FOMC 利率決策與點陣圖",
    # 2025 年 美國 CPI 通膨報告發布日 (BLS 官方日程與實際發布日)
    datetime.date(2025, 1, 15): "🚨 美國 CPI 通膨發布",
    datetime.date(2025, 2, 12): "🚨 美國 CPI 通膨發布",
    datetime.date(2025, 3, 12): "🚨 美國 CPI 通膨發布",
    datetime.date(2025, 4, 10): "🚨 美國 CPI 通膨發布",
    datetime.date(2025, 5, 13): "🚨 美國 CPI 通膨發布",
    datetime.date(2025, 6, 11): "🚨 美國 CPI 通膨發布",
    datetime.date(2025, 7, 15): "🚨 美國 CPI 通膨發布",
    datetime.date(2025, 8, 12): "🚨 美國 CPI 通膨發布",
    datetime.date(2025, 9, 11): "🚨 美國 CPI 通膨發布",
    datetime.date(2025, 10, 15): "🚨 美國 CPI 通膨發布 (原定日程)",
    datetime.date(2025, 10, 24): "🚨 美國 CPI 通膨發布",
    datetime.date(2025, 11, 13): "🚨 美國 CPI 通膨發布 (原定日程)",
    datetime.date(2025, 12, 18): "🚨 美國 CPI 通膨發布",
    # 2025 年 美國非農就業報告 (NFP) 發布日 (BLS 官方日程與實際發布日)
    datetime.date(2025, 1, 10): "💼 美國非農就業報告 (NFP)",
    datetime.date(2025, 2, 7): "💼 美國非農就業報告 (NFP)",
    datetime.date(2025, 3, 7): "💼 美國非農就業報告 (NFP)",
    datetime.date(2025, 4, 4): "💼 美國非農就業報告 (NFP)",
    datetime.date(2025, 5, 2): "💼 美國非農就業報告 (NFP)",
    datetime.date(2025, 6, 6): "💼 美國非農就業報告 (NFP)",
    datetime.date(2025, 7, 3): "💼 美國非農就業報告 (NFP)",
    datetime.date(2025, 8, 1): "💼 美國非農就業報告 (NFP)",
    datetime.date(2025, 9, 5): "💼 美國非農就業報告 (NFP)",
    datetime.date(2025, 10, 3): "💼 美國非農就業報告 (NFP) (原定日程)",
    datetime.date(2025, 11, 7): "💼 美國非農就業報告 (NFP) (原定日程)",
    datetime.date(2025, 11, 20): "💼 美國非農就業報告 (NFP)",
    datetime.date(2025, 12, 5): "💼 美國非農就業報告 (NFP) (原定日程)",
    datetime.date(2025, 12, 16): "💼 美國非農就業報告 (NFP)",
    # 2026 年 FOMC 利率決策會議發布日
    datetime.date(2026, 1, 28): "⚡ FOMC 利率決策公布",
    datetime.date(2026, 3, 18): "⚡ FOMC 利率決策與經濟展望",
    datetime.date(2026, 5, 6): "⚡ FOMC 利率決策公布",
    datetime.date(2026, 6, 17): "⚡ FOMC 利率決策與點陣圖",
    datetime.date(2026, 7, 29): "⚡ FOMC 利率決策公布",
    datetime.date(2026, 9, 16): "⚡ FOMC 利率決策與點陣圖",
    datetime.date(2026, 10, 28): "⚡ FOMC 利率決策公布",
    datetime.date(2026, 12, 9): "⚡ FOMC 利率決策與點陣圖",
    # 2026 年 美國 CPI 通膨報告發布日
    datetime.date(2026, 1, 14): "🚨 美國 CPI 通膨發布",
    datetime.date(2026, 2, 13): "🚨 美國 CPI 通膨發布",
    datetime.date(2026, 3, 11): "🚨 美國 CPI 通膨發布",
    datetime.date(2026, 4, 10): "🚨 美國 CPI 通膨發布",
    datetime.date(2026, 5, 12): "🚨 美國 CPI 通膨發布",
    datetime.date(2026, 6, 10): "🚨 美國 CPI 通膨發布",
    datetime.date(2026, 7, 14): "🚨 美國 CPI 通膨發布",
    datetime.date(2026, 8, 12): "🚨 美國 CPI 通膨發布",
    datetime.date(2026, 9, 11): "🚨 美國 CPI 通膨發布",
    datetime.date(2026, 10, 14): "🚨 美國 CPI 通膨發布",
    datetime.date(2026, 11, 12): "🚨 美國 CPI 通膨發布",
    datetime.date(2026, 12, 10): "🚨 美國 CPI 通膨發布",
    # 2026 年 美國非農就業報告 (NFP) 發布日
    datetime.date(2026, 1, 9): "💼 美國非農就業報告 (NFP)",
    datetime.date(2026, 2, 6): "💼 美國非農就業報告 (NFP)",
    datetime.date(2026, 3, 6): "💼 美國非農就業報告 (NFP)",
    datetime.date(2026, 4, 3): "💼 美國非農就業報告 (NFP)",
    datetime.date(2026, 5, 8): "💼 美國非農就業報告 (NFP)",
    datetime.date(2026, 6, 5): "💼 美國非農就業報告 (NFP)",
    datetime.date(2026, 7, 2): "💼 美國非農就業報告 (NFP)",
    datetime.date(2026, 8, 7): "💼 美國非農就業報告 (NFP)",
    datetime.date(2026, 9, 4): "💼 美國非農就業報告 (NFP)",
    datetime.date(2026, 10, 2): "💼 美國非農就業報告 (NFP)",
    datetime.date(2026, 11, 6): "💼 美國非農就業報告 (NFP)",
    datetime.date(2026, 12, 4): "💼 美國非農就業報告 (NFP)",
}



def check_is_taiwan_holiday(d: datetime.date) -> Tuple[bool, str]:
    if d.weekday() == 5:
        return True, "週六非交易日"
    if d.weekday() == 6:
        return True, "週日非交易日"
    if d in TW_HOLIDAYS_MAP:
        return True, f"台灣休假日（{TW_HOLIDAYS_MAP[d]}）"
    return False, ""


# 國安基金第8次、第9次與第10次完整進場護盤期間設定
NSF_ACTIVE_PERIODS = [
    # 第8次進場護盤期間：2022/07/13 ~ 2023/04/13
    (datetime.date(2022, 7, 13), datetime.date(2023, 4, 13)),
    # 第9次進場護盤期間：2025/04/09 ~ 2026/01/12
    (datetime.date(2025, 4, 9), datetime.date(2026, 1, 12)),
    # 第10次進場護盤期間：2026/11/09 ~ 持續護盤中 (預設至 2099/12/31)
    (datetime.date(2026, 11, 9), datetime.date(2099, 12, 31)),
]


def check_is_nsf_active(d: datetime.date) -> int:
    """
    判斷國安基金進場護盤期間虛擬變數 (Dummy Variable)：
    - 凡處於第8次、第9次及第10次國安基金進場護盤期間內，皆設為 1，未護盤期間設為 0：
      * 第8次護盤期間：2022/07/13 - 2023/04/13
      * 第9次護盤期間：2025/04/09 - 2026/01/12
      * 第10次護盤期間：2026/11/09 - 持續進行中
    """
    if isinstance(d, pd.Timestamp):
        d = d.date()
    elif isinstance(d, datetime.datetime):
        d = d.date()

    for start_d, end_d in NSF_ACTIVE_PERIODS:
        if start_d <= d <= end_d:
            return 1
    return 0


# -----------------------------------------------------------------------------
# 0. 多使用者權限與身分驗證層
# -----------------------------------------------------------------------------
def safe_get_secret(key: str, default=None):
    """安全讀取 st.secrets，避免無 .streamlit/secrets.toml 時拋出 StreamlitSecretNotFoundError"""
    try:
        if key in st.secrets:
            return st.secrets[key]
    except Exception:
        pass
    return default



def load_user_sidebar_prefs(
    prefs_path: str, username: str, defaults: Dict[str, object]
) -> Dict[str, object]:
    """讀取指定使用者前一次儲存於本地 JSON 之左側選項設定，若無紀錄則回傳系統預設值"""
    res = dict(defaults)
    if not username or not os.path.exists(prefs_path):
        return res
    try:
        with open(prefs_path, "r", encoding="utf-8") as f:
            all_prefs = json.load(f)
        if isinstance(all_prefs, dict) and isinstance(all_prefs.get(username), dict):
            user_saved = all_prefs[username]
            for k in defaults.keys():
                if k in user_saved and user_saved[k] is not None:
                    res[k] = user_saved[k]
    except Exception:
        pass
    return res


def save_user_sidebar_prefs(
    prefs_path: str, username: str, prefs: Dict[str, object]
) -> None:
    """以原子寫入方式保存指定使用者之左側選項設定至本地 JSON"""
    if not username:
        return
    all_prefs = {}
    if os.path.exists(prefs_path):
        try:
            with open(prefs_path, "r", encoding="utf-8") as f:
                loaded = json.load(f)
            if isinstance(loaded, dict):
                all_prefs = loaded
        except Exception:
            all_prefs = {}
    all_prefs[username] = dict(prefs)
    tmp_path = f"{prefs_path}.tmp"
    try:
        with open(tmp_path, "w", encoding="utf-8") as f:
            json.dump(all_prefs, f, ensure_ascii=False, indent=2)
        os.replace(tmp_path, prefs_path)
    except Exception:
        try:
            if os.path.exists(tmp_path):
                os.remove(tmp_path)
        except Exception:
            pass
        try:
            with open(prefs_path, "w", encoding="utf-8") as f:
                json.dump(all_prefs, f, ensure_ascii=False, indent=2)
        except Exception:
            pass


def check_password() -> bool:
    if st.session_state.get("authenticated", False):
        return True

    default_users = {
        "admin": "taiex888",
        "analyst01": "quant2026",
        "manager": "fund999",
        "guest": "read123",
    }

    creds = safe_get_secret("credentials", None)
    if creds is not None and "users" in creds:
        valid_users = dict(creds["users"])
    else:
        valid_users = default_users

    col_l, col_center, col_r = st.columns([1, 2, 1])
    with col_center:
        st.markdown("### 🔒 TAIEX 量化監控終端使用者登入")
        st.caption("請輸入授權之帳號與密碼以解鎖即時模型與數據權限。")
        with st.form("login_form"):
            input_user = st.text_input("使用者帳號 (Username)").strip()
            input_pwd = st.text_input("存取密碼 (Password)", type="password").strip()
            submit = st.form_submit_button("登入系統", use_container_width=True)

            if submit:
                if input_user in valid_users and valid_users[input_user] == input_pwd:
                    st.session_state["authenticated"] = True
                    st.session_state["current_user"] = input_user
                    st.success(f"身分驗證成功，歡迎 {input_user}！正在載入...")
                    st.rerun()
                else:
                    st.error("❌ 帳號不存在或密碼錯誤，請重新確認！")

        if os.path.exists("user_prefs_1200d.json"):
            if st.button("🧹 清除本地選項記憶檔 (user_prefs_1200d.json)", use_container_width=True):
                try:
                    os.remove("user_prefs_1200d.json")
                    st.success("✅ 已清除舊選項記憶檔，請重新登入。")
                    st.rerun()
                except Exception as e:
                    st.warning(f"⚠️ 無法刪除記憶檔: {e}")

    return False




# -----------------------------------------------------------------------------
# 1. 資料爬蟲管線（多軌備援、穿透補齊、零空值保證）
# -----------------------------------------------------------------------------
class MarketDataPipeline:

    def __init__(self):
        self.headers = {
            "User-Agent": (
                "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
                "AppleWebKit/537.36 (KHTML, like Gecko) "
                "Chrome/124.0.0.0 Safari/537.36"
            ),
            "Accept": "text/html,application/xhtml+xml,application/xml;q=0.9,image/avif,image/webp,*/*;q=0.8",
            "Accept-Language": "zh-TW,zh;q=0.9,en-US;q=0.8,en;q=0.7",
        }
        self.taifex_parquet_path = "taifex_chip_1200d.parquet"
        self.twse_parquet_path = "twse_chip_1200d.parquet"
        self.txf_price_parquet_path = "txf_prices_1200d.parquet"
        self.sbl_parquet_path = "twse_sbl_1200d.parquet"
        self.yf_market_parquet_path = "yf_market_1200d.parquet"
        self.signal_ledger_parquet_path = "oos_signal_ledger.parquet"
        self.non_trading_cache_path = "non_trading_dates_cache.json"
        self.txf_ah_cache_path = "txf_ah_daily_cache.json"
        self.last_us_live_meta: Dict[str, object] = {}
        self.last_cache_audit: Dict[str, Dict[str, object]] = {}
        self._yf_synced_bounds: Optional[Tuple[datetime.date, datetime.date]] = None
        self._parquet_mem_cache: Dict[str, pd.DataFrame] = {}
        self._yf_crumb_session: Optional[requests.Session] = None
        self._yf_crumb_val: str = ""
        self._yf_crumb_ts: float = 0.0

    @staticmethod
    def _group_dates_into_ranges(
        dates: List[datetime.date],
        max_gap_days: int = 7,
        max_span_days: int = 28,
    ) -> List[Tuple[datetime.date, datetime.date]]:
        """
        將離散缺失日期聚類成精簡連續區間 [(start_d, end_d), ...]：
        - 避免因單一早期休市/漏失日與最新交易日並存，而觸發整段 360 日從頭下載。
        - 每個區間最長不超過 max_span_days（配合期交所 28 日 / FinMind 180 日上限）。
        """
        if not dates:
            return []
        sorted_dates = sorted(set(dates))
        ranges: List[Tuple[datetime.date, datetime.date]] = []
        seg_start = sorted_dates[0]
        seg_end = sorted_dates[0]
        for d in sorted_dates[1:]:
            if (d - seg_end).days <= max_gap_days and (d - seg_start).days < max_span_days:
                seg_end = d
            else:
                ranges.append((seg_start, seg_end))
                seg_start = d
                seg_end = d
        ranges.append((seg_start, seg_end))
        return ranges

    def _load_known_non_trading_dates(self, source_key: str) -> set:
        """讀取已確認為歷史休市/官方無資料之日期集合，避免每次啟動重複向交易所查詢同一個休市日"""
        if not os.path.exists(self.non_trading_cache_path):
            return set()
        try:
            with open(self.non_trading_cache_path, "r", encoding="utf-8") as f:
                raw = json.load(f)
            if isinstance(raw, dict) and isinstance(raw.get(source_key), list):
                out = set()
                for s in raw[source_key]:
                    try:
                        out.add(datetime.date.fromisoformat(str(s)))
                    except Exception:
                        pass
                return out
        except Exception:
            pass
        return set()

    def _record_known_non_trading_dates(
        self, source_key: str, dates_to_mark: List[datetime.date]
    ) -> None:
        """
        僅將「嚴格早於昨日（至少 2 天前）且官方明確無資料」之歷史日期記錄為已知休市日，
        絕不誤鎖最新 1~2 個營業日，確保剛公告之新資料仍能即時補齊。
        """
        if not dates_to_mark:
            return
        cutoff_d = get_tw_now().date() - datetime.timedelta(days=2)
        valid_to_mark = sorted({d for d in dates_to_mark if d <= cutoff_d})
        if not valid_to_mark:
            return
        store: Dict[str, List[str]] = {}
        if os.path.exists(self.non_trading_cache_path):
            try:
                with open(self.non_trading_cache_path, "r", encoding="utf-8") as f:
                    loaded = json.load(f)
                if isinstance(loaded, dict):
                    store = loaded
            except Exception:
                store = {}
        existing_set = set(store.get(source_key, []))
        added = False
        for d in valid_to_mark:
            iso_s = d.isoformat()
            if iso_s not in existing_set:
                existing_set.add(iso_s)
                added = True
        if not added:
            return
        store[source_key] = sorted(existing_set)
        tmp_path = f"{self.non_trading_cache_path}.tmp"
        try:
            with open(tmp_path, "w", encoding="utf-8") as f:
                json.dump(store, f, ensure_ascii=False, indent=2)
            os.replace(tmp_path, self.non_trading_cache_path)
        except Exception:
            try:
                if os.path.exists(tmp_path):
                    os.remove(tmp_path)
            except Exception:
                pass

    def _record_cache_audit(
        self,
        key: str,
        label: str,
        cached_count: int,
        missing_count: int,
        fetched_count: int = 0,
        note: str = "",
    ) -> None:
        if cached_count == 0 and missing_count > 0:
            status = "🆕 首次建檔"
        elif missing_count == 0:
            status = "✅ 完整秒載（免下載）"
        else:
            status = f"⚡ 增量補齊 (+{fetched_count}/{missing_count} 筆)"
        self.last_cache_audit[key] = {
            "label": label,
            "status": status,
            "cached_count": int(cached_count),
            "missing_count": int(missing_count),
            "fetched_count": int(fetched_count),
            "note": note,
        }

    def _read_parquet_once(self, file_path: str) -> pd.DataFrame:
        """單次啟動生命週期內每個 Parquet 檔僅自磁碟讀取一次，後續直接由記憶體秒載，杜絕重複 I/O"""
        if file_path in self._parquet_mem_cache:
            return self._parquet_mem_cache[file_path].copy()
        disk_df = pd.DataFrame()
        if os.path.exists(file_path) and os.path.getsize(file_path) > 0:
            try:
                disk_df = pd.read_parquet(file_path)
                if not disk_df.empty:
                    disk_df.index = pd.to_datetime(disk_df.index).normalize()
            except Exception:
                disk_df = pd.DataFrame()
        self._parquet_mem_cache[file_path] = disk_df
        return disk_df.copy()

    def _save_and_cache_parquet(self, df: pd.DataFrame, file_path: str) -> None:
        """原子寫入 Parquet 並同步更新記憶體快取，確保後續流程立即取得最新增量結果"""
        save_parquet_atomic(df, file_path)
        self._parquet_mem_cache[file_path] = df.copy()

    def _load_txf_ah_daily_cache(self, target_d: datetime.date) -> Optional[Dict[str, float]]:
        """讀取已收盤之單日盤後夜盤本地快取，避免 05:00~14:15 重複向期交所請求同一日夜盤"""
        if not os.path.exists(self.txf_ah_cache_path):
            return None
        try:
            with open(self.txf_ah_cache_path, "r", encoding="utf-8") as f:
                store = json.load(f)
            rec = store.get(target_d.isoformat()) if isinstance(store, dict) else None
            if isinstance(rec, dict) and "TXF_AH_Close" in rec and "txf_ah_ret" in rec:
                return {k: float(v) for k, v in rec.items()}
        except Exception:
            pass
        return None

    def _save_txf_ah_daily_cache(self, target_d: datetime.date, data: Dict[str, float]) -> None:
        """將已於 05:00 收盤並成功取得之單日盤後夜盤寫入本地 JSON 快取（最多保留近 30 日）"""
        store: Dict[str, Dict[str, float]] = {}
        if os.path.exists(self.txf_ah_cache_path):
            try:
                with open(self.txf_ah_cache_path, "r", encoding="utf-8") as f:
                    loaded = json.load(f)
                if isinstance(loaded, dict):
                    store = loaded
            except Exception:
                store = {}
        store[target_d.isoformat()] = {k: float(v) for k, v in data.items()}
        if len(store) > 30:
            for old_k in sorted(store.keys())[:-30]:
                store.pop(old_k, None)
        tmp_path = f"{self.txf_ah_cache_path}.tmp"
        try:
            with open(tmp_path, "w", encoding="utf-8") as f:
                json.dump(store, f, ensure_ascii=False, indent=2)
            os.replace(tmp_path, self.txf_ah_cache_path)
        except Exception:
            try:
                if os.path.exists(tmp_path):
                    os.remove(tmp_path)
            except Exception:
                pass

    def precheck_parquet_caches(
        self, target_date: datetime.date, exact_train_days: int = 1200
    ) -> Dict[str, Dict[str, object]]:
        """
        APP 啟動時先行掃描五大 Parquet Cache 之現有筆數與日期缺口（純本地磁碟檢查，< 0.05 秒），
        讓啟動階段即可明確得知各快取是否完整，或僅需增量補齊哪些欠缺／新增日期。
        """
        now_dt = get_tw_now()
        calendar_days = int(exact_train_days * 1.65) + 60
        start_d = target_date - datetime.timedelta(days=calendar_days)
        yf_warmup_start = start_d - datetime.timedelta(days=220)

        def _expected_weekdays(s_d: datetime.date, e_d: datetime.date, cutoff_t: datetime.time) -> List[datetime.date]:
            res = []
            c = s_d
            while c <= e_d:
                if c.weekday() < 5 and c not in TW_HOLIDAYS_MAP:
                    if not (c > now_dt.date() or (c == now_dt.date() and now_dt.time() < cutoff_t)):
                        res.append(c)
                c += datetime.timedelta(days=1)
            return res

        summary: Dict[str, Dict[str, object]] = {}
        specs = [
            ("yf_market", "Yahoo Finance 台美股", self.yf_market_parquet_path, yf_warmup_start, target_date, datetime.time(13, 45), {"TWII_Close", "sox_close", "tsm_close", "nvda_close"}, None),
            ("txf_prices", "期交所臺指期日/夜盤", self.txf_price_parquet_path, start_d, target_date, datetime.time(14, 15), {"TXF_Open", "TXF_Close", "TXF_Settle", "TXF_AH_Close"}, "txf"),
            ("twse_chip", "證交所三大法人現貨", self.twse_parquet_path, start_d, target_date, datetime.time(15, 15), {"foreign_net"}, "twse"),
            ("taifex_chip", "期交所三大法人未平倉", self.taifex_parquet_path, start_d, target_date, datetime.time(15, 0), {"tx_foreign_oi"}, "taifex"),
            ("twse_sbl", "證交所借券賣出餘額", self.sbl_parquet_path, start_d, target_date, datetime.time(21, 0), {"sbl_balance"}, "sbl"),
        ]

        for key, label, f_path, s_d, e_d, cutoff_t, req_cols, nt_key in specs:
            disk_df = self._read_parquet_once(f_path)

            has_cols = (not disk_df.empty) and req_cols.issubset(set(disk_df.columns))
            cached_cnt = len(disk_df) if has_cols else 0
            if not has_cols:
                exp_days = _expected_weekdays(s_d, e_d, cutoff_t)
                summary[key] = {
                    "label": label,
                    "exists": False,
                    "cached_count": 0,
                    "missing_count": len(exp_days),
                    "status": "🆕 待首次建檔",
                }
            else:
                if key == "yf_market":
                    earliest_c = disk_df.index.min().date()
                    tw_valid = disk_df["TWII_Close"].dropna()
                    latest_tw = tw_valid.index.max().date() if not tw_valid.empty else earliest_c
                    exp_tw = _expected_weekdays(s_d, e_d, cutoff_t)
                    latest_exp_tw = exp_tw[-1] if exp_tw else e_d
                    miss_cnt = 0
                    if earliest_c > s_d + datetime.timedelta(days=7):
                        miss_cnt += max(1, (earliest_c - s_d).days // 2)
                    if latest_tw < latest_exp_tw:
                        miss_cnt += len([d for d in exp_tw if d > latest_tw])
                    summary[key] = {
                        "label": label,
                        "exists": True,
                        "cached_count": cached_cnt,
                        "missing_count": miss_cnt,
                        "status": "✅ 完整秒載" if miss_cnt == 0 else f"⚡ 待補 {miss_cnt} 筆",
                    }
                else:
                    known_nt = self._load_known_non_trading_dates(nt_key) if nt_key else set()
                    if key == "twse_chip":
                        valid_df = disk_df.dropna(subset=["foreign_net"])
                    elif key == "taifex_chip":
                        valid_df = disk_df.dropna(subset=["tx_foreign_oi"])
                    elif key == "txf_prices":
                        valid_df = disk_df.dropna(subset=["TXF_Open", "TXF_Close"])
                    else:
                        valid_df = disk_df.dropna(subset=["sbl_balance"])
                    latest_c = valid_df.index.max().date() if not valid_df.empty else None
                    exp_days = _expected_weekdays(s_d, e_d, cutoff_t)
                    if latest_c is not None:
                        miss_days = [d for d in exp_days if d > latest_c and d not in known_nt]
                    else:
                        miss_days = [d for d in exp_days if d not in known_nt]
                    summary[key] = {
                        "label": label,
                        "exists": True,
                        "cached_count": len(valid_df),
                        "missing_count": len(miss_days),
                        "status": "✅ 完整秒載" if len(miss_days) == 0 else f"⚡ 待補 {len(miss_days)} 筆",
                    }
        return summary

    @staticmethod
    @st.cache_data(show_spinner=False, ttl=3600)
    def _read_parquet_meta_cached(file_path: str, mtime_ts: float, size_bytes: int) -> Tuple[int, int, str]:
        try:
            df = pd.read_parquet(file_path)
            records_count = len(df)
            cols_count = len(df.columns)
            if not df.empty:
                span_str = f"{df.index.min().strftime('%Y/%m/%d')} ~ {df.index.max().strftime('%Y/%m/%d')}"
            else:
                span_str = "空資料表"
            return records_count, cols_count, span_str
        except Exception:
            return 0, 0, "讀取異常"

    def get_cache_file_info(self, file_path: str) -> Dict[str, str]:
        if not os.path.exists(file_path):
            return {
                "exists": False,
                "size_str": "未建立",
                "mtime_str": "無記錄",
                "records_str": "0 筆",
                "span_str": "-",
            }

        size_bytes = os.path.getsize(file_path)
        size_kb = size_bytes / 1024.0
        mtime_ts = os.path.getmtime(file_path)
        mtime = datetime.datetime.fromtimestamp(mtime_ts, tz=TZ_TW)
        mtime_str = mtime.strftime("%Y-%m-%d %H:%M:%S")

        records_count, cols_count, span_str = self._read_parquet_meta_cached(
            file_path, mtime_ts, size_bytes
        )

        return {
            "exists": True,
            "size_str": f"{size_kb:.1f} KB",
            "mtime_str": mtime_str,
            "records_str": f"{records_count:,} 筆 ({cols_count} 欄)",
            "span_str": span_str,
        }

    def get_previous_weekday(self, target_date: datetime.date) -> datetime.date:
        d = target_date - datetime.timedelta(days=1)
        while d.weekday() >= 5:
            d -= datetime.timedelta(days=1)
        return d

    @staticmethod
    def _parse_twse_bfi82u_rows(rows: list, target_date: datetime.date) -> pd.DataFrame:
        """解析證交所 BFI82U 三大法人買賣金額統計表，容錯各種欄位數，確保完整產出 foreign_net / trust_net / dealer_net 三欄"""
        foreign_net = np.nan
        trust_net = np.nan
        dealer_total = np.nan
        dealer_parts = []

        for row in rows:
            if not row or len(row) < 4:
                continue
            item_name = str(row[0]).strip()
            # 最後一欄固定為「買賣差額」（單位：元），轉換為億元
            raw_net = str(row[-1]).replace(",", "").strip()
            if raw_net in ("", "-", "--"):
                continue
            try:
                net_val = float(raw_net) / 100_000_000.0
            except Exception:
                continue

            if "外資" in item_name:
                # 排除單獨的「外資自營商」，但保留「外資及陸資(不含外資自營商)」、「外資及陸資」、「外資」
                if item_name == "外資自營商" or item_name.startswith("外資自營"):
                    continue
                if np.isnan(foreign_net) or "不含外資自營商" in item_name:
                    foreign_net = net_val
            elif "投信" in item_name:
                trust_net = net_val
            elif "自營商" in item_name:
                if "合計" in item_name:
                    dealer_total = net_val
                else:
                    dealer_parts.append(net_val)

        if np.isnan(dealer_total):
            dealer_net = float(sum(dealer_parts)) if dealer_parts else np.nan
        else:
            dealer_net = dealer_total

        feat_dict = {
            "date": pd.to_datetime(target_date).normalize(),
            "foreign_net": foreign_net,
            "trust_net": trust_net,
            "dealer_net": dealer_net,
        }
        return pd.DataFrame([feat_dict]).set_index("date")

    def fetch_twse_single_day(
        self, target_date: datetime.date, session: Optional[requests.Session] = None
    ) -> Tuple[pd.DataFrame, bool, str]:
        date_str = target_date.strftime("%Y%m%d")
        urls = [
            f"https://www.twse.com.tw/rwd/zh/fund/BFI82U?type=day&dayDate={date_str}&response=json",
            f"https://www.twse.com.tw/fund/BFI82U?response=json&dayDate={date_str}&type=day",
        ]
        last_err = f"查無資料或休市 ({date_str})"

        for url in urls:
            for attempt in range(3):
                try:
                    if session is not None:
                        resp = session.get(url, timeout=12)
                    else:
                        req_headers = dict(self.headers)
                        req_headers.update({
                            "Accept": "application/json, text/javascript, */*; q=0.01",
                            "Referer": "https://www.twse.com.tw/zh/trading/foreign/bfi82u.html",
                            "X-Requested-With": "XMLHttpRequest",
                        })
                        resp = requests.get(url, headers=req_headers, timeout=12)

                    if resp.status_code in (403, 429):
                        last_err = f"證交所限流/拒絕連線 (HTTP {resp.status_code}, {date_str})"
                        time.sleep(3.5 * (attempt + 1))
                        continue
                    if resp.status_code != 200:
                        last_err = f"HTTP {resp.status_code} ({date_str})"
                        time.sleep(1.2 * (attempt + 1))
                        continue

                    try:
                        data = resp.json()
                    except Exception:
                        snippet = resp.text[:60].replace("\n", " ").strip()
                        last_err = f"非 JSON 回應（可能網站維護中）: {snippet}"
                        break

                    stat_msg = str(data.get("stat", ""))
                    if any(k in stat_msg for k in ["頻繁", "稍候再試", "過於頻繁"]):
                        last_err = f"證交所查詢頻繁 ({stat_msg})"
                        time.sleep(3.0 * (attempt + 1))
                        continue
                    if stat_msg != "OK" or "data" not in data or len(data["data"]) == 0:
                        last_err = f"查無資料或休市 ({date_str}: {stat_msg})"
                        break

                    day_df = self._parse_twse_bfi82u_rows(data["data"], target_date)
                    if day_df["foreign_net"].notna().any():
                        return day_df, True, "正常取得"
                    last_err = f"查無外資欄位 ({date_str})"
                    break
                except Exception as e:
                    last_err = f"擷取異常: {str(e)}"
                    time.sleep(1.5 * (attempt + 1))

        return pd.DataFrame(), False, last_err

    def fetch_twse_institutional_with_fallback(
        self, start_date: datetime.date, max_lookback_days: int = 10
    ) -> Tuple[pd.DataFrame, datetime.date, str]:
        # 優先檢查本地 Parquet 快取，已存在快取的日期絕不重複連網向證交所抓取
        disk_df = self._read_parquet_once(self.twse_parquet_path)

        now_dt = get_tw_now()
        curr = start_date
        while (start_date - curr).days <= max_lookback_days:
            if curr.weekday() < 5 and curr not in TW_HOLIDAYS_MAP:
                # 跳過未來日或當日 15:15 尚未公告之日期
                if curr > now_dt.date() or (curr == now_dt.date() and now_dt.time() < datetime.time(15, 15)):
                    curr -= datetime.timedelta(days=1)
                    continue

                curr_ts = pd.to_datetime(curr).normalize()
                if (
                    not disk_df.empty
                    and curr_ts in disk_df.index
                    and "foreign_net" in disk_df.columns
                    and pd.notna(disk_df.loc[curr_ts, "foreign_net"])
                ):
                    row_df = disk_df.loc[[curr_ts]].copy()
                    note = (
                        "自本地 Parquet 快取秒載"
                        if curr == start_date
                        else f"自本地 Parquet 快取秒載 ({curr.strftime('%Y-%m-%d')})"
                    )
                    return row_df, curr, note

                df, ok, msg = self.fetch_twse_single_day(curr)
                if ok and not df.empty:
                    # 順手寫回本地快取，避免後續重複請求
                    try:
                        merged = df.combine_first(disk_df) if not disk_df.empty else df
                        merged = merged[~merged.index.duplicated(keep="last")].sort_index()
                        self._save_and_cache_parquet(merged, self.twse_parquet_path)
                    except Exception:
                        pass
                    note = (
                        "正常取得"
                        if curr == start_date
                        else f"原日前推至有效交易日 ({curr.strftime('%Y-%m-%d')})"
                    )
                    return df, curr, note
            curr -= datetime.timedelta(days=1)
        return pd.DataFrame(), start_date, "超過回溯天數，查無有效數據"

    def fetch_taifex_single_day(
        self, target_date: datetime.date
    ) -> Tuple[pd.DataFrame, bool, str]:
        date_str = target_date.strftime("%Y/%m/%d")
        payload = {
            "queryStartDate": date_str,
            "queryEndDate": date_str,
            "commodityId": "TXF",
        }

        csv_url = "https://www.taifex.com.tw/cht/3/futContractsDateDown"
        try:
            resp = requests.post(
                csv_url, data=payload, headers=self.headers, timeout=10
            )
            resp.encoding = "big5"
            content = resp.text

            if (
                "查無資料" not in content
                and resp.status_code == 200
                and len(content.strip()) > 0
            ):
                df = pd.read_csv(io.StringIO(content))
                df.columns = [
                    str(c).strip().replace(" ", "").replace("\ufeff", "")
                    for c in df.columns
                ]

                name_cols = [c for c in df.columns if "商品名稱" in c]
                id_cols = [c for c in df.columns if "身份" in c or "身分" in c]

                if name_cols and id_cols:
                    sub_df = df[
                        df[name_cols[0]]
                        .astype(str)
                        .str.contains("TX|臺股期貨|臺指期", regex=True)
                    ].copy()
                    if not sub_df.empty:
                        res = {"date": pd.to_datetime(target_date)}
                        for _, r in sub_df.iterrows():
                            ident = str(r[id_cols[0]]).strip()
                            target_key = None
                            if "外資" in ident:
                                target_key = "tx_foreign_oi"
                            elif "投信" in ident:
                                target_key = "tx_trust_oi"
                            elif "自營商" in ident:
                                target_key = "tx_dealer_oi"

                            if target_key:
                                oi_val = None
                                for col_name in r.index:
                                    if "多空淨額" in col_name and (
                                        "口數" in col_name or "未平倉" in col_name
                                    ):
                                        try:
                                            raw_str = (
                                                str(r[col_name])
                                                .replace(",", "")
                                                .replace(" ", "")
                                                .replace("--", "0")
                                            )
                                            oi_val = float(raw_str)
                                            break
                                        except Exception:
                                            pass

                                if oi_val is None:
                                    try:
                                        raw_val = (
                                            str(r.iloc[-2])
                                            .replace(",", "")
                                            .replace(" ", "")
                                            .replace("--", "0")
                                        )
                                        oi_val = float(raw_val)
                                    except Exception:
                                        pass

                                if oi_val is not None:
                                    res[target_key] = oi_val

                        if "tx_foreign_oi" in res:
                            return (
                                pd.DataFrame([res]).set_index("date"),
                                True,
                                "正常取得",
                            )
        except Exception:
            pass

        return pd.DataFrame(), False, f"查無資料或休市 ({date_str})"

    def fetch_taifex_oi_with_fallback(
        self, start_date: datetime.date, max_lookback_days: int = 10
    ) -> Tuple[pd.DataFrame, datetime.date, str]:
        # 優先檢查本地 Parquet 快取，已存在快取的日期絕不重複連網向期交所抓取
        disk_df = self._read_parquet_once(self.taifex_parquet_path)

        now_dt = get_tw_now()
        curr = start_date
        while (start_date - curr).days <= max_lookback_days:
            if curr.weekday() < 5 and curr not in TW_HOLIDAYS_MAP:
                if curr > now_dt.date() or (curr == now_dt.date() and now_dt.time() < datetime.time(15, 0)):
                    curr -= datetime.timedelta(days=1)
                    continue

                curr_ts = pd.to_datetime(curr).normalize()
                if (
                    not disk_df.empty
                    and curr_ts in disk_df.index
                    and "tx_foreign_oi" in disk_df.columns
                    and pd.notna(disk_df.loc[curr_ts, "tx_foreign_oi"])
                ):
                    row_df = disk_df.loc[[curr_ts]].copy()
                    note = (
                        "自本地 Parquet 快取秒載"
                        if curr == start_date
                        else f"自本地 Parquet 快取秒載 ({curr.strftime('%Y-%m-%d')})"
                    )
                    return row_df, curr, note

                df, ok, msg = self.fetch_taifex_single_day(curr)
                if ok and not df.empty:
                    try:
                        df.index = pd.to_datetime(df.index).normalize()
                        merged = df.combine_first(disk_df) if not disk_df.empty else df
                        merged = merged[~merged.index.duplicated(keep="last")].sort_index()
                        self._save_and_cache_parquet(merged, self.taifex_parquet_path)
                    except Exception:
                        pass
                    note = (
                        "正常取得"
                        if curr == start_date
                        else f"原日前推至有效交易日 ({curr.strftime('%Y-%m-%d')})"
                    )
                    return df, curr, note
            curr -= datetime.timedelta(days=1)
        return pd.DataFrame(), start_date, "超過回溯天數，查無有效數據"

    # -------------------------------------------------------------------------
    # 批次取得真實三大法人籌碼（FinMind API 批次版 + 本地 Parquet 差集增量與橫向擴增快取）
    # -------------------------------------------------------------------------
    def fetch_finmind_chips_history(
        self,
        start_d: datetime.date,
        end_d: datetime.date,
        token: str = "",
        fetch_twse: bool = True,
        fetch_taifex: bool = True,
    ) -> Tuple[pd.DataFrame, pd.DataFrame]:
        api_token = token
        if not api_token:
            api_token = safe_get_secret("FINMIND_TOKEN", "")

        url = "https://api.finmindtrade.com/api/v4/data"
        fm_headers = {
            "User-Agent": self.headers["User-Agent"],
            "Accept": "application/json",
        }

        # 1. 抓取現貨三大法人買賣超 (橫向擴增：外資、投信、自營商；每 180 日分段避免逾時)
        twse_df = pd.DataFrame()
        if fetch_twse:
            twse_parts = []
            cur_s = start_d
            while cur_s <= end_d:
                cur_e = min(cur_s + datetime.timedelta(days=180), end_d)
                try:
                    params = {
                        "dataset": "TaiwanStockTotalInstitutionalInvestors",
                        "start_date": cur_s.strftime("%Y-%m-%d"),
                        "end_date": cur_e.strftime("%Y-%m-%d"),
                    }
                    if api_token:
                        params["token"] = api_token
                    resp = requests.get(url, params=params, headers=fm_headers, timeout=25)
                    if resp.status_code == 200:
                        data = resp.json().get("data", [])
                        if data:
                            raw_df = pd.DataFrame(data)
                            name_col = next(
                                (c for c in ["name", "institutional_investors", "identity"] if c in raw_df.columns),
                                None,
                            )
                            buy_c = next((c for c in raw_df.columns if "buy" in str(c).lower()), None)
                            sell_c = next((c for c in raw_df.columns if "sell" in str(c).lower()), None)

                            if name_col and buy_c and sell_c:
                                raw_df["date"] = pd.to_datetime(raw_df["date"]).dt.normalize()
                                b_val = pd.to_numeric(raw_df[buy_c], errors="coerce").fillna(0.0)
                                s_val = pd.to_numeric(raw_df[sell_c], errors="coerce").fillna(0.0)
                                raw_df["net_yi"] = (b_val - s_val) / 100_000_000.0

                                def map_twse_role(val: str) -> Optional[str]:
                                    v = str(val).strip()
                                    v_low = v.lower()
                                    if "外資" in v or "foreign" in v_low:
                                        if v == "外資自營商" or v.startswith("外資自營") or "dealer" in v_low:
                                            return None
                                        return "foreign_net"
                                    if "投信" in v or "trust" in v_low:
                                        return "trust_net"
                                    if "自營" in v or "dealer" in v_low:
                                        return "dealer_net"
                                    return None

                                raw_df["role"] = raw_df[name_col].apply(map_twse_role)
                                sub_df = raw_df.dropna(subset=["role"])
                                if not sub_df.empty:
                                    piv = sub_df.pivot_table(
                                        index="date", columns="role", values="net_yi", aggfunc="sum"
                                    )
                                    for req_c in ["foreign_net", "trust_net", "dealer_net"]:
                                        if req_c not in piv.columns:
                                            piv[req_c] = np.nan
                                    twse_parts.append(piv[["foreign_net", "trust_net", "dealer_net"]])
                    elif resp.status_code in (400, 402, 429):
                        break
                except Exception:
                    break
                cur_s = cur_e + datetime.timedelta(days=1)

            if twse_parts:
                twse_df = pd.concat(twse_parts).sort_index()
                twse_df = twse_df[~twse_df.index.duplicated(keep="last")]

        # 2. 抓取臺指期三大法人留倉淨額 (橫向擴增：外資、投信、自營商未平倉口數)
        taifex_df = pd.DataFrame()
        if fetch_taifex:
            taifex_parts = []
            cur_s = start_d
            while cur_s <= end_d:
                cur_e = min(cur_s + datetime.timedelta(days=180), end_d)
                try:
                    params = {
                        "dataset": "TaiwanFuturesInstitutionalInvestors",
                        "data_id": "TX",
                        "start_date": cur_s.strftime("%Y-%m-%d"),
                        "end_date": cur_e.strftime("%Y-%m-%d"),
                    }
                    if api_token:
                        params["token"] = api_token
                    resp = requests.get(url, params=params, headers=fm_headers, timeout=25)
                    if resp.status_code == 200:
                        data = resp.json().get("data", [])
                        if data:
                            raw_df = pd.DataFrame(data)
                            name_col = next(
                                (c for c in ["institutional_investors", "name", "identity", "身份", "身分"] if c in raw_df.columns),
                                None,
                            )
                            if name_col:
                                raw_df["date"] = pd.to_datetime(raw_df["date"]).dt.normalize()
                                long_col = None
                                short_col = None
                                net_oi_col = None

                                for c in raw_df.columns:
                                    c_str = str(c).lower()
                                    if "amount" in c_str or "金額" in c_str:
                                        continue
                                    if any(k in c_str for k in ["net_open_interest", "oi_net", "多空淨額口數", "未平倉淨額"]):
                                        net_oi_col = c
                                    elif any(k in c_str for k in ["long_open_interest", "open_interest_buy", "buy_open_interest", "多方未平倉"]):
                                        long_col = c
                                    elif any(k in c_str for k in ["short_open_interest", "open_interest_sell", "sell_open_interest", "空方未平倉"]):
                                        short_col = c

                                if net_oi_col:
                                    raw_df["oi_val"] = pd.to_numeric(raw_df[net_oi_col], errors="coerce").fillna(0.0)
                                elif long_col and short_col:
                                    l_oi = pd.to_numeric(raw_df[long_col], errors="coerce").fillna(0.0)
                                    s_oi = pd.to_numeric(raw_df[short_col], errors="coerce").fillna(0.0)
                                    raw_df["oi_val"] = l_oi - s_oi
                                else:
                                    raw_df["oi_val"] = 0.0

                                def map_taifex_role(val: str) -> Optional[str]:
                                    v = str(val).strip()
                                    v_low = v.lower()
                                    if "外資" in v or "foreign" in v_low:
                                        return "tx_foreign_oi"
                                    if "投信" in v or "trust" in v_low:
                                        return "tx_trust_oi"
                                    if "自營" in v or "dealer" in v_low:
                                        return "tx_dealer_oi"
                                    return None

                                raw_df["role"] = raw_df[name_col].apply(map_taifex_role)
                                sub_fut = raw_df.dropna(subset=["role"])
                                if not sub_fut.empty:
                                    piv_fut = sub_fut.pivot_table(
                                        index="date", columns="role", values="oi_val", aggfunc="sum"
                                    )
                                    for req_c in ["tx_foreign_oi", "tx_trust_oi", "tx_dealer_oi"]:
                                        if req_c not in piv_fut.columns:
                                            piv_fut[req_c] = np.nan
                                    taifex_parts.append(piv_fut[["tx_foreign_oi", "tx_trust_oi", "tx_dealer_oi"]])
                    elif resp.status_code in (400, 402, 429):
                        break
                except Exception:
                    break
                cur_s = cur_e + datetime.timedelta(days=1)

            if taifex_parts:
                taifex_df = pd.concat(taifex_parts).sort_index()
                taifex_df = taifex_df[~taifex_df.index.duplicated(keep="last")]

        return twse_df, taifex_df

    def fetch_twse_historical_range_parquet(
        self, start_d: datetime.date, end_d: datetime.date, target_trading_dates: Optional[List[pd.Timestamp]] = None
    ) -> pd.DataFrame:
        disk_df = self._read_parquet_once(self.twse_parquet_path)

        required_cols = {"foreign_net", "trust_net", "dealer_net"}
        if not disk_df.empty:
            for _c in required_cols:
                if _c not in disk_df.columns:
                    disk_df[_c] = np.nan
            valid_cached_df = disk_df.dropna(subset=["foreign_net"])
            existing_dates = set(valid_cached_df.index.date)
            latest_cached_date = valid_cached_df.index.max().date() if not valid_cached_df.empty else None
        else:
            existing_dates = set()
            latest_cached_date = None

        inc_start_d = (
            max(start_d, latest_cached_date + datetime.timedelta(days=1))
            if latest_cached_date is not None
            else start_d
        )

        if inc_start_d > end_d:
            dates_to_fetch = []
        elif target_trading_dates is not None and len(target_trading_dates) > 0:
            target_dates_clean = sorted([pd.to_datetime(d).date() for d in target_trading_dates])
            dates_to_fetch = [d for d in target_dates_clean if d not in existing_dates and inc_start_d <= d <= end_d]
        else:
            dates_to_fetch = []
            curr = inc_start_d
            while curr <= end_d:
                if curr.weekday() < 5 and curr not in TW_HOLIDAYS_MAP:
                    if curr not in existing_dates:
                        dates_to_fetch.append(curr)
                curr += datetime.timedelta(days=1)

        # 排除未來交易日、當日盤後尚未公告之日期（證交所 BFI82U 約每日 15:15 後公告）及已確認之歷史休市日
        now_dt = get_tw_now()
        known_nt_twse = self._load_known_non_trading_dates("twse")
        dates_to_fetch = [
            d for d in dates_to_fetch
            if not (d > now_dt.date() or (d == now_dt.date() and now_dt.time() < datetime.time(15, 15)))
            and d not in known_nt_twse
        ]
        initial_cached_cnt = len(existing_dates)
        initial_missing_cnt = len(dates_to_fetch)

        if len(dates_to_fetch) == 0 and not disk_df.empty:
            self._record_cache_audit("twse_chip", "證交所三大法人現貨", initial_cached_cnt, 0, 0, "全部命中本地 Parquet")
            return disk_df[(disk_df.index.date >= start_d) & (disk_df.index.date <= end_d)].copy()

        # 第一軌道：僅針對「聚類後缺失天數 > 3 日的精簡區間」以 FinMind 批次補齊（絕不跨越已快取區間從頭下載）
        if len(dates_to_fetch) > 3:
            fm_clusters = self._group_dates_into_ranges(dates_to_fetch, max_gap_days=14, max_span_days=180)
            fm_parts = []
            for c_s, c_e in fm_clusters:
                in_cluster = [d for d in dates_to_fetch if c_s <= d <= c_e]
                if len(in_cluster) <= 3:
                    continue
                api_twse, _ = self.fetch_finmind_chips_history(
                    c_s, c_e, fetch_twse=True, fetch_taifex=False
                )
                if not api_twse.empty:
                    fm_parts.append(api_twse)
            if fm_parts:
                api_twse_all = pd.concat(fm_parts)
                api_twse_all.index = pd.to_datetime(api_twse_all.index).normalize()
                api_twse_all = api_twse_all[~api_twse_all.index.duplicated(keep="last")].sort_index()
                disk_df = api_twse_all.combine_first(disk_df) if not disk_df.empty else api_twse_all
                disk_df = disk_df[~disk_df.index.duplicated(keep="last")].sort_index()
                try:
                    self._save_and_cache_parquet(disk_df, self.twse_parquet_path)
                except Exception:
                    pass
                existing_dates = set(disk_df.dropna(subset=["foreign_net"]).index.date) if "foreign_net" in disk_df.columns else set()
                dates_to_fetch = [d for d in dates_to_fetch if d not in existing_dates]

        if len(dates_to_fetch) == 0 and not disk_df.empty:
            fetched_cnt = max(0, len(existing_dates) - initial_cached_cnt)
            self._record_cache_audit("twse_chip", "證交所三大法人現貨", initial_cached_cnt, initial_missing_cnt, fetched_cnt, "FinMind 增量補齊完成")
            return disk_df[(disk_df.index.date >= start_d) & (disk_df.index.date <= end_d)].copy()

        # 第二軌道（主力官方來源）：改用單執行緒 Keep-Alive Session 溫和補齊證交所 BFI82U
        # （避免多執行緒併發觸發證交所 WAF 封鎖 IP），每 10 筆自動斷點存檔；若連續 8 次連線被拒/維護即自動熔斷提示
        twse_dates = sorted(dates_to_fetch, reverse=True)
        total_fetch = len(twse_dates)
        progress_text = st.empty()
        progress_bar = st.empty()

        twse_session = requests.Session()
        twse_session.headers.update({
            "User-Agent": self.headers["User-Agent"],
            "Accept": "application/json, text/javascript, */*; q=0.01",
            "Accept-Language": "zh-TW,zh;q=0.9,en-US;q=0.8,en;q=0.7",
            "Referer": "https://www.twse.com.tw/zh/trading/foreign/bfi82u.html",
            "X-Requested-With": "XMLHttpRequest",
        })

        batch_records = []
        confirmed_holidays = []
        consecutive_net_errors = 0
        last_err_msg = ""
        aborted_by_block = False

        try:
            for idx, target_date in enumerate(twse_dates, 1):
                if total_fetch > 1:
                    progress_text.caption(
                        f"⏳ 正在自證交所 BFI82U 溫和補齊三大法人現貨買賣超 ({idx}/{total_fetch} 營業日: {target_date.strftime('%Y%m%d')}，每 10 筆自動存檔)..."
                    )
                    progress_bar.progress(idx / total_fetch)

                day_df, ok, err_msg = self.fetch_twse_single_day(target_date, session=twse_session)
                if ok and not day_df.empty:
                    batch_records.append(day_df)
                    consecutive_net_errors = 0
                else:
                    last_err_msg = err_msg
                    # 僅針對限流/拒絕連線/維護/異常累計熔斷計數，正常休市不計入並記錄避免日後重查
                    if any(k in err_msg for k in ["HTTP 403", "HTTP 429", "頻繁", "維護", "異常", "逾時"]):
                        consecutive_net_errors += 1
                    elif "查無資料或休市" in err_msg:
                        confirmed_holidays.append(target_date)
                    if consecutive_net_errors >= 8:
                        aborted_by_block = True
                        break

                if len(batch_records) >= 10:
                    appended = pd.concat(batch_records)
                    disk_df = appended.combine_first(disk_df) if not disk_df.empty else appended
                    disk_df = disk_df[~disk_df.index.duplicated(keep="last")].sort_index()
                    try:
                        self._save_and_cache_parquet(disk_df, self.twse_parquet_path)
                    except Exception:
                        pass
                    batch_records = []

                time.sleep(0.65 if total_fetch > 5 else 0.20)

            if batch_records:
                appended = pd.concat(batch_records)
                disk_df = appended.combine_first(disk_df) if not disk_df.empty else appended
                disk_df = disk_df[~disk_df.index.duplicated(keep="last")].sort_index()
                try:
                    self._save_and_cache_parquet(disk_df, self.twse_parquet_path)
                except Exception:
                    pass
        finally:
            progress_text.empty()
            progress_bar.empty()
            twse_session.close()

        if confirmed_holidays:
            self._record_known_non_trading_dates("twse", confirmed_holidays)

        final_valid_cnt = (
            len(set(disk_df.dropna(subset=["foreign_net"]).index.date))
            if (not disk_df.empty and "foreign_net" in disk_df.columns)
            else 0
        )
        self._record_cache_audit(
            "twse_chip",
            "證交所三大法人現貨",
            initial_cached_cnt,
            initial_missing_cnt,
            max(0, final_valid_cnt - initial_cached_cnt),
        )

        if aborted_by_block:
            st.warning(
                f"⚠️ 證交所 BFI82U 連續連線受阻（最後訊息：`{last_err_msg}`），已先保存已成功下載之快取進度；"
                "請稍候數分鐘避開證交所限流或週末維護時段後，再次點選「🚀 擷取當日數據」即可從斷點續傳補齊（已存檔日期不會重抓）。"
            )

        return (
            disk_df[(disk_df.index.date >= start_d) & (disk_df.index.date <= end_d)].copy()
            if not disk_df.empty
            else pd.DataFrame()
        )

    def fetch_sbl_single_day(
        self, target_date: datetime.date, session: Optional[requests.Session] = None
    ) -> Tuple[pd.DataFrame, bool, str]:
        """擷取證交所 TWT93U 單日整體市場借券賣出當日餘額（轉換為張數 = 股數 / 1000）"""
        date_str = target_date.strftime("%Y%m%d")
        urls = [
            f"https://www.twse.com.tw/rwd/zh/marginTrading/TWT93U?response=json&date={date_str}",
            f"https://www.twse.com.tw/exchangeReport/TWT93U?response=json&date={date_str}",
        ]
        http_client = session if session is not None else requests
        for url in urls:
            for attempt in range(3):
                try:
                    resp = http_client.get(url, headers=self.headers, timeout=12)
                    if resp.status_code == 429:
                        time.sleep(2.5 * (attempt + 1))
                        continue
                    if resp.status_code != 200:
                        break
                    data = resp.json()
                    stat_msg = str(data.get("stat", ""))
                    if any(k in stat_msg for k in ["頻繁", "稍候再試", "過於頻繁"]):
                        time.sleep(2.5 * (attempt + 1))
                        continue
                    if (
                        stat_msg != "OK"
                        or "data" not in data
                        or len(data["data"]) == 0
                    ):
                        break

                    rows = data["data"]
                    fields = data.get("fields", [])

                    # 定位「借券賣出－當日餘額」欄位索引（TWT93U 標準第 12 欄；亦依欄位名稱動態比對）
                    bal_col_idx = 12
                    if fields:
                        bal_candidates = [
                            i for i, fld in enumerate(fields)
                            if ("餘額" in str(fld)) and ("前日" not in str(fld))
                        ]
                        if len(bal_candidates) >= 2:
                            bal_col_idx = bal_candidates[-1]
                        elif len(bal_candidates) == 1 and bal_candidates[0] >= 8:
                            bal_col_idx = bal_candidates[0]

                    total_shares = None
                    for row in reversed(rows):
                        if len(row) > bal_col_idx and "合計" in str(row[0]):
                            raw_str = str(row[bal_col_idx]).replace(",", "").strip()
                            if raw_str not in ("", "-", "--"):
                                total_shares = float(raw_str)
                                break

                    if total_shares is None:
                        acc_shares = 0.0
                        valid_cnt = 0
                        for row in rows:
                            if len(row) > bal_col_idx and "合計" not in str(row[0]):
                                raw_str = str(row[bal_col_idx]).replace(",", "").strip()
                                try:
                                    acc_shares += float(raw_str)
                                    valid_cnt += 1
                                except Exception:
                                    pass
                        if valid_cnt > 0:
                            total_shares = acc_shares

                    if total_shares is not None:
                        total_lots = total_shares / 1000.0
                        df = pd.DataFrame(
                            [{"date": pd.to_datetime(target_date).normalize(), "sbl_balance": total_lots}]
                        ).set_index("date")
                        return df, True, "正常取得"
                    break
                except Exception:
                    time.sleep(1.0 * (attempt + 1))
                    continue

        return pd.DataFrame(), False, f"查無借券賣出餘額資料或休市 ({date_str})"

    def fetch_sbl_with_fallback(
        self, start_date: datetime.date, max_lookback_days: int = 10
    ) -> Tuple[pd.DataFrame, datetime.date, str]:
        curr = start_date
        while (start_date - curr).days <= max_lookback_days:
            if curr.weekday() < 5 and curr not in TW_HOLIDAYS_MAP:
                df, ok, msg = self.fetch_sbl_single_day(curr)
                if ok and not df.empty:
                    note = (
                        "正常取得"
                        if curr == start_date
                        else f"原日前推至有效交易日 ({curr.strftime('%Y-%m-%d')})"
                    )
                    return df, curr, note
            curr -= datetime.timedelta(days=1)
        return pd.DataFrame(), start_date, "超過回溯天數，查無有效借券數據"

    def fetch_sbl_historical_range_parquet(
        self, start_d: datetime.date, end_d: datetime.date, target_trading_dates: Optional[List[pd.Timestamp]] = None
    ) -> pd.DataFrame:
        """
        完整擷取整體市場借券賣出餘額 (張) 並永久增量快取至 twse_sbl_360d.parquet：
        1. 第一軌道（快速探測）：若具備 FinMind 付費 Sponsor/Backer 權限，以單日全市場查詢補齊；
           若為免費帳號（回傳 HTTP 400/402 權限不足），立刻熔斷停止無效請求，不浪費時間。
        2. 第二軌道（證交所官方 TWT93U 全量補齊 + 斷點續傳）：
           移除原本僅抓最新 3 日之限制，透過 HTTP Keep-Alive Session 逐日補齊所有缺失交易日
           （並額外往前多補 7 個交易日供期初計算 T-1 減 T-6 過往 5 日變動量），每 20 筆即時寫入 Parquet 檔，
           確保首次建檔穩定可靠、日後每日更新僅需 < 1 秒。
        """
        disk_df = self._read_parquet_once(self.sbl_parquet_path)

        has_col = (not disk_df.empty) and ("sbl_balance" in disk_df.columns)
        if has_col:
            valid_cached_df = disk_df.dropna(subset=["sbl_balance"])
            existing_dates = set(valid_cached_df.index.date)
            latest_cached_date = valid_cached_df.index.max().date() if not valid_cached_df.empty else None
        else:
            existing_dates = set()
            latest_cached_date = None

        if latest_cached_date is not None:
            inc_start_d = max(start_d, latest_cached_date + datetime.timedelta(days=1))
            lead_start = start_d
            if inc_start_d > end_d:
                dates_to_fetch = []
            elif target_trading_dates is not None and len(target_trading_dates) > 0:
                target_dates_clean = sorted([pd.to_datetime(d).date() for d in target_trading_dates])
                dates_to_fetch = [d for d in target_dates_clean if inc_start_d <= d <= end_d and d not in existing_dates]
            else:
                dates_to_fetch = []
                curr = inc_start_d
                while curr <= end_d:
                    if curr.weekday() < 5 and curr not in TW_HOLIDAYS_MAP and curr not in existing_dates:
                        dates_to_fetch.append(curr)
                    curr += datetime.timedelta(days=1)
        elif target_trading_dates is not None and len(target_trading_dates) > 0:
            target_dates_clean = sorted([pd.to_datetime(d).date() for d in target_trading_dates])
            extra_lead_dates = []
            lead_curr = target_dates_clean[0] - datetime.timedelta(days=1)
            while len(extra_lead_dates) < 7 and (target_dates_clean[0] - lead_curr).days <= 25:
                if lead_curr.weekday() < 5 and lead_curr not in TW_HOLIDAYS_MAP:
                    extra_lead_dates.append(lead_curr)
                lead_curr -= datetime.timedelta(days=1)
            all_needed = sorted(set(extra_lead_dates + target_dates_clean))
            dates_to_fetch = [d for d in all_needed if d not in existing_dates and d <= end_d]
            lead_start = all_needed[0]
        else:
            all_expected = []
            curr = start_d
            while curr <= end_d:
                if curr.weekday() < 5 and curr not in TW_HOLIDAYS_MAP:
                    all_expected.append(curr)
                curr += datetime.timedelta(days=1)
            dates_to_fetch = [d for d in all_expected if d not in existing_dates]
            lead_start = start_d

        # 排除未來交易日、當日尚未盤後公告之日期（證交所 TWT93U 每日約 21:00 後公告）及已確認之歷史休市日
        now_dt = get_tw_now()
        known_nt_sbl = self._load_known_non_trading_dates("sbl")
        dates_to_fetch = [
            d for d in dates_to_fetch
            if not (d > now_dt.date() or (d == now_dt.date() and now_dt.time() < datetime.time(21, 0)))
            and d not in known_nt_sbl
        ]

        effective_start = min(start_d, lead_start)
        initial_cached_cnt = len(existing_dates)
        initial_missing_cnt = len(dates_to_fetch)

        if len(dates_to_fetch) == 0 and has_col:
            self._record_cache_audit("twse_sbl", "證交所借券賣出餘額", initial_cached_cnt, 0, 0, "全部命中本地 Parquet")
            return disk_df[(disk_df.index.date >= effective_start) & (disk_df.index.date <= end_d)].copy()

        # =====================================================================
        # 第一軌道：FinMind TaiwanDailyShortSaleBalances 單日全市場權限探測（免費帳號自動熔斷）
        # =====================================================================
        api_token = safe_get_secret("FINMIND_TOKEN", "")
        progress_text = st.empty()
        progress_bar = st.empty()
        if api_token and len(dates_to_fetch) > 3:
            try:
                fm_url = "https://api.finmindtrade.com/api/v4/data"
                fm_session = requests.Session()
                probe_date = sorted(dates_to_fetch)[-1]
                probe_params = {
                    "dataset": "TaiwanDailyShortSaleBalances",
                    "start_date": probe_date.strftime("%Y-%m-%d"),
                    "token": api_token,
                }
                r_probe = fm_session.get(fm_url, params=probe_params, headers=self.headers, timeout=12)
                fm_allowed = False
                if r_probe.status_code == 200:
                    probe_json = r_probe.json()
                    probe_rows = probe_json.get("data", [])
                    if probe_rows:
                        fm_allowed = True
                        tmp_p = pd.DataFrame(probe_rows)
                        if "date" in tmp_p.columns and "SBLShortSalesCurrentDayBalance" in tmp_p.columns:
                            tmp_p["date"] = pd.to_datetime(tmp_p["date"]).dt.normalize()
                            tmp_p["sbl_bal"] = pd.to_numeric(
                                tmp_p["SBLShortSalesCurrentDayBalance"], errors="coerce"
                            ).fillna(0.0)
                            p_df = (tmp_p.groupby("date")["sbl_bal"].sum() / 1000.0).to_frame("sbl_balance")
                            disk_df = p_df.combine_first(disk_df) if not disk_df.empty else p_df
                            disk_df = disk_df[~disk_df.index.duplicated(keep="last")].sort_index()
                            existing_dates = set(disk_df.index.date)
                            dates_to_fetch = [d for d in dates_to_fetch if d not in existing_dates]

                if fm_allowed and len(dates_to_fetch) > 0:
                    fm_records = []
                    total_fm = len(dates_to_fetch)
                    for idx, target_date in enumerate(reversed(sorted(dates_to_fetch))):
                        progress_text.caption(
                            f"⏳ 正在自 FinMind 補齊整體借券賣出餘額 ({idx + 1}/{total_fm}: {target_date})..."
                        )
                        progress_bar.progress((idx + 1) / total_fm)
                        params = {
                            "dataset": "TaiwanDailyShortSaleBalances",
                            "start_date": target_date.strftime("%Y-%m-%d"),
                            "token": api_token,
                        }
                        r_fm = fm_session.get(fm_url, params=params, headers=self.headers, timeout=12)
                        if r_fm.status_code in (400, 402):
                            break
                        if r_fm.status_code == 200:
                            rows_fm = r_fm.json().get("data", [])
                            if rows_fm:
                                tmp_fm = pd.DataFrame(rows_fm)
                                if "date" in tmp_fm.columns and "SBLShortSalesCurrentDayBalance" in tmp_fm.columns:
                                    tmp_fm["date"] = pd.to_datetime(tmp_fm["date"]).dt.normalize()
                                    tmp_fm["sbl_bal"] = pd.to_numeric(
                                        tmp_fm["SBLShortSalesCurrentDayBalance"], errors="coerce"
                                    ).fillna(0.0)
                                    daily_sum = tmp_fm.groupby("date")["sbl_bal"].sum() / 1000.0
                                    fm_records.append(daily_sum.to_frame("sbl_balance"))
                        if len(fm_records) >= 20:
                            appended_fm = pd.concat(fm_records)
                            disk_df = appended_fm.combine_first(disk_df) if not disk_df.empty else appended_fm
                            disk_df = disk_df[~disk_df.index.duplicated(keep="last")].sort_index()
                            try:
                                self._save_and_cache_parquet(disk_df, self.sbl_parquet_path)
                            except Exception:
                                pass
                            fm_records = []

                    if fm_records:
                        appended_fm = pd.concat(fm_records)
                        disk_df = appended_fm.combine_first(disk_df) if not disk_df.empty else appended_fm
                        disk_df = disk_df[~disk_df.index.duplicated(keep="last")].sort_index()
                        try:
                            self._save_and_cache_parquet(disk_df, self.sbl_parquet_path)
                        except Exception:
                            pass

                    existing_dates = set(disk_df.index.date) if not disk_df.empty else set()
                    dates_to_fetch = [d for d in dates_to_fetch if d not in existing_dates]
            except Exception:
                pass
            finally:
                progress_text.empty()
                progress_bar.empty()

        # =====================================================================
        # 第二軌道（主力官方來源）：證交所 TWT93U 3 執行緒併發加速補齊 + 每 20 筆斷點存檔
        # =====================================================================
        if len(dates_to_fetch) > 0:
            twse_dates = sorted(dates_to_fetch, reverse=True)
            total_twse = len(twse_dates)
            max_workers = 3 if total_twse > 3 else 1

            def _fetch_sbl_worker(t_date: datetime.date):
                worker_session = requests.Session()
                worker_session.headers.update({
                    "User-Agent": self.headers["User-Agent"],
                    "Accept": "application/json, text/javascript, */*; q=0.01",
                    "Accept-Language": "zh-TW,zh;q=0.9,en-US;q=0.8,en;q=0.7",
                    "Referer": "https://www.twse.com.tw/zh/trading/margin/twt93u.html",
                })
                try:
                    res_df, ok_flag, _ = self.fetch_sbl_single_day(t_date, session=worker_session)
                    time.sleep(0.22 if total_twse > 5 else 0.10)
                    return t_date, res_df, ok_flag
                finally:
                    worker_session.close()

            batch_records = []
            completed_cnt = 0
            try:
                if max_workers == 1:
                    for target_date in twse_dates:
                        _, day_df, ok = _fetch_sbl_worker(target_date)
                        completed_cnt += 1
                        if total_twse > 1:
                            progress_text.caption(
                                f"⏳ 正在自證交所 TWT93U 補齊整體借券賣出餘額 ({completed_cnt}/{total_twse} 營業日: {target_date.strftime('%Y%m%d')})..."
                            )
                            progress_bar.progress(completed_cnt / total_twse)
                        if ok and not day_df.empty:
                            batch_records.append(day_df)
                else:
                    with ThreadPoolExecutor(max_workers=max_workers) as executor:
                        future_map = {
                            executor.submit(_fetch_sbl_worker, d): d
                            for d in twse_dates
                        }
                        for fut in as_completed(future_map):
                            completed_cnt += 1
                            t_date = future_map[fut]
                            try:
                                _, day_df, ok = fut.result()
                                if ok and not day_df.empty:
                                    batch_records.append(day_df)
                            except Exception:
                                pass

                            progress_text.caption(
                                f"⚡ 正在自證交所 TWT93U 3 執行緒併發補齊借券賣出餘額 ({completed_cnt}/{total_twse} 營業日，最新完成: {t_date.strftime('%Y%m%d')}，每 20 筆自動存檔)..."
                            )
                            progress_bar.progress(completed_cnt / total_twse)

                            # 每滿 20 筆立即寫入磁碟 Parquet，確保斷點續傳不遺失進度
                            if len(batch_records) >= 20:
                                appended = pd.concat(batch_records)
                                disk_df = appended.combine_first(disk_df) if not disk_df.empty else appended
                                disk_df = disk_df[~disk_df.index.duplicated(keep="last")].sort_index()
                                try:
                                    self._save_and_cache_parquet(disk_df, self.sbl_parquet_path)
                                except Exception:
                                    pass
                                batch_records = []

                if batch_records:
                    appended = pd.concat(batch_records)
                    disk_df = appended.combine_first(disk_df) if not disk_df.empty else appended
                    disk_df = disk_df[~disk_df.index.duplicated(keep="last")].sort_index()
                    try:
                        self._save_and_cache_parquet(disk_df, self.sbl_parquet_path)
                    except Exception:
                        pass
            finally:
                progress_text.empty()
                progress_bar.empty()

        final_sbl_dates = set(disk_df.index.date) if (not disk_df.empty and "sbl_balance" in disk_df.columns) else set()
        still_empty_sbl = [d for d in dates_to_fetch if d not in final_sbl_dates]
        if still_empty_sbl:
            self._record_known_non_trading_dates("sbl", still_empty_sbl)
        self._record_cache_audit(
            "twse_sbl",
            "證交所借券賣出餘額",
            initial_cached_cnt,
            initial_missing_cnt,
            max(0, len(final_sbl_dates) - initial_cached_cnt),
        )

        return (
            disk_df[(disk_df.index.date >= effective_start) & (disk_df.index.date <= end_d)].copy()
            if not disk_df.empty
            else pd.DataFrame()
        )

    def _fetch_taifex_oi_batch_chunk(
        self, chunk_s: datetime.date, chunk_e: datetime.date, session: requests.Session
    ) -> pd.DataFrame:
        """透過期交所官方 futContractsDateDown 端點批次下載指定區間 (最多 28 日) 之臺指期三大法人未平倉淨額"""
        csv_url = "https://www.taifex.com.tw/cht/3/futContractsDateDown"
        payload = {
            "queryStartDate": chunk_s.strftime("%Y/%m/%d"),
            "queryEndDate": chunk_e.strftime("%Y/%m/%d"),
            "commodityId": "TXF",
        }
        try:
            resp = session.post(csv_url, data=payload, timeout=15)
            resp.encoding = "big5"
            content = resp.text.strip()
            if (
                resp.status_code != 200
                or not content
                or "查無資料" in content
                or "<html" in content.lower()
                or "<!doctype" in content.lower()
            ):
                return pd.DataFrame()

            df = pd.read_csv(io.StringIO(content), index_col=False, on_bad_lines="skip")
            df.columns = [
                str(c).strip().replace(" ", "").replace("﻿", "")
                for c in df.columns
            ]

            date_cols = [c for c in df.columns if "日期" in c]
            name_cols = [c for c in df.columns if "商品名稱" in c]
            id_cols = [c for c in df.columns if "身份" in c or "身分" in c]
            if not (date_cols and name_cols and id_cols):
                return pd.DataFrame()

            sub_df = df[
                df[name_cols[0]]
                .astype(str)
                .str.contains("TX|臺股期貨|臺指期", regex=True, na=False)
            ].copy()
            if sub_df.empty:
                return pd.DataFrame()

            # 定位「未平倉餘額 - 多空淨額口數」欄位（優先匹配同時含多空淨額與口數/未平倉之最末欄，即未平倉段）
            oi_col = None
            oi_candidates = [
                c for c in sub_df.columns
                if "多空淨額" in c and ("口數" in c or "未平倉" in c) and "契約金額" not in c and "金額" not in c
            ]
            if oi_candidates:
                oi_col = oi_candidates[-1]

            grouped_records = {}
            for _, r in sub_df.iterrows():
                dt_val = pd.to_datetime(
                    str(r[date_cols[0]]).strip().replace("/", "-"), errors="coerce"
                )
                if pd.isna(dt_val):
                    continue
                dt_norm = dt_val.normalize()

                ident = str(r[id_cols[0]]).strip()
                target_key = None
                if "外資" in ident:
                    target_key = "tx_foreign_oi"
                elif "投信" in ident:
                    target_key = "tx_trust_oi"
                elif "自營商" in ident:
                    target_key = "tx_dealer_oi"
                if not target_key:
                    continue

                oi_val = None
                if oi_col is not None:
                    try:
                        raw_str = (
                            str(r[oi_col])
                            .replace(",", "")
                            .replace(" ", "")
                            .replace("--", "0")
                        )
                        oi_val = float(raw_str)
                    except Exception:
                        oi_val = None

                if oi_val is None:
                    try:
                        raw_val = (
                            str(r.iloc[-2])
                            .replace(",", "")
                            .replace(" ", "")
                            .replace("--", "0")
                        )
                        oi_val = float(raw_val)
                    except Exception:
                        oi_val = None

                if oi_val is not None:
                    if dt_norm not in grouped_records:
                        grouped_records[dt_norm] = {
                            "date": dt_norm,
                            "tx_foreign_oi": np.nan,
                            "tx_trust_oi": np.nan,
                            "tx_dealer_oi": np.nan,
                        }
                    grouped_records[dt_norm][target_key] = oi_val

            if not grouped_records:
                return pd.DataFrame()

            out_df = pd.DataFrame(list(grouped_records.values())).set_index("date").sort_index()
            return out_df[["tx_foreign_oi", "tx_trust_oi", "tx_dealer_oi"]]
        except Exception:
            return pd.DataFrame()

    def fetch_taifex_historical_range_parquet(
        self, start_d: datetime.date, end_d: datetime.date, target_trading_dates: Optional[List[pd.Timestamp]] = None
    ) -> pd.DataFrame:
        disk_df = self._read_parquet_once(self.taifex_parquet_path)

        # 檢查橫向擴增欄位與縱向交易日差集（舊資料由 Cache 取得，僅補快取最新日之後）
        required_cols = {"tx_foreign_oi", "tx_trust_oi", "tx_dealer_oi"}
        if not disk_df.empty:
            for _c in required_cols:
                if _c not in disk_df.columns:
                    disk_df[_c] = np.nan
            valid_cached_df = disk_df.dropna(subset=["tx_foreign_oi"])
            existing_dates = set(valid_cached_df.index.date)
            latest_cached_date = valid_cached_df.index.max().date() if not valid_cached_df.empty else None
        else:
            existing_dates = set()
            latest_cached_date = None
        has_all_cols = True

        inc_start_d = (
            max(start_d, latest_cached_date + datetime.timedelta(days=1))
            if latest_cached_date is not None
            else start_d
        )

        if inc_start_d > end_d:
            missing_dates = []
        elif target_trading_dates is not None and len(target_trading_dates) > 0:
            target_dates_clean = sorted([pd.to_datetime(d).date() for d in target_trading_dates])
            missing_dates = [d for d in target_dates_clean if d not in existing_dates and inc_start_d <= d <= end_d]
        else:
            missing_dates = []
            curr = inc_start_d
            while curr <= end_d:
                if curr.weekday() < 5 and curr not in TW_HOLIDAYS_MAP:
                    if curr not in existing_dates:
                        missing_dates.append(curr)
                curr += datetime.timedelta(days=1)

        # 排除未來交易日、當日尚未盤後公告之日期（期交所三大法人未平倉約每日 15:00 後公告）及已確認之歷史休市日
        now_dt = get_tw_now()
        known_nt_taifex = self._load_known_non_trading_dates("taifex")
        missing_dates = [
            d for d in missing_dates
            if not (d > now_dt.date() or (d == now_dt.date() and now_dt.time() < datetime.time(15, 0)))
            and d not in known_nt_taifex
        ]
        initial_cached_cnt = len(existing_dates)
        initial_missing_cnt = len(missing_dates)

        if len(missing_dates) == 0 and not disk_df.empty:
            self._record_cache_audit("taifex_chip", "期交所三大法人未平倉", initial_cached_cnt, 0, 0, "全部命中本地 Parquet")
        elif len(missing_dates) > 0:
            # 第一軌道：僅針對缺失日期聚類後之精簡區間以 FinMind 批次補齊（缺失 > 3 日才呼叫，避免小缺口觸發整段重抓）
            if len(missing_dates) > 3 or not has_all_cols:
                fm_ranges = (
                    self._group_dates_into_ranges(missing_dates, max_gap_days=14, max_span_days=180)
                    if has_all_cols
                    else [(start_d, end_d)]
                )
                try:
                    fm_parts = []
                    for c_s, c_e in fm_ranges:
                        res = self.fetch_finmind_chips_history(c_s, c_e, fetch_twse=False, fetch_taifex=True)
                        if isinstance(res, tuple) and len(res) == 2:
                            _, api_taifex = res
                        elif isinstance(res, pd.DataFrame):
                            api_taifex = res
                        else:
                            api_taifex = pd.DataFrame()
                        if not api_taifex.empty:
                            fm_parts.append(api_taifex)

                    if fm_parts:
                        api_taifex_all = pd.concat(fm_parts)
                        api_taifex_all.index = pd.to_datetime(api_taifex_all.index).normalize()
                        api_taifex_all = api_taifex_all[~api_taifex_all.index.duplicated(keep="last")].sort_index()
                        disk_df = api_taifex_all.combine_first(disk_df) if not disk_df.empty else api_taifex_all
                        disk_df = disk_df[~disk_df.index.duplicated(keep="last")].sort_index()
                        try:
                            self._save_and_cache_parquet(disk_df, self.taifex_parquet_path)
                        except Exception:
                            pass
                except Exception as e:
                    st.warning(f"FinMind 擷取期指未平倉數據時發生異常，將改由期交所官方批次補齊: {e}")

            # 第二軌道（主力官方來源）：將仍缺失之日期聚類為 <= 28 日的精簡區間，僅對缺失區間呼叫期交所 futContractsDateDown
            still_existing = (
                set(disk_df.dropna(subset=["tx_foreign_oi"]).index.date)
                if (not disk_df.empty and "tx_foreign_oi" in disk_df.columns)
                else set()
            )
            still_missing = sorted([d for d in missing_dates if d not in still_existing])

            if len(still_missing) > 0:
                taifex_chunks = self._group_dates_into_ranges(still_missing, max_gap_days=7, max_span_days=28)
                taifex_session = requests.Session()
                taifex_session.headers.update({
                    "User-Agent": self.headers["User-Agent"],
                    "Accept": "text/html,application/xhtml+xml,application/xml;q=0.9,*/*;q=0.8",
                    "Accept-Language": "zh-TW,zh;q=0.9,en-US;q=0.8,en;q=0.7",
                    "Referer": "https://www.taifex.com.tw/cht/3/futContractsDate",
                    "Origin": "https://www.taifex.com.tw",
                })

                total_chunks = len(taifex_chunks)
                progress_text = st.empty()
                progress_bar = st.empty()

                try:
                    for curr_chunk_idx, (chunk_s, chunk_e) in enumerate(taifex_chunks, 1):
                        if total_chunks > 1:
                            progress_text.caption(
                                f"⏳ 正在自台灣期交所 (futContractsDateDown) 增量補齊三大法人未平倉淨額 "
                                f"({curr_chunk_idx}/{total_chunks} 批次: {chunk_s.strftime('%Y/%m/%d')} ~ {chunk_e.strftime('%Y/%m/%d')})..."
                            )
                            progress_bar.progress(min(curr_chunk_idx / total_chunks, 1.0))

                        batch_df = self._fetch_taifex_oi_batch_chunk(chunk_s, chunk_e, taifex_session)
                        if not batch_df.empty:
                            disk_df = batch_df.combine_first(disk_df) if not disk_df.empty else batch_df
                            disk_df = disk_df[~disk_df.index.duplicated(keep="last")].sort_index()
                            try:
                                self._save_and_cache_parquet(disk_df, self.taifex_parquet_path)
                            except Exception:
                                pass

                        if total_chunks > 1:
                            time.sleep(0.20)
                finally:
                    progress_text.empty()
                    progress_bar.empty()
                    taifex_session.close()

            # 第三軌道（單日精準補漏）：若批次後仍有極少數漏失營業日，以單日爬蟲補齊並寫入快取
            still_existing = (
                set(disk_df.dropna(subset=["tx_foreign_oi"]).index.date)
                if (not disk_df.empty and "tx_foreign_oi" in disk_df.columns)
                else set()
            )
            final_missing = [d for d in missing_dates if d not in still_existing]
            if 0 < len(final_missing) <= 15:
                single_records = []
                for d_miss in final_missing:
                    day_fut_df, ok, _ = self.fetch_taifex_single_day(d_miss)
                    if ok and not day_fut_df.empty:
                        day_fut_df.index = pd.to_datetime(day_fut_df.index).normalize()
                        single_records.append(day_fut_df)
                    time.sleep(0.15)
                if single_records:
                    appended_fut = pd.concat(single_records)
                    disk_df = appended_fut.combine_first(disk_df) if not disk_df.empty else appended_fut
                    disk_df = disk_df[~disk_df.index.duplicated(keep="last")].sort_index()
                    try:
                        self._save_and_cache_parquet(disk_df, self.taifex_parquet_path)
                    except Exception:
                        pass

            # 記錄確認無資料之早期歷史休市日，避免下次啟動重查
            final_existing = (
                set(disk_df.dropna(subset=["tx_foreign_oi"]).index.date)
                if (not disk_df.empty and "tx_foreign_oi" in disk_df.columns)
                else set()
            )
            unresolved_taifex = [d for d in missing_dates if d not in final_existing]
            if unresolved_taifex:
                self._record_known_non_trading_dates("taifex", unresolved_taifex)

            self._record_cache_audit(
                "taifex_chip",
                "期交所三大法人未平倉",
                initial_cached_cnt,
                initial_missing_cnt,
                max(0, len(final_existing) - initial_cached_cnt),
            )

        if not disk_df.empty:
            for req_c in ["tx_foreign_oi", "tx_trust_oi", "tx_dealer_oi"]:
                if req_c not in disk_df.columns:
                    disk_df[req_c] = np.nan
            sub_df = disk_df[(disk_df.index.date >= start_d) & (disk_df.index.date <= end_d)].copy()
            if target_trading_dates is not None and len(target_trading_dates) > 0:
                sub_df = sub_df.reindex(target_trading_dates)
            return sub_df

        return pd.DataFrame()

    # -------------------------------------------------------------------------
    # 批次取得近月臺指期真實開、高、低、收、成交量與結算價
    # 【全面極速優化版】：
    # 1. 優先檢查本地 Parquet 快取完整性；若快取已涵蓋至前一有效交易日，直接秒級載入，完全不連網。
    # 2. 僅針對「快取真正缺失的交易日」進行精準增量補齊（Incremental Fetch），杜絕整批 360 天重複下載。
    # 3. 具備快取健康度檢驗（TXF_Close != TXF_Settle 比例防污染檢驗）。
    # -------------------------------------------------------------------------
    def fetch_txf_prices_historical_parquet(
        self, start_d: datetime.date, end_d: datetime.date, tw_raw: Optional[pd.DataFrame] = None
    ) -> pd.DataFrame:
        disk_df = self._read_parquet_once(self.txf_price_parquet_path)

        # 【全面快取健康度檢查】：
        # 近月臺指期每日 13:45 收盤價 (TXF_Close) 與結算價 (TXF_Settle) 絕大多數交易日不相等。
        # 若收盤價等於結算價比例過高，判定遭污染並作廢
        if not disk_df.empty:
            if "TXF_Settle" not in disk_df.columns or "TXF_Close" not in disk_df.columns:
                disk_df = pd.DataFrame()
            else:
                valid_sub = disk_df.dropna(subset=["TXF_Close", "TXF_Settle"])
                if len(valid_sub) > 10:
                    diff_ratio = (valid_sub["TXF_Close"] != valid_sub["TXF_Settle"]).mean()
                    if diff_ratio < 0.20:
                        disk_df = pd.DataFrame()
                        try:
                            os.remove(self.txf_price_parquet_path)
                        except Exception:
                            pass

        required_cols = {
            "TXF_Open", "TXF_High", "TXF_Low", "TXF_Close", "TXF_Volume", "TXF_Settle",
            "TXF_AH_Open", "TXF_AH_High", "TXF_AH_Low", "TXF_AH_Close", "TXF_AH_Volume", "txf_ah_ret",
        }
        has_all_cols = required_cols.issubset(set(disk_df.columns)) if not disk_df.empty else False
        if not disk_df.empty and has_all_cols:
            valid_cached_df = disk_df.dropna(subset=["TXF_Open", "TXF_Close"])
            cached_dates = set(valid_cached_df.index.date)
            latest_cached_date = valid_cached_df.index.max().date() if not valid_cached_df.empty else None
        else:
            cached_dates = set()
            latest_cached_date = None

        inc_start_d = (
            max(start_d, latest_cached_date + datetime.timedelta(days=1))
            if latest_cached_date is not None
            else start_d
        )

        # 決定預期需要包含的交易日（舊資料由 Cache 取得，僅補快取最新日之後）
        if inc_start_d > end_d:
            required_dates = []
        elif tw_raw is not None and not tw_raw.empty:
            required_dates = [pd.to_datetime(d).date() for d in tw_raw.index if inc_start_d <= pd.to_datetime(d).date() <= end_d]
        else:
            required_dates = []
            curr = inc_start_d
            while curr <= end_d:
                if curr.weekday() < 5 and curr not in TW_HOLIDAYS_MAP:
                    required_dates.append(curr)
                curr += datetime.timedelta(days=1)

        # 排除未來交易日、「當日尚在 14:15 日盤結算前」之日期與已確認之歷史休市日，避免已存在快取時仍重複連網向期交所抓取
        now_dt = get_tw_now()
        known_nt_txf = self._load_known_non_trading_dates("txf")
        missing_dates = []
        for d in required_dates:
            if d not in cached_dates and d not in known_nt_txf:
                if d > now_dt.date() or (d == now_dt.date() and now_dt.time() < datetime.time(14, 15)):
                    continue
                missing_dates.append(d)

        initial_cached_cnt = len(cached_dates)
        initial_missing_cnt = len(missing_dates)

        # 【極速放行檢查】：若快取已有資料，且所有歷史交易日皆已收錄（或僅缺尚未收盤的今日），直接秒級回傳快取！
        if len(missing_dates) == 0 and not disk_df.empty:
            self._record_cache_audit("txf_prices", "期交所臺指期日/夜盤", initial_cached_cnt, 0, 0, "全部命中本地 Parquet")
            return disk_df[(disk_df.index.date >= start_d) & (disk_df.index.date <= end_d)].copy()

        # 將欠缺的歷史日期與最新增量日聚類為精簡區間 (每批最多 28 日)，僅下載缺失區間，絕不從頭下載全期！
        if has_all_cols and missing_dates:
            txf_chunks = self._group_dates_into_ranges(missing_dates, max_gap_days=7, max_span_days=28)
        else:
            txf_chunks = []
            c_s = start_d
            while c_s <= end_d:
                c_e = min(c_s + datetime.timedelta(days=27), end_d)
                txf_chunks.append((c_s, c_e))
                c_s = c_e + datetime.timedelta(days=1)

        txf_df = pd.DataFrame()

        # =========================================================================
        # 第一優先軌道：期交所官方 CSV 真實下載端點 (dlFutDataDown) — 僅針對缺失區間增量下載日盤與盤後夜盤
        # =========================================================================
        taifex_collected = []
        taifex_dl_url = "https://www.taifex.com.tw/cht/3/dlFutDataDown"

        session = requests.Session()
        session.headers.update({
            "User-Agent": self.headers["User-Agent"],
            "Accept": "text/html,application/xhtml+xml,application/xml;q=0.9,*/*;q=0.8",
            "Accept-Language": "zh-TW,zh;q=0.9,en-US;q=0.8,en;q=0.7",
            "Referer": "https://www.taifex.com.tw/cht/3/futDataDown",
            "Origin": "https://www.taifex.com.tw",
        })

        total_chunks = len(txf_chunks)
        progress_bar = st.empty()

        for curr_chunk_idx, (chunk_s, chunk_e) in enumerate(txf_chunks, 1):
            if total_chunks > 1:
                progress_bar.caption(
                    f"⏳ 正在自台灣期交所 (dlFutDataDown) 增量補齊缺失之日盤與盤後夜盤行情 "
                    f"({curr_chunk_idx}/{total_chunks} 批次: {chunk_s.strftime('%Y/%m/%d')} ~ {chunk_e.strftime('%Y/%m/%d')})..."
                )

            payload = {
                "down_type": "1",
                "commodity_id": "TX",
                "commodity_id2": "",
                "queryStartDate": chunk_s.strftime("%Y/%m/%d"),
                "queryEndDate": chunk_e.strftime("%Y/%m/%d"),
            }
            try:
                t_resp = session.post(taifex_dl_url, data=payload, timeout=15)
                t_resp.encoding = "big5"
                text_content = t_resp.text.strip()

                if (
                    t_resp.status_code == 200
                    and "查無資料" not in text_content
                    and "<html" not in text_content.lower()
                    and "<!doctype" not in text_content.lower()
                    and "交易日期" in text_content
                ):
                    t_df = pd.read_csv(io.StringIO(text_content), index_col=False, on_bad_lines="skip")
                    t_df.columns = [str(c).strip().replace(" ", "").replace("﻿", "") for c in t_df.columns]

                    date_c = next((c for c in t_df.columns if any(k in c for k in ["交易日期", "日期"])), None)
                    contract_c = next((c for c in t_df.columns if any(k in c for k in ["到期月份", "月份"])), None)
                    open_c = next((c for c in t_df.columns if "開盤價" in c), None)
                    high_c = next((c for c in t_df.columns if "最高價" in c), None)
                    low_c = next((c for c in t_df.columns if "最低價" in c), None)
                    close_c = next((c for c in t_df.columns if "收盤價" in c or "最後成交價" in c), None)
                    settle_c = next((c for c in t_df.columns if "結算價" in c), None)
                    vol_c = next((c for c in t_df.columns if "成交量" in c), None)
                    halt_c = next((c for c in t_df.columns if "暫停交易" in c), None)

                    if date_c and contract_c and open_c and close_c:
                        t_df[contract_c] = t_df[contract_c].astype(str).str.strip()
                        t_df = t_df[t_df[contract_c].str.match(r"^\d{6}$", na=False)].copy()
                        t_df["date"] = pd.to_datetime(t_df[date_c].astype(str).str.strip().str.replace("/", "-"), errors="coerce").dt.normalize()

                        sess_col = None
                        if "交易時段" in t_df.columns:
                            sess_col = "交易時段"
                        elif halt_c and t_df[halt_c].astype(str).str.contains("一般|盤後", na=False).any():
                            sess_col = halt_c

                        # (A) 解析「一般」交易時段（08:45 ~ 13:45 日盤）
                        reg_df = t_df[t_df[sess_col].astype(str).str.contains("一般", na=False)].copy() if sess_col else t_df.copy()
                        reg_df["TXF_Open"] = pd.to_numeric(reg_df[open_c].astype(str).str.replace(",", "").str.strip().replace("-", np.nan), errors="coerce")
                        reg_df["TXF_Close"] = pd.to_numeric(reg_df[close_c].astype(str).str.replace(",", "").str.strip().replace("-", np.nan), errors="coerce")
                        reg_df["TXF_Settle"] = (
                            pd.to_numeric(reg_df[settle_c].astype(str).str.replace(",", "").str.strip().replace("-", np.nan), errors="coerce")
                            if settle_c
                            else np.nan
                        )
                        reg_df["TXF_High"] = (
                            pd.to_numeric(reg_df[high_c].astype(str).str.replace(",", "").str.strip().replace("-", np.nan), errors="coerce")
                            if high_c
                            else reg_df[["TXF_Open", "TXF_Close"]].max(axis=1)
                        )
                        reg_df["TXF_Low"] = (
                            pd.to_numeric(reg_df[low_c].astype(str).str.replace(",", "").str.strip().replace("-", np.nan), errors="coerce")
                            if low_c
                            else reg_df[["TXF_Open", "TXF_Close"]].min(axis=1)
                        )
                        reg_df["TXF_Volume"] = (
                            pd.to_numeric(reg_df[vol_c].astype(str).str.replace(",", "").str.strip().replace("-", "0"), errors="coerce").fillna(0.0)
                            if vol_c
                            else 0.0
                        )
                        reg_df = reg_df.dropna(subset=["date", "TXF_Open", "TXF_Close"])
                        reg_df = reg_df.sort_values(["date", contract_c]).groupby("date").first().reset_index()
                        clean_reg = reg_df[["date", "TXF_Open", "TXF_High", "TXF_Low", "TXF_Close", "TXF_Volume", "TXF_Settle"]].set_index("date")

                        # (B) 解析「盤後」交易時段（15:00 ~ 次日 05:00 夜盤）
                        if sess_col:
                            ah_df = t_df[t_df[sess_col].astype(str).str.contains("盤後", na=False)].copy()
                        else:
                            ah_df = pd.DataFrame()

                        if not ah_df.empty:
                            ah_df["TXF_AH_Open"] = pd.to_numeric(ah_df[open_c].astype(str).str.replace(",", "").str.strip().replace("-", np.nan), errors="coerce")
                            ah_df["TXF_AH_Close"] = pd.to_numeric(ah_df[close_c].astype(str).str.replace(",", "").str.strip().replace("-", np.nan), errors="coerce")
                            ah_df["TXF_AH_High"] = (
                                pd.to_numeric(ah_df[high_c].astype(str).str.replace(",", "").str.strip().replace("-", np.nan), errors="coerce")
                                if high_c
                                else ah_df[["TXF_AH_Open", "TXF_AH_Close"]].max(axis=1)
                            )
                            ah_df["TXF_AH_Low"] = (
                                pd.to_numeric(ah_df[low_c].astype(str).str.replace(",", "").str.strip().replace("-", np.nan), errors="coerce")
                                if low_c
                                else ah_df[["TXF_AH_Open", "TXF_AH_Close"]].min(axis=1)
                            )
                            ah_df["TXF_AH_Volume"] = (
                                pd.to_numeric(ah_df[vol_c].astype(str).str.replace(",", "").str.strip().replace("-", "0"), errors="coerce").fillna(0.0)
                                if vol_c
                                else 0.0
                            )
                            ah_df = ah_df.dropna(subset=["date", "TXF_AH_Open", "TXF_AH_Close"])
                            ah_df = ah_df.sort_values(["date", contract_c]).groupby("date").first().reset_index()
                            ah_df["txf_ah_ret"] = ((ah_df["TXF_AH_Close"] - ah_df["TXF_AH_Open"]) / ah_df["TXF_AH_Open"]) * 100.0
                            clean_ah = ah_df[["date", "TXF_AH_Open", "TXF_AH_High", "TXF_AH_Low", "TXF_AH_Close", "TXF_AH_Volume", "txf_ah_ret"]].set_index("date")
                            clean_batch = clean_reg.join(clean_ah, how="left")
                        else:
                            clean_batch = clean_reg.copy()
                            clean_batch["TXF_AH_Open"] = clean_batch["TXF_Open"]
                            clean_batch["TXF_AH_High"] = clean_batch["TXF_High"]
                            clean_batch["TXF_AH_Low"] = clean_batch["TXF_Low"]
                            clean_batch["TXF_AH_Close"] = clean_batch["TXF_Close"]
                            clean_batch["TXF_AH_Volume"] = 0.0
                            clean_batch["txf_ah_ret"] = 0.0

                        clean_batch["TXF_AH_Open"] = clean_batch["TXF_AH_Open"].fillna(clean_batch["TXF_Open"])
                        clean_batch["TXF_AH_High"] = clean_batch["TXF_AH_High"].fillna(clean_batch["TXF_High"])
                        clean_batch["TXF_AH_Low"] = clean_batch["TXF_AH_Low"].fillna(clean_batch["TXF_Low"])
                        clean_batch["TXF_AH_Close"] = clean_batch["TXF_AH_Close"].fillna(clean_batch["TXF_Close"])
                        clean_batch["TXF_AH_Volume"] = clean_batch["TXF_AH_Volume"].fillna(0.0)
                        clean_batch["txf_ah_ret"] = clean_batch["txf_ah_ret"].fillna(0.0)

                        if not clean_batch.empty:
                            taifex_collected.append(clean_batch)
            except Exception as e:
                st.warning(f"期交所批次 ({chunk_s} ~ {chunk_e}) 下載異常: {e}")

            if total_chunks > 1:
                time.sleep(0.20)

        session.close()
        progress_bar.empty()

        if taifex_collected:
            all_official = pd.concat(taifex_collected)
            txf_df = all_official[~all_official.index.duplicated(keep="last")].sort_index()

        # =========================================================================
        # 第二備援軌道：僅針對期交所尚未公告或漏失之極少數日期，才以 FinMind 補齊（含夜盤解析）
        # =========================================================================
        fetched_dates = set(txf_df.index.date) if not txf_df.empty else set()
        remaining_missing = [d for d in missing_dates if d not in fetched_dates]

        if len(remaining_missing) > 0:
            api_token = safe_get_secret("FINMIND_TOKEN", "")
            url = "https://api.finmindtrade.com/api/v4/data"
            fm_chunks = self._group_dates_into_ranges(remaining_missing, max_gap_days=14, max_span_days=180)
            fm_batches = []

            for cur_s, cur_e in fm_chunks:
                params = {
                    "dataset": "TaiwanFuturesDaily",
                    "data_id": "TX",
                    "start_date": cur_s.strftime("%Y-%m-%d"),
                    "end_date": cur_e.strftime("%Y-%m-%d"),
                }
                if api_token:
                    params["token"] = api_token

                try:
                    resp = requests.get(url, params=params, headers=self.headers, timeout=20)
                    if resp.status_code == 200:
                        data = resp.json().get("data", [])
                        if data:
                            raw_df = pd.DataFrame(data)
                            raw_df["date"] = pd.to_datetime(raw_df["date"]).dt.normalize()
                            raw_df = raw_df[raw_df["date"].dt.date.isin(remaining_missing)]
                            if "contract_date" in raw_df.columns:
                                raw_df = raw_df[raw_df["contract_date"].astype(str).str.strip().str.len() == 6]

                            if not raw_df.empty:
                                high_col = next((c for c in raw_df.columns if str(c).lower() in ["max", "high", "最高價"]), None)
                                low_col = next((c for c in raw_df.columns if str(c).lower() in ["min", "low", "最低價"]), None)
                                vol_col = next((c for c in raw_df.columns if str(c).lower() in ["volume", "deal_volume", "成交量"]), None)
                                settle_col = next((c for c in raw_df.columns if any(k in str(c).lower() for k in ["settle", "結算價", "結算"])), None)
                                close_col = next((c for c in raw_df.columns if str(c).lower() in ["close", "close_price", "trade_close", "last_price", "收盤價", "最後成交價"]), None)

                                if "trading_session" in raw_df.columns:
                                    reg_fm = raw_df[raw_df["trading_session"].astype(str).str.contains("position|regular|一般", case=False, na=True)].copy()
                                    ah_fm = raw_df[raw_df["trading_session"].astype(str).str.contains("after|night|盤後", case=False, na=False)].copy()
                                else:
                                    reg_fm = raw_df.copy()
                                    ah_fm = pd.DataFrame()

                                if "contract_date" in reg_fm.columns:
                                    reg_fm = reg_fm.sort_values(["date", "contract_date"]).groupby("date").first().reset_index()

                                reg_fm["TXF_Open"] = pd.to_numeric(reg_fm["open"], errors="coerce")
                                reg_fm["TXF_Close"] = pd.to_numeric(reg_fm[close_col], errors="coerce") if close_col else np.nan
                                reg_fm["TXF_Settle"] = pd.to_numeric(reg_fm[settle_col], errors="coerce") if settle_col else np.nan
                                reg_fm["TXF_High"] = pd.to_numeric(reg_fm[high_col], errors="coerce") if high_col else reg_fm[["TXF_Open", "TXF_Close"]].max(axis=1)
                                reg_fm["TXF_Low"] = pd.to_numeric(reg_fm[low_col], errors="coerce") if low_col else reg_fm[["TXF_Open", "TXF_Close"]].min(axis=1)
                                reg_fm["TXF_Volume"] = pd.to_numeric(reg_fm[vol_col], errors="coerce").fillna(0.0) if vol_col else 0.0
                                fm_df = reg_fm[["date", "TXF_Open", "TXF_High", "TXF_Low", "TXF_Close", "TXF_Volume", "TXF_Settle"]].dropna(subset=["TXF_Open", "TXF_Close"]).set_index("date").sort_index()

                                if not ah_fm.empty:
                                    if "contract_date" in ah_fm.columns:
                                        ah_fm = ah_fm.sort_values(["date", "contract_date"]).groupby("date").first().reset_index()
                                    ah_fm["TXF_AH_Open"] = pd.to_numeric(ah_fm["open"], errors="coerce")
                                    ah_fm["TXF_AH_Close"] = pd.to_numeric(ah_fm[close_col], errors="coerce") if close_col else np.nan
                                    ah_fm["TXF_AH_High"] = pd.to_numeric(ah_fm[high_col], errors="coerce") if high_col else ah_fm[["TXF_AH_Open", "TXF_AH_Close"]].max(axis=1)
                                    ah_fm["TXF_AH_Low"] = pd.to_numeric(ah_fm[low_col], errors="coerce") if low_col else ah_fm[["TXF_AH_Open", "TXF_AH_Close"]].min(axis=1)
                                    ah_fm["TXF_AH_Volume"] = pd.to_numeric(ah_fm[vol_col], errors="coerce").fillna(0.0) if vol_col else 0.0
                                    ah_fm = ah_fm.dropna(subset=["TXF_AH_Open", "TXF_AH_Close"])
                                    ah_fm["txf_ah_ret"] = ((ah_fm["TXF_AH_Close"] - ah_fm["TXF_AH_Open"]) / ah_fm["TXF_AH_Open"]) * 100.0
                                    ah_clean = ah_fm[["date", "TXF_AH_Open", "TXF_AH_High", "TXF_AH_Low", "TXF_AH_Close", "TXF_AH_Volume", "txf_ah_ret"]].set_index("date")
                                    fm_df = fm_df.join(ah_clean, how="left")
                                else:
                                    fm_df["TXF_AH_Open"] = fm_df["TXF_Open"]
                                    fm_df["TXF_AH_High"] = fm_df["TXF_High"]
                                    fm_df["TXF_AH_Low"] = fm_df["TXF_Low"]
                                    fm_df["TXF_AH_Close"] = fm_df["TXF_Close"]
                                    fm_df["TXF_AH_Volume"] = 0.0
                                    fm_df["txf_ah_ret"] = 0.0

                                fm_df["TXF_AH_Open"] = fm_df["TXF_AH_Open"].fillna(fm_df["TXF_Open"])
                                fm_df["TXF_AH_High"] = fm_df["TXF_AH_High"].fillna(fm_df["TXF_High"])
                                fm_df["TXF_AH_Low"] = fm_df["TXF_AH_Low"].fillna(fm_df["TXF_Low"])
                                fm_df["TXF_AH_Close"] = fm_df["TXF_AH_Close"].fillna(fm_df["TXF_Close"])
                                fm_df["TXF_AH_Volume"] = fm_df["TXF_AH_Volume"].fillna(0.0)
                                fm_df["txf_ah_ret"] = fm_df["txf_ah_ret"].fillna(0.0)

                                if not fm_df.empty:
                                    fm_batches.append(fm_df)
                except Exception as e:
                    st.warning(f"FinMind 備援行情下載異常: {e}")

            if fm_batches:
                all_fm = pd.concat(fm_batches)
                all_fm = all_fm[~all_fm.index.duplicated(keep="last")].sort_index()
                txf_df = txf_df.combine_first(all_fm) if not txf_df.empty else all_fm

        # 寫入磁碟 Parquet 快取（原子寫入，新抓到的期交所官方資料優先覆蓋舊快取）
        if not txf_df.empty:
            full_txf = txf_df.combine_first(disk_df) if not disk_df.empty else txf_df
            full_txf = full_txf[~full_txf.index.duplicated(keep="last")].sort_index()
            try:
                self._save_and_cache_parquet(full_txf, self.txf_price_parquet_path)
            except Exception:
                pass
            disk_df = full_txf

        final_txf_dates = set(disk_df.index.date) if not disk_df.empty else set()
        unresolved_txf = [d for d in missing_dates if d not in final_txf_dates]
        if unresolved_txf:
            self._record_known_non_trading_dates("txf", unresolved_txf)
        self._record_cache_audit(
            "txf_prices",
            "期交所臺指期日/夜盤",
            initial_cached_cnt,
            initial_missing_cnt,
            max(0, len(final_txf_dates) - initial_cached_cnt),
        )

        if not disk_df.empty:
            return disk_df[(disk_df.index.date >= start_d) & (disk_df.index.date <= end_d)].copy()

        return pd.DataFrame()

    def fetch_txf_after_hours_single_day(
        self, target_date: datetime.date
    ) -> Tuple[Optional[Dict[str, float]], str]:
        """
        獨立擷取預測交易日 (target_date) 之近月臺指期盤後夜盤行情 (前一日 15:00 ~ 當日 05:00)。
        台灣時間 >= 當日 05:00 夜盤收盤後，即可獨立向期交所 dlFutDataDown 取得盤後開高低收與報酬率，
        無需等待 14:15 日盤收盤，也不影響歷史日盤 Parquet 快取。
        """
        now_dt = get_tw_now()
        target_d = pd.to_datetime(target_date).date()

        if target_d > now_dt.date():
            return None, f"夜盤尚未收盤 (目標日 {target_d.strftime('%Y-%m-%d')}，須待當日 05:00 收盤後取得)"

        if target_d == now_dt.date() and now_dt.time() < datetime.time(5, 0):
            return None, f"當日夜盤撮合中 ({target_d.strftime('%Y-%m-%d')}，尚未於 05:00 正式收盤)"

        # 優先檢查本地夜盤快取（已於 05:00 收盤後取得之日期直接秒載，免重複連網向期交所查詢）
        cached_ah = self._load_txf_ah_daily_cache(target_d)
        if cached_ah is not None:
            return cached_ah, f"自本地夜盤快取秒載 ({target_d.strftime('%Y-%m-%d')} 05:00已收盤夜盤)"

        # 第一軌道：期交所官方 CSV 真實下載端點 (dlFutDataDown) — 僅解析「盤後」交易時段
        dl_url = "https://www.taifex.com.tw/cht/3/dlFutDataDown"
        payload = {
            "down_type": "1",
            "commodity_id": "TX",
            "commodity_id2": "",
            "queryStartDate": target_d.strftime("%Y/%m/%d"),
            "queryEndDate": target_d.strftime("%Y/%m/%d"),
        }
        try:
            with requests.Session() as req_session:
                req_session.headers.update({
                    "User-Agent": self.headers["User-Agent"],
                    "Accept": "text/html,application/xhtml+xml,application/xml;q=0.9,*/*;q=0.8",
                    "Accept-Language": "zh-TW,zh;q=0.9,en-US;q=0.8,en;q=0.7",
                    "Referer": "https://www.taifex.com.tw/cht/3/futDataDown",
                    "Origin": "https://www.taifex.com.tw",
                })
                resp = req_session.post(dl_url, data=payload, timeout=12)
                resp.encoding = "big5"
                content = resp.text.strip()

            if (
                resp.status_code == 200
                and "查無資料" not in content
                and "<html" not in content.lower()
                and "<!doctype" not in content.lower()
                and "交易日期" in content
            ):
                df = pd.read_csv(io.StringIO(content), index_col=False, on_bad_lines="skip")
                df.columns = [str(c).strip().replace(" ", "").replace("\ufeff", "") for c in df.columns]

                contract_c = next((c for c in df.columns if any(k in c for k in ["到期月份", "月份"])), None)
                open_c = next((c for c in df.columns if "開盤價" in c), None)
                high_c = next((c for c in df.columns if "最高價" in c), None)
                low_c = next((c for c in df.columns if "最低價" in c), None)
                close_c = next((c for c in df.columns if "收盤價" in c or "最後成交價" in c), None)
                vol_c = next((c for c in df.columns if "成交量" in c), None)
                halt_c = next((c for c in df.columns if "暫停交易" in c), None)

                sess_c = None
                if "交易時段" in df.columns:
                    sess_c = "交易時段"
                elif halt_c and df[halt_c].astype(str).str.contains("一般|盤後", na=False).any():
                    sess_c = halt_c

                if contract_c and open_c and close_c and sess_c:
                    df[contract_c] = df[contract_c].astype(str).str.strip()
                    df = df[df[contract_c].str.match(r"^\d{6}$", na=False)].copy()
                    ah_df = df[df[sess_c].astype(str).str.contains("盤後", na=False)].copy()

                    if not ah_df.empty:
                        ah_df["TXF_AH_Open"] = pd.to_numeric(
                            ah_df[open_c].astype(str).str.replace(",", "").str.strip().replace("-", np.nan),
                            errors="coerce",
                        )
                        ah_df["TXF_AH_Close"] = pd.to_numeric(
                            ah_df[close_c].astype(str).str.replace(",", "").str.strip().replace("-", np.nan),
                            errors="coerce",
                        )
                        ah_df["TXF_AH_High"] = (
                            pd.to_numeric(
                                ah_df[high_c].astype(str).str.replace(",", "").str.strip().replace("-", np.nan),
                                errors="coerce",
                            )
                            if high_c
                            else ah_df[["TXF_AH_Open", "TXF_AH_Close"]].max(axis=1)
                        )
                        ah_df["TXF_AH_Low"] = (
                            pd.to_numeric(
                                ah_df[low_c].astype(str).str.replace(",", "").str.strip().replace("-", np.nan),
                                errors="coerce",
                            )
                            if low_c
                            else ah_df[["TXF_AH_Open", "TXF_AH_Close"]].min(axis=1)
                        )
                        ah_df["TXF_AH_Volume"] = (
                            pd.to_numeric(
                                ah_df[vol_c].astype(str).str.replace(",", "").str.strip().replace("-", "0"),
                                errors="coerce",
                            ).fillna(0.0)
                            if vol_c
                            else 0.0
                        )
                        ah_df = ah_df.dropna(subset=["TXF_AH_Open", "TXF_AH_Close"])
                        ah_df = ah_df[(ah_df["TXF_AH_Open"] > 0) & (ah_df["TXF_AH_Close"] > 0)]

                        if not ah_df.empty:
                            front_row = ah_df.sort_values(contract_c).iloc[0]
                            o_val = float(front_row["TXF_AH_Open"])
                            c_val = float(front_row["TXF_AH_Close"])
                            h_val = float(front_row["TXF_AH_High"]) if pd.notna(front_row["TXF_AH_High"]) else max(o_val, c_val)
                            l_val = float(front_row["TXF_AH_Low"]) if pd.notna(front_row["TXF_AH_Low"]) else min(o_val, c_val)
                            v_val = float(front_row["TXF_AH_Volume"])
                            ah_ret = round(((c_val - o_val) / o_val) * 100.0, 4)
                            ah_payload = {
                                "TXF_AH_Open": o_val,
                                "TXF_AH_High": h_val,
                                "TXF_AH_Low": l_val,
                                "TXF_AH_Close": c_val,
                                "TXF_AH_Volume": v_val,
                                "txf_ah_ret": ah_ret,
                            }
                            self._save_txf_ah_daily_cache(target_d, ah_payload)
                            return ah_payload, f"正常取得 ({target_d.strftime('%Y-%m-%d')} 05:00已收盤夜盤)"
        except Exception:
            pass

        # 第二備援軌道：FinMind TaiwanFuturesDaily
        try:
            api_token = safe_get_secret("FINMIND_TOKEN", "")
            fm_params = {
                "dataset": "TaiwanFuturesDaily",
                "data_id": "TX",
                "start_date": target_d.strftime("%Y-%m-%d"),
                "end_date": target_d.strftime("%Y-%m-%d"),
            }
            if api_token:
                fm_params["token"] = api_token
            r_fm = requests.get(
                "https://api.finmindtrade.com/api/v4/data",
                params=fm_params,
                headers=self.headers,
                timeout=10,
            )
            if r_fm.status_code == 200:
                rows = r_fm.json().get("data", [])
                if rows:
                    fm_df = pd.DataFrame(rows)
                    if "contract_date" in fm_df.columns:
                        fm_df = fm_df[fm_df["contract_date"].astype(str).str.strip().str.len() == 6]
                    if "trading_session" in fm_df.columns:
                        fm_ah = fm_df[
                            fm_df["trading_session"].astype(str).str.contains("after|night|盤後", case=False, na=False)
                        ].copy()
                        if not fm_ah.empty:
                            close_col = next(
                                (c for c in fm_ah.columns if str(c).lower() in ["close", "close_price", "trade_close", "last_price", "收盤價", "最後成交價"]),
                                "close",
                            )
                            high_col = next((c for c in fm_ah.columns if str(c).lower() in ["max", "high", "最高價"]), None)
                            low_col = next((c for c in fm_ah.columns if str(c).lower() in ["min", "low", "最低價"]), None)
                            vol_col = next((c for c in fm_ah.columns if str(c).lower() in ["volume", "deal_volume", "成交量"]), None)

                            fm_ah["TXF_AH_Open"] = pd.to_numeric(fm_ah["open"], errors="coerce")
                            fm_ah["TXF_AH_Close"] = pd.to_numeric(fm_ah[close_col], errors="coerce") if close_col in fm_ah.columns else np.nan
                            fm_ah = fm_ah.dropna(subset=["TXF_AH_Open", "TXF_AH_Close"])
                            fm_ah = fm_ah[(fm_ah["TXF_AH_Open"] > 0) & (fm_ah["TXF_AH_Close"] > 0)]
                            if not fm_ah.empty:
                                if "contract_date" in fm_ah.columns:
                                    fm_ah = fm_ah.sort_values("contract_date")
                                row_c = fm_ah.iloc[0]
                                o_val = float(row_c["TXF_AH_Open"])
                                c_val = float(row_c["TXF_AH_Close"])
                                h_val = float(pd.to_numeric(row_c[high_col], errors="coerce")) if high_col else max(o_val, c_val)
                                l_val = float(pd.to_numeric(row_c[low_col], errors="coerce")) if low_col else min(o_val, c_val)
                                v_val = float(pd.to_numeric(row_c[vol_col], errors="coerce")) if vol_col else 0.0
                                ah_ret = round(((c_val - o_val) / o_val) * 100.0, 4)
                                ah_payload = {
                                    "TXF_AH_Open": o_val,
                                    "TXF_AH_High": h_val if not np.isnan(h_val) else max(o_val, c_val),
                                    "TXF_AH_Low": l_val if not np.isnan(l_val) else min(o_val, c_val),
                                    "TXF_AH_Close": c_val,
                                    "TXF_AH_Volume": v_val if not np.isnan(v_val) else 0.0,
                                    "txf_ah_ret": ah_ret,
                                }
                                self._save_txf_ah_daily_cache(target_d, ah_payload)
                                return ah_payload, f"正常取得 (FinMind 備援 {target_d.strftime('%Y-%m-%d')} 夜盤)"
        except Exception:
            pass

        return None, f"查無當日夜盤資料 ({target_d.strftime('%Y-%m-%d')})"

    def is_txf_after_hours_session(
        self, now_tw: Optional[datetime.datetime] = None
    ) -> Tuple[bool, str]:
        """
        判斷目前是否處於臺灣期交所「臺指期盤後夜盤交易時段」：
        - 週一~週五 15:00 ~ 23:59（非台灣休市日）
        - 週二~週六 00:00 ~ 05:00（前一日非台灣休市日）
        """
        if now_tw is None:
            now_tw = get_tw_now()
        tw_wd = now_tw.weekday()  # 0=週一 ... 5=週六, 6=週日
        tw_t = now_tw.time()
        tw_d = now_tw.date()

        if 0 <= tw_wd <= 4 and tw_t >= datetime.time(15, 0) and tw_d not in TW_HOLIDAYS_MAP:
            return True, f"台指期盤後夜盤交易中 ({now_tw.strftime('%H:%M')})"
        if (
            1 <= tw_wd <= 5
            and tw_t < datetime.time(5, 0)
            and (tw_d - datetime.timedelta(days=1)) not in TW_HOLIDAYS_MAP
        ):
            return True, f"台指期盤後夜盤交易中 ({now_tw.strftime('%H:%M')})"
        return False, ""

    def fetch_txf_after_hours_live(self) -> Tuple[Optional[Dict[str, float]], str]:
        """
        於台指期盤後夜盤交易時段 (15:00 ~ 次日 05:00) 即時擷取近月臺指期夜盤最新成交價與漲跌幅 (%)：
        - 軌道 1（官方主力）：臺灣期交所即時行情 API (mis.taifex.com.tw/futures/api/getQuoteList, MarketType="1")
        - 軌道 2（海外雲端備援）：Yahoo Finance Taiwan 臺指期連續合約 (WTX&) 即時報價
        註：僅供盤中即時顯示與勝率推論，絕不寫入歷史收盤 Parquet 快取。
        """
        now_tw = get_tw_now()
        fetch_hm = now_tw.strftime("%H:%M")

        def _parse_f(v) -> float:
            s = str(v or "").replace(",", "").replace("%", "").strip()
            if s in ("", "-", "--", "N/A"):
                return np.nan
            try:
                return float(s)
            except Exception:
                return np.nan

        # 軌道 1：臺灣期交所 MIS 即時行情 API (盤後夜盤 MarketType="1")
        try:
            mis_url = "https://mis.taifex.com.tw/futures/api/getQuoteList"
            mis_headers = {
                "User-Agent": self.headers["User-Agent"],
                "Content-Type": "application/json;charset=UTF-8",
                "Accept": "application/json, text/plain, */*",
                "Referer": "https://mis.taifex.com.tw/futures/AfterHoursSession/EquityIndices/FuturesDomestic/",
                "Origin": "https://mis.taifex.com.tw",
                "Cache-Control": "no-cache",
                "Pragma": "no-cache",
            }
            mis_payload = {
                "MarketType": "1",
                "SymbolType": "F",
                "KindID": "1",
                "CID": "TXF",
                "ExpireMonth": "",
                "RowSize": "全部",
                "PageNo": "",
                "SortColumn": "",
                "AscDesc": "A",
            }
            resp = requests.post(mis_url, json=mis_payload, headers=mis_headers, timeout=8)
            if resp.status_code == 200:
                j_data = resp.json()
                q_list = (j_data.get("RtData") or {}).get("QuoteList") or []
                candidates = []
                for q in q_list:
                    sym_id = str(q.get("SymbolID", "")).strip()
                    cname = str(q.get("DispCName", "")).strip()
                    # 排除現貨指標 (-S / 現貨) 與跨月價差契約 (/)
                    if (
                        not sym_id
                        or sym_id.endswith("-S")
                        or "/" in sym_id
                        or "/" in cname
                        or "現貨" in cname
                    ):
                        continue
                    last_p = _parse_f(q.get("CLastPrice"))
                    if pd.isna(last_p) or last_p <= 0:
                        continue
                    open_p = _parse_f(q.get("COpenPrice"))
                    high_p = _parse_f(q.get("CHighPrice"))
                    low_p = _parse_f(q.get("CLowPrice"))
                    ref_p = _parse_f(q.get("CRefPrice"))
                    vol_v = _parse_f(q.get("CTotalVolume"))
                    diff_rate = _parse_f(q.get("CDiffRate"))
                    candidates.append({
                        "sym_id": sym_id,
                        "last": last_p,
                        "open": open_p,
                        "high": high_p,
                        "low": low_p,
                        "ref": ref_p,
                        "vol": 0.0 if pd.isna(vol_v) else vol_v,
                        "diff_rate": diff_rate,
                    })

                if candidates:
                    # 近月單式合約（期交所清單已依到期月份由近至遠排序；優先取近月有成交量者）
                    active_cands = [c for c in candidates if c["vol"] > 0]
                    front = active_cands[0] if active_cands else candidates[0]
                    last_p = front["last"]
                    open_p = front["open"] if (pd.notna(front["open"]) and front["open"] > 0) else front["ref"]
                    if pd.isna(open_p) or open_p <= 0:
                        open_p = last_p
                    high_p = front["high"] if (pd.notna(front["high"]) and front["high"] > 0) else max(open_p, last_p)
                    low_p = front["low"] if (pd.notna(front["low"]) and front["low"] > 0) else min(open_p, last_p)

                    # 與歷史訓練特徵定義一致：(夜盤最新成交價 - 夜盤開盤價) / 夜盤開盤價；若開盤價缺漏則以參考價/CDiffRate 補算
                    if pd.notna(open_p) and open_p > 0:
                        ah_ret = round(((last_p - open_p) / open_p) * 100.0, 4)
                    elif pd.notna(front["diff_rate"]):
                        ah_ret = round(float(front["diff_rate"]), 4)
                    else:
                        ah_ret = 0.0

                    return {
                        "TXF_AH_Open": float(open_p),
                        "TXF_AH_High": float(high_p),
                        "TXF_AH_Low": float(low_p),
                        "TXF_AH_Close": float(last_p),
                        "TXF_AH_Volume": float(front["vol"]),
                        "txf_ah_ret": float(ah_ret),
                    }, f"⚡ TAIFEX夜盤即時 {last_p:,.0f} ({fetch_hm})"
        except Exception:
            pass

        # 軌道 2（海外雲端備援）：Yahoo Finance Taiwan 臺指期近月連續 (WTX&) 即時報價
        try:
            import re
            cb_ts = int(time.time() * 1000)
            yf_tw_url = f"https://tw.stock.yahoo.com/future/WTX%26?_ts={cb_ts}"
            r_tw = requests.get(
                yf_tw_url,
                headers={
                    "User-Agent": self.headers["User-Agent"],
                    "Accept": "text/html,application/xhtml+xml,application/xml;q=0.9,*/*;q=0.8",
                    "Accept-Language": "zh-TW,zh;q=0.9,en;q=0.7",
                    "Cache-Control": "no-cache",
                },
                timeout=8,
            )
            if r_tw.status_code == 200 and r_tw.text:
                html_txt = r_tw.text

                def _find_yf_tw(field: str) -> float:
                    m1 = re.search(rf'"{field}"\s*:\s*\{{"raw"\s*:\s*([+-]?\d+\.?\d*)', html_txt)
                    if m1:
                        return float(m1.group(1))
                    m2 = re.search(rf'"{field}"\s*:\s*"?([+-]?\d+\.?\d*)"?', html_txt)
                    if m2:
                        return float(m2.group(1))
                    return np.nan

                last_p = _find_yf_tw("price")
                if pd.isna(last_p):
                    last_p = _find_yf_tw("regularMarketPrice")
                open_p = _find_yf_tw("regularMarketOpen")
                prev_p = _find_yf_tw("regularMarketPreviousClose")
                chg_pct = _find_yf_tw("changePercent")
                if pd.isna(chg_pct):
                    chg_pct = _find_yf_tw("regularMarketChangePercent")

                if pd.notna(last_p) and last_p > 1000:
                    base_p = open_p if (pd.notna(open_p) and open_p > 1000) else prev_p
                    if pd.notna(base_p) and base_p > 1000:
                        ah_ret = round(((last_p - base_p) / base_p) * 100.0, 4)
                    elif pd.notna(chg_pct):
                        ah_ret = round(float(chg_pct), 4)
                    else:
                        ah_ret = 0.0
                    if abs(ah_ret) < 12.0:
                        return {
                            "TXF_AH_Open": float(base_p if (pd.notna(base_p) and base_p > 0) else last_p),
                            "TXF_AH_High": float(last_p),
                            "TXF_AH_Low": float(last_p),
                            "TXF_AH_Close": float(last_p),
                            "TXF_AH_Volume": 0.0,
                            "txf_ah_ret": float(ah_ret),
                        }, f"⚡ YF台指夜盤即時 {last_p:,.0f} ({fetch_hm})"
        except Exception:
            pass

        return None, f"無法取得台指期夜盤即時報價 ({fetch_hm})"

    @staticmethod
    def _is_us_dst(dt_utc: datetime.datetime) -> bool:
        """美東夏令時間 (DST) 備援判斷：3月第二個週日 07:00 UTC ~ 11月第一個週日 06:00 UTC"""
        year = dt_utc.year
        mar1 = datetime.datetime(year, 3, 1, tzinfo=datetime.timezone.utc)
        mar_second_sun = mar1 + datetime.timedelta(days=(6 - mar1.weekday()) % 7 + 7)
        dst_start = mar_second_sun.replace(hour=7, minute=0, second=0, microsecond=0)
        nov1 = datetime.datetime(year, 11, 1, tzinfo=datetime.timezone.utc)
        nov_first_sun = nov1 + datetime.timedelta(days=(6 - nov1.weekday()) % 7)
        dst_end = nov_first_sun.replace(hour=6, minute=0, second=0, microsecond=0)
        return dst_start <= dt_utc < dst_end

    def get_us_market_session_info(
        self, now_utc: Optional[datetime.datetime] = None
    ) -> Dict[str, object]:
        """
        依美股 24/5 全時段交易（正規盤 + 盤後 + Blue Ocean 夜盤 + 盤前）與美東夏/冬令時差判定報價模式：
        - 冬令 (EST, UTC-5)：
          * 週二~週六 台灣 00:00 ~ 04:59、週一~週五 台灣 22:30 ~ 23:59：美股正規盤交易中 -> 即時報價 (LIVE_REGULAR)
          * 週一~週五 台灣 09:00 ~ 16:59（美東 20:00 ~ 04:00）：美股夜盤交易中 -> 夜盤即時報價 (LIVE_OVERNIGHT / OVERNIGHT)
          * 週一~週五 台灣 17:00 ~ 22:29（美東 04:00 ~ 09:30）：美股盤前交易中 -> 盤前即時報價 (LIVE_OVERNIGHT / PREMARKET)
          * 其餘時段（週二~週六 05:00 ~ 08:59 台灣開盤前基準、週一 00:00 ~ 08:59、週末休市）-> 採正式收盤價 (REGULAR_CLOSE)
        - 夏令 (EDT, UTC-4)：
          * 週二~週六 台灣 00:00 ~ 03:59、週一~週五 台灣 21:30 ~ 23:59：美股正規盤交易中 -> 即時報價 (LIVE_REGULAR)
          * 週一~週五 台灣 08:00 ~ 15:59（美東 20:00 ~ 04:00）：美股夜盤交易中 -> 夜盤即時報價 (LIVE_OVERNIGHT / OVERNIGHT)
          * 週一~週五 台灣 16:00 ~ 21:29（美東 04:00 ~ 09:30）：美股盤前交易中 -> 盤前即時報價 (LIVE_OVERNIGHT / PREMARKET)
          * 其餘時段（週二~週六 04:00 ~ 07:59 台灣開盤前基準、週一 00:00 ~ 07:59、週末休市）-> 採正式收盤價 (REGULAR_CLOSE)
        """
        if now_utc is None:
            now_utc = datetime.datetime.now(datetime.timezone.utc)
        elif now_utc.tzinfo is None:
            now_utc = now_utc.replace(tzinfo=datetime.timezone.utc)

        try:
            from zoneinfo import ZoneInfo
            tz_tw = ZoneInfo("Asia/Taipei")
            tz_et = ZoneInfo("America/New_York")
            now_tw = now_utc.astimezone(tz_tw)
            now_et = now_utc.astimezone(tz_et)
            is_dst = bool(now_et.dst() and now_et.dst().total_seconds() > 0)
        except Exception:
            tz_tw = datetime.timezone(datetime.timedelta(hours=8))
            now_tw = now_utc.astimezone(tz_tw)
            is_dst = self._is_us_dst(now_utc)
            et_offset = -4 if is_dst else -5
            now_et = now_utc.astimezone(datetime.timezone(datetime.timedelta(hours=et_offset)))

        season_label = "夏令" if is_dst else "冬令"
        reg_open_time_tw = datetime.time(21, 30) if is_dst else datetime.time(22, 30)
        reg_close_time_tw = datetime.time(4, 0) if is_dst else datetime.time(5, 0)
        overnight_start_tw = datetime.time(8, 0) if is_dst else datetime.time(9, 0)
        premarket_start_tw = datetime.time(16, 0) if is_dst else datetime.time(17, 0)
        fetch_time_tw = now_tw.strftime("%H:%M:%S")

        tw_time = now_tw.time()
        tw_wd = now_tw.weekday()  # 0=週一 ... 5=週六, 6=週日

        # 週末休市（週六盤後結束 09:00/08:00 後 ~ 週日全日，以及週一夜盤開盤前）
        if (
            (tw_wd == 5 and tw_time >= overnight_start_tw)
            or tw_wd == 6
            or (tw_wd == 0 and tw_time < overnight_start_tw)
        ):
            return {
                "mode": "REGULAR_CLOSE",
                "sub_session": "CLOSED",
                "include_extended": False,
                "is_dst": is_dst,
                "season_label": season_label,
                "now_tw": now_tw,
                "now_et": now_et,
                "fetch_time_tw": fetch_time_tw,
                "desc": f"{season_label}｜週末休市（採最新收盤價）",
            }

        # 1. 前一日美股正規盤交易尚未結束（週二~週六凌晨 00:00 ~ 04:00/05:00）
        if tw_wd in (1, 2, 3, 4, 5) and tw_time < reg_close_time_tw:
            return {
                "mode": "LIVE_REGULAR",
                "sub_session": "REGULAR",
                "include_extended": False,
                "is_dst": is_dst,
                "season_label": season_label,
                "now_tw": now_tw,
                "now_et": now_et,
                "fetch_time_tw": fetch_time_tw,
                "desc": f"{season_label}｜美股正規盤交易中（盤中即時報價 {now_tw.strftime('%H:%M')}）",
            }

        # 2. 當晚美股正規盤開盤中（週一~週五 22:30/21:30 ~ 23:59）
        if tw_wd in (0, 1, 2, 3, 4) and tw_time >= reg_open_time_tw:
            return {
                "mode": "LIVE_REGULAR",
                "sub_session": "REGULAR",
                "include_extended": False,
                "is_dst": is_dst,
                "season_label": season_label,
                "now_tw": now_tw,
                "now_et": now_et,
                "fetch_time_tw": fetch_time_tw,
                "desc": f"{season_label}｜美股正規盤交易中（盤中即時報價 {now_tw.strftime('%H:%M')}）",
            }

        # 3. 美股盤前交易時段（冬令 17:00~22:29 / 夏令 16:00~21:29，美東 04:00~09:30）
        if tw_wd in (0, 1, 2, 3, 4) and tw_time >= premarket_start_tw:
            return {
                "mode": "LIVE_OVERNIGHT",
                "sub_session": "PREMARKET",
                "include_extended": True,
                "is_dst": is_dst,
                "season_label": season_label,
                "now_tw": now_tw,
                "now_et": now_et,
                "fetch_time_tw": fetch_time_tw,
                "desc": f"{season_label}｜美股盤前交易時段即時報價 ({now_tw.strftime('%H:%M')})",
            }

        # 4. 美股夜盤交易時段（冬令 09:00~16:59 / 夏令 08:00~15:59，美東 20:00~04:00 Blue Ocean 夜盤）
        if tw_wd in (0, 1, 2, 3, 4) and tw_time >= overnight_start_tw:
            return {
                "mode": "LIVE_OVERNIGHT",
                "sub_session": "OVERNIGHT",
                "include_extended": True,
                "is_dst": is_dst,
                "season_label": season_label,
                "now_tw": now_tw,
                "now_et": now_et,
                "fetch_time_tw": fetch_time_tw,
                "desc": f"{season_label}｜美股夜盤交易時段即時報價 ({now_tw.strftime('%H:%M')})",
            }

        # 5. 美股盤後交易時段（週二~週六 冬令 05:00~08:59 / 夏令 04:00~07:59，美東 16:00~19:59 After-Hours）
        if tw_wd in (1, 2, 3, 4, 5) and reg_close_time_tw <= tw_time < overnight_start_tw:
            return {
                "mode": "LIVE_OVERNIGHT",
                "sub_session": "POSTMARKET",
                "include_extended": True,
                "is_dst": is_dst,
                "season_label": season_label,
                "now_tw": now_tw,
                "now_et": now_et,
                "fetch_time_tw": fetch_time_tw,
                "desc": f"{season_label}｜美股盤後交易時段即時報價 ({now_tw.strftime('%H:%M')})",
            }

        return {
            "mode": "REGULAR_CLOSE",
            "sub_session": "CLOSED",
            "include_extended": False,
            "is_dst": is_dst,
            "season_label": season_label,
            "now_tw": now_tw,
            "now_et": now_et,
            "fetch_time_tw": fetch_time_tw,
            "desc": f"{season_label}｜前一日美股已收盤（正式收盤價）",
        }

    def _get_yf_crumb_session(self, force_refresh: bool = False) -> Tuple[Optional[requests.Session], str]:
        """取得並快取 Yahoo Finance v7/finance/quote 所需之 Cookie + Crumb（有效 20 分鐘）"""
        now_ts = time.time()
        if (
            not force_refresh
            and self._yf_crumb_session is not None
            and self._yf_crumb_val
            and (now_ts - self._yf_crumb_ts) < 1200
        ):
            return self._yf_crumb_session, self._yf_crumb_val

        sess = requests.Session()
        sess.headers.update({
            "User-Agent": (
                "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
                "AppleWebKit/537.36 (KHTML, like Gecko) "
                "Chrome/126.0.0.0 Safari/537.36"
            ),
            "Accept": "*/*",
            "Accept-Language": "en-US,en;q=0.9",
            "Cache-Control": "no-cache",
            "Pragma": "no-cache",
        })
        try:
            sess.get("https://fc.yahoo.com", timeout=6, allow_redirects=True)
            for host in ("query1.finance.yahoo.com", "query2.finance.yahoo.com"):
                r_crumb = sess.get(f"https://{host}/v1/test/getcrumb", timeout=6)
                if r_crumb.status_code == 200:
                    crumb_txt = r_crumb.text.strip()
                    if crumb_txt and "{" not in crumb_txt and "<" not in crumb_txt and len(crumb_txt) < 64:
                        self._yf_crumb_session = sess
                        self._yf_crumb_val = crumb_txt
                        self._yf_crumb_ts = now_ts
                        return sess, crumb_txt
        except Exception:
            pass
        return None, ""

    @staticmethod
    def _extract_yf_quote_record(q: Dict[str, object]) -> Dict[str, object]:
        """從 Yahoo Finance v7/quote 單一標的 JSON 精準提取正規盤、夜盤 (Blue Ocean)、盤前、盤後報價與漲跌幅"""
        def _to_f(val):
            if val is None:
                return np.nan
            if isinstance(val, dict):
                val = val.get("raw", val.get("fmt"))
            try:
                f_v = float(val)
                return f_v if not np.isnan(f_v) else np.nan
            except Exception:
                return np.nan

        def _to_int(val) -> int:
            if val is None:
                return 0
            if isinstance(val, dict):
                val = val.get("raw")
            try:
                return int(val)
            except Exception:
                return 0

        reg_p = _to_f(q.get("regularMarketPrice"))
        reg_prev = _to_f(q.get("regularMarketPreviousClose"))
        reg_chg_pct = _to_f(q.get("regularMarketChangePercent"))
        if np.isnan(reg_chg_pct) and pd.notna(reg_p) and pd.notna(reg_prev) and reg_prev > 0:
            reg_chg_pct = ((reg_p - reg_prev) / reg_prev) * 100.0

        def _parse_ext(prefix: str) -> Tuple[float, float, int]:
            p_v = _to_f(q.get(f"{prefix}Price"))
            pct_v = _to_f(q.get(f"{prefix}ChangePercent"))
            t_v = _to_int(q.get(f"{prefix}Time"))
            base_ref = reg_p if (pd.notna(reg_p) and reg_p > 0) else reg_prev
            if pd.notna(p_v) and p_v > 0 and pd.notna(base_ref) and base_ref > 0:
                calc_pct = ((p_v - base_ref) / base_ref) * 100.0
                # 過濾延長時段（夜盤 / 盤前 / 盤後）觸及 ±15% / ±20% 價格上下限或過時異常報價
                if abs(calc_pct) >= 12.0:
                    p_v, pct_v = np.nan, np.nan
                else:
                    pct_v = calc_pct
            elif pd.notna(pct_v):
                # 若只有百分比且無價格，v7/quote 的 ChangePercent 通常已為百分點（如 1.25 代表 +1.25%）
                if abs(pct_v) >= 12.0:
                    p_v, pct_v = np.nan, np.nan
            return p_v, pct_v, t_v

        on_p, on_pct, on_t = _parse_ext("overnightMarket")
        pre_p, pre_pct, pre_t = _parse_ext("preMarket")
        post_p, post_pct, post_t = _parse_ext("postMarket")

        return {
            "symbol": str(q.get("symbol", "")).upper().strip(),
            "marketState": str(q.get("marketState", "")).upper().strip(),
            "reg_price": reg_p,
            "reg_prev": reg_prev,
            "reg_chg_pct": round(float(reg_chg_pct), 4) if pd.notna(reg_chg_pct) else np.nan,
            "overnight_price": on_p,
            "overnight_chg_pct": round(float(on_pct), 4) if pd.notna(on_pct) else np.nan,
            "overnight_time": on_t,
            "pre_price": pre_p,
            "pre_chg_pct": round(float(pre_pct), 4) if pd.notna(pre_pct) else np.nan,
            "pre_time": pre_t,
            "post_price": post_p,
            "post_chg_pct": round(float(post_pct), 4) if pd.notna(post_pct) else np.nan,
            "post_time": post_t,
        }

    def fetch_yf_v7_quotes_batch(self, symbols: List[str]) -> Dict[str, Dict[str, object]]:
        """
        一次批次呼叫 Yahoo Finance v7/finance/quote 取得美股 24/5 Blue Ocean 夜盤 (overnightMarketPrice)、
        盤前 (preMarketPrice)、盤後 (postMarketPrice) 與正規盤即時報價。
        軌道 1：直接使用 Cookie+Crumb 請求 v7/finance/quote (附 no-cache 時間戳)
        軌道 2：若遭 TLS 指紋阻擋，自動改用 yfinance 內建 curl_cffi Session 請求 v7/finance/quote
        """
        from urllib.parse import quote

        clean_syms = [s.upper().strip() for s in symbols if s]
        if not clean_syms:
            return {}
        syms_param = ",".join(clean_syms)
        fields_param = (
            "symbol,marketState,regularMarketPrice,regularMarketPreviousClose,regularMarketChangePercent,"
            "overnightMarketPrice,overnightMarketChange,overnightMarketChangePercent,overnightMarketTime,"
            "preMarketPrice,preMarketChange,preMarketChangePercent,preMarketTime,"
            "postMarketPrice,postMarketChange,postMarketChangePercent,postMarketTime"
        )
        cb_ts = int(time.time() * 1000)

        # 軌道 1：Cookie + Crumb 直接批次查詢 v7/finance/quote
        for retry_i in range(2):
            sess, crumb = self._get_yf_crumb_session(force_refresh=(retry_i == 1))
            if sess is not None and crumb:
                for host in ("query1.finance.yahoo.com", "query2.finance.yahoo.com"):
                    try:
                        url = (
                            f"https://{host}/v7/finance/quote"
                            f"?symbols={quote(syms_param, safe=',')}"
                            f"&fields={fields_param}"
                            f"&crumb={quote(crumb, safe='')}&formatted=false&_ts={cb_ts}"
                        )
                        r = sess.get(url, timeout=8)
                        if r.status_code in (401, 403):
                            self._yf_crumb_val = ""
                            break
                        if r.status_code == 200:
                            q_list = r.json().get("quoteResponse", {}).get("result", [])
                            if q_list:
                                out = {}
                                for q_item in q_list:
                                    rec = self._extract_yf_quote_record(q_item)
                                    if rec["symbol"]:
                                        out[rec["symbol"]] = rec
                                if out:
                                    return out
                    except Exception:
                        continue

        # 軌道 2：透過 yfinance 內建資料層 (_data，含 curl_cffi 瀏覽器指紋與 crumb) 呼叫 v7/finance/quote
        try:
            tk_probe = yf.Ticker(clean_syms[0])
            yf_data_layer = getattr(tk_probe, "_data", None)
            if yf_data_layer is not None and hasattr(yf_data_layer, "get_raw_json"):
                url_raw = (
                    "https://query1.finance.yahoo.com/v7/finance/quote"
                    f"?symbols={quote(syms_param, safe=',')}&fields={fields_param}&formatted=false&_ts={cb_ts}"
                )
                raw_json = yf_data_layer.get_raw_json(url_raw)
                q_list = (raw_json or {}).get("quoteResponse", {}).get("result", [])
                if q_list:
                    out = {}
                    for q_item in q_list:
                        rec = self._extract_yf_quote_record(q_item)
                        if rec["symbol"]:
                            out[rec["symbol"]] = rec
                    if out:
                        return out
        except Exception:
            pass

        return {}

    def _fetch_yf_html_overnight(self, sym: str) -> Dict[str, object]:
        """軌道 3（網頁備援）：直接解析 Yahoo Finance 個股報價頁面內嵌之 overnightMarketPrice / preMarketPrice JSON"""
        import re
        from urllib.parse import quote

        try:
            url = f"https://finance.yahoo.com/quote/{quote(sym, safe='')}/"
            hdrs = {
                "User-Agent": (
                    "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
                    "AppleWebKit/537.36 (KHTML, like Gecko) "
                    "Chrome/126.0.0.0 Safari/537.36"
                ),
                "Accept": "text/html,application/xhtml+xml,application/xml;q=0.9,*/*;q=0.8",
                "Accept-Language": "en-US,en;q=0.9",
                "Cache-Control": "no-cache",
            }
            r = requests.get(url, headers=hdrs, timeout=8)
            if r.status_code != 200 or not r.text:
                return {}
            html_txt = r.text

            def _find_num(field_name: str) -> float:
                # 格式 1: "overnightMarketPrice":{"raw":182.45,...} 或 \"overnightMarketPrice\":{\"raw\":182.45
                m1 = re.search(
                    rf'\\?"{field_name}\\?":\s*\{{\\?"raw\\?":\s*([+-]?\d+\.?\d*)',
                    html_txt,
                )
                if m1:
                    return float(m1.group(1))
                # 格式 2: "overnightMarketPrice":182.45
                m2 = re.search(rf'\\?"{field_name}\\?":\s*([+-]?\d+\.?\d*)', html_txt)
                if m2:
                    return float(m2.group(1))
                # 格式 3: <fin-streamer ... data-field="overnightMarketPrice" ... data-value="182.45">
                m3 = re.search(
                    rf'data-field="{field_name}"[^>]*data-value="([+-]?\d+\.?\d*)"',
                    html_txt,
                )
                if m3:
                    return float(m3.group(1))
                return np.nan

            q_fake = {
                "symbol": sym,
                "regularMarketPrice": _find_num("regularMarketPrice"),
                "regularMarketPreviousClose": _find_num("regularMarketPreviousClose"),
                "regularMarketChangePercent": _find_num("regularMarketChangePercent"),
                "overnightMarketPrice": _find_num("overnightMarketPrice"),
                "overnightMarketChangePercent": _find_num("overnightMarketChangePercent"),
                "overnightMarketTime": _find_num("overnightMarketTime"),
                "preMarketPrice": _find_num("preMarketPrice"),
                "preMarketChangePercent": _find_num("preMarketChangePercent"),
                "preMarketTime": _find_num("preMarketTime"),
                "postMarketPrice": _find_num("postMarketPrice"),
                "postMarketChangePercent": _find_num("postMarketChangePercent"),
                "postMarketTime": _find_num("postMarketTime"),
            }
            rec = self._extract_yf_quote_record(q_fake)
            if pd.notna(rec["overnight_chg_pct"]) or pd.notna(rec["pre_chg_pct"]) or pd.notna(rec["post_chg_pct"]):
                return rec
        except Exception:
            pass
        return {}

    def fetch_yf_overnight_return(
        self,
        ticker: str,
        include_extended: bool = True,
        prefer_session: str = "OVERNIGHT",
        v7_cache: Optional[Dict[str, Dict[str, object]]] = None,
    ) -> Tuple[Optional[float], str]:
        """
        多軌擷取 Yahoo Finance 美股夜盤 (Blue Ocean 24/5 overnightMarket)、盤前 (preMarket) 或盤後 (postMarket) 即時漲跌幅 (%)：
        - 軌道 1：Yahoo Finance v7/finance/quote 批次端點（含 Cookie+Crumb 與 yfinance curl_cffi 備援）
        - 軌道 2：Yahoo Finance 報價網頁內嵌 JSON (overnightMarketPrice)
        - 軌道 3：yfinance Ticker.info
        回傳: (ret_pct, source_tag)
        """
        sym = ticker.upper().strip()
        if not include_extended:
            return None, ""

        rec = None
        if isinstance(v7_cache, dict) and sym in v7_cache:
            rec = v7_cache[sym]
        else:
            batch_res = self.fetch_yf_v7_quotes_batch([sym])
            rec = batch_res.get(sym)

        if rec is None or (
            pd.isna(rec.get("overnight_chg_pct"))
            and pd.isna(rec.get("pre_chg_pct"))
            and pd.isna(rec.get("post_chg_pct"))
        ):
            html_rec = self._fetch_yf_html_overnight(sym)
            if html_rec:
                rec = html_rec

        if rec is not None:
            on_pct = rec.get("overnight_chg_pct", np.nan)
            pre_pct = rec.get("pre_chg_pct", np.nan)
            post_pct = rec.get("post_chg_pct", np.nan)
            on_p = rec.get("overnight_price", np.nan)
            pre_p = rec.get("pre_price", np.nan)
            post_p = rec.get("post_price", np.nan)

            if prefer_session == "OVERNIGHT":
                if pd.notna(on_pct):
                    p_tag = f" ${on_p:,.2f}" if pd.notna(on_p) else ""
                    return round(float(on_pct), 4), f"YF夜盤即時{p_tag}"
            elif prefer_session == "PREMARKET":
                if pd.notna(pre_pct):
                    p_tag = f" ${pre_p:,.2f}" if pd.notna(pre_p) else ""
                    return round(float(pre_pct), 4), f"YF盤前即時{p_tag}"
                if pd.notna(on_pct):
                    p_tag = f" ${on_p:,.2f}" if pd.notna(on_p) else ""
                    return round(float(on_pct), 4), f"YF夜盤即時{p_tag}"
            elif prefer_session == "POSTMARKET":
                if pd.notna(post_pct):
                    p_tag = f" ${post_p:,.2f}" if pd.notna(post_p) else ""
                    return round(float(post_pct), 4), f"YF盤後即時{p_tag}"
                if pd.notna(on_pct):
                    p_tag = f" ${on_p:,.2f}" if pd.notna(on_p) else ""
                    return round(float(on_pct), 4), f"YF夜盤即時{p_tag}"

        # 軌道 3：yfinance Ticker.info 備援
        try:
            tk_obj = yf.Ticker(sym)
            info = tk_obj.info or {}
            reg_close = (
                info.get("regularMarketPrice")
                or info.get("regularMarketPreviousClose")
                or info.get("previousClose")
            )
            order = (
                [("overnightMarket", "YF夜盤即時")]
                if prefer_session == "OVERNIGHT"
                else (
                    [("preMarket", "YF盤前即時"), ("overnightMarket", "YF夜盤即時")]
                    if prefer_session == "PREMARKET"
                    else [("postMarket", "YF盤後即時"), ("overnightMarket", "YF夜盤即時")]
                )
            )
            for prefix, label in order:
                price_v = info.get(f"{prefix}Price")
                pct_v = info.get(f"{prefix}ChangePercent")
                if price_v is not None and reg_close and float(reg_close) > 0:
                    direct_pct = ((float(price_v) - float(reg_close)) / float(reg_close)) * 100.0
                    if not np.isnan(direct_pct):
                        # 過濾延長時段（夜盤 / 盤前 / 盤後）觸及 ±15% / ±20% 價格上下限或過時異常報價
                        if abs(direct_pct) >= 12.0:
                            continue
                        return round(float(direct_pct), 4), f"{label} ${float(price_v):,.2f}"
                elif pct_v is not None and not np.isnan(float(pct_v)):
                    raw_f = float(pct_v)
                    calc_pct = raw_f * 100.0 if abs(raw_f) < 0.35 else raw_f
                    if abs(calc_pct) >= 12.0:
                        continue
                    return round(float(calc_pct), 4), label
        except Exception:
            pass

        # 軌道 4：Yahoo Finance v8/finance/chart (includePrePost=true) 1 分鐘延長時段即時備援
        try:
            from urllib.parse import quote
            sym_enc = quote(sym, safe="")
            cb_ts = int(time.time() * 1000)
            url_v8 = (
                f"https://query1.finance.yahoo.com/v8/finance/chart/{sym_enc}"
                f"?interval=1m&range=1d&includePrePost=true&_ts={cb_ts}"
            )
            r_v8 = requests.get(url_v8, headers=self.headers, timeout=6)
            if r_v8.status_code == 200:
                res_list = r_v8.json().get("chart", {}).get("result", [])
                if res_list:
                    res0 = res_list[0]
                    meta = res0.get("meta", {})
                    q_list = res0.get("indicators", {}).get("quote", [])
                    closes_raw = q_list[0].get("close", []) if q_list else []
                    valid_closes = [
                        float(c) for c in closes_raw
                        if c is not None and not np.isnan(float(c)) and float(c) > 0
                    ]
                    base_close = (
                        meta.get("regularMarketPrice")
                        or meta.get("previousClose")
                        or meta.get("chartPreviousClose")
                    )
                    if valid_closes and base_close and float(base_close) > 0:
                        latest_p = valid_closes[-1]
                        ret_val = ((latest_p - float(base_close)) / float(base_close)) * 100.0
                        if abs(ret_val) < 12.0:
                            lbl_map = {
                                "OVERNIGHT": "YF夜盤即時",
                                "PREMARKET": "YF盤前即時",
                                "POSTMARKET": "YF盤後即時",
                            }
                            lbl = lbl_map.get(prefer_session, "YF延長即時")
                            return round(float(ret_val), 4), f"{lbl} ${latest_p:,.2f}"
        except Exception:
            pass

        return None, ""

    def fetch_web_fallback_stock_return(
        self, ticker: str, include_extended: bool = False
    ) -> Optional[float]:
        """當 Yahoo Finance 缺漏/偽平盤，或需擷取盤中/夜盤即時報價時，透過多軌即時端點取得漲跌幅 (%)"""
        from urllib.parse import quote

        headers = {
            "User-Agent": (
                "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
                "AppleWebKit/537.36 (KHTML, like Gecko) "
                "Chrome/124.0.0.0 Safari/537.36"
            ),
            "Accept": "text/html,application/xhtml+xml,application/xml;q=0.9,*/*;q=0.8",
        }
        sym = ticker.upper().strip()
        sym_encoded = quote(sym, safe="")

        # 第零軌（夜盤/延長時段優先）：Yahoo Finance 原生夜盤/盤前欄位 (overnightMarket / preMarket)
        if include_extended and not sym.startswith("^") and not sym.endswith("=X"):
            yf_ext_ret, _ = self.fetch_yf_overnight_return(sym, include_extended=True)
            if yf_ext_ret is not None:
                return yf_ext_ret

        # 第一軌：Yahoo Finance 即時 Chart API
        try:
            if include_extended:
                url_yf = (
                    f"https://query1.finance.yahoo.com/v8/finance/chart/{sym_encoded}"
                    "?interval=1m&range=1d&includePrePost=true"
                )
            else:
                url_yf = (
                    f"https://query1.finance.yahoo.com/v8/finance/chart/{sym_encoded}"
                    "?interval=1d&range=5d"
                )
            r = requests.get(url_yf, headers=headers, timeout=6)
            if r.status_code == 200:
                data = r.json()
                result_list = data.get("chart", {}).get("result", [])
                if result_list:
                    res0 = result_list[0]
                    meta = res0.get("meta", {})
                    quote_list = res0.get("indicators", {}).get("quote", [])
                    closes_raw = quote_list[0].get("close", []) if quote_list else []
                    valid_closes = [
                        float(c) for c in closes_raw
                        if c is not None and not np.isnan(float(c)) and float(c) > 0
                    ]

                    if include_extended:
                        # 夜盤/延長時段：優先取最新延長時段成交價，基準價採最近一次正式收盤價
                        base_close = (
                            meta.get("regularMarketPrice")
                            or meta.get("previousClose")
                            or meta.get("regularMarketPreviousClose")
                            or meta.get("chartPreviousClose")
                        )
                        latest_p = valid_closes[-1] if valid_closes else base_close
                        if latest_p and base_close and float(base_close) > 0:
                            ret_val = ((float(latest_p) - float(base_close)) / float(base_close)) * 100.0
                            if abs(ret_val) < 12.0 and (abs(ret_val) > 1e-6 or sym.endswith("=X") or sym.endswith("=F")):
                                return round(ret_val, 4)
                    else:
                        reg_price = meta.get("regularMarketPrice")
                        prev_close = meta.get("previousClose") or meta.get("regularMarketPreviousClose")
                        if reg_price and prev_close and float(prev_close) > 0:
                            ret_val = ((float(reg_price) - float(prev_close)) / float(prev_close)) * 100.0
                            return round(ret_val, 4)
                        if len(valid_closes) >= 2:
                            ret_val = ((valid_closes[-1] - valid_closes[-2]) / valid_closes[-2]) * 100.0
                            return round(ret_val, 4)
        except Exception:
            pass

        # 第二軌：CNBC 即時行情 WebService (支援 ExtendedMktQuote 夜盤/盤前/盤後)
        try:
            cnbc_sym_map = {
                "^SOX": ".SOX",
                "^GSPC": ".SPX",
                "^VIX": ".VIX",
                "TWD=X": "TWD=",
                "ES=F": "@ES.1",
            }
            cnbc_sym = cnbc_sym_map.get(sym, sym)
            url_cnbc = (
                "https://quote.cnbc.com/quote-html-webservice/restQuote/symbolType/symbol"
                f"?symbols={quote(cnbc_sym, safe='')}&requestMethod=itv&output=json"
            )
            r_cnbc = requests.get(url_cnbc, headers=headers, timeout=6)
            if r_cnbc.status_code == 200:
                c_data = r_cnbc.json()
                q_list = c_data.get("FormattedQuoteResult", {}).get("FormattedQuote", [])
                if isinstance(q_list, dict):
                    q_list = [q_list]
                if q_list:
                    q0 = q_list[0]
                    if include_extended and isinstance(q0.get("ExtendedMktQuote"), dict):
                        ext_q = q0["ExtendedMktQuote"]
                        ext_pct = str(ext_q.get("change_pct", "")).replace("%", "").replace(",", "").strip()
                        if ext_pct and ext_pct not in ("-", "--", "N/A"):
                            return round(float(ext_pct), 4)
                        ext_last = str(ext_q.get("last", "")).replace(",", "").strip()
                        reg_last = str(q0.get("last", "")).replace(",", "").strip()
                        if ext_last not in ("", "-", "--", "N/A") and reg_last not in ("", "-", "--", "N/A"):
                            reg_f = float(reg_last)
                            if reg_f > 0:
                                return round(((float(ext_last) - reg_f) / reg_f) * 100.0, 4)
                    pct_str = str(q0.get("change_pct", "")).replace("%", "").replace(",", "").strip()
                    if pct_str and pct_str not in ("-", "--", "N/A"):
                        ret_val = float(pct_str)
                        if abs(ret_val) > 1e-5:
                            return round(ret_val, 4)
        except Exception:
            pass

        # 第三軌：Google Finance 網頁即時解析（非夜盤備援）
        if not include_extended:
            try:
                exchange = "NYSE" if sym == "TSM" else "NASDAQ"
                url_gf = f"https://www.google.com/finance/quote/{sym}:{exchange}"
                r_gf = requests.get(url_gf, headers=headers, timeout=6)
                if r_gf.status_code == 200:
                    import re
                    m = re.search(r'data-percentage-change="([+-]?\d+\.?\d*)"', r_gf.text)
                    if m:
                        ret_val = float(m.group(1))
                        if abs(ret_val) > 1e-5:
                            return round(ret_val, 4)
                    m2 = re.search(r'>([+-]?\d+\.\d+)%</span>', r_gf.text)
                    if m2:
                        ret_val = float(m2.group(1))
                        if abs(ret_val) > 1e-5:
                            return round(ret_val, 4)
            except Exception:
                pass

        return None

    def fetch_cnbc_us_snapshot(
        self, include_extended: bool = False
    ) -> Dict[str, Dict[str, object]]:
        """
        透過 CNBC Quote WebService 一次取得美股、夜盤代理 ETF/期貨與匯率最新報價、前收與漲跌幅 (%)
        支援標的：.SOX (^SOX), TSM, NVDA, .SPX (^GSPC), .VIX (^VIX), TWD= (TWD=X)
        - include_extended=True 時，優先採用 ExtendedMktQuote（美股夜盤/盤前/盤後即時報價），
          並同步查詢 SOXX（費半 ETF 夜盤即時代理）與 @ES.1（S&P 500 期貨 23/5 電子盤代理）
        """
        cnbc_map = {
            ".SOX": "sox_close",
            "TSM": "tsm_close",
            "NVDA": "nvda_close",
            ".SPX": "sp500_close",
            ".VIX": "vix_close",
            "TWD=": "usdtwd_close",
        }
        if include_extended:
            cnbc_map["SOXX"] = "soxx_proxy"
            cnbc_map["@ES.1"] = "es_fut_proxy"

        from urllib.parse import quote

        symbols_str = quote("|".join(cnbc_map.keys()), safe="|")
        _cb_ts = int(time.time() * 1000)
        url = (
            "https://quote.cnbc.com/quote-html-webservice/restQuote/symbolType/symbol"
            f"?symbols={symbols_str}&requestMethod=itv&output=json&_ts={_cb_ts}"
        )
        results: Dict[str, Dict[str, object]] = {}
        try:
            _no_cache_hdrs = dict(self.headers)
            _no_cache_hdrs.update({"Cache-Control": "no-cache", "Pragma": "no-cache"})
            resp = requests.get(url, headers=_no_cache_hdrs, timeout=10)
            if resp.status_code != 200:
                return results
            quotes = resp.json().get("FormattedQuoteResult", {}).get("FormattedQuote", [])
            if isinstance(quotes, dict):
                quotes = [quotes]
            fallback_et_date = self.get_us_market_session_info()["now_et"].date()
            for q in quotes:
                sym = str(q.get("symbol", "")).strip()
                col_name = cnbc_map.get(sym)
                if not col_name:
                    continue
                def _safe_cnbc_float(val, is_pct: bool = False) -> float:
                    s = str(val or "").replace("%", "").replace(",", "").strip().upper()
                    if s in ("", "-", "--", "N/A"):
                        return np.nan
                    if is_pct and s == "UNCH":
                        return 0.0
                    try:
                        return float(s)
                    except Exception:
                        return np.nan

                try:
                    ext_q = q.get("ExtendedMktQuote") if include_extended else None
                    ext_last_p = _safe_cnbc_float(ext_q.get("last")) if isinstance(ext_q, dict) else np.nan
                    use_ext = pd.notna(ext_last_p) and ext_last_p > 0

                    reg_last_p = _safe_cnbc_float(q.get("last"))
                    last_p = ext_last_p if use_ext else reg_last_p
                    if pd.isna(last_p) or last_p <= 0:
                        continue

                    prev_p = _safe_cnbc_float(q.get("previous_day_closing"))
                    chg_pct = _safe_cnbc_float(
                        ext_q.get("change_pct") if use_ext else q.get("change_pct"),
                        is_pct=True,
                    )

                    # 若延長時段缺少 change_pct，直接以延長成交價相對於正規盤收盤價補算漲跌幅
                    if np.isnan(chg_pct):
                        base_ref = reg_last_p if (use_ext and pd.notna(reg_last_p) and reg_last_p > 0) else prev_p
                        if pd.notna(base_ref) and base_ref > 0:
                            chg_pct = ((last_p - base_ref) / base_ref) * 100.0

                    # 解析 CNBC 報價交易日期（延長時段缺欄位時自動回退至主體時間或美東當日）
                    parsed_date = None
                    for t_cand in (
                        [ext_q.get("last_time", ""), q.get("last_time", "")]
                        if use_ext
                        else [q.get("last_time", "")]
                    ):
                        t_str = str(t_cand or "").strip()
                        if len(t_str) >= 10:
                            dt_try = pd.to_datetime(t_str[:10], errors="coerce")
                            if pd.notna(dt_try):
                                parsed_date = dt_try.date()
                                break
                    if parsed_date is None:
                        for ms_cand in (
                            [ext_q.get("last_time_msec"), q.get("last_time_msec")]
                            if use_ext
                            else [q.get("last_time_msec")]
                        ):
                            if ms_cand:
                                try:
                                    dt_et = pd.to_datetime(int(ms_cand), unit="ms", utc=True).tz_convert("America/New_York")
                                    parsed_date = dt_et.date()
                                    break
                                except Exception:
                                    pass
                    if parsed_date is None:
                        parsed_date = fallback_et_date

                    ext_type = str(ext_q.get("type", "")).strip() if (use_ext and isinstance(ext_q, dict)) else ""
                    if last_p > 0:
                        results[col_name] = {
                            "last": last_p,
                            "prev": prev_p,
                            "chg_pct": chg_pct,
                            "date": parsed_date,
                            "is_extended": use_ext,
                            "ext_type": ext_type,
                        }
                except Exception:
                    continue
        except Exception:
            pass
        return results

    def fetch_yf_market_parquet(
        self, start_d: datetime.date, end_d: datetime.date
    ) -> pd.DataFrame:
        """
        管理台股加權與美股/匯率 Yahoo Finance 本地 Parquet 增量快取 (yf_market_360d.parquet)：
        - 開啟 APP 時先檢查本地快取是否已涵蓋 [start_d, end_d]
        - 若已充足直接秒讀；若不足則僅針對缺失之前端暖機段或最新增量日數向 Yahoo Finance 補齊
        """
        tickers = ["^TWII", "TWD=X", "^SOX", "TSM", "NVDA", "^GSPC", "^VIX"]
        req_cols = {
            "TWII_Open", "TWII_High", "TWII_Low", "TWII_Close",
            "usdtwd_close", "sox_close", "tsm_close", "nvda_close", "sp500_close", "vix_close",
        }
        disk_df = self._read_parquet_once(self.yf_market_parquet_path)

        # 同一啟動流程內若已完成涵蓋 [start_d, end_d] 之增量同步，直接秒讀本地快取，杜絕重複連網
        if (
            self._yf_synced_bounds is not None
            and not disk_df.empty
            and req_cols.issubset(set(disk_df.columns))
            and self._yf_synced_bounds[0] <= start_d
            and self._yf_synced_bounds[1] >= end_d
        ):
            return disk_df[(disk_df.index.date >= start_d) & (disk_df.index.date <= end_d)].copy()

        now_dt = get_tw_now()
        effective_end = min(end_d, now_dt.date())

        # 精準計算台股 (^TWII) 理論上已正式收盤之最新營業日（台股當日須 >= 13:45 才納入今日）
        expected_tw_end = effective_end
        while (
            expected_tw_end.weekday() >= 5
            or expected_tw_end in TW_HOLIDAYS_MAP
            or (expected_tw_end == now_dt.date() and now_dt.time() < datetime.time(13, 45))
        ):
            expected_tw_end -= datetime.timedelta(days=1)

        # 精準計算美股 (^SOX/TSM/NVDA) 理論上已正式收盤之最新平日
        _sess_yf = self.get_us_market_session_info()
        _tw_today_yf = _sess_yf["now_tw"].date()
        if _sess_yf["mode"] == "LIVE_REGULAR" and _sess_yf["now_tw"].time() < datetime.time(12, 0):
            expected_us_end = _tw_today_yf - datetime.timedelta(days=2)
        else:
            expected_us_end = _tw_today_yf - datetime.timedelta(days=1)
        while expected_us_end.weekday() >= 5:
            expected_us_end -= datetime.timedelta(days=1)
        expected_us_end = min(expected_us_end, effective_end)

        initial_cached_cnt = len(disk_df) if (not disk_df.empty and req_cols.issubset(set(disk_df.columns))) else 0
        fetch_ranges = []
        missing_est = 0

        if disk_df.empty or not req_cols.issubset(set(disk_df.columns)):
            fetch_ranges.append((start_d, effective_end + datetime.timedelta(days=2)))
            missing_est = max(1, (effective_end - start_d).days)
        else:
            earliest_cached = disk_df.index.min().date()
            tw_valid_idx = disk_df["TWII_Close"].dropna().index
            latest_tw_cached = tw_valid_idx.max().date() if not tw_valid_idx.empty else earliest_cached
            us_latest_list = [
                disk_df[uc].dropna().index.max().date()
                for uc in ["sox_close", "tsm_close", "nvda_close"]
                if uc in disk_df.columns and not disk_df[uc].dropna().empty
            ]
            latest_us_cached = min(us_latest_list) if us_latest_list else earliest_cached

            # 1. 若前端暖機區間不足，僅補前端缺口
            if earliest_cached > start_d + datetime.timedelta(days=7):
                fetch_ranges.append((start_d, earliest_cached + datetime.timedelta(days=2)))
                missing_est += max(1, (earliest_cached - start_d).days // 2)

            # 2. 若台股最新快取日落後於已收盤台股營業日，或美股落後於已收盤美股平日，僅補齊最新增量區間
            need_tail_tw = latest_tw_cached < expected_tw_end
            need_tail_us = latest_us_cached < expected_us_end
            if need_tail_tw or need_tail_us:
                tail_anchor = min(
                    latest_tw_cached if need_tail_tw else expected_tw_end,
                    latest_us_cached if need_tail_us else expected_us_end,
                )
                inc_start = max(start_d, tail_anchor - datetime.timedelta(days=2))
                fetch_ranges.append((inc_start, effective_end + datetime.timedelta(days=2)))
                missing_est += max(1, (max(expected_tw_end, expected_us_end) - tail_anchor).days)

        # 若 fetch_ranges 為空且最新美股皆已就緒，完全略過 yfinance 與 CNBC 連線，直接秒讀回傳！

        new_parts = []
        for r_start, r_end in fetch_ranges:
            try:
                raw = yf.download(
                    tickers,
                    start=r_start.strftime("%Y-%m-%d"),
                    end=r_end.strftime("%Y-%m-%d"),
                    progress=False,
                    auto_adjust=False,
                )
                if raw.empty:
                    continue

                def _get_s(metric: str, tk: str):
                    if isinstance(raw.columns, pd.MultiIndex):
                        if metric in raw and tk in raw[metric]:
                            return raw[metric][tk]
                    elif metric in raw:
                        return raw[metric]
                    return pd.Series(dtype=float)

                part_df = pd.DataFrame({
                    "TWII_Open": _get_s("Open", "^TWII"),
                    "TWII_High": _get_s("High", "^TWII"),
                    "TWII_Low": _get_s("Low", "^TWII"),
                    "TWII_Close": _get_s("Close", "^TWII"),
                    "usdtwd_close": _get_s("Close", "TWD=X"),
                    "sox_close": _get_s("Close", "^SOX"),
                    "tsm_close": _get_s("Close", "TSM"),
                    "nvda_close": _get_s("Close", "NVDA"),
                    "sp500_close": _get_s("Close", "^GSPC"),
                    "vix_close": _get_s("Close", "^VIX"),
                })
                if hasattr(part_df.index, "tz") and part_df.index.tz is not None:
                    part_df.index = part_df.index.tz_localize(None)
                part_df.index = pd.to_datetime([d.date() for d in part_df.index])
                part_df = part_df[~part_df.index.duplicated(keep="last")].sort_index()
                if not part_df.empty:
                    new_parts.append(part_df)
            except Exception:
                continue

        cache_updated = False
        if new_parts:
            fetched_df = pd.concat(new_parts).sort_index()
            fetched_df = fetched_df[~fetched_df.index.duplicated(keep="last")]
            disk_df = fetched_df.combine_first(disk_df) if not disk_df.empty else fetched_df
            disk_df = disk_df[~disk_df.index.duplicated(keep="last")].sort_index()
            cache_updated = True

        # =========================================================================
        # CNBC 6 檔自動備援：當 yfinance 延遲或受限流導致最新美股收盤日缺漏時，
        # 透過 CNBC Quote WebService 一次補齊 6 檔收盤價並對齊日期寫入 yf_market_360d.parquet
        # =========================================================================
        if end_d >= now_dt.date() - datetime.timedelta(days=4):
            # 依美東夏/冬令時差計算理論上已正式收盤之最新美股平日（盤中未收盤前絕不寫入未定稿即時價至歷史快取）
            _sess_chk = self.get_us_market_session_info()
            _tw_today = _sess_chk["now_tw"].date()
            if _sess_chk["mode"] == "LIVE_REGULAR" and _sess_chk["now_tw"].time() < datetime.time(12, 0):
                expected_us_date = _tw_today - datetime.timedelta(days=2)
            else:
                expected_us_date = _tw_today - datetime.timedelta(days=1)
            while expected_us_date.weekday() >= 5:
                expected_us_date -= datetime.timedelta(days=1)

            us_core_cols = ["sox_close", "tsm_close", "nvda_close", "sp500_close", "vix_close", "usdtwd_close"]
            need_cnbc_fallback = False
            if disk_df.empty:
                need_cnbc_fallback = True
            else:
                for uc in ["sox_close", "tsm_close", "nvda_close"]:
                    if uc not in disk_df.columns or disk_df[uc].dropna().empty:
                        need_cnbc_fallback = True
                        break
                    if disk_df[uc].dropna().index.max().date() < expected_us_date:
                        need_cnbc_fallback = True
                        break

            if need_cnbc_fallback:
                cnbc_snap = self.fetch_cnbc_us_snapshot()
                if cnbc_snap:
                    # 找出各美股標的回傳之主要交易日 (優先以 .SOX / TSM / NVDA 為基準)
                    anchor_dates = [
                        cnbc_snap[k]["date"]
                        for k in ["sox_close", "tsm_close", "nvda_close", "sp500_close", "vix_close"]
                        if k in cnbc_snap and isinstance(cnbc_snap[k].get("date"), datetime.date)
                    ]
                    if anchor_dates:
                        # 取眾數或最新美股交易日作為對齊日期
                        us_snap_date = max(set(anchor_dates), key=anchor_dates.count)
                        us_snap_ts = pd.to_datetime(us_snap_date).normalize()

                        if disk_df.empty:
                            disk_df = pd.DataFrame(columns=list(req_cols))
                            disk_df.index = pd.DatetimeIndex([])

                        for req_c in req_cols:
                            if req_c not in disk_df.columns:
                                disk_df[req_c] = np.nan

                        if us_snap_ts not in disk_df.index:
                            disk_df.loc[us_snap_ts] = np.nan

                        # 僅當 CNBC 回傳日期 <= 已正式收盤之最新美股平日，才寫入歷史收盤 Parquet，防止盤中即時價污染快取
                        if us_snap_date <= expected_us_date:
                            for col_name, info in cnbc_snap.items():
                                if col_name not in us_core_cols:
                                    continue
                                if pd.isna(disk_df.loc[us_snap_ts, col_name]):
                                    disk_df.loc[us_snap_ts, col_name] = float(info["last"])
                                    cache_updated = True

                        disk_df = disk_df[~disk_df.index.duplicated(keep="last")].sort_index()

        if cache_updated and not disk_df.empty:
            try:
                self._save_and_cache_parquet(disk_df, self.yf_market_parquet_path)
            except Exception:
                pass

        # 記錄本次已同步之日期範圍，避免同一次啟動流程內重複向 Yahoo Finance / CNBC 查核
        if self._yf_synced_bounds is None:
            self._yf_synced_bounds = (start_d, end_d)
        else:
            self._yf_synced_bounds = (
                min(self._yf_synced_bounds[0], start_d),
                max(self._yf_synced_bounds[1], end_d),
            )

        final_yf_cnt = len(disk_df) if not disk_df.empty else 0
        self._record_cache_audit(
            "yf_market",
            "Yahoo Finance 台美股",
            initial_cached_cnt,
            missing_est,
            max(0, final_yf_cnt - initial_cached_cnt) if missing_est > 0 else 0,
            "全部命中本地 Parquet" if missing_est == 0 else "僅增量補齊缺失區間",
        )

        if not disk_df.empty:
            return disk_df[(disk_df.index.date >= start_d) & (disk_df.index.date <= end_d)].copy()
        return pd.DataFrame()

    def fetch_us_market(
        self,
        target_date: datetime.date,
        days_back: int = 40,
        predict_date: Optional[datetime.date] = None,
        force_live: bool = False,
        allow_live: bool = False,
    ) -> Tuple[pd.DataFrame, datetime.date, str]:
        col_map = {
            "usdtwd_close": "usdtwd_ret",
            "sox_close": "sox_ret",
            "tsm_close": "tsm_ret",
            "nvda_close": "nvda_ret",
            "sp500_close": "sp500_ret",
            "vix_close": "vix_close",
        }
        try:
            start_d_obj = target_date - datetime.timedelta(days=days_back)
            end_d_obj = target_date + datetime.timedelta(days=1)

            price = self.fetch_yf_market_parquet(start_d_obj, end_d_obj)

            if price.empty:
                return pd.DataFrame(), target_date, "Yahoo Finance 未回傳行情"

            price = price[~price.index.duplicated(keep="last")].sort_index().copy()

            # 嚴禁在計算 pct_change() 前對核心美股價格做 ffill()，避免缺值產生 0.00% 偽平盤
            if "usdtwd_close" in price.columns:
                price["usdtwd_close"] = price["usdtwd_close"].ffill()

            features = pd.DataFrame(index=price.index)
            for src_col, name in col_map.items():
                if src_col in price.columns:
                    if name == "vix_close":
                        features[name] = price[src_col]
                        features["vix_chg"] = price[src_col].diff()
                    else:
                        features[name] = price[src_col].pct_change(fill_method=None) * 100.0

            # 只要 ^SOX、TSM 或 NVDA 其中之一有有效報酬率即保留該交易日
            req_ret_cols = [c for c in ["sox_ret", "tsm_ret", "nvda_ret"] if c in features.columns]
            if req_ret_cols:
                features = features.dropna(subset=req_ret_cols, how="all")

            valid_us = features[features.index <= pd.to_datetime(target_date)].copy()

            if valid_us.empty:
                return pd.DataFrame(), target_date, "無有效美股/匯率數據"

            # 僅當主要美股與波動率同時完全無任何波動 (全部接近 0 或 NaN) 時，才視為尚未更新之暫態列
            actual_idx = len(valid_us) - 1
            while actual_idx > 0:
                row = valid_us.iloc[actual_idx]
                sox_v = abs(float(row["sox_ret"])) if pd.notna(row.get("sox_ret")) else 0.0
                tsm_v = abs(float(row["tsm_ret"])) if pd.notna(row.get("tsm_ret")) else 0.0
                nvda_v = abs(float(row["nvda_ret"])) if pd.notna(row.get("nvda_ret")) else 0.0
                vix_v = abs(float(row["vix_chg"])) if pd.notna(row.get("vix_chg")) else 0.0
                is_stale = (sox_v < 1e-6 and tsm_v < 1e-6 and nvda_v < 1e-6 and vix_v < 1e-6)
                if not is_stale:
                    break
                actual_idx -= 1

            matched_us = valid_us.iloc[: actual_idx + 1].copy()
            matched_us = matched_us.ffill().fillna(0.0)

            # =====================================================================
            # 美股 24/5 全時段即時報價覆寫（正規盤 + 夜盤 + 盤前；僅於預測當日或未來交易日時啟用，絕不寫入歷史 Parquet）：
            # 1. 美股正規盤交易中 (LIVE_REGULAR) -> 擷取盤中即時報價
            # 2. 美股夜盤 / 盤前時段 (LIVE_OVERNIGHT) -> 優先擷取 CNBC ExtendedMktQuote 與 Yahoo Finance 夜盤/盤前即時報價
            #    (費半指數休市時自動以 SOXX ETF 夜盤/盤前即時漲跌幅作為代理，S&P 500 以 @ES.1 期貨電子盤代理)
            # =====================================================================
            session_info = self.get_us_market_session_info()
            today_tw = session_info["now_tw"].date()
            fetch_time_hm = session_info["now_tw"].strftime("%H:%M")
            is_live_predict = (predict_date is not None and predict_date >= today_tw)

            self.last_us_live_meta = {
                "session_mode": "REGULAR_CLOSE",
                "sub_session": session_info.get("sub_session", "CLOSED"),
                "session_desc": session_info.get("desc", ""),
                "fetch_time_tw": session_info.get("fetch_time_tw", fetch_time_hm),
                "is_live": False,
                "ticker_sources": {},
            }

            if force_live or (allow_live and is_live_predict and session_info["mode"] in ("LIVE_REGULAR", "LIVE_OVERNIGHT")):
                inc_ext = bool(session_info["include_extended"]) if not force_live else (session_info["mode"] != "LIVE_REGULAR")
                sub_sess = str(session_info.get("sub_session", "OVERNIGHT"))
                sess_tag_zh = (
                    "夜盤即時" if sub_sess == "OVERNIGHT"
                    else ("盤前即時" if sub_sess == "PREMARKET"
                          else ("盤後即時" if sub_sess == "POSTMARKET"
                                else ("盤中即時" if sub_sess == "REGULAR" else "延長即時")))
                )
                cnbc_live = self.fetch_cnbc_us_snapshot(include_extended=inc_ext)
                # 延長時段（特別是 Blue Ocean 24/5 夜盤）一次批次呼叫 Yahoo Finance v7/finance/quote，
                # 避免 CNBC ExtendedMktQuote 在夜盤時段只回傳凍結的 POST_MKT 盤後收盤價而遮蔽真正夜盤報價！
                yf_v7_batch = (
                    self.fetch_yf_v7_quotes_batch(["TSM", "NVDA", "SOXX", "TWD=X", "^VIX", "ES=F"])
                    if inc_ext
                    else {}
                )

                live_row = matched_us.iloc[-1].copy()
                live_date = session_info["now_et"].date()

                updated_any = False
                ext_hits = []
                ticker_sources: Dict[str, str] = {}

                # (1) USD/TWD 匯率（外匯 24/5 即時）
                fx_info = cnbc_live.get("usdtwd_close")
                yf_fx_rec = yf_v7_batch.get("TWD=X", {})
                if fx_info and pd.notna(fx_info.get("chg_pct")):
                    live_row["usdtwd_ret"] = round(float(fx_info["chg_pct"]), 4)
                    updated_any = True
                    ticker_sources["usdtwd_ret"] = f"⚡ 即時匯率 (CNBC {fetch_time_hm})"
                elif pd.notna(yf_fx_rec.get("reg_chg_pct", np.nan)):
                    live_row["usdtwd_ret"] = round(float(yf_fx_rec["reg_chg_pct"]), 4)
                    updated_any = True
                    ticker_sources["usdtwd_ret"] = f"⚡ 即時匯率 (YF {fetch_time_hm})"
                else:
                    fb_fx = self.fetch_web_fallback_stock_return("TWD=X", include_extended=inc_ext)
                    if fb_fx is not None:
                        live_row["usdtwd_ret"] = fb_fx
                        updated_any = True
                        ticker_sources["usdtwd_ret"] = f"⚡ 即時匯率 (YF {fetch_time_hm})"
                    else:
                        ticker_sources["usdtwd_ret"] = f"前收 ({matched_us.index[-1].date()})"

                # (2) TSM 與 NVDA（24H 夜盤 Blue Ocean + 盤前 + 盤後 + 正規盤）
                for c_key, feat_col, yf_tk in [
                    ("tsm_close", "tsm_ret", "TSM"),
                    ("nvda_close", "nvda_ret", "NVDA"),
                ]:
                    info = cnbc_live.get(c_key)
                    if inc_ext:
                        if sub_sess == "OVERNIGHT":
                            # 夜盤時段 (美東 20:00~04:00)：Yahoo Finance (Blue Ocean ATS) 為唯一真實夜盤報價源，優先讀取！
                            yf_ext_ret, yf_lbl = self.fetch_yf_overnight_return(
                                yf_tk, include_extended=True, prefer_session="OVERNIGHT", v7_cache=yf_v7_batch
                            )
                            if yf_ext_ret is not None:
                                live_row[feat_col] = yf_ext_ret
                                updated_any = True
                                ext_hits.append(yf_tk)
                                ticker_sources[feat_col] = f"⚡ {yf_lbl} ({fetch_time_hm})"
                            elif info and info.get("is_extended") and pd.notna(info.get("chg_pct")):
                                # 夜盤暫無報價時才退回 CNBC 盤後收盤，並明確標註為盤後而非夜盤即時
                                live_row[feat_col] = round(float(info["chg_pct"]), 4)
                                updated_any = True
                                _ext_t = info.get("ext_type") or "盤後"
                                ticker_sources[feat_col] = f"CNBC{_ext_t}收盤(夜盤無報價 {fetch_time_hm})"
                            else:
                                fb_ext = self.fetch_web_fallback_stock_return(yf_tk, include_extended=True)
                                if fb_ext is not None:
                                    live_row[feat_col] = fb_ext
                                    updated_any = True
                                    ext_hits.append(yf_tk)
                                    ticker_sources[feat_col] = f"⚡ {sess_tag_zh} (備援 {fetch_time_hm})"
                                elif info and pd.notna(info.get("chg_pct")):
                                    live_row[feat_col] = round(float(info["chg_pct"]), 4)
                                    updated_any = True
                                    ticker_sources[feat_col] = f"CNBC收盤 ({info.get('date', live_date)})"
                                else:
                                    ticker_sources[feat_col] = f"前收 ({matched_us.index[-1].date()})"
                        else:
                            # 盤前 (PREMARKET) / 盤後 (POSTMARKET)：優先取 Yahoo v7 即時或 CNBC ExtendedMktQuote
                            yf_ext_ret, yf_lbl = self.fetch_yf_overnight_return(
                                yf_tk, include_extended=True, prefer_session=sub_sess, v7_cache=yf_v7_batch
                            )
                            if yf_ext_ret is not None:
                                live_row[feat_col] = yf_ext_ret
                                updated_any = True
                                ext_hits.append(yf_tk)
                                ticker_sources[feat_col] = f"⚡ {yf_lbl} ({fetch_time_hm})"
                            elif info and info.get("is_extended") and pd.notna(info.get("chg_pct")):
                                live_row[feat_col] = round(float(info["chg_pct"]), 4)
                                updated_any = True
                                ext_hits.append(yf_tk)
                                ticker_sources[feat_col] = f"⚡ {sess_tag_zh} (CNBC {fetch_time_hm})"
                            else:
                                fb_ext = self.fetch_web_fallback_stock_return(yf_tk, include_extended=True)
                                if fb_ext is not None:
                                    live_row[feat_col] = fb_ext
                                    updated_any = True
                                    ext_hits.append(yf_tk)
                                    ticker_sources[feat_col] = f"⚡ {sess_tag_zh} (備援 {fetch_time_hm})"
                                elif info and pd.notna(info.get("chg_pct")):
                                    live_row[feat_col] = round(float(info["chg_pct"]), 4)
                                    updated_any = True
                                    ticker_sources[feat_col] = f"CNBC收盤 ({info.get('date', live_date)})"
                                else:
                                    ticker_sources[feat_col] = f"前收 ({matched_us.index[-1].date()})"
                    else:
                        if info and pd.notna(info.get("chg_pct")):
                            live_row[feat_col] = round(float(info["chg_pct"]), 4)
                            updated_any = True
                            ticker_sources[feat_col] = f"⚡ {sess_tag_zh} (CNBC {fetch_time_hm})"
                        else:
                            fb_ret = self.fetch_web_fallback_stock_return(yf_tk, include_extended=False)
                            if fb_ret is not None:
                                live_row[feat_col] = fb_ret
                                updated_any = True
                                ticker_sources[feat_col] = f"⚡ {sess_tag_zh} (YF {fetch_time_hm})"
                            else:
                                ticker_sources[feat_col] = f"前收 ({matched_us.index[-1].date()})"

                # (3) 費半指數 ^SOX（正規盤直接抓 .SOX；夜盤/盤前/盤後時段因指數休市，自動以 SOXX ETF 即時漲跌幅代理）
                sox_info = cnbc_live.get("sox_close")
                if inc_ext:
                    soxx_info = cnbc_live.get("soxx_proxy")
                    if sub_sess == "OVERNIGHT":
                        # 夜盤時段優先取 Yahoo Finance (Blue Ocean ATS) 之 SOXX 夜盤即時報價
                        yf_soxx_ret, yf_soxx_lbl = self.fetch_yf_overnight_return(
                            "SOXX", include_extended=True, prefer_session="OVERNIGHT", v7_cache=yf_v7_batch
                        )
                        if yf_soxx_ret is not None:
                            live_row["sox_ret"] = yf_soxx_ret
                            updated_any = True
                            ext_hits.append("SOXX→SOX")
                            ticker_sources["sox_ret"] = f"⚡ {yf_soxx_lbl} (SOXX代理 {fetch_time_hm})"
                        elif soxx_info and soxx_info.get("is_extended") and pd.notna(soxx_info.get("chg_pct")):
                            live_row["sox_ret"] = round(float(soxx_info["chg_pct"]), 4)
                            updated_any = True
                            ticker_sources["sox_ret"] = f"CNBC SOXX盤後(夜盤無報價 {fetch_time_hm})"
                        elif sox_info and pd.notna(sox_info.get("chg_pct")):
                            live_row["sox_ret"] = round(float(sox_info["chg_pct"]), 4)
                            updated_any = True
                            ticker_sources["sox_ret"] = f"SOX前收 ({sox_info.get('date', live_date)})"
                        else:
                            ticker_sources["sox_ret"] = f"SOX前收 ({matched_us.index[-1].date()})"
                    else:
                        yf_soxx_ret, yf_soxx_lbl = self.fetch_yf_overnight_return(
                            "SOXX", include_extended=True, prefer_session=sub_sess, v7_cache=yf_v7_batch
                        )
                        if yf_soxx_ret is not None:
                            live_row["sox_ret"] = yf_soxx_ret
                            updated_any = True
                            ext_hits.append("SOXX→SOX")
                            ticker_sources["sox_ret"] = f"⚡ {yf_soxx_lbl} (SOXX代理 {fetch_time_hm})"
                        elif soxx_info and soxx_info.get("is_extended") and pd.notna(soxx_info.get("chg_pct")):
                            live_row["sox_ret"] = round(float(soxx_info["chg_pct"]), 4)
                            updated_any = True
                            ext_hits.append("SOXX→SOX")
                            ticker_sources["sox_ret"] = f"⚡ {sess_tag_zh} (SOXX代理 CNBC {fetch_time_hm})"
                        elif sox_info and pd.notna(sox_info.get("chg_pct")):
                            live_row["sox_ret"] = round(float(sox_info["chg_pct"]), 4)
                            updated_any = True
                            ticker_sources["sox_ret"] = f"SOX前收 ({sox_info.get('date', live_date)})"
                        else:
                            ticker_sources["sox_ret"] = f"SOX前收 ({matched_us.index[-1].date()})"
                else:
                    if sox_info and pd.notna(sox_info.get("chg_pct")):
                        live_row["sox_ret"] = round(float(sox_info["chg_pct"]), 4)
                        updated_any = True
                        ticker_sources["sox_ret"] = f"⚡ {sess_tag_zh} (CNBC {fetch_time_hm})"
                    else:
                        fb_sox = self.fetch_web_fallback_stock_return("^SOX", include_extended=False)
                        if fb_sox is not None:
                            live_row["sox_ret"] = fb_sox
                            updated_any = True
                            ticker_sources["sox_ret"] = f"⚡ {sess_tag_zh} (YF {fetch_time_hm})"
                        else:
                            ticker_sources["sox_ret"] = f"前收 ({matched_us.index[-1].date()})"

                # (4) S&P 500（夜盤/盤前優先以 @ES.1 期貨電子盤代理）
                spx_info = cnbc_live.get("sp500_close")
                if inc_ext:
                    es_info = cnbc_live.get("es_fut_proxy")
                    if es_info and pd.notna(es_info.get("chg_pct")):
                        live_row["sp500_ret"] = round(float(es_info["chg_pct"]), 4)
                        updated_any = True
                        ext_hits.append("ES期貨")
                    elif spx_info and pd.notna(spx_info.get("chg_pct")):
                        live_row["sp500_ret"] = round(float(spx_info["chg_pct"]), 4)
                        updated_any = True
                elif spx_info and pd.notna(spx_info.get("chg_pct")):
                    live_row["sp500_ret"] = round(float(spx_info["chg_pct"]), 4)
                    updated_any = True

                # (5) VIX 即時點數與單日變動量 (ΔVIX)
                vix_info = cnbc_live.get("vix_close")
                if vix_info and pd.notna(vix_info.get("last")):
                    vix_last = float(vix_info["last"])
                    vix_prev = (
                        float(vix_info["prev"])
                        if pd.notna(vix_info.get("prev"))
                        else float(live_row.get("vix_close", vix_last))
                    )
                    live_row["vix_close"] = vix_last
                    live_row["vix_chg"] = round(vix_last - vix_prev, 4)
                    updated_any = True
                    ticker_sources["vix_chg"] = f"⚡ 即時 ΔVIX (CNBC {fetch_time_hm})"
                else:
                    ticker_sources["vix_chg"] = f"前收 ΔVIX ({matched_us.index[-1].date()})"

                if updated_any:
                    live_ts = pd.to_datetime(live_date).normalize()
                    matched_us.loc[live_ts] = live_row
                    matched_us = matched_us[~matched_us.index.duplicated(keep="last")].sort_index()
                    ext_tag = f"｜夜盤/盤前即時: {','.join(ext_hits)}" if (inc_ext and ext_hits) else ""
                    msg = f"⚡ 即時報價 [{session_info['desc']}{ext_tag}]"
                    self.last_us_live_meta = {
                        "session_mode": session_info["mode"],
                        "sub_session": sub_sess,
                        "session_desc": session_info["desc"],
                        "fetch_time_tw": session_info["fetch_time_tw"],
                        "is_live": True,
                        "ext_hits": ext_hits,
                        "ticker_sources": ticker_sources,
                    }
                    return matched_us, live_date, msg

            # 檢驗最後一筆美股資料：若 TSM、NVDA 或 SOX 尚未更新 (NaN) 或呈現 0 波動偽平盤，立即啟動網路檢索補齊真實單日報酬率
            if not matched_us.empty:
                last_dt = matched_us.index[-1]
                is_recent_day = (today_tw - last_dt.date()).days <= 4
                if is_recent_day:
                    for col_name, web_tk in [("tsm_ret", "TSM"), ("nvda_ret", "NVDA"), ("sox_ret", "^SOX")]:
                        if col_name in matched_us.columns:
                            cur_v = matched_us.loc[last_dt, col_name]
                            if pd.isna(cur_v) or abs(float(cur_v)) < 1e-5:
                                web_ret = self.fetch_web_fallback_stock_return(web_tk, include_extended=False)
                                if web_ret is not None:
                                    matched_us.loc[last_dt, col_name] = web_ret

            latest_us_date = matched_us.index[-1].date()

            msg = (
                f"正常取得 ({latest_us_date})"
                if latest_us_date == target_date
                else f"原日前推至有效交易日 ({latest_us_date})"
            )
            return matched_us, latest_us_date, msg

        except Exception as e:
            return pd.DataFrame(), target_date, f"擷取異常: {str(e)}"

    def fetch_historical_training_and_verification_data(
        self, target_date: datetime.date, exact_train_days: int = 1200
    ) -> pd.DataFrame:
        """抓取 1200 個台股真實交易日樣本（含近月台指期日盤/盤後夜盤、期現貨價差率、技術分析均線虛擬變數、VIX變動與國安基金虛擬變數）"""
        try:
            calendar_days = int(exact_train_days * 1.65) + 60
            start_date_obj = target_date - datetime.timedelta(days=calendar_days)
            start_d = start_date_obj.strftime("%Y-%m-%d")
            # 額外往前多抓 220 個日曆日 (~150 交易日) 供 MA60 與 MA125 期初完整暖機，優先由本地 Parquet 秒載並增量補齊
            yf_warmup_start_obj = start_date_obj - datetime.timedelta(days=220)
            yf_df = self.fetch_yf_market_parquet(yf_warmup_start_obj, target_date)
            if yf_df.empty:
                return pd.DataFrame()

            twii_open = yf_df["TWII_Open"] if "TWII_Open" in yf_df.columns else pd.Series(dtype=float)
            twii_high = yf_df["TWII_High"] if "TWII_High" in yf_df.columns else pd.Series(dtype=float)
            twii_low = yf_df["TWII_Low"] if "TWII_Low" in yf_df.columns else pd.Series(dtype=float)
            twii_close = yf_df["TWII_Close"] if "TWII_Close" in yf_df.columns else pd.Series(dtype=float)

            usdtwd_close = yf_df["usdtwd_close"] if "usdtwd_close" in yf_df.columns else pd.Series(dtype=float)
            sox_close = yf_df["sox_close"] if "sox_close" in yf_df.columns else pd.Series(dtype=float)
            tsm_close = yf_df["tsm_close"] if "tsm_close" in yf_df.columns else pd.Series(dtype=float)
            nvda_close = yf_df["nvda_close"] if "nvda_close" in yf_df.columns else pd.Series(dtype=float)
            vix_close = yf_df["vix_close"] if "vix_close" in yf_df.columns else pd.Series(dtype=float)

            tw_raw = pd.DataFrame({
                "TWII_Open": twii_open,
                "TWII_High": twii_high,
                "TWII_Low": twii_low,
                "TWII_Close": twii_close,
            }).dropna(subset=["TWII_Open", "TWII_Close"])

            if hasattr(tw_raw.index, "tz") and tw_raw.index.tz is not None:
                tw_raw.index = tw_raw.index.tz_convert("Asia/Taipei").tz_localize(None)
            tw_raw.index = pd.to_datetime([d.date() for d in tw_raw.index])
            tw_raw = tw_raw[~tw_raw.index.duplicated(keep="last")].sort_index()
            # 保留完整暖機期間之加權指數收盤價序列，供 MA60 / MA125 精準計算（嚴格截斷至 target_date）
            twii_close_warmup = tw_raw.loc[tw_raw.index <= pd.to_datetime(target_date), "TWII_Close"].copy()

            # 建立完整預期台股交易日曆，避免 Yahoo Finance 漏失特定台股交易日 (如 2026-11-16)
            expected_tw_dates = []
            curr_cal = start_date_obj
            while curr_cal <= target_date:
                if curr_cal.weekday() < 5 and curr_cal not in TW_HOLIDAYS_MAP:
                    expected_tw_dates.append(pd.to_datetime(curr_cal))
                curr_cal += datetime.timedelta(days=1)

            tw_calendar_dummy = pd.DataFrame(index=expected_tw_dates)

            # 2. 獲取台指期近月獨立日盤與盤後夜盤開盤/收盤價/結算價（傳入完整台股預期交易日曆，強制檢核並補齊所有營業日）
            txf_prices_df = self.fetch_txf_prices_historical_parquet(
                start_date_obj, target_date, tw_raw=tw_calendar_dummy
            )
            if not txf_prices_df.empty:
                txf_prices_df.index = pd.to_datetime(txf_prices_df.index).normalize()
                txf_prices_df = txf_prices_df[~txf_prices_df.index.duplicated(keep="last")].sort_index()

                union_idx = tw_raw.index.union(txf_prices_df.index).sort_values()
                union_idx = [
                    d for d in union_idx
                    if d.weekday() < 5 and d.date() not in TW_HOLIDAYS_MAP and start_date_obj <= d.date() <= target_date
                ]
                tw_raw = tw_raw.reindex(union_idx)
                tw_raw = tw_raw.join(txf_prices_df, how="left")

                tw_raw["TWII_Open"] = tw_raw["TWII_Open"].fillna(tw_raw["TXF_Open"])
                tw_raw["TWII_High"] = tw_raw["TWII_High"].fillna(tw_raw["TXF_High"])
                tw_raw["TWII_Low"] = tw_raw["TWII_Low"].fillna(tw_raw["TXF_Low"])
                tw_raw["TWII_Close"] = tw_raw["TWII_Close"].fillna(tw_raw["TXF_Close"])

                tw_raw["TXF_Open"] = tw_raw["TXF_Open"].fillna(tw_raw["TWII_Open"])
                tw_raw["TXF_High"] = tw_raw["TXF_High"].fillna(tw_raw["TWII_High"])
                tw_raw["TXF_Low"] = tw_raw["TXF_Low"].fillna(tw_raw["TWII_Low"])
                tw_raw["TXF_Close"] = tw_raw["TXF_Close"].fillna(tw_raw["TWII_Close"])
                tw_raw["TXF_Settle"] = tw_raw["TXF_Settle"].fillna(tw_raw["TXF_Close"])
                tw_raw["TXF_Volume"] = tw_raw["TXF_Volume"].fillna(0.0)

                tw_raw["TXF_AH_Open"] = tw_raw.get("TXF_AH_Open", tw_raw["TXF_Open"]).fillna(tw_raw["TXF_Open"])
                tw_raw["TXF_AH_High"] = tw_raw.get("TXF_AH_High", tw_raw["TXF_High"]).fillna(tw_raw["TXF_High"])
                tw_raw["TXF_AH_Low"] = tw_raw.get("TXF_AH_Low", tw_raw["TXF_Low"]).fillna(tw_raw["TXF_Low"])
                tw_raw["TXF_AH_Close"] = tw_raw.get("TXF_AH_Close", tw_raw["TXF_Close"]).fillna(tw_raw["TXF_Close"])
                tw_raw["TXF_AH_Volume"] = tw_raw.get("TXF_AH_Volume", pd.Series(0.0, index=tw_raw.index)).fillna(0.0)
                tw_raw["txf_ah_ret"] = tw_raw.get("txf_ah_ret", pd.Series(0.0, index=tw_raw.index)).fillna(0.0)
                tw_raw = tw_raw.dropna(subset=["TWII_Open", "TWII_Close", "TXF_Open", "TXF_Close"])
            else:
                valid_tw_dates = [
                    d
                    for d in tw_raw.index
                    if d.weekday() < 5 and d.date() not in TW_HOLIDAYS_MAP and start_date_obj <= d.date() <= target_date
                ]
                tw_raw = tw_raw.loc[valid_tw_dates]
                st.warning("⚠️ 暫無法自期交所取得完整歷史期貨行情，已自動以加權指數行情備援。")
                tw_raw["TXF_Open"] = tw_raw["TWII_Open"]
                tw_raw["TXF_High"] = tw_raw["TWII_High"]
                tw_raw["TXF_Low"] = tw_raw["TWII_Low"]
                tw_raw["TXF_Close"] = tw_raw["TWII_Close"]
                tw_raw["TXF_Settle"] = tw_raw["TWII_Close"]
                tw_raw["TXF_Volume"] = 0.0
                tw_raw["TXF_AH_Open"] = tw_raw["TWII_Open"]
                tw_raw["TXF_AH_High"] = tw_raw["TWII_High"]
                tw_raw["TXF_AH_Low"] = tw_raw["TWII_Low"]
                tw_raw["TXF_AH_Close"] = tw_raw["TWII_Close"]
                tw_raw["TXF_AH_Volume"] = 0.0
                tw_raw["txf_ah_ret"] = 0.0

            # 美股與匯率獨立清理並對價格先做 ffill() 後再計算報酬率與 VIX 單日變動量
            fx_df = pd.DataFrame({"usdtwd_close": usdtwd_close}).dropna()
            if hasattr(fx_df.index, "tz") and fx_df.index.tz is not None:
                fx_df.index = fx_df.index.tz_convert("America/New_York").tz_localize(None)
            fx_df.index = pd.to_datetime([d.date() for d in fx_df.index])
            fx_df = fx_df[~fx_df.index.duplicated(keep="last")].sort_index()
            fx_df["usdtwd_ret"] = fx_df["usdtwd_close"].pct_change() * 100.0
            fx_df["usdtwd_ret"] = fx_df["usdtwd_ret"].ffill().fillna(0.0)

            us_mkt_close = pd.DataFrame({
                "sox_close": sox_close,
                "tsm_close": tsm_close,
                "nvda_close": nvda_close,
                "vix_close": vix_close,
            }).dropna(how="all")
            if hasattr(us_mkt_close.index, "tz") and us_mkt_close.index.tz is not None:
                us_mkt_close.index = us_mkt_close.index.tz_convert("America/New_York").tz_localize(None)
            us_mkt_close.index = pd.to_datetime([d.date() for d in us_mkt_close.index])
            us_mkt_close = us_mkt_close[~us_mkt_close.index.duplicated(keep="last")].sort_index()

            # 修正前（易產生偽平盤）：
            # us_mkt_close = us_mkt_close.dropna(subset=["sox_close", "tsm_close", "nvda_close"], how="all")
            # us_mkt_close = us_mkt_close.ffill()
            # us_raw["tsm_ret"] = us_mkt_close["tsm_close"].pct_change() * 100.0

            # 修正後（先以 fill_method=None 算真實波動，最末日缺漏先走網路即時備援，再以報酬率前向填補）：
            us_mkt_close = us_mkt_close.dropna(how="all")

            us_raw = pd.DataFrame(index=us_mkt_close.index)
            us_raw["sox_ret"] = us_mkt_close["sox_close"].pct_change(fill_method=None) * 100.0
            us_raw["tsm_ret"] = us_mkt_close["tsm_close"].pct_change(fill_method=None) * 100.0
            us_raw["nvda_ret"] = us_mkt_close["nvda_close"].pct_change(fill_method=None) * 100.0
            us_raw["vix_close"] = us_mkt_close["vix_close"]
            us_raw["vix_chg"] = us_mkt_close["vix_close"].diff()

            # 若最末一筆為近期交易日且 TSM / NVDA / SOX 尚未更新 (NaN) 或為 0.00%，先啟動網路即時檢索補齊
            if not us_raw.empty:
                last_us_idx = us_raw.index[-1]
                if (get_tw_now().date() - last_us_idx.date()).days <= 4:
                    for col_name, web_tk in [("tsm_ret", "TSM"), ("nvda_ret", "NVDA"), ("sox_ret", "^SOX")]:
                        cur_v = us_raw.loc[last_us_idx, col_name]
                        if pd.isna(cur_v) or abs(float(cur_v)) < 1e-5:
                            web_ret = self.fetch_web_fallback_stock_return(web_tk)
                            if web_ret is not None:
                                us_raw.loc[last_us_idx, col_name] = web_ret

            # 歷史偶發缺漏再以報酬率前向填補，杜絕 0% 偽平盤
            us_raw = us_raw.ffill().fillna(0.0)
            
            aligned_rows = []
            for dt in tw_raw.index:
                # 跨時區精準對齊：台灣交易日 dt (T) 早上開盤前已收盤之最新美股為 < dt (即 T-1 美股交易日，台灣時間 T 日凌晨 04:00 收盤)
                matched_us = us_raw[us_raw.index < dt]
                matched_fx = fx_df[fx_df.index < dt]
                if matched_us.empty:
                    matched_us = us_raw[us_raw.index <= dt]
                if matched_fx.empty:
                    matched_fx = fx_df[fx_df.index <= dt]
                if not matched_us.empty:
                    last_us = matched_us.iloc[-1]
                    tw_row = tw_raw.loc[dt]
                    last_us_dt = matched_us.index[-1].date()
                    fx_ret_val = (
                        float(matched_fx.iloc[-1]["usdtwd_ret"])
                        if not matched_fx.empty
                        else 0.0
                    )

                    aligned_rows.append({
                        "date": dt,
                        "TWII_Open": float(tw_row["TWII_Open"]),
                        "TWII_High": float(tw_row["TWII_High"]),
                        "TWII_Low": float(tw_row["TWII_Low"]),
                        "TWII_Close": float(tw_row["TWII_Close"]),
                        "TXF_Open": float(tw_row["TXF_Open"]),
                        "TXF_High": float(tw_row.get("TXF_High", tw_row["TXF_Open"])),
                        "TXF_Low": float(tw_row.get("TXF_Low", tw_row["TXF_Close"])),
                        "TXF_Close": float(tw_row["TXF_Close"]),
                        "TXF_Settle": float(tw_row.get("TXF_Settle", tw_row["TXF_Close"])),
                        "TXF_Volume": float(tw_row.get("TXF_Volume", 0.0)),
                        "TXF_AH_Open": float(tw_row.get("TXF_AH_Open", tw_row["TXF_Open"])),
                        "TXF_AH_High": float(tw_row.get("TXF_AH_High", tw_row["TXF_High"])),
                        "TXF_AH_Low": float(tw_row.get("TXF_AH_Low", tw_row["TXF_Low"])),
                        "TXF_AH_Close": float(tw_row.get("TXF_AH_Close", tw_row["TXF_Close"])),
                        "TXF_AH_Volume": float(tw_row.get("TXF_AH_Volume", 0.0)),
                        "txf_ah_ret": float(tw_row.get("txf_ah_ret", 0.0)),
                        "usdtwd_ret": fx_ret_val,
                        "sox_ret": float(last_us["sox_ret"]),
                        "tsm_ret": float(last_us["tsm_ret"]),
                        "nvda_ret": float(last_us.get("nvda_ret", 0.0)),
                        "vix_close": float(last_us["vix_close"]),
                        "vix_chg": float(last_us.get("vix_chg", 0.0)),
                        "nsf_active": float(check_is_nsf_active(dt.date())),
                        "us_date": last_us_dt,
                        "us_event": US_MACRO_EVENTS_MAP.get(last_us_dt, ""),
                    })

            if not aligned_rows:
                return pd.DataFrame()

            full_df = pd.DataFrame(aligned_rows).set_index("date").sort_index()
            full_df = full_df[
                full_df.index <= pd.to_datetime(target_date)
            ].copy()

            full_df["prev_twii_close"] = full_df["TWII_Close"].shift(1)
            full_df["gap_ret"] = (
                (full_df["TWII_Open"] - full_df["prev_twii_close"])
                / full_df["prev_twii_close"]
            ) * 100.0

            # 修正第 10 個解釋變數【期現貨價差率】：([預測日近月台指期夜盤收盤價] - [預測日前一交易日台灣加權指數收盤價]) / [預測日前一交易日台灣加權指數收盤價]
            # 預測日夜盤於日盤開盤前已結束；若無法正常取得則以前一交易日數據取代 (ffill)
            ah_close_clean = full_df["TXF_AH_Close"].replace(0, np.nan).ffill().bfill()
            full_df["basis_ret"] = (
                (ah_close_clean - full_df["prev_twii_close"])
                / full_df["prev_twii_close"]
            ) * 100.0
            full_df["basis_ret"] = full_df["basis_ret"].ffill().bfill().fillna(0.0)

            # 修正第 11 個解釋變數【預測日近月台指期夜盤的報酬率】：(TXF_AH_Close - TXF_AH_Open) / TXF_AH_Open
            # 若無法正常取得則以前一交易日數據取代 (ffill)
            ah_open_clean = full_df["TXF_AH_Open"].replace(0, np.nan).ffill().bfill()
            full_df["txf_ah_ret"] = (
                (ah_close_clean - ah_open_clean)
                / ah_open_clean
            ) * 100.0
            full_df["txf_ah_ret"] = full_df["txf_ah_ret"].ffill().bfill().fillna(0.0)
            
            # --- 技術分析均線指標計算區塊 (供 T-1 虛擬變數使用；併入前期暖機序列確保 MA60 / MA125 期初完整計算) ---
            twii_close_for_ma = full_df["TWII_Close"].combine_first(twii_close_warmup).sort_index()
            ma60_series = twii_close_for_ma.rolling(60, min_periods=1).mean().reindex(full_df.index)
            ma125_series = twii_close_for_ma.rolling(125, min_periods=1).mean().reindex(full_df.index)
            full_df["ma60_bias_pct"] = (
                (full_df["TWII_Close"] - ma60_series)
                / ma60_series
            ) * 100.0
            full_df["ma125_bias_pct"] = (
                (full_df["TWII_Close"] - ma125_series)
                / ma125_series
            ) * 100.0
            # 第 14 解釋變數 ma60_bias (虛擬變數)：if ma60_bias > 0 then 1 else 0
            full_df["ma60_bias"] = (full_df["ma60_bias_pct"] > 0).astype(float)
            # 第 15 解釋變數 ma125_bias (虛擬變數)：if ma125_bias > 0 then 1 else 0
            full_df["ma125_bias"] = (full_df["ma125_bias_pct"] > 0).astype(float)
            # 第 16 解釋變數 ma60_ma125 (虛擬變數)：if ma60 > ma125 then 1 else 0
            full_df["ma60_ma125"] = (ma60_series > ma125_series).astype(float)

            gap_up_filled = (full_df["gap_ret"] > 0) & (
                full_df["TWII_Low"] <= full_df["prev_twii_close"]
            )
            gap_down_filled = (full_df["gap_ret"] < 0) & (
                full_df["TWII_High"] >= full_df["prev_twii_close"]
            )
            full_df["gap_filled"] = gap_up_filled | gap_down_filled

            full_df["twii_ret"] = (
                (full_df["TWII_Close"] - full_df["prev_twii_close"])
                / full_df["prev_twii_close"]
            ) * 100.0
            full_df["ret_open_to_close"] = (
                (full_df["TWII_Close"] - full_df["TWII_Open"])
                / full_df["TWII_Open"]
            ) * 100.0
            full_df["txf_day_trade_ret"] = (
                (full_df["TXF_Close"] - full_df["TXF_Open"])
                / full_df["TXF_Open"]
            ) * 100.0

            full_df = full_df.dropna(subset=["TWII_Open", "TWII_Close", "TXF_Open", "TXF_Close", "prev_twii_close"])

            res_df = full_df.tail(exact_train_days).copy()
            res_df.index = pd.to_datetime(res_df.index).tz_localize(None)
            return res_df

        except Exception:
            return pd.DataFrame()


# -----------------------------------------------------------------------------
# 2. Logistic Regression 機率推論引擎 (16 大升級特徵變量版 - 含技術分析虛擬變數區塊)
# -----------------------------------------------------------------------------
_LR_INIT_PARAMS = inspect.signature(LogisticRegression.__init__).parameters
_LR_HAS_ALPHA = "alpha" in _LR_INIT_PARAMS
_LR_HAS_PENALTY = "penalty" in _LR_INIT_PARAMS
_LR_PENALTY_DEPRECATED = (
    _LR_HAS_PENALTY and _LR_INIT_PARAMS["penalty"].default == "deprecated"
)


def _build_logistic_regression(
    c_val: float = 1.0,
    class_weight=None,
    max_iter: int = 300,
    use_l1: bool = False,
) -> LogisticRegression:
    """
    跨版本相容建立 LogisticRegression：
    - scikit-learn >= 1.10：penalty 已移除、C 已棄用，改用 l1_ratio + alpha(=1/C) + solver="auto"
    - scikit-learn 1.8 ~ 1.9：penalty 已棄用，改用 l1_ratio + C
    - scikit-learn < 1.8：沿用傳統 penalty="l1"/l2 + C
    """
    c_f = float(c_val)
    if _LR_HAS_ALPHA:
        return LogisticRegression(
            l1_ratio=1.0 if use_l1 else 0.0,
            alpha=1.0 / c_f if c_f > 0 else 1.0,
            solver="auto",
            class_weight=class_weight,
            max_iter=max_iter,
        )
    if (not _LR_HAS_PENALTY) or _LR_PENALTY_DEPRECATED:
        return LogisticRegression(
            l1_ratio=1.0 if use_l1 else 0.0,
            solver="liblinear" if use_l1 else "lbfgs",
            C=c_f,
            class_weight=class_weight,
            max_iter=max_iter,
        )
    if use_l1:
        return LogisticRegression(
            penalty="l1",
            solver="liblinear",
            C=c_f,
            class_weight=class_weight,
            max_iter=max_iter,
        )
    return LogisticRegression(
        solver="lbfgs",
        C=c_f,
        class_weight=class_weight,
        max_iter=max_iter,
    )


class TaiexLogisticEngine:

    def __init__(
        self,
        transform_mode: str = "原始線性水準項",
        auto_select_features: bool = True,
        decay_half_life: Optional[float] = 135.0,
        label_horizon: int = 3,
    ):
        self.RAW_FEATURES = [
            "foreign_net",
            "sbl_5d_chg",
            "tx_oi_diff",
            "usdtwd_ret",
            "sox_ret",
            "tsm_ret",
            "nvda_ret",
            "vix_chg",
            "basis_ret",
            "txf_ah_ret",
            "ma60_bias",
            "ma125_bias",
            "ma60_ma125",
        ]
        self.ALL_FEATURES = [
            # --- 外資 5 日現貨＋借券正交籌碼面 (消除外資買賣超與借券賣出 5 日高度共線) ---
            "foreign_5d_net_flow",   # 1. 外資5日現貨＋借券綜合淨籌碼動能 (z_F5D - z_SBL5D)/√2
            "foreign_sbl_hedge_div", # 2. 外資現貨／借券避險背離度 (z_F5D + z_SBL5D)/√2 (r=0 正交)
            "tx_oi_diff",            # 3. 單日未平倉增減變動量 (ΔOI)
            # --- 匯率與美股半導體正交分解面 (核心動能 + 個股相對超額價差) ---
            "usdtwd_ret",            # 4. 美元兌台幣變動 (USD/TWD %)
            "us_semi_core",          # 5. 美股半導體核心動能 (0.50·SOX + 0.30·TSM + 0.20·NVDA)
            "tsm_sox_spread",        # 6. 台積電 ADR 相對費半超額價差 (TSM - SOX %)
            "nvda_sox_spread",       # 7. 輝達 AI 相對費半超額價差 (NVDA - SOX %)
            "vix_chg",               # 8. VIX 恐慌指數變動 (ΔVIX)
            # --- 期現貨與夜盤正交分解面 (剝離夜盤漲跌後之純期現貨結構價差) ---
            "basis_ex_ah_spread",    # 9. 純期現貨結構價差 (Basis - 夜盤漲跌幅 %)
            "txf_ah_ret",            # 10. 台指期盤後夜盤漲跌幅 (Night Session %)
            # --- 技術面均線合成架構分數 (3 項 0/1 共線虛擬變數合併為單一有序分數) ---
            "ma_trend_score",        # 11. 中長均線多空架構分數 ((ma60+ma125+ma60>125)/1.5 - 1, 介於 -1~+1)
        ]
        self.transform_mode = transform_mode
        self.VIF_THRESHOLD = 4.0

        self.default_raw_pair_scaler = {
            "foreign_net": {"mu": 0.0, "sigma": 450.0},
            "sbl_5d_chg": {"mu": 0.0, "sigma": 120000.0},
        }
        self.raw_pair_scaler = {k: dict(v) for k, v in self.default_raw_pair_scaler.items()}

        self.default_scaler = {
            "foreign_5d_net_flow": {"mu": 0.0, "sigma": 1.0},
            "foreign_sbl_hedge_div": {"mu": 0.0, "sigma": 1.0},
            "tx_oi_diff": {"mu": 0.0, "sigma": 3000.0},
            "usdtwd_ret": {"mu": 0.00, "sigma": 0.25},
            "us_semi_core": {"mu": 0.08, "sigma": 1.90},
            "tsm_sox_spread": {"mu": 0.05, "sigma": 1.40},
            "nvda_sox_spread": {"mu": 0.10, "sigma": 2.10},
            "vix_chg": {"mu": 0.00, "sigma": 1.80},
            "basis_ex_ah_spread": {"mu": -0.05, "sigma": 0.30},
            "txf_ah_ret": {"mu": 0.02, "sigma": 0.75},
            "ma_trend_score": {"mu": 0.0, "sigma": 1.0},
        }

        self.default_beta = {
            "foreign_5d_net_flow": 0.50,
            "foreign_sbl_hedge_div": 0.10,
            "tx_oi_diff": 0.35,
            "usdtwd_ret": -0.35,
            "us_semi_core": 0.75,
            "tsm_sox_spread": 0.30,
            "nvda_sox_spread": 0.20,
            "vix_chg": -0.25,
            "basis_ex_ah_spread": 0.20,
            "txf_ah_ret": 0.45,
            "ma_trend_score": 0.30,
        }
        self.default_intercept = 0.05

        self.active_scaler = {k: dict(v) for k, v in self.default_scaler.items()}
        self.active_beta = self.default_beta.copy()
        self.active_intercept = self.default_intercept
        self.best_c_param = 0.25
        self.auto_select_features = auto_select_features
        self.decay_half_life = decay_half_life
        self.label_horizon = max(1, int(label_horizon))
        self.selected_features = self.ALL_FEATURES.copy()
        self.eliminated_features = []
        self.full_13_accuracy = None
        self.fit_accuracy = None
        self.full_13_cv_logloss = None
        self.cv_logloss = None
        self.raw_vif_max = None
        self.ortho_vif_max = None
        self.final_vif_max = None
        self.feature_vifs: Dict[str, float] = {}
        self.fit_sample_size = 0
        self.in_sample_probs = []
        self.in_sample_df = pd.DataFrame()
        self.oof_probs = []
        self.oof_df = pd.DataFrame()

    @staticmethod
    def compute_directional_interaction(z1, z2):
        """
        【幾何共振項 (Directional Geometric Resonance)】：
        公式：sign(Z_1 + Z_2) * |Z_1 * Z_2|
        - 當兩因子同向看多 (Z_1 > 0, Z_2 > 0) 時為正值 (+)
        - 當兩因子同向看空 (Z_1 < 0, Z_2 < 0) 時為負值 (-)，徹底解決負負得正問題
        """
        return np.sign(z1 + z2) * np.abs(z1 * z2)

    def transform_oi_series(self, val_or_series):
        if "Signed-Log" in self.transform_mode:
            if isinstance(val_or_series, pd.Series):
                return np.sign(val_or_series) * np.log1p(np.abs(val_or_series))
            else:
                return float(
                    np.sign(val_or_series) * np.log1p(abs(val_or_series))
                )
        else:
            return val_or_series

    def transform_foreign_net_series(self, val_or_series):
        if "Signed-Log" in self.transform_mode:
            if isinstance(val_or_series, pd.Series):
                return np.sign(val_or_series) * np.log1p(np.abs(val_or_series))
            else:
                return float(
                    np.sign(val_or_series) * np.log1p(abs(val_or_series))
                )
        else:
            return val_or_series

    def transform_sbl_series(self, val_or_series):
        if "Signed-Log" in self.transform_mode:
            if isinstance(val_or_series, pd.Series):
                return np.sign(val_or_series) * np.log1p(np.abs(val_or_series))
            else:
                return float(
                    np.sign(val_or_series) * np.log1p(abs(val_or_series))
                )
        else:
            return val_or_series

    def compute_time_decay_weights(self, n_samples: int) -> Optional[np.ndarray]:
        """
        計算指數時間衰減樣本權重 (Exponential Time Decay sample_weight)：
        w_i = 0.5 ^ ((N - 1 - i) / half_life)，並正規化使均值為 1.0，
        以確保近期交易日具較高影響力，同時維持正則化強度 C 之尺度一致。
        """
        if self.decay_half_life is None or self.decay_half_life <= 0 or n_samples <= 1:
            return None
        ages = np.arange(n_samples - 1, -1, -1, dtype=float)
        weights = np.power(0.5, ages / float(self.decay_half_life))
        mean_w = float(np.mean(weights))
        return (weights / mean_w) if mean_w > 0 else None

    @staticmethod
    def _weighted_mean_std(
        series: pd.Series, weights: Optional[np.ndarray] = None
    ) -> Tuple[float, float]:
        vals = series.astype(float).values
        if weights is None or len(weights) != len(vals):
            mu = float(np.mean(vals))
            sigma = float(np.std(vals, ddof=1)) if len(vals) > 1 else 1.0
            return mu, (sigma if sigma > 1e-4 else 1.0)
        w_sum = float(np.sum(weights))
        if w_sum <= 0:
            return 0.0, 1.0
        mu = float(np.sum(weights * vals) / w_sum)
        var = float(np.sum(weights * ((vals - mu) ** 2)) / w_sum)
        sigma = float(np.sqrt(max(var, 0.0)))
        return mu, (sigma if sigma > 1e-4 else 1.0)

    @staticmethod
    def _weighted_mean_std_arr(
        vals: np.ndarray, weights: Optional[np.ndarray] = None
    ) -> Tuple[float, float]:
        if weights is None or len(weights) != len(vals):
            mu = float(np.mean(vals))
            sigma = float(np.std(vals, ddof=1)) if len(vals) > 1 else 1.0
            return mu, (sigma if sigma > 1e-4 else 1.0)
        w_sum = float(np.sum(weights))
        if w_sum <= 0:
            return 0.0, 1.0
        mu = float(np.sum(weights * vals) / w_sum)
        var = float(np.sum(weights * ((vals - mu) ** 2)) / w_sum)
        sigma = float(np.sqrt(max(var, 0.0)))
        return mu, (sigma if sigma > 1e-4 else 1.0)

    @staticmethod
    def _binary_log_loss(y_true: np.ndarray, probs: np.ndarray) -> float:
        p = np.clip(np.asarray(probs, dtype=np.float64), 1e-6, 1.0 - 1e-6)
        y = np.asarray(y_true, dtype=np.float64)
        return float(-np.mean(y * np.log(p) + (1.0 - y) * np.log(1.0 - p)))

    @staticmethod
    def compute_vif_values(X_mat: np.ndarray) -> np.ndarray:
        """
        計算矩陣各特徵之變異數膨脹因子 (VIF = diag(R^{-1}))：
        - VIF = 1 代表完全獨立無共線性；VIF > 4~5 代表存在顯著多重共線性
        - 內建零變異防護與微幅脊穩定項，確保奇異矩陣下不拋例外
        """
        n_rows, n_cols = X_mat.shape
        if n_cols <= 1 or n_rows <= 2:
            return np.ones(n_cols, dtype=np.float64)
        stds = np.std(X_mat, axis=0)
        valid_mask = stds > 1e-8
        vifs = np.ones(n_cols, dtype=np.float64)
        valid_idx = np.where(valid_mask)[0]
        if len(valid_idx) <= 1:
            return vifs
        sub = X_mat[:, valid_idx]
        corr = np.corrcoef(sub, rowvar=False)
        corr = np.nan_to_num(corr, nan=0.0, posinf=0.0, neginf=0.0)
        np.fill_diagonal(corr, 1.0)
        try:
            inv_corr = np.linalg.pinv(corr + 1e-6 * np.eye(len(valid_idx)))
            sub_vifs = np.maximum(1.0, np.diag(inv_corr))
            vifs[valid_idx] = np.minimum(sub_vifs, 99.9)
        except Exception:
            pass
        return vifs

    @classmethod
    def _derive_ortho_matrix(
        cls,
        raw13_mat: np.ndarray,
        f_mu: float,
        f_sig: float,
        sbl_mu: float,
        sbl_sig: float,
    ) -> np.ndarray:
        """
        將 13 欄原始特徵矩陣（順序對應 RAW_FEATURES）正交轉換為 11 欄低共線經濟特徵矩陣（對應 ALL_FEATURES）：
        - raw13 索引：0=foreign_net, 1=sbl_5d_chg, 2=tx_oi_diff, 3=usdtwd_ret,
                      4=sox_ret, 5=tsm_ret, 6=nvda_ret, 7=vix_chg, 8=basis_ret,
                      9=txf_ah_ret, 10=ma60_bias, 11=ma125_bias, 12=ma60_ma125
        """
        inv_sqrt2 = 0.7071067811865476
        z_f = (raw13_mat[:, 0] - f_mu) / (f_sig if f_sig > 1e-4 else 1.0)
        z_sbl = (raw13_mat[:, 1] - sbl_mu) / (sbl_sig if sbl_sig > 1e-4 else 1.0)

        foreign_5d_net_flow = (z_f - z_sbl) * inv_sqrt2
        foreign_sbl_hedge_div = (z_f + z_sbl) * inv_sqrt2
        tx_oi_diff = raw13_mat[:, 2]
        usdtwd_ret = raw13_mat[:, 3]
        sox = raw13_mat[:, 4]
        tsm = raw13_mat[:, 5]
        nvda = raw13_mat[:, 6]
        us_semi_core = 0.50 * sox + 0.30 * tsm + 0.20 * nvda
        tsm_sox_spread = tsm - sox
        nvda_sox_spread = nvda - sox
        vix_chg = raw13_mat[:, 7]
        basis_ex_ah_spread = raw13_mat[:, 8] - raw13_mat[:, 9]
        txf_ah_ret = raw13_mat[:, 9]
        ma_trend_score = (raw13_mat[:, 10] + raw13_mat[:, 11] + raw13_mat[:, 12]) / 1.5 - 1.0

        return np.column_stack([
            foreign_5d_net_flow,
            foreign_sbl_hedge_div,
            tx_oi_diff,
            usdtwd_ret,
            us_semi_core,
            tsm_sox_spread,
            nvda_sox_spread,
            vix_chg,
            basis_ex_ah_spread,
            txf_ah_ret,
            ma_trend_score,
        ]).astype(np.float64)

    def _transform_and_scale_from_train(
        self,
        raw13_mat: np.ndarray,
        tr_idx: np.ndarray,
        va_idx: np.ndarray,
        weights: Optional[np.ndarray],
    ) -> Tuple[np.ndarray, np.ndarray, Dict[str, Dict[str, float]], Dict[str, Dict[str, float]]]:
        """
        嚴格僅以訓練折 tr_idx 計算 (foreign_net, sbl_5d_chg) 正交化常模與 11 因子加權 Z-Score 常模，
        再套用至訓練折與驗證折，杜絕任何驗證折資訊洩漏。
        """
        f_mu, f_sig = self._weighted_mean_std_arr(raw13_mat[tr_idx, 0], weights)
        sbl_mu, sbl_sig = self._weighted_mean_std_arr(raw13_mat[tr_idx, 1], weights)
        pair_scaler = {
            "foreign_net": {"mu": f_mu, "sigma": f_sig},
            "sbl_5d_chg": {"mu": sbl_mu, "sigma": sbl_sig},
        }

        ortho_tr = self._derive_ortho_matrix(raw13_mat[tr_idx], f_mu, f_sig, sbl_mu, sbl_sig)
        ortho_va = self._derive_ortho_matrix(raw13_mat[va_idx], f_mu, f_sig, sbl_mu, sbl_sig)

        n_cols = len(self.ALL_FEATURES)
        X_tr_scaled = np.empty_like(ortho_tr, dtype=np.float64)
        X_va_scaled = np.empty_like(ortho_va, dtype=np.float64)
        scaler_dict: Dict[str, Dict[str, float]] = {}

        for j, col_name in enumerate(self.ALL_FEATURES):
            if col_name == "ma_trend_score":
                # 均線架構分數已在 [-1, +1] 對稱區間，維持原生尺度避免單邊行情標準差塌縮
                scaler_dict[col_name] = {"mu": 0.0, "sigma": 1.0}
                X_tr_scaled[:, j] = ortho_tr[:, j]
                X_va_scaled[:, j] = ortho_va[:, j]
            else:
                mu, sigma = self._weighted_mean_std_arr(ortho_tr[:, j], weights)
                scaler_dict[col_name] = {"mu": mu, "sigma": sigma}
                X_tr_scaled[:, j] = (ortho_tr[:, j] - mu) / sigma
                X_va_scaled[:, j] = (ortho_va[:, j] - mu) / sigma

        return X_tr_scaled, X_va_scaled, scaler_dict, pair_scaler

    def _build_purged_ts_splits(
        self,
        y_vec: np.ndarray,
        n_splits: int = 5,
        embargo: Optional[int] = None,
    ) -> List[Tuple[np.ndarray, np.ndarray]]:
        """
        建立 Purged Expanding-Window TimeSeriesSplit：
        - 驗證折之間嚴格照時間先後無重疊切分（覆蓋訓練集後半約 65% 期間）
        - 每個訓練折尾端扣除 embargo (= label_horizon) 個交易日，避免多日波段重疊標籤跨折洩漏
        """
        n_samples = len(y_vec)
        gap = max(1, int(self.label_horizon)) if embargo is None else max(0, int(embargo))
        min_train = max(35, min(int(round(n_samples * 0.35)), n_samples - 15))
        remain = n_samples - min_train
        if remain < 12:
            return []

        eff_splits = max(2, min(int(n_splits), remain // 8))
        edges = np.linspace(min_train, n_samples, eff_splits + 1, dtype=int)
        splits: List[Tuple[np.ndarray, np.ndarray]] = []
        for s_i in range(eff_splits):
            va_start = int(edges[s_i])
            va_end = int(edges[s_i + 1])
            tr_end = va_start - gap
            if tr_end < 25 or va_end <= va_start:
                continue
            tr_idx = np.arange(0, tr_end, dtype=int)
            va_idx = np.arange(va_start, va_end, dtype=int)
            if len(np.unique(y_vec[tr_idx])) < 2 or len(np.unique(y_vec[va_idx])) < 2:
                continue
            splits.append((tr_idx, va_idx))
        return splits

    def _build_walkforward_oof_probs(
        self,
        raw13_mat_all: np.ndarray,
        y_all: np.ndarray,
        fit_mask: np.ndarray,
        col_indices: List[int],
        c_val: float,
        class_weight,
        step_size: int = 15,
    ) -> Tuple[List[float], int]:
        """
        以 Expanding-Window Walk-Forward 方式產生訓練窗後半段之純折外機率 (OOF Probabilities)：
        - 每隔 step_size 交易日嚴格以過去樣本重新計算正交常模、Z-Score 與 Logistic 權重
        - 供 3×3 九宮格門檻／停損與 12 組聯合尋優使用，徹底消除雙重樣本內過擬合
        """
        n_all = len(y_all)
        gap = max(1, int(self.label_horizon))
        min_train = max(55, min(int(round(n_all * 0.30)), n_all - 40))
        if n_all - min_train < 40:
            return [], 0

        oof_list: List[float] = []
        start_pos = min_train
        eff_step = max(int(step_size), int(math.ceil((n_all - start_pos) / 28.0)))
        cur = start_pos
        while cur < n_all:
            nxt = min(n_all, cur + eff_step)
            tr_end = cur - gap
            tr_idx = np.where(fit_mask[: max(0, tr_end)])[0]
            va_idx = np.arange(cur, nxt, dtype=int)
            if len(tr_idx) >= 25 and len(np.unique(y_all[tr_idx])) >= 2:
                w_tr = self.compute_time_decay_weights(len(tr_idx))
                X_tr_s, X_va_s, _, _ = self._transform_and_scale_from_train(
                    raw13_mat_all, tr_idx, va_idx, w_tr
                )
                clf_wf = _build_logistic_regression(
                    c_val=c_val, class_weight=class_weight, max_iter=300, use_l1=False
                )
                clf_wf.fit(X_tr_s[:, col_indices], y_all[tr_idx], sample_weight=w_tr)
                blk_probs = clf_wf.predict_proba(X_va_s[:, col_indices])[:, 1]
                oof_list.extend([float(p) for p in blk_probs])
            else:
                base_p = float(np.mean(y_all[tr_idx])) if len(tr_idx) > 0 else 0.5
                oof_list.extend([base_p] * len(va_idx))
            cur = nxt

        return oof_list, start_pos

    def compute_orthogonal_values(self, raw_features: Dict[str, float]) -> Dict[str, float]:
        """將原始 13 項市場觀測特徵即時轉換為 11 項正交低共線因子數值（供推論與儀表板展示）"""
        raw_f = float(self.transform_foreign_net_series(float(raw_features.get("foreign_net", 0.0))))
        raw_sbl = float(self.transform_sbl_series(float(raw_features.get("sbl_5d_chg", 0.0))))
        raw_tx_diff = float(self.transform_oi_series(float(raw_features.get("tx_oi_diff", raw_features.get("tx_foreign_oi", 0.0)))))

        f_mu = self.raw_pair_scaler.get("foreign_net", {}).get("mu", 0.0)
        f_sig = self.raw_pair_scaler.get("foreign_net", {}).get("sigma", 450.0)
        sbl_mu = self.raw_pair_scaler.get("sbl_5d_chg", {}).get("mu", 0.0)
        sbl_sig = self.raw_pair_scaler.get("sbl_5d_chg", {}).get("sigma", 120000.0)

        inv_sqrt2 = 0.7071067811865476
        z_f = (raw_f - f_mu) / (f_sig if f_sig > 1e-4 else 1.0)
        z_sbl = (raw_sbl - sbl_mu) / (sbl_sig if sbl_sig > 1e-4 else 1.0)

        sox = float(raw_features.get("sox_ret", 0.0))
        tsm = float(raw_features.get("tsm_ret", 0.0))
        nvda = float(raw_features.get("nvda_ret", 0.0))
        basis = float(raw_features.get("basis_ret", 0.0))
        txf_ah = float(raw_features.get("txf_ah_ret", 0.0))
        ma60 = float(raw_features.get("ma60_bias", 0.0))
        ma125 = float(raw_features.get("ma125_bias", 0.0))
        ma60125 = float(raw_features.get("ma60_ma125", 0.0))

        return {
            "foreign_5d_net_flow": (z_f - z_sbl) * inv_sqrt2,
            "foreign_sbl_hedge_div": (z_f + z_sbl) * inv_sqrt2,
            "tx_oi_diff": raw_tx_diff,
            "usdtwd_ret": float(raw_features.get("usdtwd_ret", 0.0)),
            "us_semi_core": 0.50 * sox + 0.30 * tsm + 0.20 * nvda,
            "tsm_sox_spread": tsm - sox,
            "nvda_sox_spread": nvda - sox,
            "vix_chg": float(raw_features.get("vix_chg", 0.0)),
            "basis_ex_ah_spread": basis - txf_ah,
            "txf_ah_ret": txf_ah,
            "ma_trend_score": (ma60 + ma125 + ma60125) / 1.5 - 1.0,
        }

    def fit_model_on_sample(
        self,
        train_sample: pd.DataFrame,
        hist_twse: Optional[pd.DataFrame] = None,
        hist_taifex: Optional[pd.DataFrame] = None,
        hist_sbl: Optional[pd.DataFrame] = None,
    ) -> bool:
        """
        雙層降共線＋抗過擬合 Logistic 訓練引擎（對齊波段開盤進出場目標 TXF_Open_{t+h} > TXF_Open_t）：
        - 第一層（領域正交分解）：將 13 項原始特徵轉為 11 項低共線經濟因子
          1. 外資 5 日現貨買賣超 × 5 日借券賣出餘額變動 → 綜合淨籌碼動能 (r=0) 避險背離度
          2. 美股 SOX / TSM / NVDA → 半導體核心動能 + 台積電/輝達相對費半超額價差
          3. 期現貨價差率 × 台指期夜盤 → 夜盤漲跌幅 + 剝離夜盤後之純期現貨結構價差
          4. 三項 0/1 均線虛擬變數 → 單一有序「中長均線多空架構分數 (-1 ~ +1)」
        - 第二層（動態 VIF 守門員＋Purged TimeSeriesSplit CV Log-Loss）：
          自動偵測並逐一剔除殘餘跨組高共線變數 (VIF > 4.0)，搭配強正則化 C ∈ [0.02..1.0] 與 Walk-Forward OOF 機率。
        """
        if len(train_sample) < 40:
            return False

        self.fit_sample_size = len(train_sample)
        train_df = train_sample.copy()
        h_days = max(1, int(self.label_horizon))
        future_txf_open = train_df["TXF_Open"].shift(-h_days)
        valid_label_mask = future_txf_open.notna()
        train_df["y"] = (future_txf_open.fillna(train_df["TXF_Close"]) > train_df["TXF_Open"]).astype(int)
        
        X_raw = pd.DataFrame(index=train_df.index)

        # (A) 隔夜美股與匯率特徵 (已對齊 us_raw.index < dt，即台灣 T 日凌晨 04:00 剛收盤之 T-1 美股)
        for col in ["usdtwd_ret", "sox_ret", "tsm_ret", "nvda_ret", "vix_chg"]:
            if col in train_df.columns:
                X_raw[col] = train_df[col].ffill().bfill().fillna(0.0)
            else:
                X_raw[col] = 0.0

        # (B) 技術分析相關因子區塊：均線虛擬變數 (嚴格採用 T-1 前一交易日確立數據 .shift(1))
        for tw_lag_col in ["ma60_bias", "ma125_bias", "ma60_ma125"]:
            if tw_lag_col in train_df.columns:
                X_raw[tw_lag_col] = train_df[tw_lag_col].ffill().shift(1).bfill().fillna(0.0)
            else:
                X_raw[tw_lag_col] = 0.0

        # (B-2) 預測日 (T) 開盤前即已結束之夜盤特徵 (期現貨價差率、夜盤報酬率，不需 shift(1)，遇缺以前一交易日取代)
        for ah_col in ["basis_ret", "txf_ah_ret"]:
            if ah_col in train_df.columns:
                X_raw[ah_col] = train_df[ah_col].ffill().bfill().fillna(0.0)
            else:
                X_raw[ah_col] = 0.0

        # (C) 外資累計5日現貨買賣超金額 (T-1 ~ T-5，先於有效營業日序列計算 rolling(5).sum() 再 shift(1) 對齊訓練日)
        if (
            hist_twse is not None
            and not hist_twse.empty
            and "foreign_net" in hist_twse.columns
        ):
            twse_clean = hist_twse[~hist_twse.index.duplicated(keep="last")].copy()
            twse_clean.index = pd.to_datetime(twse_clean.index).normalize()
            twse_clean = twse_clean.sort_index()
            twse_valid_f = twse_clean["foreign_net"].dropna()
            f_cum5_full = twse_valid_f.rolling(5, min_periods=1).sum()
            union_twse_idx = f_cum5_full.index.union(train_df.index).sort_values()
            f_series = f_cum5_full.reindex(union_twse_idx).ffill().shift(1).reindex(train_df.index).bfill().fillna(0.0)
        else:
            f_series = pd.Series(0.0, index=train_df.index)

        # (D) 外資期指單日未平倉增減變動量 ΔOI (T-1)
        if (
            hist_taifex is not None
            and not hist_taifex.empty
            and "tx_foreign_oi" in hist_taifex.columns
        ):
            taifex_clean = hist_taifex[~hist_taifex.index.duplicated(keep="last")].sort_index()
            raw_tx_aligned = taifex_clean["tx_foreign_oi"].reindex(train_df.index).ffill()
            tx_diff_series = raw_tx_aligned.diff().shift(1).bfill().fillna(0.0)
        else:
            tx_diff_series = pd.Series(0.0, index=train_df.index)

        # (E) 過往5日整體借券賣出餘額變動 (張, T-1 減 T-6) — 先於含期初緩衝日之完整序列計算 diff(5)，再 shift(1) 對齊訓練日
        if (
            hist_sbl is not None
            and not hist_sbl.empty
            and "sbl_balance" in hist_sbl.columns
        ):
            sbl_clean = hist_sbl[~hist_sbl.index.duplicated(keep="last")].copy()
            sbl_clean.index = pd.to_datetime(sbl_clean.index).normalize()
            sbl_clean = sbl_clean.sort_index()
            union_sbl_idx = sbl_clean.index.union(train_df.index).sort_values()
            raw_sbl_full = sbl_clean["sbl_balance"].reindex(union_sbl_idx).ffill()
            sbl_5d_series = raw_sbl_full.diff(5).shift(1).reindex(train_df.index).bfill().fillna(0.0)
        else:
            sbl_5d_series = pd.Series(0.0, index=train_df.index)

        X_raw["foreign_net"] = self.transform_foreign_net_series(f_series)
        X_raw["tx_oi_diff"] = self.transform_oi_series(tx_diff_series)
        X_raw["sbl_5d_chg"] = self.transform_sbl_series(sbl_5d_series)

        X_raw = X_raw.dropna()
        y = train_df.loc[X_raw.index, "y"]
        y_all = y.values.astype(int)

        raw13_mat_all = X_raw[self.RAW_FEATURES].to_numpy(dtype=np.float64)
        fit_mask = valid_label_mask.loc[X_raw.index].values
        if int(fit_mask.sum()) < 30:
            fit_mask = np.ones(len(X_raw), dtype=bool)
        fit_idx = np.where(fit_mask)[0]
        all_rows_idx = np.arange(len(X_raw), dtype=int)

        raw13_mat_fit = raw13_mat_all[fit_mask]
        y_vec = y_all[fit_mask]
        sample_weights = self.compute_time_decay_weights(len(fit_idx))

        # 記錄原始 13 因子轉換前之最高 VIF，供與正交降共線後對照
        self.raw_vif_max = float(np.max(self.compute_vif_values(raw13_mat_fit)))

        # 全訓練窗正交化＋加權標準化（供最終推論模型配適與常模儲存）
        X_mat, X_mat_all, new_scaler, new_pair_scaler = self._transform_and_scale_from_train(
            raw13_mat_all, fit_idx, all_rows_idx, sample_weights
        )
        self.ortho_vif_max = float(np.max(self.compute_vif_values(X_mat)))

        feature_cols = self.ALL_FEATURES
        n_feats = len(feature_cols)

        # 建立 Purged TimeSeriesSplit 折組，且每折嚴格僅用 tr_idx 重新正交化與縮放，杜絕任何跨折洩漏
        ts_splits = self._build_purged_ts_splits(y_vec, n_splits=5, embargo=h_days)
        fold_cache = []
        for tr_idx, va_idx in ts_splits:
            w_tr = self.compute_time_decay_weights(len(tr_idx))
            X_tr_s, X_va_s, _, _ = self._transform_and_scale_from_train(
                raw13_mat_fit, tr_idx, va_idx, w_tr
            )
            fold_cache.append((X_tr_s, y_vec[tr_idx], w_tr, X_va_s, y_vec[va_idx]))

        def _eval_cv(col_idx: List[int], c_val: float, cw) -> Tuple[float, float]:
            """回傳 (折外 Purged CV Log-Loss, 折外準確率%)；若樣本過少無法切折則退回全樣本評估"""
            if not fold_cache:
                clf_fb = _build_logistic_regression(
                    c_val=c_val, class_weight=cw, max_iter=300, use_l1=False
                )
                clf_fb.fit(X_mat[:, col_idx], y_vec, sample_weight=sample_weights)
                p_fb = clf_fb.predict_proba(X_mat[:, col_idx])[:, 1]
                ll_fb = self._binary_log_loss(y_vec, p_fb)
                acc_fb = float(np.mean((p_fb >= 0.5).astype(int) == y_vec)) * 100.0
                return ll_fb, acc_fb

            oof_y_parts = []
            oof_p_parts = []
            for X_tr_s, y_tr_f, w_tr_f, X_va_s, y_va_f in fold_cache:
                clf_f = _build_logistic_regression(
                    c_val=c_val, class_weight=cw, max_iter=250, use_l1=False
                )
                clf_f.fit(X_tr_s[:, col_idx], y_tr_f, sample_weight=w_tr_f)
                p_va = clf_f.predict_proba(X_va_s[:, col_idx])[:, 1]
                oof_y_parts.append(y_va_f)
                oof_p_parts.append(p_va)
            y_oof_all = np.concatenate(oof_y_parts)
            p_oof_all = np.concatenate(oof_p_parts)
            ll_val = self._binary_log_loss(y_oof_all, p_oof_all)
            acc_val = float(np.mean((p_oof_all >= 0.5).astype(int) == y_oof_all)) * 100.0
            return ll_val, acc_val

        # 正則化強度強化至 C ∈ [0.02, 0.05, 0.1, 0.25, 0.5, 1.0]
        c_grid = [0.02, 0.05, 0.1, 0.25, 0.5, 1.0]
        all_idx = list(range(n_feats))

        # 先計算全 11 正交因子之 Purged CV Log-Loss 與折外準確率基準
        full_best_ll = float("inf")
        full_best_acc = 50.0
        full_best_c = 0.25
        full_best_cw = None
        for c_val in c_grid:
            for cw in [None, "balanced"]:
                ll_try, acc_try = _eval_cv(all_idx, c_val, cw)
                if (ll_try < full_best_ll - 1e-6) or (
                    abs(ll_try - full_best_ll) <= 1e-6 and c_val < full_best_c
                ):
                    full_best_ll = ll_try
                    full_best_acc = acc_try
                    full_best_c = c_val
                    full_best_cw = cw
        self.full_13_accuracy = full_best_acc
        self.full_13_cv_logloss = full_best_ll

        if self.auto_select_features:
            # =====================================================================
            # 【第二層：動態 VIF 守門員＋Purged CV Log-Loss 特徵篩選引擎】：
            # 1. 先對殘餘跨組高共線變數 (VIF > 4.0) 進行迭代剔除，產出低共線基底子集
            # 2. 自低共線基底出發做 RFE（C=0.25）與 L1 Lasso 產生 3~10 因子候選子集
            # 3. 以 Purged CV Log-Loss（附加高 VIF 懲罰項）選出兼顧低共線與最佳折外校準之子集與 C
            # =====================================================================
            candidate_subsets: List[List[int]] = []
            seen_subsets = set()

            def _add_candidate(idxs: List[int]) -> None:
                key = tuple(sorted(idxs))
                if 3 <= len(key) <= n_feats and key not in seen_subsets:
                    seen_subsets.add(key)
                    candidate_subsets.append(list(key))

            if fold_cache:
                X_rank, y_rank, w_rank = fold_cache[-1][0], fold_cache[-1][1], fold_cache[-1][2]
            else:
                X_rank, y_rank, w_rank = X_mat, y_vec, sample_weights

            # (0) 動態 VIF 迭代剪枝：若跨組殘餘 VIF > 4.0，從高 VIF 群組中剔除 |Beta| 較弱者
            vif_clean_idx = list(range(n_feats))
            while len(vif_clean_idx) > 3:
                cur_vifs = self.compute_vif_values(X_rank[:, vif_clean_idx])
                if float(np.max(cur_vifs)) <= self.VIF_THRESHOLD:
                    break
                clf_v = _build_logistic_regression(
                    c_val=0.25, class_weight=None, max_iter=200, use_l1=False
                )
                clf_v.fit(X_rank[:, vif_clean_idx], y_rank, sample_weight=w_rank)
                coefs_abs = np.abs(clf_v.coef_[0])
                high_vif_pos = [p_i for p_i, v_val in enumerate(cur_vifs) if v_val > self.VIF_THRESHOLD]
                drop_pos = min(high_vif_pos, key=lambda p_i: (float(coefs_abs[p_i]), -float(cur_vifs[p_i])))
                vif_clean_idx.pop(drop_pos)
                _add_candidate(vif_clean_idx)
            _add_candidate(vif_clean_idx)

            # (1) RFE 候選子集生成（從 VIF 乾淨基底與全正交基底各自展開）
            for start_pool in [vif_clean_idx, all_idx]:
                for cw in [None, "balanced"]:
                    rfe_idx = list(start_pool)
                    while len(rfe_idx) >= 3:
                        clf_rfe = _build_logistic_regression(
                            c_val=0.25, class_weight=cw, max_iter=200, use_l1=False
                        )
                        clf_rfe.fit(X_rank[:, rfe_idx], y_rank, sample_weight=w_rank)
                        if 3 <= len(rfe_idx) <= min(10, n_feats):
                            _add_candidate(rfe_idx)
                        min_pos = int(np.argmin(np.abs(clf_rfe.coef_[0])))
                        rfe_idx.pop(min_pos)

            # (2) L1 Lasso 稀疏候選子集生成
            for c_l1 in [0.05, 0.1, 0.2, 0.35, 0.5]:
                for cw in [None, "balanced"]:
                    clf_l1 = _build_logistic_regression(
                        c_val=c_l1, class_weight=cw, max_iter=200, use_l1=True
                    )
                    clf_l1.fit(X_rank, y_rank, sample_weight=w_rank)
                    l1_idx = [i for i, b in enumerate(clf_l1.coef_[0]) if abs(b) > 1e-4]
                    _add_candidate(l1_idx)

            if not candidate_subsets:
                candidate_subsets.append(all_idx)

            def _subset_vif_penalty(sub_idx: List[int]) -> float:
                mv = float(np.max(self.compute_vif_values(X_rank[:, sub_idx]))) if len(sub_idx) > 1 else 1.0
                return 0.015 * max(0.0, mv - self.VIF_THRESHOLD)

            # 第一階段：以 C=0.25 對所有候選子集跑 Purged CV Log-Loss + VIF 懲罰，選出前 4 名精選子集
            subset_ranked = []
            for sub_idx in candidate_subsets:
                v_pen = _subset_vif_penalty(sub_idx)
                sub_ll = min(
                    _eval_cv(sub_idx, 0.25, None)[0],
                    _eval_cv(sub_idx, 0.25, "balanced")[0],
                ) + v_pen
                subset_ranked.append((sub_ll, len(sub_idx), sub_idx))
            subset_ranked.sort(key=lambda t: (round(t[0], 6), t[1]))
            top_subsets = [t[2] for t in subset_ranked[:4]]

            # 第二階段：針對前 4 名子集（對照全 11 正交基準）執行 C ∈ [0.02..1.0] × class_weight 精調
            best_final_obj = full_best_ll + _subset_vif_penalty(all_idx)
            best_final_ll = full_best_ll
            best_final_acc = full_best_acc
            final_subset_idx = all_idx
            best_c = full_best_c
            best_cw = full_best_cw

            for sub_idx in top_subsets:
                v_pen = _subset_vif_penalty(sub_idx)
                for c_val in c_grid:
                    for cw in [None, "balanced"]:
                        ll_sub, acc_sub = _eval_cv(sub_idx, c_val, cw)
                        obj_sub = ll_sub + v_pen
                        is_better = (obj_sub < best_final_obj - 1e-4) or (
                            abs(obj_sub - best_final_obj) <= 1e-4
                            and (
                                len(sub_idx) < len(final_subset_idx)
                                or (len(sub_idx) == len(final_subset_idx) and c_val < best_c)
                            )
                        )
                        if is_better:
                            best_final_obj = obj_sub
                            best_final_ll = ll_sub
                            best_final_acc = acc_sub
                            final_subset_idx = sub_idx
                            best_c = c_val
                            best_cw = cw

            final_subset_idx = sorted(final_subset_idx)
            best_clf = _build_logistic_regression(
                c_val=best_c, class_weight=best_cw, max_iter=300, use_l1=False
            )
            best_clf.fit(X_mat[:, final_subset_idx], y_vec, sample_weight=sample_weights)

            self.selected_features = [feature_cols[i] for i in final_subset_idx]
            self.eliminated_features = [
                c for c in feature_cols if c not in self.selected_features
            ]

            self.active_scaler = new_scaler
            self.raw_pair_scaler = new_pair_scaler
            self.active_intercept = float(best_clf.intercept_[0])
            self.best_c_param = best_c

            new_beta = {col: 0.0 for col in feature_cols}
            for pos_i, col_idx in enumerate(final_subset_idx):
                col_name = feature_cols[col_idx]
                new_beta[col_name] = float(best_clf.coef_[0][pos_i])
            self.active_beta = new_beta
            self.fit_accuracy = best_final_acc
            self.cv_logloss = best_final_ll

            # 記錄最終入選特徵之逐項 VIF 與全體最高 VIF
            sel_vifs = self.compute_vif_values(X_mat[:, final_subset_idx])
            all_ortho_vifs = self.compute_vif_values(X_mat)
            f_vifs = {feature_cols[i]: round(float(all_ortho_vifs[i]), 2) for i in range(n_feats)}
            for pos_i, col_idx in enumerate(final_subset_idx):
                f_vifs[feature_cols[col_idx]] = round(float(sel_vifs[pos_i]), 2)
            self.feature_vifs = f_vifs
            self.final_vif_max = float(np.max(sel_vifs)) if len(sel_vifs) > 0 else 1.0

            probs_in_sample = best_clf.predict_proba(X_mat_all[:, final_subset_idx])[:, 1]
            self.in_sample_probs = [float(p) for p in probs_in_sample]
            self.in_sample_df = train_df.loc[X_raw.index].copy()

            oof_probs, oof_start = self._build_walkforward_oof_probs(
                raw13_mat_all, y_all, fit_mask, final_subset_idx, best_c, best_cw
            )
            if len(oof_probs) >= 40:
                self.oof_probs = oof_probs
                self.oof_df = train_df.loc[X_raw.index[oof_start:]].copy()
            else:
                self.oof_probs = list(self.in_sample_probs)
                self.oof_df = self.in_sample_df.copy()
            return True
        else:
            # 保留全 11 正交因子模式（同樣依 Purged CV Log-Loss 挑選最佳正則化強度 C 與 class_weight）
            full_best_clf = _build_logistic_regression(
                c_val=full_best_c, class_weight=full_best_cw, max_iter=300, use_l1=False
            )
            full_best_clf.fit(X_mat, y_vec, sample_weight=sample_weights)

            self.selected_features = feature_cols.copy()
            self.eliminated_features = []
            self.active_scaler = new_scaler
            self.raw_pair_scaler = new_pair_scaler
            self.active_intercept = float(full_best_clf.intercept_[0])
            self.best_c_param = full_best_c

            new_beta = {}
            for idx, col in enumerate(feature_cols):
                new_beta[col] = float(full_best_clf.coef_[0][idx])
            self.active_beta = new_beta

            self.fit_accuracy = full_best_acc
            self.cv_logloss = full_best_ll
            all_ortho_vifs = self.compute_vif_values(X_mat)
            self.feature_vifs = {feature_cols[i]: round(float(all_ortho_vifs[i]), 2) for i in range(n_feats)}
            self.final_vif_max = float(np.max(all_ortho_vifs)) if len(all_ortho_vifs) > 0 else 1.0

            probs_in_sample = full_best_clf.predict_proba(X_mat_all)[:, 1]
            self.in_sample_probs = [float(p) for p in probs_in_sample]
            self.in_sample_df = train_df.loc[X_raw.index].copy()

            oof_probs, oof_start = self._build_walkforward_oof_probs(
                raw13_mat_all, y_all, fit_mask, all_idx, full_best_c, full_best_cw
            )
            if len(oof_probs) >= 40:
                self.oof_probs = oof_probs
                self.oof_df = train_df.loc[X_raw.index[oof_start:]].copy()
            else:
                self.oof_probs = list(self.in_sample_probs)
                self.oof_df = self.in_sample_df.copy()
            return True

    def reset_to_static(
        self,
        train_sample: Optional[pd.DataFrame] = None,
        hist_twse: Optional[pd.DataFrame] = None,
        hist_taifex: Optional[pd.DataFrame] = None,
        hist_sbl: Optional[pd.DataFrame] = None,
    ):
        self.active_scaler = {k: dict(v) for k, v in self.default_scaler.items()}
        self.raw_pair_scaler = {k: dict(v) for k, v in self.default_raw_pair_scaler.items()}
        self.active_beta = self.default_beta.copy()
        self.active_intercept = self.default_intercept
        self.selected_features = self.ALL_FEATURES.copy()
        self.eliminated_features = []
        self.full_13_accuracy = None
        self.fit_accuracy = None
        self.full_13_cv_logloss = None
        self.cv_logloss = None
        self.raw_vif_max = None
        self.ortho_vif_max = None
        self.final_vif_max = None
        self.feature_vifs = {}
        self.fit_sample_size = 0
        self.in_sample_probs = []
        self.in_sample_df = pd.DataFrame()
        self.oof_probs = []
        self.oof_df = pd.DataFrame()

        if train_sample is not None and len(train_sample) >= 40:
            train_df = train_sample.copy()
            h_days = max(1, int(self.label_horizon))
            future_txf_open = train_df["TXF_Open"].shift(-h_days)
            valid_label_mask = future_txf_open.notna()
            train_df["y"] = (future_txf_open.fillna(train_df["TXF_Close"]) > train_df["TXF_Open"]).astype(int)

            X_raw = pd.DataFrame(index=train_df.index)
            for col in ["usdtwd_ret", "sox_ret", "tsm_ret", "nvda_ret", "vix_chg"]:
                X_raw[col] = train_df[col].ffill().bfill().fillna(0.0) if col in train_df.columns else 0.0
            for tw_lag_col in ["ma60_bias", "ma125_bias", "ma60_ma125"]:
                X_raw[tw_lag_col] = train_df[tw_lag_col].ffill().shift(1).bfill().fillna(0.0) if tw_lag_col in train_df.columns else 0.0
            for ah_col in ["basis_ret", "txf_ah_ret"]:
                X_raw[ah_col] = train_df[ah_col].ffill().bfill().fillna(0.0) if ah_col in train_df.columns else 0.0

            if hist_twse is not None and not hist_twse.empty and "foreign_net" in hist_twse.columns:
                twse_clean = hist_twse[~hist_twse.index.duplicated(keep="last")].copy()
                twse_clean.index = pd.to_datetime(twse_clean.index).normalize()
                twse_clean = twse_clean.sort_index()
                twse_valid_f = twse_clean["foreign_net"].dropna()
                f_cum5_full = twse_valid_f.rolling(5, min_periods=1).sum()
                union_twse_idx = f_cum5_full.index.union(train_df.index).sort_values()
                f_series = f_cum5_full.reindex(union_twse_idx).ffill().shift(1).reindex(train_df.index).bfill().fillna(0.0)
            else:
                f_series = pd.Series(0.0, index=train_df.index)

            if hist_taifex is not None and not hist_taifex.empty and "tx_foreign_oi" in hist_taifex.columns:
                taifex_clean = hist_taifex[~hist_taifex.index.duplicated(keep="last")].sort_index()
                raw_tx_aligned = taifex_clean["tx_foreign_oi"].reindex(train_df.index).ffill()
                tx_diff_series = raw_tx_aligned.diff().shift(1).bfill().fillna(0.0)
            else:
                tx_diff_series = pd.Series(0.0, index=train_df.index)

            if hist_sbl is not None and not hist_sbl.empty and "sbl_balance" in hist_sbl.columns:
                sbl_clean = hist_sbl[~hist_sbl.index.duplicated(keep="last")].copy()
                sbl_clean.index = pd.to_datetime(sbl_clean.index).normalize()
                sbl_clean = sbl_clean.sort_index()
                union_sbl_idx = sbl_clean.index.union(train_df.index).sort_values()
                raw_sbl_full = sbl_clean["sbl_balance"].reindex(union_sbl_idx).ffill()
                sbl_5d_series = raw_sbl_full.diff(5).shift(1).reindex(train_df.index).bfill().fillna(0.0)
            else:
                sbl_5d_series = pd.Series(0.0, index=train_df.index)

            X_raw["foreign_net"] = self.transform_foreign_net_series(f_series)
            X_raw["tx_oi_diff"] = self.transform_oi_series(tx_diff_series)
            X_raw["sbl_5d_chg"] = self.transform_sbl_series(sbl_5d_series)
            X_raw = X_raw.dropna()
            y = train_df.loc[X_raw.index, "y"]

            raw13_mat = X_raw[self.RAW_FEATURES].to_numpy(dtype=np.float64)
            f_mu = self.raw_pair_scaler["foreign_net"]["mu"]
            f_sig = self.raw_pair_scaler["foreign_net"]["sigma"]
            sbl_mu = self.raw_pair_scaler["sbl_5d_chg"]["mu"]
            sbl_sig = self.raw_pair_scaler["sbl_5d_chg"]["sigma"]
            ortho_mat = self._derive_ortho_matrix(raw13_mat, f_mu, f_sig, sbl_mu, sbl_sig)

            self.raw_vif_max = float(np.max(self.compute_vif_values(raw13_mat)))
            ortho_vifs = self.compute_vif_values(ortho_mat)
            self.ortho_vif_max = float(np.max(ortho_vifs))
            self.final_vif_max = self.ortho_vif_max
            self.feature_vifs = {self.ALL_FEATURES[i]: round(float(ortho_vifs[i]), 2) for i in range(len(self.ALL_FEATURES))}

            z_total = np.full(len(X_raw), float(self.active_intercept), dtype=np.float64)
            for j, col in enumerate(self.ALL_FEATURES):
                mu = self.active_scaler[col]["mu"]
                sigma = self.active_scaler[col]["sigma"] if self.active_scaler[col]["sigma"] > 0 else 1.0
                z_total += self.active_beta[col] * ((ortho_mat[:, j] - mu) / sigma)

            probs = 1.0 / (1.0 + np.exp(-z_total))
            preds = (probs >= 0.5).astype(int)
            fit_mask = valid_label_mask.loc[X_raw.index].values
            if int(fit_mask.sum()) >= 30:
                acc = float((preds[fit_mask] == y.values[fit_mask]).mean()) * 100.0
                ll = self._binary_log_loss(y.values[fit_mask], probs[fit_mask])
            else:
                acc = float((preds == y.values).mean()) * 100.0
                ll = self._binary_log_loss(y.values, probs)
            self.fit_sample_size = len(X_raw)
            self.fit_accuracy = acc
            self.full_13_accuracy = acc
            self.cv_logloss = ll
            self.full_13_cv_logloss = ll
            self.in_sample_probs = [float(p) for p in probs]
            self.in_sample_df = train_df.loc[X_raw.index].copy()
            self.oof_probs = list(self.in_sample_probs)
            self.oof_df = self.in_sample_df.copy()

    def predict(self, raw_features: Dict[str, float]) -> Tuple[float, dict]:
        ortho_feats = self.compute_orthogonal_values(raw_features)

        z = self.active_intercept
        contributions = {}

        for k in self.ALL_FEATURES:
            weight = self.active_beta.get(k, 0.0)
            val = ortho_feats.get(k, 0.0)
            mu = self.active_scaler.get(k, {}).get("mu", 0.0)
            sigma = self.active_scaler.get(k, {}).get("sigma", 1.0)
            sigma = sigma if sigma > 0 else 1.0
            z_score = (val - mu) / sigma
            contrib = weight * z_score
            contributions[k] = contrib
            z += contrib

        prob_up = 1.0 / (1.0 + np.exp(-z))
        return prob_up, contributions

    def export_state_dict(self) -> Dict[str, object]:
        """匯出已配適之模型狀態字典，供 @st.cache_data 安全快取與還原"""
        return {
            "active_scaler": {k: dict(v) for k, v in self.active_scaler.items()},
            "raw_pair_scaler": {k: dict(v) for k, v in self.raw_pair_scaler.items()},
            "active_beta": dict(self.active_beta),
            "active_intercept": float(self.active_intercept),
            "best_c_param": float(self.best_c_param),
            "selected_features": list(self.selected_features),
            "eliminated_features": list(self.eliminated_features),
            "full_13_accuracy": self.full_13_accuracy,
            "fit_accuracy": self.fit_accuracy,
            "full_13_cv_logloss": self.full_13_cv_logloss,
            "cv_logloss": self.cv_logloss,
            "raw_vif_max": self.raw_vif_max,
            "ortho_vif_max": self.ortho_vif_max,
            "final_vif_max": self.final_vif_max,
            "feature_vifs": dict(self.feature_vifs),
            "fit_sample_size": int(self.fit_sample_size),
            "in_sample_probs": list(self.in_sample_probs),
            "in_sample_df": self.in_sample_df.copy(),
            "oof_probs": list(self.oof_probs),
            "oof_df": self.oof_df.copy(),
        }

    def load_state_dict(self, state: Dict[str, object]) -> None:
        """自快取字典還原已配適之模型狀態"""
        self.active_scaler = {k: dict(v) for k, v in state["active_scaler"].items()}
        self.raw_pair_scaler = {
            k: dict(v)
            for k, v in state.get("raw_pair_scaler", self.default_raw_pair_scaler).items()
        }
        self.active_beta = dict(state["active_beta"])
        self.active_intercept = float(state["active_intercept"])
        self.best_c_param = float(state["best_c_param"])
        self.selected_features = list(state["selected_features"])
        self.eliminated_features = list(state["eliminated_features"])
        self.full_13_accuracy = state["full_13_accuracy"]
        self.fit_accuracy = state["fit_accuracy"]
        self.full_13_cv_logloss = state.get("full_13_cv_logloss")
        self.cv_logloss = state.get("cv_logloss")
        self.raw_vif_max = state.get("raw_vif_max")
        self.ortho_vif_max = state.get("ortho_vif_max")
        self.final_vif_max = state.get("final_vif_max")
        self.feature_vifs = dict(state.get("feature_vifs", {}))
        self.fit_sample_size = int(state["fit_sample_size"])
        self.in_sample_probs = list(state["in_sample_probs"])
        self.in_sample_df = state["in_sample_df"].copy()
        self.oof_probs = list(state.get("oof_probs", self.in_sample_probs))
        self.oof_df = state["oof_df"].copy() if "oof_df" in state else self.in_sample_df.copy()



# -----------------------------------------------------------------------------
# 3. 臺指期波段留倉會計結算與門檻尋優 (訊號一致則留倉，不連貫時以預測日開盤價平倉；僅停損、不停利)
# -----------------------------------------------------------------------------
def _calc_profit_factor(returns_list: list) -> float:
    """計算獲利因子 (Profit Factor = 總獲利 / |總虧損|)"""
    gains = sum([r for r in returns_list if r > 0])
    losses = abs(sum([r for r in returns_list if r < 0]))
    if losses > 0:
        return gains / losses
    return 99.0 if gains > 0 else 0.0


def _fmt_pf(pf_val: float) -> str:
    """格式化獲利因子顯示字串"""
    return f"{pf_val:.2f}" if pf_val < 90 else "∞ (無虧損)"


def simulate_day_trading_pnl(
    probs_pct: list,
    eval_df: pd.DataFrame,
    threshold_bull: Union[int, float, list],
    threshold_bear: Union[int, float, list],
    cost_rate_pct: float,
    stop_loss_pct: Union[float, list] = 0.0,
) -> Tuple[list, list, list, list, list, list, int, int]:
    signal_types = []
    positions = []
    gross_returns = []
    friction_costs = []
    net_returns = []
    validation_status = []
    active_signals = 0
    correct_signals = 0

    open_prices = eval_df["TXF_Open"].tolist()
    close_prices = eval_df["TXF_Close"].tolist()
    high_prices = (
        eval_df["TXF_High"].tolist()
        if "TXF_High" in eval_df.columns
        else [max(o, c) for o, c in zip(open_prices, close_prices)]
    )
    low_prices = (
        eval_df["TXF_Low"].tolist()
        if "TXF_Low" in eval_df.columns
        else [min(o, c) for o, c in zip(open_prices, close_prices)]
    )
    n = len(probs_pct)

    prev_pos = 0
    prev_cp = np.nan
    entry_price = np.nan

    is_bull_seq = isinstance(threshold_bull, (list, tuple, np.ndarray, pd.Series))
    is_bear_seq = isinstance(threshold_bear, (list, tuple, np.ndarray, pd.Series))
    is_sl_seq = isinstance(stop_loss_pct, (list, tuple, np.ndarray, pd.Series))

    for i in range(n):
        p = probs_pct[i]
        op = open_prices[i]
        cp = close_prices[i]
        hp = high_prices[i] if not np.isnan(high_prices[i]) else max(op, cp)
        lp = low_prices[i] if not np.isnan(low_prices[i]) else min(op, cp)
        is_pending = np.isnan(cp) or np.isnan(op)

        t_bull_i = float(threshold_bull[i]) if is_bull_seq else float(threshold_bull)
        t_bear_i = float(threshold_bear[i]) if is_bear_seq else float(threshold_bear)
        sl_i = float(stop_loss_pct[i]) if is_sl_seq else float(stop_loss_pct)
        if np.isnan(sl_i):
            sl_i = 0.0

        # 【進出場雙門檻緩衝 (Hysteresis)】：
        if p >= t_bull_i:
            sig_base = "📈 多方訊號"
            signal_pos = 1
        elif p <= t_bear_i:
            sig_base = "📉 空方訊號"
            signal_pos = -1
        elif prev_pos == 1 and p >= 50.0:
            sig_base = "📈 多方訊號 (緩衝續抱)"
            signal_pos = 1
        elif prev_pos == -1 and p <= 50.0:
            sig_base = "📉 空方訊號 (緩衝續抱)"
            signal_pos = -1
        else:
            sig_base = "⚪ 觀望訊號"
            signal_pos = 0

        # ... 下接既有的部位結算、開盤平倉與純停損檢核邏輯 (保持不變) ...
        if is_pending:
            gross_ret = 0.0
            cost = 0.0
            net_ret = 0.0
            end_pos = 0
            sig = f"{sig_base} (待結算)"
            status = "⏳ 待當日開收盤結算"
        else:
            gross_ret = 0.0
            cost = 0.0
            status_parts = []
            end_pos = signal_pos

            # (A) 處理前期留倉部位在當日 (預測日 i) 開盤之平倉或續抱隔夜段 (Close_{i-1} -> Open_i)
            if prev_pos != 0 and not np.isnan(prev_cp) and prev_cp > 0:
                if prev_pos == 1:
                    overnight_ret = ((op - prev_cp) / prev_cp) * 100.0
                else:
                    overnight_ret = ((prev_cp - op) / prev_cp) * 100.0
                gross_ret += overnight_ret

                if signal_pos != prev_pos:
                    # 預測訊號不連貫：於預測日開盤價平倉 (扣除平倉單趟成本)
                    cost += cost_rate_pct
                    dir_str = "多" if prev_pos == 1 else "空"
                    status_parts.append(f"🔄 開盤平{dir_str}倉({op:,.1f}|隔夜{overnight_ret:+.2f}%)")
                    entry_price = np.nan
                else:
                    # 買賣訊號一致：繼續留倉 (無平倉成本)
                    dir_str = "多" if prev_pos == 1 else "空"
                    status_parts.append(f"🔒 {dir_str}單留倉續抱(隔夜{overnight_ret:+.2f}%)")

            # (B) 處理當日 (預測日 i) 訊號之新進場或續抱盤中段，並檢核「純停損機制（不停利）」
            if signal_pos != 0:
                is_new_entry = (signal_pos != prev_pos)
                if is_new_entry:
                    cost += cost_rate_pct
                    entry_price = op

                # 計算當日盤中最不利價位 (Worst Excursion) 下相對於建倉價之累計報酬率與單日盤中虧損率
                if signal_pos == 1:
                    worst_cum_ret = ((lp - entry_price) / entry_price) * 100.0
                    intraday_worst_ret = ((lp - op) / op) * 100.0
                else:
                    worst_cum_ret = ((entry_price - hp) / entry_price) * 100.0
                    intraday_worst_ret = ((op - hp) / op) * 100.0

                # 【純停損檢核（絕不停利）】：僅當累計損益虧損達 -sl_i% (或當日盤中虧損達 -sl_i%) 時才啟動停損平倉！
                if sl_i > 0 and (
                    worst_cum_ret <= -sl_i + 1e-9
                    or intraday_worst_ret <= -sl_i + 1e-9
                ):
                    if worst_cum_ret <= -sl_i + 1e-9:
                        if signal_pos == 1:
                            stop_price_cum = entry_price * (1.0 - sl_i / 100.0)
                            stop_price_day = op * (1.0 - sl_i / 100.0)
                            stop_price = max(stop_price_cum, stop_price_day)
                            # 若開盤跳空已直接跌破停損價，則於開盤價即刻停損
                            stop_price = min(stop_price, op)
                        else:
                            stop_price_cum = entry_price * (1.0 + sl_i / 100.0)
                            stop_price_day = op * (1.0 + sl_i / 100.0)
                            stop_price = min(stop_price_cum, stop_price_day)
                            stop_price = max(stop_price, op)
                    else:
                        if signal_pos == 1:
                            stop_price = op * (1.0 - sl_i / 100.0)
                        else:
                            stop_price = op * (1.0 + sl_i / 100.0)

                    if signal_pos == 1:
                        intraday_ret = ((stop_price - op) / op) * 100.0
                    else:
                        intraday_ret = ((op - stop_price) / op) * 100.0

                    gross_ret += intraday_ret
                    # 觸發停損平倉，加計出場單趟摩擦成本
                    cost += cost_rate_pct
                    dir_str = "多" if signal_pos == 1 else "空"

                    if is_new_entry:
                        act_prefix = "⚡ 反手進" if prev_pos != 0 else "⚡ 開盤進"
                        status_parts.append(
                            f"{act_prefix}{dir_str}({op:,.1f}) ➔ 🛡️觸及-{sl_i:.1f}%停損平倉({stop_price:,.1f}|當日{intraday_ret:+.2f}%)"
                        )
                    else:
                        status_parts.append(
                            f"🛡️ 觸及-{sl_i:.1f}%即刻停損平倉({op:,.1f}→{stop_price:,.1f}|當日{intraday_ret:+.2f}%)"
                        )

                    sig = f"{sig_base} (🛡️-{sl_i:.1f}%停損平倉)"
                    # 盤中已停損出場，收盤部位歸零
                    end_pos = 0
                    entry_price = np.nan
                else:
                    # 未觸發停損（且策略不設停利），正常持有至收盤讓獲利奔跑
                    if signal_pos == 1:
                        intraday_ret = ((cp - op) / op) * 100.0
                    else:
                        intraday_ret = ((op - cp) / op) * 100.0

                    gross_ret += intraday_ret

                    if is_new_entry:
                        dir_str = "多" if signal_pos == 1 else "空"
                        act_prefix = "⚡ 反手進" if prev_pos != 0 else "⚡ 開盤進"
                        status_parts.append(f"{act_prefix}{dir_str}倉({op:,.1f}→{cp:,.1f}|盤中{intraday_ret:+.2f}%)")
                        sig = f"{sig_base} (反手留倉)" if prev_pos != 0 else f"{sig_base} (新進留倉)"
                    else:
                        status_parts.append(f"盤中續抱({op:,.1f}→{cp:,.1f}|{intraday_ret:+.2f}%)")
                        sig = f"{sig_base} (一致續抱)"
                    end_pos = signal_pos
            else:
                if prev_pos != 0:
                    sig = "⚪ 訊號中斷 (開盤平倉)"
                else:
                    sig = "⚪ 空手觀望"
                    status_parts.append("⚪ 空手無部位")
                end_pos = 0

            net_ret = gross_ret - cost
            status = " ｜ ".join(status_parts)

            # 只要當日持有部位、盤中停損或執行開盤平倉，皆計入有效參與交易日
            if signal_pos != 0 or prev_pos != 0:
                active_signals += 1
                if net_ret > 0:
                    correct_signals += 1

            prev_pos = end_pos
            prev_cp = cp

        signal_types.append(sig)
        positions.append(end_pos if not is_pending else signal_pos)
        gross_returns.append(gross_ret)
        friction_costs.append(cost)
        net_returns.append(net_ret)
        validation_status.append(status)

    return (
        signal_types,
        positions,
        gross_returns,
        friction_costs,
        net_returns,
        validation_status,
        active_signals,
        correct_signals,
    )


def extract_day_trades(
    dates: list,
    open_prices: list,
    close_prices: list,
    positions: list,
    gross_returns: list,
    friction_costs: list,
    net_returns: list,
    high_prices: Optional[list] = None,
    low_prices: Optional[list] = None,
    signal_types: Optional[list] = None,
    stop_loss_pct: Union[float, list] = 0.0,
) -> pd.DataFrame:
    """
    擷取波段留倉逐筆完整交易明細（純停損、不停利機制）：
    - 訊號觸發當日以開盤價 (TXF Open) 建倉；
    - 若後續交易日買賣訊號一致且未觸發停損則留倉續抱（累計持有天數，不設停利讓獲利奔跑）；
    - 若當日部位虧損達 stop_loss_pct% 以上，即刻於停損觸發價位執行「停損平倉」；
    - 當預測訊號不連貫時，以該預測日之開盤價 (TXF Open) 正式平倉結算（若至樣本最後一日仍持倉，則以期末收盤價標記為留倉進行中）。
    """
    trades = []
    n = len(positions)
    active_trade = None
    last_valid_idx = None
    single_cost = next((c for c in friction_costs if 0 < c <= 0.045), 0.03)
    is_sl_seq = isinstance(stop_loss_pct, (list, tuple, np.ndarray, pd.Series))

    for i in range(n):
        pos = positions[i]
        d = dates[i]
        op = open_prices[i]
        cp = close_prices[i]
        if np.isnan(op) or np.isnan(cp):
            continue
        last_valid_idx = i
        sl_i = float(stop_loss_pct[i]) if is_sl_seq else float(stop_loss_pct)
        if np.isnan(sl_i):
            sl_i = 0.0

        hp = high_prices[i] if (high_prices is not None and i < len(high_prices) and not np.isnan(high_prices[i])) else max(op, cp)
        lp = low_prices[i] if (low_prices is not None and i < len(low_prices) and not np.isnan(low_prices[i])) else min(op, cp)
        sig_str = signal_types[i] if (signal_types is not None and i < len(signal_types)) else ""

        if "多方訊號" in sig_str:
            day_sig_dir = 1
        elif "空方訊號" in sig_str:
            day_sig_dir = -1
        else:
            day_sig_dir = pos

        is_intraday_stopped = ("停損平倉" in sig_str)

        # (1) 若前一日有留倉部位，且當日訊號方向改變，先於當日開盤價平倉前筆交易
        if active_trade is not None and day_sig_dir != active_trade["dir"]:
            exit_price = op
            entry_p = active_trade["entry_price"]
            t_dir = active_trade["dir"]
            point_pnl = (exit_price - entry_p) if t_dir == 1 else (entry_p - exit_price)
            g_r = (point_pnl / entry_p) * 100.0
            c_total = single_cost * 2.0
            n_r = g_r - c_total

            trades.append(
                {
                    "交易序號": f"#{len(trades) + 1}",
                    "進場日": active_trade["entry_date"],
                    "平倉日(開盤/停損)": f"{d} (開盤平倉)",
                    "方向": "🟢 波段做多" if t_dir == 1 else "🔴 波段放空",
                    "持有天數": f"{active_trade['hold_days']} 日",
                    "進場價 (TXF Open)": f"{entry_p:,.1f}",
                    "平倉價 (結算價位)": f"{exit_price:,.1f}",
                    "點數損益": f"{point_pnl:+.1f} 點",
                    "波段毛報酬": f"{g_r:+.2f}%",
                    "摩擦成本": f"-{c_total:.3f}%",
                    "實質淨損益": f"{n_r:+.2f}%",
                    "交易結果": "🏆 獲利平倉" if n_r > 0 else "🌧️ 虧損平倉",
                    "_net_val": n_r,
                }
            )
            active_trade = None

        # (2) 若目前無持倉且當日有進場訊號 (day_sig_dir != 0)，建立新部位
        if active_trade is None and day_sig_dir != 0:
            active_trade = {
                "dir": day_sig_dir,
                "entry_date": d,
                "entry_price": op,
                "hold_days": 1,
            }
        elif active_trade is not None and day_sig_dir == active_trade["dir"]:
            active_trade["hold_days"] += 1

        # (3) 檢查當日是否觸發盤中停損平倉
        if active_trade is not None and (is_intraday_stopped or pos == 0) and sl_i > 0:
            entry_p = active_trade["entry_price"]
            t_dir = active_trade["dir"]

            if t_dir == 1:
                worst_cum = ((lp - entry_p) / entry_p) * 100.0
            else:
                worst_cum = ((entry_p - hp) / entry_p) * 100.0

            if worst_cum <= -sl_i + 1e-9:
                if t_dir == 1:
                    stop_p = max(entry_p * (1.0 - sl_i / 100.0), op * (1.0 - sl_i / 100.0))
                    stop_p = min(stop_p, op)
                else:
                    stop_p = min(entry_p * (1.0 + sl_i / 100.0), op * (1.0 + sl_i / 100.0))
                    stop_p = max(stop_p, op)
            else:
                stop_p = op * (1.0 - sl_i / 100.0) if t_dir == 1 else op * (1.0 + sl_i / 100.0)

            point_pnl = (stop_p - entry_p) if t_dir == 1 else (entry_p - stop_p)
            g_r = (point_pnl / entry_p) * 100.0
            c_total = single_cost * 2.0
            n_r = g_r - c_total

            trades.append(
                {
                    "交易序號": f"#{len(trades) + 1}",
                    "進場日": active_trade["entry_date"],
                    "平倉日(開盤/停損)": f"{d} (盤中-{sl_i:.1f}%停損)",
                    "方向": "🟢 波段做多" if t_dir == 1 else "🔴 波段放空",
                    "持有天數": f"{active_trade['hold_days']} 日",
                    "進場價 (TXF Open)": f"{entry_p:,.1f}",
                    "平倉價 (結算價位)": f"{stop_p:,.1f} (停損觸發價)",
                    "點數損益": f"{point_pnl:+.1f} 點",
                    "波段毛報酬": f"{g_r:+.2f}%",
                    "摩擦成本": f"-{c_total:.3f}%",
                    "實質淨損益": f"{n_r:+.2f}%",
                    "交易結果": f"🛡️ 觸及-{sl_i:.1f}%停損",
                    "_net_val": n_r,
                }
            )
            active_trade = None

    # 若至樣本最後一個有效結算日仍有未平倉部位，以該日收盤價進行帳面評價（自動略過盤前待結算日）
    if active_trade is not None and last_valid_idx is not None:
        last_cp = close_prices[last_valid_idx]
        last_d = dates[last_valid_idx]
        entry_p = active_trade["entry_price"]
        t_dir = active_trade["dir"]
        point_pnl = (last_cp - entry_p) if t_dir == 1 else (entry_p - last_cp)
        g_r = (point_pnl / entry_p) * 100.0
        c_open = single_cost
        n_r = g_r - c_open

        trades.append(
            {
                "交易序號": f"#{len(trades) + 1}",
                "進場日": active_trade["entry_date"],
                "平倉日(開盤/停損)": f"{last_d} (留倉中)",
                "方向": "🟢 波段做多" if t_dir == 1 else "🔴 波段放空",
                "持有天數": f"{active_trade['hold_days']} 日 (續抱)",
                "進場價 (TXF Open)": f"{entry_p:,.1f}",
                "平倉價 (結算價位)": f"{last_cp:,.1f} (期末收盤評價)",
                "點數損益": f"{point_pnl:+.1f} 點",
                "波段毛報酬": f"{g_r:+.2f}%",
                "摩擦成本": f"-{c_open:.3f}%",
                "實質淨損益": f"{n_r:+.2f}%",
                "交易結果": "⏳ 留倉浮盈" if n_r > 0 else "⏳ 留倉浮虧",
                "_net_val": n_r,
            }
        )

    return pd.DataFrame(trades)


def _eval_threshold_cell_py(
    probs_arr: np.ndarray,
    open_arr: np.ndarray,
    high_arr: np.ndarray,
    low_arr: np.ndarray,
    close_arr: np.ndarray,
    bull_th: float,
    bear_th: float,
    cost_rate_pct: float,
    sl_pct: float,
) -> Tuple[float, int, int, float]:
    """純數值高速波段結算核心（回傳 total_net, n_swings, win_swings, daily_pf）"""
    n = len(probs_arr)
    prev_pos = 0
    prev_cp = np.nan
    entry_price = np.nan
    total_net = 0.0
    daily_gains = 0.0
    daily_losses = 0.0

    # 追蹤完整波段交易筆數、獲利筆數與每日獲利因子 Daily PF（完全對齊 simulate_day_trading_pnl 與 _calc_profit_factor）
    has_active = False
    active_dir = 0
    active_entry = 0.0
    n_swings = 0
    win_swings = 0
    last_valid_cp = np.nan
    single_cost = cost_rate_pct if (0.0 < cost_rate_pct <= 0.045) else 0.03

    for i in range(n):
        p = probs_arr[i]
        op = open_arr[i]
        cp = close_arr[i]
        if np.isnan(op) or np.isnan(cp):
            continue
        last_valid_cp = cp

        hp = high_arr[i]
        if np.isnan(hp):
            hp = op if op >= cp else cp
        lp = low_arr[i]
        if np.isnan(lp):
            lp = op if op <= cp else cp

        # 1. 雙門檻緩衝訊號
        if p >= bull_th:
            signal_pos = 1
        elif p <= bear_th:
            signal_pos = -1
        elif prev_pos == 1 and p >= 50.0:
            signal_pos = 1
        elif prev_pos == -1 and p <= 50.0:
            signal_pos = -1
        else:
            signal_pos = 0

        gross_ret = 0.0
        cost = 0.0
        is_stopped = False

        # (A) 前期留倉隔夜段
        if prev_pos != 0 and (not np.isnan(prev_cp)) and prev_cp > 0.0:
            if prev_pos == 1:
                overnight_ret = ((op - prev_cp) / prev_cp) * 100.0
            else:
                overnight_ret = ((prev_cp - op) / prev_cp) * 100.0
            gross_ret += overnight_ret
            if signal_pos != prev_pos:
                cost += cost_rate_pct
                entry_price = np.nan

        # (B) 當日進場/續抱盤中段與純停損檢核
        if signal_pos != 0:
            is_new_entry = (signal_pos != prev_pos)
            if is_new_entry:
                cost += cost_rate_pct
                entry_price = op

            if signal_pos == 1:
                worst_cum_ret = ((lp - entry_price) / entry_price) * 100.0
                intraday_worst_ret = ((lp - op) / op) * 100.0
            else:
                worst_cum_ret = ((entry_price - hp) / entry_price) * 100.0
                intraday_worst_ret = ((op - hp) / op) * 100.0

            if sl_pct > 0.0 and (
                worst_cum_ret <= -sl_pct + 1e-9
                or intraday_worst_ret <= -sl_pct + 1e-9
            ):
                if worst_cum_ret <= -sl_pct + 1e-9:
                    if signal_pos == 1:
                        sp_cum = entry_price * (1.0 - sl_pct / 100.0)
                        sp_day = op * (1.0 - sl_pct / 100.0)
                        stop_price = sp_cum if sp_cum >= sp_day else sp_day
                        if op < stop_price:
                            stop_price = op
                    else:
                        sp_cum = entry_price * (1.0 + sl_pct / 100.0)
                        sp_day = op * (1.0 + sl_pct / 100.0)
                        stop_price = sp_cum if sp_cum <= sp_day else sp_day
                        if op > stop_price:
                            stop_price = op
                else:
                    if signal_pos == 1:
                        stop_price = op * (1.0 - sl_pct / 100.0)
                    else:
                        stop_price = op * (1.0 + sl_pct / 100.0)

                if signal_pos == 1:
                    intraday_ret = ((stop_price - op) / op) * 100.0
                else:
                    intraday_ret = ((op - stop_price) / op) * 100.0

                gross_ret += intraday_ret
                cost += cost_rate_pct
                end_pos = 0
                entry_price = np.nan
                is_stopped = True
            else:
                if signal_pos == 1:
                    intraday_ret = ((cp - op) / op) * 100.0
                else:
                    intraday_ret = ((op - cp) / op) * 100.0
                gross_ret += intraday_ret
                end_pos = signal_pos
        else:
            end_pos = 0

        day_net = gross_ret - cost
        total_net += day_net
        if abs(gross_ret) > 1e-9 or cost > 0.0:
            if day_net > 0.0:
                daily_gains += day_net
            elif day_net < 0.0:
                daily_losses += -day_net
        prev_pos = end_pos
        prev_cp = cp

        # --- 同步追蹤 extract_day_trades 之波段筆數與勝負 ---
        day_sig_dir = signal_pos
        if has_active and day_sig_dir != active_dir:
            pnl_pts = (op - active_entry) if active_dir == 1 else (active_entry - op)
            n_r = (pnl_pts / active_entry) * 100.0 - (single_cost * 2.0)
            n_swings += 1
            if n_r > 0.0:
                win_swings += 1
            has_active = False

        if (not has_active) and day_sig_dir != 0:
            has_active = True
            active_dir = day_sig_dir
            active_entry = op

        if has_active and (is_stopped or end_pos == 0) and sl_pct > 0.0:
            if active_dir == 1:
                w_cum = ((lp - active_entry) / active_entry) * 100.0
            else:
                w_cum = ((active_entry - hp) / active_entry) * 100.0

            if w_cum <= -sl_pct + 1e-9:
                if active_dir == 1:
                    sp_a = active_entry * (1.0 - sl_pct / 100.0)
                    sp_b = op * (1.0 - sl_pct / 100.0)
                    stop_p = sp_a if sp_a >= sp_b else sp_b
                    if op < stop_p:
                        stop_p = op
                else:
                    sp_a = active_entry * (1.0 + sl_pct / 100.0)
                    sp_b = op * (1.0 + sl_pct / 100.0)
                    stop_p = sp_a if sp_a <= sp_b else sp_b
                    if op > stop_p:
                        stop_p = op
            else:
                if active_dir == 1:
                    stop_p = op * (1.0 - sl_pct / 100.0)
                else:
                    stop_p = op * (1.0 + sl_pct / 100.0)

            pnl_pts = (stop_p - active_entry) if active_dir == 1 else (active_entry - stop_p)
            n_r = (pnl_pts / active_entry) * 100.0 - (single_cost * 2.0)
            n_swings += 1
            if n_r > 0.0:
                win_swings += 1
            has_active = False

    if has_active and (not np.isnan(last_valid_cp)):
        pnl_pts = (last_valid_cp - active_entry) if active_dir == 1 else (active_entry - last_valid_cp)
        n_r = (pnl_pts / active_entry) * 100.0 - single_cost
        n_swings += 1
        if n_r > 0.0:
            win_swings += 1

    if daily_losses > 1e-12:
        daily_pf = daily_gains / daily_losses
    elif daily_gains > 0.0:
        daily_pf = 99.0
    else:
        daily_pf = 0.0

    return total_net, n_swings, win_swings, daily_pf


if HAS_NUMBA:
    _eval_threshold_cell_fast = _numba_njit(nogil=True, cache=True)(_eval_threshold_cell_py)
else:
    _eval_threshold_cell_fast = _eval_threshold_cell_py


def _calc_composite_cell_score(
    total_net: float,
    daily_pf: float,
    swing_win_rate: float,
    n_swings: int,
    min_swings: int,
    eval_days: int = 240,
) -> float:
    """
    穩健複合評分目標（結合獲利因子 PF、年化等價淨報酬、波段勝率與交易筆數置信度，跨 270~1200 日窗尺度一致）：
    - 交易筆數低於 min_swings 給予 -999.0 淘汰，避免少數幸運交易主導 3×3 九宮格
    - 虧損 (total_net <= 0) 或 PF < 1.0 時施加重罰（必為負分），徹底杜絕「高勝率、大虧小賺」陷阱
    - 正向獲利時結合 PF (上限 3.0)、年化等價淨報酬 (上限 +45%) 與勝率加成，並以樣本數置信縮放抑制少筆數膨脹
    """
    if n_swings < min_swings:
        return -999.0
    pf_capped = min(max(float(daily_pf), 0.0), 3.0)
    ann_scale = 240.0 / max(60.0, float(eval_days))
    ann_ret = float(total_net) * ann_scale
    ret_capped = max(-35.0, min(45.0, ann_ret))
    if total_net <= 0.0 or pf_capped < 1.0:
        return (
            (pf_capped - 1.0) * 30.0
            + min(0.0, ret_capped)
            - max(0.0, 50.0 - float(swing_win_rate)) * 0.2
        )
    base_score = (
        (pf_capped - 1.0) * 25.0
        + ret_capped
        + max(-15.0, min(20.0, (float(swing_win_rate) - 45.0) * 0.5))
    )
    conf_ref = max(25.0, float(min_swings) * 1.4)
    conf_factor = math.sqrt(min(float(n_swings), conf_ref) / conf_ref)
    return float(base_score * conf_factor)


def _optimize_single_stop_loss_grid(
    sl_pct: float,
    probs_arr: np.ndarray,
    open_arr: np.ndarray,
    high_arr: np.ndarray,
    low_arr: np.ndarray,
    close_arr: np.ndarray,
    bull_steps: list,
    bear_steps: list,
    cost_rate_pct: float,
):
    """計算單一停損比例下之純數值複合評分矩陣與 3×3 九宮格穩健最佳中心點（零字串與零 DataFrame 開銷）"""
    n_rows = len(bull_steps)
    n_cols = len(bear_steps)
    raw_scores = np.empty((n_rows, n_cols), dtype=np.float64)
    net_rets = np.empty((n_rows, n_cols), dtype=np.float64)
    win_rates = np.empty((n_rows, n_cols), dtype=np.float64)
    daily_pfs = np.empty((n_rows, n_cols), dtype=np.float64)
    n_swings_arr = np.empty((n_rows, n_cols), dtype=np.int64)

    cost_f = float(cost_rate_pct)
    sl_f = float(sl_pct)
    eval_days = max(60, len(probs_arr))
    # 依 OOF 評估窗長度自適應設定最低波段筆數（~189 日約 12~15 筆；~630 日 900 天訓練窗為 36 筆）
    min_swings_req = max(10, min(36, int(round(len(probs_arr) * 0.065))))

    for r_i, bull in enumerate(bull_steps):
        bull_f = float(bull)
        for c_j, bear in enumerate(bear_steps):
            total_net, n_swings, win_swings, daily_pf = _eval_threshold_cell_fast(
                probs_arr, open_arr, high_arr, low_arr, close_arr,
                bull_f, float(bear), cost_f, sl_f,
            )
            swing_win_rate = (win_swings / n_swings * 100.0) if n_swings > 0 else 0.0
            score = _calc_composite_cell_score(
                total_net, daily_pf, swing_win_rate, n_swings, min_swings_req, eval_days=eval_days
            )

            raw_scores[r_i, c_j] = score
            net_rets[r_i, c_j] = total_net
            win_rates[r_i, c_j] = swing_win_rate
            daily_pfs[r_i, c_j] = min(max(float(daily_pf), 0.0), 99.0)
            n_swings_arr[r_i, c_j] = n_swings

    # 若整個網格無任一格達 min_swings_req，平滑降級門檻避免全面 -999
    if np.all(raw_scores <= -998.0):
        relaxed_min = max(6, min_swings_req // 2)
        for r_i in range(n_rows):
            for c_j in range(n_cols):
                raw_scores[r_i, c_j] = _calc_composite_cell_score(
                    float(net_rets[r_i, c_j]),
                    float(daily_pfs[r_i, c_j]),
                    float(win_rates[r_i, c_j]),
                    int(n_swings_arr[r_i, c_j]),
                    relaxed_min,
                    eval_days=eval_days,
                )

    sl_best_bull = bull_steps[0] if bull_steps else 60
    sl_best_bear = bear_steps[-1] if bear_steps else 40
    sl_best_net_ret = 0.0
    sl_best_3x3_sum = -999999.0
    sl_best_r = 0
    sl_best_c = 0
    sl_has_best = False

    if n_rows >= 3 and n_cols >= 3:
        for i in range(1, n_rows - 1):
            for j in range(1, n_cols - 1):
                block_sum = float(raw_scores[i - 1 : i + 2, j - 1 : j + 2].sum())
                if (not sl_has_best) or (block_sum > sl_best_3x3_sum) or (
                    abs(block_sum - sl_best_3x3_sum) < 1e-9
                    and raw_scores[i, j] > raw_scores[sl_best_r, sl_best_c]
                ):
                    sl_has_best = True
                    sl_best_3x3_sum = block_sum
                    sl_best_bull = bull_steps[i]
                    sl_best_bear = bear_steps[j]
                    sl_best_net_ret = float(net_rets[i, j])
                    sl_best_r = i
                    sl_best_c = j
    else:
        for i, bull in enumerate(bull_steps):
            for j, bear in enumerate(bear_steps):
                sc = float(raw_scores[i, j])
                if (not sl_has_best) or (sc > sl_best_3x3_sum):
                    sl_has_best = True
                    sl_best_3x3_sum = sc
                    sl_best_bull = bull
                    sl_best_bear = bear
                    sl_best_net_ret = float(net_rets[i, j])
                    sl_best_r = i
                    sl_best_c = j

    return (
        sl_pct,
        sl_best_bull,
        sl_best_bear,
        sl_best_net_ret,
        sl_best_3x3_sum,
        raw_scores,
        net_rets,
        win_rates,
        daily_pfs,
        n_swings_arr,
    )


def optimize_thresholds_fixed_days(
    probs_pct: list,
    eval_df: pd.DataFrame,
    acc_pct: float,
    bull_range: Tuple[int, int] = (60, 75),
    bear_range: Tuple[int, int] = (25, 40),
    step: int = 1,
    cost_rate_pct: float = 0.03,
    enable_stop_loss: bool = True,
    use_parallel: bool = True,
) -> Tuple[int, int, float, float, float, float, pd.DataFrame, pd.DataFrame]:
    """
    OOF 折外門檻優化引擎（純數值無 DataFrame 迴圈版 + 多核心平行尋優，全面採取波段操作）：
    - 尋優目標採複合穩健評分（獲利因子 PF × 累積淨報酬 × 波段勝率 × 交易筆數置信度）
    - 僅於找出最佳停損百分比後，建立一次 16×16 熱力圖矩陣供視覺化呈現
    """
    bull_steps = list(range(bull_range[0], bull_range[1] + 1, step))
    bear_steps = list(range(bear_range[0], bear_range[1] + 1, step))
    candidate_stops = [1.5, 2.0, 2.5, 3.0, 3.5, 4.0, 4.5, 5.0] if enable_stop_loss else [0.0]

    probs_arr = np.asarray(probs_pct, dtype=np.float64)
    open_arr = eval_df["TXF_Open"].to_numpy(dtype=np.float64)
    close_arr = eval_df["TXF_Close"].to_numpy(dtype=np.float64)
    high_arr = (
        eval_df["TXF_High"].to_numpy(dtype=np.float64)
        if "TXF_High" in eval_df.columns
        else np.fmax(open_arr, close_arr)
    )
    low_arr = (
        eval_df["TXF_Low"].to_numpy(dtype=np.float64)
        if "TXF_Low" in eval_df.columns
        else np.fmin(open_arr, close_arr)
    )

    # 若環境有安裝 Numba，先預熱編譯一次避免多執行緒同時觸發首次 JIT
    if HAS_NUMBA and len(probs_arr) > 0:
        _eval_threshold_cell_fast(
            probs_arr[:1], open_arr[:1], high_arr[:1], low_arr[:1], close_arr[:1],
            60.0, 40.0, float(cost_rate_pct), float(candidate_stops[0]),
        )

    n_workers = max(1, min(len(candidate_stops), os.cpu_count() or 4)) if use_parallel else 1
    if use_parallel and n_workers > 1 and len(candidate_stops) > 1:
        with ThreadPoolExecutor(max_workers=n_workers) as executor:
            futures = [
                executor.submit(
                    _optimize_single_stop_loss_grid,
                    sl_pct,
                    probs_arr,
                    open_arr,
                    high_arr,
                    low_arr,
                    close_arr,
                    bull_steps,
                    bear_steps,
                    cost_rate_pct,
                )
                for sl_pct in candidate_stops
            ]
            # 依原始 candidate_stops 順序彙整，確保平手條件完全確定
            grid_results = [fut.result() for fut in futures]
    else:
        grid_results = [
            _optimize_single_stop_loss_grid(
                sl_pct,
                probs_arr,
                open_arr,
                high_arr,
                low_arr,
                close_arr,
                bull_steps,
                bear_steps,
                cost_rate_pct,
            )
            for sl_pct in candidate_stops
        ]

    best_bull = bull_steps[0] if bull_steps else bull_range[0]
    best_bear = bear_steps[-1] if bear_steps else bear_range[1]
    best_stop_loss_pct = 2.0 if enable_stop_loss else 0.0
    best_net_ret = 0.0
    best_3x3_sum_score = -999999.0
    best_raw_scores = None
    best_net_rets = None
    best_win_rates = None
    best_daily_pfs = None
    best_n_swings_arr = None

    for (
        sl_pct,
        sl_best_bull,
        sl_best_bear,
        sl_best_net_ret,
        sl_best_3x3_sum,
        raw_scores,
        net_rets,
        win_rates,
        daily_pfs,
        n_swings_arr,
    ) in grid_results:
        if (sl_best_3x3_sum > best_3x3_sum_score) or (
            abs(sl_best_3x3_sum - best_3x3_sum_score) < 1e-9 and sl_best_net_ret > best_net_ret
        ):
            best_3x3_sum_score = sl_best_3x3_sum
            best_bull = sl_best_bull
            best_bear = sl_best_bear
            best_stop_loss_pct = sl_pct
            best_net_ret = sl_best_net_ret
            best_raw_scores = raw_scores
            best_net_rets = net_rets
            best_win_rates = win_rates
            best_daily_pfs = daily_pfs
            best_n_swings_arr = n_swings_arr

    # 僅針對最終勝出的單一最佳停損百分比建立一次熱力圖 DataFrame 與文字標註
    if best_raw_scores is not None:
        n_rows = len(bull_steps)
        n_cols = len(bear_steps)
        best_score_matrix = pd.DataFrame(
            np.round(best_raw_scores, 2), index=bull_steps, columns=bear_steps
        )
        text_rows = []
        for r_i in range(n_rows):
            row_strs = []
            for c_j in range(n_cols):
                sc = best_raw_scores[r_i, c_j]
                t_net = best_net_rets[r_i, c_j]
                w_rate = best_win_rates[r_i, c_j]
                pf_v = best_daily_pfs[r_i, c_j]
                n_sw = int(best_n_swings_arr[r_i, c_j])
                pf_txt = "∞" if pf_v >= 98.5 else f"{pf_v:.2f}"
                base_txt = f"複合:{sc:+.1f}<br>PF:{pf_txt} 勝:{w_rate:.0f}%<br>淨:{t_net:+.1f}% ({n_sw}筆)"
                if n_rows >= 3 and n_cols >= 3 and 1 <= r_i <= n_rows - 2 and 1 <= c_j <= n_cols - 2:
                    b_sum = float(best_raw_scores[r_i - 1 : r_i + 2, c_j - 1 : c_j + 2].sum())
                    row_strs.append(f"3x3合:{b_sum:+.1f}<br>{base_txt}")
                else:
                    row_strs.append(base_txt)
            text_rows.append(row_strs)
        best_text_matrix = pd.DataFrame(text_rows, index=bull_steps, columns=bear_steps)
    else:
        best_score_matrix = pd.DataFrame()
        best_text_matrix = pd.DataFrame()

    return (
        best_bull,
        best_bear,
        best_stop_loss_pct,
        acc_pct,
        best_net_ret,
        best_3x3_sum_score,
        best_score_matrix,
        best_text_matrix,
    )


@st.cache_data(show_spinner=False, max_entries=16)
def cached_fit_taiex_model(
    train_sample: pd.DataFrame,
    hist_twse: Optional[pd.DataFrame],
    hist_taifex: Optional[pd.DataFrame],
    hist_sbl: Optional[pd.DataFrame],
    use_fixed_weights: bool,
    transform_mode: str,
    auto_select_features: bool,
    decay_half_life: Optional[float],
    label_horizon: int,
) -> Dict[str, object]:
    """雙層快取版（記憶體 + 本地磁碟落盤）模型訓練結果"""
    disk_key = _build_disk_cache_key(
        "fit_taiex_model_360",
        {
            "train": _df_fingerprint(train_sample),
            "twse": _df_fingerprint(hist_twse),
            "taifex": _df_fingerprint(hist_taifex),
            "sbl": _df_fingerprint(hist_sbl),
            "use_fixed_weights": bool(use_fixed_weights),
            "transform_mode": str(transform_mode),
            "auto_select_features": bool(auto_select_features),
            "decay_half_life": None if decay_half_life is None else round(float(decay_half_life), 4),
            "label_horizon": int(label_horizon),
        },
    )
    cached_val = _load_disk_cache_entry(disk_key)
    if cached_val is not None:
        return cached_val

    eng = TaiexLogisticEngine(
        transform_mode=transform_mode,
        auto_select_features=auto_select_features,
        decay_half_life=decay_half_life,
        label_horizon=label_horizon,
    )
    if not use_fixed_weights and train_sample is not None and not train_sample.empty:
        eng.fit_model_on_sample(
            train_sample=train_sample,
            hist_twse=hist_twse,
            hist_taifex=hist_taifex,
            hist_sbl=hist_sbl,
        )
    else:
        eng.reset_to_static(
            train_sample=train_sample,
            hist_twse=hist_twse,
            hist_taifex=hist_taifex,
            hist_sbl=hist_sbl,
        )
    res = eng.export_state_dict()
    _save_disk_cache_entry(disk_key, res)
    return res


@st.cache_data(show_spinner=False, max_entries=16)
def cached_optimize_thresholds(
    probs_pct: Tuple[float, ...],
    eval_df: pd.DataFrame,
    acc_pct: float,
    bull_range: Tuple[int, int] = (60, 75),
    bear_range: Tuple[int, int] = (25, 40),
    step: int = 1,
    cost_rate_pct: float = 0.03,
    enable_stop_loss: bool = True,
) -> Tuple[int, int, float, float, float, float, pd.DataFrame, pd.DataFrame]:
    """雙層快取版（記憶體 + 本地磁碟落盤）3×3 九宮格門檻與停損尋優結果"""
    probs_sig = hashlib.sha256(
        np.round(np.asarray(probs_pct, dtype=np.float64), 5).tobytes()
    ).hexdigest()[:24]
    disk_key = _build_disk_cache_key(
        "opt_thresholds_360",
        {
            "probs": probs_sig,
            "eval_df": _df_fingerprint(eval_df),
            "acc_pct": round(float(acc_pct), 6),
            "bull_range": list(bull_range),
            "bear_range": list(bear_range),
            "step": int(step),
            "cost_rate_pct": round(float(cost_rate_pct), 6),
            "enable_stop_loss": bool(enable_stop_loss),
        },
    )
    cached_val = _load_disk_cache_entry(disk_key)
    if cached_val is not None:
        return cached_val

    res = optimize_thresholds_fixed_days(
        probs_pct=list(probs_pct),
        eval_df=eval_df,
        acc_pct=acc_pct,
        bull_range=bull_range,
        bear_range=bear_range,
        step=step,
        cost_rate_pct=cost_rate_pct,
        enable_stop_loss=enable_stop_loss,
    )
    _save_disk_cache_entry(disk_key, res)
    return res


def _joint_opt_single_combo_360(task_args: Tuple) -> Dict[str, object]:
    """
    多核心 CPU 平行 Worker（頂層函式，支援 Windows/Linux ProcessPoolExecutor 安全序列化）：
    針對單一 (時間衰減權重, 訓練標籤波段週期) 組合，先以 Purged TimeSeriesSplit CV 配適模型並生成 Walk-Forward 折外機率 (OOF)，
    再於純折外機率上執行 3×3 九宮格門檻／停損複合穩健尋優，徹底消除雙重樣本內過擬合。
    """
    (
        combo_order,
        d_val,
        d_label,
        h_val,
        train_sample,
        hist_twse,
        hist_taifex,
        hist_sbl,
        use_fixed_weights,
        transform_mode,
        auto_select_features,
        bull_range,
        bear_range,
        step,
        cost_rate_pct,
        enable_stop_loss,
        inner_parallel,
    ) = task_args

    eng = TaiexLogisticEngine(
        transform_mode=transform_mode,
        auto_select_features=auto_select_features,
        decay_half_life=d_val,
        label_horizon=h_val,
    )
    if not use_fixed_weights and train_sample is not None and not train_sample.empty:
        eng.fit_model_on_sample(
            train_sample=train_sample,
            hist_twse=hist_twse,
            hist_taifex=hist_taifex,
            hist_sbl=hist_sbl,
        )
    else:
        eng.reset_to_static(
            train_sample=train_sample,
            hist_twse=hist_twse,
            hist_taifex=hist_taifex,
            hist_sbl=hist_sbl,
        )

    use_oof = len(eng.oof_probs) >= 40 and not eng.oof_df.empty
    eval_probs = eng.oof_probs if use_oof else eng.in_sample_probs
    eval_df = eng.oof_df if use_oof else eng.in_sample_df

    if len(eval_probs) >= 40:
        probs_pct_list = [p * 100.0 for p in eval_probs]
        (
            b_bull,
            b_bear,
            b_sl,
            b_acc,
            b_net,
            b_score,
            s_mat,
            t_mat,
        ) = optimize_thresholds_fixed_days(
            probs_pct=probs_pct_list,
            eval_df=eval_df,
            acc_pct=eng.fit_accuracy if eng.fit_accuracy is not None else 50.0,
            bull_range=bull_range,
            bear_range=bear_range,
            step=step,
            cost_rate_pct=cost_rate_pct,
            enable_stop_loss=enable_stop_loss,
            use_parallel=inner_parallel,
        )
        probs_arr = np.asarray(probs_pct_list, dtype=np.float64)
        open_arr = eval_df["TXF_Open"].to_numpy(dtype=np.float64)
        close_arr = eval_df["TXF_Close"].to_numpy(dtype=np.float64)
        high_arr = (
            eval_df["TXF_High"].to_numpy(dtype=np.float64)
            if "TXF_High" in eval_df.columns
            else np.fmax(open_arr, close_arr)
        )
        low_arr = (
            eval_df["TXF_Low"].to_numpy(dtype=np.float64)
            if "TXF_Low" in eval_df.columns
            else np.fmin(open_arr, close_arr)
        )
        _, n_swings, win_swings, daily_pf = _eval_threshold_cell_fast(
            probs_arr, open_arr, high_arr, low_arr, close_arr,
            float(b_bull), float(b_bear), float(cost_rate_pct), float(b_sl),
        )
        swing_wr = (win_swings / n_swings * 100.0) if n_swings > 0 else 0.0
    else:
        b_bull = bull_range[0]
        b_bear = bear_range[1]
        b_sl = 2.0 if enable_stop_loss else 0.0
        b_acc = eng.fit_accuracy if eng.fit_accuracy is not None else 50.0
        b_net = 0.0
        b_score = -999999.0
        s_mat = pd.DataFrame()
        t_mat = pd.DataFrame()
        n_swings = 0
        win_swings = 0
        swing_wr = 0.0
        daily_pf = 0.0

    return {
        "combo_order": combo_order,
        "decay_half_life": d_val,
        "decay_label": d_label,
        "label_horizon": h_val,
        "engine_state": eng.export_state_dict(),
        "best_bull": b_bull,
        "best_bear": b_bear,
        "best_stop_loss_pct": b_sl,
        "best_acc": b_acc,
        "best_net_ret": b_net,
        "best_score": b_score,
        "score_matrix": s_mat,
        "text_matrix": t_mat,
        "n_swings": n_swings,
        "win_swings": win_swings,
        "swing_win_rate": swing_wr,
        "daily_pf": float(min(max(daily_pf, 0.0), 99.0)),
        "cv_logloss": float(eng.cv_logloss) if eng.cv_logloss is not None else 0.6931,
        "best_c_param": float(eng.best_c_param),
        "final_vif_max": float(eng.final_vif_max) if eng.final_vif_max is not None else 1.0,
        "n_selected_features": len(eng.selected_features),
        "oof_eval_days": len(eval_probs),
    }


@st.cache_data(show_spinner=False, max_entries=16)
def cached_joint_optimize_model_and_thresholds(
    train_sample: pd.DataFrame,
    hist_twse: Optional[pd.DataFrame],
    hist_taifex: Optional[pd.DataFrame],
    hist_sbl: Optional[pd.DataFrame],
    use_fixed_weights: bool,
    transform_mode: str,
    auto_select_features: bool,
    candidate_decay_values: Tuple[Optional[float], ...],
    candidate_decay_labels: Tuple[str, ...],
    candidate_horizons: Tuple[int, ...],
    bull_range: Tuple[int, int] = (60, 75),
    bear_range: Tuple[int, int] = (25, 40),
    step: int = 1,
    cost_rate_pct: float = 0.03,
    enable_stop_loss: bool = True,
    bypass_disk_cache: bool = False,
    force_recompute_nonce: int = 0,
) -> Dict[str, object]:
    """
    多核心 CPU 平行聯合尋優引擎（雙層降共線正交 11 因子 + VIF 守門 + Purged CV + Walk-Forward OOF + 複合穩健評分）：
    - 透過 ProcessPoolExecutor 突破 Python GIL 限制，將 12 組模型配適與 OOF 門檻尋優分派至多顆 CPU 核心平行執行
    - 若部署環境不允許建立子進程，自動平滑降級為 ThreadPoolExecutor，確保地端與雲端皆穩定運行
    - 當 bypass_disk_cache=True 或 force_recompute_nonce > 0（勾選聯合尋優時），強制跳過磁碟快取並重新執行尋優
    """
    disk_key = _build_disk_cache_key(
        "joint_opt_360",
        {
            "opt_objective": "oof_pf_ret_wr_ortho11_vif_v3",
            "train": _df_fingerprint(train_sample),
            "twse": _df_fingerprint(hist_twse),
            "taifex": _df_fingerprint(hist_taifex),
            "sbl": _df_fingerprint(hist_sbl),
            "use_fixed_weights": bool(use_fixed_weights),
            "transform_mode": str(transform_mode),
            "auto_select_features": bool(auto_select_features),
            "candidate_decay_values": [None if v is None else round(float(v), 4) for v in candidate_decay_values],
            "candidate_horizons": [int(h) for h in candidate_horizons],
            "bull_range": list(bull_range),
            "bear_range": list(bear_range),
            "step": int(step),
            "cost_rate_pct": round(float(cost_rate_pct), 6),
            "enable_stop_loss": bool(enable_stop_loss),
        },
    )
    if not bypass_disk_cache and int(force_recompute_nonce) == 0:
        cached_val = _load_disk_cache_entry(disk_key)
        if cached_val is not None and isinstance(cached_val, dict):
            res_copy = dict(cached_val)
            res_copy["elapsed_sec"] = 0.0
            res_copy["parallel_mode"] = "本地磁碟快取秒載"
            return res_copy

    t_start = time.perf_counter()

    raw_combos = [
        (d_val, d_label, h_val)
        for (d_val, d_label) in zip(candidate_decay_values, candidate_decay_labels)
        for h_val in candidate_horizons
    ]
    inner_parallel = (len(raw_combos) <= 1)

    tasks = [
        (
            idx_order,
            d_val,
            d_label,
            h_val,
            train_sample,
            hist_twse,
            hist_taifex,
            hist_sbl,
            use_fixed_weights,
            transform_mode,
            auto_select_features,
            bull_range,
            bear_range,
            step,
            cost_rate_pct,
            enable_stop_loss,
            inner_parallel,
        )
        for idx_order, (d_val, d_label, h_val) in enumerate(raw_combos)
    ]

    cpu_cnt = os.cpu_count() or 2
    usable_cores = (cpu_cnt - 1) if cpu_cnt > 4 else cpu_cnt
    max_workers = max(1, min(len(tasks), usable_cores))

    combo_results = []
    parallel_mode = ""

    if len(tasks) > 1 and max_workers > 1:
        try:
            with ProcessPoolExecutor(max_workers=max_workers) as executor:
                combo_results = list(executor.map(_joint_opt_single_combo_360, tasks))
            parallel_mode = f"多核心 CPU 平行 ({max_workers} 核心{' + Numba JIT' if HAS_NUMBA else ''})"
        except Exception:
            if HAS_NUMBA and train_sample is not None and len(train_sample) > 0:
                _dummy = np.array([50.0], dtype=np.float64)
                _eval_threshold_cell_fast(_dummy, _dummy, _dummy, _dummy, _dummy, 60.0, 40.0, float(cost_rate_pct), 2.0)
            try:
                with ThreadPoolExecutor(max_workers=max_workers) as executor:
                    combo_results = list(executor.map(_joint_opt_single_combo_360, tasks))
                parallel_mode = f"多執行緒備援 ({max_workers} 執行緒{' + Numba JIT' if HAS_NUMBA else ''})"
            except Exception:
                combo_results = [_joint_opt_single_combo_360(t) for t in tasks]
                parallel_mode = f"單核心序列備援{' (Numba JIT)' if HAS_NUMBA else ''}"
    else:
        combo_results = [_joint_opt_single_combo_360(t) for t in tasks]
        parallel_mode = f"單組快速配適{' (Numba JIT)' if HAS_NUMBA else ''}"

    # 嚴格依原始組合順序排序，確保同分平手時的挑選結果 100% 可重現
    combo_results.sort(key=lambda item: item["combo_order"])

    # 選出全域最佳組合（優先比對 OOF 3×3 複合總分，平手則依 OOF 獲利因子 PF、淨報酬與較低 Purged CV Log-Loss 決定）
    best_item = max(
        combo_results,
        key=lambda x: (
            round(float(x["best_score"]), 6),
            round(float(x.get("daily_pf", 0.0)), 4),
            round(float(x["best_net_ret"]), 6),
            -round(float(x.get("cv_logloss", 0.6931)), 6),
        ),
    )

    sorted_results = sorted(
        combo_results,
        key=lambda x: (
            float(x["best_score"]),
            float(x.get("daily_pf", 0.0)),
            float(x["best_net_ret"]),
            -float(x.get("cv_logloss", 0.6931)),
        ),
        reverse=True,
    )

    lb_rows = []
    for rank_i, item in enumerate(sorted_results, 1):
        is_winner = (
            item["decay_half_life"] == best_item["decay_half_life"]
            and item["label_horizon"] == best_item["label_horizon"]
        )
        hl_txt = f"{int(item['decay_half_life'])} 日" if (item["decay_half_life"] and item["decay_half_life"] > 0) else "等權重"
        pf_val = float(item.get("daily_pf", 0.0))
        pf_disp = "∞" if pf_val >= 98.5 else round(pf_val, 2)
        lb_rows.append(
            {
                "排名": "⭐ 最佳" if is_winner else f"#{rank_i}",
                "時間衰減權重": item["decay_label"].replace(" ⭐", ""),
                "半衰期": hl_txt,
                "訓練標籤波段週期": f"{item['label_horizon']} 日波段",
                "OOF 3×3複合總分": round(float(item["best_score"]), 2),
                "OOF 獲利因子(PF)": pf_disp,
                "OOF 波段勝率(%)": round(float(item["swing_win_rate"]), 2),
                "OOF 波段筆數": f"{item['win_swings']}/{item['n_swings']} 筆",
                "OOF 累積淨報酬(%)": round(float(item["best_net_ret"]), 2),
                "CV Log-Loss": round(float(item.get("cv_logloss", 0.6931)), 4),
                "最高VIF": round(float(item.get("final_vif_max", 1.0)), 2),
                "最佳正則C": item.get("best_c_param", 0.25),
                "最佳多/空門檻": f"多≥{item['best_bull']}% / 空≤{item['best_bear']}%",
                "最佳停損%": f"-{item['best_stop_loss_pct']:.1f}%" if item["best_stop_loss_pct"] > 0 else "無停損",
                "入選變數數": f"{item['n_selected_features']} 個",
            }
        )
    leaderboard_df = pd.DataFrame(lb_rows)

    final_res = {
        "best_decay_half_life": best_item["decay_half_life"],
        "best_decay_label": best_item["decay_label"],
        "best_label_horizon": int(best_item["label_horizon"]),
        "best_engine_state": best_item["engine_state"],
        "best_bull": int(best_item["best_bull"]),
        "best_bear": int(best_item["best_bear"]),
        "best_stop_loss_pct": float(best_item["best_stop_loss_pct"]),
        "best_acc": float(best_item["best_acc"]),
        "best_net_ret": float(best_item["best_net_ret"]),
        "best_score": float(best_item["best_score"]),
        "best_pf": float(best_item.get("daily_pf", 0.0)),
        "best_cv_logloss": float(best_item.get("cv_logloss", 0.6931)),
        "score_matrix": best_item["score_matrix"],
        "text_matrix": best_item["text_matrix"],
        "leaderboard_df": leaderboard_df,
        "elapsed_sec": round(time.perf_counter() - t_start, 2),
        "parallel_mode": parallel_mode,
    }
    _save_disk_cache_entry(disk_key, final_res)
    return final_res


def render_joint_threshold_heatmap(
    score_matrix: pd.DataFrame,
    text_matrix: pd.DataFrame,
    best_bull: int,
    best_bear: int,
    sample_days: int = 270,
    best_stop_loss_pct: float = 0.0,
):
    annot_text = text_matrix.copy()
    if best_bull in annot_text.index and best_bear in annot_text.columns:
        orig = annot_text.loc[best_bull, best_bear]
        annot_text.loc[best_bull, best_bear] = f"<b>⭐ 3x3最佳中心</b><br>{orig}"

    x_labels = [f"空方 {c}%" for c in score_matrix.columns]
    y_labels = [f"多方 {r}%" for r in score_matrix.index]

    fig = go.Figure(
        data=go.Heatmap(
            z=score_matrix.values,
            x=x_labels,
            y=y_labels,
            text=annot_text.values,
            texttemplate="%{text}",
            textfont={"size": 9, "color": "#f8fafc"},
            colorscale=[
                [0.0, "#0f172a"],
                [0.35, "#1e293b"],
                [0.55, "#3b82f6"],
                [0.75, "#10b981"],
                [1.0, "#f43f5e"],
            ],
            colorbar=dict(
                title=dict(
                    text="<b>評分 [OOF 複合穩健分]</b>",
                    font=dict(color="#f8fafc"),
                ),
                tickfont=dict(color="#94a3b8"),
            ),
            hoverongaps=False,
        )
    )

    if best_bull in score_matrix.index and best_bear in score_matrix.columns:
        row_idx = list(score_matrix.index).index(best_bull)
        col_idx = list(score_matrix.columns).index(best_bear)
        fig.add_shape(
            type="rect",
            x0=max(col_idx - 1.5, -0.5),
            x1=min(col_idx + 1.5, len(score_matrix.columns) - 0.5),
            y0=max(row_idx - 1.5, -0.5),
            y1=min(row_idx + 1.5, len(score_matrix.index) - 0.5),
            line=dict(color="#fbbf24", width=3, dash="dash"),
            fillcolor="rgba(251, 191, 36, 0.08)",
        )

    sl_title_tag = f" | 最佳停損: -{best_stop_loss_pct:.1f}% (不停利)" if best_stop_loss_pct > 0 else " | 無停損 (不停利)"
    fig.update_layout(
        title=f"<b>前 {sample_days} 交易日訓練窗 Walk-Forward OOF 門檻優化熱力圖 (目標: 3×3 九宮格 Σ[PF×淨報酬×勝率複合分] 最大{sl_title_tag})</b>",
        xaxis=dict(
            title="<b>空方波段防禦發動信心門檻 (P(Up) ≤ 門檻)</b>",
            gridcolor="#334155",
        ),
        yaxis=dict(
            title="<b>多方波段進攻發動信心門檻 (P(Up) ≥ 門檻)</b>",
            gridcolor="#334155",
        ),
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        font={"color": "#f8fafc"},
        height=420,
        margin=dict(l=20, r=20, t=50, b=20),
    )
    return fig


def render_gap_scatter(
    dates: list,
    gaps: list,
    intraday_rets: list,
    filled_status: list,
):
    clean_data = []
    for d, g, r, f in zip(dates, gaps, intraday_rets, filled_status):
        try:
            g_float = float(g)
            r_float = float(r)
            if not np.isnan(g_float) and not np.isnan(r_float):
                clean_data.append((str(d), g_float, r_float, bool(f)))
        except (ValueError, TypeError):
            continue

    fig = go.Figure()

    if len(clean_data) < 3:
        fig.add_annotation(
            text="⚠️ 有效跳空與盤中走勢樣本不足（需至少 3 筆），暫無法繪製散布圖",
            xref="paper",
            yref="paper",
            x=0.5,
            y=0.5,
            showarrow=False,
            font=dict(size=14, color="#94a3b8"),
        )
        fig.update_layout(
            paper_bgcolor="rgba(0,0,0,0)",
            plot_bgcolor="rgba(0,0,0,0)",
            height=300,
            margin=dict(l=20, r=20, t=50, b=20),
        )
        return fig

    d_list = [item[0] for item in clean_data]
    g_arr = np.array([item[1] for item in clean_data], dtype=float)
    r_arr = np.array([item[2] for item in clean_data], dtype=float)
    f_list = [item[3] for item in clean_data]

    point_colors = ["#f43f5e" if r >= 0 else "#10b981" for r in r_arr]
    hover_texts = [
        f"<b>交易日:</b> {d}<br>"
        f"<b>開盤跳空 (Gap):</b> {g:+.2f}%<br>"
        f"<b>盤中走勢 (O to C):</b> {r:+.2f}%<br>"
        f"<b>缺口回補:</b> {'✅ 完全回補' if fl else '❌ 未回補'}"
        for d, g, r, fl in zip(d_list, g_arr, r_arr, f_list)
    ]

    fig.add_trace(
        go.Scatter(
            x=g_arr,
            y=r_arr,
            mode="markers+text",
            marker=dict(
                size=12,
                color=point_colors,
                line=dict(width=1.5, color="#ffffff"),
                opacity=0.85,
            ),
            text=[f"{d[-5:]}" for d in d_list],
            textposition="top center",
            hovertext=hover_texts,
            hoverinfo="text",
            name="歷史交易日",
        )
    )

    trend_desc = "震盪平緩"
    if np.std(g_arr) > 1e-6 and np.std(r_arr) > 1e-6:
        try:
            slope, intercept = np.polyfit(g_arr, r_arr, 1)
            corr_mat = np.corrcoef(g_arr, r_arr)
            correlation = (
                corr_mat[0, 1] if not np.isnan(corr_mat[0, 1]) else 0.0
            )
            r_squared = correlation**2

            x_line = np.linspace(min(g_arr) - 0.2, max(g_arr) + 0.2, 50)
            y_line = slope * x_line + intercept

            trend_desc = "順勢延續動能" if slope > 0 else "均值回歸 (Fade the Gap)"
            fig.add_trace(
                go.Scatter(
                    x=x_line,
                    y=y_line,
                    mode="lines",
                    line=dict(color="#38bdf8", width=2, dash="dash"),
                    name=f"OLS 迴歸線 (斜率={slope:+.2f}, R²={r_squared:.2f})",
                )
            )
        except Exception:
            pass

    fig.add_hline(y=0, line_width=1, line_color="#64748b", line_dash="solid")
    fig.add_vline(x=0, line_width=1, line_color="#64748b", line_dash="solid")

    fig.update_layout(
        title=(
            "<b>跳空幅度 vs. 盤中開盤至收盤漲跌散布圖 (趨勢特性:"
            f" {trend_desc})</b>"
        ),
        xaxis=dict(
            title="<b>開盤跳空幅度 Gap (%)</b>",
            ticksuffix="%",
            gridcolor="#334155",
            zerolinecolor="#64748b",
        ),
        yaxis=dict(
            title="<b>開盤進場至收盤漲跌幅 (%)</b>",
            ticksuffix="%",
            gridcolor="#334155",
            zerolinecolor="#64748b",
        ),
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        font={"color": "#f8fafc"},
        legend=dict(
            orientation="h",
            yanchor="bottom",
            y=1.02,
            xanchor="right",
            x=1,
        ),
        height=380,
        margin=dict(l=20, r=20, t=50, b=20),
    )
    return fig


def render_gauge(prob_up: float, target_date: Optional[datetime.date] = None):
    date_title = f"{target_date.strftime('%Y/%m/%d')} " if target_date else ""
    title_text = f"<b>加權指數 {date_title}上漲勝率預測 P(Up)</b>"

    fig = go.Figure(
        go.Indicator(
            mode="gauge+number",
            value=prob_up * 100,
            domain={"x": [0, 1], "y": [0, 1]},
            title={
                "text": title_text,
                "font": {"size": 20, "color": "#f8fafc"},
            },
            number={"suffix": "%", "font": {"size": 36, "color": "#f8fafc"}},
            gauge={
                "axis": {
                    "range": [0, 100],
                    "tickwidth": 1,
                    "tickcolor": "#94a3b8",
                },
                "bar": {"color": "#f43f5e" if prob_up >= 0.5 else "#10b981"},
                "bgcolor": "#1e293b",
                "borderwidth": 1,
                "bordercolor": "#334155",
                "steps": [
                    {"range": [0, 45], "color": "rgba(16, 185, 129, 0.3)"},
                    {"range": [45, 55], "color": "rgba(148, 163, 184, 0.2)"},
                    {"range": [55, 100], "color": "rgba(244, 63, 94, 0.3)"},
                ],
                "threshold": {
                    "line": {"color": "#ffffff", "width": 3},
                    "thickness": 0.75,
                    "value": prob_up * 100,
                },
            },
        )
    )
    fig.update_layout(
        paper_bgcolor="rgba(0,0,0,0)",
        font={"color": "#f8fafc"},
        height=320,
        margin=dict(l=20, r=20, t=50, b=20),
    )
    return fig



def render_waterfall(
    contributions: dict,
    tag_extra: str = "",
    selected_features: Optional[List[str]] = None,
):
    label_map = {
        "foreign_5d_net_flow": f"1. [正交籌碼] 外資5日現貨+借券淨動能{tag_extra}",
        "foreign_sbl_hedge_div": f"2. [正交籌碼] 外資現貨/借券避險背離度{tag_extra}",
        "tx_oi_diff": f"3. 單日未平倉增減變動量 ΔOI{tag_extra}",
        "usdtwd_ret": "4. 美元兌台幣變動 (USD/TWD)",
        "us_semi_core": "5. [正交美股] 半導體核心動能 (SOX/TSM/NVDA)",
        "tsm_sox_spread": "6. [超額價差] 台積電 ADR − 費半 (TSM-SOX)",
        "nvda_sox_spread": "7. [超額價差] 輝達 AI − 費半 (NVDA-SOX)",
        "vix_chg": "8. 美股 VIX 恐慌指數變動 (ΔVIX)",
        "basis_ex_ah_spread": "9. [純結構價差] 期現貨價差 − 夜盤漲跌",
        "txf_ah_ret": "10. 台指期盤後夜盤漲跌幅 (%)",
        "ma_trend_score": "11. [技術合成] 中長均線多空架構分數 (-1~+1)",
    }
    if selected_features is not None and len(selected_features) > 0:
        active_keys = [k for k in contributions.keys() if k in selected_features]
    else:
        active_keys = list(contributions.keys())

    labels = [label_map.get(k, k) for k in active_keys]
    values = [contributions[k] for k in active_keys]
    colors = ["#f43f5e" if v >= 0 else "#10b981" for v in values]

    fig = go.Figure(
        go.Bar(
            x=values,
            y=labels,
            orientation="h",
            marker_color=colors,
            text=[f"{v:+.3f}" for v in values],
            textposition="auto",
        )
    )
    fig.update_layout(
        title=(
            f"<b>入選 {len(active_keys)} 大關鍵特徵因子對開盤進場 Log-Odds 邊際貢獻 (Beta × Z-Score)</b>"
        ),
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        xaxis=dict(
            title="邊際貢獻 (大於 0 偏多，小於 0 偏空)",
            gridcolor="#334155",
            zerolinecolor="#64748b",
        ),
        yaxis=dict(autorange="reversed"),
        font={"color": "#f8fafc"},
        height=420,
        margin=dict(l=20, r=20, t=40, b=20),
    )
    return fig


# -----------------------------------------------------------------------------
# 5. 共用樣本外預測計算與 360 交易日（前270日樣本內 / 後90日樣本外）原生 Excel 匯出
# -----------------------------------------------------------------------------
def save_parquet_atomic(df: pd.DataFrame, file_path: str) -> None:
    """原子寫入 Parquet：先寫入暫存檔再覆蓋，避免寫入中斷造成檔案損毀"""
    tmp_path = f"{file_path}.tmp"
    try:
        df.to_parquet(tmp_path, index=True)
        os.replace(tmp_path, file_path)
    except Exception:
        try:
            if os.path.exists(tmp_path):
                os.remove(tmp_path)
        except Exception:
            pass
        df.to_parquet(file_path, index=True)


def load_oos_signal_ledger(ledger_path: str) -> pd.DataFrame:
    """讀取永久存檔之實盤歷史訊號日誌 Parquet（若不存在則回傳空表）"""
    expected_cols = [
        "Prob_Up",
        "Prob_Up_Pct",
        "Threshold_Bull",
        "Threshold_Bear",
        "Stop_Loss_Pct",
        "Live_Signal",
        "US_Date",
        "US_Event",
        "Model_Config",
        "Logged_At",
    ]
    if os.path.exists(ledger_path) and os.path.getsize(ledger_path) > 0:
        try:
            ledger_df = pd.read_parquet(ledger_path)
            if not ledger_df.empty:
                ledger_df.index = pd.to_datetime(ledger_df.index).normalize()
                ledger_df.index.name = "Date"
                # keep='first' 確保最早鎖定之實盤訊號永不被後續覆寫
                ledger_df = ledger_df[~ledger_df.index.duplicated(keep="first")].sort_index()
                for c in expected_cols:
                    if c not in ledger_df.columns:
                        ledger_df[c] = np.nan
                return ledger_df[expected_cols]
        except Exception:
            pass
    empty_df = pd.DataFrame(columns=expected_cols)
    empty_df.index = pd.DatetimeIndex([], name="Date")
    return empty_df


def _resolve_live_signal_label(
    prob_pct: float,
    threshold_bull: float,
    threshold_bear: float,
) -> Tuple[str, float, float]:
    """依多空門檻計算當日實盤訊號標籤"""
    eff_bull = float(threshold_bull)
    eff_bear = float(threshold_bear)
    if prob_pct >= eff_bull:
        sig_label = "📈 多方訊號"
    elif prob_pct <= eff_bear:
        sig_label = "📉 空方訊號"
    elif prob_pct >= 50.0:
        sig_label = "⚪ 觀望/多單緩衝"
    else:
        sig_label = "⚪ 觀望/空單緩衝"
    return sig_label, eff_bull, eff_bear


def compute_oos_predictions(
    oos_eval_df: pd.DataFrame,
    hist_df_full: pd.DataFrame,
    hist_twse: Optional[pd.DataFrame],
    hist_taifex: Optional[pd.DataFrame],
    hist_sbl: Optional[pd.DataFrame],
    engine: TaiexLogisticEngine,
    locked_ledger_df: Optional[pd.DataFrame] = None,
) -> Tuple[list, list, list]:
    """嚴格依 T-1 因果對齊計算樣本外逐日預測勝率、對齊美股日期與重大總經事件；若傳入 locked_ledger_df 則優先鎖定歷史日誌勝率不重算"""
    calc_probs = []
    decision_us_dates = []
    decision_us_events = []

    if oos_eval_df is None or oos_eval_df.empty:
        return calc_probs, decision_us_dates, decision_us_events

    twse_valid = hist_twse if (hist_twse is not None and not hist_twse.empty) else pd.DataFrame()
    taifex_valid = hist_taifex if (hist_taifex is not None and not hist_taifex.empty) else pd.DataFrame()
    sbl_valid = hist_sbl if (hist_sbl is not None and not hist_sbl.empty) else pd.DataFrame()

    for i in range(len(oos_eval_df)):
        current_date_idx = oos_eval_df.index[i]
        curr_row = oos_eval_df.loc[current_date_idx]
        prior_rows = hist_df_full[hist_df_full.index < current_date_idx]
        if not prior_rows.empty:
            prev_tw_row = prior_rows.iloc[-1]
            prev_date_idx = prior_rows.index[-1]
        else:
            prev_tw_row = curr_row
            prev_date_idx = current_date_idx

        f_val = 0.0
        if not twse_valid.empty and "foreign_net" in twse_valid.columns:
            matched_twse = twse_valid[twse_valid.index < current_date_idx].dropna(subset=["foreign_net"])
            if not matched_twse.empty:
                f_val = float(matched_twse.iloc[-5:]["foreign_net"].sum())

        tx_oi_diff_val = 0.0
        if not taifex_valid.empty and "tx_foreign_oi" in taifex_valid.columns:
            matched_taifex = taifex_valid[taifex_valid.index < current_date_idx].dropna(subset=["tx_foreign_oi"])
            if len(matched_taifex) >= 2:
                tx_oi_diff_val = float(matched_taifex.iloc[-1]["tx_foreign_oi"] - matched_taifex.iloc[-2]["tx_foreign_oi"])

        sbl_5d_chg_val = 0.0
        if not sbl_valid.empty and "sbl_balance" in sbl_valid.columns:
            matched_sbl = sbl_valid[sbl_valid.index < current_date_idx].dropna(subset=["sbl_balance"])
            if len(matched_sbl) >= 6:
                sbl_5d_chg_val = float(matched_sbl.iloc[-1]["sbl_balance"] - matched_sbl.iloc[-6]["sbl_balance"])

        hist_feat = {
            "foreign_net": f_val,
            "tx_oi_diff": tx_oi_diff_val,
            "usdtwd_ret": float(curr_row.get("usdtwd_ret", 0.0)),
            "sox_ret": float(curr_row["sox_ret"]),
            "tsm_ret": float(curr_row["tsm_ret"]),
            "nvda_ret": float(curr_row.get("nvda_ret", 0.0)),
            "vix_chg": float(curr_row.get("vix_chg", 0.0)),
            "basis_ret": float(curr_row.get("basis_ret", prev_tw_row.get("basis_ret", 0.0))),
            "txf_ah_ret": float(curr_row.get("txf_ah_ret", prev_tw_row.get("txf_ah_ret", 0.0))),
            # --- 技術分析相關變數區塊 (嚴格取 T-1 前一交易日數據) ---
            "ma60_bias": float(prev_tw_row.get("ma60_bias", 0.0)),
            "ma125_bias": float(prev_tw_row.get("ma125_bias", 0.0)),
            "ma60_ma125": float(prev_tw_row.get("ma60_ma125", 0.0)),
            # --- 借券放空籌碼面 (嚴格取 T-1 減 T-6 過往5日變動) ---
            "sbl_5d_chg": sbl_5d_chg_val,
        }

        curr_dt_norm = pd.to_datetime(current_date_idx).normalize()
        locked_prob = None
        if (
            locked_ledger_df is not None
            and not locked_ledger_df.empty
            and curr_dt_norm in locked_ledger_df.index
            and "Prob_Up" in locked_ledger_df.columns
        ):
            val_locked = locked_ledger_df.loc[curr_dt_norm, "Prob_Up"]
            if isinstance(val_locked, pd.Series):
                val_locked = val_locked.iloc[0]
            if pd.notna(val_locked):
                locked_prob = float(val_locked)

        if locked_prob is not None:
            p = locked_prob
        else:
            p, _ = engine.predict(hist_feat)
        calc_probs.append(round(p, 4))
        decision_us_dates.append(curr_row.get("us_date", prev_date_idx.date()))
        decision_us_events.append(curr_row.get("us_event", ""))

    return calc_probs, decision_us_dates, decision_us_events


@st.cache_data(show_spinner=False, max_entries=16, ttl=3600)
def cached_compute_oos_predictions(
    oos_eval_df: pd.DataFrame,
    hist_df_full: pd.DataFrame,
    hist_twse: Optional[pd.DataFrame],
    hist_taifex: Optional[pd.DataFrame],
    hist_sbl: Optional[pd.DataFrame],
    engine_state: Dict[str, object],
    transform_mode: str,
    auto_select_features: bool,
    decay_half_life: Optional[float],
    label_horizon: int,
    locked_ledger_df: Optional[pd.DataFrame] = None,
) -> Tuple[list, list, list]:
    """以 @st.cache_data 快取樣本外逐日預測勝率計算結果，調整門檻或拖曳滑桿時免重算"""
    eng = TaiexLogisticEngine(
        transform_mode=transform_mode,
        auto_select_features=auto_select_features,
        decay_half_life=decay_half_life,
        label_horizon=label_horizon,
    )
    eng.load_state_dict(engine_state)
    return compute_oos_predictions(
        oos_eval_df=oos_eval_df,
        hist_df_full=hist_df_full,
        hist_twse=hist_twse,
        hist_taifex=hist_taifex,
        hist_sbl=hist_sbl,
        engine=eng,
        locked_ledger_df=locked_ledger_df,
    )


def sync_oos_signal_ledger(
    ledger_path: str,
    oos_eval_df: pd.DataFrame,
    hist_df_full: pd.DataFrame,
    hist_twse: Optional[pd.DataFrame],
    hist_taifex: Optional[pd.DataFrame],
    hist_sbl: Optional[pd.DataFrame],
    engine: TaiexLogisticEngine,
    target_date: datetime.date,
    live_true_features: Dict[str, float],
    live_us_date: datetime.date,
    live_us_event: str,
    threshold_bull: float,
    threshold_bear: float,
    stop_loss_pct: float,
    model_config_tag: str,
    refresh_target_date: bool = False,
    skip_target_lock: bool = False,
) -> Tuple[pd.DataFrame, int]:
    """
    不可變歷史訊號日誌同步引擎（Parquet 永久存檔 + 差集增量補算 + 05:00 收盤後才鎖定防呆）：
    1. 讀取既有 oos_signal_ledger.parquet，已存檔且於 05:00 後定稿之日期絕對鎖定、永不覆寫。
    2. 僅針對「帳本尚未收錄之新增日期」（含樣本外缺失日與已達 05:00 收盤之當日目標預測日）執行補算並原子寫入。
    3. 目標預測日若尚未達當日台灣時間 05:00（美股與台指期夜盤尚未收盤），僅試算顯示、不寫入鎖定。
    4. 若目標預測日曾於 05:00 前被誤鎖，於 05:00 後開啟時將自動覆寫為正式定稿勝率。
    """
    ledger_df = load_oos_signal_ledger(ledger_path)
    existing_dates = set(ledger_df.index)
    now_tw = get_tw_now()
    now_ts_str = now_tw.strftime("%Y-%m-%d %H:%M:%S")
    new_records = []

    # (A) 僅針對 oos_eval_df 中尚未存檔的新增交易日進行補算
    if oos_eval_df is not None and not oos_eval_df.empty:
        oos_norm_dates = [pd.to_datetime(d).normalize() for d in oos_eval_df.index]
        missing_mask = [d not in existing_dates for d in oos_norm_dates]
        if any(missing_mask):
            missing_oos_df = oos_eval_df.loc[missing_mask].copy()
            miss_probs, miss_us_dates, miss_us_events = compute_oos_predictions(
                missing_oos_df,
                hist_df_full,
                hist_twse,
                hist_taifex,
                hist_sbl,
                engine,
                locked_ledger_df=None,
            )
            for idx_pos, dt_raw in enumerate(missing_oos_df.index):
                dt_norm = pd.to_datetime(dt_raw).normalize()
                p_val = round(float(miss_probs[idx_pos]), 4)
                p_pct = round(p_val * 100.0, 2)

                sig_label, eff_bull, eff_bear = _resolve_live_signal_label(
                    p_pct,
                    threshold_bull,
                    threshold_bear,
                )
                new_records.append(
                    {
                        "Date": dt_norm,
                        "Prob_Up": p_val,
                        "Prob_Up_Pct": p_pct,
                        "Threshold_Bull": eff_bull,
                        "Threshold_Bear": eff_bear,
                        "Stop_Loss_Pct": float(stop_loss_pct),
                        "Live_Signal": sig_label,
                        "US_Date": str(miss_us_dates[idx_pos]),
                        "US_Event": str(miss_us_events[idx_pos] or ""),
                        "Model_Config": model_config_tag,
                        "Logged_At": now_ts_str,
                    }
                )
                existing_dates.add(dt_norm)

    # (B) 檢查當日目標預測日 (T)：須達目標日台灣時間 05:00 後（美股與台指期夜盤收盤）才允許鎖定寫入
    target_d = pd.to_datetime(target_date).date()
    target_dt_norm = pd.to_datetime(target_d).normalize()
    can_lock_target = (not skip_target_lock) and (
        (now_tw.date() > target_d)
        or (now_tw.date() == target_d and now_tw.time() >= datetime.time(5, 0))
    )

    target_obj_changed = False
    was_premature_lock = False
    if target_dt_norm in existing_dates and not ledger_df.empty and target_dt_norm in ledger_df.index:
        try:
            prev_cfg_val = ledger_df.loc[target_dt_norm, "Model_Config"]
            if isinstance(prev_cfg_val, pd.Series):
                prev_cfg_val = prev_cfg_val.iloc[0]
            prev_cfg_str = str(prev_cfg_val or "")
            curr_obj_token = next((p for p in str(model_config_tag).split("|") if p.startswith("OBJ:")), "")
            if curr_obj_token and curr_obj_token not in prev_cfg_str:
                target_obj_changed = True

            # 檢核既有紀錄是否為目標日 05:00 前誤寫的盤中預覽值
            prev_logged_val = ledger_df.loc[target_dt_norm, "Logged_At"]
            if isinstance(prev_logged_val, pd.Series):
                prev_logged_val = prev_logged_val.iloc[0]
            prev_logged_dt = pd.to_datetime(prev_logged_val, errors="coerce")
            lock_cutoff_dt = pd.Timestamp(datetime.datetime.combine(target_d, datetime.time(5, 0)))
            if pd.notna(prev_logged_dt) and prev_logged_dt < lock_cutoff_dt:
                was_premature_lock = True
        except Exception:
            target_obj_changed = False
            was_premature_lock = False

    should_refresh_target = bool(refresh_target_date or target_obj_changed or was_premature_lock)
    target_updated = False
    if can_lock_target and ((target_dt_norm not in existing_dates) or should_refresh_target):
        live_p, _ = engine.predict(live_true_features)
        live_p = round(float(live_p), 4)
        live_p_pct = round(live_p * 100.0, 2)

        sig_label, eff_bull, eff_bear = _resolve_live_signal_label(
            live_p_pct,
            threshold_bull,
            threshold_bear,
        )
        target_rec = {
            "Date": target_dt_norm,
            "Prob_Up": live_p,
            "Prob_Up_Pct": live_p_pct,
            "Threshold_Bull": eff_bull,
            "Threshold_Bear": eff_bear,
            "Stop_Loss_Pct": float(stop_loss_pct),
            "Live_Signal": sig_label,
            "US_Date": str(live_us_date),
            "US_Event": str(live_us_event or ""),
            "Model_Config": model_config_tag,
            "Logged_At": now_ts_str,
        }
        new_records = [r for r in new_records if r["Date"] != target_dt_norm]
        new_records.append(target_rec)
        target_updated = True

    newly_added_cnt = len(new_records)
    if newly_added_cnt > 0:
        new_df = pd.DataFrame(new_records).set_index("Date")
        new_df.index = pd.to_datetime(new_df.index).normalize()
        if ledger_df.empty:
            merged_df = new_df.sort_index()
        else:
            base_ledger = ledger_df.copy()
            if target_updated and should_refresh_target and target_dt_norm in base_ledger.index:
                base_ledger = base_ledger.drop(index=target_dt_norm)
            merged_df = pd.concat([base_ledger, new_df])
            # keep='first' 嚴格保證過往歷史紀錄永不被新紀錄覆寫（僅目標預測日於重跑尋優、目標變更或修復誤鎖時更新）
            merged_df = merged_df[~merged_df.index.duplicated(keep="first")].sort_index()
        try:
            save_parquet_atomic(merged_df, ledger_path)
        except Exception as e:
            st.warning(f"⚠️ 寫入實盤歷史訊號日誌 Parquet 失敗: {e}")
        return merged_df, newly_added_cnt

    return ledger_df, 0


def export_360_days_to_excel_with_summary(
    hist_df: pd.DataFrame,
    hist_twse: pd.DataFrame,
    hist_taifex: pd.DataFrame,
    engine: TaiexLogisticEngine,
    best_bull: int,
    best_bear: int,
    cost_rate_pct: float = 0.03,
    best_stop_loss_pct: float = 0.0,
    hist_sbl: Optional[pd.DataFrame] = None,
    oos_eval_df: Optional[pd.DataFrame] = None,
    train_days: int = 270,
    oos_days: int = 90,
    locked_ledger_df: Optional[pd.DataFrame] = None,
    hist_df_pool: Optional[pd.DataFrame] = None,
) -> Tuple[bytes, str, str]:
    export_df = hist_df.copy()
    export_df.index = pd.to_datetime(export_df.index).normalize()

    # 1. 嚴格對齊現貨三大法人買賣超 (外資、投信、自營商)
    if (
        hist_twse is not None
        and not hist_twse.empty
        and "foreign_net" in hist_twse.columns
    ):
        twse_clean = hist_twse[~hist_twse.index.duplicated(keep="last")].copy()
        twse_clean.index = pd.to_datetime(twse_clean.index).normalize()
        twse_clean = twse_clean.sort_index()
        s_f_cum5 = twse_clean["foreign_net"].dropna().rolling(5, min_periods=1).sum()
        export_df["外資現貨買賣超(億元)"] = twse_clean["foreign_net"].reindex(export_df.index)
        export_df["外資累計5日現貨買賣超(億元)"] = s_f_cum5.reindex(export_df.index)
        export_df["投信現貨買賣超(億元)"] = (
            twse_clean["trust_net"].reindex(export_df.index)
            if "trust_net" in twse_clean.columns
            else np.nan
        )
        export_df["自營商現貨買賣超(億元)"] = (
            twse_clean["dealer_net"].reindex(export_df.index)
            if "dealer_net" in twse_clean.columns
            else np.nan
        )
    else:
        export_df["外資現貨買賣超(億元)"] = np.nan
        export_df["外資累計5日現貨買賣超(億元)"] = np.nan
        export_df["投信現貨買賣超(億元)"] = np.nan
        export_df["自營商現貨買賣超(億元)"] = np.nan

    # 2. 嚴格對齊臺指期三大法人未平倉淨額與單日未平倉增減變動量 (口)
    if (
        hist_taifex is not None
        and not hist_taifex.empty
        and "tx_foreign_oi" in hist_taifex.columns
    ):
        taifex_clean = hist_taifex[~hist_taifex.index.duplicated(keep="last")].copy()
        taifex_clean.index = pd.to_datetime(taifex_clean.index).normalize()
        s_aligned_oi = taifex_clean["tx_foreign_oi"].reindex(export_df.index)
        s_aligned_oi_diff = s_aligned_oi.ffill().diff().fillna(0.0)

        missing_oi_count = s_aligned_oi.isna().sum()
        if missing_oi_count > 0:
            st.warning(f"⚠️ 外資期指留倉有 {missing_oi_count} 個交易日查無官方紀錄，已標註為未公告 (NaN)。")

        export_df["外資期指未平倉淨額(口)"] = s_aligned_oi
        export_df["外資期指單日未平倉增減變動量(口)"] = s_aligned_oi_diff
        export_df["投信期指未平倉淨額(口)"] = (
            taifex_clean["tx_trust_oi"].reindex(export_df.index)
            if "tx_trust_oi" in taifex_clean.columns
            else np.nan
        )
        export_df["自營商期指未平倉淨額(口)"] = (
            taifex_clean["tx_dealer_oi"].reindex(export_df.index)
            if "tx_dealer_oi" in taifex_clean.columns
            else np.nan
        )
    else:
        export_df["外資期指未平倉淨額(口)"] = np.nan
        export_df["外資期指單日未平倉增減變動量(口)"] = 0.0
        export_df["投信期指未平倉淨額(口)"] = np.nan
        export_df["自營商期指未平倉淨額(口)"] = np.nan

    # 2-B. 嚴格對齊整體借券賣出餘額與過往5日變動 (張) — 先於含期初緩衝日之完整序列計算 diff(5)，再對齊匯出日期
    if (
        hist_sbl is not None
        and not hist_sbl.empty
        and "sbl_balance" in hist_sbl.columns
    ):
        sbl_clean = hist_sbl[~hist_sbl.index.duplicated(keep="last")].copy()
        sbl_clean.index = pd.to_datetime(sbl_clean.index).normalize()
        sbl_clean = sbl_clean.sort_index()
        union_sbl_idx = sbl_clean.index.union(export_df.index).sort_values()
        s_full_sbl = sbl_clean["sbl_balance"].reindex(union_sbl_idx).ffill()
        s_aligned_sbl = sbl_clean["sbl_balance"].reindex(export_df.index)
        s_aligned_sbl_5d = s_full_sbl.diff(5).reindex(export_df.index).fillna(0.0)
        export_df["整體借券賣出餘額(張)"] = s_aligned_sbl
        export_df["借券賣出餘額過往5日變動(張)"] = s_aligned_sbl_5d
    else:
        export_df["整體借券賣出餘額(張)"] = np.nan
        export_df["借券賣出餘額過往5日變動(張)"] = 0.0

    # 補齊潛在空值
    for us_c in ["usdtwd_ret", "sox_ret", "tsm_ret", "nvda_ret", "vix_close", "vix_chg", "us_date", "basis_ret", "txf_ah_ret", "ma60_bias_pct", "ma125_bias_pct", "ma60_bias", "ma125_bias", "ma60_ma125"]:
        if us_c in export_df.columns:
            export_df[us_c] = export_df[us_c].ffill().bfill()

    # 已移除外資期現幾何共振項與費半×TSM幾何共振項（模型精簡為 13 個解釋變數）

    export_df["nsf_active"] = [float(check_is_nsf_active(d)) for d in export_df.index]
    export_df["國安基金護盤期間(1=是,0=否)"] = export_df["nsf_active"].astype(int)

    total_len = len(export_df)
    n_is_tag = min(train_days, total_len)
    n_oos_tag = min(oos_days, max(0, total_len - n_is_tag))
    n_mid_tag = max(0, total_len - n_is_tag - n_oos_tag)
    sample_tags = (
        [f"前{train_days}日訓練樣本"] * n_is_tag
        + ["區間緩衝(未納入訓練/測試)"] * n_mid_tag
        + [f"後{oos_days}日純樣本外測試"] * n_oos_tag
    )
    export_df["樣本分組"] = sample_tags

    rename_cols = {
        "TWII_Open": "加權指數開盤價",
        "TWII_High": "加權指數最高價",
        "TWII_Low": "加權指數最低價",
        "TWII_Close": "加權指數收盤價",
        "TXF_Open": "近月臺指期開盤價",
        "TXF_High": "近月臺指期最高價",
        "TXF_Low": "近月臺指期最低價",
        "TXF_Close": "近月臺指期收盤價",
        "TXF_Settle": "近月臺指期結算價",
        "TXF_Volume": "近月臺指期成交量(口)",
        "TXF_AH_Open": "近月臺指期盤後夜盤開盤價",
        "TXF_AH_High": "近月臺指期盤後夜盤最高價",
        "TXF_AH_Low": "近月臺指期盤後夜盤最低價",
        "TXF_AH_Close": "近月臺指期盤後夜盤收盤價",
        "TXF_AH_Volume": "近月臺指期盤後夜盤成交量(口)",
        "txf_ah_ret": "台指期盤後夜盤漲跌幅(%)",
        "basis_ret": "期現貨價差率(%)",
        "gap_ret": "加權開盤跳空幅度(%)",
        "ma60_bias_pct": "加權指數60日均線乖離率(%)",
        "ma125_bias_pct": "加權指數125日均線乖離率(%)",
        "ma60_bias": "60日均線正乖離虛擬變數(1=MA60乖離>0)",
        "ma125_bias": "125日均線正乖離虛擬變數(1=MA125乖離>0)",
        "ma60_ma125": "均線多頭排列虛擬變數(1=MA60>MA125)",
        "usdtwd_ret": "美元兌台幣變動(%)",
        "sox_ret": "美股費半漲跌(%)",
        "tsm_ret": "台積電ADR漲跌(%)",
        "nvda_ret": "輝達NVDA漲跌(%)",
        "vix_close": "美股VIX收盤",
        "vix_chg": "美股VIX變動(ΔVIX)",
        "ret_open_to_close": "加權指數開盤至收盤漲跌幅(%)",
        "txf_day_trade_ret": "臺指期當日當沖毛報酬(%)",
        "us_date": "對齊美股交易日",
    }
    export_df = export_df.rename(columns=rename_cols)
    export_df.index.name = "交易日期"

    cols_order = [
        "樣本分組",
        "加權指數開盤價",
        "加權指數最高價",
        "加權指數最低價",
        "加權指數收盤價",
        "加權開盤跳空幅度(%)",
        "加權指數60日均線乖離率(%)",
        "60日均線正乖離虛擬變數(1=MA60乖離>0)",
        "加權指數125日均線乖離率(%)",
        "125日均線正乖離虛擬變數(1=MA125乖離>0)",
        "均線多頭排列虛擬變數(1=MA60>MA125)",
        "近月臺指期開盤價",
        "近月臺指期最高價",
        "近月臺指期最低價",
        "近月臺指期收盤價",
        "近月臺指期結算價",
        "近月臺指期成交量(口)",
        "期現貨價差率(%)",
        "近月臺指期盤後夜盤開盤價",
        "近月臺指期盤後夜盤最高價",
        "近月臺指期盤後夜盤最低價",
        "近月臺指期盤後夜盤收盤價",
        "近月臺指期盤後夜盤成交量(口)",
        "台指期盤後夜盤漲跌幅(%)",
        "臺指期當日當沖毛報酬(%)",
        "外資現貨買賣超(億元)",
        "外資累計5日現貨買賣超(億元)",
        "整體借券賣出餘額(張)",
        "借券賣出餘額過往5日變動(張)",
        "投信現貨買賣超(億元)",
        "自營商現貨買賣超(億元)",
        "外資期指未平倉淨額(口)",
        "外資期指單日未平倉增減變動量(口)",
        "投信期指未平倉淨額(口)",
        "自營商期指未平倉淨額(口)",
        "美元兌台幣變動(%)",
        "對齊美股交易日",
        "美股費半漲跌(%)",
        "台積電ADR漲跌(%)",
        "輝達NVDA漲跌(%)",
        "美股VIX收盤",
        "美股VIX變動(ΔVIX)",
        "國安基金護盤期間(1=是,0=否)",
    ]
    avail_cols = [c for c in cols_order if c in export_df.columns]
    data_sheet_df = export_df[avail_cols]

    # 3. 樣本內（前 270 日）波段留倉會計結算、逐筆明細與結算流水帳
    curve_records = []
    in_trades_display = pd.DataFrame()
    in_ledger_df = pd.DataFrame()

    if engine.in_sample_probs and not engine.in_sample_df.empty:
        probs_pct = [p * 100 for p in engine.in_sample_probs]
        eval_df = engine.in_sample_df
        (
            sigs, positions, gross_rets, costs, net_rets, validation_status, active, correct
        ) = simulate_day_trading_pnl(
            probs_pct, eval_df, best_bull, best_bear, cost_rate_pct,
            stop_loss_pct=best_stop_loss_pct,
        )

        in_dates_list = [d.strftime("%Y-%m-%d") for d in eval_df.index]
        in_open_list = eval_df["TXF_Open"].tolist()
        in_close_list = eval_df["TXF_Close"].tolist()
        in_high_list = eval_df["TXF_High"].tolist() if "TXF_High" in eval_df.columns else in_open_list
        in_low_list = eval_df["TXF_Low"].tolist() if "TXF_Low" in eval_df.columns else in_close_list

        # (A) 提取樣本內逐筆波段留倉明細 (In-Sample Swing Trades)
        in_trades_df = extract_day_trades(
            in_dates_list, in_open_list, in_close_list, positions,
            gross_rets, costs, net_rets,
            high_prices=in_high_list, low_prices=in_low_list,
            signal_types=sigs, stop_loss_pct=best_stop_loss_pct
        )
        if not in_trades_df.empty:
            in_trades_display = in_trades_df.drop(columns=["_net_val"], errors="ignore")

        # (B) 建立樣本內波段留倉市價結算流水帳 (含美股同日對齊、國安基金狀態與重大事件)
        pos_labels = [
            ("🟢 多單留倉 (+1)" if p == 1 else ("🔴 空單留倉 (-1)" if p == -1 else "⚪ 空手無部位 (0)"))
            for p in positions
        ]

        us_align_labels = []
        for d in eval_df.index:
            matched_row = hist_df.loc[d] if d in hist_df.index else None
            if matched_row is not None:
                usd = matched_row.get("us_date", "-")
                ev = matched_row.get("us_event", "")
                us_align_labels.append(f"{usd}" + (f" ({ev})" if ev else ""))
            else:
                us_align_labels.append("-")

        nsf_status_labels = [
            "🛡️ 護盤期間(1)" if check_is_nsf_active(d.date()) == 1 else "未護盤(0)"
            for d in eval_df.index
        ]

        in_ledger_df = pd.DataFrame({
            "樣本類別": ["樣本內訓練 (In-Sample)"] * len(in_dates_list),
            "目標交易日 (T)": in_dates_list,
            "國安基金": nsf_status_labels,
            "近月期開盤 (TXF Open)": [f"{op:,.1f}" if not np.isnan(op) else "-" for op in in_open_list],
            "近月期收盤 (TXF Close)": [f"{cp:,.1f}" if not np.isnan(cp) else "-" for cp in in_close_list],
            "對齊美股結算日": us_align_labels,
            "樣本內預測勝率": [f"{p:.1f}%" for p in probs_pct],
            "策略訊號": sigs,
            "收盤留倉部位": pos_labels,
            "會計執行動作 (開盤平倉/留倉續抱)": validation_status,
            "單日波段毛損益": [f"{gr:+.2f}%" if not np.isnan(gr) else "尚未結算" for gr in gross_rets],
            "當日摩擦成本": [f"-{c:.3f}%" if c > 0 else "0.000%" for c in costs],
            "單日實質淨損益": [f"{nr:+.2f}%" if not np.isnan(nr) else "尚未結算" for nr in net_rets],
        })

        total_swings = len(in_trades_df)
        winning_swings = int((in_trades_df["_net_val"] > 0).sum()) if (total_swings > 0 and "_net_val" in in_trades_df.columns) else 0
        swing_win_rate = (winning_swings / total_swings * 100.0) if total_swings > 0 else 0.0

        total_days = len(eval_df)
        total_gross = sum(gross_rets)
        total_cost = sum(costs)
        total_net = sum(net_rets)
        annualized_net = (total_net / max(total_days, 1)) * 252.0

        net_cum = np.cumsum(net_rets)
        rolling_max = np.maximum.accumulate(net_cum)
        drawdowns = net_cum - rolling_max
        mdd = drawdowns.min() if len(drawdowns) > 0 else 0.0

        valid_trade_rets = [nr for nr, gr, c in zip(net_rets, gross_rets, costs) if (abs(gr) > 1e-9 or c > 0)]
        if len(valid_trade_rets) > 1:
            ret_series = pd.Series(valid_trade_rets) / 100.0
            rf_daily = (1.5 / 100.0) / 252.0
            excess_mean = (ret_series - rf_daily).mean()
            ret_std = ret_series.std()
            sharpe = (excess_mean / ret_std * np.sqrt(252)) if ret_std > 0 else 0.0
            profit_factor = _calc_profit_factor(valid_trade_rets)
            calmar = (annualized_net / abs(mdd)) if abs(mdd) > 0 else (annualized_net if annualized_net > 0 else 0.0)
        else:
            sharpe = 0.0
            profit_factor = _calc_profit_factor(valid_trade_rets) if valid_trade_rets else 0.0
            calmar = 0.0
        trade_profit_factor = (
            _calc_profit_factor(in_trades_df["_net_val"].tolist())
            if (not in_trades_df.empty and "_net_val" in in_trades_df.columns)
            else 0.0
        )

        for d_str, nr, cr in zip(in_dates_list, net_rets, net_cum):
            curve_records.append({
                "交易日期": d_str,
                "單日實質淨損益(%)": round(nr, 3),
                "累計淨值報酬(%)": round(cr, 3),
            })
    else:
        total_swings = 0
        winning_swings = 0
        swing_win_rate = 0.0
        total_gross = 0.0
        total_cost = 0.0
        total_net = 0.0
        annualized_net = 0.0
        mdd = 0.0
        sharpe = 0.0
        calmar = 0.0
        profit_factor = 0.0
        trade_profit_factor = 0.0

    # 4. 樣本外（後 90 日）波段留倉會計結算、逐筆明細、流水帳與績效摘要
    oos_curve_records = []
    oos_trades_display = pd.DataFrame()
    oos_ledger_df = pd.DataFrame()
    oos_total_swings = 0
    oos_winning_swings = 0
    oos_swing_win_rate = 0.0
    oos_total_gross = 0.0
    oos_total_cost = 0.0
    oos_total_net = 0.0
    oos_annualized_net = 0.0
    oos_mdd = 0.0
    oos_sharpe = 0.0
    oos_calmar = 0.0
    oos_profit_factor = 0.0
    oos_trade_profit_factor = 0.0
    oos_sample_len = 0

    oos_target_df = oos_eval_df.copy() if (oos_eval_df is not None and not oos_eval_df.empty) else (
        hist_df.iloc[train_days:].copy() if len(hist_df) > train_days else pd.DataFrame()
    )

    if not oos_target_df.empty:
        oos_sample_len = len(oos_target_df)
        oos_calc_probs, oos_us_dates, oos_us_events = compute_oos_predictions(
            oos_target_df, hist_df, hist_twse, hist_taifex, hist_sbl, engine,
            locked_ledger_df=locked_ledger_df,
        )
        oos_probs_pct = [p * 100.0 for p in oos_calc_probs]
        (
            oos_sigs, oos_positions, oos_gross_rets, oos_costs, oos_net_rets,
            oos_validation_status, oos_active, oos_correct
        ) = simulate_day_trading_pnl(
            oos_probs_pct, oos_target_df, best_bull, best_bear, cost_rate_pct,
            stop_loss_pct=best_stop_loss_pct,
        )

        oos_dates_list = [d.strftime("%Y-%m-%d") for d in oos_target_df.index]
        oos_open_list = oos_target_df["TXF_Open"].tolist()
        oos_close_list = oos_target_df["TXF_Close"].tolist()
        oos_high_list = oos_target_df["TXF_High"].tolist() if "TXF_High" in oos_target_df.columns else oos_open_list
        oos_low_list = oos_target_df["TXF_Low"].tolist() if "TXF_Low" in oos_target_df.columns else oos_close_list

        # (A) 提取樣本外逐筆波段留倉明細 (Out-of-Sample Swing Trades)
        oos_trades_df = extract_day_trades(
            oos_dates_list, oos_open_list, oos_close_list, oos_positions,
            oos_gross_rets, oos_costs, oos_net_rets,
            high_prices=oos_high_list, low_prices=oos_low_list,
            signal_types=oos_sigs, stop_loss_pct=best_stop_loss_pct
        )
        if not oos_trades_df.empty:
            oos_trades_display = oos_trades_df.drop(columns=["_net_val"], errors="ignore")

        # (B) 建立樣本外波段留倉市價結算流水帳 (與樣本內格式完全一致)
        oos_pos_labels = [
            ("🟢 多單留倉 (+1)" if p == 1 else ("🔴 空單留倉 (-1)" if p == -1 else "⚪ 空手無部位 (0)"))
            for p in oos_positions
        ]
        oos_us_align_labels = [
            f"{usd}" + (f" ({ev})" if ev else "")
            for usd, ev in zip(oos_us_dates, oos_us_events)
        ] if len(oos_us_dates) == len(oos_dates_list) else ["-"] * len(oos_dates_list)

        oos_nsf_labels = [
            "🛡️ 護盤期間(1)" if check_is_nsf_active(d.date()) == 1 else "未護盤(0)"
            for d in oos_target_df.index
        ]

        oos_ledger_df = pd.DataFrame({
            "樣本類別": ["純樣本外測試 (Out-of-Sample)"] * len(oos_dates_list),
            "目標交易日 (T)": oos_dates_list,
            "國安基金": oos_nsf_labels,
            "近月期開盤 (TXF Open)": [f"{op:,.1f}" if not np.isnan(op) else "-" for op in oos_open_list],
            "近月期收盤 (TXF Close)": [f"{cp:,.1f}" if not np.isnan(cp) else "-" for cp in oos_close_list],
            "對齊美股結算日": oos_us_align_labels,
            "樣本外預測勝率": [f"{p:.1f}%" for p in oos_probs_pct],
            "策略訊號": oos_sigs,
            "收盤留倉部位": oos_pos_labels,
            "會計執行動作 (開盤平倉/留倉續抱)": oos_validation_status,
            "單日波段毛損益": [f"{gr:+.2f}%" if not np.isnan(gr) else "尚未結算" for gr in oos_gross_rets],
            "當日摩擦成本": [f"-{c:.3f}%" if c > 0 else "0.000%" for c in oos_costs],
            "單日實質淨損益": [f"{nr:+.2f}%" if not np.isnan(nr) else "尚未結算" for nr in oos_net_rets],
        })

        oos_total_swings = len(oos_trades_df)
        oos_winning_swings = int((oos_trades_df["_net_val"] > 0).sum()) if (oos_total_swings > 0 and "_net_val" in oos_trades_df.columns) else 0
        oos_swing_win_rate = (oos_winning_swings / oos_total_swings * 100.0) if oos_total_swings > 0 else 0.0

        oos_total_gross = sum(oos_gross_rets)
        oos_total_cost = sum(oos_costs)
        oos_total_net = sum(oos_net_rets)
        oos_annualized_net = (oos_total_net / max(oos_sample_len, 1)) * 252.0

        oos_net_cum = np.cumsum(oos_net_rets)
        oos_rolling_max = np.maximum.accumulate(oos_net_cum)
        oos_drawdowns = oos_net_cum - oos_rolling_max
        oos_mdd = oos_drawdowns.min() if len(oos_drawdowns) > 0 else 0.0

        oos_valid_rets = [nr for nr, gr, c in zip(oos_net_rets, oos_gross_rets, oos_costs) if (abs(gr) > 1e-9 or c > 0)]
        if len(oos_valid_rets) > 1:
            oos_ret_s = pd.Series(oos_valid_rets) / 100.0
            rf_daily_oos = (1.5 / 100.0) / 252.0
            oos_excess_mean = (oos_ret_s - rf_daily_oos).mean()
            oos_ret_std = oos_ret_s.std()
            oos_sharpe = (oos_excess_mean / oos_ret_std * np.sqrt(252)) if oos_ret_std > 0 else 0.0
            oos_profit_factor = _calc_profit_factor(oos_valid_rets)
            oos_calmar = (oos_annualized_net / abs(oos_mdd)) if abs(oos_mdd) > 0 else (oos_annualized_net if oos_annualized_net > 0 else 0.0)
        elif oos_valid_rets:
            oos_profit_factor = _calc_profit_factor(oos_valid_rets)
        oos_trade_profit_factor = (
            _calc_profit_factor(oos_trades_df["_net_val"].tolist())
            if (not oos_trades_df.empty and "_net_val" in oos_trades_df.columns)
            else 0.0
        )

        for d_str, nr, cr in zip(oos_dates_list, oos_net_rets, oos_net_cum):
            oos_curve_records.append({
                "交易日期": d_str,
                "單日實質淨損益(%)": round(nr, 3),
                "累計淨值報酬(%)": round(cr, 3),
            })

    target_score_val = swing_win_rate
    summary_records = [
        {"統計項目 (Metrics)": "數據母體採樣長度", "數值 / 指標 (Values)": f"總計 {len(hist_df)} 個台股真實交易日"},
        {"統計項目 (Metrics)": "訓練標籤波段週期 (Label Horizon)", "數值 / 指標 (Values)": f"{engine.label_horizon} 日波段方向 (TXF_Open_{{t+{engine.label_horizon}}} > TXF_Open_t)"},
        {"統計項目 (Metrics)": "時間衰減權重 (sample_weight 半衰期)", "數值 / 指標 (Values)": f"指數衰減 (半衰期 {int(engine.decay_half_life)} 交易日)" if (engine.decay_half_life and engine.decay_half_life > 0) else "不啟用 (等權重)"},
        {"統計項目 (Metrics)": "候選解釋變數母體與自動篩選", "數值 / 指標 (Values)": f"自 13 個候選因子中自動篩選保留 {len(engine.selected_features)} 個高影響力關鍵變數 (剔除 {len(engine.eliminated_features)} 個雜訊變數)"},
        {"統計項目 (Metrics)": "入選關鍵解釋變數清單 (Selected Features)", "數值 / 指標 (Values)": ", ".join(engine.selected_features)},
        {"統計項目 (Metrics)": "模型訓練樣本範圍 (In-Sample)", "數值 / 指標 (Values)": f"前 {len(eval_df) if engine.in_sample_probs else 0} 個台股真實交易日"},
        {"統計項目 (Metrics)": "純樣本外測試範圍 (Out-of-Sample)", "數值 / 指標 (Values)": f"後 {oos_sample_len if oos_sample_len > 0 else oos_days} 個台股真實交易日 (嚴格盲測)"},
        {"統計項目 (Metrics)": "多方波段發動門檻 (3x3 最佳中心)", "數值 / 指標 (Values)": f"{best_bull}%"},
        {"統計項目 (Metrics)": "空方波段防禦門檻 (3x3 最佳中心)", "數值 / 指標 (Values)": f"{best_bear}%"},
        {"統計項目 (Metrics)": "最佳化停損百分比 (Stop-Loss %, 不停利)", "數值 / 指標 (Values)": f"-{best_stop_loss_pct:.1f}%" if best_stop_loss_pct > 0 else "不設停損"},
        {"統計項目 (Metrics)": "樣本內波段總交易筆數 (Total Swings)", "數值 / 指標 (Values)": f"{total_swings} 筆"},
        {"統計項目 (Metrics)": "樣本內獲利波段 / 虧損波段筆數", "數值 / 指標 (Values)": f"{winning_swings} 筆 / {total_swings - winning_swings} 筆"},
        {"統計項目 (Metrics)": "樣本內波段實質勝率 (Swing Win Rate)", "數值 / 指標 (Values)": f"{swing_win_rate:.2f}%"},
        {"統計項目 (Metrics)": "樣本內波段毛報酬 / 摩擦成本", "數值 / 指標 (Values)": f"{total_gross:+.2f}% / -{total_cost:.3f}%"},
        {"統計項目 (Metrics)": "樣本內波段實質累積淨報酬 (Net Return)", "數值 / 指標 (Values)": f"{total_net:+.2f}%"},
        {"統計項目 (Metrics)": "優化目標分數 [波段累計勝率 (%)]", "數值 / 指標 (Values)": f"{target_score_val:.2f}%"},
        {"統計項目 (Metrics)": "樣本內年化實質淨報酬率 (Annualized Return)", "數值 / 指標 (Values)": f"{annualized_net:+.2f}%"},
        {"統計項目 (Metrics)": "樣本內最大淨值回撤 (Max Drawdown, MDD)", "數值 / 指標 (Values)": f"{mdd:.2f}%"},
        {"統計項目 (Metrics)": "樣本內年化夏普比率 (Sharpe Ratio, Rf=1.5%)", "數值 / 指標 (Values)": f"{sharpe:.2f}"},
        {"統計項目 (Metrics)": "樣本內卡瑪比率 (Calmar Ratio, 年化/|MDD|)", "數值 / 指標 (Values)": f"{calmar:.2f}"},
        {"統計項目 (Metrics)": "樣本內獲利因子 (Profit Factor, 每日 / 逐筆波段)", "數值 / 指標 (Values)": f"每日: {_fmt_pf(profit_factor)} ｜ 逐筆: {_fmt_pf(trade_profit_factor)}"},
    ]
    summary_df = pd.DataFrame(summary_records)
    curve_df = pd.DataFrame(curve_records) if curve_records else pd.DataFrame(columns=["交易日期", "單日實質淨損益(%)", "累計淨值報酬(%)"])

    oos_summary_records = [
        {"統計項目 (Metrics)": "數據母體採樣長度", "數值 / 指標 (Values)": f"總計 {len(hist_df)} 個台股真實交易日 (前{train_days}日訓練 / 後{oos_sample_len}日樣本外)"},
        {"統計項目 (Metrics)": "訓練標籤波段週期 (Label Horizon)", "數值 / 指標 (Values)": f"{engine.label_horizon} 日波段方向 (TXF_Open_{{t+{engine.label_horizon}}} > TXF_Open_t)"},
        {"統計項目 (Metrics)": "時間衰減權重 (sample_weight 半衰期)", "數值 / 指標 (Values)": f"指數衰減 (半衰期 {int(engine.decay_half_life)} 交易日)" if (engine.decay_half_life and engine.decay_half_life > 0) else "不啟用 (等權重)"},
        {"統計項目 (Metrics)": "入選關鍵解釋變數清單 (Selected Features)", "數值 / 指標 (Values)": ", ".join(engine.selected_features)},
        {"統計項目 (Metrics)": "純樣本外測試範圍 (Out-of-Sample)", "數值 / 指標 (Values)": f"後 {oos_sample_len} 個台股真實交易日 (嚴格盲測)"},
        {"統計項目 (Metrics)": f"套用多方波段發動門檻 (來自前{train_days}日尋優)", "數值 / 指標 (Values)": f"{best_bull}%"},
        {"統計項目 (Metrics)": f"套用空方波段防禦門檻 (來自前{train_days}日尋優)", "數值 / 指標 (Values)": f"{best_bear}%"},
        {"統計項目 (Metrics)": "套用最佳化停損百分比 (Stop-Loss %, 不停利)", "數值 / 指標 (Values)": f"-{best_stop_loss_pct:.1f}%" if best_stop_loss_pct > 0 else "不設停損"},
        {"統計項目 (Metrics)": "樣本外波段總交易筆數 (Total Swings)", "數值 / 指標 (Values)": f"{oos_total_swings} 筆"},
        {"統計項目 (Metrics)": "樣本外獲利波段 / 虧損波段筆數", "數值 / 指標 (Values)": f"{oos_winning_swings} 筆 / {oos_total_swings - oos_winning_swings} 筆"},
        {"統計項目 (Metrics)": "樣本外波段實質勝率 (OOS Swing Win Rate)", "數值 / 指標 (Values)": f"{oos_swing_win_rate:.2f}%"},
        {"統計項目 (Metrics)": "樣本外波段毛報酬 / 摩擦成本", "數值 / 指標 (Values)": f"{oos_total_gross:+.2f}% / -{oos_total_cost:.3f}%"},
        {"統計項目 (Metrics)": "樣本外波段實質累積淨報酬 (OOS Net Return)", "數值 / 指標 (Values)": f"{oos_total_net:+.2f}%"},
        {"統計項目 (Metrics)": "樣本外年化實質淨報酬率 (Annualized Return)", "數值 / 指標 (Values)": f"{oos_annualized_net:+.2f}%"},
        {"統計項目 (Metrics)": "樣本外最大淨值回撤 (OOS Max Drawdown, MDD)", "數值 / 指標 (Values)": f"{oos_mdd:.2f}%"},
        {"統計項目 (Metrics)": "樣本外年化夏普比率 (OOS Sharpe Ratio, Rf=1.5%)", "數值 / 指標 (Values)": f"{oos_sharpe:.2f}"},
        {"統計項目 (Metrics)": "樣本外卡瑪比率 (OOS Calmar Ratio, 年化/|MDD|)", "數值 / 指標 (Values)": f"{oos_calmar:.2f}"},
        {"統計項目 (Metrics)": "樣本外獲利因子 (OOS Profit Factor, 每日 / 逐筆波段)", "數值 / 指標 (Values)": f"每日: {_fmt_pf(oos_profit_factor)} ｜ 逐筆: {_fmt_pf(oos_trade_profit_factor)}"},
    ]
    oos_summary_df = pd.DataFrame(oos_summary_records)
    oos_curve_df = pd.DataFrame(oos_curve_records) if oos_curve_records else pd.DataFrame(columns=["交易日期", "單日實質淨損益(%)", "累計淨值報酬(%)"])

    # 5. 實盤歷史訊號日誌 (Parquet) 獨立績效摘要、逐筆波段交易明細、市價結算流水帳與淨值曲線
    live_summary_df = pd.DataFrame()
    live_trades_display = pd.DataFrame()
    live_daily_ledger_df = pd.DataFrame()
    live_curve_df = pd.DataFrame(columns=["交易日期", "單日實質淨損益(%)", "累計淨值報酬(%)"])
    live_sharpe = 0.0
    live_mdd = 0.0
    live_settled_days = 0

    if locked_ledger_df is not None and not locked_ledger_df.empty:
        live_src = locked_ledger_df.copy()
        live_src.index = pd.to_datetime(live_src.index).normalize()
        live_src = live_src[~live_src.index.duplicated(keep="first")].sort_index()

        # 組合臺指期開高低收行情對照表（優先採用 hist_df_pool / hist_df，並以本地 1200d/720d/360d Parquet 快取補強更早期實盤日期）
        base_price_src = hist_df_pool if (hist_df_pool is not None and not hist_df_pool.empty) else hist_df
        price_cols = [c for c in ["TXF_Open", "TXF_High", "TXF_Low", "TXF_Close"] if c in base_price_src.columns]
        price_lookup_df = base_price_src[price_cols].copy()
        price_lookup_df.index = pd.to_datetime(price_lookup_df.index).normalize()
        price_lookup_df = price_lookup_df[~price_lookup_df.index.duplicated(keep="last")].sort_index()

        for txf_cache_path in ["txf_prices_1200d.parquet", "txf_prices_720d.parquet", "txf_prices_360d.parquet"]:
            if os.path.exists(txf_cache_path):
                try:
                    disk_txf = pd.read_parquet(txf_cache_path)
                    if not disk_txf.empty:
                        disk_txf.index = pd.to_datetime(disk_txf.index).normalize()
                        disk_txf = disk_txf[~disk_txf.index.duplicated(keep="last")].sort_index()
                        disk_p_cols = [c for c in ["TXF_Open", "TXF_High", "TXF_Low", "TXF_Close"] if c in disk_txf.columns]
                        if disk_p_cols:
                            price_lookup_df = price_lookup_df.combine_first(disk_txf[disk_p_cols])
                except Exception:
                    pass

        live_eval_df = price_lookup_df.reindex(live_src.index)
        for req_pc in ["TXF_Open", "TXF_High", "TXF_Low", "TXF_Close"]:
            if req_pc not in live_eval_df.columns:
                live_eval_df[req_pc] = np.nan

        # 逐日還原實盤當時鎖定之勝率、多空門檻與停損百分比
        live_probs_pct = []
        live_bulls = []
        live_bears = []
        live_stops = []
        for idx_dt, lrow in live_src.iterrows():
            p_pct_val = lrow.get("Prob_Up_Pct", np.nan)
            if pd.isna(p_pct_val):
                p_raw = lrow.get("Prob_Up", np.nan)
                p_pct_val = float(p_raw) * 100.0 if pd.notna(p_raw) else 50.0
            else:
                p_pct_val = float(p_pct_val)
            b_val = float(lrow["Threshold_Bull"]) if ("Threshold_Bull" in lrow and pd.notna(lrow["Threshold_Bull"])) else float(best_bull)
            s_val = float(lrow["Threshold_Bear"]) if ("Threshold_Bear" in lrow and pd.notna(lrow["Threshold_Bear"])) else float(best_bear)
            sl_val = float(lrow["Stop_Loss_Pct"]) if ("Stop_Loss_Pct" in lrow and pd.notna(lrow["Stop_Loss_Pct"])) else float(best_stop_loss_pct)
            live_probs_pct.append(p_pct_val)
            live_bulls.append(b_val)
            live_bears.append(s_val)
            live_stops.append(sl_val)

        (
            live_sigs, live_positions, live_gross_rets, live_costs, live_net_rets,
            live_validation_status, live_active, live_correct
        ) = simulate_day_trading_pnl(
            live_probs_pct, live_eval_df, live_bulls, live_bears, cost_rate_pct,
            stop_loss_pct=live_stops,
        )

        live_dates_list = [d.strftime("%Y-%m-%d") for d in live_eval_df.index]
        live_open_list = live_eval_df["TXF_Open"].tolist()
        live_close_list = live_eval_df["TXF_Close"].tolist()
        live_high_list = live_eval_df["TXF_High"].tolist()
        live_low_list = live_eval_df["TXF_Low"].tolist()

        # (A) 實盤波段逐筆交易明細
        live_trades_df = extract_day_trades(
            live_dates_list, live_open_list, live_close_list, live_positions,
            live_gross_rets, live_costs, live_net_rets,
            high_prices=live_high_list, low_prices=live_low_list,
            signal_types=live_sigs, stop_loss_pct=live_stops,
        )
        if not live_trades_df.empty:
            live_trades_display = live_trades_df.drop(columns=["_net_val"], errors="ignore")

        # (B) 實盤波段市價結算流水帳
        live_pos_labels = [
            ("🟢 多單留倉 (+1)" if p == 1 else ("🔴 空單留倉 (-1)" if p == -1 else "⚪ 空手無部位 (0)"))
            for p in live_positions
        ]
        live_us_labels = []
        for idx_dt, lrow in live_src.iterrows():
            usd = str(lrow.get("US_Date", "-")) if pd.notna(lrow.get("US_Date", np.nan)) else "-"
            ev = str(lrow.get("US_Event", "")) if pd.notna(lrow.get("US_Event", np.nan)) else ""
            live_us_labels.append(f"{usd}" + (f" ({ev})" if ev else ""))

        live_nsf_labels = [
            "🛡️ 護盤期間(1)" if check_is_nsf_active(d.date()) == 1 else "未護盤(0)"
            for d in live_eval_df.index
        ]
        live_logged_at = [
            str(lrow.get("Logged_At", "-")) if pd.notna(lrow.get("Logged_At", np.nan)) else "-"
            for _, lrow in live_src.iterrows()
        ]
        live_thresh_labels = [
            f"多≥{b:.0f}% / 空≤{s:.0f}%"
            for b, s in zip(live_bulls, live_bears)
        ]
        live_sl_labels = [
            f"-{sl:.1f}%" if sl > 0 else "無停損"
            for sl in live_stops
        ]

        live_daily_ledger_df = pd.DataFrame({
            "樣本類別": ["實盤歷史訊號日誌 (Live Parquet)"] * len(live_dates_list),
            "目標交易日 (T)": live_dates_list,
            "鎖定時間 (Logged_At)": live_logged_at,
            "鎖定多/空門檻": live_thresh_labels,
            "鎖定停損%": live_sl_labels,
            "國安基金": live_nsf_labels,
            "近月期開盤 (TXF Open)": [f"{op:,.1f}" if not np.isnan(op) else "待開盤" for op in live_open_list],
            "近月期收盤 (TXF Close)": [f"{cp:,.1f}" if not np.isnan(cp) else "待收盤" for cp in live_close_list],
            "對齊美股結算日": live_us_labels,
            "實盤鎖定勝率": [f"{p:.1f}%" for p in live_probs_pct],
            "策略訊號": live_sigs,
            "收盤留倉部位": live_pos_labels,
            "會計執行動作 (開盤平倉/留倉續抱)": live_validation_status,
            "單日波段毛損益": [
                f"{gr:+.2f}%" if (not np.isnan(op) and not np.isnan(cp)) else "待結算"
                for gr, op, cp in zip(live_gross_rets, live_open_list, live_close_list)
            ],
            "當日摩擦成本": [
                f"-{c:.3f}%" if c > 0 else "0.000%"
                for c in live_costs
            ],
            "單日實質淨損益": [
                f"{nr:+.2f}%" if (not np.isnan(op) and not np.isnan(cp)) else "待結算"
                for nr, op, cp in zip(live_net_rets, live_open_list, live_close_list)
            ],
        })

        # (C) 實盤績效統計指標（僅以已開收盤結算日計算年化與淨值曲線）
        settled_mask = [not (np.isnan(op) or np.isnan(cp)) for op, cp in zip(live_open_list, live_close_list)]
        live_total_days = len(live_dates_list)
        live_settled_days = sum(settled_mask)
        live_pending_days = live_total_days - live_settled_days

        live_total_swings = len(live_trades_df)
        live_winning_swings = (
            int((live_trades_df["_net_val"] > 0).sum())
            if (live_total_swings > 0 and "_net_val" in live_trades_df.columns)
            else 0
        )
        live_swing_win_rate = (live_winning_swings / live_total_swings * 100.0) if live_total_swings > 0 else 0.0

        settled_gross = [gr for gr, ok in zip(live_gross_rets, settled_mask) if ok]
        settled_costs = [c for c, ok in zip(live_costs, settled_mask) if ok]
        settled_nets = [nr for nr, ok in zip(live_net_rets, settled_mask) if ok]
        settled_dates = [d for d, ok in zip(live_dates_list, settled_mask) if ok]

        live_total_gross = sum(settled_gross)
        live_total_cost = sum(settled_costs)
        live_total_net = sum(settled_nets)
        live_annualized_net = (live_total_net / max(live_settled_days, 1)) * 252.0 if live_settled_days > 0 else 0.0

        if settled_nets:
            live_net_cum = np.cumsum(settled_nets)
            live_rolling_max = np.maximum.accumulate(live_net_cum)
            live_drawdowns = live_net_cum - live_rolling_max
            live_mdd = float(live_drawdowns.min()) if len(live_drawdowns) > 0 else 0.0
            live_curve_df = pd.DataFrame([
                {
                    "交易日期": d_str,
                    "單日實質淨損益(%)": round(nr, 3),
                    "累計淨值報酬(%)": round(cr, 3),
                }
                for d_str, nr, cr in zip(settled_dates, settled_nets, live_net_cum)
            ])
        else:
            live_mdd = 0.0

        live_valid_rets = [nr for nr, gr, c in zip(settled_nets, settled_gross, settled_costs) if (abs(gr) > 1e-9 or c > 0)]
        if len(live_valid_rets) > 1:
            live_ret_s = pd.Series(live_valid_rets) / 100.0
            rf_daily_live = (1.5 / 100.0) / 252.0
            live_excess_mean = (live_ret_s - rf_daily_live).mean()
            live_ret_std = live_ret_s.std()
            live_sharpe = (live_excess_mean / live_ret_std * np.sqrt(252)) if live_ret_std > 0 else 0.0
            live_pf_daily = _calc_profit_factor(live_valid_rets)
            live_calmar = (live_annualized_net / abs(live_mdd)) if abs(live_mdd) > 0 else (live_annualized_net if live_annualized_net > 0 else 0.0)
        else:
            live_sharpe = 0.0
            live_pf_daily = _calc_profit_factor(live_valid_rets) if live_valid_rets else 0.0
            live_calmar = 0.0

        live_pf_trade = (
            _calc_profit_factor(live_trades_df["_net_val"].tolist())
            if (not live_trades_df.empty and "_net_val" in live_trades_df.columns)
            else 0.0
        )

        live_span_str = f"{live_dates_list[0]} ~ {live_dates_list[-1]}" if live_dates_list else "-"
        live_summary_records = [
            {"統計項目 (Metrics)": "實盤日誌資料來源", "數值 / 指標 (Values)": "永久鎖定歷史訊號日誌 (oos_signal_ledger.parquet)"},
            {"統計項目 (Metrics)": "實盤日誌涵蓋期間", "數值 / 指標 (Values)": live_span_str},
            {"統計項目 (Metrics)": "實盤日誌總筆數 (已結算 / 待結算)", "數值 / 指標 (Values)": f"共 {live_total_days} 日（已結算 {live_settled_days} 日 / 待結算 {live_pending_days} 日）"},
            {"統計項目 (Metrics)": "門檻與停損套用基準", "數值 / 指標 (Values)": "嚴格依各日鎖定之 Threshold_Bull / Threshold_Bear / Stop_Loss_Pct 結算（純停損、不停利）"},
            {"統計項目 (Metrics)": "單趟摩擦成本率", "數值 / 指標 (Values)": f"{cost_rate_pct:.3f}%（建倉與平倉各扣單趟，留倉續抱不重複扣費）"},
            {"統計項目 (Metrics)": "實盤波段總交易筆數 (Total Swings)", "數值 / 指標 (Values)": f"{live_total_swings} 筆"},
            {"統計項目 (Metrics)": "實盤獲利波段 / 虧損波段筆數", "數值 / 指標 (Values)": f"{live_winning_swings} 筆 / {live_total_swings - live_winning_swings} 筆"},
            {"統計項目 (Metrics)": "實盤波段實質勝率 (Live Swing Win Rate)", "數值 / 指標 (Values)": f"{live_swing_win_rate:.2f}%"},
            {"統計項目 (Metrics)": "實盤波段毛報酬 / 摩擦成本", "數值 / 指標 (Values)": f"{live_total_gross:+.2f}% / -{live_total_cost:.3f}%"},
            {"統計項目 (Metrics)": "實盤波段實質累積淨報酬 (Live Net Return)", "數值 / 指標 (Values)": f"{live_total_net:+.2f}%"},
            {"統計項目 (Metrics)": "實盤年化實質淨報酬率 (Annualized Return)", "數值 / 指標 (Values)": f"{live_annualized_net:+.2f}%"},
            {"統計項目 (Metrics)": "實盤最大淨值回撤 (Live Max Drawdown, MDD)", "數值 / 指標 (Values)": f"{live_mdd:.2f}%"},
            {"統計項目 (Metrics)": "實盤年化夏普比率 (Live Sharpe Ratio, Rf=1.5%)", "數值 / 指標 (Values)": f"{live_sharpe:.2f}"},
            {"統計項目 (Metrics)": "實盤卡瑪比率 (Live Calmar Ratio, 年化/|MDD|)", "數值 / 指標 (Values)": f"{live_calmar:.2f}"},
            {"統計項目 (Metrics)": "實盤獲利因子 (Live Profit Factor, 每日 / 逐筆波段)", "數值 / 指標 (Values)": f"每日: {_fmt_pf(live_pf_daily)} ｜ 逐筆: {_fmt_pf(live_pf_trade)}"},
        ]
        live_summary_df = pd.DataFrame(live_summary_records)

    try:
        import openpyxl
        from openpyxl.chart import LineChart, Reference

        output = io.BytesIO()
        with pd.ExcelWriter(output, engine="openpyxl") as writer:
            is_summary_sheet = f"{train_days}日樣本內績效摘要"
            oos_summary_sheet = f"{oos_days}日樣本外績效摘要"

            # 1. 樣本內績效統計摘要表
            summary_df.to_excel(writer, sheet_name=is_summary_sheet, index=False)

            # 2. 樣本外績效統計摘要表
            oos_summary_df.to_excel(writer, sheet_name=oos_summary_sheet, index=False)

            # 3. 樣本內逐筆波段留倉交易明細
            if not in_trades_display.empty:
                in_trades_display.to_excel(writer, sheet_name="樣本內波段逐筆交易明細", index=False)

            # 4. 樣本外逐筆波段留倉交易明細
            if not oos_trades_display.empty:
                oos_trades_display.to_excel(writer, sheet_name="樣本外波段逐筆交易明細", index=False)

            # 5. 樣本內市價結算流水帳
            if not in_ledger_df.empty:
                in_ledger_df.to_excel(writer, sheet_name="樣本內波段市價結算流水帳", index=False)

            # 6. 樣本外市價結算流水帳
            if not oos_ledger_df.empty:
                oos_ledger_df.to_excel(writer, sheet_name="樣本外波段市價結算流水帳", index=False)

            # 7. 樣本內淨值走勢數據
            if not curve_df.empty:
                curve_df.to_excel(writer, sheet_name="樣本內淨值曲線數據", index=False)

            # 8. 樣本外淨值走勢數據
            if not oos_curve_df.empty:
                oos_curve_df.to_excel(writer, sheet_name="樣本外淨值曲線數據", index=False)

            # 9. 360 日台股真實歷史與因子行情明細
            data_sheet_df.to_excel(writer, sheet_name=f"{len(data_sheet_df)}日台股真實交易數據")

            # 10. 實盤績效摘要（依永久存檔之實盤歷史訊號日誌結算）
            if not live_summary_df.empty:
                live_summary_df.to_excel(writer, sheet_name="實盤績效摘要", index=False)

            # 11. 實盤波段逐筆交易明細
            if not live_trades_display.empty:
                live_trades_display.to_excel(writer, sheet_name="實盤波段逐筆交易明細", index=False)

            # 12. 實盤波段市價結算流水帳
            if not live_daily_ledger_df.empty:
                live_daily_ledger_df.to_excel(writer, sheet_name="實盤波段市價結算流水帳", index=False)

            # 13. 實盤淨值曲線數據
            if not live_curve_df.empty:
                live_curve_df.to_excel(writer, sheet_name="實盤淨值曲線數據", index=False)

            # 14. 永久存檔之實盤歷史訊號日誌原始表 (Parquet Ledger)
            if locked_ledger_df is not None and not locked_ledger_df.empty:
                ledger_export_df = locked_ledger_df.copy()
                ledger_export_df.index = pd.to_datetime(ledger_export_df.index).strftime("%Y-%m-%d")
                ledger_export_df.index.name = "預測交易日"
                ledger_export_df.to_excel(writer, sheet_name="實盤歷史訊號日誌(Parquet)")

            wb = writer.book

            def _add_equity_chart(ws_target, ws_data, df_data, title_str, line_color, skip_n=20):
                chart = LineChart()
                chart.title = title_str
                chart.style = 2
                chart.legend = None
                chart.y_axis.title = "累積淨報酬率 (%)"
                chart.y_axis.delete = False
                chart.y_axis.tickLblPos = "nextTo"
                chart.y_axis.numFmt = "0.0"
                chart.x_axis.title = "交易日期"
                chart.x_axis.delete = False
                chart.x_axis.tickLblPos = "low"
                chart.x_axis.tickLblSkip = skip_n
                chart.x_axis.tickMarkSkip = skip_n
                chart.width = 24
                chart.height = 14
                data_ref = Reference(ws_data, min_col=3, min_row=1, max_row=len(df_data) + 1)
                cats_ref = Reference(ws_data, min_col=1, min_row=2, max_row=len(df_data) + 1)
                chart.add_data(data_ref, titles_from_data=True)
                chart.set_categories(cats_ref)
                if chart.series:
                    s1 = chart.series[0]
                    s1.graphicalProperties.line.solidFill = line_color
                    s1.graphicalProperties.line.width = 22000
                ws_target.add_chart(chart, "E2")

            if not curve_df.empty:
                _add_equity_chart(
                    wb[is_summary_sheet],
                    wb["樣本內淨值曲線數據"],
                    curve_df,
                    f"前{train_days}日臺指期樣本內波段累計淨值走勢圖 (Sharpe: {sharpe:.2f}, MDD: {mdd:.2f}%)",
                    "0284C7",
                    skip_n=max(1, len(curve_df) // 20),
                )

            if not oos_curve_df.empty:
                _add_equity_chart(
                    wb[oos_summary_sheet],
                    wb["樣本外淨值曲線數據"],
                    oos_curve_df,
                    f"後{oos_sample_len}日臺指期純樣本外(OOS)波段累計淨值走勢圖 (Sharpe: {oos_sharpe:.2f}, MDD: {oos_mdd:.2f}%)",
                    "F43F5E",
                    skip_n=max(1, len(oos_curve_df) // 20),
                )

            if not live_summary_df.empty and not live_curve_df.empty:
                _add_equity_chart(
                    wb["實盤績效摘要"],
                    wb["實盤淨值曲線數據"],
                    live_curve_df,
                    f"實盤歷史訊號日誌波段累計淨值走勢圖 (已結算{live_settled_days}日 | Sharpe: {live_sharpe:.2f}, MDD: {live_mdd:.2f}%)",
                    "10B981",
                    skip_n=max(1, len(live_curve_df) // 20),
                )

        return (
            output.getvalue(),
            "xlsx",
            "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
        )
    except ImportError:
        summary_text = f"# ===== {len(hist_df)}日數據 (前{train_days}日訓練 / 後{oos_days}日樣本外) 績效統計摘要表 =====\n"
        for _, r in summary_df.iterrows():
            summary_text += f"# [樣本內] {r['統計項目 (Metrics)']}: {r['數值 / 指標 (Values)']}\n"
        for _, r in oos_summary_df.iterrows():
            summary_text += f"# [樣本外] {r['統計項目 (Metrics)']}: {r['數值 / 指標 (Values)']}\n"
        if not live_summary_df.empty:
            for _, r in live_summary_df.iterrows():
                summary_text += f"# [實盤日誌] {r['統計項目 (Metrics)']}: {r['數值 / 指標 (Values)']}\n"
        summary_text += "# =========================================================\n\n"
        csv_body = data_sheet_df.to_csv(encoding="utf-8-sig")
        final_csv_bytes = (summary_text + csv_body).encode("utf-8-sig")
        return (
            final_csv_bytes,
            "csv",
            "text/csv",
        )


@st.cache_data(show_spinner=False, max_entries=8)
def cached_export_360_excel(
    hist_df: pd.DataFrame,
    hist_twse: Optional[pd.DataFrame],
    hist_taifex: Optional[pd.DataFrame],
    engine_state: Dict[str, object],
    transform_mode: str,
    auto_select_features: bool,
    decay_half_life: Optional[float],
    label_horizon: int,
    best_bull: int,
    best_bear: int,
    cost_rate_pct: float,
    best_stop_loss_pct: float,
    hist_sbl: Optional[pd.DataFrame],
    oos_eval_df: Optional[pd.DataFrame],
    train_days: int,
    oos_days: int,
    locked_ledger_df: Optional[pd.DataFrame],
    hist_df_pool: Optional[pd.DataFrame],
) -> Tuple[bytes, str, str]:
    """以 @st.cache_data 快取 14 工作表 Excel 產出，避免滑桿試算時重複繪製與封裝活頁簿"""
    eng = TaiexLogisticEngine(
        transform_mode=transform_mode,
        auto_select_features=auto_select_features,
        decay_half_life=decay_half_life,
        label_horizon=label_horizon,
    )
    eng.load_state_dict(engine_state)
    return export_360_days_to_excel_with_summary(
        hist_df=hist_df,
        hist_twse=hist_twse,
        hist_taifex=hist_taifex,
        engine=eng,
        best_bull=best_bull,
        best_bear=best_bear,
        cost_rate_pct=cost_rate_pct,
        best_stop_loss_pct=best_stop_loss_pct,
        hist_sbl=hist_sbl,
        oos_eval_df=oos_eval_df,
        train_days=train_days,
        oos_days=oos_days,
        locked_ledger_df=locked_ledger_df,
        hist_df_pool=hist_df_pool,
    )



# -----------------------------------------------------------------------------
# 6. 主程式入口（封裝於 main() 內，確保 Windows 多進程子 Worker 匯入模組時不重複執行 Streamlit UI）
# -----------------------------------------------------------------------------
def main():
    # -----------------------------------------------------------------------------
    # 頁面基本配置（採用寬螢幕與暗色系量化終端風格）
    # -----------------------------------------------------------------------------
    st.set_page_config(
        page_title="多因子次日近月台指期漲跌機率監控儀表板 v2026.11",
        page_icon="📈",
        layout="wide",
        initial_sidebar_state="expanded",
    )

    st.markdown(
        """
    <style>
        .metric-card {
            background-color: #1a1e24;
            border-radius: 8px;
            padding: 15px;
            border-left: 4px solid #f43f5e;
            margin-bottom: 10px;
        }
        .metric-value {
            font-size: 1.8rem;
            font-weight: bold;
        }
        .text-bullish { color: #f43f5e; } /* 台股紅漲 */
        .text-bearish { color: #10b981; } /* 台股綠跌 */

        /* 強制隱藏 Streamlit metric delta 預設自動生成的箭頭 svg */
        [data-testid="stMetricDelta"] svg {
            display: none !important;
        }
    </style>
    """,
        unsafe_allow_html=True,
    )


    if not check_password():
        st.stop()

    # -----------------------------------------------------------------------------
    # 6. Streamlit 介面佈局與資料載入
    # -----------------------------------------------------------------------------
    pipeline = MarketDataPipeline()

    st.sidebar.header("🕹️ 多因子特徵監控與波段留倉模擬器")

    auth_col1, auth_col2 = st.sidebar.columns([3, 2])
    with auth_col1:
        current_user = st.session_state.get("current_user", "使用者")
        st.caption(f"🟢 使用者: **{current_user}**")
    with auth_col2:
        if st.button("登出", use_container_width=True):
            st.session_state["authenticated"] = False
            st.session_state["current_user"] = None
            for _pk in [
                "_prefs_loaded_user",
                "_last_saved_prefs",
                "_last_data_window_days",
                "_last_sample_split_sig",
                "pref_enable_signal_ledger",
                "pref_fixed_weight_option",
                "pref_feature_select_option",
                "pref_stop_loss_option",
                "input_data_window_days",
                "input_train_sample_days",
                "input_oos_test_days",
                "pref_auto_opt_decay_horizon",
                "pref_decay_idx",
                "pref_label_horizon_val",
                "_pending_joint_opt_sync",
                "_prev_auto_opt_checked",
                "_joint_opt_run_nonce",
                "_excel_ready_sig",
                "_excel_payload",
                "_active_joint_opt_res",
                "_active_joint_opt_key",
                "_active_joint_opt_source",
                "_trigger_model_opt_once",
                "_force_recompute_opt_once",
            ]:
                st.session_state.pop(_pk, None)
            st.rerun()

    st.sidebar.markdown("---")

    with st.sidebar.expander(
        "💾 本地磁碟快取狀態面板 (1200日 Parquet Cache - 含夜盤數據)", expanded=True
    ):
        twse_info = pipeline.get_cache_file_info(pipeline.twse_parquet_path)
        taifex_info = pipeline.get_cache_file_info(pipeline.taifex_parquet_path)
        txf_price_info = pipeline.get_cache_file_info(pipeline.txf_price_parquet_path)
        sbl_info = pipeline.get_cache_file_info(pipeline.sbl_parquet_path)
        yf_market_info = pipeline.get_cache_file_info(pipeline.yf_market_parquet_path)
        ledger_info = pipeline.get_cache_file_info(pipeline.signal_ledger_parquet_path)

        st.markdown("**證交所現貨買賣超快取** (`twse_chip_1200d.parquet`)")
        if twse_info["exists"]:
            st.caption(
                f"📦 大小: `{twse_info['size_str']}` | 筆數:"
                f" `{twse_info['records_str']}`\n\n🕒 更新:"
                f" `{twse_info['mtime_str']}`\n\n📅 涵蓋: `{twse_info['span_str']}`"
            )
        else:
            st.caption("⚪ 尚未建立本地檔案")

        st.markdown("**期交所期指留倉淨額快取** (`taifex_chip_1200d.parquet`)")
        if taifex_info["exists"]:
            st.caption(
                f"📦 大小: `{taifex_info['size_str']}` | 筆數:"
                f" `{taifex_info['records_str']}`\n\n🕒 更新:"
                f" `{taifex_info['mtime_str']}`\n\n📅 涵蓋:"
                f" `{taifex_info['span_str']}`"
            )
        else:
            st.caption("⚪ 尚未建立本地檔案")

        st.markdown("**期交所近月臺指期日盤+盤後夜盤快取** (`txf_prices_1200d.parquet`)")
        if txf_price_info["exists"]:
            st.caption(
                f"📦 大小: `{txf_price_info['size_str']}` | 筆數:"
                f" `{txf_price_info['records_str']}`\n\n🕒 更新:"
                f" `{txf_price_info['mtime_str']}`\n\n📅 涵蓋:"
                f" `{txf_price_info['span_str']}`"
            )
        else:
            st.caption("⚪ 尚未建立本地檔案")

        st.markdown("**證交所整體借券賣出餘額快取** (`twse_sbl_1200d.parquet`)")
        if sbl_info["exists"]:
            st.caption(
                f"📦 大小: `{sbl_info['size_str']}` | 筆數:"
                f" `{sbl_info['records_str']}`\n\n🕒 更新:"
                f" `{sbl_info['mtime_str']}`\n\n📅 涵蓋:"
                f" `{sbl_info['span_str']}`"
            )
        else:
            st.caption("⚪ 尚未建立本地檔案")

        st.markdown("**Yahoo Finance 台美股與匯率行情快取** (`yf_market_1200d.parquet`)")
        if yf_market_info["exists"]:
            st.caption(
                f"📦 大小: `{yf_market_info['size_str']}` | 筆數:"
                f" `{yf_market_info['records_str']}`\n\n🕒 更新:"
                f" `{yf_market_info['mtime_str']}`\n\n📅 涵蓋: `{yf_market_info['span_str']}`"
            )
        else:
            st.caption("⚪ 尚未建立本地檔案")

        st.markdown("**🔒 實盤歷史訊號日誌** (`oos_signal_ledger.parquet`)")
        if ledger_info["exists"]:
            st.caption(
                f"📦 大小: `{ledger_info['size_str']}` | 筆數:"
                f" `{ledger_info['records_str']}`\n\n🕒 更新:"
                f" `{ledger_info['mtime_str']}`\n\n📅 涵蓋: `{ledger_info['span_str']}`"
            )
        else:
            st.caption("⚪ 尚未建立歷史訊號日誌（本次執行後自動建檔）")

        if st.session_state.get("last_cache_audit_report"):
            st.markdown("**🚀 本次啟動 Parquet 增量同步結果**")
            audit_lines = []
            for _ak, _av in st.session_state["last_cache_audit_report"].items():
                audit_lines.append(f"- {_av['label']}：`{_av['status']}`")
            st.caption("\n".join(audit_lines))

        model_cache_info = get_model_disk_cache_info(MODEL_DISK_CACHE_PATH)
        st.markdown("**⚡ Model and Optimal Cache Settings** (`model_opt_cache_1200d.pkl`)")
        if model_cache_info["exists"]:
            _latest_opt_line = (
                f"\n\n📌 {model_cache_info['latest_summary']}"
                if model_cache_info.get("latest_summary")
                else ""
            )
            st.caption(
                f"📦 大小: `{model_cache_info['size_str']}` | 項目:"
                f" `{model_cache_info['entries_str']}`\n\n🕒 更新:"
                f" `{model_cache_info['mtime_str']}`{_latest_opt_line}"
            )
        else:
            st.caption("⚪ 尚未建立尋優快取（點擊左側「🧠 執行模型配適與九宮格尋優」後將永久保留於此）")

        if twse_info["exists"] or taifex_info["exists"] or txf_price_info["exists"] or sbl_info["exists"] or yf_market_info["exists"] or ledger_info["exists"] or model_cache_info["exists"]:
            current_user = st.session_state.get("current_user", "")
            is_admin = (current_user == "admin")

            if is_admin:
                if st.button("🗑️ 清除本地 Parquet 快取", use_container_width=True):
                    gc.collect()
                    gc.collect()

                    cache_files = [
                        pipeline.twse_parquet_path,
                        pipeline.taifex_parquet_path,
                        pipeline.txf_price_parquet_path,
                        pipeline.sbl_parquet_path,
                        pipeline.yf_market_parquet_path,
                        pipeline.non_trading_cache_path,
                        pipeline.txf_ah_cache_path,
                        MODEL_DISK_CACHE_PATH,
                    ]
                
                    deleted_list = []
                    failed_list = []

                    for f_path in cache_files:
                        if os.path.exists(f_path):
                            deleted = False
                            for attempt in range(3):
                                try:
                                    os.remove(f_path)
                                    deleted = True
                                    deleted_list.append(f_path)
                                    break
                                except Exception:
                                    time.sleep(0.15)
                                    gc.collect()

                            if not deleted:
                                try:
                                    with open(f_path, "wb") as f:
                                        f.truncate(0)
                                    deleted_list.append(f"{f_path} (已強制清空內容)")
                                except Exception as e:
                                    failed_list.append(f"{f_path} ({str(e)})")

                    keys_to_clear = [
                        "cached_data",
                        "last_target_date",
                        "_excel_ready_sig",
                        "_excel_payload",
                        "_active_joint_opt_res",
                        "_active_joint_opt_key",
                        "_active_joint_opt_source",
                        "_trigger_model_opt_once",
                        "_force_recompute_opt_once",
                    ]
                    for k in keys_to_clear:
                        st.session_state.pop(k, None)

                    if failed_list:
                        st.error("⚠️ 部分快取因背景程序鎖定未能完全刪除：\n- " + "\n- ".join(failed_list))
                    else:
                        st.cache_data.clear()
                        st.success("✅ 已徹底清除五個本地 Parquet 快取與 @st.cache_data 記憶體快取！下次點選擷取將全面重新抓取。")
                
                    time.sleep(0.5)
                    st.rerun()

                if ledger_info["exists"]:
                    if st.button("🔄 重置實盤歷史訊號日誌 (重建 Parquet)", use_container_width=True, help="僅於更改模型公式或特徵架構時使用；平日看盤請勿重置，以維持實盤歷史訊號不可變性。"):
                        gc.collect()
                        try:
                            os.remove(pipeline.signal_ledger_parquet_path)
                            st.cache_data.clear()
                            st.success("✅ 已重置實盤歷史訊號日誌 (oos_signal_ledger.parquet)，下次執行將重新建立。")
                            time.sleep(0.4)
                            st.rerun()
                        except Exception as e:
                            st.error(f"⚠️ 重置歷史訊號日誌失敗：{e}")
            else:
                st.caption("🔒 **權限限制**：僅系統管理者 (`admin`) 可執行磁碟快取重置。")

    st.sidebar.markdown("---")

    USER_PREFS_PATH = "user_prefs_1200d.json"
    MAX_DATA_WINDOW_DAYS = 1200

    FIXED_WEIGHT_OPTIONS = ["是 (採固定專家權重)", "否 (依解釋變數自動篩選機制動態配適)"]
    FEATURE_SELECT_OPTIONS = ["自動選取高影響力關鍵變數 (VIF守門 + RFE + L1)", "保留全部 11 個正交解釋變數"]
    STOP_LOSS_OPTIONS = ["不需停損", "需停損 (優化自動設定最佳停損%)"]
    LABEL_HORIZON_LABELS = {
        3: "3 日波段方向 (TXF Open t+3 > t)",
        2: "2 日波段方向 (TXF Open t+2 > t)",
        1: "1 日隔夜方向 (TXF Open t+1 > t， ⭐)",
    }
    DEFAULT_SIDEBAR_PREFS = {
        "enable_signal_ledger": True,
        "fixed_weight_option": FIXED_WEIGHT_OPTIONS[1],
        "feature_select_option": FEATURE_SELECT_OPTIONS[0],
        "stop_loss_option": STOP_LOSS_OPTIONS[1],
        "data_window_days": MAX_DATA_WINDOW_DAYS,
        "train_sample_days": 900,
        "oos_test_days": 300,
        "auto_opt_decay_horizon": False,
        "decay_idx": 1,
        "label_horizon_val": 1,
    }

    # 登入或切換帳號時，自動載入該使用者前一次的左側選項設定
    if st.session_state.get("_prefs_loaded_user") != current_user:
        _loaded_prefs = load_user_sidebar_prefs(USER_PREFS_PATH, current_user, DEFAULT_SIDEBAR_PREFS)
        st.session_state["pref_enable_signal_ledger"] = bool(_loaded_prefs["enable_signal_ledger"])
        st.session_state["pref_fixed_weight_option"] = (
            _loaded_prefs["fixed_weight_option"]
            if _loaded_prefs["fixed_weight_option"] in FIXED_WEIGHT_OPTIONS
            else DEFAULT_SIDEBAR_PREFS["fixed_weight_option"]
        )
        _saved_fs_opt = str(_loaded_prefs["feature_select_option"])
        if _saved_fs_opt in FEATURE_SELECT_OPTIONS:
            st.session_state["pref_feature_select_option"] = _saved_fs_opt
        elif _saved_fs_opt.startswith("自動選取"):
            st.session_state["pref_feature_select_option"] = FEATURE_SELECT_OPTIONS[0]
        elif _saved_fs_opt.startswith("保留全部"):
            st.session_state["pref_feature_select_option"] = FEATURE_SELECT_OPTIONS[1]
        else:
            st.session_state["pref_feature_select_option"] = DEFAULT_SIDEBAR_PREFS["feature_select_option"]
        st.session_state["pref_stop_loss_option"] = (
            _loaded_prefs["stop_loss_option"]
            if _loaded_prefs["stop_loss_option"] in STOP_LOSS_OPTIONS
            else DEFAULT_SIDEBAR_PREFS["stop_loss_option"]
        )
        try:
            _w_days = int(_loaded_prefs["data_window_days"])
        except Exception:
            _w_days = MAX_DATA_WINDOW_DAYS
        _w_days = max(80, min(_w_days, MAX_DATA_WINDOW_DAYS))
        _max_tr = max(60, _w_days - 10)
        try:
            _tr_days = int(_loaded_prefs["train_sample_days"])
        except Exception:
            _tr_days = min(_max_tr, max(60, int(round(_w_days * 0.75 / 10.0)) * 10))
        _tr_days = max(60, min(_tr_days, _max_tr))
        _max_oos = max(10, _w_days - _tr_days)
        try:
            _oos_days = int(_loaded_prefs["oos_test_days"])
        except Exception:
            _oos_days = _max_oos
        _oos_days = max(10, min(_oos_days, _max_oos))

        st.session_state["input_data_window_days"] = _w_days
        st.session_state["_last_data_window_days"] = _w_days
        st.session_state["input_train_sample_days"] = _tr_days
        st.session_state["_last_sample_split_sig"] = (_w_days, _tr_days)
        st.session_state["input_oos_test_days"] = _oos_days

        # 防止舊版 user_prefs_360d.json 記憶勾選導致一進入 APP 就自動觸發 12 組重運算卡頓，每次登入一律預設不勾選
        st.session_state["pref_auto_opt_decay_horizon"] = False
        try:
            _d_idx = int(_loaded_prefs["decay_idx"])
        except Exception:
            _d_idx = 1
        # 向下相容舊版 5 選項 (舊版 index=4 為等權重 → 新版 index=3)
        if _d_idx == 4:
            _d_idx = 3
        st.session_state["pref_decay_idx"] = _d_idx if _d_idx in (0, 1, 2, 3) else 1
        try:
            _lh_val = int(_loaded_prefs["label_horizon_val"])
        except Exception:
            _lh_val = 1
        st.session_state["pref_label_horizon_val"] = _lh_val if _lh_val in (3, 2, 1) else 1
        st.session_state["_prefs_loaded_user"] = current_user
        st.session_state["_last_saved_prefs"] = None

    if st.sidebar.button(
        "↺ 還原系統預設選項",
        use_container_width=True,
        help="將左側模型權重、停損、樣本切分與時間衰減等選項重置為系統預設值，並同步更新個人記憶檔。",
    ):
        st.session_state["pref_enable_signal_ledger"] = DEFAULT_SIDEBAR_PREFS["enable_signal_ledger"]
        st.session_state["pref_fixed_weight_option"] = DEFAULT_SIDEBAR_PREFS["fixed_weight_option"]
        st.session_state["pref_feature_select_option"] = DEFAULT_SIDEBAR_PREFS["feature_select_option"]
        st.session_state["pref_stop_loss_option"] = DEFAULT_SIDEBAR_PREFS["stop_loss_option"]
        st.session_state["input_data_window_days"] = DEFAULT_SIDEBAR_PREFS["data_window_days"]
        st.session_state["_last_data_window_days"] = DEFAULT_SIDEBAR_PREFS["data_window_days"]
        st.session_state["input_train_sample_days"] = DEFAULT_SIDEBAR_PREFS["train_sample_days"]
        st.session_state["_last_sample_split_sig"] = (
            DEFAULT_SIDEBAR_PREFS["data_window_days"],
            DEFAULT_SIDEBAR_PREFS["train_sample_days"],
        )
        st.session_state["input_oos_test_days"] = DEFAULT_SIDEBAR_PREFS["oos_test_days"]
        st.session_state["pref_auto_opt_decay_horizon"] = DEFAULT_SIDEBAR_PREFS["auto_opt_decay_horizon"]
        st.session_state["pref_decay_idx"] = DEFAULT_SIDEBAR_PREFS["decay_idx"]
        st.session_state["pref_label_horizon_val"] = DEFAULT_SIDEBAR_PREFS["label_horizon_val"]
        save_user_sidebar_prefs(USER_PREFS_PATH, current_user, DEFAULT_SIDEBAR_PREFS)
        st.session_state["_last_saved_prefs"] = dict(DEFAULT_SIDEBAR_PREFS)
        st.toast("已還原左側系統預設選項！", icon="🔄")
        st.rerun()

    enable_signal_ledger = st.sidebar.checkbox(
        "🔒 啟用實盤歷史訊號日誌鎖定 (Parquet 永久存檔)",
        key="pref_enable_signal_ledger",
        help="開啟後，每日產生之實盤勝率與訊號將永久寫入 oos_signal_ledger.parquet，已存檔日期絕不被未來模型覆寫，僅針對新增日期增量補算。",
    )

    fixed_weight_option = st.sidebar.radio(
        "⚖️ 是否採固定權重",
        FIXED_WEIGHT_OPTIONS,
        key="pref_fixed_weight_option",
        help="預設為「是」：直接採用固定專家權重；若選擇「否」，則依下方解釋變數自動篩選機制動態配適。",
    )
    use_fixed_weights = fixed_weight_option.startswith("是")

    # 固定採用原始線性水準項（已移除左側籌碼特徵變換選項）
    chip_transform_mode = "原始線性水準項"

    feature_select_option = st.sidebar.radio(
        "🧬 解釋變數自動篩選機制",
        FEATURE_SELECT_OPTIONS,
        key="pref_feature_select_option",
        help="預設啟用「自動選取高影響力關鍵變數 (RFE + L1)」：透過遞迴特徵消除 (RFE) 與 L1 Lasso 稀疏正則化，在大幅縮短訓練時間的同時，自動剔除低貢獻或具共線性雜訊之變數，僅保留核心解釋變數！",
    )
    auto_select_flag = feature_select_option.startswith("自動選取")

    # -----------------------------------------------------------------------------
    # 停損設定：預設為「需停損」
    # -----------------------------------------------------------------------------
    stop_loss_option = st.sidebar.radio(
        "🛡️ 是否需停損設定 (純停損、不停利)",
        STOP_LOSS_OPTIONS,
        key="pref_stop_loss_option",
        help="預設為「需停損」：優化過程將自動於候選停損比例 (0.5% ~ 5.0%) 中搜尋使 3×3 九宮格目標分數最大之最佳停損百分比。",
    )
    enable_stop_loss_flag = stop_loss_option.startswith("需停損")

    if "input_data_window_days" not in st.session_state:
        st.session_state["input_data_window_days"] = MAX_DATA_WINDOW_DAYS

    DATA_WINDOW_DAYS = int(
        st.sidebar.number_input(
            f"📦 選用分析樣本筆數 (自 {MAX_DATA_WINDOW_DAYS} 筆中取最近 N 筆)",
            min_value=80,
            max_value=MAX_DATA_WINDOW_DAYS,
            step=10,
            key="input_data_window_days",
            help=f"先自已擷取之 {MAX_DATA_WINDOW_DAYS} 筆台股真實交易日母體中，選取最近 N 筆作為本次分析樣本區間（範圍 80 ~ {MAX_DATA_WINDOW_DAYS} 筆）；調整此數值會直接自本地快取切片，無需重新連網抓取。",
        )
    )

    max_train_allowed = max(60, DATA_WINDOW_DAYS - 10)
    default_train_days = min(
        max_train_allowed,
        max(60, int(round(DATA_WINDOW_DAYS * 0.75 / 10.0)) * 10),
    )
    if (
        "input_train_sample_days" not in st.session_state
        or st.session_state.get("_last_data_window_days") != DATA_WINDOW_DAYS
    ):
        st.session_state["input_train_sample_days"] = default_train_days
        st.session_state["_last_data_window_days"] = DATA_WINDOW_DAYS
    else:
        st.session_state["input_train_sample_days"] = max(
            60, min(int(st.session_state["input_train_sample_days"]), max_train_allowed)
        )

    TRAIN_SAMPLE_DAYS = int(
        st.sidebar.number_input(
            f"📚 樣本內訓練筆數 (自選用 {DATA_WINDOW_DAYS} 筆中設定)",
            min_value=60,
            max_value=max_train_allowed,
            step=10,
            key="input_train_sample_days",
            help=f"自選用之 {DATA_WINDOW_DAYS} 筆樣本中，設定前段用於模型訓練與門檻尋優之交易日數（範圍 60 ~ {max_train_allowed} 筆）。",
        )
    )

    max_oos_allowed = max(10, DATA_WINDOW_DAYS - TRAIN_SAMPLE_DAYS)
    current_split_sig = (DATA_WINDOW_DAYS, TRAIN_SAMPLE_DAYS)
    if (
        "input_oos_test_days" not in st.session_state
        or st.session_state.get("_last_sample_split_sig") != current_split_sig
    ):
        st.session_state["input_oos_test_days"] = max_oos_allowed
        st.session_state["_last_sample_split_sig"] = current_split_sig
    else:
        st.session_state["input_oos_test_days"] = max(
            10, min(int(st.session_state["input_oos_test_days"]), max_oos_allowed)
        )

    OOS_TEST_DAYS = int(
        st.sidebar.number_input(
            f"🧪 盲測樣本外筆數 (OOS，上限 {max_oos_allowed} 筆)",
            min_value=10,
            max_value=max_oos_allowed,
            step=10,
            key="input_oos_test_days",
            help=f"自選用之 {DATA_WINDOW_DAYS} 筆樣本中，設定後段用於純樣本外盲測之交易日數（預設為剩餘全數 {max_oos_allowed} 筆，可於 10 ~ {max_oos_allowed} 筆間自行調整）。",
        )
    )

    unused_gap_days = DATA_WINDOW_DAYS - TRAIN_SAMPLE_DAYS - OOS_TEST_DAYS
    gap_note = f"（中段緩衝未納入 {unused_gap_days} 筆）" if unused_gap_days > 0 else ""
    st.sidebar.caption(
        f"📊 樣本切分：母體 **{MAX_DATA_WINDOW_DAYS}** 筆 $\rightarrow$ 選用最近 **{DATA_WINDOW_DAYS}** 筆（訓練 **{TRAIN_SAMPLE_DAYS}** 筆 ＋ 盲測樣本外 **{OOS_TEST_DAYS}** 筆）{gap_note}"
    )

    hl_25 = max(1, int(round(TRAIN_SAMPLE_DAYS * 0.25)))
    hl_50 = max(1, int(round(TRAIN_SAMPLE_DAYS * 0.50)))
    hl_75 = max(1, int(round(TRAIN_SAMPLE_DAYS * 0.75)))

    decay_option_labels = [
        f"樣本內筆數 25% (半衰期 {hl_25} 交易日)",
        f"樣本內筆數 50% (半衰期 {hl_50} 交易日) ⭐",
        f"樣本內筆數 75% (半衰期 {hl_75} 交易日)",
        f"沒衰退 (樣本內 {TRAIN_SAMPLE_DAYS} 筆等權重)",
    ]
    decay_option_values = [float(hl_25), float(hl_50), float(hl_75), None]

    # 若前一次自動聯合尋優得出新的最佳組合，於下拉選單建立前同步寫入 session_state
    _pending_joint_opt = st.session_state.pop("_pending_joint_opt_sync", None)
    if isinstance(_pending_joint_opt, dict):
        if _pending_joint_opt.get("decay_idx") in (0, 1, 2, 3):
            st.session_state["pref_decay_idx"] = int(_pending_joint_opt["decay_idx"])
        if _pending_joint_opt.get("label_horizon_val") in (3, 2, 1):
            st.session_state["pref_label_horizon_val"] = int(_pending_joint_opt["label_horizon_val"])

    auto_opt_decay_horizon = st.sidebar.checkbox(
        "🤖 自動聯合尋優 (時間衰減權重 × 訓練標籤波段週期)",
        key="pref_auto_opt_decay_horizon",
        help="勾選後待點擊下方「🧠 執行模型配適與九宮格尋優」或「🔄 立即重跑聯合尋優」時，系統將執行 4 種時間衰減半衰期 (25%、50%、75%、沒衰退) × 3 種波段標籤週期 (共 12 組) 聯合尋優。",
    )
    st.session_state["_prev_auto_opt_checked"] = bool(auto_opt_decay_horizon)

    if auto_opt_decay_horizon and not use_fixed_weights:
        if st.sidebar.button("🔄 立即重跑聯合尋優 (強制重算 12 組)", use_container_width=True):
            st.session_state["_joint_opt_run_nonce"] = int(st.session_state.get("_joint_opt_run_nonce", 0)) + 1
            st.session_state["_trigger_model_opt_once"] = True
            st.session_state["_force_recompute_opt_once"] = True
            st.rerun()

    decay_idx = int(
        st.sidebar.selectbox(
            "⏳ 時間衰減權重 (sample_weight 半衰期)",
            options=[0, 1, 2, 3],
            format_func=lambda idx: decay_option_labels[idx],
            key="pref_decay_idx",
            disabled=auto_opt_decay_horizon,
            help=f"提供「樣本內筆數 25% ({hl_25} 交易日)」、「50% ({hl_50} 交易日)」、「75% ({hl_75} 交易日)」與「沒衰退 (等權重)」4 種選項；若已勾選上方「自動聯合尋優」，將自動採用尋優得出之最佳時間衰減權重。",
        )
    )
    decay_choice = decay_option_labels[decay_idx]
    decay_half_life_val = decay_option_values[decay_idx]

    label_horizon_val = int(
        st.sidebar.selectbox(
            "🎯 訓練標籤波段週期 (Label Horizon)",
            options=[3, 2, 1],
            format_func=lambda v: LABEL_HORIZON_LABELS[v],
            key="pref_label_horizon_val",
            disabled=auto_opt_decay_horizon,
            help="設定模型應變數 y 的波段預測跨度：2~3 日波段方向可有效濾除單日雜訊；若已勾選上方「自動聯合尋優」，將自動採用尋優得出之最佳訓練標籤波段週期。",
        )
    )
    label_horizon_choice = LABEL_HORIZON_LABELS[label_horizon_val]
    sidebar_joint_opt_placeholder = st.sidebar.empty()

    # 自動記憶目前使用者的左側選項設定（有變動時原子寫入本地 JSON）
    _curr_sidebar_prefs = {
        "enable_signal_ledger": bool(enable_signal_ledger),
        "fixed_weight_option": fixed_weight_option,
        "feature_select_option": feature_select_option,
        "stop_loss_option": stop_loss_option,
        "data_window_days": int(DATA_WINDOW_DAYS),
        "train_sample_days": int(TRAIN_SAMPLE_DAYS),
        "oos_test_days": int(OOS_TEST_DAYS),
        "auto_opt_decay_horizon": False,
        "decay_idx": int(decay_idx),
        "label_horizon_val": int(label_horizon_val),
    }
    if st.session_state.get("_last_saved_prefs") != _curr_sidebar_prefs:
        save_user_sidebar_prefs(USER_PREFS_PATH, current_user, _curr_sidebar_prefs)
        st.session_state["_last_saved_prefs"] = dict(_curr_sidebar_prefs)

    engine = TaiexLogisticEngine(
        transform_mode=chip_transform_mode,
        auto_select_features=auto_select_flag,
        decay_half_life=decay_half_life_val,
        label_horizon=label_horizon_val,
    )

    # 樣本數切分已由左側選單動態設定：DATA_WINDOW_DAYS = 360, TRAIN_SAMPLE_DAYS, OOS_TEST_DAYS = DATA_WINDOW_DAYS - TRAIN_SAMPLE_DAYS

    selected_target_date = st.sidebar.date_input(
        "選擇目標預測交易日 (T)", get_tw_now().date()
    )

    is_holiday, holiday_reason = check_is_taiwan_holiday(selected_target_date)
    if is_holiday:
        st.sidebar.error(f"⚠️ 所選日期為 **{holiday_reason}**，台灣股市未開盤！")
        st.error(
            f"🛑 **目標交易日 ({selected_target_date}) 為【{holiday_reason}】**。非交易日市場休市，無需計算盤前預測機率，請於左側選單選擇一般交易日。"
        )
        st.stop()

    base_prev_date = pipeline.get_previous_weekday(selected_target_date)

    fetch_btn = st.sidebar.button("🚀 擷取當日數據", use_container_width=True)
    refresh_us_live_btn = st.sidebar.button(
        "⚡ 僅刷新美股與台指期夜盤即時報價",
        use_container_width=True,
        help="美股夜盤/盤前/正規盤與台指期盤後夜盤時段，可單獨即時更新費半(SOXX代理)/TSM/NVDA/VIX/USD-TWD 與近月台指期夜盤漲跌幅並立即重算勝率，無需重抓 1200 日快取。",
    )
    run_model_opt_btn = st.sidebar.button(
        "🧠 執行模型配適與九宮格尋優",
        type="primary",
        use_container_width=True,
        help="被動執行：完成左側參數設定與數據擷取後，點擊此鈕才啟動模型配適與 3×3 九宮格門檻／停損尋優（不點擊則維持待命或沿用既有快取，提升啟動速度）。",
    )

    st.sidebar.caption(
        f"📌 **波段留倉、雙門檻緩衝與純停損規則（不停利）**：以 **{selected_target_date}** 近月臺指期開盤價進場，**採雙門檻緩衝（多單 p ≥ 50% 續抱、空單 p ≤ 50% 續抱），跌破/突破 50% 中軸或訊號反轉時以預測日開盤價平倉；若設定「需停損」，優化器將自動尋優最佳停損百分比，於盤中觸及停損門檻時即刻停損平倉**。"
    )


    need_fetch = (
        "cached_data" not in st.session_state
        or fetch_btn
        or st.session_state.get("last_target_date") != selected_target_date
    )

    if need_fetch:
        if fetch_btn:
            st.cache_data.clear()
            if auto_opt_decay_horizon:
                st.session_state["_joint_opt_run_nonce"] = int(st.session_state.get("_joint_opt_run_nonce", 0)) + 1

        # 啟動前先盤點五大 Parquet 快取完整度，僅針對欠缺資料或新交易日進行增量補齊
        precheck_res = pipeline.precheck_parquet_caches(
            selected_target_date, exact_train_days=MAX_DATA_WINDOW_DAYS
        )
        total_precheck_missing = sum(int(v.get("missing_count", 0)) for v in precheck_res.values())
        ready_caches_cnt = sum(1 for v in precheck_res.values() if v.get("exists") and int(v.get("missing_count", 0)) == 0)

        if total_precheck_missing == 0:
            spinner_msg = (
                f"⚡ 偵測到 5/5 本地 Parquet 快取皆已完整，直接秒載 {MAX_DATA_WINDOW_DAYS} 交易日數據母體..."
            )
        else:
            spinner_msg = (
                f"⚡ Parquet 快取預檢完成（{ready_caches_cnt}/5 完整秒載），"
                f"僅針對欠缺／新增之約 {total_precheck_missing} 筆資料進行增量補齊..."
            )

        with st.spinner(spinner_msg):
            # 1. 先同步台美股與臺指期歷史快取（一次完成 yf_market_360d 與 txf_prices_360d 增量檢查與補齊）
            hist_df = pipeline.fetch_historical_training_and_verification_data(
                selected_target_date, exact_train_days=MAX_DATA_WINDOW_DAYS
            )

            # 2. 接著取得美股正式收盤特徵（直接複用剛同步完成的 yf_market_360d 快取；不抓盤中/夜盤即時報價以維持上漲勝率一致性）
            us_df, us_actual_date, us_msg = pipeline.fetch_us_market(
                base_prev_date, days_back=40, predict_date=selected_target_date, force_live=False, allow_live=False
            )

            hist_chip_start = selected_target_date - datetime.timedelta(
                days=int(MAX_DATA_WINDOW_DAYS * 1.65) + 60
            )
            hist_chip_end = selected_target_date

            tw_trading_dates = hist_df.index.tolist() if not hist_df.empty else None

            # 3. 針對三大法人現貨、期指未平倉與借券餘額，僅增量補齊 Parquet 快取欠缺或新增之日期
            hist_twse_df = pipeline.fetch_twse_historical_range_parquet(
                hist_chip_start, hist_chip_end, target_trading_dates=tw_trading_dates
            )

            hist_taifex_df = pipeline.fetch_taifex_historical_range_parquet(
                hist_chip_start, hist_chip_end, target_trading_dates=tw_trading_dates
            )

            hist_sbl_df = pipeline.fetch_sbl_historical_range_parquet(
                hist_chip_start, hist_chip_end, target_trading_dates=tw_trading_dates
            )

            # 4. 最新一日三大法人現貨與期指未平倉優先直接自剛同步完成的歷史快取取出，免重複讀檔與連網
            twse_df = pd.DataFrame()
            twse_actual_date = base_prev_date
            twse_msg = "尚無資料"
            if not hist_twse_df.empty and "foreign_net" in hist_twse_df.columns:
                _twse_prior = hist_twse_df[
                    hist_twse_df.index <= pd.to_datetime(base_prev_date)
                ].dropna(subset=["foreign_net"])
                if not _twse_prior.empty:
                    twse_df = _twse_prior.iloc[[-1]].copy()
                    twse_actual_date = _twse_prior.index[-1].date()
                    twse_msg = (
                        "自本地 Parquet 快取秒載"
                        if twse_actual_date == base_prev_date
                        else f"自本地 Parquet 快取秒載 ({twse_actual_date.strftime('%Y-%m-%d')})"
                    )
            if twse_df.empty:
                twse_df, twse_actual_date, twse_msg = (
                    pipeline.fetch_twse_institutional_with_fallback(base_prev_date)
                )

            taifex_df = pd.DataFrame()
            taifex_actual_date = base_prev_date
            taifex_msg = "尚無資料"
            if not hist_taifex_df.empty and "tx_foreign_oi" in hist_taifex_df.columns:
                _taifex_prior = hist_taifex_df[
                    hist_taifex_df.index <= pd.to_datetime(base_prev_date)
                ].dropna(subset=["tx_foreign_oi"])
                if not _taifex_prior.empty:
                    taifex_df = _taifex_prior.iloc[[-1]].copy()
                    taifex_actual_date = _taifex_prior.index[-1].date()
                    taifex_msg = (
                        "自本地 Parquet 快取秒載"
                        if taifex_actual_date == base_prev_date
                        else f"自本地 Parquet 快取秒載 ({taifex_actual_date.strftime('%Y-%m-%d')})"
                    )
            if taifex_df.empty:
                taifex_df, taifex_actual_date, taifex_msg = (
                    pipeline.fetch_taifex_oi_with_fallback(base_prev_date)
                )

            st.session_state["last_cache_audit_report"] = dict(pipeline.last_cache_audit)

            # FinMind 批次補齊已整合於各歷史快取函式內部，無需重複呼叫

            # 計算外資累計 5 日現貨買賣超金額 (億元, T-1 ~ T-5)
            f_net = 0.0
            _twse_live_pool = hist_twse_df.copy() if (hist_twse_df is not None and not hist_twse_df.empty) else pd.DataFrame()
            if not twse_df.empty and "foreign_net" in twse_df.columns:
                _twse_latest_part = twse_df.copy()
                _twse_latest_part.index = pd.to_datetime(_twse_latest_part.index).normalize()
                _twse_live_pool = (
                    _twse_latest_part.combine_first(_twse_live_pool)
                    if not _twse_live_pool.empty
                    else _twse_latest_part
                )
            if not _twse_live_pool.empty and "foreign_net" in _twse_live_pool.columns:
                _twse_live_pool.index = pd.to_datetime(_twse_live_pool.index).normalize()
                _twse_live_pool = _twse_live_pool[~_twse_live_pool.index.duplicated(keep="last")].sort_index()
                prior_twse = _twse_live_pool[_twse_live_pool.index < pd.to_datetime(selected_target_date)].dropna(subset=["foreign_net"])
                if not prior_twse.empty:
                    f_net = float(prior_twse.iloc[-5:]["foreign_net"].sum())
            t_net = (
                float(twse_df["trust_net"].iloc[0])
                if (not twse_df.empty and "trust_net" in twse_df.columns and pd.notna(twse_df["trust_net"].iloc[0]))
                else 0.0
            )
            tx_oi = (
                float(taifex_df["tx_foreign_oi"].iloc[0])
                if not taifex_df.empty and "tx_foreign_oi" in taifex_df
                else 0.0
            )

            # 計算外資期指單日未平倉增減變動量 (ΔOI)
            tx_oi_diff = 0.0
            if not hist_taifex_df.empty and "tx_foreign_oi" in hist_taifex_df.columns:
                prior_tfx = hist_taifex_df[hist_taifex_df.index < pd.to_datetime(selected_target_date)].dropna(subset=["tx_foreign_oi"])
                if len(prior_tfx) >= 2:
                    tx_oi_diff = float(prior_tfx["tx_foreign_oi"].iloc[-1] - prior_tfx["tx_foreign_oi"].iloc[-2])

            # 計算過往5日整體借券賣出餘額變動 (張, T-1 減 T-6)
            sbl_5d_chg_latest = 0.0
            sbl_actual_date = base_prev_date
            sbl_msg = "查無數據"
            if not hist_sbl_df.empty and "sbl_balance" in hist_sbl_df.columns:
                prior_sbl = hist_sbl_df[hist_sbl_df.index < pd.to_datetime(selected_target_date)].dropna(subset=["sbl_balance"])
                if len(prior_sbl) >= 6:
                    sbl_5d_chg_latest = float(prior_sbl["sbl_balance"].iloc[-1] - prior_sbl["sbl_balance"].iloc[-6])
                    sbl_actual_date = prior_sbl.index[-1].date()
                    sbl_msg = "正常取得" if sbl_actual_date == base_prev_date else f"原日前推至有效交易日 ({sbl_actual_date})"
                elif len(prior_sbl) >= 1:
                    sbl_actual_date = prior_sbl.index[-1].date()
                    sbl_msg = f"樣本不足6日，暫以 0 張計 ({sbl_actual_date})"

            latest_us = us_df.iloc[-1] if not us_df.empty else None
            usdtwd_r = float(latest_us["usdtwd_ret"]) if latest_us is not None and "usdtwd_ret" in latest_us else 0.0
            sox_r = float(latest_us["sox_ret"]) if latest_us is not None else 0.0
            tsm_r = float(latest_us["tsm_ret"]) if latest_us is not None else 0.0
            nvda_r = float(latest_us["nvda_ret"]) if latest_us is not None and "nvda_ret" in latest_us else 0.0
            vix_c = float(latest_us["vix_close"]) if latest_us is not None else 18.0
            vix_chg_val = float(latest_us["vix_chg"]) if latest_us is not None and "vix_chg" in latest_us else 0.0

            # 嚴格取前一交易日 (T-1) 之技術分析特徵 (跳空、ma60_bias 虛擬變數、ma125_bias 虛擬變數、ma60_ma125 虛擬變數)
            # 夜盤價差率與夜盤報酬率優先取預測日 (T) 清晨 05:00 已收盤之夜盤數據（不須等 14:15 日盤收盤，遇缺才以前一日取代）
            gap_r = 0.0
            basis_r = 0.0
            txf_ah_r = 0.0
            ma60_b = 0
            ma125_b = 0
            ma60_ma125_v = 0
            ma60_b_pct = 0.0
            ma125_b_pct = 0.0
            prev_twii_close = np.nan
            txf_ah_actual_date = base_prev_date
            txf_ah_status_msg = "尚無資料"
            has_target_ah_from_cache = False

            if not hist_df.empty:
                target_p = hist_df[hist_df.index == pd.to_datetime(selected_target_date)]
                prior_hist = hist_df[hist_df.index < pd.to_datetime(selected_target_date)]

                if not prior_hist.empty:
                    last_p = prior_hist.iloc[-1]
                    prev_twii_close = float(last_p.get("TWII_Close", np.nan))
                    gap_r = float(last_p.get("gap_ret", 0.0))
                    ma60_b = int(last_p.get("ma60_bias", 0))
                    ma125_b = int(last_p.get("ma125_bias", 0))
                    ma60_ma125_v = int(last_p.get("ma60_ma125", 0))
                    ma60_b_pct = float(last_p.get("ma60_bias_pct", 0.0))
                    ma125_b_pct = float(last_p.get("ma125_bias_pct", 0.0))
                    basis_r = float(last_p.get("basis_ret", 0.0))
                    txf_ah_r = float(last_p.get("txf_ah_ret", 0.0))
                    txf_ah_actual_date = prior_hist.index[-1].date()
                else:
                    gap_r = round((sox_r * 0.4 + tsm_r * 0.6) * 0.35, 2)

                if not target_p.empty and not np.isnan(target_p.iloc[-1].get("basis_ret", np.nan)):
                    basis_r = float(target_p.iloc[-1]["basis_ret"])
                    txf_ah_r = float(target_p.iloc[-1]["txf_ah_ret"])
                    txf_ah_actual_date = selected_target_date
                    txf_ah_status_msg = "自本地 Parquet 快取秒載"
                    has_target_ah_from_cache = True

            # 「🚀 擷取當日數據」一律採正式已收盤數據（不抓夜盤即時報價），維持上漲勝率一致性；
            # 若預測日 (T) 尚未收錄於歷史日盤快取（例如 05:00~14:15 盤前/盤中時段），僅擷取 05:00 已收盤夜盤
            txf_ah_is_live = False
            if not has_target_ah_from_cache:
                ah_target_info, ah_fetch_msg = pipeline.fetch_txf_after_hours_single_day(selected_target_date)
                if ah_target_info is not None:
                    txf_ah_r = float(ah_target_info["txf_ah_ret"])
                    txf_ah_close_val = float(ah_target_info["TXF_AH_Close"])
                    if pd.notna(prev_twii_close) and prev_twii_close > 0:
                        basis_r = round(((txf_ah_close_val - prev_twii_close) / prev_twii_close) * 100.0, 4)
                    txf_ah_actual_date = selected_target_date
                    txf_ah_status_msg = ah_fetch_msg
                else:
                    txf_ah_status_msg = f"沿用前日 ({ah_fetch_msg})"

            nsf_act = check_is_nsf_active(base_prev_date)
            us_macro_event = US_MACRO_EVENTS_MAP.get(us_actual_date, "")

            st.session_state["cached_data"] = {
                "target_date": selected_target_date,
                "base_feature_date": base_prev_date,
                "twse_actual_date": twse_actual_date,
                "taifex_actual_date": taifex_actual_date,
                "txf_ah_actual_date": txf_ah_actual_date,
                "txf_ah_msg": txf_ah_status_msg,
                "txf_ah_is_live": txf_ah_is_live,
                "prev_twii_close": float(prev_twii_close) if pd.notna(prev_twii_close) else np.nan,
                "us_actual_date": us_actual_date,
                "us_macro_event": us_macro_event,
                "twse_msg": twse_msg,
                "taifex_msg": taifex_msg,
                "us_msg": us_msg,
                "us_live_meta": dict(pipeline.last_us_live_meta),
                "f_net": f_net,
                "t_net": t_net,
                "tx_oi": tx_oi,
                "tx_oi_diff": tx_oi_diff,
                "usdtwd_r": usdtwd_r,
                "sox_r": sox_r,
                "tsm_r": tsm_r,
                "nvda_r": nvda_r,
                "vix_c": vix_c,
                "vix_chg": vix_chg_val,
                "gap_r": gap_r,
                "basis_r": basis_r,
                "txf_ah_r": txf_ah_r,
                "ma60_b": ma60_b,
                "ma125_b": ma125_b,
                "ma60_ma125_v": ma60_ma125_v,
                "ma60_b_pct": ma60_b_pct,
                "ma125_b_pct": ma125_b_pct,
                "sbl_5d_chg": sbl_5d_chg_latest,
                "sbl_actual_date": sbl_actual_date,
                "sbl_msg": sbl_msg,
                "nsf_act": nsf_act,
                "hist_df": hist_df,
                "hist_twse_df": hist_twse_df,
                "hist_taifex_df": hist_taifex_df,
                "hist_sbl_df": hist_sbl_df,
            }
            st.session_state["last_target_date"] = selected_target_date
            st.session_state.pop("_just_refreshed_us_live", None)

    elif refresh_us_live_btn and "cached_data" in st.session_state:
        with st.spinner("⚡ 正在連線擷取最新美股夜盤/盤中即時報價並重算勝率..."):
            c = st.session_state["cached_data"]
            _prev_us_vals = {
                "usdtwd_ret": float(c.get("usdtwd_r", 0.0)),
                "sox_ret": float(c.get("sox_r", 0.0)),
                "tsm_ret": float(c.get("tsm_r", 0.0)),
                "nvda_ret": float(c.get("nvda_r", 0.0)),
                "vix_chg": float(c.get("vix_chg", 0.0)),
                "txf_ah_ret": float(c.get("txf_ah_r", 0.0)),
                "basis_ret": float(c.get("basis_r", 0.0)),
            }
            us_df_live, us_actual_date_live, us_msg_live = pipeline.fetch_us_market(
                base_prev_date, days_back=40, predict_date=selected_target_date, force_live=True
            )
            if not us_df_live.empty:
                latest_us_live = us_df_live.iloc[-1]
                c["us_actual_date"] = us_actual_date_live
                c["us_msg"] = us_msg_live
                c["us_macro_event"] = US_MACRO_EVENTS_MAP.get(us_actual_date_live, "")
                c["us_live_meta"] = dict(pipeline.last_us_live_meta)
                c["usdtwd_r"] = float(latest_us_live["usdtwd_ret"]) if "usdtwd_ret" in latest_us_live else c.get("usdtwd_r", 0.0)
                c["sox_r"] = float(latest_us_live["sox_ret"]) if "sox_ret" in latest_us_live else c.get("sox_r", 0.0)
                c["tsm_r"] = float(latest_us_live["tsm_ret"]) if "tsm_ret" in latest_us_live else c.get("tsm_r", 0.0)
                c["nvda_r"] = float(latest_us_live["nvda_ret"]) if "nvda_ret" in latest_us_live else c.get("nvda_r", 0.0)
                c["vix_c"] = float(latest_us_live["vix_close"]) if "vix_close" in latest_us_live else c.get("vix_c", 18.0)
                c["vix_chg"] = float(latest_us_live["vix_chg"]) if "vix_chg" in latest_us_live else c.get("vix_chg", 0.0)
                st.session_state["_just_refreshed_us_live"] = {
                    "prev_vals": _prev_us_vals,
                    "prev_prob_up": st.session_state.get("_last_displayed_prob_up"),
                    "refreshed_at": get_tw_now().strftime("%H:%M:%S"),
                    "us_msg": us_msg_live,
                }
            else:
                st.toast(f"美股即時刷新未回傳新數據：{us_msg_live}", icon="⚠️")

            # 若處於台指期盤後夜盤交易時段，同步刷新第 9 變數（台指期夜盤漲跌幅）與第 8 變數（期現貨價差率）
            is_txf_ah_live_now, _ = pipeline.is_txf_after_hours_session()
            if selected_target_date >= get_tw_now().date() and is_txf_ah_live_now:
                ah_live_info, ah_live_msg = pipeline.fetch_txf_after_hours_live()
                if ah_live_info is not None:
                    c["txf_ah_r"] = float(ah_live_info["txf_ah_ret"])
                    c["txf_ah_msg"] = ah_live_msg
                    c["txf_ah_is_live"] = True
                    ref_twii = c.get("prev_twii_close", np.nan)
                    h_df_c = c.get("hist_df")
                    if isinstance(h_df_c, pd.DataFrame) and not h_df_c.empty:
                        tp_c = h_df_c[h_df_c.index == pd.to_datetime(selected_target_date)]
                        if not tp_c.empty and pd.notna(tp_c.iloc[-1].get("TWII_Close", np.nan)):
                            ref_twii = float(tp_c.iloc[-1]["TWII_Close"])
                    if pd.notna(ref_twii) and float(ref_twii) > 0:
                        c["basis_r"] = round(((float(ah_live_info["TXF_AH_Close"]) - float(ref_twii)) / float(ref_twii)) * 100.0, 4)

    data = st.session_state["cached_data"]
    target_dt = pd.to_datetime(data["target_date"])

    if "hist_df" in data and not data["hist_df"].empty:
        data["hist_df"]["nsf_active"] = [
            float(check_is_nsf_active(d)) for d in data["hist_df"].index
        ]
    data["nsf_act"] = check_is_nsf_active(data.get("base_feature_date", base_prev_date))

    # -----------------------------------------------------------------------------
    # 核心架構：前 270 天訓練尋優，後 90 天做純樣本外 (OOS) 盲測
    # -----------------------------------------------------------------------------
    cost_rate_setting = 0.03
    hist_df_pool = data["hist_df"]
    hist_df_full = hist_df_pool.tail(DATA_WINDOW_DAYS).copy() if not hist_df_pool.empty else pd.DataFrame()

    if len(hist_df_full) >= (TRAIN_SAMPLE_DAYS + OOS_TEST_DAYS):
        train_sample_df = hist_df_full.iloc[:TRAIN_SAMPLE_DAYS].copy()
        oos_eval_df = hist_df_full.tail(OOS_TEST_DAYS).copy()
    elif len(hist_df_full) > OOS_TEST_DAYS:
        train_sample_df = hist_df_full.iloc[:-OOS_TEST_DAYS].copy()
        oos_eval_df = hist_df_full.tail(OOS_TEST_DAYS).copy()
    else:
        train_sample_df = hist_df_full.copy()
        oos_eval_df = hist_df_full.copy()

    # 依預測日前一交易日收盤相對於季線位置 (ma60_bias) 動態切換多空尋優區間
    prev_ma60_bias = int(data.get("ma60_b", 0))
    if prev_ma60_bias == 0:
        dynamic_bull_range = (70, 85)
        dynamic_bear_range = (35, 50)
        ma60_regime_label = "跌破季線 (ma60_bias == 0) → 調高多方門檻 (70-85%) / 放寬空方門檻 (35-50%)"
    else:
        dynamic_bull_range = (50, 65)
        dynamic_bear_range = (15, 30)
        ma60_regime_label = "突破季線 (ma60_bias == 1) → 放寬多方門檻 (50-65%) / 調高空方門檻 (15-30%)"

    run_auto_joint_opt = bool(auto_opt_decay_horizon and not use_fixed_weights)
    cand_decay_values = (
        tuple(decay_option_values)
        if run_auto_joint_opt
        else (decay_option_values[decay_idx],)
    )
    cand_decay_labels = (
        tuple(decay_option_labels)
        if run_auto_joint_opt
        else (decay_option_labels[decay_idx],)
    )
    cand_horizons = (1, 2, 3) if run_auto_joint_opt else (label_horizon_val,)
    is_auto_opt_decay = run_auto_joint_opt
    is_auto_opt_horizon = run_auto_joint_opt
    total_joint_combos = len(cand_decay_values) * len(cand_horizons)

    # 計算目前參數對應之磁碟快取指紋（僅比對簽章，不執行模型訓練）
    _current_opt_disk_key = _build_disk_cache_key(
        "joint_opt_360",
        {
            "opt_objective": "oof_pf_ret_wr_ortho11_vif_v3",
            "train": _df_fingerprint(train_sample_df),
            "twse": _df_fingerprint(data.get("hist_twse_df")),
            "taifex": _df_fingerprint(data.get("hist_taifex_df")),
            "sbl": _df_fingerprint(data.get("hist_sbl_df")),
            "use_fixed_weights": bool(use_fixed_weights),
            "transform_mode": str(chip_transform_mode),
            "auto_select_features": bool(auto_select_flag),
            "candidate_decay_values": [None if v is None else round(float(v), 4) for v in cand_decay_values],
            "candidate_horizons": [int(h) for h in cand_horizons],
            "bull_range": list(dynamic_bull_range),
            "bear_range": list(dynamic_bear_range),
            "step": 1,
            "cost_rate_pct": round(float(cost_rate_setting), 6),
            "enable_stop_loss": bool(enable_stop_loss_flag),
        },
    )

    _user_triggered_opt = bool(
        run_model_opt_btn
        or st.session_state.pop("_trigger_model_opt_once", False)
    )
    _force_recompute_opt = bool(
        st.session_state.pop("_force_recompute_opt_once", False)
        or (run_model_opt_btn and run_auto_joint_opt)
    )
    if _force_recompute_opt:
        st.session_state["_joint_opt_run_nonce"] = int(st.session_state.get("_joint_opt_run_nonce", 0)) + 1

    joint_opt_nonce = (
        max(1, int(st.session_state.get("_joint_opt_run_nonce", 1)))
        if (_force_recompute_opt or run_auto_joint_opt)
        else 0
    )

    _joint_opt_res = None

    if _user_triggered_opt:
        with st.spinner(
            f"⚡ 正在執行聯合尋優「時間衰減權重 × 訓練標籤波段週期 × 門檻／停損」(共 {total_joint_combos} 組模型組合)..."
            if total_joint_combos > 1
            else "⚡ 正在配適模型與尋優 3×3 九宮格門檻..."
        ):
            _joint_opt_res = cached_joint_optimize_model_and_thresholds(
                train_sample=train_sample_df,
                hist_twse=data.get("hist_twse_df"),
                hist_taifex=data.get("hist_taifex_df"),
                hist_sbl=data.get("hist_sbl_df"),
                use_fixed_weights=use_fixed_weights,
                transform_mode=chip_transform_mode,
                auto_select_features=auto_select_flag,
                candidate_decay_values=cand_decay_values,
                candidate_decay_labels=cand_decay_labels,
                candidate_horizons=cand_horizons,
                bull_range=dynamic_bull_range,
                bear_range=dynamic_bear_range,
                step=1,
                cost_rate_pct=cost_rate_setting,
                enable_stop_loss=enable_stop_loss_flag,
                bypass_disk_cache=bool(_force_recompute_opt or run_auto_joint_opt),
                force_recompute_nonce=joint_opt_nonce,
            )
        # 立即將本次尋優結果永久保存至 Model and Optimal Cache Settings，確保 APP 結束後下次啟動可秒載
        _save_latest_opt_snapshot(
            _joint_opt_res,
            meta={
                "target_date": str(data["target_date"]),
                "data_window_days": int(DATA_WINDOW_DAYS),
                "train_sample_days": int(TRAIN_SAMPLE_DAYS),
                "oos_test_days": int(OOS_TEST_DAYS),
                "use_fixed_weights": bool(use_fixed_weights),
                "transform_mode": str(chip_transform_mode),
                "auto_select_features": bool(auto_select_flag),
                "enable_stop_loss": bool(enable_stop_loss_flag),
            },
            cache_path=MODEL_DISK_CACHE_PATH,
        )
        st.session_state["_active_joint_opt_res"] = _joint_opt_res
        st.session_state["_active_joint_opt_key"] = _current_opt_disk_key
        st.session_state["_active_joint_opt_source"] = "manual_run"
        st.session_state["_active_joint_opt_is_fixed"] = bool(use_fixed_weights)
    elif (
        st.session_state.get("_active_joint_opt_key") == _current_opt_disk_key
        and isinstance(st.session_state.get("_active_joint_opt_res"), dict)
    ):
        _joint_opt_res = st.session_state["_active_joint_opt_res"]
    else:
        # 被動靜默載入（絕不詢問、絕不阻塞）：
        # 1. 優先讀取完全相符之磁碟快取
        # 2. 次之直接秒載上次保存於 Model and Optimal Cache Settings 之尋優快照
        # 3. 再者沿用目前 session 既有結果
        # 4. 僅於全新環境尚無任何磁碟快取時，以靜態預設參數快速初始化（不執行九宮格尋優）
        _disk_hit = None if run_auto_joint_opt else _load_disk_cache_entry(_current_opt_disk_key)
        if isinstance(_disk_hit, dict):
            _joint_opt_res = dict(_disk_hit)
            _joint_opt_res["elapsed_sec"] = 0.0
            _joint_opt_res["parallel_mode"] = "Model and Optimal Cache 秒載"
            st.session_state["_active_joint_opt_res"] = _joint_opt_res
            st.session_state["_active_joint_opt_key"] = _current_opt_disk_key
            st.session_state["_active_joint_opt_source"] = "disk_cache_exact"
            st.session_state["_active_joint_opt_is_fixed"] = bool(use_fixed_weights)
        else:
            _latest_snap = _load_latest_opt_snapshot(MODEL_DISK_CACHE_PATH)
            _snap_meta = _latest_snap.get("meta", {}) if isinstance(_latest_snap, dict) else {}
            # 嚴格核對權重模式（固定專家權重 vs 動態配適），絕不將動態權重快取誤套用於「採固定權重」模式
            _snap_mode_match = (
                isinstance(_latest_snap, dict)
                and isinstance(_latest_snap.get("result"), dict)
                and (bool(_snap_meta.get("use_fixed_weights", False)) == bool(use_fixed_weights))
            )
            _session_mode_match = (
                isinstance(st.session_state.get("_active_joint_opt_res"), dict)
                and (bool(st.session_state.get("_active_joint_opt_is_fixed", False)) == bool(use_fixed_weights))
            )

            if _snap_mode_match:
                _joint_opt_res = dict(_latest_snap["result"])
                _joint_opt_res["elapsed_sec"] = 0.0
                _saved_at_s = _latest_snap.get("saved_at", "")
                _joint_opt_res["parallel_mode"] = f"上次尋優快取秒載 ({_saved_at_s})"
                st.session_state["_active_joint_opt_res"] = _joint_opt_res
                st.session_state["_active_joint_opt_key"] = _current_opt_disk_key
                st.session_state["_active_joint_opt_source"] = "disk_cache_latest"
                st.session_state["_active_joint_opt_is_fixed"] = bool(use_fixed_weights)
            elif _session_mode_match and not use_fixed_weights:
                _joint_opt_res = st.session_state["_active_joint_opt_res"]
            else:
                _static_eng = TaiexLogisticEngine(
                    transform_mode=chip_transform_mode,
                    auto_select_features=auto_select_flag,
                    decay_half_life=decay_option_values[decay_idx],
                    label_horizon=label_horizon_val,
                )
                _static_eng.reset_to_static(
                    train_sample=train_sample_df,
                    hist_twse=data.get("hist_twse_df"),
                    hist_taifex=data.get("hist_taifex_df"),
                    hist_sbl=data.get("hist_sbl_df"),
                )
                _joint_opt_res = {
                    "best_decay_half_life": decay_option_values[decay_idx],
                    "best_decay_label": decay_option_labels[decay_idx],
                    "best_label_horizon": int(label_horizon_val),
                    "best_engine_state": _static_eng.export_state_dict(),
                    "best_bull": int(dynamic_bull_range[0]),
                    "best_bear": int(dynamic_bear_range[1]),
                    "best_stop_loss_pct": 2.0 if enable_stop_loss_flag else 0.0,
                    "best_acc": float(_static_eng.fit_accuracy) if _static_eng.fit_accuracy is not None else 50.0,
                    "best_net_ret": 0.0,
                    "best_score": 0.0,
                    "score_matrix": pd.DataFrame(),
                    "text_matrix": pd.DataFrame(),
                    "leaderboard_df": pd.DataFrame(),
                    "elapsed_sec": 0.0,
                    "parallel_mode": (
                        "固定專家權重即時生效（可點擊左側按鈕尋優固定權重門檻）"
                        if use_fixed_weights
                        else "預設基準參數（待左側手動啟動九宮格尋優）"
                    ),
                }
                st.session_state["_active_joint_opt_res"] = _joint_opt_res
                st.session_state["_active_joint_opt_key"] = _current_opt_disk_key
                st.session_state["_active_joint_opt_source"] = "fixed_static" if use_fixed_weights else "default_static"
                st.session_state["_active_joint_opt_is_fixed"] = bool(use_fixed_weights)

    effective_decay_half_life = _joint_opt_res["best_decay_half_life"]
    effective_decay_label = _joint_opt_res["best_decay_label"]
    effective_label_horizon = int(_joint_opt_res["best_label_horizon"])

    # 自動聯合尋優完成後，將左側「時間衰減權重」與「訓練標籤波段週期」選單同步停留在最優選項上
    if run_auto_joint_opt and _user_triggered_opt:
        best_decay_idx = decay_idx
        for _idx_i, _dv in enumerate(decay_option_values):
            if _dv is None and effective_decay_half_life is None:
                best_decay_idx = _idx_i
                break
            if (
                _dv is not None
                and effective_decay_half_life is not None
                and abs(float(_dv) - float(effective_decay_half_life)) < 1e-6
            ):
                best_decay_idx = _idx_i
                break

        best_horizon_val = (
            effective_label_horizon
            if effective_label_horizon in (3, 2, 1)
            else label_horizon_val
        )

        if best_decay_idx != decay_idx or best_horizon_val != label_horizon_val:
            st.session_state["_pending_joint_opt_sync"] = {
                "decay_idx": best_decay_idx,
                "label_horizon_val": best_horizon_val,
            }
            st.rerun()

    _cached_engine_state = _joint_opt_res["best_engine_state"]

    engine = TaiexLogisticEngine(
        transform_mode=chip_transform_mode,
        auto_select_features=auto_select_flag,
        decay_half_life=effective_decay_half_life,
        label_horizon=effective_label_horizon,
    )
    engine.load_state_dict(_cached_engine_state)

    joint_best_bull = _joint_opt_res["best_bull"]
    joint_best_bear = _joint_opt_res["best_bear"]
    joint_best_stop_loss_pct = _joint_opt_res["best_stop_loss_pct"]
    joint_best_acc = _joint_opt_res["best_acc"]
    joint_best_net_ret = _joint_opt_res["best_net_ret"]
    joint_best_score = _joint_opt_res["best_score"]
    joint_score_matrix = _joint_opt_res["score_matrix"]
    joint_text_matrix = _joint_opt_res["text_matrix"]
    joint_opt_leaderboard_df = _joint_opt_res["leaderboard_df"]
    in_sample_probs_pct = [p * 100 for p in engine.in_sample_probs]

    if is_auto_opt_decay or is_auto_opt_horizon:
        _opt_hl_str = (
            f"半衰期 {int(effective_decay_half_life)} 日"
            if (effective_decay_half_life and effective_decay_half_life > 0)
            else "等權重"
        )
        sidebar_joint_opt_placeholder.success(
            f"🏆 **聯合尋優最佳結果 ({total_joint_combos} 組)**\n"
            f"- 最佳時間衰減：**{_opt_hl_str}**\n"
            f"- 最佳訓練波段：**{effective_label_horizon} 日波段**\n"
            f"- OOF 3×3 複合總分：`{joint_best_score:+.1f}`\n"
            f"- 運算耗時：`{_joint_opt_res.get('elapsed_sec', 0.0):.2f} 秒` ({_joint_opt_res.get('parallel_mode', '多核心平行')})"
        )

    # -----------------------------------------------------------------------------
    # 計算訓練窗 Walk-Forward OOF 折外波段實質勝率 (與九宮格尋優口徑完全一致)
    # -----------------------------------------------------------------------------
    in_total_swings = 0
    in_win_swings = 0
    in_swing_win_rate = 0.0
    _use_oof_summary = len(engine.oof_probs) >= 40 and not engine.oof_df.empty
    _summary_probs_pct = [p * 100.0 for p in engine.oof_probs] if _use_oof_summary else in_sample_probs_pct
    _summary_df = engine.oof_df if _use_oof_summary else engine.in_sample_df
    if len(_summary_probs_pct) >= 40 and not _summary_df.empty:
        _sigs_in, _pos_in, _g_in, _c_in, _n_in, _, _, _ = simulate_day_trading_pnl(
            _summary_probs_pct,
            _summary_df,
            joint_best_bull,
            joint_best_bear,
            cost_rate_setting,
            stop_loss_pct=joint_best_stop_loss_pct,
        )
        _high_list = _summary_df["TXF_High"].tolist() if "TXF_High" in _summary_df.columns else _summary_df["TXF_Open"].tolist()
        _low_list = _summary_df["TXF_Low"].tolist() if "TXF_Low" in _summary_df.columns else _summary_df["TXF_Close"].tolist()
        _in_trades = extract_day_trades(
            [d.strftime("%Y-%m-%d") if hasattr(d, "strftime") else str(d) for d in _summary_df.index],
            _summary_df["TXF_Open"].tolist(),
            _summary_df["TXF_Close"].tolist(),
            _pos_in, _g_in, _c_in, _n_in,
            high_prices=_high_list, low_prices=_low_list,
            signal_types=_sigs_in,
            stop_loss_pct=joint_best_stop_loss_pct,
        )
        if not _in_trades.empty and "_net_val" in _in_trades.columns:
            in_total_swings = len(_in_trades)
            in_win_swings = int((_in_trades["_net_val"] > 0).sum())
            in_swing_win_rate = (in_win_swings / in_total_swings * 100.0) if in_total_swings > 0 else 0.0

    # -----------------------------------------------------------------------------
    # 6-B. 同步永久實盤歷史訊號日誌 Parquet（只補算新增日期，既有歷史勝率永不覆寫）
    # -----------------------------------------------------------------------------
    true_live_features = {
        "foreign_net": float(data.get("f_net", 0.0)),
        "tx_oi_diff": float(data.get("tx_oi_diff", 0.0)),
        "usdtwd_ret": float(data.get("usdtwd_r", 0.0)),
        "sox_ret": float(data.get("sox_r", 0.0)),
        "tsm_ret": float(data.get("tsm_r", 0.0)),
        "vix_chg": float(data.get("vix_chg", 0.0)),
        "nvda_ret": float(data.get("nvda_r", 0.0)),
        "basis_ret": float(data.get("basis_r", 0.0)),
        "txf_ah_ret": float(data.get("txf_ah_r", 0.0)),
        "ma60_bias": float(data.get("ma60_b", 0)),
        "ma125_bias": float(data.get("ma125_b", 0)),
        "ma60_ma125": float(data.get("ma60_ma125_v", 0)),
        "sbl_5d_chg": float(data.get("sbl_5d_chg", 0.0)),
    }

    # 直接以高精度真實／即時特徵 (true_live_features) 推論上漲機率與因子貢獻度
    prob_up, contributions = engine.predict(true_live_features)

    # 若剛點擊「⚡ 僅刷新美股夜盤/盤中即時報價」，立即顯示報價與勝率變動回饋（含入選美股因子檢查）
    _refresh_info = st.session_state.pop("_just_refreshed_us_live", None)
    if isinstance(_refresh_info, dict):
        _prev_p = _refresh_info.get("prev_prob_up")
        _prev_vals = _refresh_info.get("prev_vals", {})
        _us_keys = ["sox_ret", "tsm_ret", "nvda_ret", "vix_chg", "usdtwd_ret", "txf_ah_ret", "basis_ret"]
        _changed_us = [
            k for k in _us_keys
            if abs(float(true_live_features.get(k, 0.0)) - float(_prev_vals.get(k, 0.0))) > 1e-5
        ]
        _us_model_keys = ["us_semi_core", "tsm_sox_spread", "nvda_sox_spread", "vix_chg", "usdtwd_ret", "txf_ah_ret", "basis_ex_ah_spread"]
        _active_us_feats = [
            k for k in _us_model_keys
            if abs(float(engine.active_beta.get(k, 0.0))) > 1e-9
        ]
        if _prev_p is not None:
            _dp = (prob_up - float(_prev_p)) * 100.0
            if not _active_us_feats:
                st.toast(
                    f"⚡ 已刷新美股與台指期夜盤即時報價 ({_refresh_info['refreshed_at']})，但目前模型未入選相關即時因子 (β=0)，勝率維持 {prob_up*100:.2f}%",
                    icon="ℹ️",
                )
            elif not _changed_us:
                st.toast(
                    f"⚡ 已刷新 ({_refresh_info['refreshed_at']})：美股與台指期夜盤尚無新成交變動，勝率維持 {prob_up*100:.2f}%",
                    icon="⚡",
                )
            else:
                st.toast(
                    f"⚡ 美股與台指期夜盤即時刷新 ({_refresh_info['refreshed_at']})｜即時勝率：{float(_prev_p)*100:.2f}% → {prob_up*100:.2f}% ({_dp:+.2f}%)",
                    icon="⚡",
                )
        else:
            st.toast(f"⚡ 已刷新最新美股與台指期夜盤報價 ({_refresh_info['refreshed_at']})｜即時勝率：{prob_up*100:.2f}%", icon="⚡")

    model_config_tag = (
        f"{'Fixed' if use_fixed_weights else 'Dynamic'}"
        f"|{chip_transform_mode[:4]}"
        f"|W{DATA_WINDOW_DAYS}_IS{TRAIN_SAMPLE_DAYS}/OOS{OOS_TEST_DAYS}"
        f"|H{effective_label_horizon}"
        f"|HL{int(effective_decay_half_life) if effective_decay_half_life else 0}"
        f"|OBJ:Ortho11_VIF_OOF_PF"
    )

    active_ledger_df = None
    ledger_newly_added = 0
    target_locked_row = None

    us_live_meta = data.get("us_live_meta", {}) if isinstance(data.get("us_live_meta"), dict) else {}
    is_us_live_mode = bool(
        us_live_meta.get("is_live", False)
        or ("即時報價" in str(data.get("us_msg", "")))
        or data.get("txf_ah_is_live", False)
    )

    if enable_signal_ledger:
        active_ledger_df, ledger_newly_added = sync_oos_signal_ledger(
            ledger_path=pipeline.signal_ledger_parquet_path,
            oos_eval_df=oos_eval_df,
            hist_df_full=hist_df_full,
            hist_twse=data.get("hist_twse_df"),
            hist_taifex=data.get("hist_taifex_df"),
            hist_sbl=data.get("hist_sbl_df"),
            engine=engine,
            target_date=data["target_date"],
            live_true_features=true_live_features,
            live_us_date=data.get("us_actual_date", data["target_date"]),
            live_us_event=data.get("us_macro_event", ""),
            threshold_bull=float(joint_best_bull),
            threshold_bear=float(joint_best_bear),
            stop_loss_pct=float(joint_best_stop_loss_pct if enable_stop_loss_flag else 0.0),
            model_config_tag=model_config_tag,
            refresh_target_date=run_auto_joint_opt,
            skip_target_lock=is_us_live_mode,
        )
        target_dt_norm = pd.to_datetime(data["target_date"]).normalize()
        if active_ledger_df is not None and not active_ledger_df.empty and target_dt_norm in active_ledger_df.index:
            row_sel = active_ledger_df.loc[target_dt_norm]
            target_locked_row = row_sel.iloc[0] if isinstance(row_sel, pd.DataFrame) else row_sel
            # 僅於非美股夜盤/盤中即時模式時，才以實盤鎖定勝率覆蓋；
            # 美股夜盤/盤中即時模式一律保留即時計算之 prob_up，以利評估最即時勝率！
            if (not is_us_live_mode) and pd.notna(target_locked_row.get("Prob_Up")):
                prob_up = float(target_locked_row["Prob_Up"])

    st.session_state["_last_displayed_prob_up"] = float(prob_up)

    # -----------------------------------------------------------------------------
    # 7. 主視覺顯示 (Dashboard View)
    # -----------------------------------------------------------------------------
    st.title("🎯 台灣近月台指期次日漲跌機率監控儀表 v2026.11")

    if use_fixed_weights:
        m_desc = (
            f"採固定專家權重 (15因子預設權重 | 訓練樣本: 前 {len(train_sample_df)} 營業日 | "
            f"波段實質勝率: {in_swing_win_rate:.1f}% [{in_win_swings}/{in_total_swings}筆] | 樣本外測試: 最近 {OOS_TEST_DAYS} 個營業日)"
        )
    elif engine.fit_accuracy is not None:
        decay_tag = (
            f"時間衰減半衰期 {int(engine.decay_half_life)} 日"
            if (engine.decay_half_life and engine.decay_half_life > 0)
            else "等權重"
        )
        if engine.auto_select_features:
            m_desc = (
                f"自動精選 {len(engine.selected_features)}/{len(engine.ALL_FEATURES)} 個關鍵解釋變數動態 MLE 配適 ({decay_tag}) "
                f"(訓練樣本: 前 {len(train_sample_df)} 營業日 | 精選後波段實質勝率: {in_swing_win_rate:.1f}% [{in_win_swings}/{in_total_swings}筆] | "
                f"樣本外測試: 最近 {OOS_TEST_DAYS} 個營業日)"
            )
        else:
            m_desc = (
                f"全 15 因子動態 MLE 配適 ({decay_tag} | 訓練樣本: 前 {len(train_sample_df)} 營業日 | "
                f"波段實質勝率: {in_swing_win_rate:.1f}% [{in_win_swings}/{in_total_swings}筆] | 樣本外測試: 最近 {OOS_TEST_DAYS} 個營業日)"
            )
    else:
        m_desc = "採固定專家權重 (15因子)" 

    fallback_warnings = []
    if data["twse_actual_date"] != data["base_feature_date"]:
        fallback_warnings.append(
            f"TWSE 三大法人數據順延至 `{data['twse_actual_date']}`（台灣市場休市）"
        )
    if data["taifex_actual_date"] != data["base_feature_date"]:
        fallback_warnings.append(
            f"TAIFEX 期貨留倉數據順延至 `{data['taifex_actual_date']}`（台灣市場休市）"
        )
    if data["us_actual_date"] != data["base_feature_date"] and "即時報價" not in str(data.get("us_msg", "")):
        fallback_warnings.append(
            f"美股行情數據順延至 `{data['us_actual_date']}`（美股休市/回溯）"
        )

    if fallback_warnings:
        st.info(
            "ℹ️ **交易日因天然災害/休市自動向前校正**：\n- "
            + "\n- ".join(fallback_warnings)
        )

    if data.get("us_macro_event"):
        st.warning(
            f"🔔 **重大總經事件關注**：`{data['us_actual_date']}` 市場公布"
            f" **【{data['us_macro_event']}】**，請留意跨市場行情震盪對台股開盤之溢出效應！"
        )

    sl_banner_desc = (
        f"啟用停損（優化自動設定最佳停損：-{joint_best_stop_loss_pct:.1f}%，交易策略：不停利）"
        if enable_stop_loss_flag
        else "不需停損（交易策略：不停利、不設停損）"
    )

    st.markdown(
        f"""
    > **系統運行狀態與跨市場因果檢驗 (13 變量 Logistic 精選模型｜Purged TimeSeriesSplit CV + OOF 複合穩健尋優)**  
    > • **目標預測交易日 (T)**：`{data['target_date']}` | **模型權重模式**：`{m_desc}`  
    > • **季線動態門檻體制 (T-1)**：**{ma60_regime_label}**  
    > • **交易執行標的**：**臺指近月期貨 (TXF Front-Month)** | **執行策略**：**開盤價進場，訊號一致留倉、不連貫以預測日開盤平倉；{sl_banner_desc}**  
    > • **波段訓練標籤與時間衰減**：**訓練標籤為 {effective_label_horizon} 日波段方向 (`TXF_Open_{{t+{effective_label_horizon}}} > TXF_Open_t`){' ⚡自動尋優最佳' if is_auto_opt_horizon else ''} ｜ 時間衰減權重：`{effective_decay_label}`{' ⚡自動尋優最佳' if is_auto_opt_decay else ''}**  
    > • **架構切分**：**母體快取 {MAX_DATA_WINDOW_DAYS} 交易日 $\\rightarrow$ 選用最近 {DATA_WINDOW_DAYS} 交易日 $\\rightarrow$ 前 {TRAIN_SAMPLE_DAYS} 日訓練尋優 (3×3最佳中心多方門檻: {joint_best_bull}% | 空方門檻: {joint_best_bear}% | 最佳停損: {f'-{joint_best_stop_loss_pct:.1f}%' if enable_stop_loss_flag else '無'})；後 {OOS_TEST_DAYS} 日為純樣本外 (OOS) 盲測**  
    > • **證券交易所 (TWSE)**：外資累計5日現貨買賣超 (擷取日期: `{data['twse_actual_date']}` | `狀態: {data['twse_msg']}`)  
    > • **期貨交易所 (TAIFEX) 籌碼面**：外資單日未平倉增減量 ΔOI (擷取日期: `{data['taifex_actual_date']}` | `狀態: {data['taifex_msg']}`)  
    > • **臺指期盤後夜盤 (TAIFEX Night)**：近月台指期夜盤漲跌幅、期現貨價差率 (擷取日期: `{data.get('txf_ah_actual_date', data['target_date'])}` | `狀態: {data.get('txf_ah_msg', '正常取得')}`)  
    > • **國際美股與匯率特徵 ({'⚡ 即時夜盤/盤中串流' if is_us_live_mode else 'yfinance 正式收盤'})**：費半{'(夜盤以SOXX代理)' if us_live_meta.get('sub_session') in ('OVERNIGHT', 'PREMARKET', 'POSTMARKET') else ''}、TSM ADR、輝達 (NVDA)、費半×TSM幾何共振項、VIX變動 (ΔVIX)、USD/TWD (擷取日期: `{data['us_actual_date']}` | `狀態: {data['us_msg']}`)  
    > • **技術分析特徵區塊 (T-1 前一交易日確立)**：60日均線正乖離虛擬變數 (`ma60_bias > 0`)、125日均線正乖離虛擬變數 (`ma125_bias > 0`)、60日/125日均線多頭排列虛擬變數 (`MA60 > MA125`)  
    > • **借券放空籌碼面 (TWSE TWT93U, T-1 減 T-6)**：過往5日整體借券賣出餘額變動張數 (擷取日期: `{data.get('sbl_actual_date', data['twse_actual_date'])}` | `狀態: {data.get('sbl_msg', '已載入')}`)
    """
    )

    # -----------------------------------------------------------------------------
    # 8. 提供 360 交易日真實歷史數據與「樣本內(270日)＋樣本外(90日)完整績效摘要、明細與淨值走勢圖」下載
    # -----------------------------------------------------------------------------
    if not hist_df_full.empty:
        current_user = st.session_state.get("current_user", "")
    
        # 讀取 Streamlit Secrets 中的下載白名單，並自動去除前後空白
        perms = safe_get_secret("permissions", None)
        if perms is not None and "excel_download_users" in perms:
            allowed_download_users = [str(u).strip() for u in perms["excel_download_users"]]
        else:
            allowed_download_users = ["admin", "analyst01", "manager"]

        if current_user in allowed_download_users:
            excel_sig = (
                str(data["target_date"]),
                int(DATA_WINDOW_DAYS),
                int(TRAIN_SAMPLE_DAYS),
                int(OOS_TEST_DAYS),
                int(joint_best_bull),
                int(joint_best_bear),
                round(float(joint_best_stop_loss_pct), 4),
                round(float(cost_rate_setting), 6),
                str(model_config_tag),
                len(active_ledger_df) if active_ledger_df is not None else 0,
                len(hist_df_full),
                str(hist_df_full.index.max()) if not hist_df_full.empty else "",
            )
            excel_ready = (
                st.session_state.get("_excel_ready_sig") == excel_sig
                and st.session_state.get("_excel_payload") is not None
            )

            if not excel_ready:
                if st.button(
                    f"📊 產生 {DATA_WINDOW_DAYS} 交易日完整 Excel 報表 (按需生成｜含樣本內＋樣本外＋實盤績效摘要、逐筆明細與淨值圖)",
                    use_container_width=True,
                    help="為加快登入與切頁速度，Excel 報表已改為按需即時生成；點選後將產出完整多工作表試算表並顯示下載按鈕。",
                ):
                    with st.spinner("⏳ 正在建立多工作表原生 Excel 報表與淨值走勢圖，請稍候..."):
                        st.session_state["_excel_payload"] = cached_export_360_excel(
                            hist_df=hist_df_full,
                            hist_twse=data.get("hist_twse_df"),
                            hist_taifex=data.get("hist_taifex_df"),
                            engine_state=_cached_engine_state,
                            transform_mode=chip_transform_mode,
                            auto_select_features=auto_select_flag,
                            decay_half_life=effective_decay_half_life,
                            label_horizon=effective_label_horizon,
                            best_bull=joint_best_bull,
                            best_bear=joint_best_bear,
                            cost_rate_pct=cost_rate_setting,
                            best_stop_loss_pct=joint_best_stop_loss_pct,
                            hist_sbl=data.get("hist_sbl_df"),
                            oos_eval_df=oos_eval_df,
                            train_days=TRAIN_SAMPLE_DAYS,
                            oos_days=OOS_TEST_DAYS,
                            locked_ledger_df=active_ledger_df,
                            hist_df_pool=hist_df_pool,
                        )
                        st.session_state["_excel_ready_sig"] = excel_sig
                        excel_ready = True

            if excel_ready:
                file_bytes, file_ext, mime_type = st.session_state["_excel_payload"]
                st.download_button(
                    label=f"📥 下載 {DATA_WINDOW_DAYS} 交易日台美數據 (含樣本內＋樣本外＋實盤績效摘要、逐筆明細、流水帳與淨值走勢圖) ({file_ext.upper()})",
                    data=file_bytes,
                    file_name=f"TAIEX_US_{DATA_WINDOW_DAYS}_Days_IS{TRAIN_SAMPLE_DAYS}_OOS{OOS_TEST_DAYS}_{data['target_date']}.{file_ext}",
                    mime=mime_type,
                    help=f"下載包含「{TRAIN_SAMPLE_DAYS}日樣本內、{OOS_TEST_DAYS}日樣本外與實盤歷史訊號日誌績效摘要及原生淨值走勢圖」、「樣本內/外/實盤波段逐筆交易明細與市價結算流水帳」及「{DATA_WINDOW_DAYS}日真實交易數據明細」之完整試算表",
                    use_container_width=True,
                )
        else:
            st.info(f"🔒 **權限限制**：您目前的身分 (`{current_user}`) 僅開放儀表板瀏覽權限，請升級帳號以解鎖 Excel 數據下載功能。")

    st.markdown("---")

    col_gauge, col_waterfall = st.columns([5, 5])

    with col_gauge:
        st.plotly_chart(
            render_gauge(prob_up, target_date=data["target_date"]),
            use_container_width=True,
        )
        if prob_up >= (joint_best_bull / 100.0):
            st.markdown(
                "<h3 style='text-align: center;' class='text-bullish'>策略指令：開盤做多 / 多單續抱臺指期"
                f" (勝率 {prob_up*100:.1f}% ≥ {joint_best_bull:.0f}%)</h3>",
                unsafe_allow_html=True,
            )
        elif prob_up <= (joint_best_bear / 100.0):
            st.markdown(
                "<h3 style='text-align: center;' class='text-bearish'>策略指令：開盤放空 / 空單續抱臺指期"
                f" (勝率 {prob_up*100:.1f}% ≤ {joint_best_bear:.0f}%)</h3>",
                unsafe_allow_html=True,
            )
        elif prob_up >= 0.50:
            st.markdown(
                "<h3 style='text-align: center; color: #fbbf24;'>策略指令：雙門檻緩衝觀望 — 既有多單續抱 / 既有空單開盤平倉 / 空手觀望"
                f" (勝率 {prob_up*100:.1f}% | 多方門檻 {joint_best_bull:.0f}%)</h3>",
                unsafe_allow_html=True,
            )
        else:
            st.markdown(
                "<h3 style='text-align: center; color: #94a3b8;'>策略指令：雙門檻緩衝觀望 — 既有空單續抱 / 既有多單開盤平倉 / 空手觀望"
                f" (勝率 {prob_up*100:.1f}% | 空方門檻 {joint_best_bear:.0f}%)</h3>",
                unsafe_allow_html=True,
            )
        st.caption(f"⭐ **目標交易日 ({data['target_date']}) 為前 {TRAIN_SAMPLE_DAYS} 日模型訓練完成後、{OOS_TEST_DAYS} 筆純樣本外測試之最新預測（訊號一致則留倉，不連貫則以預測日開盤價平倉）**。")
        if is_us_live_mode:
            live_t_str = us_live_meta.get("fetch_time_tw", get_tw_now().strftime("%H:%M:%S"))
            _live_parts = [us_live_meta.get("session_desc", data["us_msg"])]
            if data.get("txf_ah_is_live", False):
                _live_parts.append(str(data.get("txf_ah_msg", "TAIFEX夜盤即時")))
            _live_desc_str = " ｜ ".join([p for p in _live_parts if p])
            if enable_signal_ledger and target_locked_row is not None and pd.notna(target_locked_row.get("Prob_Up")):
                locked_p_pct = float(target_locked_row["Prob_Up"]) * 100.0
                diff_p_pct = prob_up * 100.0 - locked_p_pct
                st.info(
                    f"⚡ **美股與台指期夜盤即時勝率評估模式**（台灣時間 `{live_t_str}`｜{_live_desc_str}）  \n"
                    f"即時評估勝率：**`{prob_up*100:.1f}%`**（對照正式收盤鎖定勝率 `{locked_p_pct:.1f}%`，即時變動 **`{diff_p_pct:+.1f}%`**；欲切回正式收盤基準請點擊左側「🚀 擷取當日數據」）"
                )
            else:
                st.info(
                    f"⚡ **美股與台指期夜盤即時勝率評估模式**（台灣時間 `{live_t_str}`｜{_live_desc_str}）  \n"
                    f"目前儀表板已代入即時報價計算最即時勝率：**`{prob_up*100:.1f}%`**（浮動報價不寫入永久日誌；欲切回正式收盤基準請點擊左側「🚀 擷取當日數據」）"
                )
        elif enable_signal_ledger and target_locked_row is not None:
            added_note = f"（本次增量補算 {ledger_newly_added} 筆新日期）" if ledger_newly_added > 0 else "（直接讀取已鎖定紀錄，無重算）"
            st.caption(
                f"🔒 **實盤訊號已永久鎖定於 `oos_signal_ledger.parquet`**｜初次記錄：`{target_locked_row['Logged_At']}`｜鎖定勝率：**`{float(target_locked_row['Prob_Up'])*100:.1f}%`** {added_note}"
            )

    with col_waterfall:
        oi_tag = " (Signed-Log)" if "Signed-Log" in chip_transform_mode else " (水準項)"
        st.plotly_chart(
            render_waterfall(
                contributions,
                tag_extra=oi_tag,
                selected_features=engine.selected_features,
            ),
            use_container_width=True,
        )
        _vif_txt = (
            f"｜最高 VIF：`{engine.raw_vif_max:.2f}` $\\rightarrow$ **`{engine.final_vif_max:.2f}`**"
            if (engine.raw_vif_max is not None and engine.final_vif_max is not None)
            else ""
        )
        if engine.auto_select_features:
            _ll_txt = (
                f"｜Purged CV Log-Loss：`{engine.full_13_cv_logloss:.4f}` $\\rightarrow$ **`{engine.cv_logloss:.4f}`**"
                if (engine.full_13_cv_logloss is not None and engine.cv_logloss is not None)
                else ""
            )
            _acc_txt = (
                f"折外準確率：`{engine.full_13_accuracy:.1f}%` $\\rightarrow$ **`{engine.fit_accuracy:.1f}%`**"
                if (engine.full_13_accuracy is not None and engine.fit_accuracy is not None)
                else ""
            )
            st.caption(
                f"🧬 **雙層降共線＋自動特徵篩選 (正交11因子 + VIF≤4.0守門 + Purged CV)**：已自 11 個正交低共線因子保留 **{len(engine.selected_features)} 個關鍵變數**、剔除 **{len(engine.eliminated_features)} 個雜訊/殘餘共線變數**（{_acc_txt}{_ll_txt}{_vif_txt}｜正則化 `C={engine.best_c_param}`）。"
            )
        elif _vif_txt:
            st.caption(
                f"🧬 **領域正交降共線結果**：原始 13 因子已轉換為 11 個正交經濟因子（{_vif_txt.lstrip('｜')}｜正則化 `C={engine.best_c_param}`）。"
            )

    ortho_live_vals = engine.compute_orthogonal_values(true_live_features)

    with st.expander(
        f"🔍 檢視雙層降共線後入選之 {len(engine.selected_features)}/{len(engine.ALL_FEATURES)} 個正交關鍵變數、VIF 與 Beta 權重常模 (前 {TRAIN_SAMPLE_DAYS} 交易日訓練樣本)"
    ):
        current_user = st.session_state.get("current_user", "")
        allowed_weight_users = ["admin", "analyst01", "manager"]

        if current_user in allowed_weight_users:
            feature_name_map = {
                "foreign_5d_net_flow": "1. [正交籌碼] 外資5日現貨＋借券綜合淨動能 ((z_F5D - z_SBL5D)/√2)",
                "foreign_sbl_hedge_div": "2. [正交籌碼] 外資現貨／借券避險背離度 ((z_F5D + z_SBL5D)/√2, r=0)",
                "tx_oi_diff": "3. 單日未平倉增減變動量 (tx_oi_diff ΔOI)",
                "usdtwd_ret": "4. 美元兌台幣變動 (usdtwd_ret %)",
                "us_semi_core": "5. [正交美股] 美股半導體核心動能 (0.50·SOX + 0.30·TSM + 0.20·NVDA %)",
                "tsm_sox_spread": "6. [超額價差] 台積電 ADR 相對費半價差 (TSM - SOX %)",
                "nvda_sox_spread": "7. [超額價差] 輝達 AI 相對費半價差 (NVDA - SOX %)",
                "vix_chg": "8. 美股 VIX 恐慌指數變動 (vix_chg ΔVIX)",
                "basis_ex_ah_spread": "9. [純結構價差] 期現貨價差率剝離夜盤 (Basis - 夜盤漲跌幅 %)",
                "txf_ah_ret": "10. 台指期盤後夜盤漲跌幅 (txf_ah_ret %)",
                "ma_trend_score": "11. [技術合成] 中長均線多空架構分數 ((ma60+ma125+ma60>125)/1.5 - 1)",
            }
            w_df = pd.DataFrame([
                {
                    "正交特徵因子代碼與名稱": feature_name_map.get(k, k),
                    "當日正交數值": round(float(ortho_live_vals.get(k, 0.0)), 3),
                    "篩選狀態": "✅ 入選關鍵變數" if k in engine.selected_features else "⚪ 已自動剔除 (Beta=0)",
                    "共線性 (VIF)": round(float(engine.feature_vifs.get(k, 1.0)), 2),
                    "最佳化 Beta 權重": round(engine.active_beta.get(k, 0.0), 4),
                    "影響力排序 (|Beta|)": round(abs(engine.active_beta.get(k, 0.0)), 4),
                    "常模均值 (μ)": round(
                        engine.active_scaler.get(k, {}).get("mu", 0.0), 3
                    ),
                    "常模標準差 (σ)": round(
                        engine.active_scaler.get(k, {}).get("sigma", 1.0), 3
                    ),
                }
                for k in engine.ALL_FEATURES
            ])
            st.dataframe(w_df, hide_index=True, use_container_width=True)
        else:
            st.info(f"🔒 **權限限制**：您目前的身分 (`{current_user}`) 無權限檢視模型內部 Beta 權重與常模參數，請以授權帳號登入。")

    st.subheader(f"📊 盤前與開盤已知原始觀測指標與正交因子一覽 (正交11因子入選 {len(engine.selected_features)} 個 | 剔除 {len(engine.eliminated_features)} 個)")

    def get_bull_delta_color(contrib_val: float) -> str:
        return "inverse" if contrib_val >= 0 else "normal"

    live_foreign_net = true_live_features["foreign_net"]
    live_tx_oi_diff = true_live_features["tx_oi_diff"]
    live_usdtwd_ret = true_live_features["usdtwd_ret"]
    live_sox_ret = true_live_features["sox_ret"]
    live_tsm_ret = true_live_features["tsm_ret"]
    live_vix_chg = true_live_features["vix_chg"]
    live_nvda_ret = true_live_features["nvda_ret"]
    live_basis_ret = true_live_features["basis_ret"]
    live_txf_ah_ret = true_live_features["txf_ah_ret"]
    live_ma60_bias = int(true_live_features["ma60_bias"])
    live_ma125_bias = int(true_live_features["ma125_bias"])
    live_ma60_ma125 = int(true_live_features["ma60_ma125"])
    live_sbl_5d_chg = true_live_features["sbl_5d_chg"]

    st.markdown("##### 🏦 籌碼面、國際美股與期貨夜盤面觀測值 (9 項｜自動正交分解送入模型)")
    row1_m1, row1_m2, row1_m3, row1_m4 = st.columns(4)
    row2_m5, row2_m6, row2_m7, row2_m8 = st.columns(4)
    row3_m9, _, _, _ = st.columns(4)

    # -----------------------------------------------------------------------------
    # 第 1 列：外資籌碼、匯率與費半 (1, 2, 3, 4)
    # -----------------------------------------------------------------------------
    with row1_m1:
        f_disp = f"{live_foreign_net:+.1f} 億"
        b_f = engine.active_beta.get('foreign_5d_net_flow', 0.0)
        arr_f = "▲" if live_foreign_net >= 0 else "▼"
        c_f = contributions.get('foreign_5d_net_flow', 0.0)

        st.metric(
            "1. 外資累計5日現貨買賣超",
            f_disp,
            delta=f"{arr_f} 正交淨籌碼 Beta: {b_f:+.2f}",
            delta_color=get_bull_delta_color(c_f),
        )
        st.caption(f"來源: TWSE ({data['twse_actual_date']})｜正交淨動能: {ortho_live_vals['foreign_5d_net_flow']:+.2f}σ")

    with row1_m2:
        oi_diff_status = "單日增持多單" if live_tx_oi_diff >= 0 else "單日增持空單"
        val_disp = f"{int(live_tx_oi_diff):+,} 口"
        b_tx = engine.active_beta.get('tx_oi_diff', 0.0)
        arr_tx = "▲" if live_tx_oi_diff >= 0 else "▼"
        c_tx = contributions.get('tx_oi_diff', 0.0)

        st.metric(
            "2. 單日未平倉增減變動量",
            val_disp,
            delta=f"{arr_tx} {oi_diff_status} (Beta: {b_tx:+.2f})",
            delta_color=get_bull_delta_color(c_tx),
        )
        st.caption(f"來源: TAIFEX ΔOI ({data['taifex_actual_date']})")

    with row1_m3:
        fx_status = "台幣貶值 (流出)" if live_usdtwd_ret > 0 else ("台幣升值 (流入)" if live_usdtwd_ret < 0 else "平盤持平")
        b_usdtwd = engine.active_beta.get('usdtwd_ret', 0.0)
        arr_fx_flow = "▲" if live_usdtwd_ret >= 0 else "▼"
        c_usdtwd = contributions.get('usdtwd_ret', 0.0)

        st.metric(
            "3. USD/TWD 匯率變動",
            f"{live_usdtwd_ret:+.2f}%",
            delta=f"{arr_fx_flow} {fx_status} (Beta: {b_usdtwd:+.2f})",
            delta_color=get_bull_delta_color(c_usdtwd),
        )
        _fx_src = us_live_meta.get("ticker_sources", {}).get("usdtwd_ret", f"來源: yfinance (TWD=X, {data['us_actual_date']})")
        st.caption(_fx_src)

    with row1_m4:
        ev_tag = f" [{data['us_macro_event']}]" if data.get("us_macro_event") else ""
        sox_status = "費半收紅" if live_sox_ret > 0 else ("費半收黑" if live_sox_ret < 0 else "平盤")
        b_sox = engine.active_beta.get('us_semi_core', 0.0)
        arr_sox = "▲" if live_sox_ret >= 0 else "▼"
        c_sox = contributions.get('us_semi_core', 0.0)

        st.metric(
            "4. 美股費半 (SOX)",
            f"{live_sox_ret:+.2f}%",
            delta=f"{arr_sox} 核心動能 Beta: {b_sox:+.2f}",
            delta_color=get_bull_delta_color(c_sox),
        )
        _sox_src = us_live_meta.get("ticker_sources", {}).get("sox_ret", f"來源: yfinance ({data['us_actual_date']})")
        st.caption(f"{_sox_src}{ev_tag}｜半導體核心: {ortho_live_vals['us_semi_core']:+.2f}%")

    # -----------------------------------------------------------------------------
    # 第 2 列：台積電ADR、VIX、輝達與期現貨價差 (5, 6, 7, 8)
    # -----------------------------------------------------------------------------
    with row2_m5:
        tsm_status = "美股 ADR 上漲" if live_tsm_ret > 0 else ("美股 ADR 下跌" if live_tsm_ret < 0 else "平盤持平")
        b_tsm = engine.active_beta.get('tsm_sox_spread', 0.0)
        arr_tsm = "▲" if live_tsm_ret >= 0 else "▼"
        c_tsm = contributions.get('tsm_sox_spread', 0.0)

        st.metric(
            "5. 台積電 ADR (TSM)",
            f"{live_tsm_ret:+.2f}%",
            delta=f"{arr_tsm} 相對費半價差 Beta: {b_tsm:+.2f}",
            delta_color=get_bull_delta_color(c_tsm),
        )
        _tsm_src = us_live_meta.get("ticker_sources", {}).get("tsm_ret", f"來源: yfinance ({data['us_actual_date']})")
        st.caption(f"{_tsm_src}｜TSM−SOX: {ortho_live_vals['tsm_sox_spread']:+.2f}%")

    with row2_m6:
        vix_status = "恐慌升溫" if live_vix_chg > 0 else ("恐慌降溫" if live_vix_chg < 0 else "波動持平")
        b_vix = engine.active_beta.get('vix_chg', 0.0)
        arr_vix = "▲" if live_vix_chg >= 0 else "▼"
        c_vix = contributions.get('vix_chg', 0.0)

        st.metric(
            "6. VIX 恐慌指數變動 (ΔVIX)",
            f"{live_vix_chg:+.2f}",
            delta=f"{arr_vix} {vix_status} (Beta: {b_vix:+.2f})",
            delta_color=get_bull_delta_color(c_vix),
        )
        _vix_src = us_live_meta.get("ticker_sources", {}).get("vix_chg", f"來源: yfinance ΔVIX ({data['us_actual_date']})")
        st.caption(_vix_src)

    with row2_m7:
        nvda_status = "輝達上漲" if live_nvda_ret > 0 else ("輝達下跌" if live_nvda_ret < 0 else "平盤持平")
        b_nvda = engine.active_beta.get('nvda_sox_spread', 0.0)
        arr_nvda = "▲" if live_nvda_ret >= 0 else "▼"
        c_nvda = contributions.get('nvda_sox_spread', 0.0)

        st.metric(
            "7. 輝達股票漲跌幅 (NVDA)",
            f"{live_nvda_ret:+.2f}%",
            delta=f"{arr_nvda} 相對費半價差 Beta: {b_nvda:+.2f}",
            delta_color=get_bull_delta_color(c_nvda),
        )
        _nvda_src = us_live_meta.get("ticker_sources", {}).get("nvda_ret", f"來源: yfinance ({data['us_actual_date']})")
        st.caption(f"{_nvda_src}｜NVDA−SOX: {ortho_live_vals['nvda_sox_spread']:+.2f}%")

    with row2_m8:
        basis_status = "正價差 (偏多)" if live_basis_ret > 0 else ("逆價差 (避險)" if live_basis_ret < 0 else "價差持平")
        b_basis = engine.active_beta.get('basis_ex_ah_spread', 0.0)
        arr_basis = "▲" if live_basis_ret >= 0 else "▼"
        c_basis = contributions.get('basis_ex_ah_spread', 0.0)

        st.metric(
            "8. 期現貨價差率 (Basis)",
            f"{live_basis_ret:+.2f}%",
            delta=f"{arr_basis} 剝離夜盤價差 Beta: {b_basis:+.2f}",
            delta_color=get_bull_delta_color(c_basis),
        )
        st.caption(f"純期現貨結構價差 (Basis−夜盤): {ortho_live_vals['basis_ex_ah_spread']:+.2f}%")

    # -----------------------------------------------------------------------------
    # 第 3 列：台指期盤後夜盤 (9)
    # -----------------------------------------------------------------------------
    with row3_m9:
        txf_ah_is_live_flag = bool(data.get("txf_ah_is_live", False))
        if txf_ah_is_live_flag:
            ah_status = "夜盤即時紅" if live_txf_ah_ret > 0 else ("夜盤即時黑" if live_txf_ah_ret < 0 else "夜盤即時平盤")
            ah_caption = str(data.get("txf_ah_msg", "⚡ TAIFEX夜盤即時"))
        else:
            ah_status = "夜盤收紅" if live_txf_ah_ret > 0 else ("夜盤收黑" if live_txf_ah_ret < 0 else "夜盤平盤")
            ah_d_str = str(data.get("txf_ah_actual_date", ""))
            ah_m_str = str(data.get("txf_ah_msg", "TAIFEX 盤後時段 (Parquet快取)"))
            ah_caption = f"來源: {ah_m_str}" + (f" ({ah_d_str})" if ah_d_str and ah_d_str not in ah_m_str else "")

        b_ah = engine.active_beta.get('txf_ah_ret', 0.0)
        arr_ah = "▲" if live_txf_ah_ret >= 0 else "▼"
        c_ah = contributions.get('txf_ah_ret', 0.0)

        st.metric(
            "9. 台指期盤後夜盤漲跌幅",
            f"{live_txf_ah_ret:+.2f}%",
            delta=f"{arr_ah} {ah_status} (Beta: {b_ah:+.2f})",
            delta_color=get_bull_delta_color(c_ah),
        )
        st.caption(ah_caption)

    # -----------------------------------------------------------------------------
    # 獨立區塊（第 4 列）：技術分析相關解釋變數 (合併為中長均線多空架構分數 ma_trend_score)
    # -----------------------------------------------------------------------------
    st.markdown(f"##### 📈 技術分析均線觀測區塊 (3 項已合成為正交因子 `ma_trend_score = {ortho_live_vals['ma_trend_score']:+.2f}`)")
    tech_m2, tech_m3, tech_m4, _ = st.columns(4)
    b_ma_score = engine.active_beta.get('ma_trend_score', 0.0)
    c_ma_score = contributions.get('ma_trend_score', 0.0)

    with tech_m2:
        ma60_label = "站上60日線 (1)" if live_ma60_bias == 1 else "跌破60日線 (0)"
        arr_ma60 = "▲" if live_ma60_bias == 1 else "▼"

        st.metric(
            "10. 60日均線乖離",
            ma60_label,
            delta=f"{arr_ma60} 均線架構 Beta: {b_ma_score:+.2f}",
            delta_color=get_bull_delta_color(c_ma_score),
        )
        st.caption(f"T-1: ma60_bias > 0 則 1 (實測: {data.get('ma60_b_pct', 0.0):+.2f}%)")

    with tech_m3:
        ma125_label = "站上125日線 (1)" if live_ma125_bias == 1 else "跌破125日線 (0)"
        arr_ma125 = "▲" if live_ma125_bias == 1 else "▼"

        st.metric(
            "11. 125日均線乖離",
            ma125_label,
            delta=f"{arr_ma125} 合成架構分: {ortho_live_vals['ma_trend_score']:+.2f}",
            delta_color=get_bull_delta_color(c_ma_score),
        )
        st.caption(f"T-1: ma125_bias > 0 則 1 (實測: {data.get('ma125_b_pct', 0.0):+.2f}%)")

    with tech_m4:
        ma60125_label = "均線多頭 (1)" if live_ma60_ma125 == 1 else "均線空頭 (0)"
        arr_ma60125 = "▲" if live_ma60_ma125 == 1 else "▼"

        st.metric(
            "12. 60日/125日均線排列",
            ma60125_label,
            delta=f"{arr_ma60125} 已降維合併 (3→1)",
            delta_color=get_bull_delta_color(c_ma_score),
        )
        st.caption("T-1: if MA60 > MA125 then 1 else 0")

    # -----------------------------------------------------------------------------
    # 獨立區塊（第 5 列）：借券放空籌碼面觀測值 (與外資5日買賣超正交分解為淨動能與避險背離)
    # -----------------------------------------------------------------------------
    st.markdown("##### 📉 借券放空籌碼面觀測值 (與外資5日買賣超正交分解為「綜合淨籌碼動能」＋「避險背離度」)")
    sbl_m1, _, _, _ = st.columns(4)
    with sbl_m1:
        sbl_status = "借券賣出增加 (偏空)" if live_sbl_5d_chg > 0 else ("借券餘額回補 (偏多)" if live_sbl_5d_chg < 0 else "餘額持平")
        sbl_disp = f"{int(live_sbl_5d_chg):+,} 張"
        b_sbl_div = engine.active_beta.get('foreign_sbl_hedge_div', 0.0)
        arr_sbl = "▲" if live_sbl_5d_chg >= 0 else "▼"
        c_sbl_div = contributions.get('foreign_sbl_hedge_div', 0.0)

        st.metric(
            "13. 過往5日借券賣出餘額變動 (T-1減T-6)",
            sbl_disp,
            delta=f"{arr_sbl} {sbl_status} (背離Beta: {b_sbl_div:+.2f})",
            delta_color=get_bull_delta_color(c_sbl_div),
        )
        st.caption(f"來源: TWSE TWT93U ({data.get('sbl_actual_date', data['twse_actual_date'])})｜避險背離度: {ortho_live_vals['foreign_sbl_hedge_div']:+.2f}σ")

    # -----------------------------------------------------------------------------
    # 9. 臺指期波段留倉策略 (訊號一致留倉、不連貫開盤平倉) 過往 90 個台股交易日純樣本外 (OOS) 結算
    # -----------------------------------------------------------------------------
    st.markdown("---")
    st.subheader(
        f"📈 臺指期波段留倉 (買賣訊號一致留倉 | 訊號不連貫以預測日開盤價平倉) 過往 {OOS_TEST_DAYS} 個台股交易日純樣本外 (OOS) 結算"
    )
    st.caption(
        f"🛡️ **無偏估計說明**：本段 {OOS_TEST_DAYS} 個交易日（選用 {DATA_WINDOW_DAYS} 筆中之最後 {OOS_TEST_DAYS} 筆資料，第 {DATA_WINDOW_DAYS - OOS_TEST_DAYS + 1} 至 {DATA_WINDOW_DAYS} 筆）**完全未參與 13 變量模型的任何訓練與門檻尋優**，純粹用於驗證前 {TRAIN_SAMPLE_DAYS} 天模型的真實樣本外預測能力。"
    )

    hist_twse = data.get("hist_twse_df", pd.DataFrame())
    hist_taifex = data.get("hist_taifex_df", pd.DataFrame())
    hist_sbl = data.get("hist_sbl_df", pd.DataFrame())

    if not oos_eval_df.empty and len(oos_eval_df) >= 5:
        ten_days_df = oos_eval_df.tail(OOS_TEST_DAYS).copy()
        calc_probs, decision_us_dates, decision_us_events = cached_compute_oos_predictions(
            ten_days_df,
            hist_df_full,
            hist_twse,
            hist_taifex,
            hist_sbl,
            _cached_engine_state,
            chip_transform_mode,
            auto_select_flag,
            effective_decay_half_life,
            effective_label_horizon,
            locked_ledger_df=active_ledger_df,
        )

        ten_days_df["Prob_Up"] = calc_probs
        date_labels = ten_days_df.index.strftime("%Y-%m-%d").tolist()
        probs_pct = [p * 100 for p in ten_days_df["Prob_Up"]]

        txf_open_prices = ten_days_df["TXF_Open"].tolist()
        txf_close_prices = ten_days_df["TXF_Close"].tolist()
        gaps_list = ten_days_df["gap_ret"].tolist()
        filled_list = ten_days_df["gap_filled"].tolist()
        us_dates_list = decision_us_dates
        us_events_list = decision_us_events

        valid_gaps = [g for g in gaps_list if not np.isnan(g)]
        valid_fills = [f for f in filled_list if not np.isnan(f)]

        avg_gap = np.mean(valid_gaps) if valid_gaps else 0.0
        max_gap_up = max([g for g in valid_gaps if g > 0], default=0.0)
        max_gap_down = min([g for g in valid_gaps if g < 0], default=0.0)
        gap_fill_rate = (
            (sum(valid_fills) / len(valid_fills) * 100.0)
            if valid_fills
            else 0.0
        )

        cont_count = 0
        valid_pairs = 0
        for g, r in zip(gaps_list, ten_days_df["ret_open_to_close"].tolist()):
            if not np.isnan(g) and not np.isnan(r) and abs(g) >= 0.05:
                valid_pairs += 1
                if (g > 0 and r > 0) or (g < 0 and r < 0):
                    cont_count += 1
        cont_rate = (
            (cont_count / valid_pairs * 100.0) if valid_pairs > 0 else 0.0
        )

        st.markdown(
            f"##### 📌 樣本外 {OOS_TEST_DAYS} 個台股交易日開盤跳空統計看板 (Gap Statistics)"
        )
        g1, g2, g3, g4 = st.columns(4)
        with g1:
            st.metric(
                "平均跳空幅度 (Mean Gap)",
                f"{avg_gap:+.2f}%",
                delta="偏向跳空開高" if avg_gap >= 0 else "偏向跳空開低",
                delta_color="normal" if avg_gap >= 0 else "inverse",
            )
        with g2:
            st.metric(
                "最大向上 / 向下跳空",
                f"{max_gap_up:+.2f}% / {max_gap_down:+.2f}%",
                delta=f"極端跨距: {max_gap_up - max_gap_down:.2f}%",
                delta_color="off",
            )
        with g3:
            st.metric(
                "盤中缺口完全回補率",
                f"{gap_fill_rate:.1f}%",
                delta=f"{len(valid_fills)} 日中回補 {sum(valid_fills)} 天",
                delta_color="normal" if gap_fill_rate >= 60 else "off",
            )
        with g4:
            st.metric(
                "跳空同向延續率",
                f"{cont_rate:.1f}%",
                delta=f"順勢慣性 (有效 {valid_pairs} 天)",
                delta_color="normal" if cont_rate >= 50 else "inverse",
            )

        with st.expander(
            "📊 檢視跳空幅度 vs. 盤中漲跌散布圖與 OLS 迴歸線 (Gap Scatter Plot)",
            expanded=False,
        ):
            scatter_fig = render_gap_scatter(
                date_labels,
                gaps_list,
                ten_days_df["ret_open_to_close"].tolist(),
                filled_list,
            )
            if scatter_fig is not None:
                st.plotly_chart(scatter_fig, use_container_width=True)

        st.markdown("---")


        ctrl_col0, ctrl_col1, ctrl_col2, ctrl_col_sl, ctrl_col3 = st.columns([2.6, 2.5, 2.5, 2.5, 2.2])
        with ctrl_col0:
            auto_tune_thresholds = st.checkbox(
                f"⚡ 自動套用前 {TRAIN_SAMPLE_DAYS} 日最佳門檻與停損%",
                value=True,
                help=f"套用前 {TRAIN_SAMPLE_DAYS} 交易日訓練窗 Walk-Forward OOF 折外機率下，3×3 九宮格 Σ(PF×淨報酬×勝率複合分) 最大之最佳中心門檻與最佳停損百分比",
            )
        with ctrl_col1:
            if auto_tune_thresholds:
                threshold_bull = joint_best_bull
                st.metric(
                    "🎯 多方波段門檻 (3×3中心)",
                    f"{threshold_bull}%",
                    delta=f"OOF 3×3複合總分: {joint_best_score:+.2f}",
                )
            else:
                threshold_bull = st.slider(
                    "🎯 多方波段發動門檻 (%)",
                    dynamic_bull_range[0],
                    dynamic_bull_range[1],
                    max(dynamic_bull_range[0], min(dynamic_bull_range[1], joint_best_bull)),
                    step=1,
                )
        with ctrl_col2:
            if auto_tune_thresholds:
                threshold_bear = joint_best_bear
                st.metric(
                    "🛡️ 空方波段門檻 (3×3中心)",
                    f"{threshold_bear}%",
                    delta=f"OOF 淨利: {joint_best_net_ret:+.1f}%",
                )
            else:
                threshold_bear = st.slider(
                    "🛡️ 空方波段防禦門檻 (%)",
                    dynamic_bear_range[0],
                    dynamic_bear_range[1],
                    max(dynamic_bear_range[0], min(dynamic_bear_range[1], joint_best_bear)),
                    step=1,
                )
        with ctrl_col_sl:
            if not enable_stop_loss_flag:
                active_stop_loss_pct = 0.0
                st.metric(
                    "🛑 停損設定 (不停利)",
                    "不需停損",
                    delta="左側已設為不需停損",
                    delta_color="off",
                )
            elif auto_tune_thresholds:
                active_stop_loss_pct = joint_best_stop_loss_pct
                st.metric(
                    "🛑 優化最佳停損% (不停利)",
                    f"-{active_stop_loss_pct:.1f}%",
                    delta="自動尋優最佳停損百分比",
                    delta_color="normal",
                )
            else:
                active_stop_loss_pct = st.slider(
                    "🛑 手動停損百分比 (%)",
                    min_value=0.5,
                    max_value=5.0,
                    value=float(joint_best_stop_loss_pct if joint_best_stop_loss_pct > 0 else 2.0),
                    step=0.5,
                )
        with ctrl_col3:
            cost_rate_pct = st.number_input(
                "💸 單趟摩擦成本率 (%)",
                min_value=0.00,
                max_value=0.20,
                value=0.03,
                step=0.005,
                format="%.3f",
                help="包含期交稅、手續費與進出滑價（建倉與平倉各扣單趟成本，留倉續抱期間不重複扣費）",
            )

        if not joint_opt_leaderboard_df.empty:
            with st.expander(
                f"🏆 檢視「時間衰減權重 × 訓練標籤波段週期」聯合尋優排行榜 (共 {len(joint_opt_leaderboard_df)} 組｜最佳：{effective_decay_label} × {effective_label_horizon}日波段)",
                expanded=(len(joint_opt_leaderboard_df) > 1),
            ):
                st.caption(
                    f"依前 {TRAIN_SAMPLE_DAYS} 交易日訓練窗 Walk-Forward 折外機率 (OOF) 之 3×3 複合總分 (PF × 淨報酬 × 勝率) 排序，自動鎖定全域最佳之時間衰減權重、訓練標籤波段週期、多空門檻與停損比例，並直接套用於下方樣本外 (OOS) 盲測與即時預測。"
                )
                st.dataframe(
                    joint_opt_leaderboard_df,
                    use_container_width=True,
                    hide_index=True,
                )

        with st.expander(
            f"🔥 檢視前 {TRAIN_SAMPLE_DAYS} 交易日訓練窗 Walk-Forward OOF 門檻評分熱力圖 (目標: 3×3 九宮格 Σ[PF×淨報酬×勝率複合分] 最大｜{ma60_regime_label})",
            expanded=False,
        ):
            if not joint_score_matrix.empty:
                st.plotly_chart(
                    render_joint_threshold_heatmap(
                        joint_score_matrix,
                        joint_text_matrix,
                        joint_best_bull,
                        joint_best_bear,
                        sample_days=TRAIN_SAMPLE_DAYS,
                        best_stop_loss_pct=active_stop_loss_pct,
                    ),
                    use_container_width=True,
                )

        sl_rule_text = (
            f"當盤中部位虧損達 **-{active_stop_loss_pct:.1f}%** 以上時即刻啟動停損平倉（**策略固定不停利**）"
            if active_stop_loss_pct > 0
            else "**不設停損且不停利**，全數依訊號不連貫於預測日開盤平倉"
        )
        st.caption(
            f"💡 **純樣本外波段留倉會計基準（含雙門檻緩衝）**：以 **前 {TRAIN_SAMPLE_DAYS} 天訓練得出之 3×3 九宮格最佳中心門檻 ({threshold_bull}% / {threshold_bear}%)** 於最近 {OOS_TEST_DAYS} 個營業日執行：**開盤價進場，持有多單時 p ≥ 50% 續抱、持有空單時 p ≤ 50% 續抱（免重複扣費），跌破/突破 50% 中軸或反轉時以預測日開盤價平倉；{sl_rule_text}**（單趟進場或平倉各扣除 **{cost_rate_pct:.3f}%** 摩擦成本）。"
        )

        (
            signal_types,
            positions,
            gross_returns,
            friction_costs,
            net_returns,
            validation_status,
            active_signals,
            correct_signals,
        ) = simulate_day_trading_pnl(
            probs_pct,
            ten_days_df,
            threshold_bull,
            threshold_bear,
            cost_rate_pct,
            stop_loss_pct=active_stop_loss_pct,
        )

        txf_high_prices = (
            ten_days_df["TXF_High"].tolist()
            if "TXF_High" in ten_days_df.columns
            else [max(o, c) for o, c in zip(txf_open_prices, txf_close_prices)]
        )
        txf_low_prices = (
            ten_days_df["TXF_Low"].tolist()
            if "TXF_Low" in ten_days_df.columns
            else [min(o, c) for o, c in zip(txf_open_prices, txf_close_prices)]
        )

        trades_df = extract_day_trades(
            date_labels,
            txf_open_prices,
            txf_close_prices,
            positions,
            gross_returns,
            friction_costs,
            net_returns,
            high_prices=txf_high_prices,
            low_prices=txf_low_prices,
            signal_types=signal_types,
            stop_loss_pct=active_stop_loss_pct,
        )

        bar_colors = ["#f43f5e" if r >= 0 else "#10b981" for r in gross_returns]
        bar_opacities = [0.85 if (pos != 0 or abs(r) > 1e-9 or c > 0) else 0.3 for pos, r, c in zip(positions, gross_returns, friction_costs)]

        gross_cum = [0.0]
        net_cum = [0.0]

        for g_r, n_r in zip(gross_returns, net_returns):
            gross_cum.append(gross_cum[-1] + g_r)
            net_cum.append(net_cum[-1] + n_r)

        gross_equity = gross_cum[1:]
        net_equity = net_cum[1:]

        net_series = pd.Series(net_equity)
        rolling_max = np.maximum.accumulate(net_series)
        drawdowns = net_series - rolling_max
        max_drawdown = drawdowns.min() if len(drawdowns) > 0 else 0.0

        total_net_return = net_equity[-1]
        total_gross_return = gross_equity[-1]
        total_cost_spent = sum(friction_costs)

        # 樣本外勝率改採波段實質淨損益來計算（實質淨損益 > 0 的波段次數佔波段總次數的百分比）
        total_swing_trades = len(trades_df) if not trades_df.empty else 0
        winning_swing_trades = (
            int((trades_df["_net_val"] > 0).sum())
            if (not trades_df.empty and "_net_val" in trades_df.columns)
            else 0
        )
        win_rate = (
            (winning_swing_trades / total_swing_trades * 100.0)
            if total_swing_trades > 0
            else 0.0
        )

        valid_net_returns = [
            nr for nr, gr, c in zip(net_returns, gross_returns, friction_costs) if (abs(gr) > 1e-9 or c > 0)
        ]
        sample_n = len(valid_net_returns)
        rf_daily = (1.5 / 100.0) / 252.0

        if sample_n > 1:
            ret_series = pd.Series(valid_net_returns) / 100.0
            ret_std = ret_series.std()
            excess_mean = (ret_series - rf_daily).mean()
            sharpe_ratio = (
                (excess_mean / ret_std * np.sqrt(252)) if ret_std > 0 else 0.0
            )

            annualized_net_return = (total_net_return / max(float(len(ten_days_df)), 1.0)) * 252.0
            calmar_ratio = (
                (annualized_net_return / abs(max_drawdown))
                if abs(max_drawdown) > 0
                else (annualized_net_return if annualized_net_return > 0 else 0.0)
            )

            profit_factor = _calc_profit_factor(valid_net_returns)
        else:
            sharpe_ratio = 0.0
            calmar_ratio = 0.0
            profit_factor = _calc_profit_factor(valid_net_returns) if valid_net_returns else 0.0

        trade_profit_factor = (
            _calc_profit_factor(trades_df["_net_val"].tolist())
            if (not trades_df.empty and "_net_val" in trades_df.columns)
            else 0.0
        )

        k1, k2, k3, k4 = st.columns(4)
        with k1:
            st.metric(
                f"{OOS_TEST_DAYS}日樣本外波段勝率",
                f"{win_rate:.1f}%" if total_swing_trades > 0 else "無觸發",
                delta=f"共 {total_swing_trades} 筆波段 / 獲利 {winning_swing_trades} 筆 (實質淨損益>0)",
                delta_color="normal" if win_rate >= 60 else "inverse",
            )
        with k2:
            st.metric(
                "樣本外累積淨報酬 (扣成本)",
                f"{total_net_return:+.2f}%",
                delta=f"毛利: {total_gross_return:+.2f}%",
                delta_color="normal" if total_net_return >= 0 else "inverse",
            )
        with k3:
            st.metric(
                "倉位與純停損機制 (不停利)",
                f"一致留倉 / -{active_stop_loss_pct:.1f}%停損" if active_stop_loss_pct > 0 else "一致留倉 / 不設停損",
                delta=f"虧損達-{active_stop_loss_pct:.1f}%即停損(不停利)" if active_stop_loss_pct > 0 else "訊號不連貫開盤平倉(不停利)",
                delta_color="off",
            )
        with k4:
            st.metric(
                "累計手續與稅費損耗",
                f"-{total_cost_spent:.3f}%",
                delta=f"有效參與日數: {active_signals} 日",
                delta_color="off",
            )

        r1, r2, r3, r4 = st.columns(4)
        with r1:
            st.metric(
                "樣本外最大回撤 (MDD)",
                f"{max_drawdown:.2f}%",
                delta="純樣本外盲測",
                delta_color="inverse",
            )
        with r2:
            st.metric(
                "樣本外年化夏普比率",
                f"{sharpe_ratio:.2f}",
                delta="報酬波動比 (Rf=1.5%)",
                delta_color="normal" if sharpe_ratio >= 1.0 else "off",
            )
        with r3:
            st.metric(
                "樣本外卡瑪比率",
                f"{calmar_ratio:.2f}",
                delta="年化淨報酬 / |MDD|",
                delta_color="normal" if calmar_ratio >= 2.0 else "off",
            )
        with r4:
            pf_daily_str = _fmt_pf(profit_factor)
            pf_trade_str = _fmt_pf(trade_profit_factor)
            st.metric(
                "樣本外獲利因子 (日 / 筆)",
                f"{pf_daily_str} / {pf_trade_str}",
                delta="每日損益 PF ｜ 逐筆波段 PF",
                delta_color="normal" if profit_factor >= 1.5 else "off",
            )

        fig_verify = go.Figure()

        fig_verify.add_trace(
            go.Scatter(
                x=date_labels,
                y=probs_pct,
                mode="lines+markers+text" if len(date_labels) <= 60 else "lines",
                name="樣本外預測勝率 P(Up)",
                line=dict(color="#f59e0b", width=2.5),
                text=[f"{p:.1f}%" for p in probs_pct] if len(date_labels) <= 60 else None,
                textposition="top center",
                yaxis="y1",
            )
        )

        fig_verify.add_trace(
            go.Bar(
                x=date_labels,
                y=gross_returns,
                name="臺指期單日波段毛損益 (%) [訊號一致留倉、不連貫開盤平倉]",
                marker=dict(color=bar_colors, opacity=bar_opacities),
                text=(
                    [
                        (
                            f"{r:+.2f}%"
                            if not np.isnan(r) and abs(r) > 0.001
                            else ("0.00%" if not np.isnan(r) else "待結算")
                        )
                        for r in gross_returns
                    ]
                    if len(date_labels) <= 60
                    else None
                ),
                textposition="auto",
                yaxis="y2",
            )
        )

        fig_verify.add_hline(
            y=threshold_bull,
            line_dash="dot",
            line_color="rgba(244, 63, 94, 0.7)",
            annotation_text=f"多方波段門檻 ({threshold_bull}%)",
            annotation_position="bottom right",
            annotation_font_color="#f43f5e",
        )
        fig_verify.add_hline(
            y=threshold_bear,
            line_dash="dot",
            line_color="rgba(16, 185, 129, 0.7)",
            annotation_text=f"空方波段門檻 ({threshold_bear}%)",
            annotation_position="top right",
            annotation_font_color="#10b981",
        )

        fig_verify.update_layout(
            title=(
                f"<b>最近 {OOS_TEST_DAYS} 個台股交易日【純樣本外預測勝率 vs 臺指期波段留倉損益】疊加比對</b>"
            ),
            paper_bgcolor="rgba(0,0,0,0)",
            plot_bgcolor="rgba(0,0,0,0)",
            font={"color": "#f8fafc"},
            xaxis=dict(title="樣本外交易日 (T)", gridcolor="#334155"),
            yaxis=dict(
                title="樣本外預測勝率 P(Up)",
                range=[0, 105],
                gridcolor="#334155",
                ticksuffix="%",
            ),
            yaxis2=dict(
                title="當日近月臺指期波段損益 (%)",
                overlaying="y",
                side="right",
                gridcolor="rgba(0,0,0,0)",
                ticksuffix="%",
            ),
            legend=dict(
                orientation="h",
                yanchor="bottom",
                y=1.02,
                xanchor="right",
                x=1,
            ),
            height=370,
            margin=dict(l=20, r=20, t=40, b=20),
        )
        st.plotly_chart(fig_verify, use_container_width=True)

        fig_equity = go.Figure()

        fig_equity.add_trace(
            go.Scatter(
                x=date_labels,
                y=net_equity,
                mode="lines+markers",
                name="樣本外累積淨報酬 (扣除摩擦成本)",
                line=dict(color="#38bdf8", width=3),
                fill="tozeroy",
                fillcolor="rgba(56, 189, 248, 0.15)",
            )
        )

        fig_equity.add_trace(
            go.Scatter(
                x=date_labels,
                y=gross_equity,
                mode="lines",
                name="樣本外毛報酬 (未扣摩擦成本)",
                line=dict(color="#818cf8", width=1.8, dash="dot"),
            )
        )

        fig_equity.add_hline(
            y=0, line_width=1, line_color="#64748b", line_dash="solid"
        )

        fig_equity.update_layout(
            title=(
                f"<b>最近 {OOS_TEST_DAYS} 日純樣本外波段留倉累積模擬淨值曲線 (OOS Equity Curve) | Sharpe:"
                f" {sharpe_ratio:.2f} | Calmar: {calmar_ratio:.2f} | MDD:"
                f" {max_drawdown:.2f}%</b>"
            ),
            paper_bgcolor="rgba(0,0,0,0)",
            plot_bgcolor="rgba(0,0,0,0)",
            font={"color": "#f8fafc"},
            xaxis=dict(title="樣本外交易日 (T)", gridcolor="#334155"),
            yaxis=dict(
                title="累積報酬率 (%)",
                gridcolor="#334155",
                ticksuffix="%",
                zeroline=True,
                zerolinecolor="#64748b",
            ),
            legend=dict(
                orientation="h",
                yanchor="bottom",
                y=1.02,
                xanchor="right",
                x=1,
            ),
            height=330,
            margin=dict(l=20, r=20, t=40, b=20),
        )
        st.plotly_chart(fig_equity, use_container_width=True)

        if not trades_df.empty:
            st.markdown(f"##### 📋 最近 {OOS_TEST_DAYS} 日純樣本外逐筆波段留倉交易明細 (OOS Swing-Trades | 訊號不連貫以預測日開盤價平倉)")
            display_trades = trades_df.drop(
                columns=["_net_val"], errors="ignore"
            )
            st.dataframe(
                display_trades, use_container_width=True, hide_index=True
            )

        st.markdown(
            f"##### 📑 最近 {OOS_TEST_DAYS} 日純樣本外波段留倉市價結算流水帳 (含美股同日對齊、國安基金狀態與重大事件)"
        )
        pos_labels = [
            (
                "🟢 多單留倉 (+1)"
                if p == 1
                else ("🔴 空單留倉 (-1)" if p == -1 else "⚪ 空手無部位 (0)")
            )
            for p in positions
        ]

        us_align_labels = (
            [
                f"{usd}" + (f" ({ev})" if ev else "")
                for usd, ev in zip(us_dates_list, us_events_list)
            ]
            if len(us_dates_list) == len(date_labels)
            else ["-"] * len(date_labels)
        )

        nsf_status_labels = [
            "🛡️ 護盤期間(1)" if check_is_nsf_active(pd.to_datetime(d).date()) == 1 else "未護盤(0)"
            for d in date_labels
        ]

        table_df = pd.DataFrame({
            "樣本類別": ["純樣本外測試 (OOS)"] * len(date_labels),
            "目標交易日 (T)": date_labels,
            "國安基金": nsf_status_labels,
            "近月期開盤 (TXF Open)": [
                f"{op:,.1f}" if not np.isnan(op) else "-"
                for op in txf_open_prices
            ],
            "近月期收盤 (TXF Close)": [
                f"{cp:,.1f}" if not np.isnan(cp) else "-"
                for cp in txf_close_prices
            ],
            "對齊美股結算日": us_align_labels,
            "樣本外預測勝率": [f"{p:.1f}%" for p in probs_pct],
            "策略訊號": signal_types,
            "收盤留倉部位": pos_labels,
            "會計執行動作 (開盤平倉/留倉續抱)": validation_status,
            "單日波段毛損益": [
                f"{gr:+.2f}%" if not np.isnan(gr) else "尚未結算"
                for gr in gross_returns
            ],
            "當日摩擦成本": [
                f"-{c:.3f}%" if c > 0 else "0.000%" for c in friction_costs
            ],
            "單日實質淨損益": [
                f"{nr:+.2f}%" if not np.isnan(nr) else "尚未結算"
                for nr in net_returns
            ],
        })
        st.dataframe(table_df, use_container_width=True, hide_index=True)

        if enable_signal_ledger and active_ledger_df is not None and not active_ledger_df.empty:
            with st.expander(
                f"📒 檢視永久存檔之實盤歷史訊號日誌 (`oos_signal_ledger.parquet`｜共鎖定 {len(active_ledger_df)} 個交易日)",
                expanded=False,
            ):
                ledger_view = active_ledger_df.sort_index(ascending=False).copy()
                ledger_view.index = pd.to_datetime(ledger_view.index).strftime("%Y-%m-%d")
                ledger_view.index.name = "預測交易日"
                st.dataframe(ledger_view, use_container_width=True)
                st.download_button(
                    label="📥 匯出完整實盤歷史訊號日誌 (CSV)",
                    data=ledger_view.to_csv(encoding="utf-8-sig").encode("utf-8-sig"),
                    file_name=f"oos_signal_ledger_{data['target_date']}.csv",
                    mime="text/csv",
                    use_container_width=True,
                )
    else:
        st.warning("歷史交易日資料不足，無法繪製純樣本外測試比對圖。")

def _is_running_in_streamlit() -> bool:
    try:
        from streamlit.runtime.scriptrunner import get_script_run_ctx
        return get_script_run_ctx() is not None
    except Exception:
        return False


if __name__ == "__main__" or _is_running_in_streamlit():
    main()
