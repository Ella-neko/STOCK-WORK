import yfinance as yf
import pandas as pd
import numpy as np
from sklearn.metrics.pairwise import cosine_similarity
import matplotlib.pyplot as plt
import tkinter as tk
from tkinter import ttk, messagebox
from datetime import datetime

# 資料下載（含錯誤處理）
print("📥 正在下載台積電（2330.TW）過去10年資料...")
try:
    df = yf.download("2330.TW", start="2014-01-01", end="2024-12-31").reset_index()
    if df.empty:
        raise ValueError("下載失敗：資料為空")
except Exception as e:
    print("❌ 資料下載失敗：", e)
    exit()

available_dates = df['Date'].dt.strftime('%Y-%m-%d').tolist()

# 特徵擷取函數
def extract_kline_features(df):
    features = []
    for row in df.itertuples(index=False, name=None):
        open_, high, low, close = row[1], row[2], row[3], row[4]
        body = abs(close - open_)
        upper = high - max(open_, close)
        lower = min(open_, close) - low
        total = high - low if high != low else 1e-5
        color = 1 if close >= open_ else 0
        features.append([body / total, upper / total, lower / total, color])
    return np.array(features)

# 找出相似形態
def find_similar_patterns(df, pattern_len, target_start_index):
    target_pattern = extract_kline_features(df.iloc[target_start_index:target_start_index + pattern_len])
    similarities = []
    for i in range(len(df) - pattern_len):
        if abs(i - target_start_index) < pattern_len:
            continue  # 避免重疊區段
        window = df.iloc[i:i + pattern_len]
        window_features = extract_kline_features(window)
        sim = cosine_similarity([target_pattern.flatten()], [window_features.flatten()])[0][0]
        similarities.append((i, sim))
    similarities.sort(key=lambda x: x[1], reverse=True)
    return similarities[:5]

# 繪製 K 線圖
def plot_klines(df, idx_list, pattern_len, target_idx):
    if len(idx_list) == 0:
        messagebox.showinfo("查無相似形態", "無法找到相似的 K 線形態")
        return

    fig, axes = plt.subplots(len(idx_list) + 1, 1, figsize=(10, 2.5 * (len(idx_list) + 1)))
    # 確保 axes 是可索引的 list
    if len(idx_list) == 0:
        axes = [axes]
    elif len(idx_list) == 1:
        axes = [axes[0], axes[1]] if isinstance(axes, np.ndarray) else [axes]

    def plot_single_kline(ax, data, title):
        for i, row in enumerate(data.itertuples()):
            color = 'green' if row.Close >= row.Open else 'red'
            ax.plot([i, i], [row.Low, row.High], color='black')
            ax.bar(i, abs(row.Close - row.Open), bottom=min(row.Open, row.Close), color=color, width=0.5)
        ax.set_title(title)
        ax.set_xticks([])

    target_data = df.iloc[target_idx:target_idx + pattern_len]

    # 取查詢日期（避免 Series）
    date_obj = df.iloc[target_idx].Date
    if isinstance(date_obj, pd.Series):
        date_obj = date_obj.values[0]
    date_str = pd.to_datetime(date_obj).strftime('%Y-%m-%d')

    plot_single_kline(axes[0], target_data,
                      f"🔍 查詢形態（從 {date_str} 起）")

    for i, (idx, sim) in enumerate(idx_list):
        pattern_data = df.iloc[idx:idx + pattern_len]

        date_obj_sim = df.iloc[idx].Date
        if isinstance(date_obj_sim, pd.Series):
            date_obj_sim = date_obj_sim.values[0]
        date_start = pd.to_datetime(date_obj_sim).strftime('%Y-%m-%d')

        plot_single_kline(axes[i + 1], pattern_data,
                          f"相似形態 {i + 1}（起始: {date_start}, 相似度: {sim:.4f}）")

    plt.tight_layout()
    plt.show()

# 按鈕事件
def run_search():
    selected_date = date_combo.get()
    try:
        pattern_len = int(day_spinbox.get())
    except ValueError:
        messagebox.showerror("錯誤", "請輸入正確的天數（數字）")
        return

    try:
        target_start_index = df.index[df['Date'] == pd.to_datetime(selected_date)][0]
    except IndexError:
        messagebox.showerror("錯誤", f"找不到日期 {selected_date}，請選擇正確日期")
        return

    if target_start_index + pattern_len > len(df):
        messagebox.showwarning("超出範圍", "選擇日期 + 天數超出資料範圍")
        return

    matches = find_similar_patterns(df, pattern_len, target_start_index)
    plot_klines(df, matches, pattern_len, target_start_index)

# GUI 介面設計
window = tk.Tk()
window.title("台積電 K 線形態相似搜尋")
window.geometry("400x200")

tk.Label(window, text="選擇起始日期：").pack(pady=5)
date_combo = ttk.Combobox(window, values=available_dates[::-1], width=30)
if available_dates:
    date_combo.set(available_dates[-1])  # 預設為最新日期
date_combo.pack()

tk.Label(window, text="選擇 K 線天數 (2~10)：").pack(pady=5)
day_spinbox = tk.Spinbox(window, from_=2, to=10, width=5)
day_spinbox.pack()

tk.Button(window, text="開始搜尋相似形態", command=run_search, bg="green", fg="white").pack(pady=15)

window.mainloop()
