import matplotlib
matplotlib.use("TkAgg")
import yfinance as yf
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
from datetime import datetime, timedelta
import warnings

warnings.filterwarnings('ignore')

plt.rcParams['font.sans-serif'] = ['Microsoft JhengHei', 'Arial Unicode MS', 'SimHei']
plt.rcParams['axes.unicode_minus'] = False


class TSMCandlestickAnalyzer:
    def __init__(self):
        self.ticker = "2330.TW"
        self.data = None
        self.load_data()

    def load_data(self):
        end_date = datetime.now()
        start_date = end_date - timedelta(days=365 * 20)

        print("正在載入台積電股票數據...")
        tsm = yf.Ticker(self.ticker)
        self.data = tsm.history(start=start_date, end=end_date)

        if self.data.index.tz is None:
            self.data.index = self.data.index.tz_localize('Asia/Taipei')

        print(f"成功載入 {len(self.data)} 天的數據")

    def get_pattern_data(self, start_date, days):
        start_date = pd.to_datetime(start_date)
        if start_date.tz is None:
            start_date = start_date.tz_localize('Asia/Taipei')

        available_dates = self.data.index
        if available_dates.tz is None:
            available_dates = available_dates.tz_localize('Asia/Taipei')

        valid_dates = available_dates[available_dates >= start_date]
        if len(valid_dates) == 0:
            print(f"找不到 {start_date} 之後的交易日")
            return None

        closest_date = valid_dates[0]
        pattern_data = self.data.loc[closest_date:].head(days)

        if len(pattern_data) < days:
            print(f"只找到 {len(pattern_data)} 天的數據")
        return pattern_data

    def calculate_pct_differences(self, pattern_data):
        closes = pattern_data['Close'].values
        pct_diffs = []
        for i in range(1, len(closes)):
            pct = (closes[i] - closes[i-1]) / closes[i-1]
            pct_diffs.append(pct)
        return np.array(pct_diffs)

    def normalize_pattern(self, pattern_data):
        opens = pattern_data['Open'].values
        highs = pattern_data['High'].values
        lows = pattern_data['Low'].values
        closes = pattern_data['Close'].values

        # 上下影線
        upper_shadows = (highs - np.maximum(opens, closes)) / opens * 100
        lower_shadows = (np.minimum(opens, closes) - lows) / opens * 100
        # 實體（收盤對開盤）
        bodies = (closes - opens) / opens * 100

        return np.stack([upper_shadows, lower_shadows, bodies])

    def find_similar_patterns(self, target_date, days):
        target_pattern = self.get_pattern_data(target_date, days)
        if target_pattern is None:
            return []

        target_pct_diff = self.calculate_pct_differences(target_pattern)
        target_norm = self.normalize_pattern(target_pattern)

        similar_patterns = []

        target_date_tz = pd.to_datetime(target_date).tz_localize('Asia/Taipei')

        for i in range(len(self.data) - days + 1):
            current_pattern = self.data.iloc[i:i + days]
            current_start_date = current_pattern.index[0]

            if abs((current_start_date - target_date_tz).days) < days:
                continue

            current_pct_diff = self.calculate_pct_differences(current_pattern)
            if len(current_pct_diff) != len(target_pct_diff):
                continue

            current_norm = self.normalize_pattern(current_pattern)

            # 趨勢相似度：均方根差
            trend_score = np.linalg.norm(target_pct_diff - current_pct_diff)

            # 形狀相似度
            shape_score = sum(np.linalg.norm(target_norm[i] - current_norm[i]) for i in range(3))

            # 綜合相似度（可調權重）
            total_score = trend_score * 0.7 + shape_score * 0.3

            similar_patterns.append({
                'date': current_start_date,
                'data': current_pattern,
                'trend': trend_score,
                'shape': shape_score,
                'total': total_score
            })

        similar_patterns.sort(key=lambda x: x['total'])
        return similar_patterns[:10]

    def plot_candlestick(self, data, title, ax):
        dates = data.index
        opens = data['Open']
        highs = data['High']
        lows = data['Low']
        closes = data['Close']

        ax.clear()
        width = 0.6

        for i, (open_price, high, low, close) in enumerate(zip(opens, highs, lows, closes)):
            color = 'red' if close >= open_price else 'green'
            ax.plot([i, i], [low, high], color='black', linewidth=1)
            height = abs(close - open_price)
            bottom = min(open_price, close)
            rect = Rectangle((i - width / 2, bottom), width, height,
                             facecolor=color, edgecolor='black', alpha=0.8)
            ax.add_patch(rect)

        ax.set_xlim(-0.5, len(dates) - 0.5)
        ax.set_xticks(range(len(dates)))
        ax.set_xticklabels([d.strftime('%Y-%m-%d') for d in dates], rotation=45)
        ax.set_title(title)
        ax.grid(True, alpha=0.3)

    def analyze_and_plot(self, target_date, days):
        print(f"分析 {target_date} 開始的 {days} 天蠟燭圖...")

        target_pattern = self.get_pattern_data(target_date, days)
        if target_pattern is None:
            return

        similar_patterns = self.find_similar_patterns(target_date, days)
        if not similar_patterns:
            print("沒有找到相似的模式")
            return

        fig_rows = min(5, len(similar_patterns) + 1)
        fig, axes = plt.subplots(fig_rows, 1, figsize=(12, 4 * fig_rows))

        if fig_rows == 1:
            axes = [axes]

        self.plot_candlestick(target_pattern, f"目標模式 - {target_date}", axes[0])

        for i, pattern in enumerate(similar_patterns[:fig_rows - 1]):
            self.plot_candlestick(
                pattern['data'],
                f"相似模式 {i + 1} - {pattern['date'].strftime('%Y-%m-%d')} (相似度: {pattern['total']:.4f})",
                axes[i + 1]
            )

        plt.tight_layout()
        plt.show()

        print("\n相似模式列表:")
        for i, pattern in enumerate(similar_patterns):
            print(f"{i + 1}. {pattern['date'].strftime('%Y-%m-%d')} | 趨勢: {pattern['trend']:.4f} | 形狀: {pattern['shape']:.4f} | 綜合: {pattern['total']:.4f}")


def main():
    analyzer = TSMCandlestickAnalyzer()
    if analyzer.data is None:
        return

    while True:
        try:
            year = int(input("年份: "))
            month = int(input("月份: "))
            day = int(input("日期: "))
            days = int(input("分析天數: "))
            target_date = f"{year}-{month:02d}-{day:02d}"

            analyzer.analyze_and_plot(target_date, days)

            if input("繼續分析？(y/n): ").lower() != 'y':
                break
        except Exception as e:
            print(f"發生錯誤: {e}")
            break


if __name__ == "__main__":
    main()
