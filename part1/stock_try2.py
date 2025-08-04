import matplotlib
matplotlib.use("TkAgg")  # 強制使用 TkAgg 後端，避免 InterAgg 問題
import yfinance as yf
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
import matplotlib.dates as mdates
from datetime import datetime, timedelta
import warnings

warnings.filterwarnings('ignore')

# 設定中文字體
plt.rcParams['font.sans-serif'] = ['Microsoft JhengHei', 'Arial Unicode MS', 'SimHei']
plt.rcParams['axes.unicode_minus'] = False


class TSMCandlestickAnalyzer:
    def __init__(self):
        self.ticker = "2330.TW"  # 台積電代碼
        self.data = None
        self.load_data()

    def load_data(self):
        """載入台積電十年歷史數據"""
        try:
            end_date = datetime.now()
            start_date = end_date - timedelta(days=365 * 10)  # 10年數據

            print("正在載入台積電股票數據...")
            tsm = yf.Ticker(self.ticker)
            self.data = tsm.history(start=start_date, end=end_date)

            # 確保時間索引有時區信息
            if self.data.index.tz is None:
                self.data.index = self.data.index.tz_localize('Asia/Taipei')

            print(f"成功載入 {len(self.data)} 天的數據")
            print(f"數據範圍: {self.data.index[0].strftime('%Y-%m-%d')} 到 {self.data.index[-1].strftime('%Y-%m-%d')}")

        except Exception as e:
            print(f"載入數據時發生錯誤: {e}")
            return None

    def get_pattern_data(self, start_date, days):
        """獲取指定日期開始的N天蠟燭圖數據"""
        try:
            start_date = pd.to_datetime(start_date)
            # 確保時區一致
            if start_date.tz is None:
                start_date = start_date.tz_localize('Asia/Taipei')

            # 找到最接近的交易日
            available_dates = self.data.index

            # 處理時區問題
            if available_dates.tz is None:
                available_dates = available_dates.tz_localize('Asia/Taipei')
            elif start_date.tz is None:
                start_date = start_date.tz_localize(available_dates.tz)

            # 找到大於等於指定日期的最近交易日
            valid_dates = available_dates[available_dates >= start_date]
            if len(valid_dates) == 0:
                print(f"錯誤: 找不到 {start_date.strftime('%Y-%m-%d')} 之後的交易日")
                return None

            closest_date = valid_dates[0]

            # 獲取指定天數的數據
            pattern_data = self.data.loc[closest_date:].head(days)

            if len(pattern_data) < days:
                print(f"警告: 只找到 {len(pattern_data)} 天的數據，少於要求的 {days} 天")

            return pattern_data

        except Exception as e:
            print(f"獲取模式數據時發生錯誤: {e}")
            return None

    def calculate_price_differences(self, pattern_data):
        """計算收盤價差"""
        closes = pattern_data['Close'].values
        differences = []

        for i in range(1, len(closes)):
            diff = closes[i] - closes[i - 1]
            differences.append(diff)

        return np.array(differences)

    def normalize_pattern(self, pattern_data):
        """標準化蠟燭圖模式"""
        # 計算相對變化百分比
        opens = pattern_data['Open'].values
        highs = pattern_data['High'].values
        lows = pattern_data['Low'].values
        closes = pattern_data['Close'].values

        # 以第一天開盤價為基準進行標準化
        base_price = opens[0]

        normalized_opens = (opens - base_price) / base_price * 100
        normalized_highs = (highs - base_price) / base_price * 100
        normalized_lows = (lows - base_price) / base_price * 100
        normalized_closes = (closes - base_price) / base_price * 100

        return normalized_opens, normalized_highs, normalized_lows, normalized_closes

    def find_similar_patterns(self, target_date, days, similarity_threshold=0.3):
        """找出相似的趨勢模式"""
        target_pattern = self.get_pattern_data(target_date, days)
        if target_pattern is None:
            return []

        # 計算目標模式的收盤價差
        target_differences = self.calculate_price_differences(target_pattern)

        # 標準化目標模式
        target_norm = self.normalize_pattern(target_pattern)

        similar_patterns = []

        # 將目標日期轉換為正確的時區
        target_date_tz = pd.to_datetime(target_date)
        if target_date_tz.tz is None:
            target_date_tz = target_date_tz.tz_localize('Asia/Taipei')

        # 遍歷所有可能的日期
        for i in range(len(self.data) - days + 1):
            current_pattern = self.data.iloc[i:i + days]

            # 跳過目標日期附近的數據（避免找到自己）
            current_start_date = current_pattern.index[0]
            if abs((current_start_date - target_date_tz).days) < days:
                continue

            # 計算當前模式的收盤價差
            current_differences = self.calculate_price_differences(current_pattern)

            # 確保數據長度匹配
            if len(current_differences) != len(target_differences):
                continue

            # 標準化當前模式
            current_norm = self.normalize_pattern(current_pattern)

            # 計算相似度 (使用歐幾里得距離)
            price_diff_similarity = np.linalg.norm(target_differences - current_differences)

            # 計算蠟燭圖形狀相似度
            shape_similarity = 0
            for j in range(4):  # OHLC四個價格
                shape_similarity += np.linalg.norm(target_norm[j] - current_norm[j])

            # 綜合相似度分數
            total_similarity = price_diff_similarity + shape_similarity * 0.1

            if total_similarity < similarity_threshold:
                similar_patterns.append({
                    'date': current_pattern.index[0],
                    'data': current_pattern,
                    'similarity': total_similarity,
                    'price_diff_similarity': price_diff_similarity,
                    'shape_similarity': shape_similarity
                })

        # 依相似度排序
        similar_patterns.sort(key=lambda x: x['similarity'])

        return similar_patterns[:10]  # 返回最相似的10個模式

    def plot_candlestick(self, data, title, ax):
        """繪製蠟燭圖"""
        dates = data.index
        opens = data['Open']
        highs = data['High']
        lows = data['Low']
        closes = data['Close']

        # 清除軸
        ax.clear()

        width = 0.6
        width2 = 0.05

        # 繪製蠟燭圖
        for i, (date, open_price, high, low, close) in enumerate(zip(dates, opens, highs, lows, closes)):
            # 確定顏色
            color = 'red' if close >= open_price else 'green'

            # 繪製高低線
            ax.plot([i, i], [low, high], color='black', linewidth=1)

            # 繪製實體
            height = abs(close - open_price)
            bottom = min(open_price, close)
            rect = Rectangle((i - width / 2, bottom), width, height,
                             facecolor=color, edgecolor='black', alpha=0.8)
            ax.add_patch(rect)

        # 設定x軸標籤
        ax.set_xlim(-0.5, len(dates) - 0.5)
        ax.set_xticks(range(len(dates)))
        ax.set_xticklabels([date.strftime('%Y-%m-%d') for date in dates], rotation=45)
        ax.set_title(title, fontsize=12, fontweight='bold')
        ax.grid(True, alpha=0.3)

    def analyze_and_plot(self, target_date, days):
        """分析並繪製結果"""
        print(f"正在分析 {target_date} 開始的 {days} 天蠟燭圖模式...")

        # 獲取目標模式
        target_pattern = self.get_pattern_data(target_date, days)
        if target_pattern is None:
            return

        # 找出相似模式
        similar_patterns = self.find_similar_patterns(target_date, days)

        if not similar_patterns:
            print("沒有找到相似的模式")
            return

        # 創建圖表
        fig_rows = min(4, len(similar_patterns) + 1)
        fig, axes = plt.subplots(fig_rows, 1, figsize=(12, 4 * fig_rows))

        if fig_rows == 1:
            axes = [axes]

        # 繪製目標模式
        self.plot_candlestick(target_pattern, f"目標模式 - {target_date} ({days}天)", axes[0])

        # 繪製相似模式
        for i, pattern in enumerate(similar_patterns[:fig_rows - 1]):
            self.plot_candlestick(
                pattern['data'],
                f"相似模式 {i + 1} - {pattern['date'].strftime('%Y-%m-%d')} (相似度: {pattern['similarity']:.3f})",
                axes[i + 1]
            )

        plt.tight_layout()
        plt.show()

        # 顯示統計資訊
        print("\n相似模式統計:")
        print("=" * 60)
        for i, pattern in enumerate(similar_patterns[:5]):
            print(f"{i + 1}. 日期: {pattern['date'].strftime('%Y-%m-%d')}")
            print(f"   相似度分數: {pattern['similarity']:.3f}")
            print(f"   收盤價差相似度: {pattern['price_diff_similarity']:.3f}")
            print(f"   蠟燭圖形狀相似度: {pattern['shape_similarity']:.3f}")
            print("-" * 40)


def main():
    """主程式"""
    analyzer = TSMCandlestickAnalyzer()

    if analyzer.data is None:
        print("無法載入數據，程式結束")
        return

    print("=" * 60)
    print("台積電股票蠟燭圖相似趨勢分析器")
    print("=" * 60)

    while True:
        try:
            print("\n請輸入分析參數:")

            # 獲取用戶輸入
            year = int(input("請輸入年份 (例如: 2024): "))
            month = int(input("請輸入月份 (1-12): "))
            day = int(input("請輸入日期 (1-31): "))
            days = int(input("請輸入要分析的天數 (例如: 5): "))

            # 構建日期字符串
            target_date = f"{year}-{month:02d}-{day:02d}"

            # 取得該時段的原始蠟燭圖資料
            pattern_data = analyzer.get_pattern_data(target_date, days)
            if pattern_data is not None:
                # 顯示該時段的原始蠟燭圖
                fig, ax = plt.subplots(figsize=(10, 4))
                analyzer.plot_candlestick(pattern_data, f"{target_date} 起 {days} 天蠟燭圖", ax)
                plt.tight_layout()
                plt.show()

            # 執行分析
            analyzer.analyze_and_plot(target_date, days)

            # 詢問是否繼續
            continue_analysis = input("\n是否要繼續分析其他日期？(y/n): ")
            if continue_analysis.lower() != 'y':
                break

        except ValueError:
            print("請輸入有效的數字")
        except KeyboardInterrupt:
            print("\n程式被用戶中斷")
            break
        except Exception as e:
            print(f"發生錯誤: {e}")

    print("程式結束，感謝使用！")



if __name__ == "__main__":
    main()