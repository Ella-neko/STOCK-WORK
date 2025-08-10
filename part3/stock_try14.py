import argparse
import traceback
from pathlib import Path
from typing import Any, NamedTuple

import matplotlib
import yaml

matplotlib.use("TkAgg")
import yfinance as yf
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
from datetime import datetime, timedelta
import warnings
import matplotlib.ticker as mticker

warnings.filterwarnings('ignore')

plt.rcParams['font.sans-serif'] = ['Microsoft JhengHei', 'Arial Unicode MS', 'SimHei']
plt.rcParams['axes.unicode_minus'] = False


class Config(NamedTuple):
    target_date: str
    sim_min: int
    sim_max: int
    days: int
    shape_diffs: list[int]
    volume_diffs: list[int]
    body_shape_coff: float
    enable_volume_filter: bool
    enable_color_filter: bool
    enable_shape_filter: bool
    trend_coef: float
    shape_coef: float
    color_penalty_coef: float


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
            pct = (closes[i] - closes[i - 1]) / closes[i - 1]
            pct_diffs.append(pct)
        return np.array(pct_diffs)

    def normalize_pattern(self, pattern_data, body_shape_coff: float):
        opens = pattern_data['Open'].values
        highs = pattern_data['High'].values
        lows = pattern_data['Low'].values
        closes = pattern_data['Close'].values

        upper_shadows = (highs - np.maximum(opens, closes))
        lower_shadows = (np.minimum(opens, closes) - lows)
        bodies = (closes - opens)

        shadow_coff = 1 - body_shape_coff

        return np.stack([upper_shadows * shadow_coff, lower_shadows * shadow_coff, bodies * body_shape_coff]), np.abs(
            bodies)

    def calculate_color_mismatch_penalty(self, target_pattern, current_pattern):
        target_body = (target_pattern['Close'].values - target_pattern['Open'].values)
        current_body = (current_pattern['Close'].values - current_pattern['Open'].values)

        mismatch = np.sum(np.sign(target_body) != np.sign(current_body))
        penalty = mismatch / len(target_body)
        return penalty

    def collect_volume_data(self, pattern_data):
        volume_data = pattern_data['Volume'].values
        return volume_data

    def compute_similarity(self, total_score, best_score, score_scale):
        if abs(total_score - best_score) > score_scale:
            return 0

        """根據分數與最佳分數之間的距離，用向量夾角計算相似度（百分比）"""
        angle_scale = np.pi / (score_scale * 2)
        vec_score = np.array([np.cos(total_score * angle_scale), np.sin(total_score * angle_scale)])
        vec_best = np.array([np.cos(best_score * angle_scale), np.sin(best_score * angle_scale)])
        dot_product = np.dot(vec_score, vec_best)
        similarity = (dot_product / (np.linalg.norm(vec_score) * np.linalg.norm(vec_best))) * 100
        return similarity.item()

    def find_similar_patterns(self, config: Config):
        similarity_min = config.sim_min
        similarity_max = config.sim_max

        target_pattern = self.get_pattern_data(config.target_date, config.days)
        if target_pattern is None:
            return []

        target_pct_diff = self.calculate_pct_differences(target_pattern)
        target_norm, target_bodies = self.normalize_pattern(target_pattern, config.body_shape_coff)
        target_volume = self.collect_volume_data(target_pattern)

        volume_diffs = np.array(config.volume_diffs)
        volume_upper_bounds = target_volume * (volume_diffs / 100 + 1)
        volume_lower_bounds = target_volume * (-volume_diffs / 100 + 1)

        shape_diff = np.array(config.shape_diffs)
        shape_upper_bounds = target_bodies * (shape_diff / 100 + 1)
        shape_lower_bounds = target_bodies * (-shape_diff / 100 + 1)

        all_results = []
        target_date_tz = pd.to_datetime(config.target_date).tz_localize('Asia/Taipei')

        # 先跑一遍，把所有 raw score 記下來
        trend_raw_scores = []
        shape_raw_scores = []
        color_penalties = []

        for i in range(len(self.data) - config.days + 1):
            current_pattern = self.data.iloc[i:i + config.days]
            current_start_date = current_pattern.index[0]

            if abs((current_start_date - target_date_tz).days) < config.days:
                continue

            current_pct_diff = self.calculate_pct_differences(current_pattern)
            if len(current_pct_diff) != len(target_pct_diff):
                continue

            current_norm, current_bodies = self.normalize_pattern(current_pattern, config.body_shape_coff)
            current_volume = self.collect_volume_data(current_pattern)

            trend_score_raw = np.linalg.norm(target_pct_diff - current_pct_diff)
            day_shape_scores_raw = np.linalg.norm(target_norm - current_norm, axis=0)
            shape_score_raw = day_shape_scores_raw.mean()
            color_penalty = self.calculate_color_mismatch_penalty(target_pattern, current_pattern)

            all_results.append({
                'date': current_start_date,
                'data': current_pattern,
                'trend_raw': trend_score_raw,
                'shape_raw': shape_score_raw,
                "bodies": current_bodies,
                "volume": current_volume,
                'day_shape_scores_raw': day_shape_scores_raw,
                'color_penalty': color_penalty
            })

            trend_raw_scores.append(trend_score_raw)
            shape_raw_scores.append(shape_score_raw)
            color_penalties.append(color_penalty)

        # 計算 mean 和 std
        trend_mean = np.mean(trend_raw_scores)
        trend_std = np.std(trend_raw_scores) + 1e-8  # 避免除以 0

        shape_mean = np.mean(shape_raw_scores)
        shape_std = np.std(shape_raw_scores) + 1e-8

        # 重新計算正規化後的總分
        for item in all_results:
            trend_norm = ((item['trend_raw'] - trend_mean) / trend_std)
            shape_norm = ((item['shape_raw'] - shape_mean) / shape_std)

            day_shape_scores_norm = ((item['day_shape_scores_raw'] - shape_mean) / shape_std)

            total_score = trend_norm * config.trend_coef + shape_norm * config.shape_coef + item[
                'color_penalty'] * config.color_penalty_coef

            item['trend'] = trend_norm
            item['shape'] = shape_norm
            item['day_shape_scores'] = day_shape_scores_norm
            item['total'] = total_score

        # 分數越小越相似
        all_results.sort(key=lambda x: x['total'])
        # best_score = all_results[0]['total'] if all_results else 0.0

        best_score_per_single_bar = (-shape_mean / shape_std) * 1.0

        best_score = (-trend_mean / trend_std) * config.trend_coef + (-shape_mean / shape_std) * config.shape_coef
        total_score_std = np.std([x['total'] for x in all_results]) + 1e-8
        day_shape_score_scale = shape_std * 8
        score_scale = total_score_std * 4
        print('best_score:', best_score, 'score_scale:', score_scale, 'trend_mean:', trend_mean, 'trend_std:',
              trend_std, 'shape_mean:', shape_mean, 'shape_std:', shape_std, 'total_score_std:', total_score_std)

        for item in all_results:
            item['similarity'] = self.compute_similarity(item['total'], best_score, score_scale)
            item['day_shape_similarity'] = [self.compute_similarity(x, best_score_per_single_bar, day_shape_score_scale)
                                            for x in item['day_shape_scores']]

            # diff_ratio = abs((item['total'] - best_score) / (abs(best_score) + 1e-8))
            # print(item['similarity'], diff_ratio, item['trend'], item['shape'], item['total'], item['color_penalty'])

        filtered = [x for x in all_results if similarity_min <= x['similarity'] <= similarity_max]

        if config.enable_color_filter:
            filtered = [x for x in filtered if (
                (x['color_penalty'] < 1e-8))]

        if config.enable_shape_filter:
            filtered = [x for x in filtered if (
                    (x['bodies'] >= shape_lower_bounds).all() and (x['bodies'] <= shape_upper_bounds).all())]

        if config.enable_volume_filter:
            filtered = [x for x in filtered if (
                    (x['volume'] >= volume_lower_bounds).all() and (x['volume'] <= volume_upper_bounds).all())]
        filtered.sort(key=lambda x: x['similarity'], reverse=True)

        import matplotlib.pyplot as plt
        # === 產生 trend_raw_scores 直方圖 ===
        fig = plt.figure(figsize=(30, 4))
        ax1 = fig.add_subplot(3, 1, 1)
        ax1.hist(np.array([x['trend'] for x in filtered]), bins=30, color='skyblue', edgecolor='black')
        ax1.set_title('Trend Raw Scores Histogram')
        ax1.set_xlabel('Trend Raw Score')
        ax1.set_ylabel('Frequency')
        ax1.grid(axis='y', linestyle='--', alpha=0.7)

        # === 產生 shape_raw_scores 直方圖 ===
        ax2 = fig.add_subplot(3, 1, 2)
        ax2.hist(np.array([x['shape'] for x in filtered]), bins=30, color='salmon', edgecolor='black')
        ax2.set_title('Shape Raw Scores Histogram')
        ax2.set_xlabel('Shape Raw Score')
        ax2.set_ylabel('Frequency')
        ax2.grid(axis='y', linestyle='--', alpha=0.7)

        ax3 = fig.add_subplot(3, 1, 3)
        ax3.hist(np.array([x['total'] for x in filtered]), bins=30, color='salmon', edgecolor='black')
        ax3.set_title('total Scores Histogram')
        ax3.set_xlabel('total Score')
        ax3.set_ylabel('Frequency')
        ax3.grid(axis='y', linestyle='--', alpha=0.7)
        fig.show()

        return filtered

    def plot_candlestick(self, data, title, ax):
        dates = data.index
        opens = data['Open']
        highs = data['High']
        lows = data['Low']
        closes = data['Close']
        volumes = data['Volume']

        max_volumes = volumes.max()
        min_low = lows.min()

        ax.clear()
        width = 0.5

        for i, (open_price, high, low, close, volume) in enumerate(zip(opens, highs, lows, closes, volumes)):
            color = 'red' if close >= open_price else 'green'

            # 畫影線
            ax.plot([i, i], [low, high], color='black', linewidth=1)

            ax.plot([i, i], [0, volume / max_volumes * 20 + min_low - 50], color='blue', linewidth=4, alpha=0.4)

            # 畫實體
            body_height = abs(close - open_price)
            body_center = (high + low) / 2
            rect = Rectangle(
                (i - width / 2, body_center - body_height / 2),
                width,
                body_height,
                facecolor=color,
                edgecolor='black',
                alpha=0.8
            )
            ax.add_patch(rect)

            ax.text(i, body_center, f"{close - open_price:.2f}",
                    ha='center', va='center',
                    fontsize=8, color='blue')

        ax.set_xlim(-0.5, len(dates) - 0.5)
        ax.set_xticks(range(len(dates)))
        ax.set_xticklabels([d.strftime('%Y-%m-%d') for d in dates],
                           rotation=45, fontsize=8)
        ax.set_title(title, fontsize=10)
        ax.grid(True, alpha=0.3)

        # 找原本的最低最高價
        y_min = lows.min() - 50
        y_max = highs.max()

        # 設定 y 軸上下限固定
        ax.set_ylim(y_min, y_max)

        # 計算刻度起始點（10 的倍數）
        tick_start = np.floor(y_min / 10) * 10
        tick_end = np.ceil(y_max / 10) * 10

        # 設定刻度間距為 10
        ax.yaxis.set_major_locator(mticker.MultipleLocator(10))

        # 強制顯示正確範圍內的刻度
        ax.set_yticks(np.arange(tick_start, tick_end + 10, 10))

        ax.yaxis.set_major_formatter(mticker.ScalarFormatter())

    def analyze_and_plot(self, config: Config):
        print(f"分析 {config.target_date} 開始的 {config.days} 天蠟燭圖...")

        target_pattern = self.get_pattern_data(config.target_date, config.days)
        if target_pattern is None:
            return

        similar_patterns = self.find_similar_patterns(config)
        if not similar_patterns:
            print("沒有找到符合條件的相似模式")
            return

        print("\n相似模式列表:")
        for i, pattern in enumerate(similar_patterns):
            print(
                f"{i + 1}. {pattern['date'].strftime('%Y-%m-%d')} | 趨勢: {pattern['trend']:.4f} | 形狀: {pattern['shape']:.4f} | 顏色懲罰: {pattern['color_penalty']:.2f} | 綜合: {pattern['total']:.4f} | 相似度: {pattern['similarity']:.2f}% | {', '.join(f'{x:.2f}' for x in pattern['day_shape_similarity'])}")

        page_size = 2
        total_pages = (len(similar_patterns) + page_size - 1) // page_size
        current_page = 0

        while current_page < total_pages:
            start = current_page * page_size
            end = start + page_size
            current_patterns = similar_patterns[start:end]

            fig_rows = len(current_patterns) + 1
            fig, axes = plt.subplots(fig_rows, 1, figsize=(12, 3.5 * fig_rows))

            if fig_rows == 1:
                axes = [axes]

            self.plot_candlestick(target_pattern, f"目標模式 - {config.target_date}", axes[0])

            for i, pattern in enumerate(current_patterns):
                self.plot_candlestick(
                    pattern['data'],
                    f"相似模式 {start + i + 1} - {pattern['date'].strftime('%Y-%m-%d')} (總分: {pattern['total']:.4f}, 相似度: {pattern['similarity']:.2f}%)",
                    axes[i + 1]
                )

            plt.tight_layout()
            plt.subplots_adjust(hspace=0.6, bottom=0.08)
            plt.show()

            current_page += 1
            if current_page < total_pages:
                input(f"\n按 Enter 繼續顯示第 {current_page + 1}/{total_pages} 頁...")


def parse_config(raw_config: dict[str, Any]) -> Config:
    year = int(raw_config['year'])
    month = int(raw_config['month'])
    day = int(raw_config['day'])
    target_date = f"{year}-{month:02d}-{day:02d}"

    sim_min = int(raw_config['similarity_min'])
    sim_max = int(raw_config['similarity_max'])

    body_shape_coff = float(raw_config['body_shape_coff'])
    enable_volume_filter = raw_config['enable_volume_filter']
    enable_color_filter = raw_config['enable_color_filter']
    enable_shape_filter = raw_config['enable_shape_filter']

    trend_coef = raw_config['trend_coef']
    shape_coef = raw_config['shape_coef']
    color_penalty_coef = raw_config['color_penalty_coef']

    if not (100 >= sim_max > sim_min >= 0):
        raise ValueError(f"sim_max or sim_min out of range: {sim_min=}, {sim_max=}")

    if not 0 <= body_shape_coff <= 1:
        raise ValueError(f'body_shape_coff should in range [0, 1]. got {body_shape_coff=}')

    day_settings = raw_config['day_settings']

    if not isinstance(day_settings, list):
        raise ValueError("day_setting is not a dictionary.")

    days = len(day_settings)
    shape_diffs = []
    volume_diffs = []

    for i, settings in enumerate(day_settings):
        shape_diff = settings["shape_diff"]
        volume_diff = settings["volume_diff"]

        if not (0 <= shape_diff):
            raise ValueError(f"{i + 1}th shape_diff out of range. {shape_diff=}")

        if not (0 <= volume_diff):
            raise ValueError(f"{i + 1}th volume_diff out of range. {volume_diff=}")

        shape_diffs.append(shape_diff)
        volume_diffs.append(volume_diff)

    return Config(
        target_date=target_date,
        sim_min=sim_min,
        sim_max=sim_max,
        days=days,
        shape_diffs=shape_diffs,
        volume_diffs=volume_diffs,
        enable_volume_filter=enable_volume_filter,
        enable_color_filter=enable_color_filter,
        enable_shape_filter=enable_shape_filter,
        trend_coef=trend_coef,
        shape_coef=shape_coef,
        color_penalty_coef=color_penalty_coef,
        body_shape_coff=body_shape_coff
    )


def main():
    analyzer = TSMCandlestickAnalyzer()
    if analyzer.data is not None:
        try:
            parser = argparse.ArgumentParser()
            parser.add_argument("-c", "--config", type=str, required=True)

            args = parser.parse_args()
            config_path: Path = Path(args.config)

            if not config_path.is_file():
                raise FileNotFoundError(config_path)

            with config_path.open() as fp:
                raw_config = yaml.safe_load(fp)

            config = parse_config(raw_config)

            analyzer.analyze_and_plot(config)

        except Exception as e:
            print(f"發生錯誤: {e}")
            traceback.print_exc()


if __name__ == "__main__":
    main()
