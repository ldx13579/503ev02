import pandas as pd
import numpy as np
import os
import ast
from typing import List, Dict, Tuple, Optional, Union
from collections import defaultdict, Counter
from itertools import combinations
from scipy import stats
from scipy.stats import mannwhitneyu, wilcoxon
import warnings

from config import (
    PROCESSED_DATA_DIR,
    REPORTS_DIR,
    SIMULATION_CONFIG
)

try:
    import pymannkendall as mk
    HAS_PYMANNKENDALL = True
except ImportError:
    HAS_PYMANNKENDALL = False
    warnings.warn("pymannkendall库未安装，将使用自定义的Mann-Kendall实现")


class MannKendallAnalyzer:
    def __init__(self):
        self.mk_results = {}
    
    def _mann_kendall_test(self, data: np.ndarray, alpha: float = 0.05) -> Dict:
        if HAS_PYMANNKENDALL:
            try:
                result = mk.original_test(data, alpha=alpha)
                return {
                    'trend': result.trend,
                    'h': result.h,
                    'p_value': result.p,
                    'z_score': result.z,
                    'tau': result.Tau,
                    'slope': result.slope,
                    'intercept': result.intercept
                }
            except Exception as e:
                warnings.warn(f"pymannkendall测试失败，使用自定义实现: {e}")
        
        return self._custom_mann_kendall(data, alpha)
    
    def _custom_mann_kendall(self, data: np.ndarray, alpha: float = 0.05) -> Dict:
        n = len(data)
        if n < 3:
            return {
                'trend': '数据不足',
                'h': False,
                'p_value': 1.0,
                'z_score': 0.0,
                'tau': 0.0,
                'slope': 0.0,
                'intercept': 0.0
            }
        
        s = 0
        for i in range(n - 1):
            for j in range(i + 1, n):
                if data[j] > data[i]:
                    s += 1
                elif data[j] < data[i]:
                    s -= 1
        
        unique_data, counts = np.unique(data, return_counts=True)
        tie_correction = np.sum(counts * (counts - 1) * (2 * counts + 5))
        
        var_s = (n * (n - 1) * (2 * n + 5) - tie_correction) / 18
        
        if s > 0:
            z = (s - 1) / np.sqrt(var_s) if var_s > 0 else 0
        elif s < 0:
            z = (s + 1) / np.sqrt(var_s) if var_s > 0 else 0
        else:
            z = 0
        
        p_value = 2 * (1 - stats.norm.cdf(abs(z)))
        
        if abs(z) > stats.norm.ppf(1 - alpha / 2):
            h = True
            if z > 0:
                trend = '增长'
            else:
                trend = '下降'
        else:
            h = False
            trend = '稳定'
        
        slopes = []
        for i in range(n - 1):
            for j in range(i + 1, n):
                if data[j] != data[i]:
                    slope = (data[j] - data[i]) / (j - i)
                    slopes.append(slope)
        
        sen_slope = np.median(slopes) if slopes else 0
        
        if n >= 2:
            x = np.arange(n)
            intercept = np.median(data - sen_slope * x)
        else:
            intercept = 0
        
        return {
            'trend': trend,
            'h': h,
            'p_value': p_value,
            'z_score': z,
            'tau': s / (n * (n - 1) / 2) if n > 1 else 0,
            'slope': sen_slope,
            'intercept': intercept
        }
    
    def analyze_time_series(self, time_series: np.ndarray, 
                             alpha: float = 0.05) -> Dict:
        if not isinstance(time_series, np.ndarray):
            time_series = np.array(time_series)
        
        if len(time_series) < 3:
            return {
                'trend': '数据不足',
                'h': False,
                'p_value': 1.0,
                'z_score': 0.0,
                'tau': 0.0,
                'slope': 0.0,
                'intercept': 0.0,
                'data_length': len(time_series)
            }
        
        result = self._mann_kendall_test(time_series, alpha)
        result['data_length'] = len(time_series)
        result['mean'] = np.mean(time_series)
        result['std'] = np.std(time_series)
        result['min'] = np.min(time_series)
        result['max'] = np.max(time_series)
        
        return result
    
    def sliding_window_significance(self, time_series: np.ndarray,
                                      window_size: int = 3,
                                      step_size: int = 1) -> pd.DataFrame:
        if not isinstance(time_series, np.ndarray):
            time_series = np.array(time_series)
        
        n = len(time_series)
        if n < window_size * 2:
            return pd.DataFrame()
        
        results = []
        
        for i in range(0, n - window_size * 2 + 1, step_size):
            window1 = time_series[i:i + window_size]
            window2 = time_series[i + window_size:i + window_size * 2]
            
            try:
                stat, p_value = mannwhitneyu(window1, window2, alternative='two-sided')
            except Exception:
                stat, p_value = 0, 1.0
            
            try:
                wilcoxon_stat, wilcoxon_p = wilcoxon(window1, window2)
            except Exception:
                wilcoxon_stat, wilcoxon_p = 0, 1.0
            
            mean1 = np.mean(window1)
            mean2 = np.mean(window2)
            change_ratio = mean2 / mean1 if mean1 > 0 else float('inf') if mean2 > 0 else 0
            
            results.append({
                'start_index': i,
                'end_index': i + window_size * 2 - 1,
                'window1_mean': mean1,
                'window2_mean': mean2,
                'change_ratio': change_ratio,
                'mannwhitney_stat': stat,
                'mannwhitney_p': p_value,
                'wilcoxon_stat': wilcoxon_stat,
                'wilcoxon_p': wilcoxon_p,
                'significant_mannwhitney': p_value < 0.05,
                'significant_wilcoxon': wilcoxon_p < 0.05
            })
        
        return pd.DataFrame(results)


class AdvancedTopicAnalyzer:
    def __init__(self):
        self.mk_analyzer = MannKendallAnalyzer()
        self.topic_names = {}
        self.dynamic_threshold = None
    
    def load_data(self, filename: str = 'projects_with_topics.csv') -> pd.DataFrame:
        filepath = os.path.join(PROCESSED_DATA_DIR, filename)
        if not os.path.exists(filepath):
            raise FileNotFoundError(f"主题分析数据文件不存在: {filepath}")
        
        df = pd.read_csv(filepath, encoding='utf-8-sig')
        
        for col in ['title_tokens', 'abstract_tokens', 'combined_tokens', 'topic_probabilities']:
            if col in df.columns:
                df[col] = df[col].apply(lambda x: ast.literal_eval(x) if isinstance(x, str) else x)
        
        print(f"成功加载主题分析数据: {len(df)} 条记录")
        return df
    
    def calculate_dynamic_threshold(self, df: pd.DataFrame,
                                     topic_prob_columns: List[str] = None,
                                     method: str = 'median_std',
                                     std_multiplier: float = 0.5) -> float:
        if topic_prob_columns is None:
            topic_prob_columns = [col for col in df.columns if col.startswith('topic_') and col.endswith('_prob')]
        
        all_probs = []
        for col in topic_prob_columns:
            all_probs.extend(df[col].values)
        
        all_probs = np.array(all_probs)
        
        if method == 'median_std':
            median_prob = np.median(all_probs)
            std_prob = np.std(all_probs)
            threshold = median_prob + std_multiplier * std_prob
            print(f"动态阈值计算 (中位数+{std_multiplier}*标准差):")
            print(f"  中位数: {median_prob:.4f}")
            print(f"  标准差: {std_prob:.4f}")
            print(f"  阈值: {threshold:.4f}")
        
        elif method == 'percentile':
            threshold = np.percentile(all_probs, 75)
            print(f"动态阈值计算 (75百分位): {threshold:.4f}")
        
        elif method == 'mean_std':
            mean_prob = np.mean(all_probs)
            std_prob = np.std(all_probs)
            threshold = mean_prob + std_multiplier * std_prob
            print(f"动态阈值计算 (均值+{std_multiplier}*标准差):")
            print(f"  均值: {mean_prob:.4f}")
            print(f"  标准差: {std_prob:.4f}")
            print(f"  阈值: {threshold:.4f}")
        
        else:
            threshold = 0.3
            print(f"使用默认阈值: {threshold:.4f}")
        
        self.dynamic_threshold = threshold
        return threshold
    
    def calculate_topic_cooccurrence_dynamic(self, df: pd.DataFrame,
                                               topic_prob_columns: List[str] = None,
                                               method: str = 'median_std',
                                               std_multiplier: float = 0.5,
                                               save_result: bool = True,
                                               output_filename: str = 'topic_cooccurrence_dynamic.csv') -> pd.DataFrame:
        threshold = self.calculate_dynamic_threshold(df, topic_prob_columns, method, std_multiplier)
        
        if topic_prob_columns is None:
            topic_prob_columns = [col for col in df.columns if col.startswith('topic_') and col.endswith('_prob')]
        
        topic_ids = [int(col.split('_')[1]) for col in topic_prob_columns]
        num_topics = len(topic_ids)
        
        cooccurrence_matrix = np.zeros((num_topics, num_topics))
        total_docs = 0
        
        for _, row in df.iterrows():
            active_topics = []
            
            for i, (col, topic_id) in enumerate(zip(topic_prob_columns, topic_ids)):
                if row[col] >= threshold:
                    active_topics.append(i)
            
            if len(active_topics) >= 2:
                total_docs += 1
                for i, j in combinations(active_topics, 2):
                    cooccurrence_matrix[i, j] += 1
                    cooccurrence_matrix[j, i] += 1
        
        if total_docs > 0:
            cooccurrence_matrix = cooccurrence_matrix / total_docs
        
        cooccurrence_records = []
        for i, topic_id_1 in enumerate(topic_ids):
            for j, topic_id_2 in enumerate(topic_ids):
                if i < j:
                    cooccurrence_records.append({
                        'topic_1': topic_id_1,
                        'topic_2': topic_id_2,
                        'cooccurrence_strength': cooccurrence_matrix[i, j],
                        'cooccurrence_count': int(cooccurrence_matrix[i, j] * total_docs if total_docs > 0 else 0),
                        'threshold_used': threshold,
                        'threshold_method': method
                    })
        
        cooccurrence_df = pd.DataFrame(cooccurrence_records)
        cooccurrence_df = cooccurrence_df.sort_values(
            by='cooccurrence_strength', ascending=False
        ).reset_index(drop=True)
        
        if save_result:
            output_path = os.path.join(REPORTS_DIR, output_filename)
            cooccurrence_df.to_csv(output_path, index=False, encoding='utf-8-sig')
            print(f"动态阈值主题共现数据已保存到: {output_path}")
        
        return cooccurrence_df
    
    def extract_emerging_keywords_mk(self, df: pd.DataFrame,
                                      tokens_column: str = 'combined_tokens',
                                      year_column: str = 'year',
                                      top_n: int = 50,
                                      min_freq: int = 5,
                                      alpha: float = 0.05,
                                      save_result: bool = True,
                                      output_filename: str = 'emerging_keywords_mk.csv') -> pd.DataFrame:
        years = sorted(df[year_column].unique())
        year_to_idx = {year: i for i, year in enumerate(years)}
        
        all_keywords = defaultdict(lambda: {
            'year_counts': np.zeros(len(years)),
            'total_count': 0
        })
        
        for _, row in df.iterrows():
            year = row[year_column]
            year_idx = year_to_idx[year]
            tokens = row[tokens_column] if tokens_column in row else []
            
            for token in tokens:
                all_keywords[token]['year_counts'][year_idx] += 1
                all_keywords[token]['total_count'] += 1
        
        filtered_keywords = {
            kw: data for kw, data in all_keywords.items() 
            if data['total_count'] >= min_freq
        }
        
        print(f"筛选后关键词数量: {len(filtered_keywords)}")
        
        emerging_scores = []
        
        for keyword, data in filtered_keywords.items():
            year_counts = data['year_counts']
            total_count = data['total_count']
            
            if np.sum(year_counts > 0) < 3:
                continue
            
            mk_result = self.mk_analyzer.analyze_time_series(year_counts, alpha)
            
            sliding_results = self.mk_analyzer.sliding_window_significance(year_counts, window_size=3)
            
            recent_years = 3
            recent_count = np.sum(year_counts[-recent_years:]) if len(year_counts) >= recent_years else np.sum(year_counts)
            
            if total_count > 0:
                recent_ratio = recent_count / total_count
            else:
                recent_ratio = 0
            
            emerging_score = 0
            if mk_result['trend'] == '增长' and mk_result['h']:
                emerging_score = abs(mk_result['slope']) * 10 + recent_ratio * 5
            elif mk_result['trend'] == '增长':
                emerging_score = abs(mk_result['slope']) * 5 + recent_ratio * 3
            elif mk_result['trend'] == '下降' and mk_result['h']:
                emerging_score = -abs(mk_result['slope']) * 10
            elif mk_result['trend'] == '下降':
                emerging_score = -abs(mk_result['slope']) * 5
            
            year_distribution = {year: int(year_counts[i]) for i, year in enumerate(years)}
            
            significant_changes = len(sliding_results[sliding_results['significant_mannwhitney']]) if not sliding_results.empty else 0
            
            emerging_scores.append({
                'keyword': keyword,
                'total_count': total_count,
                'recent_count': int(recent_count),
                'recent_ratio': recent_ratio,
                'trend': mk_result['trend'],
                'significant': mk_result['h'],
                'p_value': mk_result['p_value'],
                'z_score': mk_result['z_score'],
                'tau': mk_result['tau'],
                'slope': mk_result['slope'],
                'intercept': mk_result['intercept'],
                'mean': mk_result['mean'],
                'std': mk_result['std'],
                'emerging_score': emerging_score,
                'significant_changes': significant_changes,
                'year_distribution': year_distribution
            })
        
        keywords_df = pd.DataFrame(emerging_scores)
        
        if not keywords_df.empty:
            keywords_df = keywords_df.sort_values(
                by=['emerging_score', 'significant', 'p_value'],
                ascending=[False, False, True]
            ).head(top_n).reset_index(drop=True)
        
        if save_result:
            output_path = os.path.join(REPORTS_DIR, output_filename)
            keywords_df.to_csv(output_path, index=False, encoding='utf-8-sig')
            print(f"Mann-Kendall突现关键词数据已保存到: {output_path}")
        
        return keywords_df
    
    def analyze_topic_trends_mk(self, yearly_proportions: pd.DataFrame,
                                 alpha: float = 0.05,
                                 save_result: bool = True,
                                 output_filename: str = 'mannkendall_results.csv') -> pd.DataFrame:
        prop_columns = [col for col in yearly_proportions.columns if col.endswith('_prop')]
        
        mk_results = []
        
        for col in prop_columns:
            topic_id = int(col.split('_')[1])
            values = yearly_proportions[col].values
            years = yearly_proportions['year'].values
            
            mk_result = self.mk_analyzer.analyze_time_series(values, alpha)
            
            x = np.arange(len(years))
            if len(x) >= 2:
                z = np.polyfit(x, values, 1)
                linear_slope = z[0]
            else:
                linear_slope = 0
            
            mk_results.append({
                'topic_id': topic_id,
                'trend': mk_result['trend'],
                'significant': mk_result['h'],
                'p_value': mk_result['p_value'],
                'z_score': mk_result['z_score'],
                'tau': mk_result['tau'],
                'slope': mk_result['slope'],
                'linear_slope': linear_slope,
                'intercept': mk_result['intercept'],
                'mean_proportion': mk_result['mean'],
                'std_proportion': mk_result['std'],
                'min_proportion': mk_result['min'],
                'max_proportion': mk_result['max'],
                'proportion_column': col
            })
        
        mk_df = pd.DataFrame(mk_results)
        mk_df = mk_df.sort_values(by=['significant', 'slope'], ascending=[False, False]).reset_index(drop=True)
        
        if save_result:
            output_path = os.path.join(REPORTS_DIR, output_filename)
            mk_df.to_csv(output_path, index=False, encoding='utf-8-sig')
            print(f"Mann-Kendall主题趋势分析数据已保存到: {output_path}")
        
        print("\nMann-Kendall趋势检验结果:")
        print(mk_df[['topic_id', 'trend', 'significant', 'p_value', 'slope']])
        
        return mk_df
    
    def generate_topic_labels(self, topics_keywords: Dict[int, List[Tuple[str, float]]],
                               num_keywords: int = 3) -> Dict[int, str]:
        topic_labels = {}
        
        for topic_id, keywords in topics_keywords.items():
            top_keywords = [kw for kw, prob in keywords[:num_keywords]]
            topic_labels[topic_id] = '-'.join(top_keywords)
        
        self.topic_names = topic_labels
        return topic_labels


class PolicyDataLoader:
    def __init__(self):
        self.policy_keywords = {}
        self.annual_trends = {}
    
    def load_policy_keywords(self, policy_data: Dict[str, List[str]] = None) -> Dict[str, List[str]]:
        if policy_data is None:
            self.policy_keywords = {
                2016: ['人工智能', '大数据', '云计算', '互联网+', '智能制造'],
                2017: ['人工智能', '深度学习', '量子计算', '区块链', '新能源'],
                2018: ['人工智能', '芯片', '5G', '工业互联网', '数字经济'],
                2019: ['人工智能', '5G', '物联网', '边缘计算', '数据安全'],
                2020: ['人工智能', '新基建', '碳中和', '数字抗疫', '在线教育'],
                2021: ['碳中和', '双碳目标', '人工智能', '数字经济', '元宇宙'],
                2022: ['ChatGPT', '大模型', 'AIGC', '碳中和', '数字经济'],
                2023: ['大语言模型', '生成式AI', 'AGI', 'AI安全', '数据要素'],
                2024: ['人工智能', 'AI安全', '数据要素', '量子信息', '生物制造'],
                2025: ['通用人工智能', 'AI治理', '数字孪生', '可持续发展', '科技伦理']
            }
        else:
            self.policy_keywords = policy_data
        
        print(f"加载了 {len(self.policy_keywords)} 个年度的政策关键词")
        return self.policy_keywords
    
    def calculate_annual_policy_trends(self) -> pd.DataFrame:
        all_keywords = set()
        for year, keywords in self.policy_keywords.items():
            all_keywords.update(keywords)
        
        trends = []
        for keyword in all_keywords:
            year_counts = {}
            for year in sorted(self.policy_keywords.keys()):
                year_counts[year] = 1 if keyword in self.policy_keywords[year] else 0
            
            years = sorted(self.policy_keywords.keys())
            counts = [year_counts[y] for y in years]
            
            total_appearances = sum(counts)
            first_appearance = min([y for y, c in year_counts.items() if c > 0], default=None)
            last_appearance = max([y for y, c in year_counts.items() if c > 0], default=None)
            
            if total_appearances >= 2:
                count_array = np.array(counts)
                if np.sum(count_array > 0) >= 3:
                    from scipy import stats
                    x = np.arange(len(years))
                    slope, intercept, r_value, p_value, std_err = stats.linregress(x, count_array)
                else:
                    slope = 0
                    p_value = 1.0
            else:
                slope = 0
                p_value = 1.0
            
            trends.append({
                'keyword': keyword,
                'total_appearances': total_appearances,
                'first_appearance': first_appearance,
                'last_appearance': last_appearance,
                'slope': slope,
                'p_value': p_value,
                'year_distribution': year_counts
            })
        
        trends_df = pd.DataFrame(trends)
        trends_df = trends_df.sort_values(by='total_appearances', ascending=False).reset_index(drop=True)
        
        self.annual_trends = trends_df
        return trends_df
    
    def compare_with_lda_topics(self, lda_keywords: pd.DataFrame,
                                 save_result: bool = True,
                                 output_filename: str = 'policy_lda_comparison.csv') -> pd.DataFrame:
        if self.annual_trends is None:
            self.calculate_annual_policy_trends()
        
        lda_keyword_set = set(lda_keywords['keyword'].tolist())
        policy_keyword_set = set(self.annual_trends['keyword'].tolist())
        
        common_keywords = lda_keyword_set.intersection(policy_keyword_set)
        lda_only = lda_keyword_set - policy_keyword_set
        policy_only = policy_keyword_set - lda_keyword_set
        
        print(f"\n政策关键词与LDA关键词对比:")
        print(f"  共同关键词: {len(common_keywords)} 个")
        print(f"  仅LDA发现: {len(lda_only)} 个")
        print(f"  仅政策文档: {len(policy_only)} 个")
        
        comparison_records = []
        
        for keyword in common_keywords:
            lda_row = lda_keywords[lda_keywords['keyword'] == keyword].iloc[0]
            policy_row = self.annual_trends[self.annual_trends['keyword'] == keyword].iloc[0]
            
            lda_trend = lda_row.get('trend', '未知')
            lda_significant = lda_row.get('significant', False)
            policy_slope = policy_row['slope']
            
            trend_agreement = '一致' if (lda_trend == '增长' and policy_slope > 0) or \
                                        (lda_trend == '下降' and policy_slope < 0) or \
                                        (lda_trend == '稳定' and abs(policy_slope) < 0.1) else '不一致'
            
            comparison_records.append({
                'keyword': keyword,
                'category': '共同关键词',
                'lda_trend': lda_trend,
                'lda_significant': lda_significant,
                'lda_p_value': lda_row.get('p_value', 1.0),
                'lda_emerging_score': lda_row.get('emerging_score', 0),
                'policy_appearances': policy_row['total_appearances'],
                'policy_first_year': policy_row['first_appearance'],
                'policy_last_year': policy_row['last_appearance'],
                'policy_slope': policy_slope,
                'trend_agreement': trend_agreement
            })
        
        for keyword in lda_only:
            lda_row = lda_keywords[lda_keywords['keyword'] == keyword].iloc[0]
            comparison_records.append({
                'keyword': keyword,
                'category': '仅LDA发现',
                'lda_trend': lda_row.get('trend', '未知'),
                'lda_significant': lda_row.get('significant', False),
                'lda_p_value': lda_row.get('p_value', 1.0),
                'lda_emerging_score': lda_row.get('emerging_score', 0),
                'policy_appearances': 0,
                'policy_first_year': None,
                'policy_last_year': None,
                'policy_slope': 0,
                'trend_agreement': '无政策数据'
            })
        
        for keyword in policy_only:
            policy_row = self.annual_trends[self.annual_trends['keyword'] == keyword].iloc[0]
            comparison_records.append({
                'keyword': keyword,
                'category': '仅政策文档',
                'lda_trend': '无LDA数据',
                'lda_significant': False,
                'lda_p_value': 1.0,
                'lda_emerging_score': 0,
                'policy_appearances': policy_row['total_appearances'],
                'policy_first_year': policy_row['first_appearance'],
                'policy_last_year': policy_row['last_appearance'],
                'policy_slope': policy_row['slope'],
                'trend_agreement': '无LDA数据'
            })
        
        comparison_df = pd.DataFrame(comparison_records)
        
        if save_result:
            output_path = os.path.join(REPORTS_DIR, output_filename)
            comparison_df.to_csv(output_path, index=False, encoding='utf-8-sig')
            print(f"政策与LDA对比分析数据已保存到: {output_path}")
        
        return comparison_df


def main():
    print("=" * 60)
    print("高级主题分析模块测试")
    print("=" * 60)
    
    try:
        advanced_analyzer = AdvancedTopicAnalyzer()
        
        df = advanced_analyzer.load_data()
        print(f"\n数据列名: {list(df.columns)}")
        
        print("\n" + "=" * 60)
        print("1. 动态阈值计算测试")
        print("=" * 60)
        
        threshold = advanced_analyzer.calculate_dynamic_threshold(
            df, method='median_std', std_multiplier=0.5
        )
        print(f"\n计算得到的动态阈值: {threshold:.4f}")
        
        print("\n" + "=" * 60)
        print("2. 动态阈值主题共现分析")
        print("=" * 60)
        
        cooccurrence = advanced_analyzer.calculate_topic_cooccurrence_dynamic(
            df, method='median_std', std_multiplier=0.5
        )
        print(f"\nTop 10 主题共现 (动态阈值):")
        print(cooccurrence[['topic_1', 'topic_2', 'cooccurrence_strength', 'cooccurrence_count']].head(10))
        
        print("\n" + "=" * 60)
        print("3. Mann-Kendall突现关键词识别")
        print("=" * 60)
        
        emerging_keywords = advanced_analyzer.extract_emerging_keywords_mk(df, top_n=30)
        if not emerging_keywords.empty:
            print(f"\nTop 20 Mann-Kendall突现关键词:")
            print(emerging_keywords[['keyword', 'trend', 'significant', 'p_value', 'emerging_score']].head(20))
        
        print("\n" + "=" * 60)
        print("4. 政策关键词对比分析")
        print("=" * 60)
        
        policy_loader = PolicyDataLoader()
        policy_keywords = policy_loader.load_policy_keywords()
        
        policy_trends = policy_loader.calculate_annual_policy_trends()
        print(f"\n政策关键词年度趋势 (Top 15):")
        print(policy_trends[['keyword', 'total_appearances', 'first_appearance', 'slope']].head(15))
        
        if not emerging_keywords.empty:
            comparison = policy_loader.compare_with_lda_topics(emerging_keywords)
            print(f"\n对比分析结果统计:")
            print(comparison['category'].value_counts())
            print(comparison['trend_agreement'].value_counts())
        
        return {
            'dynamic_threshold': threshold,
            'cooccurrence': cooccurrence,
            'emerging_keywords': emerging_keywords,
            'policy_trends': policy_trends,
            'comparison': comparison if 'comparison' in dir() else None
        }
        
    except FileNotFoundError as e:
        print(f"错误: {e}")
        print("请先运行 LDA 模型训练模块，生成带有主题信息的数据")
        return None


if __name__ == '__main__':
    main()
