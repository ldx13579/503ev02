import pandas as pd
import numpy as np
import os
import ast
from typing import List, Dict, Tuple, Optional
from collections import defaultdict, Counter
from itertools import combinations

from config import (
    PROCESSED_DATA_DIR,
    REPORTS_DIR,
    SIMULATION_CONFIG
)


class TopicAnalyzer:
    def __init__(self):
        self.topic_names = {}
        self.topic_yearly_proportions = None
        self.topic_cooccurrence = None
        self.emerging_keywords = None
    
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
    
    def calculate_yearly_topic_proportions(self, df: pd.DataFrame,
                                            topic_prob_columns: List[str] = None,
                                            save_result: bool = True,
                                            output_filename: str = 'topic_yearly_proportions.csv') -> pd.DataFrame:
        years = sorted(df['year'].unique())
        
        if topic_prob_columns is None:
            topic_prob_columns = [col for col in df.columns if col.startswith('topic_') and col.endswith('_prob')]
        
        topic_ids = [int(col.split('_')[1]) for col in topic_prob_columns]
        
        yearly_proportions = []
        
        for year in years:
            year_df = df[df['year'] == year]
            
            year_row = {'year': year}
            
            total_weight = 0.0
            
            for col, topic_id in zip(topic_prob_columns, topic_ids):
                topic_weight = year_df[col].sum()
                total_weight += topic_weight
                year_row[f'topic_{topic_id}'] = topic_weight
            
            if total_weight > 0:
                for col, topic_id in zip(topic_prob_columns, topic_ids):
                    year_row[f'topic_{topic_id}_prop'] = year_row[f'topic_{topic_id}'] / total_weight
            
            yearly_proportions.append(year_row)
        
        self.topic_yearly_proportions = pd.DataFrame(yearly_proportions)
        
        if save_result:
            output_path = os.path.join(REPORTS_DIR, output_filename)
            self.topic_yearly_proportions.to_csv(output_path, index=False, encoding='utf-8-sig')
            print(f"年度主题占比数据已保存到: {output_path}")
        
        return self.topic_yearly_proportions
    
    def calculate_topic_cooccurrence(self, df: pd.DataFrame,
                                      topic_prob_columns: List[str] = None,
                                      threshold: float = 0.3,
                                      save_result: bool = True,
                                      output_filename: str = 'topic_cooccurrence.csv') -> pd.DataFrame:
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
                        'cooccurrence_count': int(cooccurrence_matrix[i, j] * total_docs if total_docs > 0 else 0)
                    })
        
        self.topic_cooccurrence = pd.DataFrame(cooccurrence_records)
        self.topic_cooccurrence = self.topic_cooccurrence.sort_values(
            by='cooccurrence_strength', ascending=False
        ).reset_index(drop=True)
        
        if save_result:
            output_path = os.path.join(REPORTS_DIR, output_filename)
            self.topic_cooccurrence.to_csv(output_path, index=False, encoding='utf-8-sig')
            print(f"主题共现数据已保存到: {output_path}")
        
        return self.topic_cooccurrence
    
    def extract_emerging_keywords(self, df: pd.DataFrame,
                                   tokens_column: str = 'combined_tokens',
                                   year_column: str = 'year',
                                   top_n: int = 50,
                                   min_freq: int = 5,
                                   save_result: bool = True,
                                   output_filename: str = 'emerging_keywords.csv') -> pd.DataFrame:
        years = sorted(df[year_column].unique())
        
        all_keywords = defaultdict(lambda: {'year_counts': Counter(), 'total_count': 0})
        
        for _, row in df.iterrows():
            year = row[year_column]
            tokens = row[tokens_column] if tokens_column in row else []
            
            for token in tokens:
                all_keywords[token]['year_counts'][year] += 1
                all_keywords[token]['total_count'] += 1
        
        filtered_keywords = {
            kw: data for kw, data in all_keywords.items() 
            if data['total_count'] >= min_freq
        }
        
        emerging_scores = []
        
        for keyword, data in filtered_keywords.items():
            year_counts = data['year_counts']
            
            if len(year_counts) < 2:
                continue
            
            sorted_years = sorted(year_counts.keys())
            
            first_half_years = sorted_years[:len(sorted_years)//2]
            second_half_years = sorted_years[len(sorted_years)//2:]
            
            first_half_count = sum(year_counts.get(y, 0) for y in first_half_years)
            second_half_count = sum(year_counts.get(y, 0) for y in second_half_years)
            
            if first_half_count == 0:
                growth_ratio = float('inf') if second_half_count > 0 else 0
            else:
                growth_ratio = second_half_count / first_half_count
            
            recent_years = sorted_years[-3:] if len(sorted_years) >= 3 else sorted_years
            recent_count = sum(year_counts.get(y, 0) for y in recent_years)
            total_count = data['total_count']
            
            if total_count > 0:
                recent_ratio = recent_count / total_count
            else:
                recent_ratio = 0
            
            if growth_ratio == float('inf'):
                emerging_score = recent_ratio * 2
            else:
                emerging_score = growth_ratio * recent_ratio
            
            year_distribution = {year: year_counts.get(year, 0) for year in years}
            
            emerging_scores.append({
                'keyword': keyword,
                'total_count': total_count,
                'first_half_count': first_half_count,
                'second_half_count': second_half_count,
                'growth_ratio': growth_ratio,
                'recent_ratio': recent_ratio,
                'emerging_score': emerging_score,
                'year_distribution': year_distribution
            })
        
        self.emerging_keywords = pd.DataFrame(emerging_scores)
        self.emerging_keywords = self.emerging_keywords.sort_values(
            by='emerging_score', ascending=False
        ).head(top_n).reset_index(drop=True)
        
        if save_result:
            output_path = os.path.join(REPORTS_DIR, output_filename)
            self.emerging_keywords.to_csv(output_path, index=False, encoding='utf-8-sig')
            print(f"突现关键词数据已保存到: {output_path}")
        
        return self.emerging_keywords
    
    def analyze_topic_trends(self, yearly_proportions: pd.DataFrame = None,
                              save_result: bool = True,
                              output_filename: str = 'topic_trends.csv') -> pd.DataFrame:
        if yearly_proportions is None:
            if self.topic_yearly_proportions is None:
                raise ValueError("请先计算年度主题占比")
            yearly_proportions = self.topic_yearly_proportions
        
        prop_columns = [col for col in yearly_proportions.columns if col.endswith('_prop')]
        
        trend_analysis = []
        
        for col in prop_columns:
            topic_id = int(col.split('_')[1])
            
            values = yearly_proportions[col].values
            years = yearly_proportions['year'].values
            
            if len(values) >= 2:
                x = np.arange(len(values))
                z = np.polyfit(x, values, 1)
                slope = z[0]
                
                if slope > 0.001:
                    trend = '增长'
                elif slope < -0.001:
                    trend = '下降'
                else:
                    trend = '稳定'
            else:
                slope = 0
                trend = '数据不足'
            
            mean_prop = np.mean(values)
            max_prop = np.max(values)
            min_prop = np.min(values)
            max_year = years[np.argmax(values)]
            min_year = years[np.argmin(values)]
            
            trend_analysis.append({
                'topic_id': topic_id,
                'trend': trend,
                'slope': slope,
                'mean_proportion': mean_prop,
                'max_proportion': max_prop,
                'max_year': max_year,
                'min_proportion': min_prop,
                'min_year': min_year,
                'proportion_column': col
            })
        
        trend_df = pd.DataFrame(trend_analysis)
        trend_df = trend_df.sort_values(by='slope', ascending=False).reset_index(drop=True)
        
        if save_result:
            output_path = os.path.join(REPORTS_DIR, output_filename)
            trend_df.to_csv(output_path, index=False, encoding='utf-8-sig')
            print(f"主题趋势分析数据已保存到: {output_path}")
        
        return trend_df
    
    def generate_topic_labels(self, topics_keywords: Dict[int, List[Tuple[str, float]]],
                               num_keywords: int = 3) -> Dict[int, str]:
        topic_labels = {}
        
        for topic_id, keywords in topics_keywords.items():
            top_keywords = [kw for kw, prob in keywords[:num_keywords]]
            topic_labels[topic_id] = '-'.join(top_keywords)
        
        self.topic_names = topic_labels
        return topic_labels
    
    def get_cross_disciplinary_analysis(self, df: pd.DataFrame,
                                         topic_prob_columns: List[str] = None,
                                         threshold: float = 0.3,
                                         save_result: bool = True,
                                         output_filename: str = 'cross_disciplinary_analysis.csv') -> pd.DataFrame:
        if topic_prob_columns is None:
            topic_prob_columns = [col for col in df.columns if col.startswith('topic_') and col.endswith('_prob')]
        
        cross_disciplinary_records = []
        
        for _, row in df.iterrows():
            topic_probs = {int(col.split('_')[1]): row[col] for col in topic_prob_columns}
            
            active_topics = [tid for tid, prob in topic_probs.items() if prob >= threshold]
            
            if len(active_topics) >= 2:
                cross_disciplinary_records.append({
                    'project_id': row.get('project_id', ''),
                    'year': row.get('year', ''),
                    'title': row.get('title', ''),
                    'topic_count': len(active_topics),
                    'active_topics': sorted(active_topics),
                    'topic_probabilities': {tid: topic_probs[tid] for tid in active_topics}
                })
        
        cross_disciplinary_df = pd.DataFrame(cross_disciplinary_records)
        
        if not cross_disciplinary_df.empty:
            year_distribution = cross_disciplinary_df.groupby('year').size().reset_index(name='cross_disciplinary_count')
            print(f"\n跨学科项目年度分布:\n{year_distribution}")
            
            topic_combinations = defaultdict(int)
            for _, row in cross_disciplinary_df.iterrows():
                topics_tuple = tuple(sorted(row['active_topics']))
                topic_combinations[topics_tuple] += 1
            
            top_combinations = sorted(topic_combinations.items(), key=lambda x: x[1], reverse=True)[:10]
            print(f"\nTop 10 跨学科主题组合:")
            for combo, count in top_combinations:
                print(f"  主题 {combo}: {count} 个项目")
        
        if save_result:
            output_path = os.path.join(REPORTS_DIR, output_filename)
            cross_disciplinary_df.to_csv(output_path, index=False, encoding='utf-8-sig')
            print(f"跨学科分析数据已保存到: {output_path}")
        
        return cross_disciplinary_df


def main():
    print("=" * 60)
    print("主题分析模块测试")
    print("=" * 60)
    
    try:
        analyzer = TopicAnalyzer()
        
        df = analyzer.load_data()
        print(f"\n数据列名: {list(df.columns)}")
        print(f"数据示例:\n{df[['project_id', 'year', 'title', 'dominant_topic']].head()}")
        
        print("\n计算年度主题占比...")
        yearly_proportions = analyzer.calculate_yearly_topic_proportions(df)
        print(f"\n年度主题占比数据:")
        print(yearly_proportions)
        
        print("\n计算主题共现强度...")
        cooccurrence = analyzer.calculate_topic_cooccurrence(df)
        print(f"\nTop 10 主题共现:")
        print(cooccurrence.head(10))
        
        print("\n提取突现关键词...")
        emerging_keywords = analyzer.extract_emerging_keywords(df)
        print(f"\nTop 20 突现关键词:")
        print(emerging_keywords[['keyword', 'total_count', 'growth_ratio', 'emerging_score']].head(20))
        
        print("\n分析主题趋势...")
        topic_trends = analyzer.analyze_topic_trends(yearly_proportions)
        print(f"\n主题趋势分析:")
        print(topic_trends[['topic_id', 'trend', 'slope', 'mean_proportion']])
        
        print("\n分析跨学科项目...")
        cross_disciplinary = analyzer.get_cross_disciplinary_analysis(df)
        print(f"\n跨学科项目数量: {len(cross_disciplinary)}")
        
        return {
            'yearly_proportions': yearly_proportions,
            'cooccurrence': cooccurrence,
            'emerging_keywords': emerging_keywords,
            'topic_trends': topic_trends,
            'cross_disciplinary': cross_disciplinary
        }
        
    except FileNotFoundError as e:
        print(f"错误: {e}")
        print("请先运行 LDA 模型训练模块，生成带有主题信息的数据")
        return None


if __name__ == '__main__':
    main()
