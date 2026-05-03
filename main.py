#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
基于隐狄利克雷分配的科研基金政策主题演化分析系统
主程序入口
"""

import os
import sys
import argparse
from datetime import datetime

# 添加项目根目录到Python路径
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from config import SIMULATION_CONFIG, TOPICS_CONFIG
from src import (
    DataGenerator,
    TextPreprocessor,
    LDAModelTrainer,
    TopicAnalyzer,
    Visualizer
)


class NSFCTopicAnalysisPipeline:
    def __init__(self, verbose: bool = True):
        self.verbose = verbose
        self.raw_data = None
        self.processed_data = None
        self.lda_model = None
        self.dictionary = None
        self.corpus = None
        self.topics_keywords = None
        self.topic_names = None
        self.analysis_results = {}
        self.figures = {}
    
    def _log(self, message: str):
        if self.verbose:
            timestamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
            print(f"[{timestamp}] {message}")
    
    def run_data_generation(self, 
                            start_year: int = None,
                            end_year: int = None,
                            total_projects: int = None) -> pd.DataFrame:
        self._log("开始生成模拟数据...")
        
        config = SIMULATION_CONFIG.copy()
        if start_year:
            config['start_year'] = start_year
        if end_year:
            config['end_year'] = end_year
        if total_projects:
            config['total_projects'] = total_projects
        
        generator = DataGenerator(config)
        self.raw_data = generator.generate_dataset()
        generator.save_dataset(self.raw_data)
        
        self._log(f"数据生成完成，共 {len(self.raw_data)} 条项目记录")
        self._log(f"年份范围: {self.raw_data['year'].min()} - {self.raw_data['year'].max()}")
        
        return self.raw_data
    
    def run_preprocessing(self) -> pd.DataFrame:
        if self.raw_data is None:
            raise ValueError("请先生成或加载原始数据")
        
        self._log("开始数据预处理...")
        
        preprocessor = TextPreprocessor()
        self.processed_data = preprocessor.preprocess_dataframe(self.raw_data)
        
        word_freq = preprocessor.get_word_frequency(self.processed_data['combined_tokens'])
        self._log(f"数据预处理完成")
        self._log(f"词频统计 (Top 10):\n{word_freq.head(10)}")
        
        return self.processed_data
    
    def run_lda_training(self,
                         num_topics: int = None,
                         passes: int = None,
                         find_optimal: bool = False) -> Dict:
        if self.processed_data is None:
            raise ValueError("请先运行数据预处理")
        
        self._log("开始LDA主题模型训练...")
        
        tokens_list = self.processed_data['combined_tokens'].tolist()
        
        trainer = LDAModelTrainer(TOPICS_CONFIG)
        self.dictionary, self.corpus = trainer.prepare_corpus(tokens_list)
        
        self._log(f"词典大小: {len(self.dictionary)}")
        self._log(f"语料库文档数: {len(self.corpus)}")
        
        if find_optimal:
            self._log("搜索最佳主题数...")
            optimal_num, coherence_scores = trainer.find_optimal_topics(
                tokens_list,
                start=2,
                limit=20,
                step=2
            )
            self._log(f"最佳主题数: {optimal_num}")
        else:
            if num_topics is None:
                num_topics = TOPICS_CONFIG.get('num_topics', 10)
            
            self.lda_model = trainer.train_lda_model(
                num_topics=num_topics,
                passes=passes
            )
        
        coherence_score = trainer.compute_coherence_score(tokens_list)
        self._log(f"主题一致性得分: {coherence_score:.4f}")
        
        self.topics_keywords = trainer.get_all_topics_keywords(num_words=10)
        
        self._log("\n各主题关键词:")
        for topic_id, keywords in self.topics_keywords.items():
            keywords_str = ', '.join([kw for kw, prob in keywords[:5]])
            self._log(f"  主题 {topic_id}: {keywords_str}")
        
        self.processed_data = trainer.add_topic_info_to_dataframe(self.processed_data)
        
        trainer.save_model()
        
        self.topic_names = {}
        for topic_id, keywords in self.topics_keywords.items():
            top_keywords = [kw for kw, prob in keywords[:3]]
            self.topic_names[topic_id] = '-'.join(top_keywords)
        
        self._log("LDA模型训练完成")
        
        return {
            'model': self.lda_model,
            'dictionary': self.dictionary,
            'corpus': self.corpus,
            'topics_keywords': self.topics_keywords,
            'topic_names': self.topic_names
        }
    
    def run_topic_analysis(self) -> Dict:
        if self.processed_data is None:
            raise ValueError("请先运行LDA模型训练")
        
        self._log("开始主题分析...")
        
        analyzer = TopicAnalyzer()
        
        self._log("计算年度主题占比...")
        yearly_proportions = analyzer.calculate_yearly_topic_proportions(self.processed_data)
        self.analysis_results['yearly_proportions'] = yearly_proportions
        
        self._log("计算主题共现强度...")
        cooccurrence = analyzer.calculate_topic_cooccurrence(self.processed_data)
        self.analysis_results['cooccurrence'] = cooccurrence
        
        self._log("提取突现关键词...")
        emerging_keywords = analyzer.extract_emerging_keywords(self.processed_data)
        self.analysis_results['emerging_keywords'] = emerging_keywords
        
        self._log("分析主题趋势...")
        topic_trends = analyzer.analyze_topic_trends(yearly_proportions)
        self.analysis_results['topic_trends'] = topic_trends
        
        self._log("分析跨学科项目...")
        cross_disciplinary = analyzer.get_cross_disciplinary_analysis(self.processed_data)
        self.analysis_results['cross_disciplinary'] = cross_disciplinary
        
        self._log("主题分析完成")
        
        return self.analysis_results
    
    def run_visualization(self) -> Dict:
        if not self.analysis_results:
            raise ValueError("请先运行主题分析")
        
        self._log("开始生成可视化图表...")
        
        visualizer = Visualizer()
        
        self.figures = visualizer.generate_visualization_report(
            yearly_proportions=self.analysis_results.get('yearly_proportions'),
            cooccurrence_df=self.analysis_results.get('cooccurrence'),
            emerging_keywords_df=self.analysis_results.get('emerging_keywords'),
            topic_trends_df=self.analysis_results.get('topic_trends'),
            topic_names=self.topic_names
        )
        
        self._log(f"可视化完成，共生成 {len(self.figures)} 个图表")
        
        return self.figures
    
    def run_full_pipeline(self,
                          start_year: int = None,
                          end_year: int = None,
                          total_projects: int = None,
                          num_topics: int = None,
                          passes: int = None,
                          find_optimal_topics: bool = False) -> Dict:
        self._log("=" * 60)
        self._log("开始运行完整的科研基金政策主题演化分析流程")
        self._log("=" * 60)
        
        try:
            self.run_data_generation(start_year, end_year, total_projects)
            
            self.run_preprocessing()
            
            self.run_lda_training(num_topics, passes, find_optimal_topics)
            
            self.run_topic_analysis()
            
            self.run_visualization()
            
            self._log("=" * 60)
            self._log("分析流程完成！")
            self._log("=" * 60)
            
            self._print_summary()
            
            return {
                'raw_data': self.raw_data,
                'processed_data': self.processed_data,
                'lda_model': self.lda_model,
                'dictionary': self.dictionary,
                'corpus': self.corpus,
                'topics_keywords': self.topics_keywords,
                'topic_names': self.topic_names,
                'analysis_results': self.analysis_results,
                'figures': self.figures
            }
            
        except Exception as e:
            self._log(f"分析流程出错: {str(e)}")
            raise
    
    def _print_summary(self):
        self._log("\n" + "=" * 60)
        self._log("分析结果摘要")
        self._log("=" * 60)
        
        if self.raw_data is not None:
            self._log(f"\n1. 数据统计:")
            self._log(f"   - 总项目数: {len(self.raw_data)}")
            self._log(f"   - 年份范围: {self.raw_data['year'].min()} - {self.raw_data['year'].max()}")
            self._log(f"   - 涉及单位数: {self.raw_data['institution'].nunique()}")
        
        if self.topics_keywords is not None:
            self._log(f"\n2. 主题模型结果:")
            self._log(f"   - 主题数: {len(self.topics_keywords)}")
            for topic_id, keywords in self.topics_keywords.items():
                keywords_str = ', '.join([kw for kw, prob in keywords[:5]])
                self._log(f"   - 主题 {topic_id} ({self.topic_names.get(topic_id, '')}): {keywords_str}")
        
        if 'topic_trends' in self.analysis_results:
            self._log(f"\n3. 主题趋势分析:")
            trends = self.analysis_results['topic_trends']
            for _, row in trends.iterrows():
                topic_id = row['topic_id']
                trend = row['trend']
                slope = row['slope']
                self._log(f"   - 主题 {topic_id}: {trend} (斜率: {slope:.4f})")
        
        if 'emerging_keywords' in self.analysis_results:
            self._log(f"\n4. 突现关键词 (Top 10):")
            keywords = self.analysis_results['emerging_keywords'].head(10)
            for _, row in keywords.iterrows():
                growth = '∞' if row['growth_ratio'] == float('inf') else f"{row['growth_ratio']:.1f}x"
                self._log(f"   - {row['keyword']}: 增长 {growth}, 突现得分 {row['emerging_score']:.3f}")
        
        if 'cross_disciplinary' in self.analysis_results:
            cross = self.analysis_results['cross_disciplinary']
            self._log(f"\n5. 跨学科分析:")
            self._log(f"   - 跨学科项目数: {len(cross)}")
            if len(cross) > 0:
                avg_topics = cross['topic_count'].mean()
                self._log(f"   - 平均涉及主题数: {avg_topics:.2f}")
        
        self._log(f"\n6. 输出文件:")
        self._log(f"   - 原始数据: data/raw/nsfc_projects.csv")
        self._log(f"   - 预处理数据: data/processed/processed_projects.csv")
        self._log(f"   - 主题数据: data/processed/projects_with_topics.csv")
        self._log(f"   - 分析报告: output/reports/")
        self._log(f"   - 可视化图表: output/figures/")


def main():
    parser = argparse.ArgumentParser(
        description='基于隐狄利克雷分配的科研基金政策主题演化分析系统',
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog='''
示例用法:
  python main.py                    # 运行完整分析流程
  python main.py --start_year 2016 --end_year 2025  # 指定年份范围
  python main.py --num_topics 10    # 指定主题数
  python main.py --find_optimal     # 自动搜索最佳主题数
        '''
    )
    
    parser.add_argument('--start_year', type=int, default=2016,
                        help='数据起始年份 (默认: 2016)')
    parser.add_argument('--end_year', type=int, default=2025,
                        help='数据结束年份 (默认: 2025)')
    parser.add_argument('--total_projects', type=int, default=5000,
                        help='总项目数 (默认: 5000)')
    parser.add_argument('--num_topics', type=int, default=10,
                        help='LDA主题数 (默认: 10)')
    parser.add_argument('--passes', type=int, default=15,
                        help='LDA训练迭代次数 (默认: 15)')
    parser.add_argument('--find_optimal', action='store_true',
                        help='自动搜索最佳主题数')
    parser.add_argument('--verbose', action='store_true', default=True,
                        help='显示详细日志')
    
    args = parser.parse_args()
    
    pipeline = NSFCTopicAnalysisPipeline(verbose=args.verbose)
    
    results = pipeline.run_full_pipeline(
        start_year=args.start_year,
        end_year=args.end_year,
        total_projects=args.total_projects,
        num_topics=args.num_topics,
        passes=args.passes,
        find_optimal_topics=args.find_optimal
    )
    
    return results


if __name__ == '__main__':
    main()
