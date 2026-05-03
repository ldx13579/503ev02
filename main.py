#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
基于隐狄利克雷分配的科研基金政策主题演化分析系统
主程序入口 - 增强版（包含Mann-Kendall趋势检验、动态阈值、政策对比分析）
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
    Visualizer,
    MannKendallAnalyzer,
    AdvancedTopicAnalyzer,
    PolicyDataLoader
)


class AdvancedNSFCTopicAnalysisPipeline:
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
        self.advanced_analysis_results = {}
        self.figures = {}
        self.mk_results = None
        self.dynamic_threshold = None
        self.policy_comparison = None
    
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
    
    def run_basic_topic_analysis(self) -> Dict:
        if self.processed_data is None:
            raise ValueError("请先运行LDA模型训练")
        
        self._log("开始基础主题分析...")
        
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
        
        self._log("基础主题分析完成")
        
        return self.analysis_results
    
    def run_advanced_analysis(self,
                               threshold_method: str = 'median_std',
                               std_multiplier: float = 0.5,
                               alpha: float = 0.05,
                               top_n_keywords: int = 50) -> Dict:
        if self.processed_data is None:
            raise ValueError("请先运行LDA模型训练")
        
        self._log("=" * 60)
        self._log("开始高级主题分析")
        self._log("=" * 60)
        
        advanced_analyzer = AdvancedTopicAnalyzer()
        
        self._log("\n1. 动态阈值计算...")
        self.dynamic_threshold = advanced_analyzer.calculate_dynamic_threshold(
            self.processed_data, 
            method=threshold_method, 
            std_multiplier=std_multiplier
        )
        self.advanced_analysis_results['dynamic_threshold'] = self.dynamic_threshold
        
        self._log("\n2. 动态阈值主题共现分析...")
        cooccurrence_dynamic = advanced_analyzer.calculate_topic_cooccurrence_dynamic(
            self.processed_data, 
            method=threshold_method, 
            std_multiplier=std_multiplier
        )
        self.advanced_analysis_results['cooccurrence_dynamic'] = cooccurrence_dynamic
        
        self._log("\n3. Mann-Kendall突现关键词识别...")
        emerging_keywords_mk = advanced_analyzer.extract_emerging_keywords_mk(
            self.processed_data,
            top_n=top_n_keywords,
            alpha=alpha
        )
        self.advanced_analysis_results['emerging_keywords_mk'] = emerging_keywords_mk
        
        if 'yearly_proportions' in self.analysis_results:
            self._log("\n4. Mann-Kendall主题趋势检验...")
            self.mk_results = advanced_analyzer.analyze_topic_trends_mk(
                self.analysis_results['yearly_proportions'],
                alpha=alpha
            )
            self.advanced_analysis_results['mk_results'] = self.mk_results
        
        self._log("\n高级主题分析完成")
        
        return self.advanced_analysis_results
    
    def run_policy_comparison(self, 
                                custom_policy_keywords: Dict[int, List[str]] = None) -> Dict:
        if 'emerging_keywords_mk' not in self.advanced_analysis_results:
            self._log("警告: 未找到Mann-Kendall突现关键词数据，先运行高级分析...")
            if self.processed_data is None:
                raise ValueError("请先运行LDA模型训练和高级分析")
        
        self._log("=" * 60)
        self._log("开始政策关键词对比分析")
        self._log("=" * 60)
        
        policy_loader = PolicyDataLoader()
        
        if custom_policy_keywords:
            policy_keywords = policy_loader.load_policy_keywords(custom_policy_keywords)
        else:
            policy_keywords = policy_loader.load_policy_keywords()
        
        policy_trends = policy_loader.calculate_annual_policy_trends()
        self.policy_comparison = {'policy_trends': policy_trends}
        
        if 'emerging_keywords_mk' in self.advanced_analysis_results:
            lda_keywords = self.advanced_analysis_results['emerging_keywords_mk']
            comparison = policy_loader.compare_with_lda_topics(lda_keywords)
            self.policy_comparison['comparison'] = comparison
        
        self._log("政策对比分析完成")
        
        return self.policy_comparison
    
    def run_advanced_visualization(self) -> Dict:
        if not self.analysis_results and not self.advanced_analysis_results:
            raise ValueError("请先运行主题分析")
        
        self._log("=" * 60)
        self._log("开始生成高级可视化图表")
        self._log("=" * 60)
        
        visualizer = Visualizer()
        
        yearly_proportions = self.analysis_results.get('yearly_proportions')
        cooccurrence = self.advanced_analysis_results.get('cooccurrence_dynamic') or self.analysis_results.get('cooccurrence')
        emerging_keywords = self.advanced_analysis_results.get('emerging_keywords_mk') or self.analysis_results.get('emerging_keywords')
        mk_results = self.advanced_analysis_results.get('mk_results')
        
        self.figures = visualizer.generate_visualization_report(
            yearly_proportions=yearly_proportions,
            cooccurrence_df=cooccurrence,
            emerging_keywords_df=emerging_keywords,
            mk_results_df=mk_results,
            topic_names=self.topic_names
        )
        
        self._log(f"高级可视化完成，共生成 {len(self.figures)} 个图表")
        
        return self.figures
    
    def run_full_advanced_pipeline(self,
                                    start_year: int = None,
                                    end_year: int = None,
                                    total_projects: int = None,
                                    num_topics: int = None,
                                    passes: int = None,
                                    find_optimal_topics: bool = False,
                                    threshold_method: str = 'median_std',
                                    std_multiplier: float = 0.5,
                                    alpha: float = 0.05,
                                    top_n_keywords: int = 50,
                                    custom_policy_keywords: Dict[int, List[str]] = None) -> Dict:
        self._log("=" * 60)
        self._log("开始运行完整的高级科研基金政策主题演化分析流程")
        self._log("=" * 60)
        self._log(f"\n配置参数:")
        self._log(f"  - 年份范围: {start_year or SIMULATION_CONFIG['start_year']} - {end_year or SIMULATION_CONFIG['end_year']}")
        self._log(f"  - 总项目数: {total_projects or SIMULATION_CONFIG['total_projects']}")
        self._log(f"  - LDA主题数: {num_topics or TOPICS_CONFIG['num_topics']}")
        self._log(f"  - 训练迭代次数: {passes or TOPICS_CONFIG['passes']}")
        self._log(f"  - 动态阈值方法: {threshold_method}")
        self._log(f"  - 标准差乘数: {std_multiplier}")
        self._log(f"  - 显著性水平: {alpha}")
        self._log(f"  - 突现关键词数量: {top_n_keywords}")
        
        try:
            self._log("\n" + "=" * 60)
            self._log("第一阶段: 数据生成与预处理")
            self._log("=" * 60)
            
            self.run_data_generation(start_year, end_year, total_projects)
            self.run_preprocessing()
            
            self._log("\n" + "=" * 60)
            self._log("第二阶段: LDA主题模型训练")
            self._log("=" * 60)
            
            self.run_lda_training(num_topics, passes, find_optimal_topics)
            
            self._log("\n" + "=" * 60)
            self._log("第三阶段: 基础主题分析")
            self._log("=" * 60)
            
            self.run_basic_topic_analysis()
            
            self._log("\n" + "=" * 60)
            self._log("第四阶段: 高级统计分析 (Mann-Kendall + 动态阈值)")
            self._log("=" * 60)
            
            self.run_advanced_analysis(
                threshold_method=threshold_method,
                std_multiplier=std_multiplier,
                alpha=alpha,
                top_n_keywords=top_n_keywords
            )
            
            self._log("\n" + "=" * 60)
            self._log("第五阶段: 政策关键词对比分析")
            self._log("=" * 60)
            
            self.run_policy_comparison(custom_policy_keywords)
            
            self._log("\n" + "=" * 60)
            self._log("第六阶段: 高级可视化")
            self._log("=" * 60)
            
            self.run_advanced_visualization()
            
            self._log("=" * 60)
            self._log("高级分析流程完成！")
            self._log("=" * 60)
            
            self._print_advanced_summary()
            
            return {
                'raw_data': self.raw_data,
                'processed_data': self.processed_data,
                'lda_model': self.lda_model,
                'dictionary': self.dictionary,
                'corpus': self.corpus,
                'topics_keywords': self.topics_keywords,
                'topic_names': self.topic_names,
                'basic_analysis': self.analysis_results,
                'advanced_analysis': self.advanced_analysis_results,
                'policy_comparison': self.policy_comparison,
                'figures': self.figures
            }
            
        except Exception as e:
            self._log(f"分析流程出错: {str(e)}")
            import traceback
            traceback.print_exc()
            raise
    
    def _print_advanced_summary(self):
        self._log("\n" + "=" * 60)
        self._log("高级分析结果摘要")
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
        
        if self.dynamic_threshold is not None:
            self._log(f"\n3. 动态阈值计算:")
            self._log(f"   - 计算阈值: {self.dynamic_threshold:.4f}")
        
        if self.mk_results is not None:
            self._log(f"\n4. Mann-Kendall趋势检验结果:")
            for _, row in self.mk_results.iterrows():
                sig_mark = '***' if row['significant'] else ''
                self._log(f"   - 主题 {row['topic_id']}: {row['trend']} {sig_mark} (p={row['p_value']:.4f}, 斜率={row['slope']:.4f})")
        
        if 'emerging_keywords_mk' in self.advanced_analysis_results:
            keywords = self.advanced_analysis_results['emerging_keywords_mk'].head(10)
            self._log(f"\n5. Mann-Kendall突现关键词 (Top 10):")
            for _, row in keywords.iterrows():
                sig_mark = '***' if row['significant'] else ''
                self._log(f"   - {row['keyword']}: {row['trend']} {sig_mark} (p={row['p_value']:.4f}, 得分={row['emerging_score']:.3f})")
        
        if self.policy_comparison is not None:
            if 'comparison' in self.policy_comparison:
                comparison = self.policy_comparison['comparison']
                self._log(f"\n6. 政策对比分析:")
                self._log(f"   - 共同关键词: {len(comparison[comparison['category'] == '共同关键词'])}")
                self._log(f"   - 仅LDA发现: {len(comparison[comparison['category'] == '仅LDA发现'])}")
                self._log(f"   - 仅政策文档: {len(comparison[comparison['category'] == '仅政策文档'])}")
                
                agreement = comparison[comparison['category'] == '共同关键词']['trend_agreement'].value_counts()
                self._log(f"   - 趋势一致性: {agreement.to_dict() if not agreement.empty else '无数据'}")
        
        if len(self.figures) > 0:
            self._log(f"\n7. 生成的可视化图表:")
            for fig_name in sorted(self.figures.keys()):
                self._log(f"   - {fig_name}")
        
        self._log(f"\n8. 输出文件:")
        self._log(f"   - 原始数据: data/raw/nsfc_projects.csv")
        self._log(f"   - 预处理数据: data/processed/processed_projects.csv")
        self._log(f"   - 主题数据: data/processed/projects_with_topics.csv")
        self._log(f"   - 分析报告: output/reports/")
        self._log(f"   - 可视化图表: output/figures/")


def main():
    parser = argparse.ArgumentParser(
        description='基于隐狄利克雷分配的科研基金政策主题演化分析系统 - 增强版',
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog='''
示例用法:
  python main.py                                              # 运行基础分析流程
  python main.py --advanced                                   # 运行高级分析流程
  python main.py --advanced --start_year 2016 --end_year 2025  # 指定年份范围
  python main.py --advanced --threshold_method median_std --std_multiplier 0.5  # 动态阈值配置
  python main.py --advanced --alpha 0.05 --top_n_keywords 50  # 统计显著性配置
        '''
    )
    
    parser.add_argument('--advanced', action='store_true', default=False,
                        help='运行高级分析流程 (包含Mann-Kendall检验、动态阈值、政策对比)')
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
    parser.add_argument('--threshold_method', type=str, default='median_std',
                        choices=['median_std', 'mean_std', 'percentile'],
                        help='动态阈值计算方法 (默认: median_std)')
    parser.add_argument('--std_multiplier', type=float, default=0.5,
                        help='标准差乘数 (默认: 0.5)')
    parser.add_argument('--alpha', type=float, default=0.05,
                        help='Mann-Kendall检验显著性水平 (默认: 0.05)')
    parser.add_argument('--top_n_keywords', type=int, default=50,
                        help='突现关键词数量 (默认: 50)')
    parser.add_argument('--verbose', action='store_true', default=True,
                        help='显示详细日志')
    
    args = parser.parse_args()
    
    if args.advanced:
        pipeline = AdvancedNSFCTopicAnalysisPipeline(verbose=args.verbose)
        
        results = pipeline.run_full_advanced_pipeline(
            start_year=args.start_year,
            end_year=args.end_year,
            total_projects=args.total_projects,
            num_topics=args.num_topics,
            passes=args.passes,
            find_optimal_topics=args.find_optimal,
            threshold_method=args.threshold_method,
            std_multiplier=args.std_multiplier,
            alpha=args.alpha,
            top_n_keywords=args.top_n_keywords
        )
    else:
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


class NSFCTopicAnalysisPipeline(AdvancedNSFCTopicAnalysisPipeline):
    def __init__(self, verbose: bool = True):
        super().__init__(verbose)
    
    def run_topic_analysis(self) -> Dict:
        return self.run_basic_topic_analysis()
    
    def run_visualization(self) -> Dict:
        return self.run_advanced_visualization()


if __name__ == '__main__':
    main()
