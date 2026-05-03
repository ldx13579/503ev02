import pandas as pd
import numpy as np
import os
import matplotlib.pyplot as plt
import matplotlib as mpl
from matplotlib import rcParams
from typing import List, Dict, Tuple, Optional
from collections import defaultdict

import networkx as nx

from config import (
    REPORTS_DIR,
    FIGURES_DIR,
    VISUALIZATION_CONFIG
)


class Visualizer:
    def __init__(self, config: Dict = None):
        self.config = config or VISUALIZATION_CONFIG
        self._setup_matplotlib()
        self.topic_colors = self._generate_topic_colors()
    
    def _setup_matplotlib(self):
        rcParams['font.family'] = self.config.get('font_family', 'SimHei')
        rcParams['axes.unicode_minus'] = self.config.get('axes_unicode_minus', False)
        rcParams['figure.figsize'] = self.config.get('figure_size', (14, 8))
        rcParams['figure.dpi'] = self.config.get('dpi', 150)
        rcParams['font.size'] = 10
        rcParams['axes.titlesize'] = 14
        rcParams['axes.labelsize'] = 12
        rcParams['xtick.labelsize'] = 10
        rcParams['ytick.labelsize'] = 10
        rcParams['legend.fontsize'] = 10
    
    def _generate_topic_colors(self, num_colors: int = 20) -> List[str]:
        cmap = plt.get_cmap(self.config.get('color_palette', 'tab10'))
        colors = [cmap(i % cmap.N) for i in range(num_colors)]
        return colors
    
    def plot_topic_river(self, yearly_proportions: pd.DataFrame,
                          topic_names: Dict[int, str] = None,
                          save_fig: bool = True,
                          fig_filename: str = 'topic_river.png') -> plt.Figure:
        fig, ax = plt.subplots(figsize=self.config.get('figure_size', (14, 8)))
        
        years = yearly_proportions['year'].values
        prop_columns = [col for col in yearly_proportions.columns if col.endswith('_prop')]
        
        topic_ids = [int(col.split('_')[1]) for col in prop_columns]
        topic_data = {tid: yearly_proportions[col].values for tid, col in zip(topic_ids, prop_columns)}
        
        bottom = np.zeros(len(years))
        
        for i, (topic_id, proportions) in enumerate(sorted(topic_data.items())):
            color = self.topic_colors[i % len(self.topic_colors)]
            
            ax.fill_between(
                years,
                bottom,
                bottom + proportions,
                color=color,
                alpha=0.8,
                label=topic_names.get(topic_id, f'主题 {topic_id}') if topic_names else f'主题 {topic_id}'
            )
            
            mid_idx = len(years) // 2
            mid_year = years[mid_idx]
            mid_bottom = bottom[mid_idx]
            mid_prop = proportions[mid_idx]
            
            if mid_prop > 0.05:
                ax.text(
                    mid_year,
                    mid_bottom + mid_prop / 2,
                    topic_names.get(topic_id, f'T{topic_id}') if topic_names else f'T{topic_id}',
                    ha='center',
                    va='center',
                    fontsize=9,
                    fontweight='bold',
                    color='white'
                )
            
            bottom += proportions
        
        ax.set_xlabel('年份')
        ax.set_ylabel('主题占比')
        ax.set_title('科研基金政策主题演化河流图', fontsize=16, fontweight='bold')
        ax.set_xlim(years.min(), years.max())
        ax.set_ylim(0, 1)
        
        ax.set_xticks(years)
        ax.set_xticklabels(years.astype(int), rotation=45)
        
        ax.yaxis.set_major_formatter(plt.FuncFormatter(lambda x, p: f'{x*100:.0f}%'))
        
        handles, labels = ax.get_legend_handles_labels()
        ax.legend(handles[::-1], labels[::-1], loc='upper left', bbox_to_anchor=(1, 1))
        
        plt.grid(True, alpha=0.3, linestyle='--')
        plt.tight_layout()
        
        if save_fig:
            fig_path = os.path.join(FIGURES_DIR, fig_filename)
            plt.savefig(fig_path, dpi=self.config.get('dpi', 150), bbox_inches='tight')
            print(f"主题河流图已保存到: {fig_path}")
        
        return fig
    
    def plot_topic_cooccurrence_network(self, cooccurrence_df: pd.DataFrame,
                                          topic_names: Dict[int, str] = None,
                                          threshold: float = 0.01,
                                          save_fig: bool = True,
                                          fig_filename: str = 'topic_cooccurrence_network.png') -> plt.Figure:
        fig, ax = plt.subplots(figsize=(12, 12))
        
        G = nx.Graph()
        
        filtered_df = cooccurrence_df[cooccurrence_df['cooccurrence_strength'] >= threshold]
        
        for _, row in filtered_df.iterrows():
            topic1 = int(row['topic_1'])
            topic2 = int(row['topic_2'])
            weight = row['cooccurrence_strength']
            
            label1 = topic_names.get(topic1, f'主题 {topic1}') if topic_names else f'主题 {topic1}'
            label2 = topic_names.get(topic2, f'主题 {topic2}') if topic_names else f'主题 {topic2}'
            
            G.add_node(label1, topic_id=topic1)
            G.add_node(label2, topic_id=topic2)
            G.add_edge(label1, label2, weight=weight)
        
        if len(G.nodes()) == 0:
            print("没有满足阈值的共现关系，无法绘制网络图")
            return fig
        
        pos = nx.spring_layout(G, k=2, iterations=50, seed=42)
        
        node_sizes = []
        for node in G.nodes():
            degree = G.degree(node)
            node_sizes.append(800 + degree * 200)
        
        node_colors = []
        for i, node in enumerate(G.nodes()):
            node_colors.append(self.topic_colors[i % len(self.topic_colors)])
        
        nx.draw_networkx_nodes(
            G, pos,
            node_size=node_sizes,
            node_color=node_colors,
            alpha=0.7,
            ax=ax
        )
        
        edges = G.edges(data=True)
        edge_weights = [d['weight'] * 10 for (_, _, d) in edges]
        edge_colors = [plt.cm.Blues(d['weight'] * 5) for (_, _, d) in edges]
        
        nx.draw_networkx_edges(
            G, pos,
            width=edge_weights,
            edge_color=edge_colors,
            alpha=0.6,
            ax=ax
        )
        
        nx.draw_networkx_labels(
            G, pos,
            font_size=10,
            font_weight='bold',
            ax=ax
        )
        
        edge_labels = {(u, v): f"{d['weight']:.3f}" for u, v, d in G.edges(data=True)}
        nx.draw_networkx_edge_labels(
            G, pos,
            edge_labels=edge_labels,
            font_size=8,
            alpha=0.7,
            ax=ax
        )
        
        ax.set_title('主题共现网络图谱', fontsize=16, fontweight='bold')
        plt.axis('off')
        plt.tight_layout()
        
        if save_fig:
            fig_path = os.path.join(FIGURES_DIR, fig_filename)
            plt.savefig(fig_path, dpi=self.config.get('dpi', 150), bbox_inches='tight')
            print(f"主题共现网络图已保存到: {fig_path}")
        
        return fig
    
    def plot_emerging_keywords_barh(self, emerging_keywords_df: pd.DataFrame,
                                     top_n: int = 20,
                                     save_fig: bool = True,
                                     fig_filename: str = 'emerging_keywords.png') -> plt.Figure:
        fig, ax = plt.subplots(figsize=(12, 10))
        
        df = emerging_keywords_df.head(top_n).copy()
        df = df.sort_values(by='emerging_score', ascending=True)
        
        keywords = df['keyword'].values
        scores = df['emerging_score'].values
        growth_ratios = df['growth_ratio'].values
        
        colors = plt.cm.RdYlGn_r(np.linspace(0.2, 0.8, len(keywords)))
        
        bars = ax.barh(keywords, scores, color=colors, alpha=0.8, height=0.7)
        
        for i, (bar, growth) in enumerate(zip(bars, growth_ratios)):
            width = bar.get_width()
            growth_text = '∞' if growth == float('inf') else f'{growth:.1f}x'
            
            ax.text(
                width + 0.01,
                bar.get_y() + bar.get_height() / 2,
                f'增长: {growth_text}',
                va='center',
                fontsize=9,
                fontweight='bold'
            )
        
        ax.set_xlabel('突现得分', fontsize=12)
        ax.set_ylabel('关键词', fontsize=12)
        ax.set_title(f'Top {top_n} 突现关键词分析', fontsize=16, fontweight='bold')
        
        ax.spines['top'].set_visible(False)
        ax.spines['right'].set_visible(False)
        
        plt.grid(True, alpha=0.3, linestyle='--', axis='x')
        plt.tight_layout()
        
        if save_fig:
            fig_path = os.path.join(FIGURES_DIR, fig_filename)
            plt.savefig(fig_path, dpi=self.config.get('dpi', 150), bbox_inches='tight')
            print(f"突现关键词图已保存到: {fig_path}")
        
        return fig
    
    def plot_keyword_time_series(self, emerging_keywords_df: pd.DataFrame,
                                  keywords: List[str] = None,
                                  top_n: int = 5,
                                  save_fig: bool = True,
                                  fig_filename: str = 'keyword_time_series.png') -> plt.Figure:
        fig, ax = plt.subplots(figsize=(14, 8))
        
        if keywords is None:
            keywords = emerging_keywords_df.head(top_n)['keyword'].tolist()
        
        year_distributions = []
        all_years = set()
        
        for keyword in keywords:
            kw_row = emerging_keywords_df[emerging_keywords_df['keyword'] == keyword]
            if not kw_row.empty:
                year_dist = kw_row['year_distribution'].iloc[0]
                year_distributions.append((keyword, year_dist))
                all_years.update(year_dist.keys())
        
        if not year_distributions:
            print("没有找到有效的关键词时间序列数据")
            return fig
        
        years = sorted(all_years)
        
        for i, (keyword, year_dist) in enumerate(year_distributions):
            counts = [year_dist.get(year, 0) for year in years]
            color = self.topic_colors[i % len(self.topic_colors)]
            
            ax.plot(
                years, counts,
                marker='o',
                linewidth=2,
                markersize=6,
                color=color,
                label=keyword
            )
            
            for j, (year, count) in enumerate(zip(years, counts)):
                if count > 0:
                    ax.text(
                        year, count + 2,
                        str(count),
                        ha='center',
                        va='bottom',
                        fontsize=8,
                        color=color
                    )
        
        ax.set_xlabel('年份', fontsize=12)
        ax.set_ylabel('出现频次', fontsize=12)
        ax.set_title('突现关键词年度分布趋势', fontsize=16, fontweight='bold')
        
        ax.set_xticks(years)
        ax.set_xticklabels(years, rotation=45)
        
        ax.legend(loc='upper left', bbox_to_anchor=(1, 1))
        
        plt.grid(True, alpha=0.3, linestyle='--')
        plt.tight_layout()
        
        if save_fig:
            fig_path = os.path.join(FIGURES_DIR, fig_filename)
            plt.savefig(fig_path, dpi=self.config.get('dpi', 150), bbox_inches='tight')
            print(f"关键词时间序列图已保存到: {fig_path}")
        
        return fig
    
    def plot_topic_trend_lines(self, yearly_proportions: pd.DataFrame,
                                topic_names: Dict[int, str] = None,
                                save_fig: bool = True,
                                fig_filename: str = 'topic_trend_lines.png') -> plt.Figure:
        fig, axes = plt.subplots(2, 1, figsize=(14, 12))
        
        years = yearly_proportions['year'].values
        prop_columns = [col for col in yearly_proportions.columns if col.endswith('_prop')]
        
        topic_ids = [int(col.split('_')[1]) for col in prop_columns]
        
        ax1 = axes[0]
        ax2 = axes[1]
        
        for i, (topic_id, col) in enumerate(zip(topic_ids, prop_columns)):
            proportions = yearly_proportions[col].values
            color = self.topic_colors[i % len(self.topic_colors)]
            
            label = topic_names.get(topic_id, f'主题 {topic_id}') if topic_names else f'主题 {topic_id}'
            
            ax1.plot(
                years, proportions,
                marker='o',
                linewidth=2,
                markersize=5,
                color=color,
                label=label,
                alpha=0.8
            )
            
            x = np.arange(len(years))
            z = np.polyfit(x, proportions, 1)
            p = np.poly1d(z)
            trend_line = p(x)
            
            ax2.plot(
                years, trend_line,
                linestyle='--',
                linewidth=2,
                color=color,
                alpha=0.7
            )
        
        ax1.set_xlabel('年份', fontsize=12)
        ax1.set_ylabel('主题占比', fontsize=12)
        ax1.set_title('各主题年度占比变化', fontsize=14, fontweight='bold')
        ax1.set_xticks(years)
        ax1.set_xticklabels(years, rotation=45)
        ax1.yaxis.set_major_formatter(plt.FuncFormatter(lambda x, p: f'{x*100:.0f}%'))
        ax1.legend(loc='upper left', bbox_to_anchor=(1, 1))
        ax1.grid(True, alpha=0.3, linestyle='--')
        
        ax2.set_xlabel('年份', fontsize=12)
        ax2.set_ylabel('趋势线', fontsize=12)
        ax2.set_title('各主题变化趋势线', fontsize=14, fontweight='bold')
        ax2.set_xticks(years)
        ax2.set_xticklabels(years, rotation=45)
        ax2.grid(True, alpha=0.3, linestyle='--')
        
        plt.tight_layout()
        
        if save_fig:
            fig_path = os.path.join(FIGURES_DIR, fig_filename)
            plt.savefig(fig_path, dpi=self.config.get('dpi', 150), bbox_inches='tight')
            print(f"主题趋势线图已保存到: {fig_path}")
        
        return fig
    
    def plot_stacked_area(self, yearly_proportions: pd.DataFrame,
                          topic_names: Dict[int, str] = None,
                          save_fig: bool = True,
                          fig_filename: str = 'topic_stacked_area.png') -> plt.Figure:
        fig, ax = plt.subplots(figsize=(14, 8))
        
        years = yearly_proportions['year'].values
        prop_columns = [col for col in yearly_proportions.columns if col.endswith('_prop')]
        
        topic_ids = [int(col.split('_')[1]) for col in prop_columns]
        
        data = np.array([yearly_proportions[col].values for col in prop_columns])
        
        colors = [self.topic_colors[i % len(self.topic_colors)] for i in range(len(topic_ids))]
        
        labels = [
            topic_names.get(tid, f'主题 {tid}') if topic_names else f'主题 {tid}'
            for tid in topic_ids
        ]
        
        ax.stackplot(years, data, labels=labels, colors=colors, alpha=0.8)
        
        ax.set_xlabel('年份', fontsize=12)
        ax.set_ylabel('主题占比', fontsize=12)
        ax.set_title('主题占比堆积面积图', fontsize=16, fontweight='bold')
        ax.set_xlim(years.min(), years.max())
        ax.set_ylim(0, 1)
        
        ax.set_xticks(years)
        ax.set_xticklabels(years.astype(int), rotation=45)
        
        ax.yaxis.set_major_formatter(plt.FuncFormatter(lambda x, p: f'{x*100:.0f}%'))
        
        handles, labels = ax.get_legend_handles_labels()
        ax.legend(handles[::-1], labels[::-1], loc='upper left', bbox_to_anchor=(1, 1))
        
        plt.grid(True, alpha=0.3, linestyle='--')
        plt.tight_layout()
        
        if save_fig:
            fig_path = os.path.join(FIGURES_DIR, fig_filename)
            plt.savefig(fig_path, dpi=self.config.get('dpi', 150), bbox_inches='tight')
            print(f"堆积面积图已保存到: {fig_path}")
        
        return fig
    
    def generate_visualization_report(self,
                                      yearly_proportions: pd.DataFrame = None,
                                      cooccurrence_df: pd.DataFrame = None,
                                      emerging_keywords_df: pd.DataFrame = None,
                                      topic_trends_df: pd.DataFrame = None,
                                      topic_names: Dict[int, str] = None,
                                      save_figures: bool = True) -> Dict[str, plt.Figure]:
        figures = {}
        
        if yearly_proportions is not None:
            print("\n生成主题河流图...")
            fig = self.plot_topic_river(yearly_proportions, topic_names, save_fig=save_figures)
            figures['topic_river'] = fig
            
            print("\n生成主题趋势线图...")
            fig = self.plot_topic_trend_lines(yearly_proportions, topic_names, save_fig=save_figures)
            figures['topic_trend_lines'] = fig
            
            print("\n生成堆积面积图...")
            fig = self.plot_stacked_area(yearly_proportions, topic_names, save_fig=save_figures)
            figures['stacked_area'] = fig
        
        if cooccurrence_df is not None:
            print("\n生成主题共现网络图...")
            fig = self.plot_topic_cooccurrence_network(cooccurrence_df, topic_names, save_fig=save_figures)
            figures['cooccurrence_network'] = fig
        
        if emerging_keywords_df is not None:
            print("\n生成突现关键词图...")
            fig = self.plot_emerging_keywords_barh(emerging_keywords_df, save_fig=save_figures)
            figures['emerging_keywords'] = fig
            
            print("\n生成关键词时间序列图...")
            fig = self.plot_keyword_time_series(emerging_keywords_df, save_fig=save_figures)
            figures['keyword_time_series'] = fig
        
        print(f"\n共生成 {len(figures)} 个可视化图表")
        
        return figures


def load_analysis_data():
    data = {}
    
    yearly_proportions_path = os.path.join(REPORTS_DIR, 'topic_yearly_proportions.csv')
    if os.path.exists(yearly_proportions_path):
        data['yearly_proportions'] = pd.read_csv(yearly_proportions_path, encoding='utf-8-sig')
    
    cooccurrence_path = os.path.join(REPORTS_DIR, 'topic_cooccurrence.csv')
    if os.path.exists(cooccurrence_path):
        data['cooccurrence'] = pd.read_csv(cooccurrence_path, encoding='utf-8-sig')
    
    emerging_keywords_path = os.path.join(REPORTS_DIR, 'emerging_keywords.csv')
    if os.path.exists(emerging_keywords_path):
        df = pd.read_csv(emerging_keywords_path, encoding='utf-8-sig')
        import ast
        df['year_distribution'] = df['year_distribution'].apply(
            lambda x: ast.literal_eval(x) if isinstance(x, str) else x
        )
        data['emerging_keywords'] = df
    
    topic_trends_path = os.path.join(REPORTS_DIR, 'topic_trends.csv')
    if os.path.exists(topic_trends_path):
        data['topic_trends'] = pd.read_csv(topic_trends_path, encoding='utf-8-sig')
    
    return data


def main():
    print("=" * 60)
    print("可视化模块测试")
    print("=" * 60)
    
    visualizer = Visualizer()
    
    data = load_analysis_data()
    
    if not data:
        print("没有找到分析数据，请先运行主题分析模块")
        return None
    
    figures = visualizer.generate_visualization_report(
        yearly_proportions=data.get('yearly_proportions'),
        cooccurrence_df=data.get('cooccurrence'),
        emerging_keywords_df=data.get('emerging_keywords'),
        topic_trends_df=data.get('topic_trends')
    )
    
    plt.show()
    
    return figures


if __name__ == '__main__':
    main()
