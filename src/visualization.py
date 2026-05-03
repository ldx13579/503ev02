import pandas as pd
import numpy as np
import os
import matplotlib.pyplot as plt
import matplotlib as mpl
from matplotlib import rcParams
from matplotlib.patches import Patch
from scipy.ndimage import gaussian_filter1d
from scipy.interpolate import make_interp_spline
from typing import List, Dict, Tuple, Optional, Union
from collections import defaultdict

import networkx as nx

from config import (
    REPORTS_DIR,
    FIGURES_DIR,
    VISUALIZATION_CONFIG
)


class AdvancedVisualizer:
    def __init__(self, config: Dict = None):
        self.config = config or VISUALIZATION_CONFIG
        self._setup_matplotlib()
        self.topic_colors = self._generate_topic_colors()
    
    def _setup_matplotlib(self):
        rcParams['font.family'] = self.config.get('font_family', 'SimHei')
        rcParams['axes.unicode_minus'] = self.config.get('axes_unicode_minus', False)
        rcParams['figure.figsize'] = self.config.get('figure_size', (16, 10))
        rcParams['figure.dpi'] = self.config.get('dpi', 150)
        rcParams['font.size'] = 11
        rcParams['axes.titlesize'] = 16
        rcParams['axes.labelsize'] = 13
        rcParams['xtick.labelsize'] = 11
        rcParams['ytick.labelsize'] = 11
        rcParams['legend.fontsize'] = 10
        rcParams['axes.facecolor'] = '#f8f9fa'
        rcParams['figure.facecolor'] = 'white'
    
    def _generate_topic_colors(self, num_colors: int = 20) -> List[str]:
        color_palette = [
            '#1f77b4', '#ff7f0e', '#2ca02c', '#d62728', '#9467bd',
            '#8c564b', '#e377c2', '#7f7f7f', '#bcbd22', '#17becf',
            '#aec7e8', '#ffbb78', '#98df8a', '#ff9896', '#c5b0d5',
            '#c49c94', '#f7b6d2', '#c7c7c7', '#dbdb8d', '#9edae5'
        ]
        return color_palette[:num_colors]
    
    def _smooth_curve(self, x: np.ndarray, y: np.ndarray, 
                      smooth_factor: float = 0.5) -> Tuple[np.ndarray, np.ndarray]:
        x_smooth = np.linspace(x.min(), x.max(), 300)
        spl = make_interp_spline(x, y, k=3)
        y_smooth = spl(x_smooth)
        
        y_smooth = gaussian_filter1d(y_smooth, sigma=smooth_factor)
        
        return x_smooth, y_smooth
    
    def plot_advanced_topic_river(self, yearly_proportions: pd.DataFrame,
                                   topic_names: Dict[int, str] = None,
                                   smooth: bool = True,
                                   show_labels: bool = True,
                                   highlight_trending: bool = True,
                                   save_fig: bool = True,
                                   fig_filename: str = 'advanced_topic_river.png') -> plt.Figure:
        fig, ax = plt.subplots(figsize=(16, 10))
        
        years = yearly_proportions['year'].values
        prop_columns = [col for col in yearly_proportions.columns if col.endswith('_prop')]
        
        topic_ids = [int(col.split('_')[1]) for col in prop_columns]
        topic_data = {tid: yearly_proportions[col].values for tid, col in zip(topic_ids, prop_columns)}
        
        topic_trends = {}
        for tid, proportions in topic_data.items():
            x = np.arange(len(years))
            if len(x) >= 2:
                z = np.polyfit(x, proportions, 1)
                topic_trends[tid] = z[0]
            else:
                topic_trends[tid] = 0
        
        sorted_topics = sorted(topic_data.keys(), key=lambda x: topic_trends.get(x, 0), reverse=True)
        
        bottom = np.zeros(len(years))
        
        for i, topic_id in enumerate(sorted_topics):
            proportions = topic_data[topic_id]
            color = self.topic_colors[i % len(self.topic_colors)]
            
            trend = topic_trends.get(topic_id, 0)
            alpha = 0.9 if highlight_trending and abs(trend) > 0.001 else 0.7
            
            if smooth and len(years) >= 4:
                x_smooth, bottom_smooth = self._smooth_curve(years, bottom)
                _, top_smooth = self._smooth_curve(years, bottom + proportions)
                
                ax.fill_between(
                    x_smooth,
                    bottom_smooth,
                    top_smooth,
                    color=color,
                    alpha=alpha,
                    edgecolor='white',
                    linewidth=0.5,
                    label=topic_names.get(topic_id, f'主题 {topic_id}') if topic_names else f'主题 {topic_id}'
                )
            else:
                ax.fill_between(
                    years,
                    bottom,
                    bottom + proportions,
                    color=color,
                    alpha=alpha,
                    edgecolor='white',
                    linewidth=0.5,
                    label=topic_names.get(topic_id, f'主题 {topic_id}') if topic_names else f'主题 {topic_id}'
                )
            
            if show_labels:
                mid_idx = len(years) // 2
                mid_year = years[mid_idx]
                mid_bottom = bottom[mid_idx]
                mid_prop = proportions[mid_idx]
                
                if mid_prop > 0.03:
                    label_text = topic_names.get(topic_id, f'T{topic_id}') if topic_names else f'T{topic_id}'
                    
                    ax.text(
                        mid_year,
                        mid_bottom + mid_prop / 2,
                        label_text,
                        ha='center',
                        va='center',
                        fontsize=9,
                        fontweight='bold',
                        color='white',
                        bbox=dict(facecolor=color, alpha=0.8, edgecolor='none', pad=1)
                    )
            
            bottom += proportions
        
        ax.set_xlabel('年份', fontsize=14, fontweight='bold', labelpad=15)
        ax.set_ylabel('主题占比', fontsize=14, fontweight='bold', labelpad=15)
        ax.set_title('科研基金政策主题演化河流图（2016-2025）', fontsize=18, fontweight='bold', pad=20)
        ax.set_xlim(years.min(), years.max())
        ax.set_ylim(0, 1)
        
        ax.set_xticks(years)
        ax.set_xticklabels(years.astype(int), rotation=45, ha='right', fontsize=11)
        
        ax.yaxis.set_major_formatter(plt.FuncFormatter(lambda x, p: f'{x*100:.0f}%'))
        ax.yaxis.grid(True, alpha=0.3, linestyle='--')
        
        handles, labels = ax.get_legend_handles_labels()
        
        legend_elements = [Patch(facecolor=self.topic_colors[i % len(self.topic_colors)], 
                                 label=label) for i, label in enumerate(labels)]
        ax.legend(handles=legend_elements[::-1], labels=labels[::-1], 
                  loc='upper left', bbox_to_anchor=(1.02, 1), 
                  title='主题类别', title_fontsize=12,
                  fancybox=True, shadow=True, borderaxespad=0)
        
        if highlight_trending:
            ax.annotate('增长趋势主题 (高亮显示)', 
                        xy=(0.02, 0.98), xycoords='axes fraction',
                        fontsize=10, color='#d62728', fontweight='bold',
                        ha='left', va='top')
        
        plt.tight_layout()
        
        if save_fig:
            fig_path = os.path.join(FIGURES_DIR, fig_filename)
            plt.savefig(fig_path, dpi=self.config.get('dpi', 150), bbox_inches='tight',
                       facecolor='white', edgecolor='none')
            print(f"高级主题河流图已保存到: {fig_path}")
        
        return fig
    
    def plot_topic_alluvial(self, yearly_proportions: pd.DataFrame,
                            topic_names: Dict[int, str] = None,
                            save_fig: bool = True,
                            fig_filename: str = 'topic_alluvial.png') -> plt.Figure:
        fig, ax = plt.subplots(figsize=(16, 12))
        
        years = yearly_proportions['year'].values
        prop_columns = [col for col in yearly_proportions.columns if col.endswith('_prop')]
        
        topic_ids = [int(col.split('_')[1]) for col in prop_columns]
        n_topics = len(topic_ids)
        n_years = len(years)
        
        topic_data = {}
        for tid, col in zip(topic_ids, prop_columns):
            topic_data[tid] = yearly_proportions[col].values
        
        max_height = 1.0
        year_width = 0.3
        gap_between_years = 0.8
        
        for year_idx, year in enumerate(years):
            year_x = year_idx * (year_width + gap_between_years)
            
            bottom = 0
            for i, topic_id in enumerate(topic_ids):
                height = topic_data[topic_id][year_idx]
                color = self.topic_colors[i % len(self.topic_colors)]
                
                rect = plt.Rectangle(
                    (year_x, bottom), year_width, height,
                    facecolor=color, edgecolor='white', linewidth=1, alpha=0.8
                )
                ax.add_patch(rect)
                
                if height > 0.05:
                    ax.text(
                        year_x + year_width / 2,
                        bottom + height / 2,
                        topic_names.get(topic_id, f'T{topic_id}') if topic_names else f'T{topic_id}',
                        ha='center', va='center',
                        fontsize=8, fontweight='bold', color='white'
                    )
                
                bottom += height
            
            ax.text(
                year_x + year_width / 2, -0.05,
                str(year),
                ha='center', va='top', fontsize=11, fontweight='bold'
            )
        
        ax.set_xlim(-0.5, n_years * (year_width + gap_between_years) - 0.5)
        ax.set_ylim(-0.1, max_height)
        ax.set_title('主题年度分布冲积图', fontsize=18, fontweight='bold', pad=20)
        
        ax.spines['top'].set_visible(False)
        ax.spines['right'].set_visible(False)
        ax.spines['left'].set_visible(False)
        ax.spines['bottom'].set_visible(False)
        ax.set_xticks([])
        ax.set_yticks([])
        
        legend_elements = [Patch(facecolor=self.topic_colors[i % len(self.topic_colors)], 
                                 label=topic_names.get(tid, f'主题 {tid}') if topic_names else f'主题 {tid}') 
                          for i, tid in enumerate(topic_ids)]
        ax.legend(handles=legend_elements, loc='upper left', 
                  bbox_to_anchor=(1.02, 1), title='主题',
                  fancybox=True, shadow=True)
        
        plt.tight_layout()
        
        if save_fig:
            fig_path = os.path.join(FIGURES_DIR, fig_filename)
            plt.savefig(fig_path, dpi=self.config.get('dpi', 150), bbox_inches='tight')
            print(f"主题冲积图已保存到: {fig_path}")
        
        return fig
    
    def plot_topic_bump_chart(self, yearly_proportions: pd.DataFrame,
                               topic_names: Dict[int, str] = None,
                               save_fig: bool = True,
                               fig_filename: str = 'topic_bump_chart.png') -> plt.Figure:
        fig, ax = plt.subplots(figsize=(16, 10))
        
        years = yearly_proportions['year'].values
        prop_columns = [col for col in yearly_proportions.columns if col.endswith('_prop')]
        
        topic_ids = [int(col.split('_')[1]) for col in prop_columns]
        
        rankings = {}
        for year_idx, year in enumerate(years):
            year_proportions = {tid: yearly_proportions[col].iloc[year_idx] 
                               for tid, col in zip(topic_ids, prop_columns)}
            sorted_topics = sorted(year_proportions.items(), key=lambda x: x[1], reverse=True)
            for rank, (tid, prop) in enumerate(sorted_topics, 1):
                if tid not in rankings:
                    rankings[tid] = {}
                rankings[tid][year] = rank
        
        for i, topic_id in enumerate(topic_ids):
            topic_rankings = [rankings[topic_id].get(year, len(topic_ids) + 1) for year in years]
            color = self.topic_colors[i % len(self.topic_colors)]
            
            ax.plot(
                years, topic_rankings,
                marker='o', markersize=10,
                linewidth=3, color=color,
                label=topic_names.get(topic_id, f'主题 {topic_id}') if topic_names else f'主题 {topic_id}',
                alpha=0.8
            )
            
            for j, (year, rank) in enumerate(zip(years, topic_rankings)):
                ax.text(
                    year, rank,
                    str(rank),
                    ha='center', va='center',
                    fontsize=8, fontweight='bold',
                    color='white'
                )
        
        ax.invert_yaxis()
        
        ax.set_xlabel('年份', fontsize=14, fontweight='bold', labelpad=15)
        ax.set_ylabel('排名 (1=最高)', fontsize=14, fontweight='bold', labelpad=15)
        ax.set_title('主题排名变化起伏图', fontsize=18, fontweight='bold', pad=20)
        
        ax.set_xticks(years)
        ax.set_xticklabels(years.astype(int), rotation=45, ha='right', fontsize=11)
        ax.set_yticks(range(1, len(topic_ids) + 1))
        ax.set_yticklabels(range(1, len(topic_ids) + 1))
        
        ax.grid(True, alpha=0.3, linestyle='--')
        
        ax.legend(loc='upper left', bbox_to_anchor=(1.02, 1),
                  title='主题', fancybox=True, shadow=True)
        
        plt.tight_layout()
        
        if save_fig:
            fig_path = os.path.join(FIGURES_DIR, fig_filename)
            plt.savefig(fig_path, dpi=self.config.get('dpi', 150), bbox_inches='tight')
            print(f"主题起伏图已保存到: {fig_path}")
        
        return fig
    
    def plot_advanced_cooccurrence_network(self, cooccurrence_df: pd.DataFrame,
                                            topic_names: Dict[int, str] = None,
                                            threshold: float = None,
                                            dynamic_threshold: bool = True,
                                            save_fig: bool = True,
                                            fig_filename: str = 'advanced_cooccurrence_network.png') -> plt.Figure:
        fig, ax = plt.subplots(figsize=(14, 14))
        
        G = nx.Graph()
        
        if dynamic_threshold and threshold is None:
            strengths = cooccurrence_df['cooccurrence_strength'].values
            median_strength = np.median(strengths)
            std_strength = np.std(strengths)
            threshold = median_strength + 0.5 * std_strength
            print(f"动态计算共现阈值: {threshold:.4f} (中位数: {median_strength:.4f}, 标准差: {std_strength:.4f})")
        elif threshold is None:
            threshold = 0.01
        
        filtered_df = cooccurrence_df[cooccurrence_df['cooccurrence_strength'] >= threshold]
        
        if len(filtered_df) == 0:
            print("没有满足阈值的共现关系，无法绘制网络图")
            return fig
        
        for _, row in filtered_df.iterrows():
            topic1 = int(row['topic_1'])
            topic2 = int(row['topic_2'])
            weight = row['cooccurrence_strength']
            count = row.get('cooccurrence_count', 0)
            
            label1 = topic_names.get(topic1, f'主题 {topic1}') if topic_names else f'主题 {topic1}'
            label2 = topic_names.get(topic2, f'主题 {topic2}') if topic_names else f'主题 {topic2}'
            
            G.add_node(label1, topic_id=topic1)
            G.add_node(label2, topic_id=topic2)
            G.add_edge(label1, label2, weight=weight, count=count)
        
        pos = nx.spring_layout(G, k=3, iterations=100, seed=42, weight='weight')
        
        node_sizes = []
        node_colors = []
        node_labels = {}
        
        for i, node in enumerate(G.nodes()):
            degree = G.degree(node, weight='weight')
            node_sizes.append(1500 + degree * 500)
            
            topic_id = G.nodes[node].get('topic_id', 0)
            color_idx = topic_id if topic_id < len(self.topic_colors) else topic_id % len(self.topic_colors)
            node_colors.append(self.topic_colors[color_idx])
            
            node_labels[node] = node
        
        nx.draw_networkx_nodes(
            G, pos,
            node_size=node_sizes,
            node_color=node_colors,
            alpha=0.8,
            ax=ax,
            edgecolors='white',
            linewidths=2
        )
        
        edges = G.edges(data=True)
        edge_weights = [d['weight'] * 15 for (_, _, d) in edges]
        edge_alphas = [min(1.0, d['weight'] * 3 + 0.2) for (_, _, d) in edges]
        edge_colors = [plt.cm.Reds(min(1.0, d['weight'] * 2)) for (_, _, d) in edges]
        
        nx.draw_networkx_edges(
            G, pos,
            width=edge_weights,
            edge_color=edge_colors,
            alpha=edge_alphas,
            ax=ax
        )
        
        nx.draw_networkx_labels(
            G, pos,
            labels=node_labels,
            font_size=10,
            font_weight='bold',
            ax=ax
        )
        
        edge_labels = {(u, v): f"{d['weight']:.3f}\n({int(d.get('count', 0))}次)" 
                       for u, v, d in G.edges(data=True)}
        nx.draw_networkx_edge_labels(
            G, pos,
            edge_labels=edge_labels,
            font_size=8,
            alpha=0.8,
            ax=ax
        )
        
        ax.set_title(f'主题共现网络图谱 (阈值: {threshold:.4f})', fontsize=18, fontweight='bold', pad=20)
        plt.axis('off')
        plt.tight_layout()
        
        if save_fig:
            fig_path = os.path.join(FIGURES_DIR, fig_filename)
            plt.savefig(fig_path, dpi=self.config.get('dpi', 150), bbox_inches='tight')
            print(f"高级主题共现网络图已保存到: {fig_path}")
        
        return fig
    
    def plot_trend_analysis_heatmap(self, yearly_proportions: pd.DataFrame,
                                     topic_names: Dict[int, str] = None,
                                     save_fig: bool = True,
                                     fig_filename: str = 'trend_heatmap.png') -> plt.Figure:
        fig, ax = plt.subplots(figsize=(14, 10))
        
        years = yearly_proportions['year'].values
        prop_columns = [col for col in yearly_proportions.columns if col.endswith('_prop')]
        
        topic_ids = [int(col.split('_')[1]) for col in prop_columns]
        
        heatmap_data = []
        for tid, col in zip(topic_ids, prop_columns):
            heatmap_data.append(yearly_proportions[col].values)
        heatmap_data = np.array(heatmap_data)
        
        topic_labels = [topic_names.get(tid, f'主题 {tid}') if topic_names else f'主题 {tid}' 
                       for tid in topic_ids]
        year_labels = [str(y) for y in years]
        
        im = ax.imshow(heatmap_data, cmap='YlOrRd', aspect='auto', alpha=0.8)
        
        ax.set_xticks(np.arange(len(year_labels)))
        ax.set_yticks(np.arange(len(topic_labels)))
        ax.set_xticklabels(year_labels, rotation=45, ha='right', fontsize=10)
        ax.set_yticklabels(topic_labels, fontsize=10)
        
        for i in range(len(topic_labels)):
            for j in range(len(year_labels)):
                ax.text(
                    j, i, f'{heatmap_data[i, j]*100:.1f}%',
                    ha='center', va='center',
                    fontsize=8,
                    color='white' if heatmap_data[i, j] > 0.3 else 'black'
                )
        
        cbar = plt.colorbar(im, ax=ax, shrink=0.8)
        cbar.set_label('主题占比', fontsize=12)
        cbar.ax.yaxis.set_major_formatter(plt.FuncFormatter(lambda x, p: f'{x*100:.0f}%'))
        
        ax.set_title('主题年度占比热力图', fontsize=18, fontweight='bold', pad=20)
        plt.tight_layout()
        
        if save_fig:
            fig_path = os.path.join(FIGURES_DIR, fig_filename)
            plt.savefig(fig_path, dpi=self.config.get('dpi', 150), bbox_inches='tight')
            print(f"主题趋势热力图已保存到: {fig_path}")
        
        return fig
    
    def plot_mannkendall_trends(self, mk_results: pd.DataFrame,
                                  topic_names: Dict[int, str] = None,
                                  save_fig: bool = True,
                                  fig_filename: str = 'mannkendall_trends.png') -> plt.Figure:
        fig, axes = plt.subplots(2, 2, figsize=(16, 12))
        
        ax1, ax2, ax3, ax4 = axes.flatten()
        
        topics = mk_results['topic_id'].values
        trends = mk_results['trend'].values
        slopes = mk_results['slope'].values
        p_values = mk_results['p_value'].values
        z_scores = mk_results['z_score'].values
        
        trend_colors = {'增长': '#2ca02c', '下降': '#d62728', '稳定': '#1f77b4', '数据不足': '#7f7f7f'}
        colors = [trend_colors.get(t, '#7f7f7f') for t in trends]
        
        ax1.barh(range(len(topics)), slopes, color=colors, alpha=0.8)
        ax1.set_yticks(range(len(topics)))
        ax1.set_yticklabels([topic_names.get(t, f'主题 {t}') if topic_names else f'主题 {t}' for t in topics])
        ax1.set_xlabel('Sen斜率', fontsize=12)
        ax1.set_title('Mann-Kendall趋势检验 - Sen斜率估计', fontsize=14, fontweight='bold')
        ax1.axvline(x=0, color='black', linestyle='--', linewidth=0.5)
        ax1.grid(True, alpha=0.3, linestyle='--', axis='x')
        
        sig_colors = ['#d62728' if p < 0.05 else '#1f77b4' for p in p_values]
        ax2.barh(range(len(topics)), -np.log10(p_values), color=sig_colors, alpha=0.8)
        ax2.set_yticks(range(len(topics)))
        ax2.set_yticklabels([topic_names.get(t, f'主题 {t}') if topic_names else f'主题 {t}' for t in topics])
        ax2.set_xlabel('-log10(p值)', fontsize=12)
        ax2.set_title('Mann-Kendall趋势检验 - 显著性水平', fontsize=14, fontweight='bold')
        ax2.axvline(x=-np.log10(0.05), color='red', linestyle='--', linewidth=1, label='p=0.05')
        ax2.legend()
        ax2.grid(True, alpha=0.3, linestyle='--', axis='x')
        
        ax3.scatter(z_scores, slopes, s=100, c=colors, alpha=0.8, edgecolors='black', linewidths=1)
        ax3.set_xlabel('Z统计量', fontsize=12)
        ax3.set_ylabel('Sen斜率', fontsize=12)
        ax3.set_title('Z统计量 vs Sen斜率', fontsize=14, fontweight='bold')
        ax3.axvline(x=0, color='black', linestyle='--', linewidth=0.5)
        ax3.axhline(y=0, color='black', linestyle='--', linewidth=0.5)
        ax3.grid(True, alpha=0.3, linestyle='--')
        
        trend_counts = mk_results['trend'].value_counts()
        pie_colors = [trend_colors.get(t, '#7f7f7f') for t in trend_counts.index]
        wedges, texts, autotexts = ax4.pie(
            trend_counts.values,
            labels=trend_counts.index,
            colors=pie_colors,
            autopct='%1.1f%%',
            startangle=90,
            explode=[0.05] * len(trend_counts)
        )
        ax4.set_title('主题趋势分布', fontsize=14, fontweight='bold')
        
        plt.suptitle('Mann-Kendall趋势检验分析结果', fontsize=18, fontweight='bold', y=1.02)
        plt.tight_layout()
        
        if save_fig:
            fig_path = os.path.join(FIGURES_DIR, fig_filename)
            plt.savefig(fig_path, dpi=self.config.get('dpi', 150), bbox_inches='tight')
            print(f"Mann-Kendall趋势图已保存到: {fig_path}")
        
        return fig
    
    def generate_advanced_visualization_report(self,
                                                yearly_proportions: pd.DataFrame = None,
                                                cooccurrence_df: pd.DataFrame = None,
                                                emerging_keywords_df: pd.DataFrame = None,
                                                topic_trends_df: pd.DataFrame = None,
                                                mk_results_df: pd.DataFrame = None,
                                                topic_names: Dict[int, str] = None,
                                                save_figures: bool = True) -> Dict[str, plt.Figure]:
        figures = {}
        
        if yearly_proportions is not None:
            print("\n生成高级主题河流图...")
            fig = self.plot_advanced_topic_river(yearly_proportions, topic_names, save_fig=save_figures)
            figures['advanced_topic_river'] = fig
            
            print("\n生成主题冲积图...")
            fig = self.plot_topic_alluvial(yearly_proportions, topic_names, save_fig=save_figures)
            figures['topic_alluvial'] = fig
            
            print("\n生成主题起伏图...")
            fig = self.plot_topic_bump_chart(yearly_proportions, topic_names, save_fig=save_figures)
            figures['topic_bump_chart'] = fig
            
            print("\n生成主题趋势热力图...")
            fig = self.plot_trend_analysis_heatmap(yearly_proportions, topic_names, save_fig=save_figures)
            figures['trend_heatmap'] = fig
        
        if cooccurrence_df is not None:
            print("\n生成高级主题共现网络图...")
            fig = self.plot_advanced_cooccurrence_network(cooccurrence_df, topic_names, save_fig=save_figures)
            figures['advanced_cooccurrence_network'] = fig
        
        if mk_results_df is not None:
            print("\n生成Mann-Kendall趋势分析图...")
            fig = self.plot_mannkendall_trends(mk_results_df, topic_names, save_fig=save_figures)
            figures['mannkendall_trends'] = fig
        
        print(f"\n共生成 {len(figures)} 个高级可视化图表")
        
        return figures


class Visualizer(AdvancedVisualizer):
    def __init__(self, config: Dict = None):
        super().__init__(config)
    
    def plot_topic_river(self, yearly_proportions: pd.DataFrame,
                          topic_names: Dict[int, str] = None,
                          save_fig: bool = True,
                          fig_filename: str = 'topic_river.png') -> plt.Figure:
        return self.plot_advanced_topic_river(yearly_proportions, topic_names, 
                                                save_fig=save_fig, fig_filename=fig_filename)
    
    def plot_topic_cooccurrence_network(self, cooccurrence_df: pd.DataFrame,
                                          topic_names: Dict[int, str] = None,
                                          threshold: float = None,
                                          save_fig: bool = True,
                                          fig_filename: str = 'topic_cooccurrence_network.png') -> plt.Figure:
        return self.plot_advanced_cooccurrence_network(cooccurrence_df, topic_names, 
                                                        threshold, dynamic_threshold=True,
                                                        save_fig=save_fig, fig_filename=fig_filename)
    
    def plot_emerging_keywords_barh(self, emerging_keywords_df: pd.DataFrame,
                                     top_n: int = 20,
                                     save_fig: bool = True,
                                     fig_filename: str = 'emerging_keywords.png') -> plt.Figure:
        fig, ax = plt.subplots(figsize=(14, 10))
        
        df = emerging_keywords_df.head(top_n).copy()
        df = df.sort_values(by='emerging_score', ascending=True)
        
        keywords = df['keyword'].values
        scores = df['emerging_score'].values
        
        trend_info = df.get('trend', [''] * len(df))
        p_values = df.get('p_value', [1.0] * len(df))
        
        colors = []
        for i, (trend, p) in enumerate(zip(trend_info, p_values)):
            if p < 0.05:
                if trend == '增长' or trend == 'increasing':
                    colors.append('#d62728')
                elif trend == '下降' or trend == 'decreasing':
                    colors.append('#2ca02c')
                else:
                    colors.append('#1f77b4')
            else:
                colors.append('#7f7f7f')
        
        bars = ax.barh(keywords, scores, color=colors, alpha=0.8, height=0.7, edgecolor='white', linewidth=0.5)
        
        for i, (bar, trend, p) in enumerate(zip(bars, trend_info, p_values)):
            width = bar.get_width()
            sig_text = '**' if p < 0.01 else '*' if p < 0.05 else ''
            
            ax.text(
                width + 0.01,
                bar.get_y() + bar.get_height() / 2,
                f'{trend} {sig_text}',
                va='center',
                fontsize=9,
                fontweight='bold'
            )
        
        ax.set_xlabel('突现得分', fontsize=13, fontweight='bold')
        ax.set_ylabel('关键词', fontsize=13, fontweight='bold')
        ax.set_title(f'Top {top_n} 突现关键词分析 (Mann-Kendall检验)', fontsize=16, fontweight='bold')
        
        ax.spines['top'].set_visible(False)
        ax.spines['right'].set_visible(False)
        
        ax.axvline(x=0, color='black', linestyle='--', linewidth=0.5, alpha=0.5)
        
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
            
            x_smooth, y_smooth = self._smooth_curve(np.array(years), np.array(counts), smooth_factor=0.3)
            
            ax.plot(
                x_smooth, y_smooth,
                linewidth=3,
                color=color,
                alpha=0.8,
                label=keyword
            )
            
            ax.scatter(
                years, counts,
                s=100,
                color=color,
                alpha=0.9,
                edgecolors='white',
                linewidths=1.5,
                zorder=5
            )
            
            for j, (year, count) in enumerate(zip(years, counts)):
                if count > 0:
                    ax.text(
                        year, count + max(counts) * 0.02,
                        str(count),
                        ha='center',
                        va='bottom',
                        fontsize=9,
                        fontweight='bold',
                        color=color
                    )
        
        ax.set_xlabel('年份', fontsize=13, fontweight='bold')
        ax.set_ylabel('出现频次', fontsize=13, fontweight='bold')
        ax.set_title('突现关键词年度分布趋势', fontsize=16, fontweight='bold')
        
        ax.set_xticks(years)
        ax.set_xticklabels(years, rotation=45, ha='right', fontsize=11)
        
        ax.legend(loc='upper left', bbox_to_anchor=(1.02, 1), 
                  title='关键词', fancybox=True, shadow=True)
        
        ax.grid(True, alpha=0.3, linestyle='--')
        ax.spines['top'].set_visible(False)
        ax.spines['right'].set_visible(False)
        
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
                linewidth=2.5,
                markersize=7,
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
                linewidth=2.5,
                color=color,
                alpha=0.7,
                label=f'{label} (斜率: {z[0]:.4f})'
            )
        
        ax1.set_xlabel('年份', fontsize=13, fontweight='bold')
        ax1.set_ylabel('主题占比', fontsize=13, fontweight='bold')
        ax1.set_title('各主题年度占比变化', fontsize=15, fontweight='bold')
        ax1.set_xticks(years)
        ax1.set_xticklabels(years, rotation=45, ha='right', fontsize=11)
        ax1.yaxis.set_major_formatter(plt.FuncFormatter(lambda x, p: f'{x*100:.0f}%'))
        ax1.legend(loc='upper left', bbox_to_anchor=(1.02, 1))
        ax1.grid(True, alpha=0.3, linestyle='--')
        ax1.spines['top'].set_visible(False)
        ax1.spines['right'].set_visible(False)
        
        ax2.set_xlabel('年份', fontsize=13, fontweight='bold')
        ax2.set_ylabel('趋势线', fontsize=13, fontweight='bold')
        ax2.set_title('各主题变化趋势线 (线性回归)', fontsize=15, fontweight='bold')
        ax2.set_xticks(years)
        ax2.set_xticklabels(years, rotation=45, ha='right', fontsize=11)
        ax2.legend(loc='upper left', bbox_to_anchor=(1.02, 1))
        ax2.grid(True, alpha=0.3, linestyle='--')
        ax2.spines['top'].set_visible(False)
        ax2.spines['right'].set_visible(False)
        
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
        
        ax.stackplot(years, data, labels=labels, colors=colors, alpha=0.8, edgecolor='white', linewidth=0.5)
        
        ax.set_xlabel('年份', fontsize=13, fontweight='bold')
        ax.set_ylabel('主题占比', fontsize=13, fontweight='bold')
        ax.set_title('主题占比堆积面积图', fontsize=16, fontweight='bold')
        ax.set_xlim(years.min(), years.max())
        ax.set_ylim(0, 1)
        
        ax.set_xticks(years)
        ax.set_xticklabels(years.astype(int), rotation=45, ha='right', fontsize=11)
        
        ax.yaxis.set_major_formatter(plt.FuncFormatter(lambda x, p: f'{x*100:.0f}%'))
        
        handles, labels = ax.get_legend_handles_labels()
        ax.legend(handles[::-1], labels[::-1], loc='upper left', bbox_to_anchor=(1.02, 1))
        
        ax.grid(True, alpha=0.3, linestyle='--')
        ax.spines['top'].set_visible(False)
        ax.spines['right'].set_visible(False)
        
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
                                      mk_results_df: pd.DataFrame = None,
                                      topic_names: Dict[int, str] = None,
                                      save_figures: bool = True) -> Dict[str, plt.Figure]:
        figures = {}
        
        if yearly_proportions is not None:
            print("\n生成主题河流图...")
            fig = self.plot_topic_river(yearly_proportions, topic_names, save_fig=save_figures)
            figures['topic_river'] = fig
            
            print("\n生成主题冲积图...")
            fig = self.plot_topic_alluvial(yearly_proportions, topic_names, save_fig=save_figures)
            figures['topic_alluvial'] = fig
            
            print("\n生成主题起伏图...")
            fig = self.plot_topic_bump_chart(yearly_proportions, topic_names, save_fig=save_figures)
            figures['topic_bump_chart'] = fig
            
            print("\n生成主题趋势线图...")
            fig = self.plot_topic_trend_lines(yearly_proportions, topic_names, save_fig=save_figures)
            figures['topic_trend_lines'] = fig
            
            print("\n生成堆积面积图...")
            fig = self.plot_stacked_area(yearly_proportions, topic_names, save_fig=save_figures)
            figures['stacked_area'] = fig
            
            print("\n生成主题趋势热力图...")
            fig = self.plot_trend_analysis_heatmap(yearly_proportions, topic_names, save_fig=save_figures)
            figures['trend_heatmap'] = fig
        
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
        
        if mk_results_df is not None:
            print("\n生成Mann-Kendall趋势分析图...")
            fig = self.plot_mannkendall_trends(mk_results_df, topic_names, save_fig=save_figures)
            figures['mannkendall_trends'] = fig
        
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
    
    mk_results_path = os.path.join(REPORTS_DIR, 'mannkendall_results.csv')
    if os.path.exists(mk_results_path):
        data['mk_results'] = pd.read_csv(mk_results_path, encoding='utf-8-sig')
    
    return data


def main():
    print("=" * 60)
    print("高级可视化模块测试")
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
        topic_trends_df=data.get('topic_trends'),
        mk_results_df=data.get('mk_results')
    )
    
    plt.show()
    
    return figures


if __name__ == '__main__':
    main()
