import pandas as pd
import numpy as np
import jieba
import re
import os
from typing import List, Dict, Tuple, Optional
from collections import Counter

from config import (
    RAW_DATA_DIR, 
    PROCESSED_DATA_DIR, 
    TOKENIZATION_CONFIG
)


class ChineseStopwords:
    def __init__(self):
        self.stopwords = set()
        self._load_default_stopwords()
    
    def _load_default_stopwords(self):
        default_stopwords = {
            '的', '了', '和', '是', '就', '都', '而', '及', '与', '着',
            '或', '一个', '没有', '我们', '你们', '他们', '它们', '这', '那',
            '有', '在', '不', '人', '都', '一', '上', '也', '很', '到',
            '说', '要', '去', '你', '会', '着', '没有', '看', '好', '自己',
            '这', '那', '他', '她', '它', '们', '这个', '那个', '什么',
            '怎么', '为什么', '哪', '谁', '多少', '几', '啊', '吧', '呢',
            '吗', '呀', '哦', '嗯', '哈', '哎', '唉', '喂', '嗯', '嗨',
            '之', '其', '或', '亦', '方', '于', '即', '皆', '因', '仍',
            '故', '尚', '呢', '了', '的', '着', '一', '不', '乃', '呀',
            '吗', '咧', '吧', '否', '未', '别', '能够', '会', '可以',
            '应该', '必须', '一定', '可能', '也许', '大概', '大约',
            '本', '该', '每', '各', '某', '另', '其他', '其余', '其它',
            '把', '让', '被', '叫', '给', '向', '往', '朝', '对', '跟',
            '和', '与', '或', '及', '以及', '还有', '而且', '并且',
            '但是', '然而', '不过', '只是', '可是', '虽然', '尽管',
            '如果', '假设', '要是', '倘若', '即使', '就算', '只要',
            '除非', '只有', '无论', '不管', '不论', '因为', '由于',
            '所以', '因此', '因而', '于是', '从而', '进而', '此外',
            '另外', '再者', '况且', '何况', '反而', '反倒', '其实',
            '实际上', '事实上', '当然', '自然', '显然', '果然',
            '居然', '竟然', '突然', '忽然', '立刻', '马上', '逐渐',
            '渐渐', '慢慢', '往往', '常常', '时常', '经常', '偶尔',
            '有时', '一向', '向来', '从来', '始终', '一直', '已经',
            '曾经', '正在', '将要', '就要', '快要', '曾经', '刚',
            '才', '便', '就', '已', '曾', '正', '在', '将', '要',
            '会', '能', '可以', '愿意', '敢', '要', '想', '希望',
            '应该', '必须', '得', '需要', '应', '该', '须', '必',
            '等', '等等', '之类', '等等', '什么的', '之类的',
            '以', '为', '是', '在', '有', '来', '他', '它', '我',
            '我们', '你', '你们', '她', '它们', '人们', '这个', '那个',
            '这些', '那些', '这样', '那样', '怎么', '什么', '为什么',
            '哪', '哪里', '谁', '多少', '几', '啊', '吧', '呢', '吗',
            '呀', '哦', '嗯', '哈', '哎', '唉', '喂', '嗯', '嗨',
            '研究', '本项目', '项目', '通过', '方法', '系统', '实现',
            '目标', '技术', '应用', '问题', '关键', '理论', '实验',
            '基于', '针对', '进行', '开展', '提出', '构建', '建立',
            '提高', '优化', '改善', '增强', '提升', '促进', '推动',
            '发展', '研究', '探索', '分析', '探讨', '考察', '观察',
            '测试', '验证', '评估', '评价', '预测', '模拟', '计算',
            '设计', '开发', '研制', '制备', '合成', '表征', '检测',
            '分析', '研究', '的', '了', '和', '是', '就', '都', '而',
            '及', '与', '着', '或', '一个', '没有', '我们', '你们',
            '他们', '它们', '这', '那', '有', '在', '不', '人', '都',
            '一', '上', '也', '很', '到', '说', '要', '去', '你', '会',
            '着', '没有', '看', '好', '自己', '这', '那', '他', '她',
            '它', '们', '这个', '那个', '什么', '怎么', '为什么', '哪',
            '谁', '多少', '几', '啊', '吧', '呢', '吗', '呀', '哦', '嗯',
            '哈', '哎', '唉', '喂', '嗯', '嗨'
        }
        self.stopwords.update(default_stopwords)
    
    def add_stopwords(self, words: List[str]):
        self.stopwords.update(words)
    
    def remove_stopwords(self, words: List[str]):
        return [word for word in words if word not in self.stopwords]
    
    def is_stopword(self, word: str) -> bool:
        return word in self.stopwords


class TextPreprocessor:
    def __init__(self, config: Dict = None):
        self.config = config or TOKENIZATION_CONFIG
        self.stopwords = ChineseStopwords()
        self._initialize_jieba()
    
    def _initialize_jieba(self):
        jieba.enable_paddle()
        jieba.load_userdict(self._get_user_dict())
    
    def _get_user_dict(self) -> List[str]:
        user_dict = [
            '人工智能', '机器学习', '深度学习', '神经网络', '卷积神经网络',
            '递归神经网络', '强化学习', '迁移学习', '联邦学习', '元学习',
            '计算机视觉', '自然语言处理', '语音识别', '知识图谱', '大数据',
            '云计算', '边缘计算', '量子计算', '区块链', '物联网',
            '医疗影像', '辅助诊断', '精准医疗', '药物发现', '健康管理',
            '碳中和', '碳达峰', '绿色能源', '可再生能源', '储能材料',
            '锂离子电池', '燃料电池', '光伏材料', '二氧化碳捕集', '碳封存',
            '量子比特', '量子纠缠', '量子通信', '量子模拟', '量子纠错',
            '合成生物学', '基因编辑', 'CRISPR', '代谢工程', '生物合成',
            '新能源汽车', '电动汽车', '动力电池', '自动驾驶', '智能网联',
            '中医药', '针灸', '中药复方', '中医诊断', '方剂研究',
            '代数几何', '数论', '拓扑学', '微分几何', '泛函分析',
            '转基因', '分子育种', '作物遗传改良', '抗逆育种', '基因功能'
        ]
        return user_dict
    
    def clean_text(self, text: str) -> str:
        if not isinstance(text, str):
            return ''
        
        text = re.sub(r'[^\u4e00-\u9fa5a-zA-Z0-9\s]', ' ', text)
        
        text = re.sub(r'\s+', ' ', text)
        
        text = text.strip()
        
        return text
    
    def tokenize(self, text: str, use_paddle: bool = True) -> List[str]:
        if not text or not isinstance(text, str):
            return []
        
        if use_paddle:
            tokens = jieba.cut(text, use_paddle=True)
        else:
            tokens = jieba.cut(text)
        
        tokens = list(tokens)
        
        min_len = self.config.get('min_word_length', 2)
        max_len = self.config.get('max_word_length', 10)
        tokens = [token for token in tokens if min_len <= len(token) <= max_len]
        
        if self.config.get('remove_numbers', True):
            tokens = [token for token in tokens if not token.isdigit()]
        
        if self.config.get('remove_stopwords', True):
            tokens = self.stopwords.remove_stopwords(tokens)
        
        return tokens
    
    def preprocess_text(self, text: str) -> List[str]:
        cleaned_text = self.clean_text(text)
        tokens = self.tokenize(cleaned_text)
        return tokens
    
    def preprocess_dataframe(self, df: pd.DataFrame, 
                              text_columns: List[str] = None,
                              save_processed: bool = True,
                              output_filename: str = 'processed_projects.csv') -> pd.DataFrame:
        if text_columns is None:
            text_columns = ['title', 'abstract']
        
        processed_df = df.copy()
        
        for col in text_columns:
            if col in processed_df.columns:
                processed_df[f'{col}_tokens'] = processed_df[col].apply(self.preprocess_text)
        
        processed_df['combined_tokens'] = processed_df.apply(
            lambda row: row.get('title_tokens', []) + row.get('abstract_tokens', []),
            axis=1
        )
        
        if save_processed:
            output_path = os.path.join(PROCESSED_DATA_DIR, output_filename)
            processed_df.to_csv(output_path, index=False, encoding='utf-8-sig')
            print(f"预处理后的数据已保存到: {output_path}")
        
        return processed_df
    
    def get_word_frequency(self, tokens_list: List[List[str]], 
                           top_n: int = 100) -> pd.DataFrame:
        all_tokens = []
        for tokens in tokens_list:
            all_tokens.extend(tokens)
        
        word_counts = Counter(all_tokens)
        word_freq = pd.DataFrame(
            list(word_counts.items()),
            columns=['word', 'frequency']
        ).sort_values(by='frequency', ascending=False)
        
        if top_n:
            word_freq = word_freq.head(top_n)
        
        return word_freq


def load_raw_data(filename: str = 'nsfc_projects.csv') -> pd.DataFrame:
    filepath = os.path.join(RAW_DATA_DIR, filename)
    if not os.path.exists(filepath):
        raise FileNotFoundError(f"原始数据文件不存在: {filepath}")
    
    df = pd.read_csv(filepath, encoding='utf-8-sig')
    print(f"成功加载原始数据: {len(df)} 条记录")
    return df


def main():
    print("=" * 60)
    print("数据预处理模块测试")
    print("=" * 60)
    
    try:
        df = load_raw_data()
        print(f"\n数据列名: {list(df.columns)}")
        print(f"数据示例:\n{df[['title', 'abstract', 'year', 'topic_category']].head()}")
        
        preprocessor = TextPreprocessor()
        
        sample_text = df['title'].iloc[0] + " " + df['abstract'].iloc[0]
        print(f"\n原始文本:\n{sample_text}")
        
        cleaned_text = preprocessor.clean_text(sample_text)
        print(f"\n清洗后文本:\n{cleaned_text}")
        
        tokens = preprocessor.tokenize(cleaned_text)
        print(f"\n分词结果:\n{tokens}")
        
        processed_df = preprocessor.preprocess_dataframe(df)
        print(f"\n预处理后数据列名: {list(processed_df.columns)}")
        print(f"预处理后数据示例:\n{processed_df[['title_tokens', 'abstract_tokens', 'combined_tokens']].head()}")
        
        word_freq = preprocessor.get_word_frequency(processed_df['combined_tokens'])
        print(f"\n词频统计 (Top 20):\n{word_freq.head(20)}")
        
        return processed_df
        
    except FileNotFoundError as e:
        print(f"错误: {e}")
        print("请先生成模拟数据，运行 src/data_generation.py")
        return None


if __name__ == '__main__':
    main()
