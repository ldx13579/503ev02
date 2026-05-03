import pandas as pd
import numpy as np
import os
import pickle
from typing import List, Dict, Tuple, Optional
from collections import defaultdict

import gensim
from gensim import corpora, models
from gensim.models import CoherenceModel
from gensim.models.ldamodel import LdaModel
from gensim.corpora.dictionary import Dictionary

from config import (
    PROCESSED_DATA_DIR, 
    MODEL_DIR,
    TOPICS_CONFIG
)


class LDAModelTrainer:
    def __init__(self, config: Dict = None):
        self.config = config or TOPICS_CONFIG
        self.dictionary = None
        self.corpus = None
        self.lda_model = None
        self.tfidf_model = None
        self.coherence_scores = {}
    
    def prepare_corpus(self, tokens_list: List[List[str]], 
                       use_tfidf: bool = False,
                       save_dictionary: bool = True,
                       dictionary_filename: str = 'dictionary.pkl') -> Tuple[Dictionary, List]:
        self.dictionary = corpora.Dictionary(tokens_list)
        
        self.dictionary.filter_extremes(no_below=5, no_above=0.5, keep_n=100000)
        
        self.corpus = [self.dictionary.doc2bow(tokens) for tokens in tokens_list]
        
        if use_tfidf:
            self.tfidf_model = models.TfidfModel(self.corpus)
            self.corpus = self.tfidf_model[self.corpus]
        
        if save_dictionary and self.dictionary:
            dict_path = os.path.join(MODEL_DIR, dictionary_filename)
            self.dictionary.save(dict_path)
            print(f"词典已保存到: {dict_path}")
        
        return self.dictionary, self.corpus
    
    def train_lda_model(self, 
                        num_topics: int = None,
                        passes: int = None,
                        iterations: int = None,
                        random_state: int = None,
                        alpha: str = 'auto',
                        eta: str = 'auto',
                        update_every: int = 1,
                        chunksize: int = 100) -> LdaModel:
        if num_topics is None:
            num_topics = self.config.get('num_topics', 10)
        if passes is None:
            passes = self.config.get('passes', 15)
        if iterations is None:
            iterations = self.config.get('iterations', 200)
        if random_state is None:
            random_state = self.config.get('random_state', 42)
        
        if self.corpus is None or self.dictionary is None:
            raise ValueError("请先调用 prepare_corpus 方法准备语料库")
        
        print(f"开始训练 LDA 模型，主题数: {num_topics}, 迭代次数: {passes}")
        
        self.lda_model = LdaModel(
            corpus=self.corpus,
            id2word=self.dictionary,
            num_topics=num_topics,
            random_state=random_state,
            update_every=update_every,
            chunksize=chunksize,
            passes=passes,
            alpha=alpha,
            eta=eta,
            iterations=iterations,
            per_word_topics=True
        )
        
        print("LDA 模型训练完成")
        return self.lda_model
    
    def compute_coherence_score(self, tokens_list: List[List[str]], 
                                coherence: str = 'c_v') -> float:
        if self.lda_model is None:
            raise ValueError("请先训练 LDA 模型")
        
        coherence_model = CoherenceModel(
            model=self.lda_model,
            texts=tokens_list,
            dictionary=self.dictionary,
            coherence=coherence
        )
        
        coherence_score = coherence_model.get_coherence()
        self.coherence_scores[coherence] = coherence_score
        
        print(f"主题一致性得分 ({coherence}): {coherence_score:.4f}")
        return coherence_score
    
    def find_optimal_topics(self, tokens_list: List[List[str]],
                           start: int = 2,
                           limit: int = 20,
                           step: int = 2,
                           coherence: str = 'c_v') -> Tuple[int, Dict[int, float]]:
        print(f"正在搜索最佳主题数，范围: {start} 到 {limit}，步长: {step}")
        
        coherence_values = {}
        models_dict = {}
        
        for num_topics in range(start, limit, step):
            print(f"\n训练 {num_topics} 个主题的模型...")
            
            model = LdaModel(
                corpus=self.corpus,
                id2word=self.dictionary,
                num_topics=num_topics,
                random_state=self.config.get('random_state', 42),
                passes=self.config.get('passes', 10),
                alpha='auto',
                eta='auto'
            )
            
            coherence_model = CoherenceModel(
                model=model,
                texts=tokens_list,
                dictionary=self.dictionary,
                coherence=coherence
            )
            
            coherence_score = coherence_model.get_coherence()
            coherence_values[num_topics] = coherence_score
            models_dict[num_topics] = model
            
            print(f"主题数 {num_topics}: 一致性得分 = {coherence_score:.4f}")
        
        optimal_num_topics = max(coherence_values, key=coherence_values.get)
        print(f"\n最佳主题数: {optimal_num_topics}，一致性得分: {coherence_values[optimal_num_topics]:.4f}")
        
        self.lda_model = models_dict[optimal_num_topics]
        self.coherence_scores = coherence_values
        
        return optimal_num_topics, coherence_values
    
    def get_document_topics(self, document_bow: List, 
                           minimum_probability: float = 0.0) -> List[Tuple[int, float]]:
        if self.lda_model is None:
            raise ValueError("请先训练 LDA 模型")
        
        return self.lda_model.get_document_topics(
            document_bow,
            minimum_probability=minimum_probability
        )
    
    def get_all_documents_topics(self, 
                                 minimum_probability: float = 0.0) -> List[List[Tuple[int, float]]]:
        if self.lda_model is None or self.corpus is None:
            raise ValueError("请先准备语料库并训练 LDA 模型")
        
        return [self.get_document_topics(doc, minimum_probability) for doc in self.corpus]
    
    def get_topic_keywords(self, topic_id: int, num_words: int = 10) -> List[Tuple[str, float]]:
        if self.lda_model is None:
            raise ValueError("请先训练 LDA 模型")
        
        return self.lda_model.show_topic(topic_id, topn=num_words)
    
    def get_all_topics_keywords(self, num_words: int = 10) -> Dict[int, List[Tuple[str, float]]]:
        if self.lda_model is None:
            raise ValueError("请先训练 LDA 模型")
        
        topics = {}
        for topic_id in range(self.lda_model.num_topics):
            topics[topic_id] = self.get_topic_keywords(topic_id, num_words)
        
        return topics
    
    def get_dominant_topic(self, doc_topics: List[Tuple[int, float]]) -> Tuple[int, float]:
        if not doc_topics:
            return -1, 0.0
        
        dominant_topic = max(doc_topics, key=lambda x: x[1])
        return dominant_topic
    
    def add_topic_info_to_dataframe(self, df: pd.DataFrame, 
                                    tokens_column: str = 'combined_tokens',
                                    save_result: bool = True,
                                    output_filename: str = 'projects_with_topics.csv') -> pd.DataFrame:
        if self.lda_model is None:
            raise ValueError("请先训练 LDA 模型")
        
        result_df = df.copy()
        
        doc_topics_list = self.get_all_documents_topics()
        
        dominant_topics = []
        dominant_probabilities = []
        all_topic_probs = []
        
        for doc_topics in doc_topics_list:
            if doc_topics:
                dominant_topic, dominant_prob = self.get_dominant_topic(doc_topics)
                dominant_topics.append(dominant_topic)
                dominant_probabilities.append(dominant_prob)
                
                topic_prob_dict = {topic_id: prob for topic_id, prob in doc_topics}
                all_topic_probs.append(topic_prob_dict)
            else:
                dominant_topics.append(-1)
                dominant_probabilities.append(0.0)
                all_topic_probs.append({})
        
        result_df['dominant_topic'] = dominant_topics
        result_df['dominant_topic_prob'] = dominant_probabilities
        result_df['topic_probabilities'] = all_topic_probs
        
        for topic_id in range(self.lda_model.num_topics):
            result_df[f'topic_{topic_id}_prob'] = result_df['topic_probabilities'].apply(
                lambda x: x.get(topic_id, 0.0)
            )
        
        if save_result:
            output_path = os.path.join(PROCESSED_DATA_DIR, output_filename)
            result_df.to_csv(output_path, index=False, encoding='utf-8-sig')
            print(f"带有主题信息的数据已保存到: {output_path}")
        
        return result_df
    
    def save_model(self, model_filename: str = 'lda_model.pkl',
                  dictionary_filename: str = 'dictionary.pkl',
                  corpus_filename: str = 'corpus.pkl'):
        if self.lda_model is None:
            raise ValueError("没有可保存的 LDA 模型")
        
        model_path = os.path.join(MODEL_DIR, model_filename)
        self.lda_model.save(model_path)
        print(f"LDA 模型已保存到: {model_path}")
        
        if self.dictionary:
            dict_path = os.path.join(MODEL_DIR, dictionary_filename)
            self.dictionary.save(dict_path)
            print(f"词典已保存到: {dict_path}")
        
        if self.corpus:
            corpus_path = os.path.join(MODEL_DIR, corpus_filename)
            corpora.MmCorpus.serialize(corpus_path, self.corpus)
            print(f"语料库已保存到: {corpus_path}")
    
    def load_model(self, model_filename: str = 'lda_model.pkl',
                  dictionary_filename: str = 'dictionary.pkl',
                  corpus_filename: str = 'corpus.pkl'):
        model_path = os.path.join(MODEL_DIR, model_filename)
        if os.path.exists(model_path):
            self.lda_model = LdaModel.load(model_path)
            print(f"LDA 模型已从 {model_path} 加载")
        else:
            raise FileNotFoundError(f"模型文件不存在: {model_path}")
        
        dict_path = os.path.join(MODEL_DIR, dictionary_filename)
        if os.path.exists(dict_path):
            self.dictionary = Dictionary.load(dict_path)
            print(f"词典已从 {dict_path} 加载")
        
        corpus_path = os.path.join(MODEL_DIR, corpus_filename)
        if os.path.exists(corpus_path):
            self.corpus = corpora.MmCorpus(corpus_path)
            print(f"语料库已从 {corpus_path} 加载")


def load_processed_data(filename: str = 'processed_projects.csv') -> pd.DataFrame:
    filepath = os.path.join(PROCESSED_DATA_DIR, filename)
    if not os.path.exists(filepath):
        raise FileNotFoundError(f"预处理数据文件不存在: {filepath}")
    
    df = pd.read_csv(filepath, encoding='utf-8-sig')
    
    import ast
    for col in ['title_tokens', 'abstract_tokens', 'combined_tokens']:
        if col in df.columns:
            df[col] = df[col].apply(lambda x: ast.literal_eval(x) if isinstance(x, str) else x)
    
    print(f"成功加载预处理数据: {len(df)} 条记录")
    return df


def main():
    print("=" * 60)
    print("LDA 主题模型训练模块测试")
    print("=" * 60)
    
    try:
        df = load_processed_data()
        print(f"\n数据列名: {list(df.columns)}")
        
        tokens_list = df['combined_tokens'].tolist()
        
        trainer = LDAModelTrainer()
        
        print("\n准备语料库...")
        dictionary, corpus = trainer.prepare_corpus(tokens_list)
        print(f"词典大小: {len(dictionary)}")
        print(f"语料库文档数: {len(corpus)}")
        
        print("\n训练 LDA 模型...")
        lda_model = trainer.train_lda_model(num_topics=10)
        
        print("\n计算主题一致性...")
        coherence_score = trainer.compute_coherence_score(tokens_list)
        
        print("\n各主题关键词 (Top 10):")
        topics_keywords = trainer.get_all_topics_keywords(num_words=10)
        for topic_id, keywords in topics_keywords.items():
            keywords_str = ', '.join([f"{word} ({prob:.3f})" for word, prob in keywords])
            print(f"\n主题 {topic_id}: {keywords_str}")
        
        print("\n为文档分配主题...")
        result_df = trainer.add_topic_info_to_dataframe(df)
        print(f"\n主题分布统计:")
        print(result_df['dominant_topic'].value_counts().sort_index())
        
        print("\n保存模型...")
        trainer.save_model()
        
        return result_df
        
    except FileNotFoundError as e:
        print(f"错误: {e}")
        print("请先运行数据预处理模块，生成预处理数据")
        return None


if __name__ == '__main__':
    main()
