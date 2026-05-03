import os

# 项目根目录
BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

# 数据目录
DATA_DIR = os.path.join(BASE_DIR, 'data')
RAW_DATA_DIR = os.path.join(DATA_DIR, 'raw')
PROCESSED_DATA_DIR = os.path.join(DATA_DIR, 'processed')
MODEL_DIR = os.path.join(BASE_DIR, 'models')
OUTPUT_DIR = os.path.join(BASE_DIR, 'output')
FIGURES_DIR = os.path.join(OUTPUT_DIR, 'figures')
REPORTS_DIR = os.path.join(OUTPUT_DIR, 'reports')

# 模拟数据配置
SIMULATION_CONFIG = {
    'start_year': 2016,
    'end_year': 2025,
    'total_projects': 5000,
    'random_seed': 42
}

# 主题配置
TOPICS_CONFIG = {
    'num_topics': 10,
    'passes': 15,
    'iterations': 200,
    'random_state': 42
}

# 分词配置
TOKENIZATION_CONFIG = {
    'min_word_length': 2,
    'max_word_length': 10,
    'remove_stopwords': True,
    'remove_punctuation': True,
    'remove_numbers': True
}

# 可视化配置
VISUALIZATION_CONFIG = {
    'figure_size': (14, 8),
    'dpi': 150,
    'font_family': 'SimHei',
    'axes_unicode_minus': False,
    'color_palette': 'tab10'
}

# 确保目录存在
for dir_path in [DATA_DIR, RAW_DATA_DIR, PROCESSED_DATA_DIR, MODEL_DIR, 
                 OUTPUT_DIR, FIGURES_DIR, REPORTS_DIR]:
    if not os.path.exists(dir_path):
        os.makedirs(dir_path)
