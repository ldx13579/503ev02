import pandas as pd
import numpy as np
import random
import os
from datetime import datetime
from typing import List, Dict, Tuple

from config import SIMULATION_CONFIG, RAW_DATA_DIR


class ProjectTemplate:
    def __init__(self):
        self.topic_templates = {
            '人工智能医疗': {
                'keywords': ['人工智能', '机器学习', '深度学习', '神经网络', '医疗影像', 
                           '辅助诊断', '疾病预测', '药物发现', '精准医疗', '医疗大数据',
                           '自然语言处理', '计算机视觉', '智能医疗', 'AI辅助', '医疗AI'],
                'title_patterns': [
                    '基于{tech}的{application}研究',
                    '{tech}在{application}中的应用研究',
                    '面向{application}的{tech}关键技术研究',
                    '{application}中的{tech}方法与应用',
                    '深度学习在{application}中的理论与方法研究'
                ],
                'abstract_patterns': [
                    '本项目针对{problem}问题，研究{tech}在{application}中的关键技术。'
                    '通过{method}方法，构建{system}系统，实现{goal}的目标。'
                    '预期成果将在{field}领域具有重要的理论价值和应用前景。',
                    
                    '随着{tech}技术的快速发展，其在{application}中的应用越来越广泛。'
                    '本项目旨在探索{tech}在{problem}中的新方法，提出{innovation}的创新思路。'
                    '通过构建{framework}框架，提高{metric}，为{field}的发展提供新的技术支撑。',
                    
                    '针对{application}领域中的{challenge}挑战，本项目融合{tech1}与{tech2}技术，'
                    '开展{research_content}研究。重点解决{key_issues}关键问题，'
                    '建立{model}模型，实现{application}的智能化发展。'
                ],
                'trend': 'increasing'
            },
            '碳中和材料': {
                'keywords': ['碳中和', '碳达峰', '绿色能源', '可再生能源', '储能材料', 
                           '锂离子电池', '燃料电池', '光伏材料', '二氧化碳捕集', '碳封存',
                           '环保材料', '节能材料', '新能源', '碳循环', '绿色催化'],
                'title_patterns': [
                    '{material}基{application}材料的设计与性能研究',
                    '面向{goal}的{material}材料合成与表征',
                    '{application}中{material}材料的界面工程研究',
                    '高性能{material}材料的制备及其在{application}中的应用',
                    '{material}材料的改性及其{property}性能调控研究'
                ],
                'abstract_patterns': [
                    '为应对{global_issue}挑战，本项目聚焦{material}材料在{application}中的应用研究。'
                    '通过{synthesis_method}方法制备{structure}结构的{material}材料，'
                    '系统研究其{property}性能，揭示{mechanism}机制，为{goal}提供理论指导和技术支撑。',
                    
                    '随着{demand}需求的不断增长，开发高性能{material}材料成为研究热点。'
                    '本项目采用{approach}方法，设计并合成{novel_material}新型材料，'
                    '通过{characterization}技术表征其结构与性能，建立{relationship}关系，'
                    '实现{target}的目标，推动{field}领域的发展。',
                    
                    '针对{current_problem}问题，本项目提出{innovation}的创新思路，'
                    '研究{material}材料的{property}性能优化方法。通过{modification}改性技术，'
                    '调控{structure}结构，提高{performance}，为{application}领域提供高性能材料。'
                ],
                'trend': 'increasing'
            },
            '量子计算与信息': {
                'keywords': ['量子计算', '量子算法', '量子信息', '量子比特', '量子纠缠',
                           '量子通信', '量子模拟', '量子纠错', '量子力学', '量子芯片',
                           '量子密码', '量子传感', '量子光学', '超导量子', '量子调控'],
                'title_patterns': [
                    '{aspect}量子{application}的理论与实验研究',
                    '量子{algorithm}算法在{problem}中的应用研究',
                    '面向{application}的量子{system}系统构建与优化',
                    '量子{property}性质的调控及其在{application}中的应用',
                    '基于{platform}平台的量子{technology}技术研究'
                ],
                'abstract_patterns': [
                    '量子计算作为下一代计算技术，具有超越经典计算的潜力。'
                    '本项目研究{aspect}量子{application}的关键问题，'
                    '通过{method}方法，实现{goal}的目标，为量子计算的实用化奠定基础。',
                    
                    '随着量子信息技术的发展，{challenge}成为亟需解决的关键问题。'
                    '本项目提出{approach}的创新方案，研究{quantum_concept}的物理机制，'
                    '构建{framework}理论框架，实现{milestone}的研究目标，'
                    '推动量子信息技术的进一步发展。',
                    
                    '针对{application}领域的特定需求，本项目探索量子{technology}技术的新方法。'
                    '通过{experimental_technique}实验技术，观测{phenomenon}现象，'
                    '揭示{mechanism}机制，为{field}的量子化发展提供理论和实验依据。'
                ],
                'trend': 'increasing'
            },
            '合成生物学': {
                'keywords': ['合成生物学', '基因编辑', 'CRISPR', '代谢工程', '生物合成',
                           '基因线路', '蛋白质工程', '生物制造', '微生物工程', '基因调控',
                           '生物传感器', '代谢网络', '定向进化', '合成基因', '生物底盘'],
                'title_patterns': [
                    '基于{platform}的{product}生物合成途径构建与优化',
                    '{organism}中{pathway}代谢途径的工程化改造',
                    '面向{application}的{system}生物系统设计与构建',
                    '{enzyme}酶的定向进化及其在{reaction}中的应用',
                    '合成{part}生物部件的表征及其在{circuit}中的应用'
                ],
                'abstract_patterns': [
                    '合成生物学通过工程化方法设计和构建生物系统，为解决能源、'
                    '医药等重大问题提供新的思路。本项目研究{research_topic}，'
                    '通过{method}方法，构建{system}系统，实现{goal}的目标，'
                    '为{field}的发展提供新的技术手段。',
                    
                    '随着基因编辑技术的发展，{technology}技术在{organism}中的应用越来越广泛。'
                    '本项目旨在{objective}，通过{approach}方法，优化{pathway}途径，'
                    '提高{yield}产量，为{application}的工业化生产奠定基础。',
                    
                    '针对{challenge}挑战，本项目提出{innovation}的创新策略，'
                    '融合{tech1}与{tech2}技术，开展{research_content}研究。'
                    '重点解决{key_issues}关键问题，建立{model}模型，'
                    '实现{application}的高效合成与调控。'
                ],
                'trend': 'increasing'
            },
            '新能源汽车': {
                'keywords': ['新能源汽车', '电动汽车', '动力电池', '自动驾驶', '智能网联',
                           '燃料电池汽车', '充电基础设施', '电池管理系统', '车联网', '智能驾驶',
                           '轻量化材料', '动力系统', '能量回收', '电机控制', '整车集成'],
                'title_patterns': [
                    '{technology}技术在{vehicle}中的应用研究',
                    '面向{goal}的{system}系统优化与控制',
                    '{component}部件的性能提升及其在{vehicle}中的集成',
                    '{scenario}场景下{vehicle}的{aspect}关键技术研究',
                    '基于{method}的{system}系统建模与仿真研究'
                ],
                'abstract_patterns': [
                    '新能源汽车作为国家战略新兴产业，面临{challenge}挑战。'
                    '本项目研究{research_topic}，通过{method}方法，'
                    '解决{key_issues}关键问题，提高{performance}性能，'
                    '推动新能源汽车产业的技术进步和发展。',
                    
                    '随着{demand}需求的增长，{technology}技术成为研究热点。'
                    '本项目旨在{objective}，通过{approach}方法，'
                    '构建{framework}框架，实现{goal}的目标，'
                    '为{field}的发展提供理论和技术支撑。',
                    
                    '针对{application}中的{problem}问题，本项目提出{innovation}的创新方案，'
                    '融合{tech1}与{tech2}技术，开展{research_content}研究。'
                    '重点突破{technical_bottleneck}技术瓶颈，建立{model}模型，'
                    '实现{application}的高效、安全、可靠运行。'
                ],
                'trend': 'increasing'
            },
            '传统医学研究': {
                'keywords': ['中医药', '针灸', '中药复方', '中医诊断', '方剂研究',
                           '经络理论', '证候研究', '中药药理', '中西医结合', '民族医药',
                           '中药炮制', '中医基础理论', '临床疗效', '中药质量', '治未病'],
                'title_patterns': [
                    '{herb}中药治疗{condition}的作用机制研究',
                    '{therapy}疗法治疗{disease}的临床疗效评价',
                    '{formula}复方的物质基础及其{effect}效应研究',
                    '基于{method}的{concept}中医理论现代诠释研究',
                    '{aspect}中医药防治{disease}的临床与基础研究'
                ],
                'abstract_patterns': [
                    '中医药作为我国传统医学的重要组成部分，在防治{disease}方面具有独特优势。'
                    '本项目研究{research_topic}，通过{method}方法，'
                    '揭示{mechanism}机制，阐明{theory}理论，'
                    '为中医药的现代化发展提供科学依据。',
                    
                    '随着{trend}趋势的发展，中医药研究越来越受到重视。'
                    '本项目旨在{objective}，采用{approach}方法，'
                    '系统评价{efficacy}疗效，探索{pathway}作用途径，'
                    '为{application}的临床应用提供循证医学证据。',
                    
                    '针对{challenge}挑战，本项目提出{innovation}的创新研究思路，'
                    '融合{tech1}与{tech2}技术，开展{research_content}研究。'
                    '重点解决{key_issues}关键问题，建立{model}模型，'
                    '推动中医药理论的创新发展和临床应用。'
                ],
                'trend': 'stable'
            },
            '基础数学研究': {
                'keywords': ['纯数学', '代数几何', '数论', '拓扑学', '微分几何',
                           '泛函分析', '代数拓扑', '数理逻辑', '组合数学', '概率统计',
                           '微分方程', '动力系统', '几何分析', '表示论', '数学物理'],
                'title_patterns': [
                    '{field}领域中{problem}问题的研究',
                    '{conjecture}猜想的证明与推广',
                    '基于{method}的{theory}理论及其应用研究',
                    '{structure}结构的{property}性质研究',
                    '{aspect}问题的{approach}方法研究'
                ],
                'abstract_patterns': [
                    '本项目研究{field}领域中的{problem}问题，这是该领域的核心问题之一。'
                    '通过{method}方法，我们将{research_content}，'
                    '预期获得{result}结果，丰富{theory}理论，'
                    '为相关领域的发展提供新的数学工具和方法。',
                    
                    '近年来，{field}领域取得了重要进展，但{challenge}问题仍未解决。'
                    '本项目旨在{objective}，采用{approach}方法，'
                    '构建{framework}框架，证明{conjecture}猜想，'
                    '推动{field}领域的理论发展。',
                    
                    '针对{problem}问题，本项目提出{innovation}的创新研究思路，'
                    '融合{tech1}与{tech2}技术，开展{research_content}研究。'
                    '重点突破{technical_bottleneck}技术瓶颈，建立{model}模型，'
                    '实现{goal}的研究目标。'
                ],
                'trend': 'stable'
            },
            '农业生物技术': {
                'keywords': ['转基因', '分子育种', '作物遗传改良', '抗逆育种', '基因功能',
                           '植物激素', '光合作用', '氮素利用', '病虫害防治', '生物农药',
                           '作物品质', '杂种优势', '基因组编辑', '表观遗传', '农业微生物'],
                'title_patterns': [
                    '{gene}基因在{response}中的功能机制研究',
                    '{crop}作物{traits}性状的分子调控机制研究',
                    '基于{method}的{objective}育种技术研究',
                    '{stress}胁迫下{response}响应的分子机制研究',
                    '{interaction}互作对{process}过程的调控机制研究'
                ],
                'abstract_patterns': [
                    '粮食安全是国家战略问题，提高作物{traits}性状是保障粮食安全的重要途径。'
                    '本项目研究{research_topic}，通过{method}方法，'
                    '揭示{mechanism}机制，鉴定{genes}关键基因，'
                    '为{objective}作物分子育种提供理论基础和基因资源。',
                    
                    '随着{demand}需求的增长，{technology}技术在农业中的应用越来越广泛。'
                    '本项目旨在{objective}，采用{approach}方法，'
                    '解析{pathway}途径，阐明{regulation}调控机制，'
                    '培育{variety}新品种，推动农业的可持续发展。',
                    
                    '针对{challenge}挑战，本项目提出{innovation}的创新研究策略，'
                    '融合{tech1}与{tech2}技术，开展{research_content}研究。'
                    '重点解决{key_issues}关键问题，建立{model}模型，'
                    '实现{application}的高效、精准、绿色发展。'
                ],
                'trend': 'stable'
            }
        }
        
        self.filler_words = {
            'tech': ['人工智能', '机器学习', '深度学习', '神经网络', '计算机视觉',
                   '自然语言处理', '强化学习', '迁移学习', '联邦学习', '小样本学习'],
            'application': ['医疗影像诊断', '疾病预测', '药物发现', '精准医疗', '健康管理',
                          '辅助诊断', '智能诊疗', '预后预测', '医学图像分析', '临床决策支持'],
            'problem': ['数据不均衡', '模型可解释性', '小样本学习', '领域适应', '实时处理',
                      '隐私保护', '多模态融合', '因果推断', '泛化能力', '鲁棒性'],
            'method': ['深度学习方法', '机器学习算法', '统计学习方法', '图神经网络',
                     '注意力机制', '生成对抗网络', 'Transformer模型', '元学习方法'],
            'system': ['智能诊断系统', '预测模型', '辅助决策系统', '影像分析系统',
                     '风险评估系统', '个性化治疗系统', '健康监测系统', '药物筛选系统'],
            'goal': ['提高诊断准确率', '降低误诊率', '实现早期预测', '优化治疗方案',
                   '提升医疗效率', '改善患者预后', '降低医疗成本', '促进精准医疗'],
            'field': ['医学影像', '临床医学', '公共卫生', '药物研发', '健康管理',
                    '生物信息学', '医疗人工智能', '精准医学', '转化医学', '数字医疗'],
            'material': ['碳基', '硅基', '金属有机框架', '二维材料', '量子点',
                       '纳米材料', '复合材料', '功能材料', '智能材料', '仿生材料'],
            'synthesis_method': ['水热法', '溶剂热法', '固相法', '气相沉积', '溶胶-凝胶法',
                               '模板法', '自组装法', '静电纺丝', '微波辅助', '超声辅助'],
            'structure': ['核壳结构', '多孔结构', '层状结构', '异质结构', '量子阱结构',
                        '纳米结构', '分级结构', '有序结构', '无序结构', '复合结构'],
            'property': ['电化学', '光学', '磁学', '催化', '吸附',
                       '力学', '热学', '电学', '声学', '生物学'],
            'mechanism': ['反应机制', '传输机制', '存储机制', '催化机制', '吸附机制',
                        '降解机制', '转化机制', '耦合机制', '调控机制', '失效机制'],
            'global_issue': ['气候变化', '能源危机', '环境污染', '资源短缺', '全球变暖',
                            '碳排放', '可持续发展', '生态平衡', '环境保护', '绿色发展'],
            'demand': ['高性能', '低成本', '高稳定性', '长寿命', '高安全性',
                     '高能量密度', '高功率密度', '快速响应', '环保型', '可持续'],
            'novel_material': ['新型', '高性能', '多功能', '智能型', '仿生',
                             '纳米', '二维', '复合', '梯度', '杂化'],
            'characterization': ['XRD', 'SEM', 'TEM', 'XPS', 'Raman',
                               'AFM', 'BET', '电化学测试', '光谱分析', '原位表征'],
            'relationship': ['结构-性能', '组成-性能', '工艺-结构', '结构-功能',
                           '形貌-性能', '缺陷-性能', '界面-性能', '尺寸-性能'],
            'target': ['提高性能', '降低成本', '优化工艺', '扩大应用', '改善稳定性',
                     '延长寿命', '提升安全性', '实现规模化', '促进产业化'],
            'aspect': ['理论', '实验', '计算', '模拟', '表征',
                      '设计', '优化', '调控', '集成', '应用'],
            'algorithm': ['Shor', 'Grover', 'HHL', 'VQE', 'QAOA',
                        '量子近似优化', '变分量子', '量子蒙特卡洛', '量子相位估计'],
            'problem': ['组合优化', '化学模拟', '机器学习', '密码学', '金融计算',
                      '药物设计', '材料发现', '气候模拟', '量子化学', '粒子物理'],
            'system': ['计算', '通信', '传感', '模拟', '存储',
                     '网络', '算法', '纠错', '校准', '控制'],
            'property': ['纠缠', '相干', '叠加', '压缩', '非局域',
                        '量子关联', '量子相干', '量子态', '量子门', '量子测量'],
            'platform': ['超导量子', '离子阱', '光量子', '核磁共振', '拓扑量子',
                        '量子点', '金刚石色心', '冷原子', '硅基量子', '分子自旋'],
            'technology': ['计算', '通信', '传感', '模拟', '加密',
                         '密钥分发', '隐形传态', '纠错', '校准', '验证'],
            'quantum_concept': ['量子纠缠', '量子叠加', '量子相干', '量子非局域性',
                               '量子隧穿', '量子测量', '量子门', '量子态', '量子噪声'],
            'framework': ['理论', '计算', '实验', '数值', '分析',
                        '优化', '控制', '验证', '评估', '设计'],
            'milestone': ['原理验证', '原型演示', '性能提升', '错误抑制', '扩展性验证',
                         '实用性演示', '优势展示', '算法演示', '应用验证', '系统集成'],
            'experimental_technique': ['量子态层析', '量子过程层析', '贝尔态测量',
                                     '量子干涉', '量子噪声谱', '保真度测量', '随机基准测试'],
            'phenomenon': ['量子纠缠', '量子干涉', '量子隧穿', '量子相变',
                          '量子退相干', '量子纠缠突然死亡', '量子芝诺效应', '量子反芝诺效应'],
            'platform': ['微生物', '酵母', '大肠杆菌', '哺乳动物细胞', '植物细胞',
                       '无细胞', '合成基因线路', '代谢网络', '信号通路'],
            'product': ['药物', '化学品', '生物燃料', '天然产物', '高附加值化合物',
                      '氨基酸', '有机酸', '维生素', '抗生素', '蛋白质'],
            'organism': ['大肠杆菌', '酿酒酵母', '谷氨酸棒杆菌', '枯草芽孢杆菌',
                        '链霉菌', '蓝细菌', '真菌', '植物', '动物细胞', '藻类'],
            'pathway': ['生物合成', '代谢', '信号转导', '调控', '降解',
                       '运输', '能量代谢', '物质代谢', '中心代谢', '次生代谢'],
            'system': ['基因线路', '代谢网络', '调控系统', '生物传感器',
                      '逻辑门', '反馈调控', '前馈调控', '组合调控', '动态调控'],
            'enzyme': ['催化', '合成', '降解', '修饰', '调节',
                      '氧化还原', '转移', '水解', '裂合', '异构'],
            'reaction': ['生物合成', '生物转化', '生物降解', '生物修复',
                        '生物催化', '生物转化', '不对称合成', '区域选择性', '立体选择性'],
            'part': ['启动子', '终止子', '核糖体结合位点', '转录因子',
                    '信号肽', '融合标签', '报告基因', '选择标记', '绝缘子'],
            'circuit': ['基因逻辑门', '反馈回路', '前馈回路', '振荡器',
                       '开关', '计数器', '传感器', '执行器', '通信模块'],
            'research_topic': ['基因线路设计', '代谢途径优化', '蛋白质工程', '调控网络构建',
                              '生物传感器开发', '微生物群落工程', '基因组编辑', '定向进化'],
            'yield': ['产量', '产率', '转化率', '选择性', '纯度',
                     '效价', '活性', '稳定性', '表达量', '分泌量'],
            'tech1': ['合成生物学', '代谢工程', '蛋白质工程', '基因组编辑',
                     '系统生物学', '计算生物学', '生物信息学', '数学建模'],
            'tech2': ['机器学习', '人工智能', '高通量筛选', '微流控',
                     '单细胞分析', '组学技术', '成像技术', '光谱技术'],
            'research_content': ['基础研究', '应用基础研究', '技术开发', '方法创新',
                               '模型构建', '系统优化', '性能测试', '应用验证'],
            'key_issues': ['关键科学问题', '核心技术问题', '主要瓶颈问题', '基础理论问题',
                          '方法学问题', '技术创新问题', '系统集成问题', '应用转化问题'],
            'model': ['数学模型', '计算模型', '预测模型', '优化模型',
                     '动力学模型', '网络模型', '统计模型', '机器学习模型'],
            'technology': ['自动驾驶', '智能网联', '电池管理', '电机控制', '能量回收',
                         '轻量化', '热管理', '故障诊断', '状态监测', '智能充电'],
            'vehicle': ['电动汽车', '燃料电池汽车', '混合动力汽车', '智能网联汽车',
                       '自动驾驶汽车', '新能源汽车', '纯电动汽车', '插电式混合动力汽车'],
            'goal': ['提高续航里程', '缩短充电时间', '降低成本', '提升安全性',
                   '改善舒适性', '增强可靠性', '优化性能', '实现智能化'],
            'system': ['动力系统', '电池系统', '电机系统', '电控系统', '底盘系统',
                     '车身系统', '热管理系统', '信息娱乐系统', '驾驶辅助系统', '自动驾驶系统'],
            'component': ['动力电池', '驱动电机', '电控单元', '传感器', '控制器',
                        '执行器', '电池管理系统', '车载充电机', 'DC/DC转换器', '高压线束'],
            'scenario': ['城市工况', '高速工况', '山区工况', '低温工况', '高温工况',
                        '拥堵工况', '巡航工况', '加速工况', '制动工况', '充电工况'],
            'aspect': ['动力性', '经济性', '安全性', '舒适性', '可靠性',
                      '耐久性', 'NVH', '操控性', '通过性', '排放性'],
            'method': ['理论分析', '数值模拟', '实验测试', '优化设计', '控制策略',
                     '参数辨识', '状态估计', '故障诊断', '寿命预测', '性能评估'],
            'challenge': ['续航里程焦虑', '充电基础设施不足', '电池成本高', '安全性担忧',
                         '低温性能差', '充电时间长', '残值率低', '标准不统一'],
            'performance': ['动力性能', '经济性能', '安全性能', '舒适性能', '可靠性能',
                          '耐久性能', 'NVH性能', '操控性能', '通过性能', '环保性能'],
            'demand': ['长续航', '快充电', '高安全', '低成本', '高智能',
                     '轻量化', '高效率', '长寿命', '高可靠', '优体验'],
            'approach': ['理论研究', '仿真分析', '实验验证', '优化设计', '系统集成',
                       '性能测试', '可靠性分析', '安全性评估', '经济性评价', '全生命周期分析'],
            'framework': ['系统架构', '控制框架', '优化框架', '分析框架', '设计框架',
                        '评价框架', '决策框架', '预测框架', '诊断框架', '管理框架'],
            'application': ['智能交通', '共享出行', '物流配送', '公共交通', '特种车辆',
                          '城市服务', '长途运输', '矿山作业', '港口作业', '农业作业'],
            'problem': ['能量管理', '路径规划', '避障决策', '状态估计', '故障诊断',
                       '热管理', '电池均衡', '充电控制', '能量回收', '振动抑制'],
            'innovation': ['技术创新', '方法创新', '理论创新', '应用创新', '集成创新',
                         '模式创新', '制度创新', '管理创新', '服务创新', '业态创新'],
            'technical_bottleneck': ['能量密度', '功率密度', '循环寿命', '安全性',
                                    '成本', '低温性能', '充电速度', '回收利用'],
            'herb': ['黄芪', '丹参', '川芎', '当归', '白芍',
                   '熟地', '枸杞', '人参', '党参', '甘草'],
            'condition': ['心血管疾病', '糖尿病', '肿瘤', '免疫性疾病', '神经系统疾病',
                        '呼吸系统疾病', '消化系统疾病', '泌尿系统疾病', '内分泌疾病', '妇科疾病'],
            'therapy': ['针灸', '艾灸', '推拿', '拔罐', '中药熏蒸',
                      '穴位贴敷', '刮痧', '气功', '食疗', '情志疗法'],
            'disease': ['冠心病', '高血压', '脑梗死', '糖尿病', '慢性阻塞性肺疾病',
                       '类风湿性关节炎', '阿尔茨海默病', '帕金森病', '抑郁症', '失眠症'],
            'formula': ['六味地黄丸', '四物汤', '四君子汤', '桂枝汤', '麻黄汤',
                       '小柴胡汤', '大承气汤', '白虎汤', '龙胆泻肝汤', '归脾汤'],
            'effect': ['治疗', '预防', '康复', '保健', '调节',
                     '改善', '增强', '保护', '修复', '延缓'],
            'concept': ['阴阳五行', '经络脏腑', '气血津液', '病因病机', '辨证论治',
                       '整体观念', '治未病', '扶正祛邪', '标本缓急', '三因制宜'],
            'theory': ['中医基础理论', '经络理论', '病因病机理论', '辨证理论', '治则治法理论',
                      '中药药性理论', '方剂配伍理论', '针灸理论', '推拿理论', '养生理论'],
            'efficacy': ['临床疗效', '治疗效果', '预防效果', '康复效果', '保健效果',
                        '改善症状', '提高生活质量', '延缓疾病进展', '减少并发症', '降低死亡率'],
            'trend': ['中医药现代化', '中西医结合', '精准中医药', '智慧中医药', '中医药国际化',
                     '中医药标准化', '中医药产业化', '中医药信息化', '中医药创新发展'],
            'field': ['数学', '物理', '化学', '生物', '计算机',
                    '工程', '经济', '金融', '统计', '运筹'],
            'conjecture': ['黎曼猜想', '庞加莱猜想', '哥德巴赫猜想', 'P vs NP问题',
                          '霍奇猜想', '纳维-斯托克斯存在性与光滑性', 'BSD猜想', '杨-米尔斯存在性与质量间隙'],
            'structure': ['代数结构', '拓扑结构', '几何结构', '分析结构', '组合结构',
                        '代数几何结构', '微分几何结构', '算术结构', '动力系统结构', '概率结构'],
            'result': ['重要定理', '新的方法', '深刻的洞察', '统一的框架', '突破性进展',
                     '基础性贡献', '开创性工作', '里程碑式成果', '典范性工作', '经典性工作'],
            'gene': ['关键基因', '调控基因', '功能基因', '候选基因', '主效基因',
                   '数量性状基因', '显性基因', '隐性基因', '等位基因', '同源基因'],
            'response': ['胁迫响应', '发育调控', '信号转导', '代谢调节', '免疫响应',
                        '环境适应', '生长发育', '衰老调控', '开花调控', '果实发育'],
            'crop': ['水稻', '小麦', '玉米', '大豆', '棉花',
                   '油菜', '马铃薯', '番茄', '黄瓜', '白菜'],
            'traits': ['产量', '品质', '抗逆', '抗病', '抗虫',
                     '养分高效', '水分高效', '光合效率', '收获指数', '适应性'],
            'stress': ['干旱', '盐碱', '低温', '高温', '洪涝',
                      '病虫害', '养分胁迫', '氧化胁迫', '重金属胁迫', '紫外胁迫'],
            'interaction': ['基因-基因', '基因-环境', '植物-微生物', '植物-昆虫',
                          '激素-激素', '信号-信号', '代谢-代谢', '转录-翻译'],
            'process': ['光合作用', '呼吸作用', '物质运输', '信号转导', '基因表达',
                       '蛋白质合成', '细胞分裂', '细胞分化', '细胞凋亡', '新陈代谢'],
            'genes': ['关键基因', '候选基因', '功能基因', '调控基因', '主效基因',
                    '标记基因', '报告基因', '选择基因', '目的基因', '内源基因'],
            'objective': ['提高产量', '改善品质', '增强抗逆', '提高养分效率',
                         '改良株型', '优化生育期', '增强适应性', '提高光合效率'],
            'variety': ['高产', '优质', '多抗', '高效', '广适',
                       '专用', '特色', '功能', '有机', '绿色'],
            'stress': ['干旱', '盐碱', '低温', '高温', '洪涝',
                      '病虫害', '养分胁迫', '氧化胁迫', '重金属胁迫', '紫外胁迫']
        }
        
        self.institutions = [
            '北京大学', '清华大学', '复旦大学', '上海交通大学', '浙江大学',
            '南京大学', '中国科学技术大学', '武汉大学', '华中科技大学', '中山大学',
            '西安交通大学', '哈尔滨工业大学', '同济大学', '北京航空航天大学', '南开大学',
            '天津大学', '华东师范大学', '东南大学', '厦门大学', '大连理工大学',
            '华南理工大学', '四川大学', '吉林大学', '山东大学', '兰州大学',
            '中国科学院数学与系统科学研究院', '中国科学院物理研究所', '中国科学院化学研究所',
            '中国科学院上海生命科学研究院', '中国科学院遗传与发育生物学研究所',
            '中国科学院动物研究所', '中国科学院植物研究所', '中国科学院微生物研究所',
            '中国科学院生态环境研究中心', '中国科学院地理科学与资源研究所',
            '中国医学科学院', '中国中医科学院', '中国农业科学院', '中国林业科学研究院',
            '国家纳米科学中心', '国家蛋白质科学中心', '中国科学院自动化研究所',
            '中国科学院软件研究所', '中国科学院计算技术研究所'
        ]
        
        self.researchers = [
            '张教授', '李教授', '王教授', '刘教授', '陈教授',
            '杨教授', '赵教授', '黄教授', '周教授', '吴教授',
            '徐教授', '孙教授', '胡教授', '朱教授', '高教授',
            '林教授', '何教授', '郭教授', '马教授', '罗教授',
            '梁教授', '宋教授', '郑教授', '谢教授', '韩教授',
            '唐教授', '冯教授', '于教授', '董教授', '萧教授',
            '程教授', '曹教授', '袁教授', '邓教授', '许教授',
            '傅教授', '沈教授', '曾教授', '彭教授', '吕教授'
        ]
        
    def generate_title(self, topic: str) -> str:
        template = random.choice(self.topic_templates[topic]['title_patterns'])
        keywords = self.topic_templates[topic]['keywords']
        
        if '{tech}' in template:
            template = template.replace('{tech}', random.choice(keywords))
        if '{application}' in template:
            template = template.replace('{application}', random.choice(keywords))
        if '{material}' in template:
            template = template.replace('{material}', random.choice(keywords))
        if '{goal}' in template:
            template = template.replace('{goal}', random.choice(keywords))
        if '{property}' in template:
            template = template.replace('{property}', random.choice(self.filler_words['property']))
        if '{aspect}' in template:
            template = template.replace('{aspect}', random.choice(self.filler_words['aspect']))
        if '{algorithm}' in template:
            template = template.replace('{algorithm}', random.choice(self.filler_words['algorithm']))
        if '{problem}' in template:
            template = template.replace('{problem}', random.choice(self.filler_words['problem']))
        if '{system}' in template:
            template = template.replace('{system}', random.choice(self.filler_words['system']))
        if '{platform}' in template:
            template = template.replace('{platform}', random.choice(self.filler_words['platform']))
        if '{technology}' in template:
            template = template.replace('{technology}', random.choice(self.filler_words['technology']))
        if '{organism}' in template:
            template = template.replace('{organism}', random.choice(self.filler_words['organism']))
        if '{pathway}' in template:
            template = template.replace('{pathway}', random.choice(self.filler_words['pathway']))
        if '{enzyme}' in template:
            template = template.replace('{enzyme}', random.choice(self.filler_words['enzyme']))
        if '{reaction}' in template:
            template = template.replace('{reaction}', random.choice(self.filler_words['reaction']))
        if '{part}' in template:
            template = template.replace('{part}', random.choice(self.filler_words['part']))
        if '{circuit}' in template:
            template = template.replace('{circuit}', random.choice(self.filler_words['circuit']))
        if '{herb}' in template:
            template = template.replace('{herb}', random.choice(self.filler_words['herb']))
        if '{condition}' in template:
            template = template.replace('{condition}', random.choice(self.filler_words['condition']))
        if '{therapy}' in template:
            template = template.replace('{therapy}', random.choice(self.filler_words['therapy']))
        if '{disease}' in template:
            template = template.replace('{disease}', random.choice(self.filler_words['disease']))
        if '{formula}' in template:
            template = template.replace('{formula}', random.choice(self.filler_words['formula']))
        if '{concept}' in template:
            template = template.replace('{concept}', random.choice(self.filler_words['concept']))
        if '{field}' in template:
            template = template.replace('{field}', random.choice(self.filler_words['field']))
        if '{conjecture}' in template:
            template = template.replace('{conjecture}', random.choice(self.filler_words['conjecture']))
        if '{structure}' in template:
            template = template.replace('{structure}', random.choice(self.filler_words['structure']))
        if '{gene}' in template:
            template = template.replace('{gene}', random.choice(self.filler_words['gene']))
        if '{response}' in template:
            template = template.replace('{response}', random.choice(self.filler_words['response']))
        if '{crop}' in template:
            template = template.replace('{crop}', random.choice(self.filler_words['crop']))
        if '{traits}' in template:
            template = template.replace('{traits}', random.choice(self.filler_words['traits']))
        if '{stress}' in template:
            template = template.replace('{stress}', random.choice(self.filler_words['stress']))
        if '{interaction}' in template:
            template = template.replace('{interaction}', random.choice(self.filler_words['interaction']))
        if '{process}' in template:
            template = template.replace('{process}', random.choice(self.filler_words['process']))
        if '{vehicle}' in template:
            template = template.replace('{vehicle}', random.choice(self.filler_words['vehicle']))
        if '{component}' in template:
            template = template.replace('{component}', random.choice(self.filler_words['component']))
        if '{scenario}' in template:
            template = template.replace('{scenario}', random.choice(self.filler_words['scenario']))
        
        return template
    
    def generate_abstract(self, topic: str) -> str:
        template = random.choice(self.topic_templates[topic]['abstract_patterns'])
        keywords = self.topic_templates[topic]['keywords']
        
        for key, values in self.filler_words.items():
            placeholder = '{' + key + '}'
            if placeholder in template:
                template = template.replace(placeholder, random.choice(values))
        
        if '{tech}' in template:
            template = template.replace('{tech}', random.choice(keywords))
        if '{application}' in template:
            template = template.replace('{application}', random.choice(keywords))
        if '{material}' in template:
            template = template.replace('{material}', random.choice(keywords))
        if '{goal}' in template:
            template = template.replace('{goal}', random.choice(keywords))
        
        return template
    
    def get_topic_distribution(self, year: int) -> Dict[str, float]:
        topics = list(self.topic_templates.keys())
        distribution = {}
        
        for topic in topics:
            trend = self.topic_templates[topic]['trend']
            base_prob = 1.0 / len(topics)
            
            if trend == 'increasing':
                year_factor = (year - 2016) / 9.0
                distribution[topic] = base_prob * (1 + year_factor * 0.5)
            else:
                distribution[topic] = base_prob * (1 - 0.1)
        
        total = sum(distribution.values())
        for topic in topics:
            distribution[topic] = distribution[topic] / total
        
        return distribution


class DataGenerator:
    def __init__(self, config: Dict = None):
        self.config = config or SIMULATION_CONFIG
        self.template = ProjectTemplate()
        np.random.seed(self.config.get('random_seed', 42))
        random.seed(self.config.get('random_seed', 42))
    
    def generate_project(self, year: int) -> Dict:
        distribution = self.template.get_topic_distribution(year)
        topics = list(distribution.keys())
        weights = list(distribution.values())
        
        topic = random.choices(topics, weights=weights, k=1)[0]
        
        funding = np.random.randint(20, 300) * 10000
        
        project = {
            'project_id': f'NSFC{year}{np.random.randint(10000, 99999)}',
            'title': self.template.generate_title(topic),
            'abstract': self.template.generate_abstract(topic),
            'year': year,
            'institution': random.choice(self.template.institutions),
            'principal_investigator': random.choice(self.template.researchers),
            'funding': funding,
            'topic_category': topic
        }
        
        return project
    
    def generate_dataset(self) -> pd.DataFrame:
        projects = []
        start_year = self.config['start_year']
        end_year = self.config['end_year']
        total_projects = self.config['total_projects']
        
        years = list(range(start_year, end_year + 1))
        projects_per_year = total_projects // len(years)
        extra_projects = total_projects % len(years)
        
        for year in years:
            num_projects = projects_per_year
            if extra_projects > 0:
                num_projects += 1
                extra_projects -= 1
            
            for _ in range(num_projects):
                project = self.generate_project(year)
                projects.append(project)
        
        df = pd.DataFrame(projects)
        return df
    
    def save_dataset(self, df: pd.DataFrame, filename: str = 'nsfc_projects.csv'):
        filepath = os.path.join(RAW_DATA_DIR, filename)
        df.to_csv(filepath, index=False, encoding='utf-8-sig')
        print(f"数据集已保存到: {filepath}")
        print(f"共生成 {len(df)} 条项目数据")
        print(f"年份范围: {df['year'].min()} - {df['year'].max()}")
        print("\n主题分布:")
        print(df['topic_category'].value_counts())
        print("\n各年度项目数:")
        print(df['year'].value_counts().sort_index())


def main():
    generator = DataGenerator()
    df = generator.generate_dataset()
    generator.save_dataset(df)
    return df


if __name__ == '__main__':
    main()
