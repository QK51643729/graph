
import warnings
import pandas as pd
from ogb.nodeproppred import NodePropPredDataset
import os
warnings.filterwarnings("ignore")

dataset = NodePropPredDataset(name='ogbn-arxiv')

split_idx = dataset.get_idx_split()
train_idx, valid_idx, test_idx = split_idx["train"], split_idx["valid"], split_idx["test"]
graph, label = dataset[0]


os.chdir("./dataset/ogbn_arxiv")

node2paper = pd.read_csv(
    './mapping/nodeidx2paperid.csv')  # nodeidx, paper_id

# 2. 读取 titleabs.tsv（包含 paper_id → title, abstract）
titleabs = pd.read_csv(
    './titleabs.tsv',
    sep='\t',
    names=['paper id', 'title', 'abstract'],
    dtype={'paper id': int, 'title': str, 'abstract': str},
    quoting=3,  # 防止特殊字符干扰
    on_bad_lines='skip'  # 跳过有格式问题的行
)

# 3. 合并两个 DataFrame：node index → paper_id → title, abstract
merged = pd.merge(
    node2paper,
    titleabs,
    on='paper id',  # 根据 paper_id 合并
    how='left'  # 保留所有 node index，即使部分没有 title/abstract
)


label_df = pd.read_csv(
    './mapping/labelidx2arxivcategeory.csv')
label_map = label_df['arxiv category'].to_dict()  # index → label name

merged.set_index('node idx', inplace=True)

merged['label'] = [label_map[x] for x in label.flatten().tolist()]

merged.drop(columns=['paper id'], inplace=True)

merged['input'] = merged.apply(lambda x: f"""Given the title and abstract of an academic paper, classify it into the most relevant category from the provided list.
Title: {x['title']}
Abstract: {x['abstract']}
Categories: arxiv cs na,arxiv cs mm,arxiv cs lo,arxiv cs cy,arxiv cs cr,arxiv cs dc,arxiv cs hc,arxiv cs ce,arxiv cs ni,arxiv cs cc,arxiv cs ai,arxiv cs ma,arxiv cs gl,arxiv cs ne,arxiv cs sc,arxiv cs ar,arxiv cs cv,arxiv cs gr,arxiv cs et,arxiv cs sy,arxiv cs cg,arxiv cs oh,arxiv cs pl,arxiv cs se,arxiv cs lg,arxiv cs sd,arxiv cs si,arxiv cs ro,arxiv cs it,arxiv cs pf,arxiv cs cl,arxiv cs ir,arxiv cs ms,arxiv cs fl,arxiv cs ds,arxiv cs os,arxiv cs gt,arxiv cs db,arxiv cs dl,arxiv cs dm
Classfication:
""", axis=1)
merged[['input', 'label']].to_csv('./data.csv', index=True)
