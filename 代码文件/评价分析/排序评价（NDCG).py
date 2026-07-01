import numpy as np
from sklearn import metrics
import pandas as pd
from pathlib import Path

#读取数据y_real,y_pre
BASE_DIR = Path(__file__).resolve().parent
input_file = BASE_DIR / '预测vs真实.csv'
y_real=pd.read_csv(input_file,usecols=['real-p2'],encoding='ANSI')
#print(y_real)
X=y_real.iloc[:29,0:2]
#print(X)
X=X.values
list1=X.tolist()
target=sum(list1,[])
print('real',target)
print(len(target))
y_pre=pd.read_csv(input_file,usecols=['pred-p2'],encoding='ANSI')
#print(y_real)
X=y_pre.iloc[:29,0:2]
X=X.values
list2=X.tolist()
prediction=sum(list2,[])#
print('pred',prediction)

true_relevance = np.array([target])
scores = np.array([prediction])
''' 
# NDCG(源码）
true_relevance = np.array([[3, 2, 3, 0, 1, 2, 3, 0]])
scores = np.array([[0.94, 0.93, 0.92, 0.91, 0.8, 0.7, 0.6, 0.5]])
'''
print('预测结果的NDCG值：')
print(metrics.ndcg_score(true_relevance, scores, k=10)) #0-1
