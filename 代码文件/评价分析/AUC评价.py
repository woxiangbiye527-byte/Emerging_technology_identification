
def AUC(label, pre):

# 计算正样本和负样本的索引，以便索引出之后的概率值
    pos= [i for i in range(len(label)) if label[i] > 0.225]
    neg = [i for i in range(len(label)) if label[i]<0.225]
    auc = 0
    for i in pos:
        for j in neg:
            if pre[i] > pre[j]:
                auc += 1
            elif pre[i] == pre[j]:
                auc += 0.5
        return auc/(len(pos)*len(neg))

if __name__ == '__main__':
    #label = [0.23196304,0.23196304,0.23196304,0.23768705,0.23196304,0.23196304]
    #pre = [0.12089476,0.21714564,0.25153914,0.25209534,0.2738169,0.24706963]
    label = [0.19,0.22,0.23,0.23,0.24,0.22]
    pre = [0.24,0.24,0.23,0.24,0.24,0.24]
    print(AUC(label, pre))
    #真实样本中没有负例，所以无法计算结果
'''

# 导入sklearn算法库中的包
from sklearn.metrics import roc_curve, auc

#label = [1, 0, 0, 0, 1, 0, 1, 0]
#pre = [0.9, 0.8, 0.3, 0.1, 0.4, 0.9, 0.66, 0.7]
#label = [1, 1, 1, 1, 1, 1, 1, 1]#真实样本必须要有一定波动才能进行计算
label = [0.19,0.22,0.23,0.23,0.24,0.22]
pre = [0.24,0.24,0.23,0.24,0.24,0.24]
x=list(label)
y=list(pre)
'''
label = [0.23196304,0,0.23196304,0,0.23196304,0.23196304]

'''
fpr, tpr, th = roc_curve(x, y, pos_label=1)
print('sklearn', auc(fpr, tpr))
'''
