'''
import pandas as pd
import os
data = pd.read_csv("E:\毕业论文实验\Data\合并/4.6短语词组/2016指标统计\paper指标统计\源文件/topic8(1).csv", encoding='ANSI',usecols=['8', '19','20','21','45'])
data.head()
print(data)
# 按行读取csv数据
for line in data.values:
    #print(line)
   # print (line[:])
    x=list(line[:])
    #print(x)
    name=['content']#,'keyword1','keyword2','abstract','year']
    test = pd.DataFrame(columns=name, data=x)
   #print(test)
    test.to_csv('E:\毕业论文实验\Data\合并/4.6短语词组/2016指标统计\paper指标统计\有用字段/topic8-1.csv',mode='a',index=False)
#存入txt
    # 第一列作为txt文件名
    with open('E:\毕业论文实验\Data\合并/4.6短语词组/2016指标统计\paper指标统计\有用字段/topic8.txt', 'a', encoding='utf-8') as f:
        # 第二列作为txt内容
        f.write((str(line)))
        f.write('\n')
'''

#csv的格式需要再调整，把每一个line[]存在不同的列才符合要求
#修改

#使结果全部打印不存在省略号
import pandas as pd
import os
pd.set_option('display.max_columns', 10000)
pd.set_option('display.width', 10000)
pd.set_option('display.max_colwidth', 10000)

data = pd.read_excel("E:\毕业论文实验\Data\合并/4.6短语词组/2016指标统计\patent指标统计\源文件/9.xls",usecols=[0,2,7])
data.head()
print(data)
with open('E:\尝试代码\pythonProject\新颖性计算/2016patent\语料（TI-AB)/TI-AB.csv', 'a', encoding='utf-8') as f:
    f.write(str(data) + '\n')
'''
# 按行读取csv数据
list=[2019,2020,2021]
for i in list:
    for line in data:
        print(line)
        #with open('E:\毕业论文实验\Data\合并/4.6短语词组/2016指标统计\paper指标统计\源文件/topic8{0}.txt'%i, 'w',encoding='utf-8') as output:
        with open('新颖性计算/含术语的文档统计语料3/topic8.txt','a',encoding='utf-8') as output:
            output.write(line+'\n')
output.close()
'''
