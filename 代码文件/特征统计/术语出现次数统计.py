'''
#可行(源码）
file=open("E:\毕业论文实验\Data\合并\\4.6短语词组\\2015指标统计\指标计算方法改建\含术语的文档统计\\2015.txt",encoding='utf-8')#把文件处理成按年份的文件即可
txt=file.read()
count_num = txt.count("differences acquisition")#查询主题词组
file.close()
print(count_num)
'''
#step2:含术语的文档计数
#更改:遍历读取语料文件(成功）
import os
import pandas as pd
path = "2016report/摘要语料//txt格式/8" #文件夹目录,只是更换19这个名，下面的主题词对应需要修改。
#path ="E:\尝试代码\数据挖掘\实体标注\筛选结果\频次统计"
files= os.listdir(path) #得到文件夹下的所有文件名称
txts = []
index=[2015,2016,2017,2018,2019,2020,2021]
#f=open('含术语的文档统计语料1/result.txt','w',encoding='utf-8')
for file in files: #遍历文件夹
    position = path + '\\' + file  # 构造绝对路径，"\\"，其中一个'\'为转义符
    #print(position)
    with open(position, "r", encoding='utf-8') as f:
        #txt = f.read()#读取整个txt，进行检索（按年份存储的）-patent,paper
        txt=f.readlines()#按行读取，进行检索（未按年份进行存储）-report
        count_num = txt.count("routine value")  # 查询主题词组 topic1:differences acquisition....topic19:filtration
    #print(count_num)
        txts.append(count_num)
        #print(txts)
        dict2 = dict(zip(index, txts))
print(dict2)
f=open('E:\毕业论文实验\Data\合并/4.6短语词组/2016指标统计/report指标统计/含术语的文档数.txt','a',encoding='utf-8')
for each in zip(index, txts):
    #print(each)
    x=str(each).split('(')[1].split(')')[0]
    print(x)
    ID=path.split('//')[1]
    f.write('topic'+ID+' '+x+'\n')
f.close()















