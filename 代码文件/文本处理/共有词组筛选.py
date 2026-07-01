import pandas as pd
#输出不省略
pd.set_option('display.width', 10000)
pd.set_option('display.max_rows', None)
F1=open('E:\毕业论文实验\Data\data8.3\共有词组筛选/patent-report/2021patent-report(有ID2).txt','a',encoding='utf-8')
F2=open('E:\毕业论文实验\Data\data8.3\共有词组筛选/patent-report/2021patent-report(无ID).txt','a',encoding='utf-8')
#更换数字
for num in range(1,7971):
    f=open('E:\毕业论文实验\Data\data8.3/patent\短语/2021/去重后/'+str(num)+'.txt','r',encoding='utf-8')#'+str(num)+'
    words=f.readlines()
    print('patent', num)
    #有ID输出
    #F1.write('paper' + ' ' + str(num))
    #F1.write('\n')
    # 更换数字
    for num2 in range(1,905):#更换数字
        fw = open('E:\毕业论文实验\Data\data8.3//report\短语/2021/去重后/'+str(num2) + '.txt', 'r', encoding='utf-8')
        words2=fw.readlines()
        for i in words:
            for x in words2:
                if i == x:
                    #print('paper ',num,i)
                    print('report',num2,x)
                    # 有文本ID输出
                    F1.write('patent' + ' ' + str(num)+' '+'report'+' '+str(num2)+' '+x)
                    #F1.write('patent'+' '+str(num2)+' '+x)
                    # 无ID输出
                    #F2.write(x)
                    #F.write('\n')

'''
#
num=0
f=open('E:\毕业论文实验\Data\data8.3\paper\短语/2016/去重后/3.txt','r',encoding='utf-8')#'+str(num)+'
words1=f.readlines()
fw = open('E:\毕业论文实验\Data\data8.3\patent\短语/2016\去重后/1.txt', 'r', encoding='utf-8')
words2=fw.readlines()
for i in words2:
    #print(i)
    for x in words1:
        num+=1
        if i==x :
            print(num)
            print(i)
'''