# -*- coding:utf-8 -*-
'''
def similarity(a_vect, b_vect)
构建一个一次计算两个年份词组相似度的代码
用于两个地方:
1.不同数据源的各年份词组的相似度匹配；
2.筛选后，共有词组中不同年份的相似度匹配
功能描述：依次读取t年份的vector，分别与t+1年份的词组vector进行相似度计算；然后，输出与之最匹配的vector所对应的词组。
结果呈现：t年：word1-t+1年：word3  相似度max：0.98...
先以共有词组为例进行尝试。
'''
''' 
from sklearn.metrics.pairwise import cosine_similarity
a = [[1, 2, 3],[3,2,3]]
print('sim:', cosine_similarity(a))
'''
import numpy as np
from sklearn.metrics.pairwise import cosine_similarity

f = open('E:\毕业论文实验\Data\Data9.1\Vector/2016paper相似度.csv', 'a', encoding='utf-8')
f1 = open('E:\毕业论文实验\Data\Data9.1\Vector/paper-patent/2016.txt', 'r', encoding='utf-8')
vector1=f1.readlines()
''' 
f2 = open('E:\毕业论文实验\Data\Data9.1\Vector/patent'+str(i+1)+'.txt', 'r', encoding='utf-8')
vector2=f2.readlines()
'''
num=-1
for y in vector1:
        num+=1
        a=eval(y)#将str转为list
        #print(type(a))
        #print(len(a))
        print('词组ID: ',num,'\n')
        f.write('2016paper-patent词组ID'+str(num)+'\n')
        #print(a)
        x_1 = np.array(a).reshape(1, 300)
        list=[]
        for i in range(1, 3186):
            f2 = open('E:\毕业论文实验\Data\Data9.1\Vector\paper/2016/' + str(i) + '.txt', 'r', encoding='utf-8')
            vector2 = f2.readlines()
            num2=0
            for x in vector2:
                b=eval(x)
                num2+=1
                #print(type(x))
                #print(len(x))
                #print(x)
                #x_1  = np.array(y).reshape(1,300)
                x_2  = np.array(b).reshape(1,300)
                con_sim = cosine_similarity(x_1,x_2) #输入必须是一个二维的，如果是一个矩阵的话，输入的是矩阵的每行的
                print("2106paper文本ID: ",i,"词组ID: ",num2,con_sim)
                #list.append(con_sim)
                sim=str(con_sim).split('[[')[1].split(']]')[0]
                sim_value=float(sim)
                if sim_value >0.3:
                    f.write(" 2016paper文本ID: " + str(i) + " 2016paper词组ID: " + str(num2) +" 相似度: " +str(sim_value)+'\n')
                    #f.write()
                    print("2016paper文本ID: " + str(i)," 2016paper词组ID: " + str(num2) ," 相似度: ",sim_value)
            #print("是否等于比对文本的长度：", len(list))
            #下面两行为筛选最大相似度
            #n=list.index(max(list))
            #m=max(list)
            #print("2016paper文本ID:",i,"2016paper词组ID:",n,"最大相似度:",m)
            #f.write("2016paper文本ID: "+str(i)+"2016paper词组ID: "+str(n)+"最大相似度: "+str(m)+'\n')
            #f.write("最大相似度:"+str(m))
            #f.write('\n')
#逻辑有问题，需要再梳理—目标:筛选出2016年的paper和2016年的patent相似的词组，同时要保持词组与文本ID始终对应。
#筛选paper和patent中各自与共有词组最相似的词(阈值0.5，不是最大相似度），然后进行合并，去重。


#9.3号修改doc2vec中的数据集，然后重新进行向量训练，再次尝试该代码，如果没有大于0.5的记录，则进行往下走。

