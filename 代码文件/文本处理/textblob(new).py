from textblob import TextBlob
with open('E:\毕业论文实验\Data\data8.3/paper/txt/2016.txt','r',encoding='utf-8') as f:
    text=f.read()
blob = TextBlob(text)
np = blob.noun_phrases
for w in np:
    print(w)
    with open('E:\毕业论文实验\Data\data8.3\共有词组\测试(8.23)/paper2.txt', 'a', encoding='utf-8') as tw:
                tw.write(w)
                tw.write('\n')
                tw.close()

