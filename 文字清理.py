#斷詞
import jieba
import re
with open(r"C:\Users\brad\OneDrive\文件\gdg\新聞資料.txt", encoding='utf-8') as f:
    lines = f.readlines()
text_arr=[]
for line in lines:
    if line!='':
        text_arr.append(line.strip())
# 合併成一行（或依你需求處理）
text = ' '.join([line.strip() for line in lines])
#print(text)

stopwords = set(["的", "了", "是", "就", "也", "再", "才", "有", "在", "與", "和", "或", "而", "及", "要", "能", "到", "個", "份", "一", "不", "中", "像", "這樣", "這", "那", "還", "都", "會"])

def clean_text(text):
    text = re.sub(r"[^\u4e00-\u9fa5a-zA-Z0-9\s]", "", text)
    return text
t=clean_text(text)
#print(t)
t_arr=[]
for i in range(len(text_arr)):
    t_arr.append(clean_text(text_arr[i]))

# 斷詞並去除贅字
def tokenize_and_clean(text):
    tokens = jieba.lcut(text)
    clean_tokens = [t for t in tokens if t.strip() and t not in stopwords]
    return clean_tokens
t_final = tokenize_and_clean(t)
#print("前100個詞：", t_final[:100])

from collections import Counter

# 詞頻統計
def compute_tf(tokens):
    tf = Counter(tokens)
    return tf

tf_counts = compute_tf(t_final)

# 顯示前20高頻詞
#for word, freq in tf_counts.most_common(20):
    #print(f"{word}: {freq}")

from sklearn.feature_extraction.text import TfidfVectorizer

def extract_tfidf_keywords(docs, top_k=10):
    # 建立 TF-IDF 向量器
    vectorizer = TfidfVectorizer(tokenizer=tokenize_and_clean)
    tfidf_matrix = vectorizer.fit_transform([docs[0]])
    feature_names = vectorizer.get_feature_names_out()
    print(feature_names)
    # 儲存每段的關鍵詞
    doc_keywords = []

    for i in range(tfidf_matrix.shape[0]):
        row = tfidf_matrix[i].toarray().flatten()
        # 取得 TF-IDF 值前 top_k 的索引
        top_indices = row.argsort()[-top_k:][::-1]
        # 過濾掉 TF-IDF 為 0 的詞
        keywords = [feature_names[j] for j in top_indices if row[j] > 0]
        doc_keywords.append(keywords)

    return doc_keywords


keywords = extract_tfidf_keywords(t_arr)#只接收list of string
print("\nTF-IDF 關鍵字：")
print(keywords)

from wordcloud import WordCloud
import matplotlib.pyplot as plt

def generate_wordcloud(text, font_path='msjh.ttc', background_color='white', max_words=100):
    # 建立文字雲物件
    wc = WordCloud(
        font_path=font_path,  # 指定中文字型路徑，Windows 可用 'msjh.ttc'
        background_color=background_color,
        max_words=max_words,
        width=800,
        height=400
    ).generate(text)

    # 顯示文字雲
    plt.figure(figsize=(10, 5))
    plt.imshow(wc, interpolation='bilinear')
    plt.axis('off')
    plt.show()
t_join = " ".join(t_final)
generate_wordcloud(t_join)



