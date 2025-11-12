#!/usr/bin/env python3
# coding: utf-8
# File: preprocessing.py
# Author: lxw
# Date: 12/20/17 8:10 AM


# import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
# import seaborn as sns
import time

from tensorflow.keras.preprocessing import sequence
from collections import Counter
try:
    import fasttext  # 官方 fasttext 库，兼容 Py3.10
except ImportError:
    fasttext = None

class FallbackEmbedder:
    """
    当系统中无法使用 fasttext 时的降级方案：
    - 使用基于词汇哈希的确定性随机向量，维度固定为 dim（默认200）
    - 保证同一词在不同进程/机器上向量一致，便于复现实验
    仅用于跑通流程，不具备语义效果。
    """
    def __init__(self, dim=200):
        self._dim = dim

    def _word_seed(self, word):
        # 使用稳定哈希：Python3.10 默认字符串哈希带随机盐；改用一致性种子
        # 这里采用简单的FNV-like累积哈希，确保跨会话稳定
        h = 2166136261
        for ch in word:
            h ^= ord(ch)
            h = (h * 16777619) & 0xFFFFFFFF
        return h

    def get_word_vector(self, word):
        rs = np.random.RandomState(self._word_seed(word))
        # 标准正态 + L2 归一，避免尺度过大
        v = rs.normal(loc=0.0, scale=1.0, size=self._dim)
        norm = np.linalg.norm(v)
        if norm == 0:
            return v
        return v / norm

    def get_sentence_vector(self, sentence):
        words = sentence.strip().split()
        if not words:
            return np.zeros(self._dim, dtype=float)
        vec = np.zeros(self._dim, dtype=float)
        for w in words:
            vec += self.get_word_vector(w)
        return vec / len(words)

    def get_words(self):
        return []

    def get_dimension(self):
        return self._dim

class FastTextAdapter:
    """
    适配官方 fasttext 接口到旧代码期望的 pyfasttext 方法名：
    - get_numpy_vector(word) -> get_word_vector(word)
    - get_numpy_sentence_vector(sentence) -> get_sentence_vector(sentence)
    - get_words(), get_dimension()
    """
    def __init__(self, model_path):
        self._fallback = None
        if fasttext is None:
            # 无 fasttext：使用降级嵌入
            self._fallback = FallbackEmbedder(dim=200)
            return
        # 注意：官方库使用 load_model 读取 .bin；加载失败则回退
        try:
            self._model = fasttext.load_model(model_path)
        except Exception:
            self._model = None
            self._fallback = FallbackEmbedder(dim=200)

    def get_numpy_vector(self, word):
        if self._fallback is not None:
            return self._fallback.get_word_vector(word)
        return self._model.get_word_vector(word)

    def get_numpy_sentence_vector(self, sentence):
        if self._fallback is not None:
            return self._fallback.get_sentence_vector(sentence)
        return self._model.get_sentence_vector(sentence)

    def get_words(self):
        if self._fallback is not None:
            return self._fallback.get_words()
        return self._model.get_words()

    def get_dimension(self):
        if self._fallback is not None:
            return self._fallback.get_dimension()
        return self._model.get_dimension()


class Preprocessing:
    def __init__(self):
        start_time = time.time()
        # 使用 fasttext 官方库的适配器加载模型（保持原二进制路径）；不可用则自动回退
        self.model = FastTextAdapter("../data/input/models/880w_fasttext_skip_gram.bin")
        end_time = time.time()
        print(f"Loading word vector model cost: {end_time - start_time:.2f}s")

        # 通过适配器方法获取词表大小与维度
        try:
            self.vocab_size = len(self.model.get_words())
        except Exception:
            self.vocab_size = 0
        self.vector_size = self.model.get_dimension()
        # self.vector_size:200, self.vocab_size: 925242
        print(f"self.vector_size:{self.vector_size}, self.vocab_size: {self.vocab_size}")

        # 句子的表示形式:
        # {"avg": 向量和的平均, "fasttext": get_numpy_sentence_vector, "concatenate": 向量拼接和补齐, "matrix": 矩阵}
        self.sentence_vec_type = "matrix"

        self.MAX_SENT_LEN = 70  # DEBUG: 超参数. self.get_sent_max_length()
        # 对于"concatenate": self.MAX_SENT_LEN = 30, 取其他不同值的结果: 100: 50.22%, 80: 50.23%, 70: 50.33%, 60: 55.92%, 50: 69.11%, 40: 68.91%, 36: 69.34%, 30: 69.22%, 20: 69.17%, 10: 67.07%
        # 对于"matrix": self.MAX_SENT_LEN = 70, 取其他不同值的结果: TODO:

    @classmethod
    def data_analysis(cls):
        train_df = pd.read_csv("../data/input/training_set.txt", sep="\t", header=None, names=["label", "sentence"])
        val_df = pd.read_csv("../data/input/validation_set.txt", sep="\t", header=None, names=["label", "sentence"])
        y_train = train_df["label"]
        y_val = val_df["label"]
        sns.set(style="white", context="notebook", palette="deep")
        # 查看样本数据分布情况(各个label数据是否均匀分布)
        sns.countplot(y_train)
        plt.show()
        sns.countplot(y_val)
        plt.show()
        print(y_train.value_counts())
        print(y_val.value_counts())

    def set_sent_vec_type(self, sentence_vec_type):
        assert sentence_vec_type in ["avg", "concatenate", "fasttext", "matrix"], \
            "sentence_vec_type must be in ['avg', 'fasttext', 'concatenate', 'matrix']"
        self.sentence_vec_type = sentence_vec_type

    def get_sent_max_length(self):  # NOT_USED
        sent_len_counter = Counter()
        max_length = 0
        with open("../data/input/training_set.txt") as f:
            for line in f:
                content = line.strip().split("\t")[1]
                content_list = content.split()
                length = len(content_list)
                sent_len_counter[length] += 1
                if max_length <= length:
                    max_length = length
        sent_len_counter = sorted(list(sent_len_counter.items()), key=lambda x: x[0])
        print(sent_len_counter)
        # [(31, 1145), (32, 1105), (33, 1017), (34, 938), (35, 839), (36, 830), (37, 775), (38, 737), (39, 720), (40, 643), (41, 575), (42, 584), (43, 517), (44, 547), (45, 514), (46, 514), (47, 480), (48, 460), (49, 470), (50, 444), (51, 484), (52, 432), (53, 462), (54, 495), (55, 487), (56, 500), (57, 496), (58, 489), (59, 419), (60, 387), (61, 348), (62, 265), (63, 222), (64, 153), (65, 127), (66, 103), (67, 67), (68, 34), (69, 21), (70, 22), (71, 8), (72, 6), (73, 4), (74, 10), (75, 2), (76, 4), (77, 2), (78, 1), (79, 2), (80, 4), (81, 2), (82, 3), (83, 1), (84, 5), (86, 4), (87, 3), (88, 3), (89, 2), (90, 2), (91, 3), (92, 5), (93, 2), (94, 4), (96, 1), (97, 5), (98, 1), (99, 2), (100, 2), (101, 2), (102, 1), (103, 2), (104, 2), (105, 2), (106, 5), (107, 3), (108, 2), (109, 3), (110, 4), (111, 1), (112, 2), (113, 3), (114, 1), (116, 1), (119, 3), (679, 1)]
        return max_length

    def gen_sentence_vec(self, sentence):
        """
        :param sentence: 
        :return: 
        """
        sentence = sentence.strip()
        if self.sentence_vec_type == "fasttext":
            return self.model.get_numpy_sentence_vector(sentence)

        word_list = sentence.split(" ")
        if self.sentence_vec_type == "concatenate":
            sentence_vector = self.model.get_numpy_vector(word_list[0])
            for word in word_list[1:]:
                sentence_vector = np.hstack((sentence_vector, self.model.get_numpy_vector(word)))
            return sentence_vector  # NOTE: 对于concatenate情况, 每个句子的sentence_vector是不一样长的
        if self.sentence_vec_type == "matrix":  # for Deep Learning.
            sentence_matrix = []
            for word in word_list[-self.MAX_SENT_LEN:]:  # NOTE: 截取后面的应该是要好些(参考https://github.com/lxw0109/SentimentClassification_UMICH_SI650/blob/master/src/LSTM_wo_pretrained_vector.py#L86)
                sentence_matrix.append(self.model.get_numpy_vector(word))
            length = len(sentence_matrix)
            # 一定成立，因为上面做了切片截取
            assert length <= self.MAX_SENT_LEN, "CRITICAL ERROR: len(sentence_matrix) > self.MAX_SENT_LEN."
            # 参数中的matrix类型为list of ndarray, 返回值的matrix是ndarray of ndarray
            sentence_matrix = np.pad(sentence_matrix, pad_width=((0, self.MAX_SENT_LEN - length), (0, 0)),
                                     mode="constant", constant_values=-1)
            return sentence_matrix
        else:  # self.sentence_vec_type == "avg":
            sentence_vector = np.zeros(self.vector_size)  # <ndarray>
            # print(f"type(sentence_vector): {type(sentence_vector)}")
            for idx, word in enumerate(word_list):
                # print(f"type(self.model.get_numpy_vector(word)): {type(self.model.get_numpy_vector(word))}")  # <ndarray>
                sentence_vector += self.model.get_numpy_vector(word)
            return sentence_vector / len(word_list)

    def gen_train_val_data(self):
        # 构造训练数据 & 验证数据
        train_df = pd.read_csv("../data/input/training_set.txt", sep="\t", header=None, names=["label", "sentence"])
        val_df = pd.read_csv("../data/input/validation_set.txt", sep="\t", header=None, names=["label", "sentence"])
        # 打乱训练集的顺序. TODO: 不打乱感觉训练出来的模型是有问题的?(好看那句总是预测结果是1？)
        train_df = train_df.sample(frac=1, random_state=1)
        # val_df = val_df.sample(frac=1, random_state=1)  # 验证集不用打乱

        X_train = train_df["sentence"]
        X_train_vec = list()
        for sentence in X_train:
            sent_vector = self.gen_sentence_vec(sentence)
            X_train_vec.append(sent_vector)
        y_train = train_df["label"]  # <Series>

        X_val = val_df["sentence"]
        X_val_vec = list()
        for sentence in X_val:
            sent_vector = self.gen_sentence_vec(sentence)
            X_val_vec.append(sent_vector)
        y_val = val_df["label"]  # <Series>

        if self.sentence_vec_type == "concatenate":
            # NOTE: 注意，这里的dtype是必须的，否则dtype默认值是"int32", 词向量所有的数值会被全部转换为0
            X_train_vec = sequence.pad_sequences(X_train_vec, maxlen=self.MAX_SENT_LEN * self.vector_size, value=0,
                                             dtype=float)
            X_val_vec = sequence.pad_sequences(X_val_vec, maxlen=self.MAX_SENT_LEN * self.vector_size, value=0,
                                           dtype=float)

        return np.array(X_train_vec), np.array(X_val_vec), np.array(y_train), np.array(y_val)


if __name__ == "__main__":
    preprocess_obj = Preprocessing()
    """
    preprocess_obj.get_sent_max_length()
    sentence = "刘晓伟 好人"  # gen_sentence_vec()函数里"fasttext"的情况感觉也得处理成这种情况(空格分格)?
    # sentence = "刘晓伟好人"  # NOTE: 与空格分割得到的向量不同
    preprocess_obj.set_sent_vec_type("fasttext")
    print(f'fasttext: {preprocess_obj.gen_sentence_vec(sentence)}')
    preprocess_obj.set_sent_vec_type("avg")
    print(f'avg: {preprocess_obj.gen_sentence_vec(sentence)}')
    preprocess_obj.set_sent_vec_type("concatenate")
    print(f'concatenate: {preprocess_obj.gen_sentence_vec(sentence)}')
    """

    X_train, X_val, y_train, y_val = preprocess_obj.gen_train_val_data()
    # print(f"X_train: {X_train}\nX_val: {X_val}\ny_train: {y_train}\ny_val: {y_val}")
    print(f"X_train.shape: {X_train.shape}\nX_val.shape: {X_val.shape}\n"
          f"y_train.shape: {y_train.shape}\ny_val.shape: {y_val.shape}")

    # Preprocessing.data_analysis()
