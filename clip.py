import json
import math
from pathlib import Path
import numpy as np
from preprocess_image import PreprocessImage
from preprocess_text import PreprocessText
from image_encoder import ImageEncoder
from text_encoder import TextEncoder


class CLIP:
    def __init__(self, path=None):
        """Provided: Load only the fine-tuned OpenCLIP parameters and original BPE."""
        if path is None:
            path = Path(__file__).resolve().parent / 'openclip.npz'
            # Path(__file__)表示当前 Python 文件的路径
            # .resolve()转为绝对路径
            # .parent取得文件所在目录
        self.weights = {}
        with np.load(path, allow_pickle=False) as data:
            self.metadata = json.loads(str(data['metadata'])) # metadata 中存放的是 JSON 字符串，例如模型信息、训练信息等
            # data['metadata']返回的是numpy数组，json.load无法直接解析numpy数组，故需要先转换为str
            merges = data['bpe_merges'].tolist()
            # BPE 是文本分词方法。bpe_merges 保存了哪些字符或子词应该优先合并。
            # .tolist() 把 NumPy 数组转成普通 Python 列表，供 PreprocessText 使用。
            for key in data.files:
                if key not in ('metadata', 'format_version', 'bpe_merges'):
                    self.weights[key] = data[key]
        self.preprocess_image = PreprocessImage()
        self.preprocess_text = PreprocessText(merges)
        self.image_encoder = ImageEncoder(self.weights)
        self.text_encoder = TextEncoder(self.weights)

    def encode_image(self, path):
        return self.image_encoder(self.preprocess_image(path))

    def encode_text(self, text):
        return self.text_encoder(self.preprocess_text(text))

    def similarity(self, images, texts):
        """TODO-08: Compare normalized image/text vectors; return [N,M]."""
        # Step 1: Transpose text vectors; [M,512] -> [512,M]. (provided)
        transposed = texts.T

        # Step 2: Multiply images [N,512] by texts [512,M] to obtain cosine scores. [TODO-08]
        # raise NotImplementedError("TODO-08 Step 2")
        return np.matmul(images,transposed)

    def contrastive_loss(self, images, texts):
        """TODO-09: Average image-to-text/text-to-image cross-entropy for B pairs."""
        # Step 1: Compute paired-batch cosine similarities; [B,B]. [TODO-09]
        # raise NotImplementedError("TODO-09 Step 1")
        similarity_scores=self.similarity(images,texts)
        # scores[i, j] 第i张图片和第j条文本的相似度 越接近1越相似

        # Step 2: Exponentiate the learned inverse-temperature parameter. (provided)
        scale = np.exp(self.weights['logit_scale'])
        # 模型保存的不是直接的 scale，而是log(scale)，所以需要取指数
        # scale 也叫 inverse temperature ，控制 softmax 的尖锐程度， 是一个标量
        # 如果 scale 较小，差距不明显；如果 scale 较大，softmax 会更集中在最高分上

        # Step 3: Multiply cosine scores by this scale to obtain logits; [B,B]. [TODO-09]
        # raise NotImplementedError("TODO-09 Step 3")
        logits=similarity_scores*scale

        # Step 4: Process both retrieval directions (loop scaffold provided).
        # For either direction, row i's correct candidate is column i.
        losses = []
        for direction in (logits, logits.T): # 计算两个检索方向,image-to-text 和 text-to-image
            # Step 5: Subtract each row's maximum for numerical stability. (provided)
            row_max = direction.max(axis=1, keepdims=True) # 直接计算指数可能溢出
            shifted = direction - row_max

            # Step 6: Exponentiate, then sum over candidates in each row; [B]. [TODO-09]
            # raise NotImplementedError("TODO-09 Step 6")
            exp_sum=np.exp(shifted).sum(axis=1) # 不用keepdims

            # Step 7: Use standard-library log(sum) minus the correct-pair logit. [TODO-09]
            # -log(p_correct) = log(sum(exp(shifted))) - shifted[i,i].
            # raise NotImplementedError("TODO-09 Step 7")
            row_losses=[]
            for batch in range(direction.shape[0]):
                row_losses.append(math.log(float(exp_sum[batch]))-float(shifted[batch,batch]))
                # NumPy 数组取出单个元素后，通常得到的是 NumPy 标量，故需要显式转换为float

            # Step 8: Average row losses for this retrieval direction. [TODO-09]
            # raise NotImplementedError("TODO-09 Step 8")
            # avg=np.mean(row_losses)
            average_loss=sum(row_losses)/len(row_losses)
            losses.append(average_loss)

        # Step 9: Average the two directions and return a Python scalar. [TODO-09]
        # raise NotImplementedError("TODO-09 Step 9")
        # 最终 CLIP 损失是两个方向的平均，即对称对比损失
        total_avg_loss=float(sum(losses)/len(losses))
        return total_avg_loss

    def rank(self, scores):
        """Provided: Rank candidates using Python's stable basic list sorting."""
        # Step 1: Create candidate indices using the standard range/list functions.
        order = list(range(len(scores)))

        # Step 2: Sort indices by descending score; stable ties keep original order.
        order.sort(key=lambda index: -float(scores[index]))
        # 根据对应分数的负值排序，因为 Python 默认从小到大排序，对分数取负后，就相当于按原分数从大到小排列
        # 与这种写法等价：
        # def get_sort_value(index):
        #     return -float(scores[index])
        # order.sort(key=get_sort_value)
        # 根据key=-float(scores[index])来排序

        # Step 3: Return integer indices; order[:5] gives Top-5.
        return np.array(order, dtype='int64')
