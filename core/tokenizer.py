"""
Decoder-Only LM
实现的第一步：tokenizer（token映射表）
"""
import tiktoken


SPECIAL_TOKENS = [
    "<BOS>", # Begin of sequence，文本序列开始
    "<USER_START>",
    "<USER_END>",
    "<ASSISTANT_START>",
    "<ASSISTANT_END>",
    "<CODE_START>",
    "<CODE_END>",
    "<OUTPUT_START>",
    "<OUTPUT_END>",
]

class BPETokenizer:
    def __init__(self,enc,bos_token):
        self.enc = enc