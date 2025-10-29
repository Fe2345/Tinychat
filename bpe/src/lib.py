"""
中文BPE的个人实现
"""
from dataclasses import dataclass
from typing import Tuple,List,Dict

#SPECIAL_TOKENS
BOS_TOKEN ="<BOS>"
USR_START_TOKEN = "<USER_START>"
USR_END_TOKEN = "<USER_END>"
ASS_START_TOKEN = "<ASSISTANT_START>"
ASS_END_TOKEN = "<ASSISTANT_END>"
COD_START_TOKEN = "<CODE_START>"
COD_END_TOKEN = "<CODE_END>"
OUTPUT_START_TOKEN = "<OUTPUT_START>"
OUTPUT_END_TOKEN = "<OUTPUT_END>"
UNKOWN_TOKEN = "<UNK>"
PADDING_TOKEN = "<PAD>"

def is_latin_or_digit_like(ch: str) -> bool:
    """
    判断这个字符是否属于我们认为可以被“连续并成一块”的英文/数字/符号段。
    典型包括: ASCII字母数字、下划线、点、斜杠、连字符等
    目的：把 "OpenAI-3.1/model" 这种整段保留成一个token，而不是一堆碎片
    """
    if len(ch) != 1:
        # 防御式：我们预期ch是单字符
        return False

    return (
        ch.isascii()
        and (
            ch.isalnum()
            or ch in ["_", ".", "/", "-"]
        )
    )

def pretok(text: str) -> List[str]:
    """
    预切分（pre-tokenization）：
    - 连续的英文/数字/下划线/./-/... 合成一个块
    - 其他的字符（中文汉字、中文标点、emoji、空白、换行）单独成块
    这个输出就是后续BPE要处理的初始序列
    """
    out: List[str] = []
    buf: List[str] = []
    in_latin = False

    for ch in text:
        if is_latin_or_digit_like(ch):
            # 我们在“英文/数字模式”
            if in_latin:
                buf.append(ch)
            else:
                # flush 之前的
                if buf:
                    out.append("".join(buf))
                    buf.clear()
                buf.append(ch)
                in_latin = True
        else:
            # ch 不是英文/数字类
            if buf:
                out.append("".join(buf))
                buf.clear()
            in_latin = False

            # 对这个字符本身，直接作为独立token
            out.append(ch)

    if buf:
        out.append("".join(buf))

    return out

@dataclass
class BpeModel:
    #token到id的映射
    token2id : Dict[str,int]
    #id到token的映射
    id2token : Dict[int,str]

    merge_rank : Dict[Tuple[str,str],int]
    merge_list : List[Tuple[str,str]]

    #定义特殊token的id
    bos_id :int = 0
    usr_start_id :int = 1
    usr_end_id :int = 2
    ass_start_id :int = 3
    ass_end_id : int = 4
    cod_start_id : int = 5
    cod_end_id : int = 6
    output_start_id : int = 7
    output_end_id : int = 8
    unkown_id : int = 9
    padding_id : int = 10

    @staticmethod
    def init_model() -> "BpeModel":
        #初始化空模型
        id2token = [BOS_TOKEN,USR_START_TOKEN,USR_END_TOKEN,ASS_START_TOKEN,ASS_END_TOKEN,COD_START_TOKEN,COD_END_TOKEN,OUTPUT_START_TOKEN,OUTPUT_END_TOKEN,UNKOWN_TOKEN,PADDING_TOKEN]
        token2id = {
            BOS_TOKEN : 0,
            USR_START_TOKEN : 1,
            USR_END_TOKEN : 2,
            ASS_START_TOKEN : 3,
            ASS_END_TOKEN : 4,
            COD_START_TOKEN : 5,
            COD_END_TOKEN : 6,
            OUTPUT_START_TOKEN : 7,
            OUTPUT_END_TOKEN : 8,
            UNKOWN_TOKEN : 9,
            PADDING_TOKEN : 10
            }
        return BpeModel(
            token2id=token2id,
            id2token=id2token,
            merge_rank={},
            merge_list=[],
            bos_id=0,
            usr_start_id=1,
            usr_end_id=2,
            ass_start_id=3,
            ass_end_id=4,
            cod_start_id=5,
            cod_end_id=6,
            output_start_id=7,
            output_end_id=8,
            unkown_id=9,
            padding_id=10
        )