"""nemo_rows.py -- which rows of a nemochonk document a KL read may count. cls(ids): 0 = not written by the assistant (user, system, tool results, also the second of two tool results in a row), 1 = assistant, 2 = assistant in a chat-form document without any [THINK] block although the template says reasoning_effort high: the model never writes that, every file and the noise floor read .1 to 1 nat there. Count class 1 only (lead, 12-24). agent=True for agent documents (source 'agent' / 'agentic'): without [THINK] they read like all others (.0050 against .0050 to .0057), so they count; the chats (wildchat) and old tool-call sets (glaive, hermes, when2call) don't. old(ids) = the mask used before, for comparisons."""
import json,numpy as np,sys
from tokenizers import Tokenizer
T=Tokenizer.from_file("/hero/q27/w465/tok/tokenizer.json"); T.no_truncation(); I=T.token_to_id
IN,TR,E,TH,OPT,OPI=I("[/INST]"),I("[/TOOL_RESULTS]"),I("</s>"),I("[THINK]"),I("[TOOL_RESULTS]"),I("[INST]")
def cls(ids, agent=False):
    """per row: 0 not the assistant, 1 assistant, 2 assistant in a chat document without any [THINK]"""
    ids=np.asarray(ids); g=np.zeros(len(ids)-1,np.int8)
    if IN not in ids: g[:]=1; return g
    v=1 if agent or TH in ids else 2; on=0
    for p,t in enumerate(ids):
        if p and t not in (OPT,OPI): g[p-1]=on
        if t in (IN,TR): on=v
        elif t in (E,OPT,OPI): on=0
    return g
def old(ids):
    g=np.ones(len(ids)-1,bool)
    if IN not in ids: return g
    on=False
    for p,t in enumerate(ids):
        if p: g[p-1]=on
        if t in (IN,TR): on=True
        elif t==E: on=False
    return g
