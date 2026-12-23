"""c1: O3 moment alignment of svh at half strength on every quantized linear except the MLP gate / up (swj owns those), 40 spread fit documents"""
from ktqar.wsp import fwsp

FAM = ("self_attn.q_proj", "self_attn.k_proj", "self_attn.v_proj", "linear_attn.in_proj_qkv", "linear_attn.in_proj_z",
       "self_attn.o_proj", "linear_attn.out_proj", "mlp.down_proj")


def edit(ws):
    log = fwsp.compile_o3(ws, params=("svh",), families=FAM, docs=list(range(0, 400, 10)), max_tokens=1500, strength=0.5)
    print(len(log["edits"]), "edits; drift", " ".join(f"{x:.4f}" for x in log["drift"]))
