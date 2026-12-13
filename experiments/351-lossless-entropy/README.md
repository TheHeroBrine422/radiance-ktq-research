# #351 — lossless coding headroom: DS4.1-F FP4 experts / FP8 / E8M0 scales / FP8 engram, bf16 embeddings (lead, 12-13)
`ent351.py DS_DIR Q27_DIR OUT.json` on box2 CPU (~2 min). Order-0 entropy + static Huffman length (a realistic fixed code); scales also with left / up
context. Samples: 36 expert tensors (layers 0 / 13 / 26 / 39 × experts 0 / mid / last × w1 / w2 / w3), 8 FP8 dense tensors, 200k random engram rows,
20k random rows of each bf16 table. Result: `data/w351ent/ent351.json`; summary in INDEX #351.
