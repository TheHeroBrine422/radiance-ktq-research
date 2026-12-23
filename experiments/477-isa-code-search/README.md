# #477 (w490): decode codes over the RDNA4 vector instruction set

Result: `n8` = one `v_dot8` of the window's 4-bit pieces, one `v_mad_u32_u24`, byte sum. Constants per rate: `kernel/n8_codes.tsv` (= tag `w490-n8-handoff-2` of the kernel branch). Numbers: INDEX #477 and the LOG.

| folder | what | start here |
|---|---|---|
| `isa/`, `bench/` | instruction table, issue costs measured in a shader | `data/isa-bench/table.tsv` |
| `search/`, `stack/` | program enumeration and constant climbs (`isearch.cpp`), V = 2 | `search/rrank.py` |
| `paths/` | w484's ring simulator with `n8` (`lb490.cpp`; `-DTY=20` n8, `13` pkb, `21` a value table, none = mad) and everything read with it | below |
| `real/` | LDLQ on 12 real 27B tensors (colo, needs w278's environment) | `rc490r.py run / report` |
| `kernel/`, `gpu/` | kernel patch, record lines, checks, card steps, timing | `n8_lines.py`, `n8_lines_check.c` |
| `data/` | raw results | |

Rerun on thor (`/data/work/w490/paths`; every ring is a file, so all of it is restartable):
- `drv2.sh`: unsigned constants per rate, coverage K 1 to 6, second K 2.5 search, L24 (`uu490.py`, `climbuu.sh`).
- `last490.py`: path counts and i.i.d. scales; `sc16.py` turns the scales into w494's `code_scale`; `loss490.py`: paired loss by path count.
- `hi490.py` (K 4.5 to 6) and `hi490.py top` (K 7, 8): mad, `cub`, `pkb`, `n8` on the same tiles; `hipair490.py`: paired differences.
- Tiles: seed 556 picks, 2024 / 3031 / 4040 read.

Rerun on colo (`/data/work/w490/real`): `rcB.sh` .. `rcE.sh` (error on 12 tensors), `rcF.sh`, `rcG.sh` (scale scan), `scan490.py DIR`.
