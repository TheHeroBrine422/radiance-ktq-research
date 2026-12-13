# #353 — winner's curse in the V3 (#183) search (lead, 12-13)
`python3 -I wc353.py <w358's moves358.npz>` (3,640 moves; each move's KL log-ratio vs its ref on the even and the odd documents of its slice). Selecting
moves on half A and reading half B measures how much of an apparent improvement is real (document-sampling noise only; cross-slice generalisation not
covered, so this is an upper bound on what holds). Output in INDEX #353.
