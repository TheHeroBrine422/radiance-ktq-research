# sourced: MODEL = whichever of the two arm containers no other step is using (at most two 2-card steps fit on box2); the lock lives as long as this shell
for f in $W/arms.rad $W/arms2.rad; do exec 9>$f.lock; flock -n 9 && { MODEL=$f; break; }; done
[ -n "${MODEL:-}" ] || { exec 9>$W/arms.rad.lock; flock 9; MODEL=$W/arms.rad; }
