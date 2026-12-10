#!/bin/bash
# w328 mkhome.sh -- dad1: RADIANCE_HOME /data/w328/home270 = keptn's oot plugins (box2 w322 home-b9: keptn main bf10375f, ABI 49, gfx1201 builds; real files in home-ktq-oot)
# + every stock plugin symlinked from the patched radiance install sdk270p (links of w322's home re-pointed; list /data/w328/b9-links.txt).
set -e
W=/data/w328; H=$W/home270
rm -rf $H; mkdir -p $H; cp -a $W/home-ktq-oot/. $H/
while read l t; do mkdir -p $H/$(dirname $l); ln -sf ${t/\/data\/q27\/w322\/sdk270/$W\/sdk270p} $H/$l; done < $W/b9-links.txt
find $H -xtype l | head
