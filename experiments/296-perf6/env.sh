# w296 env.sh -- (remote, sourced) paths, device and card lock by host: dad1 (RX 9070 XT, ROCR 0, /root/card0.lock; never the iGPU gfx1036)
# or box2 (R9700 card $CARD, default 2; lock /data/q27/locks/card$CARD.lock; cards 2-3 only (cards 0-1 = w298 QAD, lead 12-06))
export PATH=/opt/rocm/bin:/opt/rocm/lib/llvm/bin:/usr/local/bin:/usr/bin:/bin ROCM_PATH=/opt/rocm
if [ -d /data/q27 ]; then
  W=/data/q27/w296; SDK=/data/q27/w300/sdk260; CARD=${CARD:-2}
  case $CARD in 2|3) ;; *) echo "box2: card $CARD not allowed" >&2; exit 1 ;; esac
  LOCK=/data/q27/locks/card$CARD.lock; DEV=$CARD
  export LD_LIBRARY_PATH=/opt/rocm/lib:/data/q27/ffmpeg-libs
else
  W=/data/w296; SDK=/data/w296/sdk260; LOCK=/root/card0.lock; DEV=0
  export LD_LIBRARY_PATH=/opt/rocm/lib
fi
export ROCR_VISIBLE_DEVICES=$DEV HIP_VISIBLE_DEVICES=0
mkdir -p $W/logs
