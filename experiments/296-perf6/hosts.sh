# w296 hosts.sh -- (VM, sourced) ssh command and work dir per host: H=box2 (default) | dad1. The ssh commands come from rad-local
# (`rad-local/bin/w296-hosts.sh`: SSH_BOX2 / SSH_DAD1), not the repo.
H=${H:-box2}
. ${W292_HOSTS:-/workspace/rad-local/bin/w296-hosts.sh}
case $H in
  dad1) S="$SSH_DAD1"; W=/data/w296 ;;
  box2) S="$SSH_BOX2"; W=/data/q27/w296 ;;
  *) echo "unknown host $H" >&2; exit 1 ;;
esac
