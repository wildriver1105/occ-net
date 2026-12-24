#!/bin/zsh
set -eu
root="$HOME/Library/Application Support/OCC-Net/voyage"
umask 077
/usr/bin/touch "$root/record-network-video"
echo '카메라 녹화를 시작합니다. https://occ-net.local 에서 녹화 상태를 확인하세요.'
