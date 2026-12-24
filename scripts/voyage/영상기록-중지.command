#!/bin/zsh
set -eu
root="$HOME/Library/Application Support/OCC-Net/voyage"
if [[ -f "$root/record-network-video" ]]; then
    /bin/mv "$root/record-network-video" "$root/network-video-paused"
fi
echo '카메라 녹화를 종료합니다. 현재 파일을 마무리할 때까지 약 15초 기다려 주세요. SeaTalk은 계속 기록합니다.'
