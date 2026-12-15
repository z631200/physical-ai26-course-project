#!/usr/bin/env bash
# Ubuntu 24.04 HWE, NVIDIA open kernel modules. Does not reboot or unload drivers.
set -euo pipefail
export LC_ALL=C
kernel=$(uname -r)
fail() { echo "$*" >&2; exit 1; }
mode=${1:-plan}
case "$mode" in
  plan|install) target=580; old=595 ;;
  restore) target=595; old=580 ;;
  verify)
    mokutil --sb-state
    nvidia-smi --query-gpu=name,driver_version,memory.total --format=csv
    loaded=$(cat /sys/module/nvidia/version)
    disk=$(modinfo -k "$kernel" -F version nvidia)
    echo "Loaded $loaded / disk $disk / kernel $kernel"
    [[ $loaded == "$disk" && $loaded == 580.* ]] && dpkg --compare-versions "$loaded" ge 580.65.06 || fail '尚未載入符合課程要求的驅動。'
    [[ -n $(modinfo -F signer nvidia) ]] || fail '找不到模組簽章。'
    echo '580 驅動驗收通過。'
    exit ;;
  *) fail '用法：bash nvidia-driver.sh plan|install|verify|restore' ;;
esac
source /etc/os-release
[[ $ID == ubuntu && $VERSION_ID == 24.04 && $kernel == *-generic ]] || fail '本腳本僅適用此 Ubuntu 24.04 generic 主機。'
pkgs=("linux-modules-nvidia-$target-open-$kernel" "linux-modules-nvidia-$target-open-generic-hwe-24.04" "nvidia-driver-$target-open")
if [[ $mode != plan ]]; then
  if [[ $(awk '/^NoNewPrivs:/{print $2}' /proc/self/status) == 1 ]]; then fail '請在本機 Ubuntu 終端機執行，這個工作階段無法使用 sudo。'; fi
  sudo -v
  if [[ $mode == install ]]; then sudo apt-get --error-on=any update; fi
fi
candidate=$(apt-cache policy "nvidia-driver-$target-open" | awk '/Candidate:/ {print $2}')
[[ $candidate == "$target".* ]] || fail "無合適驅動版本：$candidate"
if [[ $target == 580 ]]; then dpkg --compare-versions "$candidate" ge 580.65.06 || fail '580 版本過舊'; fi
plan=$(apt-get -s install "${pkgs[@]}")
echo "$plan"
mapfile -t removed < <(awk '/^Remv /{print $2}' <<<"$plan")
for pkg in "${removed[@]}"; do
  [[ $pkg == *nvidia*-"$old" || $pkg == *nvidia*-"$old"-* ]] || fail "有預期外的移除項目：$pkg，已停止。"
done
if grep -Eq '^Inst (nvidia-dkms|linux-image-|linux-headers-|linux-generic)' <<<"$plan"; then fail '需要另行確認核心或 DKMS 變動，已停止。'; fi
echo "目標版本 $candidate，核心 $kernel。"
[[ $mode != plan ]] || exit 0
if [[ $mode == install && ${#removed[@]} -gt 0 ]]; then
  echo '先將可回復的現有套件下載到 APT 快取。'
  backup=()
  for pkg in "${removed[@]}"; do
    version=$(dpkg-query -W -f='${Version}' "$pkg")
    backup+=("$pkg=$version")
  done
  sudo apt-get --download-only --reinstall --no-remove -y install "${backup[@]}"
fi
echo '先儲存工作。請核對下方 APT 清單再確認，完成後需自行重新開機。'
sudo apt-get install "${pkgs[@]}"
disk=$(modinfo -k "$kernel" -F version nvidia)
signer=$(modinfo -k "$kernel" -F signer nvidia)
[[ $disk == "$target".* && -n $signer ]] || fail '核心模組或簽章未通過檢查，暫勿重開機。'
echo "已安裝 $disk，簽署者 $signer。請儲存工作後重新開機。"
