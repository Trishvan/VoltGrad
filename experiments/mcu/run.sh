#!/bin/sh
# usage: run.sh [KW KV KG]; needs arm-none-eabi-gcc and qemu-system-arm
set -e
cd "$(dirname "$0")"
[ $# = 3 ] && D="-DKW=$1 -DKV=$2 -DKG=$3"
arm-none-eabi-gcc -mcpu=cortex-m3 -mthumb -O2 $D --specs=rdimon.specs -nostartfiles -T link.ld start.c mcu.c -o /tmp/mcu.elf
timeout 600 qemu-system-arm -M mps2-an385 -cpu cortex-m3 -icount shift=0 -display none -serial null -monitor none -semihosting-config enable=on,target=native -kernel /tmp/mcu.elf
