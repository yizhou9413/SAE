#!/usr/bin/env bash

_sae_env_root="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd -P)" || return 1
source "$_sae_env_root/configs/data_env.sh"
export NAVSIM_DEVKIT_ROOT="$_sae_env_root/navsim"
export NUPLAN_DEVKIT_ROOT="$_sae_env_root/nuplan-devkit"
case ":${PYTHONPATH:-}:" in
    *":$NAVSIM_DEVKIT_ROOT:"*) ;;
    *) export PYTHONPATH="$NAVSIM_DEVKIT_ROOT${PYTHONPATH:+:$PYTHONPATH}" ;;
esac
case ":${PYTHONPATH:-}:" in
    *":$NUPLAN_DEVKIT_ROOT:"*) ;;
    *) export PYTHONPATH="$NUPLAN_DEVKIT_ROOT${PYTHONPATH:+:$PYTHONPATH}" ;;
esac
unset _sae_env_root
