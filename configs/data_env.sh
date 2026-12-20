_sae_project_root="$(cd "$(dirname "${BASH_SOURCE[0]}")/../../../.." && pwd -P)" || return 1
export OPENSCENE_DATA_ROOT="$_sae_project_root/dataset/gac_sim/users/zhouyi/SAE"
export NUPLAN_MAPS_ROOT="$OPENSCENE_DATA_ROOT/maps"
export NUPLAN_MAP_VERSION="nuplan-maps-v1.0"
export NAVSIM_EXP_ROOT="$OPENSCENE_DATA_ROOT/exp"
export NAVSIM_DEVKIT_ROOT="$_sae_project_root/users/gac_zhouyi/SAE/navsim"
export NUPLAN_DEVKIT_ROOT="$_sae_project_root/users/gac_zhouyi/SAE/nuplan-devkit"
export SAE_DINOV2_DIR="$OPENSCENE_DATA_ROOT/weights/dinov2-large"
export SAE_RESNET34_WEIGHTS="$OPENSCENE_DATA_ROOT/weights/resnet34.a1_in1k/model.safetensors"
unset _sae_project_root
