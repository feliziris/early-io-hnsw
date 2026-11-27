#!/usr/bin/env bash
set -euo pipefail

repo_root="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
python_bin="${PYTHON_BIN:-/home/hylee/miniconda3/envs/RAG/bin/python}"
train_script="${repo_root}/experiments/early-io-hnsw/python/train.py"
data_root="${DATA_ROOT:-${repo_root}/experiments/early-io-hnsw/output/l2_normalized}"
model_root="${MODEL_ROOT:-${repo_root}/experiments/early-io-hnsw/model/sift10M_l2_normalized/ef200/lstm_soft_first_crossing}"

epochs="${EPOCHS:-30}"
batch_size="${BATCH_SIZE:-32}"
workers="${WORKERS:-0}"
seed="${SEED:-42}"
gamma_d="${GAMMA_D:-1.0}"
gamma_fp_values="${GAMMA_FP_VALUES:-0.25 0.5 1.0 2.0 4.0}"
c_fn="${C_FN:-1.0}"
tau="${TAU:-0.5}"
prefetch_threshold="${PREFETCH_THRESHOLD:-0.5}"
checkpoint_selection="${CHECKPOINT_SELECTION:-wasted-io}"

if [[ ! -x "${python_bin}" ]]; then
    echo "Python executable not found: ${python_bin}" >&2
    exit 1
fi
if [[ ! -f "${train_script}" ]]; then
    echo "Training script not found: ${train_script}" >&2
    exit 1
fi
for topk in 10 20 50; do
    data_file="${data_root}/bigann_l2norm_query10000_k${topk}.h5"
    if [[ ! -f "${data_file}" ]]; then
        echo "Training data not found: ${data_file}" >&2
        exit 1
    fi
done

gpu_count="$(${python_bin} -c 'import torch; print(torch.cuda.device_count() if torch.cuda.is_available() else 0)')"
if [[ ! "${gpu_count}" =~ ^[0-9]+$ ]] || ((gpu_count < 2)); then
    echo "Two CUDA GPUs are required; detected: ${gpu_count}" >&2
    exit 1
fi

train_one() {
    local topk="$1"
    local gpu="$2"
    local gamma_fp="$3"
    local gamma_tag="${gamma_fp//./p}"
    local output_dir="${model_root}/gamma_fp_${gamma_tag}/k${topk}"
    local run_dir="${output_dir}"
    mkdir -p "${output_dir}"
    if [[ "${checkpoint_selection}" == tp-delay ]]; then
        run_dir="$(mktemp -d "${output_dir}/.retrain.XXXXXX")"
    fi
    echo "Starting soft first-crossing LSTM: k=${topk}, gamma_fp=${gamma_fp}, gpu=${gpu}"
    CUBLAS_WORKSPACE_CONFIG=:4096:8 CUDA_VISIBLE_DEVICES="${gpu}" \
        "${python_bin}" "${train_script}" \
        --data "${data_root}/bigann_l2norm_query10000_k${topk}.h5" \
        --output "${run_dir}" \
        --model-type lstm \
        --num-layers 2 \
        --hidden-size 128 \
        --loss soft_first_crossing \
        --checkpoint-selection "${checkpoint_selection}" \
        --gamma-d "${gamma_d}" \
        --gamma-fp "${gamma_fp}" \
        --c-fn "${c_fn}" \
        --tau "${tau}" \
        --prefetch-threshold "${prefetch_threshold}" \
        --epochs "${epochs}" \
        --batch-size "${batch_size}" \
        --workers "${workers}" \
        --seed "${seed}" \
        --device cuda \
        2>&1 | tee "${run_dir}/train.log" || return $?
    if [[ "${run_dir}" != "${output_dir}" ]]; then
        mv -f -- "${run_dir}"/{best.pt,latest.pt,metrics.json,split_manifest.json,train.log} "${output_dir}/" || return $?
        rmdir -- "${run_dir}"
    fi
}

for gamma_fp in ${gamma_fp_values}; do
    train_one 10 0 "${gamma_fp}" &
    pid10=$!
    train_one 20 1 "${gamma_fp}" &
    pid20=$!

    set +e
    wait "${pid10}"
    status10=$?
    wait "${pid20}"
    status20=$?
    set -e
    if ((status10 != 0 || status20 != 0)); then
        echo "Training failed for gamma_fp=${gamma_fp}: k10=${status10}, k20=${status20}" >&2
        exit 1
    fi

    train_one 50 1 "${gamma_fp}"
done

echo "Soft first-crossing gamma_FP sweep completed."
echo "Model root: ${model_root}"
