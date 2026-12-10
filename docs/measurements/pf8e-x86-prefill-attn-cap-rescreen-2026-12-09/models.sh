# models.sh: the model files, and each one's fit need in MiB for the void rule's memory term (the peak resident memory of
# its cell processes in this work's earlier runs, rounded up).
spec() {
  case $1 in
    0.5B) echo '0.5B=$HOME/models/qwen2.5-coder-0.5b-instruct-q4_k_m.gguf=int4';;
    1.5B) echo '1.5B=$HOME/models/qwen2.5-coder-1.5b-instruct-q4_k_m.gguf=int4';;
    phi3-mini) echo 'phi3-mini=$HOME/models/phi3-mini-4k-gguf/Phi-3-mini-4k-instruct-q4.gguf=q4k';;
    *) return 1;;
  esac
}
need() {
  case $1 in 0.5B) echo 1000;; 1.5B) echo 2200;; phi3-mini) echo 4100;; *) return 1;; esac
}
