set -euo pipefail

# --- Configuration ---
SIM_PY="${SIM_PY:-genData.py}"
OUTROOT="${OUTROOT:-./Dataset}"

START="${START:-0}"
COUNT="${COUNT:-10000}" 

NPROC="${NPROC:-8}" 
RESUME="${RESUME:-1}"

# --- Ra-Ma Pairs ---
RA_MA_PAIRS=(
    "1e4 8.27e-4"
)

# --- Parameters ---
LENGTH="${LENGTH:-1.0}"
TFINAL="${TFINAL:-20.0}"
DT="${DT:-0.05}"       
T_INIT="${T_INIT:-10.0}"

# Randomization Ranges
DT_MIN="${DT_MIN:-2.0}"
DT_MAX="${DT_MAX:-20.0}"
WALL_MODES_MIN="${WALL_MODES_MIN:-1}"
WALL_MODES_MAX="${WALL_MODES_MAX:-8}"
EPS_MIN="${EPS_MIN:-0.20}"
EPS_MAX="${EPS_MAX:-0.50}"

# --- Setup ---
mkdir -p "$OUTROOT"
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-1}"
MANIFEST="${OUTROOT}/manifest.csv"
if [[ ! -s "${MANIFEST}" ]]; then
  echo "id,Ra,Ma,seed,wall_modes,left_eps,right_eps,top_eps,bot_eps,dT,time,dt,num_elems" > "${MANIFEST}"
fi

# =======================================================
#  HELPER FUNCTIONS
# =======================================================
seed_for() {
  local idx="$1" ra="$2" ma="$3"
  python3 - "$idx" "$ra" "$ma" <<'PY'
import hashlib, sys
idx, ra, ma = sys.argv[1], sys.argv[2], sys.argv[3]
s = f"{idx}-{ra}-{ma}"
h = int(hashlib.sha256(s.encode()).hexdigest(), 16)
print(100000 + h % 900000)
PY
}

rand_params() {
  local idx="$1" ra="$2" ma="$3"
  local seed; seed="$(seed_for "$idx" "$ra" "$ma")"
python3 - "$seed" <<'PY'
import os, random, sys
seed = int(sys.argv[1]); rng = random.Random(seed)

def gi(k,d):
    v=os.getenv(k)
    return int(v) if v is not None else int(d)
def gf(k,d):
    v=os.getenv(k)
    return float(v) if v is not None else float(d)
def rint(lo,hi):
    lo,hi=int(lo),int(hi)
    if lo>hi: lo,hi=hi,lo
    return rng.randint(lo,hi)
def rfloat(lo,hi):
    lo,hi=float(lo),float(hi)
    if lo>hi: lo,hi=hi,lo
    return lo+(hi-lo)*rng.random()
def clamp(x,lo,hi):
    return max(lo,min(hi,x))

WALL_MODES=rint(gi("WALL_MODES_MIN",1), gi("WALL_MODES_MAX",8))
DT_RANGE=rfloat(gf("DT_MIN",4.0), gf("DT_MAX",20.0))
emin,emax=gf("EPS_MIN",0.20), gf("EPS_MAX",0.50)
if emin>emax: emin,emax=emax,emin
L=clamp(rfloat(emin,emax),0.0,0.5)
R=clamp(rfloat(emin,emax),0.0,0.5)
T=clamp(rfloat(emin,emax),0.0,0.5)
B=clamp(rfloat(emin,emax),0.0,0.5)

print(f"WALL_MODES={WALL_MODES}")
print(f"DT_RANGE={DT_RANGE}")
print(f"LEFT_EPS={L}")
print(f"RIGHT_EPS={R}")
print(f"TOP_EPS={T}")
print(f"BOT_EPS={B}")
PY
}

looks_complete() {
  local out="$1"
  [[ -s "${out}/rho_comp.npy" && -s "${out}/p_comp_pert.npy" && -s "${out}/paired_fields_2x4.png" ]]
}

# =======================================================
#  MAIN RUNNER
# =======================================================
run_one() {
  local idx="$1" ra="$2" ma="$3"
  local tag="data${idx}"
  local out="${OUTROOT}/${tag}"

  # --- RESOLUTION LOGIC ---
  # 0    - 2499: 32
  # 2500 - 4999: 64
  # 5000 - 7499: 128
  # 7500 - 9999: 256
  local current_res=32
  if (( idx < 2500 )); then
      current_res=32
  elif (( idx < 5000 )); then
      current_res=64
  elif (( idx < 7500 )); then
      current_res=128
  else
      current_res=256
  fi

  if [[ "${RESUME}" == "1" && -d "$out" ]] && looks_complete "$out"; then
    echo "[skip] ${tag} exists and is complete (Res: $current_res)"
    return 0
  fi
  rm -rf "$out"; mkdir -p "$out"

  eval "$(rand_params "$idx" "$ra" "$ma")"
  local seed; seed="$(seed_for "$idx" "$ra" "$ma")"

  echo "==> ${tag} | Res=${current_res} | Ra=${ra} | Ma=${ma} | seed=${seed} | modes=${WALL_MODES} | dT=${DT_RANGE}"
  
  mpirun -n "$NPROC" python3 "$SIM_PY" \
    --length "$LENGTH" --num_elements "$current_res" \
    --Ra "$ra" --Ma "$ma" --T_init "$T_INIT" --dT "$DT_RANGE" \
    --time "$TFINAL" --dt "$DT" --rand_seed "$seed" \
    --wall_modes "$WALL_MODES" --left_eps "$LEFT_EPS" \
    --right_eps "$RIGHT_EPS" --top_eps "$TOP_EPS" --bot_eps "$BOT_EPS" \
    --save_results 1 --out_dir "$out" > /dev/null 2>&1

  if ! looks_complete "$out"; then
    echo "[warn] ${tag} INCOMPLETE; leaving directory for inspection" >&2
    return 1
  fi

  echo "${tag},${ra},${ma},${seed},${WALL_MODES},${LEFT_EPS},${RIGHT_EPS},${TOP_EPS},${BOT_EPS},${DT_RANGE},${TFINAL},${DT},${current_res}" >> "${MANIFEST}"
  echo "==> ✓ Saved ${out}"
}

main() {
  command -v python3 >/dev/null || { echo "python3 not found"; exit 1; }
  command -v mpirun >/dev/null || { echo "mpirun not found"; exit 1; }
  
  local last=$(( START + COUNT - 1 ))
  echo "Generating dataset from ${START} to ${last} in ${OUTROOT}"

  local num_pairs=${#RA_MA_PAIRS[@]}

  for ((idx=START; idx<=last; idx++)); do
    local rand_idx=$(( RANDOM % num_pairs ))
    local pair_string="${RA_MA_PAIRS[$rand_idx]}"
    local ra ma
    read -r ra ma <<< "$pair_string"
    
    if ! run_one "$idx" "$ra" "$ma"; then
      echo "[error] Run failed for data${idx}. Continuing..." >&2
    fi
  done
  
  echo "Dataset generation complete."
}

main "$@"
