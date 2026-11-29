#!/usr/bin/env bash
# Runs the whole MIST + MISFIT teacher-student pipeline on Kubernetes.
# Usage:  REGISTRY=myregistry.example.com/me ./run_pipeline.sh
# Every MISFIT step is part of the method (no optional switches):
#   MISFIT adapts the teacher (04) and pretrains the student (07);
#   MIST trains the teacher (05), the four students (08-11) and ranks them (12).
# Each step waits for what it needs; re-running skips nothing, so delete a
# finished Job (kubectl -n mist-kd delete job NAME) before re-applying it.
set -euo pipefail
cd "$(dirname "$0")"
: "${REGISTRY:?Set REGISTRY to your container registry path}"
NS=mist-kd
WAIT=${WAIT:-168h}   # generous: training can take days

apply() { sed "s#REGISTRY/#${REGISTRY}/#g; s#RUN#${2:-RUN}#g" "$1" | kubectl apply -f -; }
wait_job() { echo "waiting for job/$1 ..."; kubectl -n "$NS" wait --for=condition=complete "job/$1" --timeout="$WAIT"; }
finalize() { apply 06-finalize.yaml "$1"; }

# 1. Storage, weights, MIST planning and MISFIT indexing (independent)
kubectl apply -f 00-namespace-storage.yaml
apply 01-download-nnfoundation.yaml
apply 02-mist-plan.yaml
apply 03-misfit-index.yaml
wait_job download-nnfoundation; wait_job mist-plan; wait_job misfit-index

# 2. MISFIT pretraining of both networks, plus the control that needs neither
apply 04-misfit-teacher-adapt.yaml      # teacher: nnFoundationCNN -> liver CT
apply 07-misfit-student-pretrain.yaml   # student: resenc-pocket MAE
apply 08-student-base.yaml              # S-BASE: plain MIST, starts now

# 3. Teacher (needs 04); S-MAE (needs 07)
wait_job misfit-teacher-adapt
apply 05-teacher-train.yaml
wait_job misfit-student-pretrain
apply 09-student-mae.yaml

# 4. Distilled students (need the finished teacher)
wait_job teacher-train
finalize teacher
apply 10-student-kd.yaml                # S-KD: teacher only
apply 11-student-mae-kd.yaml            # S-MAE-KD: MISFIT + teacher (main method)

# 5. Finalize every student, then rank
for r in student-base student-mae student-kd student-mae-kd; do
  wait_job "$r"; finalize "$r"
done
for r in teacher student-base student-mae student-kd student-mae-kd; do
  wait_job "finalize-$r"
done
apply 12-rank.yaml; wait_job rank
echo "Done. Results: /work/runs/ranking/ on the mist-work volume."
