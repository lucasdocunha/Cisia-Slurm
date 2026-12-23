#!/bin/bash
# Usado pelo testar_tudo.sh: recebe "nome:jobid" e mostra estado + avisos de cada teste.
ok=0; falha=0
printf "%-34s %-12s %-12s %s\n" "TESTE" "JOB" "ESTADO" "OBS"
for item in "$@"; do
    nome=${item%%:*}; id=${item##*:}
    # estado do job (em array: pior estado entre os índices)
    estados=$(sacct -j "$id" -X -n -o State%20 | awk '{print $1}' | sort -u | paste -sd,)
    obs=""
    out=$(ls logs/*_"${id}".out logs/*_"${id}"_*.out 2>/dev/null | head -1); out=${out:-/dev/null}
    err=$(ls logs/*_"${id}".err logs/*_"${id}"_*.err 2>/dev/null | head -1); err=${err:-/dev/null}
    case "$nome" in
        pytorch/02_resume_2a) grep -qs "Retomando" "$out" && obs="retomou do checkpoint ✔" || obs="NÃO retomou ✘" ;;
        scikit/02_resume_2a)  grep -qs "pulado" "$out" && obs="pulou folds salvos ✔" || obs="NÃO retomou ✘" ;;
        logs/exemplo_logs_out_err) grep -qs "WARNING\|ERROR" "$err" && ! grep -qs "WARNING\|ERROR" "$out" && obs="INFO no .out, WARNING/ERROR no .err ✔" || obs="separação .out/.err não bateu ✘" ;;
        slurm/07_pausa_e_requeue) grep -qs "Encerramento seguro" "$err" && obs="sinal recebido e checkpoint salvo ✔" || obs="sinal não chegou ✘" ;;
        # Os exemplos caem para CPU sem avisar: confere se usaram mesmo a GPU
        slurm/03_multi_gpu_pytorch) grep -qs "DDP 2 GPUs" "$out" && obs="2 processos DDP ✔" || obs="não usou 2 GPUs ✘" ;;
        slurm/04_multi_gpu_tensorflow) grep -qs "MirroredStrategy: 2" "$out" && obs="usou 2 GPUs ✔" || obs="não usou 2 GPUs ✘" ;;
        pytorch/01_basico_gpu) grep -qs "dispositivo: cuda" "$out" && obs="usou GPU ✔" || obs="rodou na CPU ✘" ;;
        tensorflow/01_basico_gpu) grep -qs "device_type=.GPU" "$out" && obs="usou GPU ✔" || obs="rodou na CPU ✘" ;;
        tensorflow/02_retomada) grep -qs "Retomou" "$out" && obs="$(grep -m1 Retomou "$out") ✔" || obs="NÃO retomou ✘" ;;
    esac
    n=$(grep -cE '^Traceback|Error:|error:|not found' "$err")   # não conta avisos do TF ("round-off errors")
    [ -z "$obs" ] && [ "$n" -gt 0 ] && obs="$n linha(s) de erro em $(basename "$err")"
    if [[ "$estados" == "COMPLETED" ]]; then
        [[ "$obs" == *✘* ]] && falha=$((falha+1)) || ok=$((ok+1))
    else falha=$((falha+1)); fi
    printf "%-34s %-12s %-12s %s\n" "$nome" "$id" "$estados" "$obs"
done
echo
echo "Resumo: $ok ok | $falha com problema"
echo "Detalhes de um teste: cat logs/*_<JOB>.out logs/*_<JOB>.err"
