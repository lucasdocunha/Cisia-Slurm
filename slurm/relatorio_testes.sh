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
        pytorch/02_resume_2a) grep -qs "Retomando" "$out" && obs="retomou do checkpoint [ok]" || obs="NÃO retomou [falhou]" ;;
        scikit/02_resume_2a)  grep -qs "pulado" "$out" && obs="pulou folds salvos [ok]" || obs="NÃO retomou [falhou]" ;;
        logs/exemplo_logs_out_err) grep -qs "WARNING\|ERROR" "$err" && ! grep -qs "WARNING\|ERROR" "$out" && obs="INFO no .out, WARNING/ERROR no .err [ok]" || obs="separação .out/.err não bateu [falhou]" ;;
        slurm/07_pausa_e_requeue) grep -qs "Encerramento seguro" "$err" && obs="sinal recebido e checkpoint salvo [ok]" || obs="sinal não chegou [falhou]" ;;
        # Os exemplos caem para CPU sem avisar: confere se usaram mesmo a GPU
        slurm/03_multi_gpu_pytorch) grep -qs "DDP 2 GPUs" "$out" && obs="2 processos DDP [ok]" || obs="não usou 2 GPUs [falhou]" ;;
        slurm/04_multi_gpu_tensorflow) grep -qs "MirroredStrategy: 2" "$out" && obs="usou 2 GPUs [ok]" || obs="não usou 2 GPUs [falhou]" ;;
        pytorch/01_basico_gpu) grep -qs "dispositivo: cuda" "$out" && obs="usou GPU [ok]" || obs="rodou na CPU [falhou]" ;;
        tensorflow/01_basico_gpu) grep -qs "device_type=.GPU" "$out" && obs="usou GPU [ok]" || obs="rodou na CPU [falhou]" ;;
        tensorflow/02_retomada) grep -qs "Retomou" "$out" && obs="$(grep -m1 Retomou "$out") [ok]" || obs="NÃO retomou [falhou]" ;;
    esac
    n=$(grep -cE '^Traceback|Error:|error:|not found' "$err")   # não conta avisos do TF ("round-off errors")
    [ -z "$obs" ] && [ "$n" -gt 0 ] && obs="$n linha(s) de erro em $(basename "$err")"
    if [[ "$estados" == "COMPLETED" ]]; then
        [[ "$obs" == *"[falhou]"* ]] && falha=$((falha+1)) || ok=$((ok+1))
    else falha=$((falha+1)); fi
    printf "%-34s %-12s %-12s %s\n" "$nome" "$id" "$estados" "$obs"
done
echo
echo "Resumo: $ok ok | $falha com problema"
echo "Detalhes de um teste: cat logs/*_<JOB>.out logs/*_<JOB>.err"
