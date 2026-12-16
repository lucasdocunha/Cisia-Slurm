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
        slurm/07_pausa_e_requeue) grep -qs "Aviso de parada\|Sinal" "$err" && obs="sinal recebido ✔" || obs="sem sinal (treino acabou antes?)" ;;
    esac
    [ -z "$obs" ] && [ -s "$err" ] && obs="$(grep -ciE 'error|traceback' "$err") linha(s) de erro em $(basename "$err")"
    if [[ "$estados" == "COMPLETED" ]] || [[ "$nome" == slurm/07* && "$estados" == "TIMEOUT" ]]; then
        [[ "$obs" == *✘* ]] && falha=$((falha+1)) || ok=$((ok+1))
    else falha=$((falha+1)); fi
    printf "%-34s %-12s %-12s %s\n" "$nome" "$id" "$estados" "$obs"
done
echo
echo "Resumo: $ok ok | $falha com problema"
echo "Detalhes de um teste: cat logs/*_<JOB>.out logs/*_<JOB>.err"
