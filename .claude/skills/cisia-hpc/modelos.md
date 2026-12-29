# Checagem: modelos

## Carregar, nesta ordem

1. O que o cluster já tem: `/datasets/ai_models/...` (ex.: `/datasets/ai_models/ollama`) e `/datasets/containers_ngc/*.sif`.
2. Modelo próprio já treinado: `/projects/models/$USER/...`.
3. Baixar para o `$CACHE_DIR` do template (disco local).

## Salvar o modelo final

```
/projects/models/$USER/<projeto>/<nome>_<AAAA-MM-DD>_<jobid>/
├── MODELO.md    # modelo base, dataset (caminho), commit, job id, hiperparâmetros, métricas
└── <pesos>      # save_pretrained / .safetensors / adapter
```

Checkpoint de retomada é outra coisa: [checagens.md](checagens.md), itens 3 e 4.

## Itens

- BLOQUEIA: Pesos baixados para o cache padrão (`~/.cache/huggingface` = NFS).
- BLOQUEIA: Store de modelo servido (`OLLAMA_MODELS`) no NFS: deu `EIO`.
- BLOQUEIA: Modelo final em `/home/$USER`, `/tmp`, `/scratch` ou `/datasets`.
- BLOQUEIA: Modelo que não cabe em 80GB por GPU, sem sharding (`device_map="auto"`, tensor parallel).
- AVISO: Baixa um modelo que já existe em `/datasets/ai_models`; confirme com `ls /datasets/ai_models`.
- AVISO: Download de dezenas de GB sem checar espaço: `df -h /scratch`.
- AVISO: `gpu:2`+ para modelo que cabe em uma H100.
- AVISO: Modelo salvo sem `MODELO.md` ou sem versão no nome.
