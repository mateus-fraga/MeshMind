# Da imagem ao modelo: ligar um gerador

[Voltar ao README](../README.md)

O MeshMind não traz pesos nem gerador. Você instala um deles, e o MeshMind o chama por linha de comando, confere o arquivo e registra a licença.

**Nenhum destes comandos foi rodado por nós com a GPU.** Eles seguem o código de cada repositório em dezembro de 2026. Teste o gerador sozinho antes de ligá-lo.

## Configurar

Duas variáveis por gerador, no `env` do servidor `meshmind` (`.mcp.json`):

| Variável | Para quê |
| :-- | :-- |
| `MESHMIND_<NOME>_CMD` | O comando, como lista JSON |
| `MESHMIND_<NOME>_CWD` | A pasta em que ele roda, quase sempre a do repositório dele |
| `MESHMIND_NEURAL_TIMEOUT` | Limite em segundos (padrão: 600). A primeira vez baixa os pesos: use mais |
| `MESHMIND_REMBG_BIN` | Caminho do `rembg`, quando ele não está no `PATH` |
| `MESHMIND_<NOME>_VIEWS_CMD` | Só quando o gerador usa outro comando para várias imagens, como o Pixal3D |
| `MESHMIND_<NOME>_COMMERCIAL` | `1` declara que você conferiu, e a sua versão não usa partes não comerciais |

```json
"env": {
  "MESHMIND_TRELLIS2_CMD": "[\"/caminho/3dgen/.venv/bin/python\", \"generate.py\", \"{image}\", \"{output}\", \"--seed\", \"{seed}\"]",
  "MESHMIND_TRELLIS2_CWD": "/caminho/3dgen",
  "MESHMIND_NEURAL_TIMEOUT": "3600"
}
```

Reinicie o servidor e confira com `meshmind doctor`.

O comando aceita `{image}`, `{prompt}`, `{seed}`, `{output}` (o `.glb` a escrever), `{output_dir}` (para quem escolhe o nome do arquivo), `{bg_remover}`, `{backend}`, `{views}` e `{views_dir}` ([várias imagens](#várias-imagens-um-modelo)). Uma opção sem valor sai do comando, com o nome dela.

## Um modelo de IA por vez

Dois modelos abertos juntos não cabem em 8 GB de memória de vídeo. Por isso o MeshMind só abre um de cada vez:

- Antes de abrir um modelo, `neural_generate_asset` confere se outro agente ou outra conversa já abriu um, e espera ele terminar. Depois de `wait_seconds` (padrão: 45) ele responde `waiting`, sem abrir nada, e o agente chama de novo. Quando o modelo termina ou trava, a vez é liberada.
- Ele também espera um modelo aberto por você na placa, como no Ollama ou no ComfyUI. Se estiver parado, o agente pede que você feche. O MeshMind nunca fecha um programa seu.
- `gpu_status` mostra quem está usando a placa e quanta memória está livre.
- Para um modelo sem ferramenta no MeshMind, use a mesma fila: `meshmind gpu run --name Kimodo -- COMANDO`. Ele espera a placa ficar livre e então abre o modelo. No Claude Code, o hook bloqueia os modelos conhecidos abertos pelo terminal fora da fila.

Os programas abertos e a memória vêm do `nvidia-smi`. Sem ele, como em placas AMD, só a fila funciona. Tem mais de uma placa? `MESHMIND_GPU_CHECK=off` desliga a procura por outros programas, e a fila continua.

## Várias imagens, um modelo

Uma folha com a frente e as costas do personagem na mesma imagem vira **dois personagens**. Para sair um só, cada lado vai em uma imagem, e todas vão juntas para um gerador que as lê:

1. `neural_split_views` corta a folha em uma imagem por lado, na mesma escala. Sem IA. Quem já tem um arquivo por lado pula esta parte.
2. `neural_generate_asset` recebe a frente em `image_path` e os outros lados em `views`: `{"back": "costas.png", "right": "direita.png"}`. Aceita também `left`, `top`, `bottom` e as diagonais.
3. Uma imagem com mais de uma figura é recusada, antes de gastar a placa de vídeo. Os lados também são recusados quando o gerador configurado só lê uma imagem.

Os nomes são de quem olha de frente: em `right`, o rosto aponta para a esquerda da imagem.

| Gerador | Licença | Como ligar |
| :-- | :-- | :-- |
| [trellis.cpp](https://github.com/pwilkin/trellis.cpp): TRELLIS.2 em C++, com programa pronto para Windows e Linux, até 12 lados | MIT. Não usa o `nvdiffrast`, e remove o fundo com o BiRefNet (MIT) | `{views}` no comando |
| [Pixal3D](https://github.com/TencentARC/Pixal3D), com `inference_mv.py` | MIT, mas grava o GLB com o `nvdiffrast`: só para uso não comercial | `MESHMIND_PIXAL3D_VIEWS_CMD`, com `{views_dir}` |

```json
"env": {
  "MESHMIND_TRELLIS2_CMD": "[\"/caminho/trellis-cli\", \"{image}\", \"{output}\", \"--models\", \"/caminho/pesos\", \"--res\", \"512\", \"--require-gpu\", \"--seed\", \"{seed}\", \"{views}\"]",
  "MESHMIND_NEURAL_TIMEOUT": "3600"
}
```

- **Memória:** o autor diz que o modo de 1024 cabe em 16 GB, e que mais lados não aumentam o pico, só o tempo. Ele não publica um número para 8 GB. Em uma placa assim, comece com `--res 512` e os pesos menores (`q4`, cerca de 6 GB).
- **Comercial:** o MeshMind reconhece o `trellis-cli`. Com `--model direct3d` ele volta a recusar, porque não conferimos a licença daqueles pesos.
- **Não rodamos nenhum dos dois** com placa de vídeo. O formato dos comandos segue o código e os exemplos de cada um, em dezembro de 2026.

## Comandos

| Gerador | Comando, depois do `python` |
| :-- | :-- |
| [Pixal3D](https://github.com/TencentARC/Pixal3D), vários lados | `inference_mv.py --views_dir {views_dir} --output {output} --seed {seed}` |
| [Pixal3D](https://github.com/TencentARC/Pixal3D) | `inference.py --image {image} --output {output} --seed {seed}` |
| [TripoSR](https://github.com/VAST-AI-Research/TripoSR) | `run.py {image} --output-dir {output_dir} --model-save-format glb` |
| [PartCrafter](https://github.com/wgsxm/PartCrafter) | `scripts/inference_partcrafter.py --image_path {image} --num_parts 4 --output_dir {output_dir} --tag out --seed {seed}` |
| [SF3D](https://github.com/Stability-AI/stable-fast-3d) | `run.py {image} --output-dir {output_dir}` |
| [TRELLIS.2](https://github.com/microsoft/TRELLIS.2) | Não tem linha de comando: use uma das versões abaixo |
| [Hunyuan3D](https://github.com/Tencent-Hunyuan/Hunyuan3D-2.1) | Não tem linha de comando: escreva um script que leia `{image}` e grave `{output}` |

No TripoSR, não use `--bake-texture`: ele grava OBJ, mesmo com o nome `.glb`.

## TRELLIS.2 e Pixal3D para uso comercial

Os dois são MIT, mas as versões oficiais usam duas partes que não são: o RMBG-2.0, que remove o fundo, e o `nvdiffrast`, da NVIDIA, que grava as texturas no GLB. O MeshMind recusa essas versões, a não ser com `accept_restricted_license`, que marca o asset como não comercial.

Existem versões MIT que trocam as duas partes. O modelo é o mesmo:

| Versão | No lugar do `nvdiffrast` | Comando, depois do `python` |
| :-- | :-- | :-- |
| [3DGen](https://github.com/4lbi3/3DGen-consumer-trellis2-triposg-pixal3d): TRELLIS.2 em Windows, Linux e WSL2, testado pelo autor em uma placa de 6 GB | Um rasterizador próprio em PyTorch | `generate.py {image} {output} --seed {seed}` |
| [Fork do maksonlee](https://github.com/maksonlee/TRELLIS.2): TRELLIS.2 em Linux e WSL2 | O cuBVH, do CuMesh | `tools/generate_commercial.py --input {image} --output {output} --seeds {seed}` |

As duas removem o fundo com o BiRefNet (MIT). O MeshMind reconhece as duas pelos arquivos da pasta, e não só pelo nome do comando. No 3DGen, não use `--rembg rmbg2`.

O 3DGen também faz Pixal3D, mas pela tela dele (`python app.py`), e não por um comando só. Baixe o GLB e importe com `scene_import_mesh`.

Lemos o código das duas e não as rodamos com placa de vídeo. O DINOv3, da Meta, que todas usam, permite uso comercial, com termos próprios.

## Licenças

| Gerador | Licença | Atenção |
| :-- | :-- | :-- |
| Pixal3D | MIT | Remove o fundo com o RMBG-2.0, que é CC BY-NC. Exporta o GLB com o `nvdiffrast`, cuja licença própria só permite uso não comercial. Código e pesos são MIT desde maio de 2026, mas o cartão no Hugging Face ainda está marcado como não disponível na UE |
| TRELLIS.2 | MIT | O mesmo RMBG-2.0 e o mesmo `nvdiffrast`. O DINOv3 tem termos próprios |
| PartCrafter | MIT no repositório | A opção `--rmbg` usa o RMBG-1.4, não comercial |
| TripoSR | MIT, código e modelo | Remove o fundo com o modelo padrão do `rembg`, que nas versões novas é o RMBG-2.0 |
| SF3D | Stability Community | Grátis até US$ 1 milhão de receita por ano, com cadastro para uso comercial |
| Hunyuan3D | Tencent Community | Não vale na UE, no Reino Unido e na Coreia do Sul. Acima de 1 milhão de usuários por mês, precisa de autorização |

O MeshMind não é advogado: leia os termos antes de vender um asset.

### O fundo da imagem

Pedir `birefnet-lite` não muda o que o Pixal3D, o TRELLIS.2 e o TripoSR fazem por dentro: o comando deles não tem essa opção. Eles só pulam o RMBG-2.0 quando a imagem **já tem fundo transparente**. Por isso o MeshMind:

1. usa a imagem como está, se ela já tem transparência;
2. senão, recorta com o [rembg](https://github.com/danielgatis/rembg), se estiver instalado (`pip install "rembg[cpu,cli]"`);
3. senão, recusa esses geradores e explica o motivo.

Com `accept_restricted_license`, ele segue em frente e marca o asset como não comercial.

### A imagem também tem dono

Sem `image_license_id` (ou `license_id`, no Pixel Match), o asset sai com `commercial_safe: false`. Use `own-work` quando a imagem é sua. Esqueceu? Diga na exportação, sem gerar de novo: `source_licenses: {"foto.png": "own-work"}`. A malha gerada ganha um `.sources.json` ao lado, para que a origem não se perca em uma importação futura.

## Medidas de semelhança

`neural_perceptual_check` compara o objeto da imagem com o de uma prévia do mesmo ângulo, sem contar o fundo: silhueta (`silhouette_iou`), estrutura (`structure_ssim`) e cor (`rmse_norm`). Entre malhas, a distância de Chamfer em metros. CLIP e LPIPS não são usados: `perceptual_backends` só diz se estão instalados.

Servem para escolher entre duas tentativas. Não dizem se o resultado é bom.
