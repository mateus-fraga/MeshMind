# Personagens: do corpo à animação

[Voltar ao README](../README.md)

Serve para qualquer animal ou criatura, estilo e engine. Peça com as suas palavras: *"faz o esqueleto dessa raposa, com uma camisa que troca e uma caminhada"*. A skill `meshmind-character` pergunta o que faltar e mostra uma imagem a cada passo.

## O que cada ferramenta faz

| Passo | Ferramenta | Usa IA? |
| :-- | :-- | :-- |
| Ver onde ficam as juntas, antes de criar | `rig_landmarks` | Não |
| Consertar um corpo rasgado ou com partes coladas, como o rascunho de um modelo de IA | `mesh_rebuild` | Não |
| Esqueleto e pesos: bípede, quatro patas, ave ou cadeias (cobra, corda) | `rig_create` | Não |
| Dobrar em poses extremas, medir e mostrar | `rig_pose_test` | Não |
| Marcar a boca e os olhos, e ver onde será o corte | `face_landmarks` | Não |
| Boca que abre, dentes, língua, piscar, fala e humores | `face_create` | Não |
| Roupa tirada do corpo, já com pesos | `garment_from_body` | Não |
| Roupa ou acessório feito fora seguir o corpo | `rig_transfer_weights` | Não |
| Separar a pele que a roupa esconde | `body_hide_covered` | Não |
| Tufos de pelo, com LODs | `fur_tufts` | Não |
| Passar uma animação de outro esqueleto (BVH, GLB, FBX) | `clip_import` | Não |
| Escrever uma animação simples, de qualquer criatura | `clip_create` | Não |
| Ver quadros da animação | `clip_preview` | Não |
| Porta, tampa, gaveta, roda | `part_set_joint` | Não |
| Ver a que distância cada LOD entra sem ninguém notar | `lod_compare` | Não |
| Entregar tudo numa pasta, com um documento para quem vai importar | `asset_handoff` | Não |
| Esqueleto para uma criatura que as outras não resolvem | `neural_rig_mesh` (UniRig) | Sim |
| Movimento humano descrito em palavras | `neural_make_motion` (Kimodo) | Sim |

Ainda não há ferramenta para rugas do nariz, rastreamento do rosto, gola, bolso e dobras da roupa, cabelo longo, pelo com transparência e simulação de tecido. Isso é trabalho de uma pessoa no Blender.

## Rosto

Mande imagens com a **boca fechada** e os olhos abertos. A ferramenta mostra, sobre o modelo, a linha onde a boca vai abrir e o contorno das pálpebras. **Nada é cortado antes do seu sim.** Serve para focinho e para rosto humano.

Depois do sim, saem a boca com interior, gengiva, dentes em cima e embaixo e língua, os ossos da mandíbula, da língua, dos olhos e das pálpebras, e as expressões: 4 bocas ou as 15 de fala, piscar com um olho ou os dois, sorriso, triste, medo, rosnado e sobrancelhas. Tudo vai no GLB e no FBX, em todos os LODs.

Um olho pintado na pele pisca, mas não olha para o lado: para isso precisa ser uma peça separada.

## LOD e câmera

O que decide o nível é o **tamanho na tela**, e não só a distância. Por isso a ficha pergunta a distância mais perto, a comum e a mais longe, o campo de visão e a altura da tela.

`lod_compare` desenha cada nível no tamanho em que ele aparece no jogo, mede o que mudou no contorno e na cor, e responde com a porcentagem da tela, a distância e os valores da Unity e da Unreal. Também avisa quando um nível aparece demais, economiza pouco ou nunca seria usado. Os limites do que "quase não se nota" são nossos e vêm escritos no resultado.

## Entrega para outra skill ou pessoa

`asset_handoff` escreve uma pasta pronta:

```
SK_Wolf/
  SK_Wolf.handoff.md     o documento: medidas, LODs, materiais, esqueleto, clipes, passos, licença
  SK_Wolf.handoff.json   os mesmos dados, para um programa ler
  unity/                 um FBX com todos os níveis
  unreal/                um FBX por nível
  gltf/                  um GLB, para ver e conferir
  textures/              inclui o Mask Map da Unity
  lods/                  a comparação dos níveis
```

O MeshMind para aí. Quem recebe não precisa conhecê-lo. O documento diz no topo quando o modelo foi reprovado ou quando o uso comercial não está liberado, e sempre diz que ninguém o abriu na engine.

## O que já foi testado

- Raposa em pé, montada com formas simples: esqueleto com cauda e orelhas, camisa, calça, pelo na cauda, dez poses e exportação em GLB e FBX.
- Movimentos que os autores do Kimodo publicam, passados para ela.
- Rosto em um lobo com focinho: nenhuma borda aberta, e as 25 expressões iguais no GLB e no FBX. E na cabeça de uma pessoa escaneada, conferida em imagens.
- Raposa de quatro patas, da Khronos, e modelos simples de ave e cobra.

**Não foi testado:** um personagem de jogo terminado, a importação na Unity e na Unreal, e o UniRig e o Kimodo rodando, porque não havia placa de vídeo. Espere uma ou duas rodadas de ajuste nos ombros, no quadril e na base da cauda.

## Ligar os modelos de IA

São opcionais. O MeshMind não traz nenhum dos dois: você instala, e ele chama por linha de comando, [um de cada vez](neural.md#um-modelo-de-ia-por-vez). Uma RTX 50 precisa do PyTorch feito para CUDA 12.8 ou mais novo.

| | UniRig | Kimodo |
| :-- | :-- | :-- |
| Instalação | [Guia dos autores](https://github.com/VAST-AI-Research/UniRig#installation) | [Guia dos autores](https://research.nvidia.com/labs/sil/projects/kimodo/docs/getting_started/installation.html) |
| Memória de vídeo | 8 GB no mínimo: em uma placa de 8 GB, feche tudo antes | Menos de 3 GB, com o texto no processador |
| Memória do computador | Não informada | Cerca de 16 GB livres, pela nossa conta, para o modelo que lê o texto |
| Uso comercial | Sim. Código e pesos MIT, com uma parte GPL-3.0, que não alcança o resultado | Sim, nos modelos SOMA. O SMPL-X é recusado |
| Cuidado | Precisa do `bash`: no Windows, Git for Windows ou WSL2 | Precisa de uma conta no Hugging Face com acesso ao Llama 3, da Meta |

```json
"env": {
  "MESHMIND_UNIRIG_CWD": "/caminho/UniRig",
  "MESHMIND_UNIRIG_PYTHON": "/caminho/envs/UniRig/bin/python",
  "MESHMIND_KIMODO_CMD": "[\"/caminho/kimodo/.venv/bin/kimodo_gen\"]",
  "MESHMIND_NEURAL_TIMEOUT": "3600"
}
```

| Variável | Para quê |
| :-- | :-- |
| `MESHMIND_KIMODO_CWD` | Pasta em que o Kimodo roda, se precisar |
| `TEXT_ENCODER_DEVICE` | `cpu` por padrão. `cuda` usa cerca de 17 GB da placa |
| `MESHMIND_RAM_CHECK` | `off` desliga a conferência da memória livre do computador |

Reinicie o servidor e confira com `neural_character_models`.

## Licenças

O registro ao lado do arquivo exportado guarda a origem de cada animação, textura e malha. Sem licença conhecida, o asset sai com `commercial_safe: false`.

| Origem | Pode vender o jogo? | Atenção |
| :-- | :-- | :-- |
| Kimodo (SOMA) | Sim | A licença do Llama 3 pede um acordo à parte acima de 700 milhões de usuários por mês |
| UniRig | Sim | Foi treinado com modelos do Objaverse, cada um com a sua licença |
| Quaternius, CC0 | Sim | |
| Mixamo | Sim, dentro do jogo | Não repasse o arquivo da animação sozinho |
| Fab, licença Standard | Sim, dentro do jogo | Não repasse o arquivo sozinho nem o ponha em um repositório público. Com a marca NoAI, os termos proíbem usar em programas de IA generativa |

O MeshMind não é advogado: leia os termos antes de vender um asset.
